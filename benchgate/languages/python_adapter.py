"""Python LanguageAdapter: AST indexing/slicing, sandbox patching, safety sanitizer, and isolated profiling."""

from __future__ import annotations

import ast
import difflib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from benchgate.languages.base import LanguageAdapter, SandboxPatchResult
from benchgate.models import (
    BenchmarkMetrics,
    EdgeCase,
    GateResult,
    HotspotSpec,
    ProfiledHotspot,
    SanitizerResult,
    SliceResult,
    SymbolCard,
)

_WORKER_SCRIPT = Path(__file__).resolve().parent / "_py_worker.py"

_IGNORED_COPY_DIRS = {
    ".venv",
    "venv",
    ".git",
    "__pycache__",
    ".benchgate",
    ".benchgate_runs",
    "node_modules",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "build",
    "dist",
    "*.egg-info",
    "doc",
    "docs",
}

_FORBIDDEN_DIRECT_CALLS = {"eval", "exec", "compile", "__import__"}
_FORBIDDEN_ATTR_CALLS = {
    ("os", "system"),
    ("os", "popen"),
    ("subprocess", "Popen"),
    ("subprocess", "run"),
    ("subprocess", "call"),
    ("subprocess", "check_call"),
    ("subprocess", "check_output"),
    ("shutil", "rmtree"),
}


def strip_code_fences(code: str) -> str:
    """Strip surrounding markdown code fences if an LLM wrapped its output."""
    text = code.strip()
    m = re.match(r"^```[a-zA-Z0-9_+-]*\s*\n(.*?)\n```\s*$", text, re.DOTALL)
    if m:
        return m.group(1).strip() + "\n"
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 2 and lines[-1].strip() == "```":
            return "\n".join(lines[1:-1]).strip() + "\n"
    return text + ("\n" if not text.endswith("\n") else "")


def _extract_calls(node: ast.AST) -> list[str]:
    seen: list[str] = []
    for child in ast.walk(node):
        if isinstance(child, ast.Call):
            name = ""
            if isinstance(child.func, ast.Name):
                name = child.func.id
            elif isinstance(child.func, ast.Attribute):
                name = child.func.attr
            if name and name not in seen:
                seen.append(name)
    return seen


def _extract_constants(node: ast.AST) -> list[str]:
    """Extract literal branch/threshold constants (numbers & short strings) from AST."""
    seen: list[str] = []
    for child in ast.walk(node):
        if isinstance(child, ast.Constant):
            val = child.value
            if isinstance(val, bool) or val is None:
                continue
            if isinstance(val, (int, float)):
                s = repr(val)
                if s not in seen:
                    seen.append(s)
            elif isinstance(val, str) and 1 <= len(val) <= 32 and "\n" not in val:
                # Skip docstrings
                if val.strip() and not val.startswith("SELECT "):
                    s = repr(val)
                    if s not in seen:
                        seen.append(s)
    return seen[:25]


def _infer_use_cases(node: ast.AST, docstring: str) -> list[str]:
    cases: list[str] = []
    if docstring:
        first_line = docstring.strip().splitlines()[0].strip()
        if first_line:
            cases.append(first_line)
    for child in ast.walk(node):
        if isinstance(child, ast.Compare):
            try:
                seg = ast.unparse(child)
                if len(seg) <= 60:
                    cases.append(f"branch: {seg}")
            except Exception:
                pass
    return cases[:8]


def _format_signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    try:
        args_str = ast.unparse(node.args)
    except Exception:
        args_str = "..."
    ret = ""
    if node.returns is not None:
        try:
            ret = f" -> {ast.unparse(node.returns)}"
        except Exception:
            pass
    return f"{prefix} {node.name}({args_str}){ret}"


def _extract_imports_header(source: str, tree: ast.Module) -> str:
    lines = source.splitlines()
    import_lines: list[str] = []
    for stmt in tree.body:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            seg = "\n".join(lines[stmt.lineno - 1 : stmt.end_lineno])
            import_lines.append(seg)
    return "\n".join(import_lines)


def _find_target_func(
    tree: ast.Module,
    func_name: str,
) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    if "." in func_name:
        cls_name, method_name = func_name.split(".", 1)
        for stmt in tree.body:
            if isinstance(stmt, ast.ClassDef) and stmt.name == cls_name:
                for item in stmt.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == method_name:
                        return item
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name == func_name:
            return stmt
    return None


def _build_pythonpath_env(
    base_root: Path,
    extra_pythonpath: list[str] | None = None,
    inherit_existing: bool = True,
) -> str:
    parts: list[str] = [str(base_root)]
    for entry in extra_pythonpath or []:
        p = Path(entry)
        resolved = str(p if p.is_absolute() else (base_root / p).resolve())
        if resolved not in parts:
            parts.append(resolved)
    if inherit_existing:
        existing = os.environ.get("PYTHONPATH", "")
        if existing:
            parts.append(existing)
    return os.pathsep.join(parts)


def _run_worker(
    payload: dict[str, Any],
    repo_root: Path,
    timeout_s: int = 120,
    python_executable: str | None = None,
    extra_pythonpath: list[str] | None = None,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="bg_py_worker_") as tmpdir:
        args_file = Path(tmpdir) / "args.json"
        out_file = Path(tmpdir) / "out.json"
        args_file.write_text(json.dumps(payload, default=str), encoding="utf-8")

        env = os.environ.copy()
        env["PYTHONPATH"] = _build_pythonpath_env(repo_root, extra_pythonpath, inherit_existing=False)
        env["PYTHONNOUSERSITE"] = "1"

        py_exec = python_executable or sys.executable
        proc = subprocess.run(
            [py_exec, str(_WORKER_SCRIPT), str(args_file), str(out_file)],
            capture_output=True,
            text=True,
            env=env,
            timeout=timeout_s,
        )
        if not out_file.exists():
            return {
                "ok": False,
                "error": f"Worker exited with code {proc.returncode}: {(proc.stderr or proc.stdout).strip()[:600]}",
            }
        return json.loads(out_file.read_text(encoding="utf-8"))


class PythonAdapter(LanguageAdapter):
    """LanguageAdapter implementation for Python 3.11+ codebases."""

    language: str = "python"
    extensions: tuple[str, ...] = (".py",)

    def index_file(
        self,
        file_path: Path,
        repo_root: Path,
        file_hash: str,
    ) -> tuple[list[str], list[SymbolCard]]:
        source = file_path.read_text(encoding="utf-8", errors="replace")
        rel_path = file_path.relative_to(repo_root).as_posix()
        try:
            tree = ast.parse(source)
        except SyntaxError:
            return [], []

        lines = source.splitlines()
        imports: list[str] = []
        cards: list[SymbolCard] = []

        for stmt in tree.body:
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                imports.append("\n".join(lines[stmt.lineno - 1 : stmt.end_lineno]))
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                start = stmt.decorator_list[0].lineno if stmt.decorator_list else stmt.lineno
                end = stmt.end_lineno or stmt.lineno
                doc = ast.get_docstring(stmt) or ""
                cards.append(
                    SymbolCard(
                        name=stmt.name,
                        kind="function",
                        file_path=rel_path,
                        language=self.language,
                        lineno=start,
                        end_lineno=end,
                        signature=_format_signature(stmt),
                        docstring=doc,
                        source="\n".join(lines[start - 1 : end]),
                        calls=_extract_calls(stmt),
                        constants=_extract_constants(stmt),
                        use_cases=_infer_use_cases(stmt, doc),
                        file_hash=file_hash,
                    )
                )
            elif isinstance(stmt, ast.ClassDef):
                start = stmt.decorator_list[0].lineno if stmt.decorator_list else stmt.lineno
                end = stmt.end_lineno or stmt.lineno
                doc = ast.get_docstring(stmt) or ""
                cards.append(
                    SymbolCard(
                        name=stmt.name,
                        kind="class",
                        file_path=rel_path,
                        language=self.language,
                        lineno=start,
                        end_lineno=end,
                        signature=f"class {stmt.name}",
                        docstring=doc,
                        source="\n".join(lines[start - 1 : end]),
                        calls=_extract_calls(stmt),
                        constants=_extract_constants(stmt),
                        use_cases=_infer_use_cases(stmt, doc),
                        file_hash=file_hash,
                    )
                )
        return imports, cards

    def discover(
        self,
        repo_root: Path,
        entrypoint: str | None = None,
        python_executable: str | None = None,
        pythonpath: list[str] | None = None,
    ) -> list[ProfiledHotspot]:
        repo_root = Path(repo_root).resolve()
        ep = entrypoint
        if ep is None and (repo_root / "workload.py").exists():
            ep = "workload.py:run_full_workload"
        if ep is None:
            return []

        res = _run_worker(
            {"mode": "discover", "repo_root": str(repo_root), "entrypoint": ep},
            repo_root=repo_root,
            python_executable=python_executable,
            extra_pythonpath=pythonpath,
        )
        if not res.get("ok"):
            return []
        return [ProfiledHotspot.model_validate(item) for item in res.get("hotspots", [])]

    def slice_function(self, spec: HotspotSpec) -> SliceResult:
        repo_root = Path(spec.repo_root).resolve()
        target_path = repo_root / spec.file_path
        full_source = target_path.read_text(encoding="utf-8")
        tree = ast.parse(full_source)
        node = _find_target_func(tree, spec.name)
        if node is None:
            raise ValueError(f"Function '{spec.name}' not found in {target_path}")

        lines = full_source.splitlines()
        start = node.decorator_list[0].lineno if node.decorator_list else node.lineno
        end = node.end_lineno or node.lineno
        func_source = "\n".join(lines[start - 1 : end]) + "\n"
        imports_header = _extract_imports_header(full_source, tree)

        full_chars = len(full_source)
        slice_chars = len(func_source)
        savings = round(max(0.0, (1.0 - slice_chars / max(1, full_chars)) * 100.0), 1)

        return SliceResult(
            func_name=spec.name,
            file_path=spec.file_path,
            language=self.language,
            source=func_source,
            imports_header=imports_header,
            full_file_chars=full_chars,
            slice_chars=slice_chars,
            token_savings_pct=savings,
            called_symbols=_extract_calls(node),
            extracted_constants=_extract_constants(node),
        )

    def patch_sandbox(
        self,
        spec: HotspotSpec,
        proposed_code: str,
        sandbox_root: Path,
    ) -> SandboxPatchResult:
        repo_root = Path(spec.repo_root).resolve()
        sandbox_root = Path(sandbox_root).resolve()
        if sandbox_root.exists():
            shutil.rmtree(sandbox_root)
        shutil.copytree(
            repo_root,
            sandbox_root,
            ignore=shutil.ignore_patterns(*_IGNORED_COPY_DIRS),
            symlinks=True,
            ignore_dangling_symlinks=True,
        )

        target_file = sandbox_root / spec.file_path
        orig_source = target_file.read_text(encoding="utf-8")
        cleaned = strip_code_fences(proposed_code)

        try:
            prop_tree = ast.parse(cleaned)
        except SyntaxError as exc:
            return SandboxPatchResult(
                sandbox_root=sandbox_root,
                patched_file=target_file,
                unified_diff="",
                syntax_ok=False,
                error=f"SyntaxError in proposed code (line {exc.lineno}): {exc.msg}",
            )

        prop_func = _find_target_func(prop_tree, spec.name)
        if prop_func is None:
            # Fallback: accept first top-level function if renamed slightly? No, enforce exact name!
            return SandboxPatchResult(
                sandbox_root=sandbox_root,
                patched_file=target_file,
                unified_diff="",
                syntax_ok=False,
                error=f"Proposed code does not define function '{spec.name}'",
            )

        orig_tree = ast.parse(orig_source)
        orig_func = _find_target_func(orig_tree, spec.name)
        if orig_func is None:
            return SandboxPatchResult(
                sandbox_root=sandbox_root,
                patched_file=target_file,
                unified_diff="",
                syntax_ok=False,
                error=f"Target function '{spec.name}' not found in {spec.file_path}",
            )

        prop_lines = cleaned.splitlines()
        p_start = prop_func.decorator_list[0].lineno if prop_func.decorator_list else prop_func.lineno
        p_end = prop_func.end_lineno or prop_func.lineno
        new_func_lines = prop_lines[p_start - 1 : p_end]

        # Preserve any new private helper functions (`def _...`) defined in proposed_code
        existing_func_names = {
            stmt.name
            for stmt in orig_tree.body
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        helper_blocks: list[str] = []
        for stmt in prop_tree.body:
            if (
                isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef))
                and stmt.name != spec.name
                and stmt.name.startswith("_")
                and stmt.name not in existing_func_names
            ):
                h_start = stmt.decorator_list[0].lineno if stmt.decorator_list else stmt.lineno
                h_end = stmt.end_lineno or stmt.lineno
                helper_blocks.extend(prop_lines[h_start - 1 : h_end])
                helper_blocks.append("")
                existing_func_names.add(stmt.name)

        # Collect any new imports from proposed code
        existing_imports = set()
        for stmt in orig_tree.body:
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                existing_imports.add(ast.unparse(stmt))

        new_import_lines: list[str] = []
        for stmt in prop_tree.body:
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                unparsed = ast.unparse(stmt)
                if unparsed not in existing_imports:
                    new_import_lines.append("\n".join(prop_lines[stmt.lineno - 1 : stmt.end_lineno]))
                    existing_imports.add(unparsed)

        # Splice helper functions + target function span into original file
        orig_lines = orig_source.splitlines()
        o_start = orig_func.decorator_list[0].lineno if orig_func.decorator_list else orig_func.lineno
        o_end = orig_func.end_lineno or orig_func.lineno

        patched_lines = orig_lines[: o_start - 1] + helper_blocks + new_func_lines + orig_lines[o_end:]

        # Insert any new imports right after existing top-level imports (or docstring)
        if new_import_lines:
            insert_idx = 0
            for stmt in orig_tree.body:
                if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                    insert_idx = stmt.end_lineno or insert_idx
                elif isinstance(stmt, (ast.Import, ast.ImportFrom)):
                    insert_idx = stmt.end_lineno or insert_idx
                else:
                    break
            patched_lines = patched_lines[:insert_idx] + new_import_lines + patched_lines[insert_idx:]

        patched_source = "\n".join(patched_lines) + "\n"

        # Re-validate full patched file syntax
        try:
            ast.parse(patched_source)
        except SyntaxError as exc:
            return SandboxPatchResult(
                sandbox_root=sandbox_root,
                patched_file=target_file,
                unified_diff="",
                syntax_ok=False,
                error=f"Patched file failed ast.parse (line {exc.lineno}): {exc.msg}",
            )

        target_file.write_text(patched_source, encoding="utf-8")
        diff_lines = list(
            difflib.unified_diff(
                orig_source.splitlines(keepends=True),
                patched_source.splitlines(keepends=True),
                fromfile=f"a/{spec.file_path}",
                tofile=f"b/{spec.file_path}",
            )
        )
        return SandboxPatchResult(
            sandbox_root=sandbox_root,
            patched_file=target_file,
            unified_diff="".join(diff_lines),
            syntax_ok=True,
        )

    def sanitize(
        self,
        spec: HotspotSpec,
        sandbox_root: Path,
        edge_cases: list[EdgeCase] | None = None,
    ) -> SanitizerResult:
        target_file = Path(sandbox_root) / spec.file_path
        source = target_file.read_text(encoding="utf-8")
        try:
            tree = ast.parse(source)
        except SyntaxError as exc:
            return SanitizerResult(
                passed=False,
                tool="python-ast-sanitizer",
                findings=[f"SyntaxError: {exc.msg} at line {exc.lineno}"],
            )

        # Determine newly added top-level functions & imports relative to original repo file
        orig_func_names: set[str] = set()
        orig_import_unparsed: set[str] = set()
        orig_file = Path(spec.repo_root).resolve() / spec.file_path
        if orig_file.exists():
            try:
                orig_tree = ast.parse(orig_file.read_text(encoding="utf-8"))
                for stmt in orig_tree.body:
                    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        orig_func_names.add(stmt.name)
                    elif isinstance(stmt, (ast.Import, ast.ImportFrom)):
                        orig_import_unparsed.add(ast.unparse(stmt))
            except SyntaxError:
                pass

        # Collect module & direct-function aliases across patched file (catching `import subprocess as sp`, `from os import system as run_cmd`)
        mod_aliases: dict[str, str] = {}
        forbidden_direct_aliases: dict[str, str] = {}
        findings: list[str] = []

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                is_new = ast.unparse(node) not in orig_import_unparsed
                for alias in node.names:
                    local = alias.asname or alias.name
                    mod_aliases[local] = alias.name
                    if is_new and alias.name == "subprocess":
                        findings.append(
                            f"Forbidden import 'subprocess' at line {node.lineno} (shell execution risk)"
                        )
            elif isinstance(node, ast.ImportFrom) and node.module:
                is_new = ast.unparse(node) not in orig_import_unparsed
                for alias in node.names:
                    local = alias.asname or alias.name
                    pair = (node.module, alias.name)
                    if node.module == "subprocess" or pair in _FORBIDDEN_ATTR_CALLS:
                        forbidden_direct_aliases[local] = f"{node.module}.{alias.name}"
                        if is_new:
                            findings.append(
                                f"Forbidden import '{node.module}.{alias.name}' at line {node.lineno} (shell/filesystem risk)"
                            )

        # Walk target function AND any newly injected private `_helper` functions
        scopes: list[ast.AST] = []
        func_node = _find_target_func(tree, spec.name)
        if func_node is not None:
            scopes.append(func_node)
        for stmt in tree.body:
            if (
                isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef))
                and stmt.name != spec.name
                and stmt.name.startswith("_")
                and stmt.name not in orig_func_names
            ):
                scopes.append(stmt)
        if not scopes:
            scopes = [tree]

        for scope_node in scopes:
            for node in ast.walk(scope_node):
                if isinstance(node, ast.Call):
                    if isinstance(node.func, ast.Name):
                        if node.func.id in _FORBIDDEN_DIRECT_CALLS:
                            findings.append(
                                f"Forbidden call '{node.func.id}()' at line {node.lineno} (unsafe dynamic execution)"
                            )
                        elif node.func.id in forbidden_direct_aliases:
                            findings.append(
                                f"Forbidden aliased call '{node.func.id}()' -> '{forbidden_direct_aliases[node.func.id]}()' at line {node.lineno}"
                            )
                    elif isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                        resolved_mod = mod_aliases.get(node.func.value.id, node.func.value.id)
                        pair = (resolved_mod, node.func.attr)
                        if pair in _FORBIDDEN_ATTR_CALLS:
                            findings.append(
                                f"Forbidden call '{pair[0]}.{pair[1]}()' at line {node.lineno} (shell/filesystem risk)"
                            )

        # Deduplicate while preserving order
        deduped = list(dict.fromkeys(findings))
        return SanitizerResult(
            passed=len(deduped) == 0,
            tool="python-ast-sanitizer",
            findings=deduped,
            raw_output="\n".join(deduped),
        )

    def benchmark_baseline(
        self,
        spec: HotspotSpec,
        runs: int = 50,
        warmup: int = 5,
        snapshot_path: Path | None = None,
        edge_cases: list[EdgeCase] | None = None,
        python_executable: str | None = None,
        pythonpath: list[str] | None = None,
        entrypoint: str | None = None,
    ) -> BenchmarkMetrics:
        repo_root = Path(spec.repo_root).resolve()
        eff_pypath = pythonpath if pythonpath is not None else spec.pythonpath
        eff_entrypoint = entrypoint or spec.bench_command
        res = _run_worker(
            {
                "mode": "baseline",
                "repo_root": str(repo_root),
                "pythonpath": eff_pypath,
                "file_path": spec.file_path,
                "func_name": spec.name,
                "input_factory": spec.input_factory,
                "entrypoint": eff_entrypoint,
                "edge_cases": [ec.model_dump(mode="json") for ec in (edge_cases or [])],
                "runs": runs,
                "warmup": warmup,
                "snapshot_path": str(snapshot_path) if snapshot_path else None,
            },
            repo_root=repo_root,
            python_executable=python_executable,
            extra_pythonpath=eff_pypath,
        )
        if not res.get("ok"):
            raise RuntimeError(f"Baseline benchmark failed for {spec.name}: {res.get('error')}")
        return BenchmarkMetrics.model_validate(res["metrics"])

    def _run_pytest(
        self,
        sandbox_root: Path,
        pytest_targets: list[str] | None = None,
        python_executable: str | None = None,
        pythonpath: list[str] | None = None,
    ) -> tuple[bool | None, str]:
        """Run scoped pytest targets (if provided) or `<sandbox_root>/tests/`."""
        resolved_targets: list[str] = []
        for t in pytest_targets or []:
            p = Path(t)
            cand = p if p.is_absolute() else (sandbox_root / p)
            if cand.exists():
                resolved_targets.append(str(cand))

        if not resolved_targets:
            default_tests = sandbox_root / "tests"
            if not default_tests.exists():
                return None, ""
            resolved_targets = [str(default_tests)]

        env = os.environ.copy()
        env["PYTHONPATH"] = _build_pythonpath_env(sandbox_root, pythonpath, inherit_existing=False)
        env["PYTHONNOUSERSITE"] = "1"
        py_exec = python_executable or sys.executable
        proc = subprocess.run(
            [py_exec, "-m", "pytest", "-q", *resolved_targets],
            cwd=str(sandbox_root),
            env=env,
            capture_output=True,
            text=True,
            timeout=90,
        )
        if proc.returncode == 0:
            return True, ""
        tail = "\n".join((proc.stdout + "\n" + proc.stderr).strip().splitlines()[-12:])
        return False, tail

    def benchmark_and_verify(
        self,
        spec: HotspotSpec,
        sandbox_root: Path,
        baseline: BenchmarkMetrics,
        runs: int = 50,
        warmup: int = 5,
        min_p99_improvement_pct: float = 5.0,
        edge_cases: list[EdgeCase] | None = None,
        use_pytest: bool = True,
        snapshot_path: Path | None = None,
        python_executable: str | None = None,
        pythonpath: list[str] | None = None,
        pytest_targets: list[str] | None = None,
        entrypoint: str | None = None,
    ) -> tuple[BenchmarkMetrics | None, GateResult]:
        repo_root = Path(spec.repo_root).resolve()
        sandbox_root = Path(sandbox_root).resolve()
        eff_pypath = pythonpath if pythonpath is not None else spec.pythonpath
        eff_pytest_targets = pytest_targets if pytest_targets else spec.pytest_targets
        eff_entrypoint = entrypoint or spec.bench_command
        failure_reasons: list[str] = []

        # 1. Static Python AST safety sanitizer
        san = self.sanitize(spec, sandbox_root, edge_cases)
        if not san.passed:
            failure_reasons.extend(san.findings)
            return None, GateResult(
                passed=False,
                syntax_ok=True,
                sanitizer_ok=False,
                equivalence_ok=False,
                edge_cases_ok=False,
                pytest_ok=None,
                sql_gate_ok=True,
                latency_gate_ok=False,
                failure_reasons=failure_reasons,
                sanitizer=san,
            )

        # 2. Isolated subprocess verification + timing + edge cases
        res = _run_worker(
            {
                "mode": "verify",
                "repo_root": str(repo_root),
                "sandbox_root": str(sandbox_root),
                "pythonpath": eff_pypath,
                "file_path": spec.file_path,
                "func_name": spec.name,
                "input_factory": spec.input_factory,
                "entrypoint": eff_entrypoint,
                "comparison_mode": spec.comparison_mode,
                "edge_cases": [ec.model_dump(mode="json") for ec in (edge_cases or [])],
                "runs": runs,
                "warmup": warmup,
                "snapshot_path": str(snapshot_path) if snapshot_path else None,
            },
            repo_root=repo_root,
            python_executable=python_executable,
            extra_pythonpath=eff_pypath,
        )
        if not res.get("ok"):
            err = res.get("error", "Unknown runtime error during verification")
            failure_reasons.append(f"Runtime error: {err}")
            return None, GateResult(
                passed=False,
                syntax_ok=True,
                sanitizer_ok=True,
                equivalence_ok=False,
                edge_cases_ok=False,
                pytest_ok=None,
                sql_gate_ok=False,
                latency_gate_ok=False,
                failure_reasons=failure_reasons,
                sanitizer=san,
                details={"traceback": res.get("traceback", "")},
            )

        patched = BenchmarkMetrics.model_validate(res["metrics"])
        eq_ok = bool(res.get("equivalence_ok", False))
        if not eq_ok:
            failure_reasons.append(res.get("equivalence_error") or "Differential equivalence failed")

        edge_ok = bool(res.get("edge_cases_ok", True))
        edge_run = int(res.get("edge_cases_run", 0))
        if not edge_ok:
            failure_reasons.extend(res.get("edge_case_failures", []))

        # 3. SQL query count gate
        sql_gate_ok = True
        if spec.max_sql_queries is not None and patched.sql_query_count is not None:
            if patched.sql_query_count > spec.max_sql_queries:
                sql_gate_ok = False
                failure_reasons.append(
                    f"SQL query count gate failed: executed {patched.sql_query_count} queries "
                    f"(max allowed: {spec.max_sql_queries}; baseline: {baseline.sql_query_count}). "
                    f"Eliminate the N+1 query loop into a single SQL query."
                )

        # 4. Optional scoped pytest suite on sandbox
        pytest_ok: bool | None = None
        if use_pytest:
            pytest_ok, pytest_tail = self._run_pytest(
                sandbox_root=sandbox_root,
                pytest_targets=eff_pytest_targets,
                python_executable=python_executable,
                pythonpath=eff_pypath,
            )
            if pytest_ok is False:
                failure_reasons.append(f"pytest suite failed:\n{pytest_tail}")

        # 5. Tail-latency (p99) improvement gate
        if baseline.p99_ms > 0:
            p99_imp = round(((baseline.p99_ms - patched.p99_ms) / baseline.p99_ms) * 100.0, 2)
            speedup = round(baseline.p99_ms / max(patched.p99_ms, 1e-6), 2)
        else:
            p99_imp = 0.0
            speedup = 1.0

        latency_gate_ok = p99_imp >= min_p99_improvement_pct
        if not latency_gate_ok:
            failure_reasons.append(
                f"p99 latency gate failed: improved {p99_imp:.2f}% "
                f"(baseline {baseline.p99_ms:.3f} ms -> patched {patched.p99_ms:.3f} ms; "
                f"required >= {min_p99_improvement_pct:.1f}%)"
            )

        passed = (
            san.passed
            and eq_ok
            and edge_ok
            and sql_gate_ok
            and latency_gate_ok
            and (pytest_ok is not False)
        )
        gate = GateResult(
            passed=passed,
            syntax_ok=True,
            sanitizer_ok=san.passed,
            equivalence_ok=eq_ok,
            edge_cases_ok=edge_ok,
            pytest_ok=pytest_ok,
            sql_gate_ok=sql_gate_ok,
            latency_gate_ok=latency_gate_ok,
            p99_improvement_pct=p99_imp,
            speedup_x=speedup,
            failure_reasons=failure_reasons,
            sanitizer=san,
            edge_cases_run=edge_run,
            details={
                "baseline_sql_queries": baseline.sql_query_count,
                "patched_sql_queries": patched.sql_query_count,
            },
        )
        return patched, gate

    def commit_patch(self, spec: HotspotSpec, sandbox_root: Path) -> Path:
        repo_root = Path(spec.repo_root).resolve()
        src = Path(sandbox_root).resolve() / spec.file_path
        dst = repo_root / spec.file_path
        shutil.copy2(src, dst)
        return dst

    def reset_baseline(self, repo_root: Path) -> list[str]:
        repo_root = Path(repo_root).resolve()
        restored: list[str] = []
        baseline_dir = repo_root / "_baseline"
        if baseline_dir.exists():
            for bfile in sorted(baseline_dir.glob("*.py")):
                dst = repo_root / bfile.name
                shutil.copy2(bfile, dst)
                restored.append(dst.relative_to(repo_root).as_posix())
        return restored
