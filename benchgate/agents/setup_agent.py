"""Stage 00 Setup Agent & bounded read-only repository inspector.

Inspects arbitrary unconfigured Python/C/C++ repositories and synthesizes a
`SetupPlan` (PYTHONPATH, install strategy, deterministic `_benchgate_workload.py`,
scoped `pytest_targets`, and candidate hotspot targets) using `gemini-4-neon`.
"""

from __future__ import annotations

import ast
import json
import os
import re
import tomllib
from pathlib import Path
from typing import Any

from benchgate.agents.factory import (
    AgentInvocationResult,
    RunCancelledError,
    build_agent_bundle,
    run_adk_agent_async,
    run_adk_agent_sync,
)
from benchgate.models import RepoSnapshot, SetupCandidateTarget, SetupPlan

_IGNORED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        "node_modules",
        ".benchgate",
        ".benchgate_runs",
        "_baseline",
        "build",
        "dist",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".tox",
        ".eggs",
    }
)

_PACKAGING_FILES: tuple[str, ...] = (
    "pyproject.toml",
    "setup.py",
    "setup.cfg",
    "requirements.txt",
    "Pipfile",
)

_README_CANDIDATES: tuple[str, ...] = (
    "README.md",
    "README.rst",
    "README.txt",
    "README",
    "readme.md",
)

_JSON_OBJ_RE = re.compile(r"\{.*\}", re.DOTALL)


def _is_test_path(rel_posix: str) -> bool:
    parts = rel_posix.lower().split("/")
    fname = parts[-1]
    return (
        "tests" in parts
        or "test" in parts
        or fname.startswith("test_")
        or fname.endswith("_test.py")
    )


def inspect_repo(
    repo_root: str | Path,
    *,
    max_source_files: int = 40,
    max_test_files: int = 30,
    max_readme_chars: int = 2000,
    max_walk_dirs: int = 250,
) -> RepoSnapshot:
    """Fast, bounded, read-only structural scan of any local repository."""
    root = Path(repo_root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Repository path does not exist: {root}")

    top_entries = sorted(
        p.name for p in root.iterdir() if p.name not in _IGNORED_DIRS
    )[:50]
    has_benchgate_toml = (root / "benchgate.toml").is_file()
    python_packaging = [f for f in _PACKAGING_FILES if (root / f).is_file()]

    if (root / "CMakeLists.txt").is_file():
        native_build = "cmake"
    elif (root / "Makefile").is_file() or (root / "makefile").is_file():
        native_build = "makefile"
    else:
        native_build = "standalone"

    readme_excerpt = ""
    for candidate in _README_CANDIDATES:
        rp = root / candidate
        if rp.is_file():
            try:
                readme_excerpt = rp.read_text(encoding="utf-8", errors="replace")[
                    :max_readme_chars
                ].strip()
            except OSError:
                readme_excerpt = ""
            break

    detected_langs_set: set[str] = set()
    sample_sources: list[str] = []
    sample_tests: list[str] = []
    candidate_modules: list[str] = []

    # Detect candidate Python public modules at root or under src/
    for base in (root / "src", root):
        if not base.is_dir():
            continue
        for entry in sorted(base.iterdir()):
            if entry.name in _IGNORED_DIRS or entry.name.startswith("."):
                continue
            if entry.is_dir() and (entry / "__init__.py").is_file():
                if entry.name not in ("tests", "test", "docs", "examples", "scripts"):
                    if entry.name not in candidate_modules:
                        candidate_modules.append(entry.name)
            elif (
                entry.is_file()
                and entry.suffix == ".py"
                and not entry.name.startswith("_")
                and not entry.name.startswith("test_")
                and entry.name not in ("setup.py", "conftest.py")
            ):
                mod = entry.stem
                if mod not in candidate_modules:
                    candidate_modules.append(mod)

    dirs_visited = 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d
            for d in dirnames
            if d not in _IGNORED_DIRS and not d.endswith(".egg-info")
        )
        dirs_visited += 1
        if dirs_visited > max_walk_dirs:
            break

        for fname in sorted(filenames):
            ext = Path(fname).suffix.lower()
            if ext == ".py":
                detected_langs_set.add("python")
            elif ext in (".c", ".h"):
                detected_langs_set.add("c")
            elif ext in (".cpp", ".cc", ".cxx", ".hpp", ".hh", ".hxx"):
                detected_langs_set.add("cpp")
            else:
                continue

            rel_posix = (Path(dirpath) / fname).relative_to(root).as_posix()
            if _is_test_path(rel_posix):
                if len(sample_tests) < max_test_files:
                    sample_tests.append(rel_posix)
            else:
                if len(sample_sources) < max_source_files:
                    sample_sources.append(rel_posix)

        if (
            len(sample_sources) >= max_source_files
            and len(sample_tests) >= max_test_files
            and len(detected_langs_set) >= 1
        ):
            break

    detected_languages = [
        lang for lang in ("python", "c", "cpp") if lang in detected_langs_set
    ] or ["python"]

    return RepoSnapshot(
        repo_root=str(root),
        has_benchgate_toml=has_benchgate_toml,
        top_level_entries=top_entries,
        detected_languages=detected_languages,
        python_packaging=python_packaging,
        native_build_system=native_build,
        readme_excerpt=readme_excerpt,
        sample_source_files=sample_sources,
        sample_test_files=sample_tests,
        candidate_public_modules=candidate_modules[:20],
    )


def parse_setup_plan_json(raw_text: str) -> SetupPlan:
    """Parse a `SetupPlan` JSON object from LLM output."""
    text = raw_text.strip()
    match = _JSON_OBJ_RE.search(text)
    if not match:
        raise ValueError("No JSON object found in SetupAgent response.")
    data = json.loads(match.group(0))
    return SetupPlan.model_validate(data)


def _match_pytest_targets(
    source_rel: str, sample_tests: list[str], limit: int = 3
) -> list[str]:
    stem = Path(source_rel).stem.lower()
    matched = [t for t in sample_tests if stem in Path(t).stem.lower()]
    if matched:
        return matched[:limit]
    return sample_tests[:limit]


def _rel_path_to_module(rel_posix: str, has_src_layout: bool) -> str:
    p = rel_posix
    if has_src_layout and p.startswith("src/"):
        p = p[4:]
    if p.endswith("/__init__.py"):
        p = p[: -len("/__init__.py")]
    elif p.endswith(".py"):
        p = p[:-3]
    return p.replace("/", ".")


def deterministic_fallback_setup_plan(snapshot: RepoSnapshot) -> SetupPlan:
    """Offline / `--dry-run` deterministic SetupPlan generator."""
    root = Path(snapshot.repo_root)
    has_src = (root / "src").is_dir()
    pythonpath = ["src", "."] if has_src else ["."]
    languages = list(snapshot.detected_languages) or ["python"]

    toml_file = root / "benchgate.toml"
    if snapshot.has_benchgate_toml and toml_file.is_file():
        try:
            with toml_file.open("rb") as fh:
                existing_toml = tomllib.load(fh)
            project_cfg = (
                existing_toml.get("project")
                if isinstance(existing_toml.get("project"), dict)
                else {}
            )
            existing_ep = project_cfg.get("entrypoint") or existing_toml.get("entrypoint")
            if isinstance(existing_ep, str) and existing_ep.strip():
                raw_pp = project_cfg.get("pythonpath")
                existing_pp = (
                    [str(x) for x in raw_pp if str(x).strip()]
                    if isinstance(raw_pp, list) and raw_pp
                    else pythonpath
                )
                raw_pt = project_cfg.get("pytest_targets")
                existing_pt = (
                    [str(x) for x in raw_pt if str(x).strip()]
                    if isinstance(raw_pt, list) and raw_pt
                    else snapshot.sample_test_files[:3]
                )
                raw_langs = project_cfg.get("languages")
                existing_langs = (
                    [str(x).lower() for x in raw_langs if str(x).strip()]
                    if isinstance(raw_langs, list) and raw_langs
                    else languages
                )
                return SetupPlan(
                    languages=existing_langs,
                    pythonpath=existing_pp,
                    install_strategy="none",
                    extra_packages=[],
                    workload_filename="",
                    workload_code="",
                    entrypoint=existing_ep.strip(),
                    test_command=None,
                    pytest_targets=existing_pt,
                    candidate_targets=[],
                    rationale=(
                        f"Reused existing benchgate.toml entrypoint '{existing_ep.strip()}' "
                        f"with languages={existing_langs}."
                    ),
                )
        except Exception:
            pass

    candidates: list[SetupCandidateTarget] = []
    workload_lines: list[str] = [
        '"""Auto-generated deterministic BenchGate workload (ephemeral)."""',
        "",
        "import random",
        "",
    ]
    call_lines: list[str] = []

    py_sources = [
        s
        for s in snapshot.sample_source_files
        if s.endswith(".py")
        and not Path(s).name.startswith("_")
        and Path(s).name not in ("setup.py", "conftest.py")
    ]

    for rel in py_sources[:6]:
        full = root / rel
        if not full.is_file():
            continue
        try:
            tree = ast.parse(full.read_text(encoding="utf-8", errors="replace"))
        except SyntaxError:
            continue
        mod_name = _rel_path_to_module(rel, has_src)
        for node in tree.body:
            if not isinstance(node, ast.FunctionDef) or node.name.startswith("_"):
                continue
            args = [a.arg for a in node.args.args]
            if len(args) > 2:
                continue
            scoped_tests = _match_pytest_targets(rel, snapshot.sample_test_files)
            candidates.append(
                SetupCandidateTarget(
                    file_path=rel,
                    symbol=node.name,
                    language="python",
                    comparison_mode="exact",
                    pytest_targets=scoped_tests,
                )
            )
            if not call_lines and mod_name and "." not in node.name:
                if len(args) == 0:
                    workload_lines.append(f"from {mod_name} import {node.name}")
                    call_lines.append(f"    for _ in range(50): {node.name}()")
                elif len(args) == 1:
                    workload_lines.append(f"from {mod_name} import {node.name}")
                    p0 = args[0].lower()
                    if any(
                        k in p0
                        for k in (
                            "item",
                            "val",
                            "num",
                            "data",
                            "arr",
                            "list",
                            "row",
                            "rec",
                            "price",
                            "amount",
                            "seq",
                        )
                    ):
                        call_lines.append(
                            "    rng = random.Random(42)\n"
                            "    payload = [rng.uniform(0.0, 200.0) for _ in range(2000)]\n"
                            f"    for _ in range(20): {node.name}(payload)"
                        )
                    elif any(k in p0 for k in ("text", "str", "s", "line", "msg")):
                        call_lines.append(
                            '    payload = "alpha beta gamma " * 200\n'
                            f"    for _ in range(20): {node.name}(payload)"
                        )
                    else:
                        call_lines.append(f"    for _ in range(20): {node.name}(200)")
            if len(candidates) >= 3:
                break
        if len(candidates) >= 3:
            break

    workload_lines.extend(
        [
            "",
            "def run_workload():",
            *(call_lines or ["    return sum(i * i for i in range(1000))"]),
            "",
            'if __name__ == "__main__":',
            "    run_workload()",
            "",
        ]
    )

    pytest_targets: list[str] = []
    for c in candidates:
        for t in c.pytest_targets:
            if t not in pytest_targets:
                pytest_targets.append(t)
    if not pytest_targets:
        pytest_targets = snapshot.sample_test_files[:3]

    return SetupPlan(
        languages=languages,
        pythonpath=pythonpath,
        install_strategy="none",
        extra_packages=[],
        workload_filename="_benchgate_workload.py",
        workload_code="\n".join(workload_lines) if "python" in languages else "",
        entrypoint="_benchgate_workload.py:run_workload" if "python" in languages else None,
        test_command=None,
        pytest_targets=pytest_targets,
        candidate_targets=candidates,
        rationale=(
            f"Deterministic onboarding plan: detected languages={languages}, "
            f"pythonpath={pythonpath}, {len(candidates)} candidate target(s), "
            f"{len(pytest_targets)} scoped pytest file(s)."
        ),
    )


class SetupAgent:
    """Stage 00 Setup Agent (default model: gemini-4-neon)."""

    role = "setup"

    def __init__(
        self,
        *,
        overrides: dict[str, str] | None = None,
        repo_path: str | Path | None = None,
    ) -> None:
        self.overrides = overrides or {}
        self.repo_path = repo_path

    def _build(
        self,
        snapshot: RepoSnapshot,
        previous_error: str = "",
    ) -> tuple[Any, str, list[str]]:
        prompt_vars = {
            "repo_root": snapshot.repo_root,
            "detected_languages": ", ".join(snapshot.detected_languages),
            "top_level_entries": ", ".join(snapshot.top_level_entries) or "(empty)",
            "python_packaging": ", ".join(snapshot.python_packaging) or "(none)",
            "native_build_system": snapshot.native_build_system,
            "candidate_public_modules": ", ".join(snapshot.candidate_public_modules) or "(none)",
            "sample_source_files": "\n".join(snapshot.sample_source_files) or "(none)",
            "sample_test_files": "\n".join(snapshot.sample_test_files) or "(none)",
            "readme_excerpt": snapshot.readme_excerpt or "(no README)",
            "previous_error": previous_error or "(First attempt — no prior smoke-check error.)",
        }
        code_ctx = " ".join(
            snapshot.top_level_entries
            + snapshot.python_packaging
            + [snapshot.native_build_system]
        )
        agent, model_name, skills, _ = build_agent_bundle(
            self.role,
            language=snapshot.detected_languages[0] if snapshot.detected_languages else "python",
            code_context=code_ctx,
            prompt_vars=prompt_vars,
            overrides=self.overrides,
            repo_path=self.repo_path,
        )
        return agent, model_name, [s.name for s in skills]

    async def plan_async(
        self,
        snapshot: RepoSnapshot,
        previous_error: str = "",
    ) -> tuple[SetupPlan, AgentInvocationResult]:
        agent, model_name, skill_names = self._build(snapshot, previous_error)
        fallback_reason = ""
        try:
            raw = await run_adk_agent_async(
                agent,
                "Inspect the repository snapshot and return ONLY the strict SetupPlan JSON object.",
            )
            setup_plan = parse_setup_plan_json(raw)
        except RunCancelledError:
            raise
        except Exception as exc:
            fallback_reason = str(exc)
            raw = f"[deterministic fallback after setup LLM error: {fallback_reason}]"
            setup_plan = deterministic_fallback_setup_plan(snapshot)
        meta = AgentInvocationResult(
            role=self.role,
            model_used=f"{model_name} (fallback)" if fallback_reason else model_name,
            text=raw,
            skills_used=skill_names,
        )
        return setup_plan, meta

    def plan(
        self,
        snapshot: RepoSnapshot,
        previous_error: str = "",
    ) -> tuple[SetupPlan, AgentInvocationResult]:
        agent, model_name, skill_names = self._build(snapshot, previous_error)
        fallback_reason = ""
        try:
            raw = run_adk_agent_sync(
                agent,
                "Inspect the repository snapshot and return ONLY the strict SetupPlan JSON object.",
            )
            setup_plan = parse_setup_plan_json(raw)
        except RunCancelledError:
            raise
        except Exception as exc:
            fallback_reason = str(exc)
            raw = f"[deterministic fallback after setup LLM error: {fallback_reason}]"
            setup_plan = deterministic_fallback_setup_plan(snapshot)
        meta = AgentInvocationResult(
            role=self.role,
            model_used=f"{model_name} (fallback)" if fallback_reason else model_name,
            text=raw,
            skills_used=skill_names,
        )
        return setup_plan, meta
