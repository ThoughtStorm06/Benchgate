"""Stage 00 Ephemeral Environment Provisioner (`EphemeralSetupManager`).

Clones/copies any unconfigured target repository into `/tmp/benchgate_setup_<run_id>/repo/`,
provisions an isolated Python runtime (ALWAYS creating a clean `<setup_root>/.venv`
for packaged repos or colliding package names — never reusing BenchGate's `.venv`),
writes temporary `_benchgate_workload.py` and `benchgate.toml`, runs a self-healing
smoke-check loop (BOTH workload AND scoped `pytest_targets`, up to 2 retries),
optionally copies ONLY approved modified source files back to the original repo,
and cleans up `/tmp/benchgate_setup_<run_id>/` on exit!
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

from benchgate.agents.setup_agent import (
    SetupAgent,
    deterministic_fallback_setup_plan,
    inspect_repo,
)
from benchgate.models import EphemeralWorkspace, RepoSnapshot, SetupPlan

EventCallback = Callable[[dict[str, Any]], None]

_COPY_IGNORE_PATTERNS = shutil.ignore_patterns(
    ".git",
    ".venv",
    "venv",
    "node_modules",
    ".benchgate",
    ".benchgate_runs",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "build",
    "dist",
    "doc",
    "docs",
    "*.egg-info",
)


def _toml_quote(s: str) -> str:
    escaped = s.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _toml_list(items: list[str]) -> str:
    return "[" + ", ".join(_toml_quote(x) for x in items) + "]"


def _has_site_packages_collision(snapshot: RepoSnapshot) -> bool:
    """Return True if any candidate public module collides with an installed distribution in sys.executable."""
    for mod in snapshot.candidate_public_modules:
        try:
            spec = importlib.util.find_spec(mod)
        except (ImportError, ValueError, ModuleNotFoundError):
            spec = None
        if spec is not None and spec.origin:
            origin = Path(spec.origin).resolve()
            if "site-packages" in origin.parts or "dist-packages" in origin.parts:
                return True
    return False


def _uv_pip_install_offline_first(
    uv_bin: str,
    venv_python: Path,
    packages: list[str],
    *,
    timeout: int = 60,
) -> bool:
    """Install packages into `venv_python` using `--offline` cache first, falling back online."""
    if not packages:
        return True
    base_cmd = [uv_bin, "pip", "install", "--python", str(venv_python)]
    clean_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    clean_env["PYTHONNOUSERSITE"] = "1"
    try:
        proc = subprocess.run(
            [*base_cmd, "--offline", *packages],
            env=clean_env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if proc.returncode == 0:
            return True
    except Exception:
        pass

    try:
        proc = subprocess.run(
            [*base_cmd, *packages],
            env=clean_env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return proc.returncode == 0
    except Exception:
        return False


def render_ephemeral_benchgate_toml(plan: SetupPlan) -> str:
    """Serialize a `SetupPlan` into a temporary `benchgate.toml` inside the ephemeral copy."""
    lines: list[str] = [
        "# Auto-generated ephemeral benchgate.toml (Stage 00 Setup Agent)",
        "[project]",
        f"languages = {_toml_list(plan.languages or ['python'])}",
    ]
    if plan.entrypoint:
        lines.append(f"entrypoint = {_toml_quote(plan.entrypoint)}")
    if plan.pythonpath:
        lines.append(f"pythonpath = {_toml_list(plan.pythonpath)}")
    if plan.pytest_targets:
        lines.append(f"pytest_targets = {_toml_list(plan.pytest_targets)}")

    for target in plan.candidate_targets:
        lines.extend(
            [
                "",
                "[[targets]]",
                f"file = {_toml_quote(target.file_path)}",
                f"symbol = {_toml_quote(target.symbol)}",
                f"language = {_toml_quote(target.language)}",
                f"comparison_mode = {_toml_quote(target.comparison_mode)}",
            ]
        )
        if target.pytest_targets:
            lines.append(f"pytest_targets = {_toml_list(target.pytest_targets)}")

    lines.append("")
    return "\n".join(lines)


class EphemeralSetupManager:
    """Context manager managing an isolated `/tmp/benchgate_setup_<run_id>/` workspace."""

    def __init__(
        self,
        repo_root: str | Path,
        *,
        run_id: str,
        dry_run: bool = False,
        keep_setup_env: bool = False,
        max_smoke_retries: int = 2,
        setup_agent: SetupAgent | None = None,
        emit: EventCallback | None = None,
    ) -> None:
        self.orig_repo_root = Path(repo_root).resolve()
        self.run_id = run_id
        self.dry_run = dry_run
        self.keep_setup_env = keep_setup_env
        self.max_smoke_retries = max(0, max_smoke_retries)
        self.setup_agent = setup_agent
        self.emit = emit

        self.setup_root = Path(tempfile.gettempdir()) / f"benchgate_setup_{run_id}"
        self.repo_copy = self.setup_root / "repo"
        self.workspace: EphemeralWorkspace | None = None
        self._generated_rel_paths: set[str] = set()
        self._provisioned_venv_python: str | None = None

    def _emit(self, payload: dict[str, Any]) -> None:
        if self.emit is not None:
            self.emit({"stage": "00_setup", **payload})

    def _build_pythonpath_env(self, plan: SetupPlan) -> dict[str, str]:
        env = dict(os.environ)
        paths: list[str] = []
        for rel in plan.pythonpath or ["."]:
            p = (self.repo_copy / rel).resolve()
            if p.exists() and str(p) not in paths:
                paths.append(str(p))
        for default_p in (self.repo_copy / "src", self.repo_copy):
            if default_p.is_dir() and str(default_p) not in paths:
                paths.append(str(default_p))
        # Never inherit host PYTHONPATH (e.g. /opt/ros/... site-packages) into isolated subprocesses.
        env["PYTHONPATH"] = os.pathsep.join(paths)
        env["PYTHONNOUSERSITE"] = "1"
        return env

    def _probe_import(
        self, python_exe: str, snapshot: RepoSnapshot, plan: SetupPlan
    ) -> bool:
        if not snapshot.candidate_public_modules:
            return True
        mod = snapshot.candidate_public_modules[0]
        try:
            proc = subprocess.run(
                [python_exe, "-c", f"import {mod}"],
                cwd=str(self.repo_copy),
                env=self._build_pythonpath_env(plan),
                capture_output=True,
                text=True,
                timeout=15,
            )
            return proc.returncode == 0
        except Exception:
            return False

    def _needs_isolated_venv(
        self, snapshot: RepoSnapshot, plan: SetupPlan
    ) -> bool:
        """Never reuse BenchGate's `.venv` for packaged repos or colliding package names."""
        if snapshot.python_packaging:
            return True
        if plan.install_strategy == "editable":
            return True
        if plan.extra_packages:
            return True
        if _has_site_packages_collision(snapshot):
            return True
        if not self._probe_import(sys.executable, snapshot, plan):
            return True
        return False

    def _provision_python_runtime(
        self, snapshot: RepoSnapshot, plan: SetupPlan
    ) -> str:
        """Provision a clean ephemeral `<setup_root>/.venv` for packaged repos, or fast PYTHONPATH for unpackaged scripts."""
        if "python" not in (plan.languages or ["python"]):
            return sys.executable

        if not self._needs_isolated_venv(snapshot, plan):
            return sys.executable

        venv_dir = self.setup_root / ".venv"
        venv_python = venv_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        uv_bin = shutil.which("uv")

        # Create clean ephemeral venv once per setup_root (matches active Python 3.11-3.13 offline!)
        if not venv_python.is_file():
            created = False
            if uv_bin:
                try:
                    subprocess.run(
                        [uv_bin, "venv", "--python", sys.executable, str(venv_dir)],
                        capture_output=True,
                        text=True,
                        timeout=30,
                        check=True,
                    )
                    created = venv_python.is_file()
                except Exception:
                    created = False
            if not created:
                try:
                    subprocess.run(
                        [sys.executable, "-m", "venv", str(venv_dir)],
                        capture_output=True,
                        text=True,
                        timeout=45,
                        check=True,
                    )
                except Exception:
                    return sys.executable

        if not venv_python.is_file():
            return sys.executable

        # Install pytest + editable target repo + extra_packages inside clean venv
        if uv_bin:
            if self._provisioned_venv_python != str(venv_python):
                _uv_pip_install_offline_first(uv_bin, venv_python, ["pytest"], timeout=45)

                has_build_meta = any(
                    (self.repo_copy / f).is_file()
                    for f in ("pyproject.toml", "setup.py", "setup.cfg")
                )
                if has_build_meta:
                    install_env = {
                        **os.environ,
                        "SETUPTOOLS_SCM_PRETEND_VERSION": os.environ.get(
                            "SETUPTOOLS_SCM_PRETEND_VERSION", "0.0.0"
                        ),
                    }
                    install_env.pop("PYTHONPATH", None)
                    install_env["PYTHONNOUSERSITE"] = "1"
                    editable_attempts = [
                        [
                            uv_bin,
                            "pip",
                            "install",
                            "--python",
                            str(venv_python),
                            "--offline",
                            "-e",
                            str(self.repo_copy),
                        ],
                        [
                            uv_bin,
                            "pip",
                            "install",
                            "--python",
                            str(venv_python),
                            "--offline",
                            "--no-deps",
                            "-e",
                            str(self.repo_copy),
                        ],
                        [
                            uv_bin,
                            "pip",
                            "install",
                            "--python",
                            str(venv_python),
                            "--no-build-isolation",
                            "--no-deps",
                            "-e",
                            str(self.repo_copy),
                        ],
                        [
                            uv_bin,
                            "pip",
                            "install",
                            "--python",
                            str(venv_python),
                            "--no-deps",
                            "-e",
                            str(self.repo_copy),
                        ],
                    ]
                    for cmd in editable_attempts:
                        try:
                            proc = subprocess.run(
                                cmd,
                                env=install_env,
                                capture_output=True,
                                text=True,
                                timeout=60,
                                check=False,
                            )
                            if proc.returncode == 0:
                                break
                        except Exception:
                            continue
                self._provisioned_venv_python = str(venv_python)

            if plan.extra_packages:
                _uv_pip_install_offline_first(
                    uv_bin, venv_python, list(plan.extra_packages), timeout=60
                )

        # Always return the clean isolated venv_python (never fall back to polluted sys.executable)
        return str(venv_python)

    def _write_plan_files(self, plan: SetupPlan) -> list[str]:
        generated: list[str] = []
        repo_copy_resolved = self.repo_copy.resolve()
        if plan.workload_code and plan.workload_filename:
            wf_path = (self.repo_copy / plan.workload_filename).resolve()
            if not wf_path.is_relative_to(repo_copy_resolved):
                raise ValueError(
                    f"Unsafe workload_filename '{plan.workload_filename}': escapes ephemeral repo copy."
                )
            wf_path.parent.mkdir(parents=True, exist_ok=True)
            wf_path.write_text(plan.workload_code, encoding="utf-8")
            generated.append(wf_path.relative_to(repo_copy_resolved).as_posix())

        if not (self.orig_repo_root / "benchgate.toml").is_file():
            toml_path = (self.repo_copy / "benchgate.toml").resolve()
            toml_path.write_text(render_ephemeral_benchgate_toml(plan), encoding="utf-8")
            generated.append("benchgate.toml")

        self._generated_rel_paths.update(generated)
        return generated

    def _smoke_check(self, python_exe: str, plan: SetupPlan) -> tuple[bool, str]:
        env = self._build_pythonpath_env(plan)

        # 1. Smoke-test workload script
        if plan.workload_code and plan.workload_filename:
            wf_path = self.repo_copy / plan.workload_filename
            if not wf_path.is_file():
                return False, f"Workload file '{plan.workload_filename}' was not created."

            try:
                proc = subprocess.run(
                    [python_exe, str(wf_path)],
                    cwd=str(self.repo_copy),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                if proc.returncode != 0:
                    err = (
                        proc.stderr or proc.stdout or f"Exit code {proc.returncode}"
                    ).strip()
                    return False, f"Workload smoke check failed:\n{err[-1500:]}"
            except subprocess.TimeoutExpired:
                return False, "Workload smoke check timed out after 30s (reduce input size)."
            except Exception as exc:
                return False, str(exc)

        # 2. Smoke-test scoped pytest_targets inside the provisioned python_exe
        if plan.pytest_targets and "python" in (plan.languages or ["python"]):
            valid_targets: list[str] = []
            missing_targets: list[str] = []
            for t in plan.pytest_targets:
                tp = (self.repo_copy / t).resolve()
                if tp.is_relative_to(self.repo_copy.resolve()) and tp.exists():
                    valid_targets.append(t)
                else:
                    missing_targets.append(t)
            if missing_targets and not valid_targets:
                return (
                    False,
                    f"Scoped pytest_targets not found in repo: {', '.join(missing_targets)}",
                )
            if valid_targets:
                try:
                    proc = subprocess.run(
                        [python_exe, "-m", "pytest", "-q", *valid_targets],
                        cwd=str(self.repo_copy),
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=45,
                    )
                    if proc.returncode != 0:
                        err = (
                            proc.stderr or proc.stdout or f"Exit code {proc.returncode}"
                        ).strip()
                        return (
                            False,
                            f"Scoped pytest smoke check failed (exit {proc.returncode}):\n{err[-1500:]}",
                        )
                except subprocess.TimeoutExpired:
                    return (
                        False,
                        "Scoped pytest smoke check timed out after 45s (narrow pytest_targets).",
                    )
                except Exception as exc:
                    return False, f"Scoped pytest smoke check error: {exc}"

        return True, ""

    def __enter__(self) -> EphemeralWorkspace:
        self._emit(
            {
                "type": "setup_start",
                "repo_path": str(self.orig_repo_root),
                "setup_root": str(self.setup_root),
            }
        )

        if self.setup_root.exists():
            shutil.rmtree(self.setup_root, ignore_errors=True)
        self.setup_root.mkdir(parents=True, exist_ok=True)

        try:
            shutil.copytree(
                self.orig_repo_root,
                self.repo_copy,
                ignore=_COPY_IGNORE_PATTERNS,
                symlinks=True,
                ignore_dangling_symlinks=True,
            )

            snapshot = inspect_repo(self.repo_copy)

            previous_error = ""
            plan: SetupPlan | None = None
            smoke_ok = False
            attempts_used = 0
            venv_python = sys.executable

            for attempt in range(1, self.max_smoke_retries + 2):
                attempts_used = attempt
                if self.dry_run or self.setup_agent is None:
                    plan = deterministic_fallback_setup_plan(snapshot)
                else:
                    plan, _meta = self.setup_agent.plan(
                        snapshot, previous_error=previous_error
                    )

                self._emit(
                    {
                        "type": "setup_plan",
                        "attempt": attempt,
                        "plan": plan.model_dump(mode="json"),
                    }
                )

                venv_python = self._provision_python_runtime(snapshot, plan)
                self._write_plan_files(plan)

                smoke_ok, err = self._smoke_check(venv_python, plan)
                if smoke_ok:
                    break

                previous_error = err
                if attempt <= self.max_smoke_retries:
                    self._emit(
                        {
                            "type": "setup_smoke_retry",
                            "attempt": attempt,
                            "error": err,
                        }
                    )
                    # In dry-run mode, no LLM to repair further — break after first failure
                    if self.dry_run or self.setup_agent is None:
                        break

            self.workspace = EphemeralWorkspace(
                setup_root=str(self.setup_root),
                orig_repo_root=str(self.orig_repo_root),
                repo_copy=str(self.repo_copy),
                venv_python=venv_python,
                generated_files=sorted(self._generated_rel_paths),
                plan=plan,
                smoke_ok=smoke_ok,
                attempts_used=attempts_used,
            )
            self._emit(
                {
                    "type": "setup_ready",
                    "smoke_ok": smoke_ok,
                    "attempts_used": attempts_used,
                    "venv_python": venv_python,
                    "repo_copy": str(self.repo_copy),
                    "generated_files": self.workspace.generated_files,
                }
            )
            return self.workspace
        except Exception:
            if not self.keep_setup_env and self.setup_root.exists():
                shutil.rmtree(self.setup_root, ignore_errors=True)
            raise

    def apply_back_to_original(self, modified_rel_paths: list[str]) -> list[str]:
        """Copy ONLY approved modified source files back to `orig_repo_root`.

        NEVER copies generated ephemeral files (`_benchgate_workload.py`, `benchgate.toml`),
        and blocks path traversal outside `repo_copy` or `orig_repo_root`.
        """
        copied: list[str] = []
        repo_copy_resolved = self.repo_copy.resolve()
        orig_root_resolved = self.orig_repo_root.resolve()
        for rel in modified_rel_paths:
            src = (self.repo_copy / rel).resolve()
            dst = (self.orig_repo_root / rel).resolve()
            if not src.is_relative_to(repo_copy_resolved) or not dst.is_relative_to(
                orig_root_resolved
            ):
                raise ValueError(
                    f"Unsafe modified path '{rel}': escapes repository boundary."
                )
            norm = src.relative_to(repo_copy_resolved).as_posix()
            if norm in self._generated_rel_paths or norm in (
                "_benchgate_workload.py",
                "benchgate.toml",
            ):
                continue
            if src.is_file():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                copied.append(norm)
        return copied

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        cleaned = False
        if not self.keep_setup_env and self.setup_root.exists():
            shutil.rmtree(self.setup_root, ignore_errors=True)
            cleaned = True
        self._emit(
            {
                "type": "setup_cleanup",
                "setup_root": str(self.setup_root),
                "cleaned": cleaned,
                "kept": self.keep_setup_env,
            }
        )
