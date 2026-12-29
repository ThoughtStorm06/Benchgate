"""BenchGate: Deterministic polyglot performance & tail-latency CI gatekeeper."""

from __future__ import annotations

import os
import sys
from pathlib import Path

__version__ = "0.1.0"
BENCHGATE_PACKAGE_DIR = Path(__file__).resolve().parent
BENCHGATE_SOURCE_ROOT = BENCHGATE_PACKAGE_DIR.parent


def sanitize_venv_sys_path() -> list[str]:
    """Remove external site-packages/dist-packages injected via host PYTHONPATH when running inside a venv."""
    if sys.prefix == sys.base_prefix:
        return []
    venv_prefix = Path(sys.prefix).resolve()
    removed: list[str] = []
    cleaned: list[str] = []
    for entry in sys.path:
        if not entry:
            cleaned.append(entry)
            continue
        try:
            resolved = Path(entry).resolve()
        except OSError:
            cleaned.append(entry)
            continue
        if ("site-packages" in resolved.parts or "dist-packages" in resolved.parts) and not resolved.is_relative_to(venv_prefix):
            removed.append(entry)
            continue
        cleaned.append(entry)
    if removed:
        sys.path[:] = cleaned
    return removed


sanitize_venv_sys_path()


def get_user_config_dir() -> Path:
    """Return BenchGate's per-user configuration directory."""
    raw = os.environ.get("BENCHGATE_CONFIG_DIR", "").strip()
    if raw:
        return Path(raw).expanduser()
    return (Path.home() / ".config" / "benchgate").expanduser()


def get_user_env_file() -> Path:
    """Return the per-user global `.env` file (`~/.config/benchgate/.env`)."""
    return get_user_config_dir() / ".env"


def load_benchgate_env() -> list[str]:
    """Load `.env` files in precedence order without overwriting existing env vars.

    Precedence:
    1. `Path.cwd() / ".env"`
    2. `get_user_env_file()` (`~/.config/benchgate/.env`)
    3. `BENCHGATE_SOURCE_ROOT / ".env"` (when source checkout has `pyproject.toml`)
    """
    from dotenv import load_dotenv

    candidates: list[Path] = [
        Path.cwd() / ".env",
        get_user_env_file(),
    ]
    if (BENCHGATE_SOURCE_ROOT / "pyproject.toml").is_file():
        candidates.append(BENCHGATE_SOURCE_ROOT / ".env")

    loaded: list[str] = []
    seen: set[Path] = set()
    for path in candidates:
        try:
            resolved = path.expanduser().resolve()
        except OSError:
            continue
        if resolved in seen or not resolved.is_file():
            continue
        seen.add(resolved)
        load_dotenv(dotenv_path=resolved, override=False)
        loaded.append(str(resolved))
    return loaded


def resolve_repo_input_path(repo_arg: str | Path) -> Path:
    """Resolve a user-supplied repo/file path, falling back to bundled demos in source root."""
    raw = str(repo_arg).strip() or "."
    cand = Path(raw).expanduser()
    if cand.exists():
        return cand.resolve()
    if not cand.is_absolute():
        bundled = BENCHGATE_SOURCE_ROOT / raw
        if bundled.exists():
            return bundled.resolve()
    return cand.resolve()


from benchgate.models import (
    AttemptRecord,
    BenchmarkMetrics,
    EdgeCase,
    EphemeralWorkspace,
    GateResult,
    HotspotResult,
    HotspotSpec,
    Language,
    ProfiledHotspot,
    RepoSnapshot,
    RoleName,
    RunConfig,
    SanitizerResult,
    SessionReport,
    SetupCandidateTarget,
    SetupPlan,
    SliceResult,
    SymbolCard,
)

__all__ = [
    "__version__",
    "BENCHGATE_PACKAGE_DIR",
    "BENCHGATE_SOURCE_ROOT",
    "sanitize_venv_sys_path",
    "get_user_config_dir",
    "get_user_env_file",
    "load_benchgate_env",
    "resolve_repo_input_path",
    "AttemptRecord",
    "BenchmarkMetrics",
    "EdgeCase",
    "EphemeralWorkspace",
    "GateResult",
    "HotspotResult",
    "HotspotSpec",
    "Language",
    "ProfiledHotspot",
    "RepoSnapshot",
    "RoleName",
    "RunConfig",
    "SanitizerResult",
    "SessionReport",
    "SetupCandidateTarget",
    "SetupPlan",
    "SliceResult",
    "SymbolCard",
]
