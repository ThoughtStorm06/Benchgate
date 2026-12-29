"""Harness configuration loader merging `<repo>/benchgate.toml` with `RunConfig`."""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

from benchgate.agents.routing import resolve_all_models
from benchgate.models import RunConfig


def load_repo_toml(repo_path: str | Path) -> dict[str, Any]:
    """Load `<repo>/benchgate.toml` if present, otherwise return `{}`."""
    toml_path = Path(repo_path) / "benchgate.toml"
    if not toml_path.is_file():
        return {}
    with toml_path.open("rb") as f:
        return tomllib.load(f)


def resolve_run_config(config: RunConfig) -> tuple[RunConfig, dict[str, Any]]:
    """Merge `<repo>/benchgate.toml` defaults into `RunConfig` without overriding explicit settings.

    Also supports single-file `repo_path` (e.g. `path/to/algo.py` or `order_rollup.c`),
    automatically scoping `repo_path` to its parent directory, language to that file's
    adapter, and targets to functions defined in that file when no explicit target is set.

    Returns `(resolved_config, raw_repo_toml)`.
    """
    raw_path = Path(config.repo_path).expanduser().resolve()
    single_file: Path | None = None
    if raw_path.is_file():
        single_file = raw_path
        repo_root = raw_path.parent
    else:
        repo_root = raw_path

    raw = load_repo_toml(repo_root)

    updates: dict[str, Any] = {}
    if single_file is not None:
        updates["repo_path"] = str(repo_root)
        from benchgate.languages.base import default_registry

        reg = default_registry()
        adapter = reg.for_path(single_file)
        if adapter is not None:
            updates["languages"] = [adapter.language]
            if not config.targets:
                _, cards = adapter.index_file(single_file, repo_root, "")
                fn_targets = [
                    f"{single_file.name}:{c.name}"
                    for c in cards
                    if c.kind == "function" and not c.name.startswith("_") and c.name != "main"
                ]
                if fn_targets:
                    updates["targets"] = fn_targets[:5]

    project_cfg = raw.get("project") if isinstance(raw.get("project"), dict) else {}
    bench_cfg = raw.get("benchmark") if isinstance(raw.get("benchmark"), dict) else {}

    if not config.entrypoint:
        ep = project_cfg.get("entrypoint") or raw.get("entrypoint")
        if isinstance(ep, str) and ep.strip():
            updates["entrypoint"] = ep.strip()

    if not config.languages:
        langs = project_cfg.get("languages") or raw.get("languages")
        if isinstance(langs, list) and langs:
            updates["languages"] = [str(x).lower() for x in langs]

    # Resolve full role -> model mapping respecting precedence
    resolved_models = resolve_all_models(
        overrides=config.role_models,
        repo_path=repo_root,
    )
    updates["role_models"] = resolved_models

    # Apply benchmark defaults from toml only if explicitly set in toml and user kept defaults
    if isinstance(bench_cfg.get("min_p99_improvement_pct"), (int, float)):
        if config.min_p99_improvement_pct == 5.0:
            updates["min_p99_improvement_pct"] = float(bench_cfg["min_p99_improvement_pct"])

    merged = config.model_copy(update=updates)
    return merged, raw
