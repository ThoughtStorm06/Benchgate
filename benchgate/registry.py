"""Hotspot registry: declarative benchgate.toml loader + dynamic target resolution for any repository."""

from __future__ import annotations

import tomllib
from pathlib import Path

from benchgate.languages.base import LanguageRegistry, default_registry
from benchgate.memory import CodebaseMemory
from benchgate.models import HotspotSpec, ProfiledHotspot


def load_toml_targets(repo_root: Path) -> list[HotspotSpec]:
    """Load hotspot specs declaratively from `<repo_root>/benchgate.toml` if present."""
    toml_path = Path(repo_root).resolve() / "benchgate.toml"
    if not toml_path.exists():
        return []
    data = tomllib.loads(toml_path.read_text(encoding="utf-8"))
    project_cfg = data.get("project", {})
    default_pythonpath = [str(p) for p in project_cfg.get("pythonpath", []) if p]
    default_pytest_targets = [str(p) for p in project_cfg.get("pytest_targets", []) if p]
    raw_targets = data.get("targets", [])
    specs: list[HotspotSpec] = []
    root_str = str(Path(repo_root).resolve())
    for item in raw_targets:
        name = item.get("symbol") or item.get("name")
        file_path = item.get("file") or item.get("file_path")
        language = item.get("language", "python")
        if not name or not file_path:
            continue
        eq = item.get("comparison_mode") or item.get("equivalence") or "exact"
        if eq == "json":
            eq = "json_equal"
        elif eq == "exact" and item.get("track_sql_queries"):
            eq = "exact_records"
        max_sql = item.get("max_sql_queries")
        if max_sql is None and item.get("track_sql_queries"):
            max_sql = 5
        bench_cmd = (
            item.get("bench_command")
            or item.get("bench_args")
            or project_cfg.get("bench_command")
            or project_cfg.get("bench_args")
        )
        t_pythonpath = [str(p) for p in item.get("pythonpath", []) if p] or list(default_pythonpath)
        t_pytest = [str(p) for p in item.get("pytest_targets", []) if p] or list(default_pytest_targets)
        specs.append(
            HotspotSpec(
                name=name,
                file_path=file_path,
                language=language,
                repo_root=root_str,
                input_factory=item.get("input_factory"),
                bench_command=bench_cmd,
                comparison_mode=eq,
                max_sql_queries=max_sql,
                description=item.get("description", ""),
                pytest_targets=t_pytest,
                pythonpath=t_pythonpath,
            )
        )
    return specs


def builtin_demo_hotspots(repo_root: Path | str = "shop_metrics_demo") -> list[HotspotSpec]:
    """Backwards-compatible alias delegating declaratively to `<repo_root>/benchgate.toml`."""
    return load_toml_targets(Path(repo_root).resolve())


def resolve_targets(
    repo_root: Path | str,
    targets: list[str] | None = None,
    languages: list[str] | None = None,
    registry: LanguageRegistry | None = None,
    memory: CodebaseMemory | None = None,
    discovered: list[ProfiledHotspot] | None = None,
    max_auto_targets: int = 5,
) -> list[HotspotSpec]:
    """Resolve HotspotSpecs for any repository (benchgate.toml, explicit targets, or CodebaseMemory)."""
    root = Path(repo_root).resolve()
    reg = registry or default_registry()
    lang_filter = {l.lower() for l in languages} if languages else None

    # 1. Load declarative targets from <repo_root>/benchgate.toml if present
    known_specs = load_toml_targets(root)
    by_name = {s.name: s for s in known_specs}
    by_key = {s.target_key: s for s in known_specs}

    # 2. If explicit targets requested, resolve each (manifest name, rel/file:func, or memory lookup)
    if targets:
        resolved: list[HotspotSpec] = []
        for raw in targets:
            t = raw.strip()
            if not t:
                continue
            if t in by_key:
                resolved.append(by_key[t])
                continue
            if t in by_name:
                resolved.append(by_name[t])
                continue
            if ":" in t and not t.startswith(":"):
                maybe_file, maybe_func = t.split(":", 1)
                if (root / maybe_file).exists() or "." in Path(maybe_file).name:
                    adapter = reg.for_path(maybe_file)
                    lang = adapter.language if adapter else "python"
                    resolved.append(
                        HotspotSpec(
                            name=maybe_func,
                            file_path=maybe_file,
                            language=lang,
                            repo_root=str(root),
                            comparison_mode="exact",
                        )
                    )
                    continue
            mem = memory or CodebaseMemory(root)
            card = mem.get_symbol_card(t)
            if card is not None:
                resolved.append(
                    HotspotSpec(
                        name=card.name,
                        file_path=card.file_path,
                        language=card.language,
                        repo_root=str(root),
                        comparison_mode="exact",
                    )
                )
                continue
            raise ValueError(
                f"Could not resolve target '{t}' in {root}. "
                f"Use a manifest target name, indexed symbol name, or 'rel/file:func_name'."
            )
        if lang_filter:
            resolved = [s for s in resolved if s.language.lower() in lang_filter]
        return resolved

    # 3. No explicit targets: return manifest targets filtered by language
    if known_specs:
        if lang_filter:
            return [s for s in known_specs if s.language.lower() in lang_filter]
        return known_specs

    # 4. Arbitrary repo without benchgate.toml: prioritize top discovered hotspots, else bounded memory fallback
    if discovered:
        disc_specs: list[HotspotSpec] = []
        seen_keys: set[str] = set()
        for h in discovered:
            if lang_filter and h.language.lower() not in lang_filter:
                continue
            key = f"{h.file_path}:{h.name}"
            if key in seen_keys:
                continue
            seen_keys.add(key)
            disc_specs.append(
                HotspotSpec(
                    name=h.name,
                    file_path=h.file_path,
                    language=h.language,
                    repo_root=str(root),
                    comparison_mode="exact",
                )
            )
            if len(disc_specs) >= max(1, max_auto_targets):
                break
        if disc_specs:
            return disc_specs

    mem = memory or CodebaseMemory(root)
    if mem.get_summary()["total_symbols"] == 0:
        mem.sync(reg)
    specs: list[HotspotSpec] = []
    for card in mem.find_symbols():
        if card.kind != "function":
            continue
        if card.name == "main" or card.name.startswith("_"):
            continue
        if card.file_path.startswith("tests/") or "/tests/" in card.file_path:
            continue
        if lang_filter and card.language.lower() not in lang_filter:
            continue
        specs.append(
            HotspotSpec(
                name=card.name,
                file_path=card.file_path,
                language=card.language,
                repo_root=str(root),
                comparison_mode="exact",
            )
        )
        if len(specs) >= max(1, max_auto_targets):
            break
    return specs
