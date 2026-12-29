"""Persistent incremental codebase memory for BenchGate."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from benchgate.languages.base import LanguageRegistry, default_registry
from benchgate.models import EdgeCase, SymbolCard

IGNORED_DIRS: frozenset[str] = frozenset(
    {
        ".venv",
        "venv",
        ".git",
        "__pycache__",
        ".benchgate",
        "_baseline",
        "node_modules",
        ".benchgate_runs",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "build",
        "dist",
    }
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class CodebaseMemory:
    """Incremental symbol, call-graph, edge-case, and history store per repository.

    Persists under ``<repo_root>/.benchgate/memory/``:
    - ``index.json``: file metadata + sha256 hashes for incremental sync
    - ``symbols.json``: AST/brace-sliced SymbolCards keyed by ``rel_path:name``
    - ``edge_cases.json``: built-in & synthesized differential edge cases per target
    - ``history.jsonl``: append-only log of optimization attempts & verified speedups
    """

    def __init__(self, repo_root: Path | str, max_lookups: int = 8) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.memory_dir = self.repo_root / ".benchgate" / "memory"
        self.index_path = self.memory_dir / "index.json"
        self.symbols_path = self.memory_dir / "symbols.json"
        self.edge_cases_path = self.memory_dir / "edge_cases.json"
        self.history_path = self.memory_dir / "history.jsonl"

        self.max_lookups = max_lookups
        self.lookups: list[str] = []

        self._index: dict[str, dict[str, Any]] = {}
        self._symbols: dict[str, SymbolCard] = {}
        self._short_name_index: dict[str, list[str]] = {}
        self._edge_cases: dict[str, list[EdgeCase]] = {}

        self._load()

    def _ensure_dir(self) -> None:
        self.memory_dir.mkdir(parents=True, exist_ok=True)

    def _load(self) -> None:
        if self.index_path.exists():
            try:
                self._index = json.loads(self.index_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                self._index = {}

        if self.symbols_path.exists():
            try:
                raw = json.loads(self.symbols_path.read_text(encoding="utf-8"))
                self._symbols = {k: SymbolCard.model_validate(v) for k, v in raw.items()}
            except (json.JSONDecodeError, OSError, ValueError):
                self._symbols = {}

        if self.edge_cases_path.exists():
            try:
                raw = json.loads(self.edge_cases_path.read_text(encoding="utf-8"))
                self._edge_cases = {
                    k: [EdgeCase.model_validate(item) for item in items]
                    for k, items in raw.items()
                }
            except (json.JSONDecodeError, OSError, ValueError):
                self._edge_cases = {}

        self._rebuild_short_index()

    def _rebuild_short_index(self) -> None:
        idx: dict[str, list[str]] = {}
        for key, card in self._symbols.items():
            idx.setdefault(card.name, []).append(key)
        self._short_name_index = idx

    def _save_index_and_symbols(self) -> None:
        self._ensure_dir()
        self.index_path.write_text(
            json.dumps(self._index, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        serialized_symbols = {
            k: card.model_dump(mode="json") for k, card in sorted(self._symbols.items())
        }
        self.symbols_path.write_text(
            json.dumps(serialized_symbols, indent=2),
            encoding="utf-8",
        )

    def _save_edge_cases(self) -> None:
        self._ensure_dir()
        serialized = {
            k: [ec.model_dump(mode="json") for ec in cases]
            for k, cases in sorted(self._edge_cases.items())
        }
        self.edge_cases_path.write_text(
            json.dumps(serialized, indent=2),
            encoding="utf-8",
        )

    def sync(self, registry: LanguageRegistry | None = None) -> dict[str, Any]:
        """Incrementally index repository files; re-parse only new or changed files."""
        reg = registry or default_registry()
        now_iso = datetime.now(timezone.utc).isoformat()

        seen_files: set[str] = set()
        indexed_count = 0
        skipped_count = 0

        for dirpath, dirnames, filenames in os.walk(self.repo_root):
            dirnames[:] = sorted(
                d for d in dirnames if d not in IGNORED_DIRS and not d.endswith(".egg-info")
            )
            for fname in sorted(filenames):
                full_path = Path(dirpath) / fname
                adapter = reg.for_path(full_path)
                if adapter is None:
                    continue

                rel_path = full_path.relative_to(self.repo_root).as_posix()
                seen_files.add(rel_path)

                file_hash = _sha256_file(full_path)
                existing = self._index.get(rel_path)
                if existing and existing.get("sha256") == file_hash:
                    skipped_count += 1
                    continue

                # Remove stale symbols for this file before re-indexing
                prefix = f"{rel_path}:"
                for stale_key in [k for k in self._symbols if k.startswith(prefix)]:
                    del self._symbols[stale_key]

                imports, cards = adapter.index_file(full_path, self.repo_root, file_hash)
                symbol_keys: list[str] = []
                for card in cards:
                    key = f"{rel_path}:{card.name}"
                    self._symbols[key] = card
                    symbol_keys.append(key)

                self._index[rel_path] = {
                    "sha256": file_hash,
                    "language": adapter.language,
                    "imports": imports,
                    "symbols": symbol_keys,
                    "updated_at": now_iso,
                }
                indexed_count += 1

        # Prune deleted files
        removed_count = 0
        for tracked in list(self._index.keys()):
            if tracked not in seen_files:
                prefix = f"{tracked}:"
                for stale_key in [k for k in self._symbols if k.startswith(prefix)]:
                    del self._symbols[stale_key]
                del self._index[tracked]
                removed_count += 1

        self._rebuild_short_index()
        self._save_index_and_symbols()

        lang_counts: dict[str, int] = {}
        for meta in self._index.values():
            lang = meta.get("language", "unknown")
            lang_counts[lang] = lang_counts.get(lang, 0) + 1

        return {
            "repo_root": str(self.repo_root),
            "indexed": indexed_count,
            "skipped": skipped_count,
            "removed": removed_count,
            "total_files": len(self._index),
            "total_symbols": len(self._symbols),
            "languages": lang_counts,
        }

    def reset_lookup_budget(self, max_lookups: int | None = None) -> None:
        """Reset per-attempt lookup counter and telemetry list."""
        if max_lookups is not None:
            self.max_lookups = max_lookups
        self.lookups = []

    def get_symbol_card(self, name_or_key: str) -> SymbolCard | None:
        """O(1) SymbolCard retrieval by full key (`rel_path:name`) or short symbol name."""
        key = name_or_key.strip()
        if key in self._symbols:
            return self._symbols[key]
        candidates = self._short_name_index.get(key)
        if candidates:
            # Prefer non-test source files when multiple short names exist
            non_test = [c for c in candidates if "/tests/" not in c and not c.startswith("tests/")]
            chosen = non_test[0] if non_test else candidates[0]
            return self._symbols.get(chosen)
        # Fallback: suffix match for dotted/method names like Class.method
        if "." in key:
            short = key.rsplit(".", 1)[-1]
            candidates = self._short_name_index.get(short)
            if candidates:
                return self._symbols.get(candidates[0])
        return None

    def get_symbol(self, name: str, max_chars: int = 4000) -> str:
        """Bounded O(1) symbol lookup for LLM agents — never dumps entire files."""
        if len(self.lookups) >= self.max_lookups:
            return (
                f"[lookup budget exceeded: max {self.max_lookups} get_symbol calls reached; "
                f"already fetched: {', '.join(self.lookups)}]"
            )
        self.lookups.append(name)
        card = self.get_symbol_card(name)
        if card is None:
            available = sorted(self._short_name_index.keys())[:25]
            return (
                f"Symbol '{name}' not found in CodebaseMemory. "
                f"Sample indexed symbols: {', '.join(available)}"
            )

        lines = [
            f"# Symbol: {card.name} ({card.kind}, {card.language})",
            f"# File: {card.file_path}:{card.lineno}-{card.end_lineno}",
            f"# Signature: {card.signature}",
        ]
        if card.calls:
            lines.append(f"# Calls: {', '.join(card.calls[:15])}")
        if card.constants:
            lines.append(f"# Constants: {', '.join(card.constants[:15])}")
        if card.use_cases:
            lines.append(f"# Use Cases: {'; '.join(card.use_cases[:5])}")
        lines.append("")
        lines.append(card.source)
        rendered = "\n".join(lines)
        if len(rendered) > max_chars:
            rendered = rendered[: max_chars - 24] + "\n... [truncated]"
        return rendered

    def find_symbols(
        self,
        query: str = "",
        language: str | None = None,
    ) -> list[SymbolCard]:
        """Search indexed symbols by optional substring and language."""
        q = query.lower().strip()
        results: list[SymbolCard] = []
        for card in self._symbols.values():
            if language and card.language.lower() != language.lower():
                continue
            if q and q not in card.name.lower() and q not in card.file_path.lower():
                continue
            results.append(card)
        return sorted(results, key=lambda c: (c.file_path, c.lineno))

    def get_file_imports(self, rel_path: str) -> list[str]:
        meta = self._index.get(rel_path)
        if not meta:
            return []
        return list(meta.get("imports", []))

    def get_edge_cases(self, target_key: str) -> list[EdgeCase]:
        return list(self._edge_cases.get(target_key, []))

    def save_edge_cases(self, target_key: str, cases: list[EdgeCase]) -> None:
        self._edge_cases[target_key] = list(cases)
        self._save_edge_cases()

    def record_history(self, entry: dict[str, Any]) -> None:
        self._ensure_dir()
        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            **entry,
        }
        with self.history_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, default=str) + "\n")

    def get_history(self, limit: int = 50) -> list[dict[str, Any]]:
        if not self.history_path.exists():
            return []
        lines = self.history_path.read_text(encoding="utf-8").splitlines()
        out: list[dict[str, Any]] = []
        for line in lines[-limit:]:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return out

    def get_summary(self) -> dict[str, Any]:
        """Structured snapshot for CLI `benchgate index` & Web UI Memory Inspector."""
        call_graph: dict[str, list[str]] = {}
        symbols_list: list[dict[str, Any]] = []
        for key, card in sorted(self._symbols.items()):
            call_graph[key] = card.calls
            symbols_list.append(card.model_dump(mode="json"))

        edge_cases_map = {
            k: [ec.model_dump(mode="json") for ec in cases]
            for k, cases in sorted(self._edge_cases.items())
        }

        return {
            "repo_root": str(self.repo_root),
            "memory_dir": str(self.memory_dir),
            "total_files": len(self._index),
            "total_symbols": len(self._symbols),
            "total_edge_cases": sum(len(v) for v in self._edge_cases.values()),
            "files": self._index,
            "symbols": symbols_list,
            "call_graph": call_graph,
            "edge_cases": edge_cases_map,
            "recent_history": self.get_history(limit=20),
        }
