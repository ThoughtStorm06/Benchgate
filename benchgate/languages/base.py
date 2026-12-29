"""Pluggable LanguageAdapter base classes and LanguageRegistry."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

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


@dataclass
class SandboxPatchResult:
    """Result of applying a candidate patch inside an isolated sandbox."""

    sandbox_root: Path
    patched_file: Path
    unified_diff: str
    syntax_ok: bool
    error: str = ""


class LanguageAdapter(ABC):
    """Abstract interface for a language backend (Python, C, C++, ...)."""

    language: str
    extensions: tuple[str, ...] = ()

    @abstractmethod
    def index_file(
        self,
        file_path: Path,
        repo_root: Path,
        file_hash: str,
    ) -> tuple[list[str], list[SymbolCard]]:
        """Parse a single source file and return (imports, symbol_cards)."""

    @abstractmethod
    def discover(
        self,
        repo_root: Path,
        entrypoint: str | None = None,
    ) -> list[ProfiledHotspot]:
        """Discover candidate hotspots in a repository."""

    @abstractmethod
    def slice_function(self, spec: HotspotSpec) -> SliceResult:
        """Extract only the target function span and compute token savings."""

    @abstractmethod
    def patch_sandbox(
        self,
        spec: HotspotSpec,
        proposed_code: str,
        sandbox_root: Path,
    ) -> SandboxPatchResult:
        """Copy required files to sandbox_root, swap only target function, and syntax-check."""

    @abstractmethod
    def sanitize(
        self,
        spec: HotspotSpec,
        sandbox_root: Path,
        edge_cases: list[EdgeCase] | None = None,
    ) -> SanitizerResult:
        """Run static and/or runtime safety & memory sanitizers against sandbox_root."""

    @abstractmethod
    def benchmark_baseline(
        self,
        spec: HotspotSpec,
        runs: int = 50,
        warmup: int = 5,
        snapshot_path: Path | None = None,
    ) -> BenchmarkMetrics:
        """Profile baseline implementation in an isolated subprocess."""

    @abstractmethod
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
    ) -> tuple[BenchmarkMetrics | None, GateResult]:
        """Run sanitizer, differential verification, edge cases, optional tests, and timing."""

    @abstractmethod
    def commit_patch(self, spec: HotspotSpec, sandbox_root: Path) -> Path:
        """Copy the verified patched file from sandbox_root back to the repository."""

    def reset_baseline(self, repo_root: Path) -> list[str]:
        """Restore baseline files if `_baseline/` backups exist. Returns restored rel paths."""
        return []


class LanguageRegistry:
    """Registry mapping language names and file extensions to LanguageAdapters."""

    def __init__(self) -> None:
        self._by_language: dict[str, LanguageAdapter] = {}
        self._by_ext: dict[str, LanguageAdapter] = {}

    def register(self, adapter: LanguageAdapter) -> None:
        lang = adapter.language.lower()
        self._by_language[lang] = adapter
        for ext in adapter.extensions:
            norm = ext.lower() if ext.startswith(".") else f".{ext.lower()}"
            self._by_ext[norm] = adapter

    def for_language(self, language: str) -> LanguageAdapter:
        key = language.lower()
        if key not in self._by_language:
            available = ", ".join(sorted(self._by_language))
            raise KeyError(
                f"No LanguageAdapter registered for language '{language}'. Available: {available}"
            )
        return self._by_language[key]

    def for_path(self, path: str | Path) -> LanguageAdapter | None:
        ext = Path(path).suffix.lower()
        return self._by_ext.get(ext)

    def all_adapters(self) -> list[LanguageAdapter]:
        return list(self._by_language.values())

    def supported_languages(self) -> list[str]:
        return list(self._by_language.keys())


def default_registry() -> LanguageRegistry:
    """Create a LanguageRegistry pre-populated with Python, C, and C++ adapters."""
    from benchgate.languages.c_cpp_adapter import CAdapter, CppAdapter
    from benchgate.languages.python_adapter import PythonAdapter

    reg = LanguageRegistry()
    reg.register(PythonAdapter())
    reg.register(CAdapter())
    reg.register(CppAdapter())
    return reg
