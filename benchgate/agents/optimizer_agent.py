"""Optimizer Agent wrapper (default model: gemini-helium, bound to get_symbol)."""

from __future__ import annotations

import re
import threading
from pathlib import Path
from typing import Any, Callable

from benchgate.agents.factory import (
    AgentInvocationResult,
    build_agent_bundle,
    run_adk_agent_async,
    run_adk_agent_sync,
)
from benchgate.models import BenchmarkMetrics, HotspotSpec, SliceResult

_FENCE_RE = re.compile(r"```(?:python|py|c|cpp|c\+\+)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_code_block(raw_text: str) -> str:
    """Strip Markdown fences if the LLM wrapped the optimized function."""
    matches = _FENCE_RE.findall(raw_text)
    if matches:
        return matches[0].strip()
    return raw_text.strip()


class _CachedMemoryProxy:
    """Wraps `CodebaseMemory` with a thread-safe cross-retry symbol cache."""

    def __init__(
        self,
        memory: Any,
        cache: dict[str, str],
        lock: threading.Lock | None = None,
    ) -> None:
        self._memory = memory
        self._cache = cache
        self._lock = lock

    def get_symbol(self, name: str, max_chars: int = 4000) -> str:
        key = name.strip()
        if self._lock is not None:
            with self._lock:
                if key in self._cache:
                    return self._cache[key]
                if self._memory is None:
                    return f"Symbol '{name}' unavailable (no CodebaseMemory attached)."
                result = str(self._memory.get_symbol(name, max_chars=max_chars))
                self._cache[key] = result
                return result
        if key in self._cache:
            return self._cache[key]
        if self._memory is None:
            return f"Symbol '{name}' unavailable (no CodebaseMemory attached)."
        result = str(self._memory.get_symbol(name, max_chars=max_chars))
        self._cache[key] = result
        return result


class OptimizerAgent:
    """Generates refactored hotspot code using language-specific prompts & `get_symbol`."""

    role = "optimizer"

    def __init__(
        self,
        *,
        overrides: dict[str, str] | None = None,
        repo_path: str | Path | None = None,
        memory: Any = None,
    ) -> None:
        self.overrides = overrides or {}
        self.repo_path = repo_path
        self.memory = memory

    def _build(
        self,
        spec: HotspotSpec,
        slice_info: SliceResult,
        baseline: BenchmarkMetrics,
        diagnosis: str,
        previous_failure: str = "",
        on_symbol_lookup: Callable[[str], None] | None = None,
        direct_callees_context: str = "",
        symbol_cache: dict[str, str] | None = None,
        memory_lock: threading.Lock | None = None,
    ) -> tuple[Any, str, list[str], list[str]]:
        fetched: list[str] = []

        def _track(sym: str) -> None:
            fetched.append(sym)
            if on_symbol_lookup is not None:
                on_symbol_lookup(sym)

        effective_memory = (
            _CachedMemoryProxy(self.memory, symbol_cache, lock=memory_lock)
            if symbol_cache is not None
            else (
                _CachedMemoryProxy(self.memory, {}, lock=memory_lock)
                if memory_lock is not None
                else self.memory
            )
        )

        prompt_vars = {
            "func_name": spec.name,
            "file_path": spec.file_path,
            "language": spec.language,
            "imports_header": slice_info.imports_header or "(none)",
            "called_symbols": ", ".join(slice_info.called_symbols) or "(none)",
            "extracted_constants": ", ".join(slice_info.extracted_constants) or "(none)",
            "direct_callees_context": direct_callees_context or "(None pre-bundled.)",
            "p50_ms": f"{baseline.p50_ms:.3f}",
            "p90_ms": f"{baseline.p90_ms:.3f}",
            "p99_ms": f"{baseline.p99_ms:.3f}",
            "sql_query_count": (
                str(baseline.sql_query_count)
                if baseline.sql_query_count is not None
                else "N/A"
            ),
            "diagnosis": diagnosis or "(No prior diagnosis.)",
            "source_code": slice_info.source,
            "previous_failure": previous_failure or "(First attempt — no prior failure.)",
        }
        agent, model_name, skills, _ = build_agent_bundle(
            self.role,
            language=spec.language,
            code_context=slice_info.source,
            prompt_vars=prompt_vars,
            overrides=self.overrides,
            repo_path=self.repo_path,
            memory=effective_memory,
            on_symbol_lookup=_track,
        )
        return agent, model_name, [s.name for s in skills], fetched

    async def optimize_async(
        self,
        spec: HotspotSpec,
        slice_info: SliceResult,
        baseline: BenchmarkMetrics,
        diagnosis: str,
        previous_failure: str = "",
        on_symbol_lookup: Callable[[str], None] | None = None,
        direct_callees_context: str = "",
        symbol_cache: dict[str, str] | None = None,
        memory_lock: threading.Lock | None = None,
    ) -> AgentInvocationResult:
        agent, model_name, skill_names, fetched = self._build(
            spec,
            slice_info,
            baseline,
            diagnosis,
            previous_failure,
            on_symbol_lookup,
            direct_callees_context=direct_callees_context,
            symbol_cache=symbol_cache,
            memory_lock=memory_lock,
        )
        raw = await run_adk_agent_async(
            agent,
            f"Rewrite `{spec.name}` for maximum p99 speedup while guaranteeing 100% correctness. Return code only.",
        )
        return AgentInvocationResult(
            role=self.role,
            model_used=model_name,
            text=extract_code_block(raw),
            skills_used=skill_names,
            symbols_fetched=fetched,
        )

    def optimize(
        self,
        spec: HotspotSpec,
        slice_info: SliceResult,
        baseline: BenchmarkMetrics,
        diagnosis: str,
        previous_failure: str = "",
        on_symbol_lookup: Callable[[str], None] | None = None,
        direct_callees_context: str = "",
        symbol_cache: dict[str, str] | None = None,
        memory_lock: threading.Lock | None = None,
    ) -> AgentInvocationResult:
        agent, model_name, skill_names, fetched = self._build(
            spec,
            slice_info,
            baseline,
            diagnosis,
            previous_failure,
            on_symbol_lookup,
            direct_callees_context=direct_callees_context,
            symbol_cache=symbol_cache,
            memory_lock=memory_lock,
        )
        raw = run_adk_agent_sync(
            agent,
            f"Rewrite `{spec.name}` for maximum p99 speedup while guaranteeing 100% correctness. Return code only.",
        )
        return AgentInvocationResult(
            role=self.role,
            model_used=model_name,
            text=extract_code_block(raw),
            skills_used=skill_names,
            symbols_fetched=fetched,
        )
