"""Analyzer Agent wrapper (default model: gemini-4-neon)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from benchgate.agents.factory import (
    AgentInvocationResult,
    build_agent_bundle,
    run_adk_agent_async,
    run_adk_agent_sync,
)
from benchgate.models import BenchmarkMetrics, HotspotSpec, SliceResult


class AnalyzerAgent:
    """Diagnoses root-cause latency bottlenecks and correctness traps from a slice."""

    role = "analyzer"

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
        spec: HotspotSpec,
        slice_info: SliceResult,
        baseline: BenchmarkMetrics,
        previous_failure: str = "",
    ) -> tuple[Any, str, list[str]]:
        prompt_vars = {
            "func_name": spec.name,
            "file_path": spec.file_path,
            "language": spec.language,
            "token_savings_pct": f"{slice_info.token_savings_pct:.1f}",
            "called_symbols": ", ".join(slice_info.called_symbols) or "(none)",
            "extracted_constants": ", ".join(slice_info.extracted_constants) or "(none)",
            "p50_ms": f"{baseline.p50_ms:.3f}",
            "p90_ms": f"{baseline.p90_ms:.3f}",
            "p95_ms": f"{baseline.p95_ms:.3f}",
            "p99_ms": f"{baseline.p99_ms:.3f}",
            "sql_query_count": (
                str(baseline.sql_query_count)
                if baseline.sql_query_count is not None
                else "N/A"
            ),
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
        )
        return agent, model_name, [s.name for s in skills]

    async def diagnose_async(
        self,
        spec: HotspotSpec,
        slice_info: SliceResult,
        baseline: BenchmarkMetrics,
        previous_failure: str = "",
    ) -> AgentInvocationResult:
        agent, model_name, skill_names = self._build(
            spec, slice_info, baseline, previous_failure
        )
        text = await run_adk_agent_async(
            agent,
            f"Diagnose the bottleneck and correctness traps for `{spec.name}`.",
        )
        return AgentInvocationResult(
            role=self.role,
            model_used=model_name,
            text=text,
            skills_used=skill_names,
        )

    def diagnose(
        self,
        spec: HotspotSpec,
        slice_info: SliceResult,
        baseline: BenchmarkMetrics,
        previous_failure: str = "",
    ) -> AgentInvocationResult:
        agent, model_name, skill_names = self._build(
            spec, slice_info, baseline, previous_failure
        )
        text = run_adk_agent_sync(
            agent,
            f"Diagnose the bottleneck and correctness traps for `{spec.name}`.",
        )
        return AgentInvocationResult(
            role=self.role,
            model_used=model_name,
            text=text,
            skills_used=skill_names,
        )
