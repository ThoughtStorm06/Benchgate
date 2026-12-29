"""Reporter Agent wrapper (default model: gemini-4-neon)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from benchgate.agents.factory import (
    AgentInvocationResult,
    build_agent_bundle,
    run_adk_agent_async,
    run_adk_agent_sync,
)
from benchgate.models import HotspotResult


def _format_results_summary(results: list[HotspotResult]) -> str:
    if not results:
        return "(No hotspots processed.)"
    lines: list[str] = []
    for r in results:
        status = "ACCEPTED" if r.accepted else "REJECTED"
        base_p99 = r.baseline.p99_ms
        final_p99 = r.final_metrics.p99_ms if r.final_metrics else base_p99
        speedup = (base_p99 / final_p99) if final_p99 > 0 else 1.0
        sql_info = ""
        if r.baseline.sql_query_count is not None:
            patched_sql = (
                r.final_metrics.sql_query_count
                if r.final_metrics and r.final_metrics.sql_query_count is not None
                else r.baseline.sql_query_count
            )
            sql_info = f", SQL queries: {r.baseline.sql_query_count} -> {patched_sql}"
        traps = [
            f"Attempt {a.attempt}: {'; '.join(a.gate.failure_reasons)}"
            for a in r.attempts
            if not a.gate.passed
        ]
        trap_note = f" | Caught & healed: {' | '.join(traps)}" if traps else ""
        lines.append(
            f"- {r.spec.name} ({r.spec.language}) [{status}]: "
            f"p99 {base_p99:.3f}ms -> {final_p99:.3f}ms ({speedup:.2f}x), "
            f"attempts={len(r.attempts)}, token_savings={r.slice_info.token_savings_pct:.1f}%"
            f"{sql_info}{trap_note}"
        )
    return "\n".join(lines)


class ReporterAgent:
    """Produces concise executive summaries for Stage 05 Diff Reports."""

    role = "reporter"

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
        run_id: str,
        role_models: dict[str, str],
        results: list[HotspotResult],
    ) -> tuple[Any, str, list[str]]:
        prompt_vars = {
            "run_id": run_id,
            "repo_path": str(self.repo_path or "."),
            "role_models": ", ".join(f"{k}={v}" for k, v in role_models.items()),
            "results_summary": _format_results_summary(results),
        }
        agent, model_name, skills, _ = build_agent_bundle(
            self.role,
            language="python",
            code_context=_format_results_summary(results),
            prompt_vars=prompt_vars,
            overrides=self.overrides,
            repo_path=self.repo_path,
        )
        return agent, model_name, [s.name for s in skills]

    async def summarize_async(
        self,
        run_id: str,
        role_models: dict[str, str],
        results: list[HotspotResult],
    ) -> AgentInvocationResult:
        agent, model_name, skill_names = self._build(run_id, role_models, results)
        text = await run_adk_agent_async(
            agent,
            "Write the executive summary for this BenchGate optimization session.",
        )
        return AgentInvocationResult(
            role=self.role,
            model_used=model_name,
            text=text,
            skills_used=skill_names,
        )

    def summarize(
        self,
        run_id: str,
        role_models: dict[str, str],
        results: list[HotspotResult],
    ) -> AgentInvocationResult:
        agent, model_name, skill_names = self._build(run_id, role_models, results)
        text = run_adk_agent_sync(
            agent,
            "Write the executive summary for this BenchGate optimization session.",
        )
        return AgentInvocationResult(
            role=self.role,
            model_used=model_name,
            text=text,
            skills_used=skill_names,
        )
