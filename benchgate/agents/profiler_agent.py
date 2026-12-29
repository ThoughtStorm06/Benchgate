"""Profiler Agent wrapper (default model: gemini-4-neon)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from benchgate.agents.factory import (
    AgentInvocationResult,
    build_agent_bundle,
    run_adk_agent_async,
    run_adk_agent_sync,
)
from benchgate.models import ProfiledHotspot


def _format_hotspots(hotspots: list[ProfiledHotspot]) -> str:
    if not hotspots:
        return "(No hotspots discovered yet.)"
    lines: list[str] = []
    for i, h in enumerate(hotspots, start=1):
        lines.append(
            f"{i}. {h.name} ({h.language}) in {h.file_path}:{h.lineno} "
            f"— tottime={h.tottime_ms:.2f}ms, cumtime={h.cumtime_ms:.2f}ms, "
            f"ncalls={h.ncalls}, pct={h.pct_total:.1f}%"
        )
    return "\n".join(lines)


class ProfilerAgent:
    """Prioritizes discovered hotspots using the modular `profiler.md` prompt."""

    role = "profiler"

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
        hotspots: list[ProfiledHotspot],
        languages: list[str],
    ) -> tuple[Any, str, list[str]]:
        prompt_vars = {
            "repo_path": str(self.repo_path or "."),
            "languages": ", ".join(languages),
            "discovered_hotspots": _format_hotspots(hotspots),
        }
        agent, model_name, skills, _ = build_agent_bundle(
            self.role,
            language=languages[0] if languages else "python",
            code_context=_format_hotspots(hotspots),
            prompt_vars=prompt_vars,
            overrides=self.overrides,
            repo_path=self.repo_path,
        )
        return agent, model_name, [s.name for s in skills]

    async def run_async(
        self,
        hotspots: list[ProfiledHotspot],
        languages: list[str],
    ) -> AgentInvocationResult:
        agent, model_name, skill_names = self._build(hotspots, languages)
        text = await run_adk_agent_async(
            agent,
            "Prioritize these discovered hotspots by expected p99 latency ROI and highlight any safety risks.",
        )
        return AgentInvocationResult(
            role=self.role,
            model_used=model_name,
            text=text,
            skills_used=skill_names,
        )

    def run(
        self,
        hotspots: list[ProfiledHotspot],
        languages: list[str],
    ) -> AgentInvocationResult:
        agent, model_name, skill_names = self._build(hotspots, languages)
        text = run_adk_agent_sync(
            agent,
            "Prioritize these discovered hotspots by expected p99 latency ROI and highlight any safety risks.",
        )
        return AgentInvocationResult(
            role=self.role,
            model_used=model_name,
            text=text,
            skills_used=skill_names,
        )
