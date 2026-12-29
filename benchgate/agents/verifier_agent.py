"""Verifier Agent wrapper (default model: gemini-helium, bound to get_symbol)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable

from benchgate.agents.factory import (
    AgentInvocationResult,
    build_agent_bundle,
    get_role_config,
    make_get_symbol_tool,
    run_adk_agent_async,
    run_adk_agent_sync,
)
from benchgate.agents.optimizer_agent import extract_code_block
from benchgate.agents.routing import build_adk_model, resolve_role_model
from benchgate.models import EdgeCase, HotspotSpec, SliceResult
from benchgate.prompts.loader import load_prompt

_JSON_ARRAY_RE = re.compile(r"\[.*\]", re.DOTALL)


def parse_edge_cases_json(raw_text: str) -> list[EdgeCase]:
    """Parse JSON array of synthesized edge cases from LLM output."""
    text = raw_text.strip()
    match = _JSON_ARRAY_RE.search(text)
    if not match:
        return []
    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    if not isinstance(parsed, list):
        return []

    cases: list[EdgeCase] = []
    for idx, item in enumerate(parsed):
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or f"synth_case_{idx + 1}")
        inputs = item.get("inputs")
        rationale = str(item.get("rationale") or "Synthesized by VerifierAgent")
        cases.append(
            EdgeCase(
                name=name,
                inputs=inputs,
                rationale=rationale,
                source="synthesized",
            )
        )
    return cases


class VerifierAgent:
    """Synthesizes adversarial edge test cases and custom-struct C/C++ micro-bench drivers."""

    role = "verifier"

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
        signature: str = "",
        on_symbol_lookup: Callable[[str], None] | None = None,
    ) -> tuple[Any, str, list[str], list[str]]:
        fetched: list[str] = []

        def _track(sym: str) -> None:
            fetched.append(sym)
            if on_symbol_lookup is not None:
                on_symbol_lookup(sym)

        prompt_vars = {
            "func_name": spec.name,
            "file_path": spec.file_path,
            "language": spec.language,
            "signature": signature or spec.name,
            "extracted_constants": ", ".join(slice_info.extracted_constants) or "(none)",
            "called_symbols": ", ".join(slice_info.called_symbols) or "(none)",
            "source_code": slice_info.source,
        }
        agent, model_name, skills, _ = build_agent_bundle(
            self.role,
            language=spec.language,
            code_context=slice_info.source,
            prompt_vars=prompt_vars,
            overrides=self.overrides,
            repo_path=self.repo_path,
            memory=self.memory,
            on_symbol_lookup=_track,
        )
        return agent, model_name, [s.name for s in skills], fetched

    def _build_microbench_agent(
        self,
        spec: HotspotSpec,
        slice_info: SliceResult,
        struct_defs: str = "",
    ) -> tuple[Any, str]:
        role_cfg = get_role_config(self.role)
        model_name, _source = resolve_role_model(
            self.role, overrides=self.overrides, repo_path=self.repo_path
        )
        instruction = load_prompt(
            "verifier_microbench.md",
            repo_path=self.repo_path,
            func_name=spec.name,
            file_path=spec.file_path,
            language=spec.language,
            imports_header=slice_info.imports_header or "(none)",
            struct_defs=struct_defs or "(none provided — inspect headers or call get_symbol)",
            source_code=slice_info.source,
        )
        tools: list[Any] = []
        if self.memory is not None:
            tools.append(make_get_symbol_tool(self.memory))

        from google.adk.agents import LlmAgent  # type: ignore[import-not-found]
        from google.genai import types as genai_types  # type: ignore[import-not-found]

        temperature = float(role_cfg.get("temperature", 0.1))
        agent = LlmAgent(
            name="benchgate_verifier_microbench",
            model=build_adk_model(model_name),
            description="Synthesizes standalone C/C++ micro-benchmark drivers for custom structs.",
            instruction=instruction,
            tools=tools,
            generate_content_config=genai_types.GenerateContentConfig(
                temperature=temperature,
            ),
        )
        return agent, model_name

    async def synthesize_async(
        self,
        spec: HotspotSpec,
        slice_info: SliceResult,
        signature: str = "",
        on_symbol_lookup: Callable[[str], None] | None = None,
    ) -> tuple[list[EdgeCase], AgentInvocationResult]:
        agent, model_name, skill_names, fetched = self._build(
            spec, slice_info, signature, on_symbol_lookup
        )
        raw = await run_adk_agent_async(
            agent,
            f"Synthesize 4-6 adversarial edge test cases for `{spec.name}` as a JSON array.",
        )
        cases = parse_edge_cases_json(raw)
        meta = AgentInvocationResult(
            role=self.role,
            model_used=model_name,
            text=raw,
            skills_used=skill_names,
            symbols_fetched=fetched,
        )
        return cases, meta

    def synthesize(
        self,
        spec: HotspotSpec,
        slice_info: SliceResult,
        signature: str = "",
        on_symbol_lookup: Callable[[str], None] | None = None,
    ) -> tuple[list[EdgeCase], AgentInvocationResult]:
        agent, model_name, skill_names, fetched = self._build(
            spec, slice_info, signature, on_symbol_lookup
        )
        raw = run_adk_agent_sync(
            agent,
            f"Synthesize 4-6 adversarial edge test cases for `{spec.name}` as a JSON array.",
        )
        cases = parse_edge_cases_json(raw)
        meta = AgentInvocationResult(
            role=self.role,
            model_used=model_name,
            text=raw,
            skills_used=skill_names,
            symbols_fetched=fetched,
        )
        return cases, meta

    async def synthesize_microbench_driver_async(
        self,
        spec: HotspotSpec,
        slice_info: SliceResult,
        struct_defs: str = "",
    ) -> str:
        """Generate a standalone C/C++ micro-benchmark `main()` driver for custom structs."""
        agent, _model_name = self._build_microbench_agent(spec, slice_info, struct_defs)
        raw = await run_adk_agent_async(
            agent,
            f"Generate a standalone {spec.language} micro-benchmark driver for `{spec.name}`. Return code only.",
        )
        return extract_code_block(raw)

    def synthesize_microbench_driver(
        self,
        spec: HotspotSpec,
        slice_info: SliceResult,
        struct_defs: str = "",
    ) -> str:
        """Synchronously generate a standalone C/C++ micro-benchmark `main()` driver."""
        agent, _model_name = self._build_microbench_agent(spec, slice_info, struct_defs)
        raw = run_adk_agent_sync(
            agent,
            f"Generate a standalone {spec.language} micro-benchmark driver for `{spec.name}`. Return code only.",
        )
        return extract_code_block(raw)
