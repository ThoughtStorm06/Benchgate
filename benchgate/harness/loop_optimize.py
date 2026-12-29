"""Loop 2 (Stages 02 Diagnose -> 03 Patch -> 04 Verify -> Retry Loop -> User Gate)."""

from __future__ import annotations

import inspect
import re
import threading
from pathlib import Path
from typing import Any, Callable

from benchgate.agents.analyzer_agent import AnalyzerAgent
from benchgate.agents.dry_run import DryRunAgents
from benchgate.agents.optimizer_agent import OptimizerAgent
from benchgate.harness.loop_profile import EventCallback, ProfiledTarget
from benchgate.languages.base import LanguageRegistry
from benchgate.memory import CodebaseMemory
from benchgate.models import (
    AttemptRecord,
    BenchmarkMetrics,
    GateResult,
    HotspotResult,
    RunConfig,
    SliceResult,
)

UserGateCallback = Callable[[HotspotResult], str | tuple[str, bool]]


def _emit(cb: EventCallback | None, payload: dict[str, Any]) -> None:
    if cb is not None:
        cb(payload)


def _safe_dir_slug(target_key: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", target_key).strip("_") or "target"


def _format_failure_feedback(gate: GateResult) -> str:
    parts: list[str] = list(gate.failure_reasons)
    if gate.sanitizer and not gate.sanitizer.passed and gate.sanitizer.findings:
        parts.append(
            f"Sanitizer ({gate.sanitizer.tool}) findings: "
            + " | ".join(gate.sanitizer.findings[:5])
        )
    return "; ".join(parts) if parts else "Verification gate failed."


def prebundle_direct_callees(
    slice_info: SliceResult,
    memory: CodebaseMemory | None,
    *,
    max_total_chars: int = 2500,
) -> tuple[str, dict[str, str]]:
    """Pre-fetch 1-hop direct callees from CodebaseMemory (capped at `max_total_chars`).

    Returns `(formatted_context, symbol_cache_dict)`.
    """
    if memory is None or not slice_info.called_symbols:
        return "", {}

    sections: list[str] = []
    cache: dict[str, str] = {}
    used_chars = 0
    seen: set[str] = {slice_info.func_name}

    for sym in slice_info.called_symbols:
        name = sym.strip()
        if not name or name in seen:
            continue
        seen.add(name)

        card = memory.get_symbol_card(name)
        if card is None or not card.source:
            continue

        block = (
            f"### `{card.name}` (`{card.file_path}:{card.lineno}-{card.end_lineno}`)\n"
            f"```{card.language}\n{card.source.strip()}\n```"
        )
        if used_chars + len(block) > max_total_chars:
            remaining = max_total_chars - used_chars
            if remaining > 120:
                block = block[: remaining - 20].rstrip() + "\n... [truncated]\n```"
                sections.append(block)
                cache[name] = block
                used_chars += len(block)
            break

        sections.append(block)
        cache[name] = block
        used_chars += len(block)

    return "\n\n".join(sections), cache


def _render_callees_with_cache(
    base_context: str,
    symbol_cache: dict[str, str],
    prebundled_keys: set[str],
    max_extra_chars: int = 2000,
) -> str:
    """Combine pre-bundled 1-hop callees with any extra symbols fetched on prior attempts."""
    extra_sections: list[str] = []
    extra_chars = 0
    for key, val in symbol_cache.items():
        if key in prebundled_keys:
            continue
        entry = f"### Previously fetched `{key}`\n{val}"
        if extra_chars + len(entry) > max_extra_chars:
            break
        extra_sections.append(entry)
        extra_chars += len(entry)

    parts = [p for p in (base_context, "\n\n".join(extra_sections)) if p]
    return "\n\n".join(parts)


def optimize_hotspot(
    profiled: ProfiledTarget,
    config: RunConfig,
    registry: LanguageRegistry,
    memory: CodebaseMemory,
    role_models: dict[str, str],
    work_dir: Path,
    *,
    dry_run_agents: DryRunAgents | None = None,
    analyzer_agent: AnalyzerAgent | None = None,
    optimizer_agent: OptimizerAgent | None = None,
    emit: EventCallback | None = None,
    user_gate_callback: UserGateCallback | None = None,
    memory_lock: threading.Lock | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[HotspotResult, bool]:
    """Execute the Diagnose -> Patch -> Verify -> Retry loop and User Gate for one hotspot.

    Optimizations for fast live runs:
    - Stage 02 diagnosis is cached after Attempt 1 (no redundant Analyzer LLM calls on retries).
    - Direct 1-hop callees are pre-bundled from `CodebaseMemory` (<= 2,500 chars) before Attempt 1,
      and a cross-retry `fetched_symbols_cache` avoids re-fetching symbols across attempts 1..N.

    Returns `(HotspotResult, should_stop_session)`.
    """
    spec = profiled.spec
    slice_info = profiled.slice_info
    baseline = profiled.baseline
    adapter = registry.for_language(spec.language)

    attempts: list[AttemptRecord] = []
    skills_used_set: set[str] = set()
    previous_failure = ""
    accepted = False
    accepted_sandbox: Path | None = None
    final_metrics: BenchmarkMetrics | None = None
    final_diff = ""

    # Pre-bundle 1-hop callees & initialize cross-retry symbol cache
    prebundled_context, fetched_symbols_cache = prebundle_direct_callees(
        slice_info, memory, max_total_chars=2500
    )
    prebundled_keys = set(fetched_symbols_cache.keys())

    # Cached Stage 02 diagnosis from Attempt 1
    cached_diagnosis: str | None = None
    cached_diag_model: str = role_models.get("analyzer", "gemini-4-neon")
    cached_diag_skills: list[str] = []

    max_retries = max(1, config.max_retries)

    for attempt_num in range(1, max_retries + 1):
        if cancel_event is not None and cancel_event.is_set():
            break
        # --- Stage 02: Diagnose (cached after Attempt 1) ---
        _emit(
            emit,
            {
                "type": "stage",
                "stage": "02_diagnose",
                "hotspot": spec.name,
                "attempt": attempt_num,
                "model": role_models.get("analyzer", "gemini-4-neon"),
                "cached": attempt_num > 1 and cached_diagnosis is not None,
            },
        )
        if attempt_num == 1 or cached_diagnosis is None:
            if config.dry_run and dry_run_agents is not None:
                diag_res = dry_run_agents.diagnose(
                    spec=spec,
                    slice_info=slice_info,
                    baseline=baseline,
                    attempt=attempt_num,
                    previous_failure=previous_failure,
                )
            else:
                assert analyzer_agent is not None
                try:
                    diag_res = analyzer_agent.diagnose(
                        spec=spec,
                        slice_info=slice_info,
                        baseline=baseline,
                        previous_failure=previous_failure,
                    )
                except Exception as exc:
                    if cancel_event is not None and cancel_event.is_set():
                        break
                    _emit(
                        emit,
                        {
                            "type": "warning",
                            "stage": "02_diagnose",
                            "hotspot": spec.name,
                            "message": f"Analyzer LLM fallback ({exc}) — using deterministic static diagnosis.",
                        },
                    )
                    from benchgate.agents.factory import AgentInvocationResult

                    diag_res = AgentInvocationResult(
                        role="analyzer",
                        model_used="static-fallback",
                        text=(
                            f"Static fallback diagnosis: hotspot `{spec.name}` ({spec.language}) "
                            f"baseline p50={baseline.p50_ms:.2f}ms p99={baseline.p99_ms:.2f}ms. "
                            f"Focus on algorithmic complexity, loop overhead, allocations, and I/O."
                        ),
                        skills_used=[],
                    )
            cached_diagnosis = diag_res.text
            cached_diag_model = diag_res.model_used
            cached_diag_skills = list(diag_res.skills_used)
            skills_used_set.update(cached_diag_skills)
            diag_cached_flag = False
        else:
            diag_cached_flag = True

        _emit(
            emit,
            {
                "type": "diagnosis",
                "stage": "02_diagnose",
                "hotspot": spec.name,
                "attempt": attempt_num,
                "model": cached_diag_model,
                "diagnosis": cached_diagnosis,
                "skills_used": cached_diag_skills,
                "cached": diag_cached_flag,
            },
        )

        # --- Stage 03: Propose & Sandbox Patch ---
        _emit(
            emit,
            {
                "type": "stage",
                "stage": "03_patch",
                "hotspot": spec.name,
                "attempt": attempt_num,
                "model": role_models.get("optimizer", "gemini-helium"),
            },
        )
        if memory_lock is not None:
            with memory_lock:
                memory.reset_lookup_budget()
        else:
            memory.reset_lookup_budget()

        def _on_symbol(sym_name: str) -> None:
            _emit(
                emit,
                {
                    "type": "symbol_lookup",
                    "stage": "03_patch",
                    "hotspot": spec.name,
                    "attempt": attempt_num,
                    "symbol": sym_name,
                },
            )

        callees_context = _render_callees_with_cache(
            prebundled_context, fetched_symbols_cache, prebundled_keys
        )

        if config.dry_run and dry_run_agents is not None:
            opt_res = dry_run_agents.optimize(
                spec=spec,
                slice_info=slice_info,
                attempt=attempt_num,
                on_symbol_lookup=_on_symbol,
            )
        else:
            assert optimizer_agent is not None
            try:
                opt_res = optimizer_agent.optimize(
                    spec=spec,
                    slice_info=slice_info,
                    baseline=baseline,
                    diagnosis=cached_diagnosis,
                    previous_failure=previous_failure,
                    on_symbol_lookup=_on_symbol,
                    direct_callees_context=callees_context,
                    symbol_cache=fetched_symbols_cache,
                    memory_lock=memory_lock,
                )
            except Exception as exc:
                if cancel_event is not None and cancel_event.is_set():
                    break
                err_msg = f"Optimizer LLM did not respond cleanly ({exc}); preserving baseline."
                _emit(
                    emit,
                    {
                        "type": "warning",
                        "stage": "03_patch",
                        "hotspot": spec.name,
                        "attempt": attempt_num,
                        "message": err_msg,
                    },
                )
                gate = GateResult(
                    passed=False,
                    syntax_ok=False,
                    sanitizer_ok=False,
                    equivalence_ok=False,
                    edge_cases_ok=False,
                    pytest_ok=None,
                    sql_gate_ok=False,
                    latency_gate_ok=False,
                    p99_improvement_pct=0.0,
                    speedup_x=1.0,
                    failure_reasons=[err_msg],
                )
                attempts.append(
                    AttemptRecord(
                        attempt=attempt_num,
                        model_used=role_models.get("optimizer", "gemini-helium"),
                        proposed_code="",
                        unified_diff="",
                        symbols_fetched=[],
                        baseline=baseline,
                        patched=None,
                        gate=gate,
                        diagnosis=cached_diagnosis,
                    )
                )
                _emit(
                    emit,
                    {
                        "type": "attempt_result",
                        "stage": "04_verify",
                        "hotspot": spec.name,
                        "attempt": attempt_num,
                        "model": role_models.get("optimizer", "gemini-helium"),
                        "passed": False,
                        "gate": gate.model_dump(mode="json"),
                        "patched": None,
                    },
                )
                previous_failure = err_msg
                continue
        skills_used_set.update(opt_res.skills_used)

        sandbox_root = work_dir / f"sandbox_{_safe_dir_slug(spec.target_key)}_attempt_{attempt_num}"
        patch_res = adapter.patch_sandbox(
            spec=spec,
            proposed_code=opt_res.text,
            sandbox_root=sandbox_root,
        )

        # --- Stage 04: Deterministic Verification & Timing Gate ---
        _emit(
            emit,
            {
                "type": "stage",
                "stage": "04_verify",
                "hotspot": spec.name,
                "attempt": attempt_num,
                "model": role_models.get("verifier", "gemini-helium"),
            },
        )

        if not patch_res.syntax_ok:
            patched_metrics = None
            gate = GateResult(
                passed=False,
                syntax_ok=False,
                sanitizer_ok=False,
                equivalence_ok=False,
                edge_cases_ok=False,
                pytest_ok=None,
                sql_gate_ok=False,
                latency_gate_ok=False,
                failure_reasons=[f"Sandbox patch/syntax error: {patch_res.error}"],
            )
        else:
            ver_sig = inspect.signature(adapter.benchmark_and_verify)
            ver_kwargs: dict[str, Any] = {
                "spec": spec,
                "sandbox_root": sandbox_root,
                "baseline": baseline,
                "runs": config.runs,
                "warmup": config.warmup,
                "min_p99_improvement_pct": config.min_p99_improvement_pct,
                "edge_cases": profiled.edge_cases,
                "use_pytest": config.use_pytest,
                "snapshot_path": profiled.snapshot_path,
            }
            py_exec = getattr(config, "python_executable", None)
            if py_exec and "python_executable" in ver_sig.parameters:
                ver_kwargs["python_executable"] = py_exec
            if getattr(config, "pytest_targets", None) and "pytest_targets" in ver_sig.parameters and not spec.pytest_targets:
                ver_kwargs["pytest_targets"] = list(config.pytest_targets)
            if config.entrypoint and "entrypoint" in ver_sig.parameters:
                ver_kwargs["entrypoint"] = config.entrypoint
            patched_metrics, gate = adapter.benchmark_and_verify(**ver_kwargs)

        record = AttemptRecord(
            attempt=attempt_num,
            model_used=opt_res.model_used,
            proposed_code=opt_res.text,
            unified_diff=patch_res.unified_diff,
            symbols_fetched=list(opt_res.symbols_fetched),
            baseline=baseline,
            patched=patched_metrics,
            gate=gate,
            diagnosis=cached_diagnosis,
        )
        attempts.append(record)

        history_entry = {
            "target": spec.target_key,
            "language": spec.language,
            "attempt": attempt_num,
            "model_used": opt_res.model_used,
            "passed": gate.passed,
            "speedup_x": gate.speedup_x,
            "p99_improvement_pct": gate.p99_improvement_pct,
            "failure_reasons": gate.failure_reasons,
            "symbols_fetched": opt_res.symbols_fetched,
        }
        if memory_lock is not None:
            with memory_lock:
                memory.record_history(history_entry)
        else:
            memory.record_history(history_entry)

        _emit(
            emit,
            {
                "type": "attempt_result",
                "stage": "04_verify",
                "hotspot": spec.name,
                "language": spec.language,
                "attempt": attempt_num,
                "max_retries": max_retries,
                "model": opt_res.model_used,
                "passed": gate.passed,
                "symbols_fetched": list(opt_res.symbols_fetched),
                "baseline": baseline.model_dump(mode="json"),
                "patched": patched_metrics.model_dump(mode="json") if patched_metrics else None,
                "gate": gate.model_dump(mode="json"),
                "unified_diff": patch_res.unified_diff,
            },
        )

        if gate.passed:
            accepted = True
            accepted_sandbox = sandbox_root
            final_metrics = patched_metrics
            final_diff = patch_res.unified_diff
            break

        previous_failure = _format_failure_feedback(gate)
        if attempt_num < max_retries:
            _emit(
                emit,
                {
                    "type": "retry_scheduled",
                    "stage": "04_verify",
                    "hotspot": spec.name,
                    "attempt": attempt_num,
                    "next_attempt": attempt_num + 1,
                    "reason": previous_failure,
                },
            )

    result = HotspotResult(
        spec=spec,
        slice_info=slice_info,
        baseline=baseline,
        attempts=attempts,
        accepted=accepted,
        applied=False,
        user_decision="rejected" if not accepted else "pending",
        final_metrics=final_metrics,
        final_diff=final_diff,
        skills_used=sorted(skills_used_set),
        role_models=dict(role_models),
    )

    should_stop = bool(cancel_event is not None and cancel_event.is_set())
    apply_patch_override: bool | None = None
    if accepted and not should_stop:
        if config.auto_approve or user_gate_callback is None:
            decision = "approve_continue"
        else:
            _emit(
                emit,
                {
                    "type": "user_gate_waiting",
                    "stage": "04_verify",
                    "hotspot": spec.name,
                    "result": result.model_dump(mode="json"),
                },
            )
            raw_decision = user_gate_callback(result)
            if isinstance(raw_decision, tuple):
                decision = str(raw_decision[0] or "approve_continue").strip().lower()
                apply_patch_override = bool(raw_decision[1])
            else:
                decision = str(raw_decision or "approve_continue").strip().lower()
                if decision.endswith(":apply"):
                    decision = decision.removesuffix(":apply")
                    apply_patch_override = True

        if decision not in ("approve_continue", "approve_stop", "skip", "stop"):
            decision = "approve_continue"

        result.user_decision = decision
        if decision in ("approve_continue", "approve_stop"):
            should_commit = (
                apply_patch_override
                if apply_patch_override is not None
                else config.apply_patches
            )
            if should_commit and accepted_sandbox is not None:
                adapter.commit_patch(spec, accepted_sandbox)
                result.applied = True
        elif decision in ("skip", "stop"):
            result.accepted = False

        should_stop = decision in ("approve_stop", "stop")

        _emit(
            emit,
            {
                "type": "user_gate_decision",
                "stage": "04_verify",
                "hotspot": spec.name,
                "decision": decision,
                "applied": result.applied,
            },
        )

    _emit(
        emit,
        {
            "type": "hotspot_complete",
            "hotspot": spec.name,
            "accepted": result.accepted,
            "applied": result.applied,
            "user_decision": result.user_decision,
            "result": result.model_dump(mode="json"),
        },
    )
    return result, should_stop
