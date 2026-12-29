"""Loop 1 (Stage 01 — Profile, Slice, Snapshot & Edge-Case Context)."""

from __future__ import annotations

import inspect
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from benchgate.languages.base import LanguageRegistry
from benchgate.memory import CodebaseMemory
from benchgate.models import (
    BenchmarkMetrics,
    EdgeCase,
    HotspotSpec,
    ProfiledHotspot,
    RunConfig,
    SliceResult,
)
from benchgate.test_synth import VerifierCallback, synthesize_edge_cases

EventCallback = Callable[[dict[str, Any]], None]


@dataclass
class ProfiledTarget:
    """Bundled Loop 1 output passed into Loop 2 optimization."""

    spec: HotspotSpec
    slice_info: SliceResult
    baseline: BenchmarkMetrics
    snapshot_path: Path
    edge_cases: list[EdgeCase]


def _emit(cb: EventCallback | None, payload: dict[str, Any]) -> None:
    if cb is not None:
        cb(payload)


def discover_hotspots(
    repo_root: Path,
    languages: list[str],
    entrypoint: str | None,
    registry: LanguageRegistry,
    emit: EventCallback | None = None,
    python_executable: str | None = None,
    pythonpath: list[str] | None = None,
) -> list[ProfiledHotspot]:
    """Run Stage 01 discovery across enabled language adapters."""
    _emit(
        emit,
        {
            "type": "stage",
            "stage": "01_profile",
            "status": "running",
            "message": f"Discovering hotspots across {', '.join(languages)}",
        },
    )
    discovered: list[ProfiledHotspot] = []
    for lang in languages:
        try:
            adapter = registry.for_language(lang)
        except KeyError:
            continue
        try:
            sig = inspect.signature(adapter.discover)
            kwargs: dict[str, Any] = {"entrypoint": entrypoint}
            if python_executable and "python_executable" in sig.parameters:
                kwargs["python_executable"] = python_executable
            if pythonpath and "pythonpath" in sig.parameters:
                kwargs["pythonpath"] = pythonpath
            found = adapter.discover(repo_root, **kwargs)
            discovered.extend(found)
        except Exception as exc:
            _emit(
                emit,
                {
                    "type": "warning",
                    "stage": "01_profile",
                    "message": f"Discovery skipped for {lang}: {exc}",
                },
            )

    discovered.sort(key=lambda h: (h.tottime_ms, h.cumtime_ms), reverse=True)
    _emit(
        emit,
        {
            "type": "discovery_complete",
            "stage": "01_profile",
            "count": len(discovered),
            "hotspots": [h.model_dump(mode="json") for h in discovered],
        },
    )
    return discovered


def _safe_dir_slug(target_key: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", target_key).strip("_") or "target"


def profile_and_slice_target(
    spec: HotspotSpec,
    config: RunConfig,
    registry: LanguageRegistry,
    memory: CodebaseMemory,
    work_dir: Path,
    verifier_callback: VerifierCallback | None = None,
    emit: EventCallback | None = None,
    memory_lock: threading.Lock | None = None,
) -> ProfiledTarget:
    """Slice a hotspot, synthesize/load edge cases, and capture baseline benchmark + snapshot."""
    if config.entrypoint and not spec.bench_command:
        spec = spec.model_copy(update={"bench_command": config.entrypoint})
    adapter = registry.for_language(spec.language)

    _emit(
        emit,
        {
            "type": "hotspot_start",
            "stage": "01_profile",
            "hotspot": spec.name,
            "file_path": spec.file_path,
            "language": spec.language,
        },
    )

    slice_info = adapter.slice_function(spec)
    _emit(
        emit,
        {
            "type": "slice_ready",
            "stage": "01_profile",
            "hotspot": spec.name,
            "language": spec.language,
            "token_savings_pct": slice_info.token_savings_pct,
            "slice_chars": slice_info.slice_chars,
            "full_file_chars": slice_info.full_file_chars,
            "called_symbols": slice_info.called_symbols,
            "extracted_constants": slice_info.extracted_constants,
        },
    )

    if memory_lock is not None:
        with memory_lock:
            edge_cases = synthesize_edge_cases(
                spec=spec,
                memory=memory,
                slice_info=slice_info,
                mode=config.synthesize_tests,
                verifier_callback=verifier_callback,
            )
    else:
        edge_cases = synthesize_edge_cases(
            spec=spec,
            memory=memory,
            slice_info=slice_info,
            mode=config.synthesize_tests,
            verifier_callback=verifier_callback,
        )
    _emit(
        emit,
        {
            "type": "edge_cases_ready",
            "stage": "01_profile",
            "hotspot": spec.name,
            "count": len(edge_cases),
            "cases": [ec.name for ec in edge_cases],
        },
    )

    target_dir = work_dir / f"target_{_safe_dir_slug(spec.target_key)}"
    target_dir.mkdir(parents=True, exist_ok=True)
    snapshot_path = target_dir / "baseline_snapshot.pkl"

    base_sig = inspect.signature(adapter.benchmark_baseline)
    base_kwargs: dict[str, Any] = {
        "spec": spec,
        "runs": config.runs,
        "warmup": config.warmup,
        "snapshot_path": snapshot_path,
    }
    if edge_cases and "edge_cases" in base_sig.parameters:
        base_kwargs["edge_cases"] = edge_cases
    py_exec = getattr(config, "python_executable", None)
    if py_exec and "python_executable" in base_sig.parameters:
        base_kwargs["python_executable"] = py_exec
    if config.entrypoint and "entrypoint" in base_sig.parameters:
        base_kwargs["entrypoint"] = config.entrypoint

    baseline = adapter.benchmark_baseline(**base_kwargs)
    _emit(
        emit,
        {
            "type": "baseline_ready",
            "stage": "01_profile",
            "hotspot": spec.name,
            "language": spec.language,
            "baseline": baseline.model_dump(mode="json"),
        },
    )

    return ProfiledTarget(
        spec=spec,
        slice_info=slice_info,
        baseline=baseline,
        snapshot_path=snapshot_path,
        edge_cases=edge_cases,
    )
