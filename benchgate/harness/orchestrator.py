"""Top-level Dual-Loop Orchestrator (`BenchGateHarness`).

Coordinates:
- Stage 00 (`setup_env.py` + `setup_agent.py`): Ephemeral onboarding for unconfigured repos
- Memory sync (`CodebaseMemory.sync`)
- Loop 1 (`loop_profile.py`): Stage 01 Discovery, AST/Brace Slicing, Edge-Case Synthesis, Baseline Profiling
- Loop 2 (`loop_optimize.py`): Stage 02 Diagnose -> Stage 03 Patch -> Stage 04 Verify -> Retry Loop -> User Gate
  - Supports disjoint-file concurrency (`config.concurrency > 1` in `auto_approve` mode) while preserving target order.
- Stage 05 (`report.py`): Executive Summary + `report.md`, `report.html`, `session.json`
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import inspect
import shutil
import tempfile
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from benchgate.agents.analyzer_agent import AnalyzerAgent
from benchgate.agents.dry_run import DryRunAgents
from benchgate.agents.factory import (
    RunCancelledError,
    set_llm_activity_callback,
    set_llm_cancel_event,
    set_llm_credentials,
)
from benchgate.agents.optimizer_agent import OptimizerAgent
from benchgate.agents.profiler_agent import ProfilerAgent
from benchgate.agents.reporter_agent import ReporterAgent
from benchgate.agents.setup_agent import SetupAgent
from benchgate.agents.verifier_agent import VerifierAgent
from benchgate.harness.config import resolve_run_config
from benchgate.harness.loop_optimize import UserGateCallback, optimize_hotspot
from benchgate.harness.loop_profile import (
    EventCallback,
    discover_hotspots,
    profile_and_slice_target,
)
from benchgate.harness.report import write_session_report
from benchgate.harness.setup_env import EphemeralSetupManager
from benchgate.languages.base import LanguageRegistry, default_registry
from benchgate.memory import CodebaseMemory
from benchgate.models import (
    EdgeCase,
    EphemeralWorkspace,
    HotspotResult,
    HotspotSpec,
    ProfiledHotspot,
    RunConfig,
    SessionReport,
)


class BenchGateHarness:
    """Dual-loop performance optimization & tail-latency CI gatekeeper."""

    def __init__(
        self,
        config: RunConfig,
        *,
        registry: LanguageRegistry | None = None,
        event_callback: EventCallback | None = None,
        user_gate_callback: UserGateCallback | None = None,
        output_base_dir: Path | str | None = None,
        run_id: str | None = None,
        cancel_event: threading.Event | None = None,
        api_keys: dict[str, str] | None = None,
        api_base: str | None = None,
    ) -> None:
        self.raw_config = config
        self.config, self.repo_toml = resolve_run_config(config)
        self.registry = registry or default_registry()
        self.event_callback = event_callback
        self.user_gate_callback = user_gate_callback
        self.output_base_dir = Path(output_base_dir) if output_base_dir else None
        self.run_id = run_id or self._generate_run_id()
        self.cancel_event = cancel_event or threading.Event()
        self.api_keys = dict(api_keys or {})
        self.api_base = api_base
        self._emit_lock = threading.Lock()
        self._memory_lock = threading.Lock()

    def _is_cancelled(self) -> bool:
        return self.cancel_event.is_set()

    @staticmethod
    def _generate_run_id() -> str:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        return f"run_{stamp}_{uuid.uuid4().hex[:6]}"

    def _emit(self, payload: dict[str, Any]) -> None:
        if self.event_callback is not None:
            with self._emit_lock:
                self.event_callback({"run_id": self.run_id, **payload})

    def _make_verifier_callback(
        self,
        verifier_agent: VerifierAgent | None,
        memory: CodebaseMemory,
    ):
        if self.config.dry_run or verifier_agent is None:
            return None

        def _callback(spec: HotspotSpec, context: dict[str, Any]) -> list[EdgeCase]:
            from benchgate.models import SliceResult

            slice_stub = SliceResult(
                func_name=spec.name,
                file_path=spec.file_path,
                language=spec.language,
                source=str(context.get("source", "")),
                called_symbols=[
                    c.get("name", "")
                    for c in context.get("called_symbols", [])
                    if isinstance(c, dict)
                ],
                extracted_constants=list(context.get("constants", [])),
            )
            cases, _meta = verifier_agent.synthesize(
                spec=spec,
                slice_info=slice_stub,
                signature=str(context.get("signature", "")),
            )
            return cases

        return _callback

    def _attach_microbench_synthesizer(
        self, verifier_agent: VerifierAgent | None, memory: CodebaseMemory
    ) -> None:
        """Wire a 1-arg `(spec) -> str` microbench callback into C/C++ adapters."""
        if self.config.dry_run or verifier_agent is None:
            return
        for lang in ("c", "cpp"):
            try:
                adapter = self.registry.for_language(lang)
            except KeyError:
                continue
            if hasattr(adapter, "microbench_synthesizer"):
                def _make_cb(adp: Any):
                    def _synth(spec: HotspotSpec) -> str:
                        slice_info = adp.slice_function(spec)
                        # Gather nearby struct/class definitions from CodebaseMemory
                        struct_blocks: list[str] = []
                        used = 0
                        for card in memory.find_symbols(language=spec.language):
                            if card.kind in ("struct", "class", "typedef", "enum"):
                                chunk = f"// {card.file_path}:{card.lineno}\n{card.source}"
                                if used + len(chunk) > 2500:
                                    break
                                struct_blocks.append(chunk)
                                used += len(chunk)
                        return verifier_agent.synthesize_microbench_driver(
                            spec,
                            slice_info,
                            struct_defs="\n\n".join(struct_blocks),
                        )

                    return _synth

                setattr(adapter, "microbench_synthesizer", _make_cb(adapter))

    def _should_run_setup(self, repo_root: Path) -> bool:
        mode = (getattr(self.config, "setup_mode", "auto") or "auto").lower().strip()
        if mode == "always":
            return True
        if mode == "off":
            return False
        # "auto": run Stage 00 when repo has no benchgate.toml and no explicit entrypoint
        return not (repo_root / "benchgate.toml").is_file() and not self.config.entrypoint

    def run(self) -> SessionReport:
        """Execute Stage 00 (if needed) -> Loop 1 -> Loop 2 -> Stage 05 Report."""
        orig_repo_root = Path(self.config.repo_path).resolve()
        timestamp = datetime.now(timezone.utc).isoformat()
        role_models = dict(self.config.role_models)

        self._emit(
            {
                "type": "run_start",
                "repo_path": str(orig_repo_root),
                "role_models": role_models,
                "dry_run": self.config.dry_run,
                "languages": list(self.config.languages),
                "concurrency": getattr(self.config, "concurrency", 1),
                "setup_mode": getattr(self.config, "setup_mode", "auto"),
            }
        )

        active_config = self.config
        active_repo_root = orig_repo_root
        ephemeral: EphemeralWorkspace | None = None
        setup_manager: EphemeralSetupManager | None = None

        with contextlib.ExitStack() as stack:
            set_llm_activity_callback(self._emit)
            set_llm_cancel_event(self.cancel_event)
            set_llm_credentials(self.api_keys, self.api_base)
            stack.callback(set_llm_activity_callback, None)
            stack.callback(set_llm_cancel_event, None)
            stack.callback(set_llm_credentials, None, None)
            # --- Stage 00: Optional Ephemeral Setup Agent ---
            if self._should_run_setup(orig_repo_root):
                setup_agent = (
                    None
                    if self.config.dry_run
                    else SetupAgent(overrides=role_models, repo_path=orig_repo_root)
                )
                setup_manager = EphemeralSetupManager(
                    orig_repo_root,
                    run_id=self.run_id,
                    dry_run=self.config.dry_run,
                    keep_setup_env=getattr(self.config, "keep_setup_env", False),
                    setup_agent=setup_agent,
                    emit=self._emit,
                )
                ephemeral = stack.enter_context(setup_manager)
                active_repo_root = Path(ephemeral.repo_copy).resolve()

                updates: dict[str, Any] = {"repo_path": str(active_repo_root)}
                if ephemeral.venv_python:
                    updates["python_executable"] = ephemeral.venv_python
                if ephemeral.plan is not None:
                    if not active_config.entrypoint and ephemeral.plan.entrypoint:
                        updates["entrypoint"] = ephemeral.plan.entrypoint
                    if not active_config.pytest_targets and ephemeral.plan.pytest_targets:
                        updates["pytest_targets"] = list(ephemeral.plan.pytest_targets)
                    if ephemeral.plan.languages and active_config.languages:
                        intersect = [
                            l
                            for l in ephemeral.plan.languages
                            if l in active_config.languages
                        ]
                        if intersect:
                            updates["languages"] = intersect
                active_config = active_config.model_copy(update=updates)

            # 1. Incremental Codebase Memory Sync
            memory = CodebaseMemory(active_repo_root)
            sync_stats = memory.sync(self.registry)
            self._emit(
                {
                    "type": "memory_synced",
                    "stage": "01_profile",
                    "stats": sync_stats,
                }
            )

            # 2. Instantiate Agents (Dry-Run or Live Google ADK)
            dry_run_agents: DryRunAgents | None = None
            profiler_agent: ProfilerAgent | None = None
            analyzer_agent: AnalyzerAgent | None = None
            optimizer_agent: OptimizerAgent | None = None
            verifier_agent: VerifierAgent | None = None
            reporter_agent: ReporterAgent | None = None

            if active_config.dry_run:
                dry_run_agents = DryRunAgents(
                    overrides=role_models,
                    repo_path=active_repo_root,
                    memory=memory,
                )
            else:
                profiler_agent = ProfilerAgent(
                    overrides=role_models, repo_path=active_repo_root
                )
                analyzer_agent = AnalyzerAgent(
                    overrides=role_models, repo_path=active_repo_root
                )
                optimizer_agent = OptimizerAgent(
                    overrides=role_models, repo_path=active_repo_root, memory=memory
                )
                verifier_agent = VerifierAgent(
                    overrides=role_models, repo_path=active_repo_root, memory=memory
                )
                reporter_agent = ReporterAgent(
                    overrides=role_models, repo_path=active_repo_root
                )
                self._attach_microbench_synthesizer(verifier_agent, memory)

            # 3. Stage 01: Optional Discovery
            discovered: list[ProfiledHotspot] = []
            if active_config.discover:
                plan_pypath = (
                    list(ephemeral.plan.pythonpath)
                    if ephemeral and ephemeral.plan and ephemeral.plan.pythonpath
                    else None
                )
                discovered = discover_hotspots(
                    repo_root=active_repo_root,
                    languages=active_config.languages,
                    entrypoint=active_config.entrypoint,
                    registry=self.registry,
                    emit=self._emit,
                    python_executable=getattr(active_config, "python_executable", None),
                    pythonpath=plan_pypath,
                )
                if discovered:
                    if active_config.dry_run and dry_run_agents is not None:
                        prof_res = dry_run_agents.profile_summary(
                            discovered, active_config.languages
                        )
                        self._emit(
                            {
                                "type": "profiler_summary",
                                "stage": "01_profile",
                                "model": prof_res.model_used,
                                "summary": prof_res.text,
                            }
                        )
                    elif profiler_agent is not None:
                        try:
                            prof_res = profiler_agent.run(
                                discovered, active_config.languages
                            )
                            self._emit(
                                {
                                    "type": "profiler_summary",
                                    "stage": "01_profile",
                                    "model": prof_res.model_used,
                                    "summary": prof_res.text,
                                }
                            )
                        except Exception as exc:
                            self._emit(
                                {
                                    "type": "warning",
                                    "stage": "01_profile",
                                    "message": f"ProfilerAgent note skipped: {exc}",
                                }
                            )

            # 4. Resolve Target HotspotSpecs
            from benchgate.registry import resolve_targets

            rt_sig = inspect.signature(resolve_targets)
            rt_kwargs: dict[str, Any] = {
                "repo_root": active_repo_root,
                "targets": active_config.targets or None,
                "languages": active_config.languages or None,
                "registry": self.registry,
                "memory": memory,
            }
            if "discovered" in rt_sig.parameters:
                rt_kwargs["discovered"] = discovered

            # When Stage 00 generated an ephemeral benchgate.toml and no explicit targets
            # were passed, prefer top runtime-profiled discovered hotspots over static guesses.
            if (
                ephemeral is not None
                and not active_config.targets
                and discovered
            ):
                lang_set = {l.lower() for l in active_config.languages} if active_config.languages else None
                cand_pytest_by_file = {
                    c.file_path: list(c.pytest_targets)
                    for c in (ephemeral.plan.candidate_targets if ephemeral.plan else [])
                    if c.pytest_targets
                }
                prof_specs: list[HotspotSpec] = []
                seen_keys: set[str] = set()
                for h in discovered:
                    if lang_set and h.language.lower() not in lang_set:
                        continue
                    key = f"{h.file_path}:{h.name}"
                    if key in seen_keys or h.file_path.startswith("_benchgate_workload"):
                        continue
                    seen_keys.add(key)
                    prof_specs.append(
                        HotspotSpec(
                            name=h.name,
                            file_path=h.file_path,
                            language=h.language,
                            repo_root=str(active_repo_root),
                            comparison_mode="exact",
                            pytest_targets=cand_pytest_by_file.get(
                                h.file_path, list(active_config.pytest_targets)
                            ),
                        )
                    )
                    if len(prof_specs) >= 5:
                        break
                target_specs = prof_specs or resolve_targets(**rt_kwargs)
            else:
                target_specs = resolve_targets(**rt_kwargs)

            # Propagate ephemeral pythonpath & scoped pytest_targets onto targets if unset
            plan_pythonpath = (
                list(ephemeral.plan.pythonpath)
                if ephemeral and ephemeral.plan and ephemeral.plan.pythonpath
                else []
            )
            if plan_pythonpath or active_config.pytest_targets:
                enriched: list[HotspotSpec] = []
                for spec in target_specs:
                    spec_updates: dict[str, Any] = {}
                    if plan_pythonpath and not spec.pythonpath:
                        spec_updates["pythonpath"] = plan_pythonpath
                    if active_config.pytest_targets and not spec.pytest_targets:
                        spec_updates["pytest_targets"] = list(active_config.pytest_targets)
                    enriched.append(
                        spec.model_copy(update=spec_updates) if spec_updates else spec
                    )
                target_specs = enriched

            self._emit(
                {
                    "type": "targets_resolved",
                    "stage": "01_profile",
                    "count": len(target_specs),
                    "targets": [s.model_dump(mode="json") for s in target_specs],
                }
            )

            # 5. Execute Loop 1 + Loop 2 per Hotspot inside an isolated temp workspace
            work_dir = Path(tempfile.mkdtemp(prefix=f"benchgate_{self.run_id}_"))
            results: list[HotspotResult] = []
            verifier_cb = self._make_verifier_callback(verifier_agent, memory)
            concurrency = max(1, int(getattr(active_config, "concurrency", 1)))

            # Filter out tiny trivial helpers (< 350 chars) during auto-discovery when
            # larger compute functions exist, unless explicitly requested via --target.
            if not active_config.targets and len(target_specs) > 1:
                substantial: list[HotspotSpec] = []
                for spec in target_specs:
                    card = memory.get_symbol_card(f"{spec.file_path}:{spec.name}") or memory.get_symbol_card(spec.name)
                    if card is None or len(card.source) >= 350:
                        substantial.append(spec)
                if substantial:
                    target_specs = substantial

            def _process_one(spec: HotspotSpec) -> tuple[HotspotResult, bool]:
                set_llm_activity_callback(self._emit)
                set_llm_cancel_event(self.cancel_event)
                set_llm_credentials(self.api_keys, self.api_base)
                if self._is_cancelled():
                    raise RunCancelledError("Run cancelled by user.")
                profiled = profile_and_slice_target(
                    spec=spec,
                    config=active_config,
                    registry=self.registry,
                    memory=memory,
                    work_dir=work_dir,
                    verifier_callback=verifier_cb,
                    emit=self._emit,
                    memory_lock=self._memory_lock,
                )
                res, _stop = optimize_hotspot(
                    profiled=profiled,
                    config=active_config,
                    registry=self.registry,
                    memory=memory,
                    role_models=role_models,
                    work_dir=work_dir,
                    dry_run_agents=dry_run_agents,
                    analyzer_agent=analyzer_agent,
                    optimizer_agent=optimizer_agent,
                    emit=self._emit,
                    user_gate_callback=self.user_gate_callback,
                    memory_lock=self._memory_lock,
                    cancel_event=self.cancel_event,
                )
                # Immediately sync approved files from Stage 00 /tmp copy back to real repo
                # so changes appear right away and survive mid-run cancellation.
                if setup_manager is not None and res.applied:
                    with self._emit_lock:
                        setup_manager.apply_back_to_original([res.spec.file_path])
                return res, _stop

            try:
                file_groups: dict[str, list[tuple[int, HotspotSpec]]] = {}
                for idx, spec in enumerate(target_specs):
                    file_groups.setdefault(spec.file_path, []).append((idx, spec))

                use_parallel = (
                    active_config.auto_approve
                    and concurrency > 1
                    and len(file_groups) > 1
                )

                if use_parallel:
                    def _run_file_group(
                        items: list[tuple[int, HotspotSpec]]
                    ) -> list[tuple[int, HotspotResult]]:
                        group_out: list[tuple[int, HotspotResult]] = []
                        for idx, spec in items:
                            if self._is_cancelled():
                                break
                            try:
                                res, _stop = _process_one(spec)
                                group_out.append((idx, res))
                                if _stop or self._is_cancelled():
                                    break
                            except RunCancelledError:
                                break
                            except Exception as exc:
                                self._emit(
                                    {
                                        "type": "warning",
                                        "stage": "01_profile",
                                        "hotspot": spec.name,
                                        "message": f"Skipped target {spec.target_key}: {exc}",
                                    }
                                )
                        return group_out

                    indexed_results: list[tuple[int, HotspotResult]] = []
                    max_workers = min(concurrency, len(file_groups))
                    with concurrent.futures.ThreadPoolExecutor(
                        max_workers=max_workers
                    ) as pool:
                        futures = [
                            pool.submit(_run_file_group, grp)
                            for grp in file_groups.values()
                        ]
                        for fut in concurrent.futures.as_completed(futures):
                            indexed_results.extend(fut.result())

                    indexed_results.sort(key=lambda pair: pair[0])
                    results = [res for _, res in indexed_results]
                else:
                    for spec in target_specs:
                        if self._is_cancelled():
                            break
                        try:
                            hotspot_result, should_stop = _process_one(spec)
                            results.append(hotspot_result)
                            if should_stop or self._is_cancelled():
                                break
                        except RunCancelledError:
                            break
                        except Exception as exc:
                            self._emit(
                                {
                                    "type": "warning",
                                    "stage": "01_profile",
                                    "hotspot": spec.name,
                                    "message": f"Skipped target {spec.target_key}: {exc}",
                                }
                            )
            finally:
                shutil.rmtree(work_dir, ignore_errors=True)

            # Copy any approved modified source files back to original repo
            if setup_manager is not None and any(r.applied for r in results):
                applied_paths = [r.spec.file_path for r in results if r.applied]
                setup_manager.apply_back_to_original(applied_paths)

        # 6. Stage 05: Executive Summary & Diff Report
        self._emit(
            {
                "type": "stage",
                "stage": "05_report",
                "model": role_models.get("reporter", "gemini-4-neon"),
            }
        )

        executive_summary = ""
        if active_config.dry_run and dry_run_agents is not None:
            rep_res = dry_run_agents.summarize(self.run_id, results)
            executive_summary = rep_res.text
        elif reporter_agent is not None:
            try:
                rep_res = reporter_agent.summarize(self.run_id, role_models, results)
                executive_summary = rep_res.text
            except Exception as exc:
                executive_summary = f"Executive summary unavailable ({exc})."

        report = SessionReport(
            run_id=self.run_id,
            repo_path=str(orig_repo_root),
            timestamp=timestamp,
            config=active_config,
            role_models=role_models,
            discovered_hotspots=discovered,
            results=results,
            executive_summary=executive_summary,
        )

        out_dir = write_session_report(report, base_dir=self.output_base_dir)
        self._emit(
            {
                "type": "run_complete",
                "stage": "05_report",
                "output_dir": str(out_dir),
                "accepted_count": sum(1 for r in results if r.accepted),
                "total_count": len(results),
                "report": report.model_dump(mode="json"),
            }
        )
        return report
