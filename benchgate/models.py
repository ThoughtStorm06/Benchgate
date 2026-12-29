"""Shared Pydantic v2 data models for BenchGate."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

Language = str
SUPPORTED_LANGUAGES: tuple[str, ...] = ("python", "c", "cpp")

RoleName = Literal["setup", "profiler", "analyzer", "optimizer", "verifier", "reporter"]
ALL_ROLES: tuple[RoleName, ...] = (
    "setup",
    "profiler",
    "analyzer",
    "optimizer",
    "verifier",
    "reporter",
)


class HotspotSpec(BaseModel):
    """Specification of a target function to profile, optimize, and gate."""

    name: str
    file_path: str
    language: Language
    repo_root: str = "."
    input_factory: str | None = None
    bench_command: str | None = None
    comparison_mode: str = "exact"
    max_sql_queries: int | None = None
    description: str = ""
    pytest_targets: list[str] = Field(default_factory=list)
    pythonpath: list[str] = Field(default_factory=list)

    @property
    def target_key(self) -> str:
        return f"{self.file_path}:{self.name}"


class ProfiledHotspot(BaseModel):
    """A hotspot discovered during Stage 01 profiling/scanning."""

    name: str
    file_path: str
    language: Language
    lineno: int = 0
    tottime_ms: float = 0.0
    cumtime_ms: float = 0.0
    ncalls: int = 0
    pct_total: float = 0.0


class SymbolCard(BaseModel):
    """AST/brace-sliced symbol representation stored in CodebaseMemory."""

    name: str
    kind: str
    file_path: str
    language: Language
    lineno: int
    end_lineno: int
    signature: str
    docstring: str = ""
    source: str = ""
    calls: list[str] = Field(default_factory=list)
    constants: list[str] = Field(default_factory=list)
    use_cases: list[str] = Field(default_factory=list)
    file_hash: str = ""

    @property
    def symbol_key(self) -> str:
        return f"{self.file_path}:{self.name}"


class SliceResult(BaseModel):
    """Focused function slice extracted for minimal-token LLM prompts."""

    func_name: str
    file_path: str
    language: Language
    source: str
    imports_header: str = ""
    full_file_chars: int = 0
    slice_chars: int = 0
    token_savings_pct: float = 0.0
    called_symbols: list[str] = Field(default_factory=list)
    extracted_constants: list[str] = Field(default_factory=list)


class BenchmarkMetrics(BaseModel):
    """Tail-latency and resource metrics from isolated subprocess runs."""

    p50_ms: float
    p90_ms: float
    p95_ms: float
    p99_ms: float
    mean_ms: float
    min_ms: float
    max_ms: float
    runs: int
    warmup: int
    sql_query_count: int | None = None
    peak_memory_kb: float | None = None


class SanitizerResult(BaseModel):
    """Outcome of static or runtime safety/memory sanitizer checks."""

    passed: bool
    tool: str
    findings: list[str] = Field(default_factory=list)
    raw_output: str = ""


class EdgeCase(BaseModel):
    """A single differential edge test case (built-in or synthesized)."""

    name: str
    inputs: Any
    rationale: str = ""
    source: str = "builtin"


class GateResult(BaseModel):
    """Deterministic correctness, safety, and tail-latency gate verdict."""

    passed: bool
    syntax_ok: bool
    sanitizer_ok: bool
    equivalence_ok: bool
    edge_cases_ok: bool
    pytest_ok: bool | None = None
    sql_gate_ok: bool = True
    latency_gate_ok: bool = False
    p99_improvement_pct: float = 0.0
    speedup_x: float = 1.0
    failure_reasons: list[str] = Field(default_factory=list)
    sanitizer: SanitizerResult | None = None
    edge_cases_run: int = 0
    details: dict[str, Any] = Field(default_factory=dict)


class AttemptRecord(BaseModel):
    """Audit record for a single optimization + verification attempt."""

    attempt: int
    model_used: str
    proposed_code: str
    unified_diff: str
    symbols_fetched: list[str] = Field(default_factory=list)
    baseline: BenchmarkMetrics
    patched: BenchmarkMetrics | None = None
    gate: GateResult
    diagnosis: str = ""


class HotspotResult(BaseModel):
    """Complete optimization outcome for a single hotspot."""

    spec: HotspotSpec
    slice_info: SliceResult
    baseline: BenchmarkMetrics
    attempts: list[AttemptRecord] = Field(default_factory=list)
    accepted: bool = False
    applied: bool = False
    user_decision: str = "pending"
    final_metrics: BenchmarkMetrics | None = None
    final_diff: str = ""
    skills_used: list[str] = Field(default_factory=list)
    role_models: dict[str, str] = Field(default_factory=dict)


class RunConfig(BaseModel):
    """Configuration for a BenchGate dual-loop optimization session."""

    repo_path: str = "shop_metrics_demo"
    targets: list[str] = Field(default_factory=list)
    languages: list[str] = Field(default_factory=lambda: ["python", "c", "cpp"])
    entrypoint: str | None = None
    runs: int = 50
    warmup: int = 5
    max_retries: int = 3
    concurrency: int = 1
    min_p99_improvement_pct: float = 5.0
    dry_run: bool = False
    auto_approve: bool = False
    apply_patches: bool = False
    use_pytest: bool = True
    discover: bool = True
    synthesize_tests: str = "auto"
    setup_mode: str = "auto"
    keep_setup_env: bool = False
    python_executable: str | None = None
    pytest_targets: list[str] = Field(default_factory=list)
    role_models: dict[str, str] = Field(default_factory=dict)


class RepoSnapshot(BaseModel):
    """Bounded read-only structural snapshot produced by Stage 00 repo inspection."""

    repo_root: str
    has_benchgate_toml: bool
    top_level_entries: list[str] = Field(default_factory=list)
    detected_languages: list[str] = Field(default_factory=list)
    python_packaging: list[str] = Field(default_factory=list)
    native_build_system: str = "standalone"
    readme_excerpt: str = ""
    sample_source_files: list[str] = Field(default_factory=list)
    sample_test_files: list[str] = Field(default_factory=list)
    candidate_public_modules: list[str] = Field(default_factory=list)


class SetupCandidateTarget(BaseModel):
    """A candidate hotspot target identified by the Stage 00 Setup Agent."""

    file_path: str
    symbol: str
    language: str = "python"
    comparison_mode: str = "exact"
    pytest_targets: list[str] = Field(default_factory=list)


class SetupPlan(BaseModel):
    """Declarative onboarding plan synthesized by Stage 00 SetupAgent."""

    languages: list[str] = Field(default_factory=list)
    pythonpath: list[str] = Field(default_factory=list)
    install_strategy: str = "none"
    extra_packages: list[str] = Field(default_factory=list)
    workload_filename: str = "_benchgate_workload.py"
    workload_code: str = ""
    entrypoint: str | None = None
    test_command: str | None = None
    pytest_targets: list[str] = Field(default_factory=list)
    candidate_targets: list[SetupCandidateTarget] = Field(default_factory=list)
    rationale: str = ""


class EphemeralWorkspace(BaseModel):
    """Metadata for an isolated Stage 00 ephemeral repository copy and runtime."""

    setup_root: str
    orig_repo_root: str
    repo_copy: str
    venv_python: str | None = None
    generated_files: list[str] = Field(default_factory=list)
    plan: SetupPlan | None = None
    smoke_ok: bool = False
    attempts_used: int = 0


class SessionReport(BaseModel):
    """Top-level report for an entire BenchGate session."""

    run_id: str
    repo_path: str
    timestamp: str
    config: RunConfig
    role_models: dict[str, str] = Field(default_factory=dict)
    discovered_hotspots: list[ProfiledHotspot] = Field(default_factory=list)
    results: list[HotspotResult] = Field(default_factory=list)
    executive_summary: str = ""
    output_dir: str = ""
