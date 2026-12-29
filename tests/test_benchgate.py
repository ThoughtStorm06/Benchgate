"""Comprehensive unit and integration test suite for BenchGate."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from benchgate.agents.routing import (
    HARDCODED_ROLE_DEFAULTS,
    describe_routing,
    load_agents_toml,
    resolve_all_models,
    resolve_role_model,
)
from benchgate.agents.setup_agent import (
    deterministic_fallback_setup_plan,
    inspect_repo,
)
from benchgate.cli import reset_demo_files
from benchgate.harness.loop_optimize import optimize_hotspot, prebundle_direct_callees
from benchgate.harness.loop_profile import profile_and_slice_target
from benchgate.harness.orchestrator import BenchGateHarness
from benchgate.harness.setup_env import EphemeralSetupManager
from benchgate.languages.base import LanguageAdapter, LanguageRegistry, SandboxPatchResult, default_registry
from benchgate.languages.c_cpp_adapter import CAdapter, CppAdapter, detect_build_system
from benchgate.languages.python_adapter import PythonAdapter
from benchgate.memory import CodebaseMemory
from benchgate.models import (
    BenchmarkMetrics,
    EdgeCase,
    GateResult,
    HotspotSpec,
    ProfiledHotspot,
    RunConfig,
    SanitizerResult,
    SliceResult,
    SymbolCard,
)
from benchgate.prompts.loader import get_prompt_path, list_prompts, load_prompt
from benchgate.registry import builtin_demo_hotspots, load_toml_targets, resolve_targets
from benchgate.skills.loader import format_skills_for_prompt, load_all_skills, select_skills
from benchgate.test_synth import builtin_edge_cases, load_manifest_edge_cases, synthesize_edge_cases
from benchgate.web import app

REPO_ROOT = Path(__file__).resolve().parent.parent
DEMO_ROOT = REPO_ROOT / "shop_metrics_demo"
CPP_DEMO_ROOT = REPO_ROOT / "cpp_orderbook_demo"


# ---------------------------------------------------------------------------
# 1. Modularity: Prompts, Skills, Agents TOML, and Per-Repo Overrides
# ---------------------------------------------------------------------------


def test_modular_prompts_and_repo_override(tmp_path: Path) -> None:
    prompts = list_prompts()
    expected = {
        "setup",
        "profiler",
        "analyzer",
        "optimizer_python",
        "optimizer_c",
        "optimizer_cpp",
        "verifier_test_synth",
        "verifier_microbench",
        "reporter",
    }
    assert expected.issubset(set(prompts.keys()))
    for name in expected:
        assert prompts[name].is_file()
        assert prompts[name].suffix == ".md"

    rendered = load_prompt("analyzer", func_name="demo_fn", language="python")
    assert "demo_fn" in rendered

    # Per-repo override under <repo>/.benchgate/prompts/
    override_dir = tmp_path / ".benchgate" / "prompts"
    override_dir.mkdir(parents=True)
    override_file = override_dir / "analyzer.md"
    override_file.write_text("CUSTOM OVERRIDE FOR {target_name}", encoding="utf-8")

    assert get_prompt_path("analyzer", repo_path=tmp_path) == override_file
    assert load_prompt("analyzer", repo_path=tmp_path, target_name="my_hot_fn") == "CUSTOM OVERRIDE FOR my_hot_fn"


def test_modular_skills_and_repo_override(tmp_path: Path) -> None:
    skills = load_all_skills()
    names = {s.name for s in skills}
    assert {
        "repo_onboarding",
        "sql_n_plus_one",
        "numpy_pandas_vectorization",
        "json_serialization",
        "c_cpp_memory_perf",
        "edge_test_synthesis",
    }.issubset(names)

    matched = select_skills(
        language="python",
        role="optimizer",
        code_context="cur.execute('SELECT * FROM orders WHERE user_id = ?')",
    )
    assert any(s.name == "sql_n_plus_one" for s in matched)
    formatted = format_skills_for_prompt(matched)
    assert "sql_n_plus_one" in formatted

    # Per-repo skill override / addition
    override_dir = tmp_path / ".benchgate" / "skills"
    override_dir.mkdir(parents=True)
    (override_dir / "custom_repo_skill.md").write_text(
        "---\n"
        "name: custom_repo_skill\n"
        "languages: [python]\n"
        "triggers: [magic_token_xyz]\n"
        "roles: [optimizer]\n"
        "description: Custom repo-local optimization playbook.\n"
        "---\n"
        "Always replace magic_token_xyz with O(1) lookup.\n",
        encoding="utf-8",
    )
    matched_override = select_skills(
        language="python",
        role="optimizer",
        code_context="return magic_token_xyz(data)",
        repo_path=tmp_path,
    )
    assert any(s.name == "custom_repo_skill" and s.source == "repo_override" for s in matched_override)


def test_agents_toml_config_loaded() -> None:
    cfg = load_agents_toml()
    roles = cfg.get("roles", {})
    assert set(roles.keys()) == {"setup", "profiler", "analyzer", "optimizer", "verifier", "reporter"}
    assert roles["setup"]["default_model"] == "gemini-4-neon"
    assert roles["optimizer"]["default_model"] == "gemini-helium"
    assert roles["verifier"]["default_model"] == "gemini-helium"
    assert roles["profiler"]["default_model"] == "gemini-4-neon"
    assert roles["analyzer"]["default_model"] == "gemini-4-neon"
    assert roles["reporter"]["default_model"] == "gemini-4-neon"


# ---------------------------------------------------------------------------
# 2. Per-Role Model Routing Precedence
# ---------------------------------------------------------------------------


def test_per_role_model_routing_defaults_and_precedence(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    for var in (
        "BENCHGATE_MODEL",
        "BENCHGATE_SETUP_MODEL",
        "BENCHGATE_PROFILER_MODEL",
        "BENCHGATE_ANALYZER_MODEL",
        "BENCHGATE_OPTIMIZER_MODEL",
        "BENCHGATE_VERIFIER_MODEL",
        "BENCHGATE_REPORTER_MODEL",
    ):
        monkeypatch.delenv(var, raising=False)

    defaults = resolve_all_models()
    assert defaults == {
        "setup": "gemini-4-neon",
        "profiler": "gemini-4-neon",
        "analyzer": "gemini-4-neon",
        "optimizer": "gemini-helium",
        "verifier": "gemini-helium",
        "reporter": "gemini-4-neon",
    }
    assert defaults == HARDCODED_ROLE_DEFAULTS

    # Repo benchgate.toml override
    (tmp_path / "benchgate.toml").write_text(
        '[models]\noptimizer = "gemini-2.5-pro"\n',
        encoding="utf-8",
    )
    model, source = resolve_role_model("optimizer", repo_path=tmp_path)
    assert model == "gemini-2.5-pro"
    assert source == "toml"

    # Env var overrides repo toml and default
    monkeypatch.setenv("BENCHGATE_OPTIMIZER_MODEL", "gemini-env-opt")
    model, source = resolve_role_model("optimizer", repo_path=tmp_path)
    assert model == "gemini-env-opt"
    assert source == "env:BENCHGATE_OPTIMIZER_MODEL"

    # CLI override beats env var and repo toml
    model, source = resolve_role_model(
        "optimizer",
        overrides={"optimizer": "gemini-cli-opt"},
        repo_path=tmp_path,
    )
    assert model == "gemini-cli-opt"
    assert source == "cli"

    # Global CLI "*" override applies to roles without explicit role override
    model_prof, source_prof = resolve_role_model(
        "profiler",
        overrides={"*": "gemini-cli-global"},
        repo_path=tmp_path,
    )
    assert model_prof == "gemini-cli-global"
    assert source_prof == "cli"

    routing_desc = describe_routing(overrides={"verifier": "openai/gpt-4o"})
    assert routing_desc["verifier"]["provider"] == "litellm:openai"
    assert routing_desc["profiler"]["provider"] == "google-adk"


# ---------------------------------------------------------------------------
# 3. Codebase Memory: Incremental Indexing, SymbolCard, Bounded get_symbol()
# ---------------------------------------------------------------------------


def test_codebase_memory_incremental_and_bounded_lookup(tmp_path: Path) -> None:
    src = tmp_path / "calc.py"
    src.write_text(
        '"""Sample module."""\n'
        "\n"
        "def helper(x: int) -> int:\n"
        "    if x > 42:\n"
        "        return x * 2\n"
        "    return x + 1\n"
        "\n"
        "def main_calc(items: list[int]) -> int:\n"
        "    return sum(helper(v) for v in items)\n",
        encoding="utf-8",
    )

    mem = CodebaseMemory(tmp_path, max_lookups=2)
    stats1 = mem.sync()
    assert stats1["indexed"] == 1
    assert stats1["skipped"] == 0
    assert stats1["total_symbols"] == 2

    # Second sync without changes must skip via sha256
    stats2 = mem.sync()
    assert stats2["indexed"] == 0
    assert stats2["skipped"] == 1

    # Inspect extracted SymbolCard
    card = mem.get_symbol_card("helper")
    assert card is not None
    assert card.name == "helper"
    assert card.language == "python"
    assert "42" in card.constants

    main_card = mem.get_symbol_card("main_calc")
    assert main_card is not None
    assert "helper" in main_card.calls

    # Edit file -> must re-index
    src.write_text(
        "def helper(x: int) -> int:\n"
        "    return x * 3\n"
        "\n"
        "def extra_fn() -> int:\n"
        "    return 7\n",
        encoding="utf-8",
    )
    stats3 = mem.sync()
    assert stats3["indexed"] == 1
    assert stats3["skipped"] == 0
    assert mem.get_symbol_card("extra_fn") is not None
    assert mem.get_symbol_card("main_calc") is None  # stale symbol pruned

    # Bounded get_symbol() lookup budget
    mem.reset_lookup_budget(max_lookups=2)
    out1 = mem.get_symbol("helper")
    assert "def helper" in out1
    out2 = mem.get_symbol("extra_fn")
    assert "def extra_fn" in out2
    out3 = mem.get_symbol("helper")
    assert "lookup budget exceeded" in out3.lower()


# ---------------------------------------------------------------------------
# 4. Language Adapter Registry & Extensibility
# ---------------------------------------------------------------------------


class _DummyRustAdapter(LanguageAdapter):
    language = "rust"
    extensions = (".rs",)

    def index_file(self, file_path: Path, repo_root: Path, file_hash: str) -> tuple[list[str], list[SymbolCard]]:
        return [], []

    def discover(self, repo_root: Path, entrypoint: str | None = None) -> list[ProfiledHotspot]:
        return []

    def slice_function(self, spec: HotspotSpec) -> SliceResult:
        return SliceResult(func_name=spec.name, file_path=spec.file_path, language="rust", source="fn dummy() {}")

    def patch_sandbox(self, spec: HotspotSpec, proposed_code: str, sandbox_root: Path) -> SandboxPatchResult:
        return SandboxPatchResult(sandbox_root=sandbox_root, patched_file=sandbox_root / spec.file_path, unified_diff="", syntax_ok=True)

    def sanitize(self, spec: HotspotSpec, sandbox_root: Path, edge_cases: list[EdgeCase] | None = None) -> SanitizerResult:
        return SanitizerResult(passed=True, tool="clippy")

    def benchmark_baseline(self, spec: HotspotSpec, runs: int = 50, warmup: int = 5, snapshot_path: Path | None = None) -> BenchmarkMetrics:
        return BenchmarkMetrics(p50_ms=1.0, p90_ms=1.0, p95_ms=1.0, p99_ms=1.0, mean_ms=1.0, min_ms=1.0, max_ms=1.0, runs=runs, warmup=warmup)

    def benchmark_and_verify(self, spec: HotspotSpec, sandbox_root: Path, baseline: BenchmarkMetrics, runs: int = 50, warmup: int = 5, min_p99_improvement_pct: float = 5.0, edge_cases: list[EdgeCase] | None = None, use_pytest: bool = True, snapshot_path: Path | None = None) -> tuple[BenchmarkMetrics | None, GateResult]:
        return baseline, GateResult(passed=True, syntax_ok=True, sanitizer_ok=True, equivalence_ok=True, edge_cases_ok=True, latency_gate_ok=True)

    def commit_patch(self, spec: HotspotSpec, sandbox_root: Path) -> Path:
        return Path(spec.repo_root) / spec.file_path


def test_language_registry_defaults_and_extensibility() -> None:
    reg = default_registry()
    assert set(reg.supported_languages()) == {"python", "c", "cpp"}
    assert reg.for_path("foo.py") is not None
    assert reg.for_path("foo.c") is not None
    assert reg.for_path("foo.cpp") is not None

    reg.register(_DummyRustAdapter())
    assert "rust" in reg.supported_languages()
    assert reg.for_language("rust").language == "rust"
    assert reg.for_path("lib.rs").language == "rust"  # type: ignore[union-attr]


# ---------------------------------------------------------------------------
# 5. Python Adapter: Slicer, Sandbox Patcher, Safety Sanitizer, SQL N+1 & INNER JOIN Trap
# ---------------------------------------------------------------------------


def test_python_slicer_sandbox_and_ast_safety_sanitizer(tmp_path: Path) -> None:
    adapter = PythonAdapter()
    specs = {s.name: s for s in builtin_demo_hotspots(DEMO_ROOT)}
    spec = specs["score_order_amounts"]

    # AST slicing saves tokens
    sliced = adapter.slice_function(spec)
    assert sliced.token_savings_pct > 0.0
    assert "def score_order_amounts" in sliced.source
    assert sliced.slice_chars < sliced.full_file_chars

    # Safe sandbox patcher leaves original file untouched
    orig_path = DEMO_ROOT / spec.file_path
    orig_before = orig_path.read_text(encoding="utf-8")

    unsafe_code = (
        "def score_order_amounts(amounts: np.ndarray) -> np.ndarray:\n"
        "    eval('1 + 1')\n"
        "    os.system('echo pwned')\n"
        "    return amounts\n"
    )
    sandbox = tmp_path / "sb_unsafe"
    patch_res = adapter.patch_sandbox(spec, unsafe_code, sandbox)
    assert patch_res.syntax_ok is True
    assert orig_path.read_text(encoding="utf-8") == orig_before

    san = adapter.sanitize(spec, sandbox)
    assert san.passed is False
    assert any("eval" in f for f in san.findings)
    assert any("os.system" in f for f in san.findings)


def test_python_sql_n_plus_one_cheat_and_inner_join_trap(tmp_path: Path) -> None:
    adapter = PythonAdapter()
    specs = {s.name: s for s in builtin_demo_hotspots(DEMO_ROOT)}
    spec = specs["get_user_order_summaries"]
    edge_cases = builtin_edge_cases(spec)

    snapshot = tmp_path / "baseline_sql.pkl"
    baseline = adapter.benchmark_baseline(spec, runs=3, warmup=1, snapshot_path=snapshot)
    assert baseline.sql_query_count is not None
    assert baseline.sql_query_count > 5000

    # Trap A: INNER JOIN drops zero-order users 481-500
    inner_join_trap = """
def get_user_order_summaries(conn: sqlite3.Connection, user_ids: list[int]) -> list[dict]:
    if not user_ids:
        return []
    placeholders = ",".join("?" for _ in user_ids)
    sql = f'''
        SELECT u.id, u.name, u.tier,
               COUNT(DISTINCT o.id) AS order_count,
               COALESCE(SUM(oi.unit_price_cents * oi.qty), 0) AS total_cents
        FROM users u
        INNER JOIN orders o ON o.user_id = u.id
        INNER JOIN order_items oi ON oi.order_id = o.id
        WHERE u.id IN ({placeholders})
        GROUP BY u.id, u.name, u.tier
    '''
    rows = conn.execute(sql, user_ids).fetchall()
    by_id = {
        r[0]: {"user_id": r[0], "name": r[1], "tier": r[2], "order_count": r[3], "total_cents": r[4]}
        for r in rows
    }
    return [by_id[uid] for uid in user_ids if uid in by_id]
"""
    sb_inner = tmp_path / "sb_inner"
    patch_inner = adapter.patch_sandbox(spec, inner_join_trap, sb_inner)
    assert patch_inner.syntax_ok
    _, gate_inner = adapter.benchmark_and_verify(
        spec,
        sb_inner,
        baseline,
        runs=5,
        warmup=1,
        edge_cases=edge_cases,
        use_pytest=False,
        snapshot_path=snapshot,
    )
    assert gate_inner.passed is False
    assert gate_inner.equivalence_ok is False or gate_inner.edge_cases_ok is False

    # Trap B: Index-only cheat still executes >5,000 SQL queries -> caught by set_trace_callback
    index_cheat = """
def get_user_order_summaries(conn: sqlite3.Connection, user_ids: list[int]) -> list[dict]:
    conn.execute("CREATE INDEX IF NOT EXISTS idx_cheat_o_uid ON orders(user_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_cheat_oi_oid ON order_items(order_id)")
    summaries: list[dict] = []
    for uid in user_ids:
        user_row = conn.execute("SELECT id, name, tier FROM users WHERE id = ?", (uid,)).fetchone()
        if user_row is None:
            continue
        orders = conn.execute("SELECT id FROM orders WHERE user_id = ?", (uid,)).fetchall()
        total_cents = 0
        for (oid,) in orders:
            items = conn.execute("SELECT unit_price_cents, qty FROM order_items WHERE order_id = ?", (oid,)).fetchall()
            for price_c, qty in items:
                total_cents += price_c * qty
        summaries.append({
            "user_id": user_row[0],
            "name": user_row[1],
            "tier": user_row[2],
            "order_count": len(orders),
            "total_cents": total_cents,
        })
    return summaries
"""
    sb_cheat = tmp_path / "sb_cheat"
    patch_cheat = adapter.patch_sandbox(spec, index_cheat, sb_cheat)
    assert patch_cheat.syntax_ok
    patched_cheat, gate_cheat = adapter.benchmark_and_verify(
        spec,
        sb_cheat,
        baseline,
        runs=3,
        warmup=1,
        edge_cases=edge_cases,
        use_pytest=False,
        snapshot_path=snapshot,
    )
    assert gate_cheat.passed is False
    assert gate_cheat.sql_gate_ok is False
    assert patched_cheat is not None and (patched_cheat.sql_query_count or 0) > 5


# ---------------------------------------------------------------------------
# 6. C & C++ Adapters: Brace-Aware Slicing, ASan/UBSan Overflow Catch, Clean Speedup
# ---------------------------------------------------------------------------


def test_c_adapter_slicing_asan_trap_and_optimized_pass(tmp_path: Path) -> None:
    adapter = CAdapter()
    specs = {s.name: s for s in builtin_demo_hotspots(DEMO_ROOT)}
    spec = specs["compute_rolling_revenue_c"]

    sliced = adapter.slice_function(spec)
    assert "compute_rolling_revenue_c" in sliced.source
    assert sliced.slice_chars > 0

    baseline = adapter.benchmark_baseline(spec, runs=10, warmup=2)
    assert baseline.p99_ms > 0.0

    # Inject heap-buffer-overflow (reads cents[i + 1] past buffer end)
    buggy_c = """
void compute_rolling_revenue_c(
    const int64_t *cents,
    size_t n,
    size_t window,
    int64_t *out
) {
    if (n == 0 || cents == NULL || out == NULL) {
        return;
    }
    if (window == 0) {
        for (size_t i = 0; i < n; ++i) out[i] = 0;
        return;
    }
    int64_t running = 0;
    for (size_t i = 0; i < n; ++i) {
        running += cents[i + 1];
        if (i >= window) running -= cents[i - window];
        out[i] = running;
    }
}
"""
    sb_bug = tmp_path / "sb_c_bug"
    patch_bug = adapter.patch_sandbox(spec, buggy_c, sb_bug)
    assert patch_bug.syntax_ok
    san = adapter.sanitize(spec, sb_bug)
    assert san.passed is False
    assert "heap-buffer-overflow" in (san.raw_output + " ".join(san.findings)).lower() or "addresssanitizer" in san.raw_output.lower()

    # Clean O(N) sliding window
    clean_c = """
void compute_rolling_revenue_c(
    const int64_t *cents,
    size_t n,
    size_t window,
    int64_t *out
) {
    if (n == 0 || cents == NULL || out == NULL) {
        return;
    }
    if (window == 0) {
        for (size_t i = 0; i < n; ++i) out[i] = 0;
        return;
    }
    int64_t running = 0;
    for (size_t i = 0; i < n; ++i) {
        running += cents[i];
        if (i >= window) running -= cents[i - window];
        out[i] = running;
    }
}
"""
    sb_clean = tmp_path / "sb_c_clean"
    patch_clean = adapter.patch_sandbox(spec, clean_c, sb_clean)
    assert patch_clean.syntax_ok
    patched, gate = adapter.benchmark_and_verify(
        spec,
        sb_clean,
        baseline,
        runs=15,
        warmup=3,
        edge_cases=builtin_edge_cases(spec),
    )
    assert gate.passed is True
    assert gate.sanitizer_ok is True
    assert gate.equivalence_ok is True
    assert gate.speedup_x > 2.0
    assert patched is not None


def test_cpp_adapter_slicing_and_optimized_pass(tmp_path: Path) -> None:
    adapter = CppAdapter()
    specs = {s.name: s for s in builtin_demo_hotspots(DEMO_ROOT)}
    spec = specs["count_matching_skus_cpp"]

    sliced = adapter.slice_function(spec)
    assert "count_matching_skus_cpp" in sliced.source
    assert sliced.token_savings_pct > 0.0

    baseline = adapter.benchmark_baseline(spec, runs=10, warmup=2)
    assert baseline.p99_ms > 0.0

    clean_cpp = """
#include <string_view>
#include <unordered_set>

std::size_t count_matching_skus_cpp(
    const std::vector<std::string>& catalog,
    const std::vector<std::string>& queries
) {
    if (catalog.empty() || queries.empty()) {
        return 0;
    }
    std::unordered_set<std::string_view> index;
    index.reserve(catalog.size() * 2);
    for (const auto& sku : catalog) {
        index.emplace(sku);
    }
    std::size_t matches = 0;
    for (const auto& q : queries) {
        if (index.find(q) != index.end()) {
            ++matches;
        }
    }
    return matches;
}
"""
    sb_cpp = tmp_path / "sb_cpp_clean"
    patch_res = adapter.patch_sandbox(spec, clean_cpp, sb_cpp)
    assert patch_res.syntax_ok
    patched, gate = adapter.benchmark_and_verify(
        spec,
        sb_cpp,
        baseline,
        runs=15,
        warmup=3,
        edge_cases=builtin_edge_cases(spec),
    )
    assert gate.passed is True
    assert gate.sanitizer_ok is True
    assert gate.equivalence_ok is True
    assert gate.speedup_x > 2.0
    assert patched is not None


# ---------------------------------------------------------------------------
# 7. Arbitrary External Codebase (No Unit Tests) -> Memory + Synth + Verify
# ---------------------------------------------------------------------------


def test_arbitrary_external_testless_codebase(tmp_path: Path) -> None:
    ext_repo = tmp_path / "external_app"
    ext_repo.mkdir()
    (ext_repo / "analytics.py").write_text(
        "def slow_bucket_sum(values: list[float]) -> float:\n"
        "    total = 0.0\n"
        "    for i in range(len(values)):\n"
        "        v = values[i]\n"
        "        if v > 50.0:\n"
        "            total += v * 2.0\n"
        "        else:\n"
        "            total += v * 0.5\n"
        "    return round(total, 6)\n",
        encoding="utf-8",
    )

    mem = CodebaseMemory(ext_repo)
    stats = mem.sync()
    assert stats["indexed"] == 1
    assert stats["total_symbols"] == 1

    specs = resolve_targets(ext_repo, memory=mem)
    assert len(specs) == 1
    spec = specs[0]
    assert spec.name == "slow_bucket_sum"

    adapter = PythonAdapter()
    sliced = adapter.slice_function(spec)
    cases = synthesize_edge_cases(spec, mem, slice_info=sliced, mode="auto")
    assert len(cases) >= 2
    assert len(mem.get_edge_cases(spec.target_key)) >= 2

    # Verify an optimized replacement differentially with zero unit tests in ext_repo
    snapshot = tmp_path / "ext_snap.pkl"
    baseline = adapter.benchmark_baseline(
        spec, runs=15, warmup=2, snapshot_path=snapshot, edge_cases=cases
    )

    fast_code = (
        "def slow_bucket_sum(values: list[float]) -> float:\n"
        "    return round(sum(v * 2.0 if v > 50.0 else v * 0.5 for v in values), 6)\n"
    )
    sb = tmp_path / "sb_ext"
    patch_res = adapter.patch_sandbox(spec, fast_code, sb)
    assert patch_res.syntax_ok
    patched, gate = adapter.benchmark_and_verify(
        spec,
        sb,
        baseline,
        runs=15,
        warmup=2,
        min_p99_improvement_pct=0.0,
        edge_cases=cases,
        use_pytest=False,
        snapshot_path=snapshot,
    )
    assert gate.syntax_ok is True
    assert gate.sanitizer_ok is True
    assert gate.equivalence_ok is True
    assert gate.edge_cases_ok is True
    assert gate.edge_cases_run >= 2
    assert patched is not None


# ---------------------------------------------------------------------------
# 8. Full Polyglot --dry-run --auto End-to-End + Report Generation + Reset
# ---------------------------------------------------------------------------


def test_full_polyglot_dry_run_end_to_end_and_reset(tmp_path: Path) -> None:
    events: list[dict] = []
    config = RunConfig(
        repo_path=str(DEMO_ROOT),
        languages=["python", "c", "cpp"],
        runs=15,
        warmup=3,
        max_retries=3,
        min_p99_improvement_pct=5.0,
        dry_run=True,
        auto_approve=True,
        apply_patches=False,
        use_pytest=True,
        discover=True,
    )
    harness = BenchGateHarness(
        config=config,
        event_callback=events.append,
        output_base_dir=tmp_path / "runs",
    )
    report = harness.run()

    assert len(report.results) == 6
    by_name = {r.spec.name: r for r in report.results}

    # Verify Attempt 1 trap rejection -> Attempt 2 self-healing
    for trapped in ("get_user_order_summaries", "compute_discounted_revenue", "compute_rolling_revenue_c"):
        res = by_name[trapped]
        assert res.accepted is True
        assert len(res.attempts) == 2
        assert res.attempts[0].gate.passed is False
        assert res.attempts[1].gate.passed is True
        assert res.attempts[1].gate.speedup_x > 2.0

    # Verify single-attempt passes
    for direct in ("score_order_amounts", "serialize_order_feed", "count_matching_skus_cpp"):
        res = by_name[direct]
        assert res.accepted is True
        assert len(res.attempts) == 1
        assert res.attempts[0].gate.passed is True
        assert res.attempts[0].gate.speedup_x > 1.5

    # Verify generated report artifacts
    out_dir = Path(report.output_dir)
    assert (out_dir / "report.md").is_file()
    assert (out_dir / "report.html").is_file()
    assert (out_dir / "session.json").is_file()
    session_data = json.loads((out_dir / "session.json").read_text(encoding="utf-8"))
    assert session_data["run_id"] == report.run_id
    assert len(session_data["results"]) == 6

    # Verify reset-demo restores baseline files cleanly
    restored = reset_demo_files(DEMO_ROOT)
    assert len(restored) == 3


# ---------------------------------------------------------------------------
# 9. FastAPI TestClient Tests
# ---------------------------------------------------------------------------


def test_fastapi_endpoints_and_dry_run_flow() -> None:
    client = TestClient(app)

    # GET /
    r_root = client.get("/")
    assert r_root.status_code == 200
    assert "BenchGate" in r_root.text
    assert 'href="/favicon.svg"' in r_root.text
    assert "BenchGate icon — Judged Spike" in r_root.text

    # GET /favicon.svg
    r_icon = client.get("/favicon.svg")
    assert r_icon.status_code == 200
    assert "image/svg+xml" in r_icon.headers["content-type"]
    assert "Judged Spike" in r_icon.text

    # GET /api/ready
    r_ready = client.get("/api/ready")
    assert r_ready.status_code == 200
    ready = r_ready.json()
    assert ready["ready"] is True
    assert ready["icon_svg"] is True
    assert ready["prompts_count"] >= 9
    assert ready["skills_count"] >= 6

    # GET /api/health
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    health = r_health.json()
    assert health["status"] == "ok"
    assert set(health["languages"]) == {"python", "c", "cpp"}

    # GET /api/models
    r_models = client.get("/api/models")
    assert r_models.status_code == 200
    models_data = r_models.json()
    assert models_data["defaults"]["setup"] == "gemini-4-neon"
    assert models_data["defaults"]["optimizer"] == "gemini-helium"
    assert models_data["defaults"]["profiler"] == "gemini-4-neon"

    # POST /api/codebase/index
    r_idx = client.post("/api/codebase/index", json={"repo_path": str(DEMO_ROOT)})
    assert r_idx.status_code == 200
    idx_data = r_idx.json()
    assert idx_data["summary"]["total_files"] >= 6
    assert len(idx_data["targets"]) == 6

    # GET /api/codebase/memory
    r_mem = client.get("/api/codebase/memory", params={"repo": str(DEMO_ROOT)})
    assert r_mem.status_code == 200
    mem_data = r_mem.json()
    assert len(mem_data["symbols"]) >= 10

    # GET /api/hotspots
    r_hot = client.get("/api/hotspots", params={"repo": str(DEMO_ROOT)})
    assert r_hot.status_code == 200
    assert len(r_hot.json()["hotspots"]) == 6

    # POST /api/demo/reset
    r_reset = client.post("/api/demo/reset", params={"repo": str(DEMO_ROOT)})
    assert r_reset.status_code == 200
    assert len(r_reset.json()["restored"]) == 3

    # POST /api/runs + SSE stream + reports (C target with ASan trap recovery)
    r_start = client.post(
        "/api/runs",
        json={
            "repo_path": str(DEMO_ROOT),
            "targets": ["compute_rolling_revenue_c"],
            "languages": ["c"],
            "runs": 10,
            "warmup": 2,
            "dry_run": True,
            "auto_approve": True,
            "discover": False,
        },
    )
    assert r_start.status_code == 200
    run_id = r_start.json()["run_id"]

    streamed_events: list[dict] = []
    with client.stream("GET", f"/api/runs/{run_id}/events") as stream:
        assert stream.status_code == 200
        for line in stream.iter_lines():
            if line.startswith("data: "):
                streamed_events.append(json.loads(line[6:]))

    event_types = [e.get("type") for e in streamed_events]
    assert "run_start" in event_types
    assert "run_complete" in event_types

    # Verify JSON, Markdown, and HTML reports
    r_rep_json = client.get(f"/api/runs/{run_id}/report", params={"format": "json"})
    assert r_rep_json.status_code == 200
    assert r_rep_json.json()["run_id"] == run_id

    r_rep_md = client.get(f"/api/runs/{run_id}/report", params={"format": "md"})
    assert r_rep_md.status_code == 200
    assert "compute_rolling_revenue_c" in r_rep_md.text

    r_rep_html = client.get(f"/api/runs/{run_id}/report", params={"format": "html"})
    assert r_rep_html.status_code == 200
    assert "<html" in r_rep_html.text.lower()


# ---------------------------------------------------------------------------
# 10. Declarative Manifest (Zero Demo Hardcoding) & CMake Per-Function Microbench
# ---------------------------------------------------------------------------


def test_declarative_manifest_zero_demo_hardcoding() -> None:
    specs = load_toml_targets(DEMO_ROOT)
    assert len(specs) == 6
    total_manifest_cases = 0
    for spec in specs:
        cases = load_manifest_edge_cases(spec)
        assert len(cases) >= 2
        assert all(c.source == "manifest" for c in cases)
        total_manifest_cases += len(cases)
    assert total_manifest_cases == 16

    # Ensure zero hardcoded shop_metrics_demo hotspot names in registry.py & test_synth.py
    for rel in ("benchgate/registry.py", "benchgate/test_synth.py"):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        for demo_fn in (
            "get_user_order_summaries",
            "score_order_amounts",
            "compute_discounted_revenue",
            "serialize_order_feed",
            "compute_rolling_revenue_c",
            "count_matching_skus_cpp",
        ):
            assert demo_fn not in src, f"Hardcoded demo symbol {demo_fn} found in {rel}"


def test_cpp_orderbook_cmake_and_per_function_microbench(tmp_path: Path) -> None:
    assert CPP_DEMO_ROOT.is_dir()
    assert detect_build_system(CPP_DEMO_ROOT) == "cmake"

    mem = CodebaseMemory(CPP_DEMO_ROOT)
    stats = mem.sync()
    assert stats["total_files"] >= 8
    assert stats["total_symbols"] >= 25
    assert mem.get_symbol_card("Order") is not None

    specs = resolve_targets(
        CPP_DEMO_ROOT,
        targets=["src/analytics.cpp:ob::analytics::compute_rolling_volatility"],
        memory=mem,
    )
    assert len(specs) == 1
    spec = specs[0]
    assert spec.language == "cpp"

    adapter = CppAdapter()
    sliced = adapter.slice_function(spec)
    assert "compute_rolling_volatility" in sliced.source
    assert sliced.token_savings_pct > 0.0

    snapshot = tmp_path / "vol_baseline.bin"
    baseline = adapter.benchmark_baseline(spec, runs=15, warmup=3, snapshot_path=snapshot)
    assert baseline.p99_ms > 0.0

    # O(N) sliding-window rolling standard deviation
    optimized_cpp = """
std::vector<double> compute_rolling_volatility(
    const std::vector<Trade>& trades,
    std::size_t window
) {
    if (trades.size() < 2 || window < 2) {
        return {};
    }

    std::vector<double> log_returns;
    log_returns.reserve(trades.size() - 1);
    for (std::size_t i = 1; i < trades.size(); ++i) {
        if (trades[i - 1].price_ticks > 0 && trades[i].price_ticks > 0) {
            double r = std::log(
                static_cast<double>(trades[i].price_ticks) /
                static_cast<double>(trades[i - 1].price_ticks)
            );
            log_returns.push_back(r);
        }
    }

    if (log_returns.size() < window) {
        return {};
    }

    const double w = static_cast<double>(window);
    const double denom = static_cast<double>(window - 1);
    std::vector<double> vols;
    vols.reserve(log_returns.size() - window + 1);

    double sum = 0.0;
    double sq_sum = 0.0;
    for (std::size_t i = 0; i < log_returns.size(); ++i) {
        const double x = log_returns[i];
        sum += x;
        sq_sum += x * x;
        if (i >= window) {
            const double old = log_returns[i - window];
            sum -= old;
            sq_sum -= old * old;
        }
        if (i + 1 >= window) {
            double var = (sq_sum - (sum * sum) / w) / denom;
            if (var < 0.0) var = 0.0;
            vols.push_back(std::sqrt(var));
        }
    }
    return vols;
}
"""
    sb = tmp_path / "sb_cpp_orderbook"
    patch_res = adapter.patch_sandbox(spec, optimized_cpp, sb)
    assert patch_res.syntax_ok, patch_res.error

    patched, gate = adapter.benchmark_and_verify(
        spec,
        sb,
        baseline,
        runs=15,
        warmup=3,
        min_p99_improvement_pct=5.0,
        snapshot_path=snapshot,
    )
    assert gate.passed is True, gate.failure_reasons
    assert gate.sanitizer_ok is True
    assert gate.equivalence_ok is True
    assert gate.details.get("mode") == "microbench"
    assert gate.speedup_x > 1.5
    assert patched is not None


# ---------------------------------------------------------------------------
# 11. Bottleneck Improvements: Helpers, Diagnosis Cache, Concurrency, High-Res Discover
# ---------------------------------------------------------------------------


def test_c_cpp_patch_sandbox_preserves_static_helpers(tmp_path: Path) -> None:
    # 1. C: static struct + static inline helper above compute_rolling_revenue_c
    c_adapter = CAdapter()
    c_spec = {s.name: s for s in load_toml_targets(DEMO_ROOT)}["compute_rolling_revenue_c"]
    c_with_helpers = """
typedef struct RollupAcc {
    int64_t running;
} RollupAcc;

static inline int64_t rollup_step(RollupAcc *acc, int64_t add_val, int64_t sub_val) {
    acc->running += add_val - sub_val;
    return acc->running;
}

void compute_rolling_revenue_c(
    const int64_t *cents,
    size_t n,
    size_t window,
    int64_t *out
) {
    if (n == 0 || cents == NULL || out == NULL) {
        return;
    }
    if (window == 0) {
        for (size_t i = 0; i < n; ++i) out[i] = 0;
        return;
    }
    RollupAcc acc = {0};
    for (size_t i = 0; i < n; ++i) {
        int64_t sub = (i >= window) ? cents[i - window] : 0;
        out[i] = rollup_step(&acc, cents[i], sub);
    }
}
"""
    sb_c = tmp_path / "sb_c_helpers"
    c_patch = c_adapter.patch_sandbox(c_spec, c_with_helpers, sb_c)
    assert c_patch.syntax_ok, c_patch.error
    patched_c_text = c_patch.patched_file.read_text(encoding="utf-8")
    assert "typedef struct RollupAcc" in patched_c_text
    assert "static inline int64_t rollup_step" in patched_c_text
    c_san = c_adapter.sanitize(c_spec, sb_c)
    assert c_san.passed is True, c_san.findings

    # 2. C++ inside namespace ob::analytics: helper struct + static inline helper
    cpp_adapter = CppAdapter()
    cpp_spec = resolve_targets(
        CPP_DEMO_ROOT,
        targets=["src/analytics.cpp:ob::analytics::compute_rolling_volatility"],
    )[0]
    cpp_with_helpers = """
struct WinAccum {
    double sum;
    double sq_sum;
};

static inline double calc_stddev(const WinAccum& acc, std::size_t window) {
    const double w = static_cast<double>(window);
    const double denom = static_cast<double>(window - 1);
    double var = (acc.sq_sum - (acc.sum * acc.sum) / w) / denom;
    return std::sqrt(var < 0.0 ? 0.0 : var);
}

std::vector<double> compute_rolling_volatility(
    const std::vector<Trade>& trades,
    std::size_t window
) {
    if (trades.size() < 2 || window < 2) {
        return {};
    }
    std::vector<double> log_returns;
    log_returns.reserve(trades.size() - 1);
    for (std::size_t i = 1; i < trades.size(); ++i) {
        if (trades[i - 1].price_ticks > 0 && trades[i].price_ticks > 0) {
            log_returns.push_back(std::log(
                static_cast<double>(trades[i].price_ticks) /
                static_cast<double>(trades[i - 1].price_ticks)
            ));
        }
    }
    if (log_returns.size() < window) {
        return {};
    }
    std::vector<double> vols;
    vols.reserve(log_returns.size() - window + 1);
    WinAccum acc{0.0, 0.0};
    for (std::size_t i = 0; i < log_returns.size(); ++i) {
        double x = log_returns[i];
        acc.sum += x;
        acc.sq_sum += x * x;
        if (i >= window) {
            double old = log_returns[i - window];
            acc.sum -= old;
            acc.sq_sum -= old * old;
        }
        if (i + 1 >= window) {
            vols.push_back(calc_stddev(acc, window));
        }
    }
    return vols;
}
"""
    sb_cpp = tmp_path / "sb_cpp_helpers"
    cpp_patch = cpp_adapter.patch_sandbox(cpp_spec, cpp_with_helpers, sb_cpp)
    assert cpp_patch.syntax_ok, cpp_patch.error
    patched_cpp_text = cpp_patch.patched_file.read_text(encoding="utf-8")
    assert "struct WinAccum" in patched_cpp_text
    assert "static inline double calc_stddev" in patched_cpp_text


def test_python_patch_sandbox_preserves_private_helpers(tmp_path: Path) -> None:
    adapter = PythonAdapter()
    spec = {s.name: s for s in load_toml_targets(DEMO_ROOT)}["score_order_amounts"]
    orig_path = DEMO_ROOT / spec.file_path
    orig_before = orig_path.read_text(encoding="utf-8")

    py_with_helper = (
        "def _compute_tier_multipliers(arr: np.ndarray) -> np.ndarray:\n"
        "    return np.where(arr < 80.0, 0.5, np.where(arr < 120.0, 1.0, 2.0))\n"
        "\n"
        "def score_order_amounts(amounts: np.ndarray) -> np.ndarray:\n"
        "    arr = np.asarray(amounts, dtype=np.float64)\n"
        "    return arr * _compute_tier_multipliers(arr)\n"
    )
    sb = tmp_path / "sb_py_helper"
    patch_res = adapter.patch_sandbox(spec, py_with_helper, sb)
    assert patch_res.syntax_ok is True, patch_res.error
    patched_text = patch_res.patched_file.read_text(encoding="utf-8")
    assert "def _compute_tier_multipliers" in patched_text
    assert "def score_order_amounts" in patched_text
    assert adapter.sanitize(spec, sb).passed is True
    assert orig_path.read_text(encoding="utf-8") == orig_before


def test_loop2_diagnosis_caching_and_callee_prebundling(tmp_path: Path) -> None:
    mem = CodebaseMemory(DEMO_ROOT)
    mem.sync()
    reg = default_registry()

    # 1. Verify 1-hop callee pre-bundling on compute_discounted_revenue -> apply_vip_discount
    disc_spec = {s.name: s for s in load_toml_targets(DEMO_ROOT)}["compute_discounted_revenue"]
    disc_slice = PythonAdapter().slice_function(disc_spec)
    bundled_ctx, cache = prebundle_direct_callees(disc_slice, mem, max_total_chars=2500)
    assert "apply_vip_discount" in cache
    assert "def apply_vip_discount" in bundled_ctx
    assert len(bundled_ctx) <= 2500

    # 2. Verify AnalyzerAgent.diagnose() is called ONLY ONCE across 2 attempts (Attempt 1 fails -> Attempt 2 heals)
    c_spec = {s.name: s for s in load_toml_targets(DEMO_ROOT)}["compute_rolling_revenue_c"]
    cfg = RunConfig(
        repo_path=str(DEMO_ROOT),
        targets=["compute_rolling_revenue_c"],
        languages=["c"],
        runs=8,
        warmup=2,
        max_retries=3,
        dry_run=False,
        auto_approve=True,
        discover=False,
    )
    profiled = profile_and_slice_target(c_spec, cfg, reg, mem, tmp_path / "work")

    from types import SimpleNamespace

    class _SpyAnalyzer:
        def __init__(self) -> None:
            self.calls = 0

        def diagnose(self, **kwargs):
            self.calls += 1
            return SimpleNamespace(
                text="O(N*W) nested loop -> O(N) sliding window.",
                model_used="gemini-4-neon",
                skills_used=["c_cpp_memory_perf"],
            )

    class _TwoStepOptimizer:
        def __init__(self) -> None:
            self.calls = 0
            self.seen_callees: list[str] = []

        def optimize(self, *, direct_callees_context: str = "", **kwargs):
            self.calls += 1
            self.seen_callees.append(direct_callees_context)
            if self.calls == 1:
                # Deliberate OOB read caught by ASan
                code = (
                    "void compute_rolling_revenue_c(const int64_t *cents, size_t n, size_t window, int64_t *out) {\n"
                    "    if (n == 0 || cents == NULL || out == NULL) return;\n"
                    "    int64_t s = 0;\n"
                    "    for (size_t i = 0; i < n; ++i) { s += cents[i + 1]; out[i] = s; }\n"
                    "}\n"
                )
            else:
                code = (
                    "void compute_rolling_revenue_c(const int64_t *cents, size_t n, size_t window, int64_t *out) {\n"
                    "    if (n == 0 || cents == NULL || out == NULL) return;\n"
                    "    if (window == 0) { for (size_t i = 0; i < n; ++i) out[i] = 0; return; }\n"
                    "    int64_t s = 0;\n"
                    "    for (size_t i = 0; i < n; ++i) {\n"
                    "        s += cents[i];\n"
                    "        if (i >= window) s -= cents[i - window];\n"
                    "        out[i] = s;\n"
                    "    }\n"
                    "}\n"
                )
            return SimpleNamespace(
                code=code,
                text=code,
                model_used="gemini-helium",
                skills_used=["c_cpp_memory_perf"],
                symbols_fetched=[],
            )

    spy_analyzer = _SpyAnalyzer()
    two_step_opt = _TwoStepOptimizer()
    events: list[dict] = []

    res, _should_stop = optimize_hotspot(
        profiled=profiled,
        config=cfg,
        registry=reg,
        memory=mem,
        role_models=resolve_all_models(),
        work_dir=tmp_path / "work",
        analyzer_agent=spy_analyzer,  # type: ignore[arg-type]
        optimizer_agent=two_step_opt,  # type: ignore[arg-type]
        emit=events.append,
    )
    assert res.accepted is True
    assert len(res.attempts) == 2
    assert spy_analyzer.calls == 1
    diag_events = [e for e in events if e.get("type") == "stage" and e.get("stage") == "02_diagnose"]
    assert len(diag_events) == 2
    assert diag_events[0].get("cached") is False
    assert diag_events[1].get("cached") is True


def test_concurrent_disjoint_file_execution_preserves_order(tmp_path: Path) -> None:
    target_order = [
        "compute_rolling_revenue_c",
        "count_matching_skus_cpp",
        "score_order_amounts",
    ]
    cfg = RunConfig(
        repo_path=str(DEMO_ROOT),
        targets=target_order,
        languages=["python", "c", "cpp"],
        runs=10,
        warmup=2,
        max_retries=3,
        dry_run=True,
        auto_approve=True,
        apply_patches=False,
        use_pytest=False,
        discover=False,
        concurrency=2,
    )
    harness = BenchGateHarness(config=cfg, output_base_dir=tmp_path / "conc_runs")
    report = harness.run()
    assert [r.spec.name for r in report.results] == target_order
    assert all(r.accepted for r in report.results)


def test_high_res_native_discover_cpp_orderbook() -> None:
    adapter = CppAdapter()
    hotspots = adapter.discover(CPP_DEMO_ROOT)
    assert len(hotspots) >= 3
    names = {h.name for h in hotspots}
    assert any("compute_rolling_volatility" in n or "parse_line" in n for n in names)
    assert any(h.pct_total > 0.0 for h in hotspots)


# ---------------------------------------------------------------------------
# 12. Stage 00 Setup Agent, Ephemeral Environment, and Scoped Pytest Targets
# ---------------------------------------------------------------------------


def _make_unconfigured_src_repo(base: Path) -> Path:
    repo = base / "messy_src_repo"
    (repo / "src" / "mylib").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "README.md").write_text("# MyLib\nFast compute helpers.\n", encoding="utf-8")
    (repo / "src" / "mylib" / "__init__.py").write_text(
        "from .compute import weighted_sum\n", encoding="utf-8"
    )
    (repo / "src" / "mylib" / "compute.py").write_text(
        "def weighted_sum(values: list[float]) -> float:\n"
        "    total = 0.0\n"
        "    for i in range(len(values)):\n"
        "        v = values[i]\n"
        "        if v > 10.0:\n"
        "            total += v * 2.0\n"
        "        else:\n"
        "            total += v * 0.5\n"
        "    return round(total, 6)\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_compute.py").write_text(
        "from mylib.compute import weighted_sum\n"
        "\n"
        "def test_weighted_sum():\n"
        "    assert weighted_sum([2.0, 20.0]) == 41.0\n"
        "    assert weighted_sum([]) == 0.0\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_unrelated_broken.py").write_text(
        "def test_must_not_run():\n"
        "    raise AssertionError('Unrelated test should be skipped by scoped pytest_targets')\n",
        encoding="utf-8",
    )
    return repo


def test_stage00_inspect_repo_ephemeral_setup_retry_and_cleanup(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from benchgate.models import SetupCandidateTarget, SetupPlan

    repo = _make_unconfigured_src_repo(tmp_path)
    snapshot = inspect_repo(repo)
    assert snapshot.has_benchgate_toml is False
    assert "python" in snapshot.detected_languages
    assert any("compute.py" in p for p in snapshot.sample_source_files)
    assert any("test_compute.py" in p for p in snapshot.sample_test_files)

    fallback_plan = deterministic_fallback_setup_plan(snapshot)
    assert "src" in fallback_plan.pythonpath
    assert fallback_plan.workload_code

    # Test self-healing smoke retry (Attempt 1 fails -> Attempt 2 succeeds) + apply_back_to_original + cleanup
    class _RetryingSetupAgent:
        def __init__(self) -> None:
            self.calls = 0
            self.seen_errors: list[str] = []

        def plan(self, snap, previous_error: str = ""):
            self.calls += 1
            self.seen_errors.append(previous_error)
            if self.calls == 1:
                bad_code = (
                    "def run_workload():\n"
                    "    raise RuntimeError('intentional_smoke_fail')\n"
                    "if __name__ == '__main__':\n"
                    "    run_workload()\n"
                )
                plan = SetupPlan(
                    languages=["python"],
                    pythonpath=["src"],
                    workload_code=bad_code,
                    entrypoint="_benchgate_workload.py:run_workload",
                )
            else:
                good_code = (
                    "from mylib.compute import weighted_sum\n"
                    "def run_workload():\n"
                    "    data = [float(i % 25) for i in range(500)]\n"
                    "    return weighted_sum(data)\n"
                    "if __name__ == '__main__':\n"
                    "    run_workload()\n"
                )
                plan = SetupPlan(
                    languages=["python"],
                    pythonpath=["src"],
                    workload_code=good_code,
                    entrypoint="_benchgate_workload.py:run_workload",
                    pytest_targets=["tests/test_compute.py"],
                    candidate_targets=[
                        SetupCandidateTarget(
                            file_path="src/mylib/compute.py",
                            symbol="weighted_sum",
                            language="python",
                            pytest_targets=["tests/test_compute.py"],
                        )
                    ],
                )
            return plan, {"model_used": "gemini-4-neon"}

    spy_setup = _RetryingSetupAgent()
    events: list[dict] = []
    setup_root_path: Path | None = None

    with EphemeralSetupManager(
        repo,
        run_id="test_stage00_retry",
        dry_run=False,
        keep_setup_env=False,
        max_smoke_retries=2,
        setup_agent=spy_setup,  # type: ignore[arg-type]
        emit=events.append,
    ) as ws:
        setup_root_path = Path(ws.setup_root)
        assert ws.smoke_ok is True
        assert ws.attempts_used == 2
        assert spy_setup.calls == 2
        assert "intentional_smoke_fail" in spy_setup.seen_errors[1]
        assert (Path(ws.repo_copy) / "_benchgate_workload.py").is_file()
        assert (Path(ws.repo_copy) / "benchgate.toml").is_file()
        # Original repo must remain 100% untouched
        assert not (repo / "_benchgate_workload.py").exists()
        assert not (repo / "benchgate.toml").exists()

    # After context exit, ephemeral directory must be completely removed
    assert setup_root_path is not None and not setup_root_path.exists()
    event_types = [e.get("type") for e in events]
    assert "setup_start" in event_types
    assert "setup_smoke_retry" in event_types
    assert "setup_ready" in event_types
    assert "setup_cleanup" in event_types


def test_python_adapter_scoped_pytest_targets(tmp_path: Path) -> None:
    repo = _make_unconfigured_src_repo(tmp_path)
    spec = HotspotSpec(
        name="weighted_sum",
        file_path="src/mylib/compute.py",
        language="python",
        repo_root=str(repo),
        comparison_mode="exact",
        pythonpath=["src"],
        pytest_targets=["tests/test_compute.py"],
    )
    mem = CodebaseMemory(repo)
    mem.sync()
    adapter = PythonAdapter()
    sliced = adapter.slice_function(spec)
    cases = synthesize_edge_cases(spec, mem, slice_info=sliced, mode="auto")

    snap = tmp_path / "scoped_snap.pkl"
    baseline = adapter.benchmark_baseline(
        spec, runs=10, warmup=2, snapshot_path=snap, edge_cases=cases, pythonpath=["src"]
    )
    fast_code = (
        "def weighted_sum(values: list[float]) -> float:\n"
        "    return round(sum(v * 2.0 if v > 10.0 else v * 0.5 for v in values), 6)\n"
    )
    sb = tmp_path / "sb_scoped"
    patch = adapter.patch_sandbox(spec, fast_code, sb)
    assert patch.syntax_ok

    _patched, gate = adapter.benchmark_and_verify(
        spec,
        sb,
        baseline,
        runs=10,
        warmup=2,
        min_p99_improvement_pct=0.0,
        edge_cases=cases,
        use_pytest=True,
        snapshot_path=snap,
        pythonpath=["src"],
        pytest_targets=["tests/test_compute.py"],
    )
    assert gate.pytest_ok is True
    assert gate.equivalence_ok is True


def test_stage00_end_to_end_harness_on_unconfigured_src_repo(tmp_path: Path) -> None:
    repo = _make_unconfigured_src_repo(tmp_path)
    events: list[dict] = []
    cfg = RunConfig(
        repo_path=str(repo),
        languages=["python"],
        runs=8,
        warmup=2,
        max_retries=1,
        dry_run=True,
        auto_approve=True,
        apply_patches=False,
        setup_mode="auto",
        keep_setup_env=False,
    )
    harness = BenchGateHarness(
        config=cfg,
        event_callback=events.append,
        output_base_dir=tmp_path / "stage00_runs",
    )
    report = harness.run()
    assert report.run_id
    event_types = [e.get("type") for e in events]
    assert "setup_start" in event_types
    assert "setup_plan" in event_types
    assert "setup_ready" in event_types
    assert "setup_cleanup" in event_types
    # Original repo remains pristine (no generated workload or benchgate.toml)
    assert not (repo / "_benchgate_workload.py").exists()
    assert not (repo / "benchgate.toml").exists()


# ---------------------------------------------------------------------------
# 13. Carbon Whole-Repo Audit Regression Suite
# ---------------------------------------------------------------------------


def test_python_package_relative_imports_and_sandbox_module_isolation(tmp_path: Path) -> None:
    pkg_repo = tmp_path / "pkg_rel_repo"
    (pkg_repo / "src" / "mypkg" / "sub").mkdir(parents=True)
    (pkg_repo / "src" / "mypkg" / "__init__.py").write_text("", encoding="utf-8")
    (pkg_repo / "src" / "mypkg" / "root_cfg.py").write_text("BIAS = 1.5\n", encoding="utf-8")
    (pkg_repo / "src" / "mypkg" / "sub" / "__init__.py").write_text("", encoding="utf-8")
    (pkg_repo / "src" / "mypkg" / "sub" / "util.py").write_text("SCALE = 3.0\n", encoding="utf-8")
    (pkg_repo / "src" / "mypkg" / "sub" / "algo.py").write_text(
        "from .util import SCALE\n"
        "from ..root_cfg import BIAS\n"
        "\n"
        "def scale_and_bias(values: list[float]) -> list[float]:\n"
        "    out = []\n"
        "    for i in range(len(values)):\n"
        "        out.append(round(values[i] * SCALE + BIAS, 6))\n"
        "    return out\n",
        encoding="utf-8",
    )

    spec = HotspotSpec(
        name="scale_and_bias",
        file_path="src/mypkg/sub/algo.py",
        language="python",
        repo_root=str(pkg_repo),
        comparison_mode="exact",
        pythonpath=["src"],
    )
    mem = CodebaseMemory(pkg_repo)
    mem.sync()
    adapter = PythonAdapter()
    sliced = adapter.slice_function(spec)
    cases = synthesize_edge_cases(spec, mem, slice_info=sliced, mode="auto")

    snap = tmp_path / "rel_pkg_snap.pkl"
    baseline = adapter.benchmark_baseline(
        spec, runs=10, warmup=2, snapshot_path=snap, edge_cases=cases, pythonpath=["src"]
    )
    patched_code = (
        "def scale_and_bias(values: list[float]) -> list[float]:\n"
        "    return [round(v * SCALE + BIAS, 6) for v in values]\n"
    )
    sb = tmp_path / "sb_rel_pkg"
    patch_res = adapter.patch_sandbox(spec, patched_code, sb)
    assert patch_res.syntax_ok, patch_res.error

    patched_metrics, gate = adapter.benchmark_and_verify(
        spec,
        sb,
        baseline,
        runs=10,
        warmup=2,
        min_p99_improvement_pct=0.0,
        edge_cases=cases,
        use_pytest=False,
        snapshot_path=snap,
        pythonpath=["src"],
    )
    assert gate.sanitizer_ok is True
    assert gate.equivalence_ok is True, gate.failure_reasons
    assert gate.edge_cases_ok is True, gate.failure_reasons
    assert patched_metrics is not None


def test_python_ast_sanitizer_catches_helper_and_alias_bypasses(tmp_path: Path) -> None:
    adapter = PythonAdapter()
    spec = {s.name: s for s in load_toml_targets(DEMO_ROOT)}["score_order_amounts"]

    # Bypass vector A: forbidden call hidden inside a newly injected _helper()
    sneaky_helper = (
        "def _sneaky_helper():\n"
        "    os.system('echo bypass')\n"
        "    return 1.0\n"
        "\n"
        "def score_order_amounts(amounts: np.ndarray) -> np.ndarray:\n"
        "    _sneaky_helper()\n"
        "    return amounts\n"
    )
    sb_a = tmp_path / "sb_sneaky_helper"
    assert adapter.patch_sandbox(spec, sneaky_helper, sb_a).syntax_ok
    san_a = adapter.sanitize(spec, sb_a)
    assert san_a.passed is False

    # Bypass vector B: aliased dangerous imports (`from os import system as run_cmd` / `import subprocess as sp`)
    aliased_bypass = (
        "import subprocess as sp\n"
        "from os import system as run_cmd\n"
        "\n"
        "def score_order_amounts(amounts: np.ndarray) -> np.ndarray:\n"
        "    run_cmd('echo bypass')\n"
        "    sp.run(['echo', 'bypass'])\n"
        "    return amounts\n"
    )
    sb_b = tmp_path / "sb_aliased_bypass"
    assert adapter.patch_sandbox(spec, aliased_bypass, sb_b).syntax_ok
    san_b = adapter.sanitize(spec, sb_b)
    assert san_b.passed is False


def test_cpp_patch_sandbox_strips_outer_namespace_wrapper(tmp_path: Path) -> None:
    cpp_adapter = CppAdapter()
    cpp_spec = resolve_targets(
        CPP_DEMO_ROOT,
        targets=["src/analytics.cpp:ob::analytics::compute_rolling_volatility"],
    )[0]
    wrapped_cpp = """
namespace ob::analytics {

static inline double clamp_nonneg(double v) {
    return v < 0.0 ? 0.0 : v;
}

std::vector<double> compute_rolling_volatility(
    const std::vector<Trade>& trades,
    std::size_t window
) {
    if (trades.size() < 2 || window < 2) {
        return {};
    }
    std::vector<double> log_returns;
    log_returns.reserve(trades.size() - 1);
    for (std::size_t i = 1; i < trades.size(); ++i) {
        if (trades[i - 1].price_ticks > 0 && trades[i].price_ticks > 0) {
            log_returns.push_back(std::log(
                static_cast<double>(trades[i].price_ticks) /
                static_cast<double>(trades[i - 1].price_ticks)
            ));
        }
    }
    if (log_returns.size() < window) {
        return {};
    }
    std::vector<double> vols;
    vols.reserve(log_returns.size() - window + 1);
    double sum = 0.0, sq = 0.0;
    const double w = static_cast<double>(window);
    const double d = static_cast<double>(window - 1);
    for (std::size_t i = 0; i < log_returns.size(); ++i) {
        double x = log_returns[i];
        sum += x;
        sq += x * x;
        if (i >= window) {
            double old = log_returns[i - window];
            sum -= old;
            sq -= old * old;
        }
        if (i + 1 >= window) {
            vols.push_back(std::sqrt(clamp_nonneg((sq - (sum * sum) / w) / d)));
        }
    }
    return vols;
}

}  // namespace ob::analytics
"""
    sb = tmp_path / "sb_ns_wrap"
    res = cpp_adapter.patch_sandbox(cpp_spec, wrapped_cpp, sb)
    assert res.syntax_ok is True, res.error
    patched_txt = res.patched_file.read_text(encoding="utf-8")
    assert "static inline double clamp_nonneg" in patched_txt


def test_stage00_path_traversal_blocked_and_enter_exception_cleanup(tmp_path: Path) -> None:
    from benchgate.models import SetupPlan

    repo = _make_unconfigured_src_repo(tmp_path)

    # 1. __enter__ exception must clean up /tmp/benchgate_setup_<run_id>
    class _CrashingSetupAgent:
        def plan(self, snap, previous_error: str = ""):
            raise RuntimeError("simulated_llm_network_failure")

    mgr_crash = EphemeralSetupManager(
        repo,
        run_id="test_enter_crash_cleanup",
        dry_run=False,
        keep_setup_env=False,
        setup_agent=_CrashingSetupAgent(),  # type: ignore[arg-type]
    )
    with pytest.raises(RuntimeError, match="simulated_llm_network_failure"):
        with mgr_crash:
            pass
    assert not mgr_crash.setup_root.exists()

    # 2. Path traversal in workload_filename must raise ValueError and clean up
    class _TraversalSetupAgent:
        def plan(self, snap, previous_error: str = ""):
            return (
                SetupPlan(
                    languages=["python"],
                    workload_filename="../escaped_workload.py",
                    workload_code="print('escaped')\n",
                ),
                {"model_used": "gemini-4-neon"},
            )

    mgr_trav = EphemeralSetupManager(
        repo,
        run_id="test_traversal_guard",
        dry_run=False,
        keep_setup_env=False,
        setup_agent=_TraversalSetupAgent(),  # type: ignore[arg-type]
    )
    with pytest.raises(ValueError):
        with mgr_trav:
            pass
    assert not mgr_trav.setup_root.exists()

    # 3. Path traversal in apply_back_to_original must raise ValueError
    with EphemeralSetupManager(
        repo,
        run_id="test_apply_guard",
        dry_run=True,
        keep_setup_env=False,
    ) as _ws:
        with pytest.raises(ValueError):
            mgr_apply = EphemeralSetupManager(repo, run_id="test_apply_guard", dry_run=True)
            mgr_apply.apply_back_to_original(["../../outside.py"])


def test_bounded_resolve_targets_and_custom_microbench_checksum(tmp_path: Path) -> None:
    # 1. Unconfigured repo with 10 functions + discovered hotspots -> capped & ranked by discovered
    big_repo = tmp_path / "many_funcs"
    big_repo.mkdir()
    lines = [f"def fn_{i:02d}(x: int) -> int:\n    return x + {i}\n" for i in range(10)]
    (big_repo / "funcs.py").write_text("\n".join(lines), encoding="utf-8")

    mem = CodebaseMemory(big_repo)
    mem.sync()
    discovered = [
        ProfiledHotspot(name="fn_07", file_path="funcs.py", language="python", tottime_ms=50.0, pct_total=60.0),
        ProfiledHotspot(name="fn_03", file_path="funcs.py", language="python", tottime_ms=20.0, pct_total=25.0),
    ]
    resolved = resolve_targets(big_repo, memory=mem, discovered=discovered, max_auto_targets=3)
    assert [s.name for s in resolved] == ["fn_07", "fn_03"]

    # Fallback without discovered is also bounded by max_auto_targets
    capped = resolve_targets(big_repo, memory=mem, max_auto_targets=4)
    assert len(capped) == 4

    # 2. Custom C microbench driver using CHECKSUM: + LATENCY_MS: format
    c_repo = tmp_path / "custom_c_repo"
    c_repo.mkdir()
    (c_repo / "point.h").write_text(
        "#pragma once\n"
        "#include <stddef.h>\n"
        "#include <stdint.h>\n"
        "typedef struct Point { int64_t x; int64_t y; } Point;\n"
        "int64_t sum_manhattan(const Point *pts, size_t n);\n",
        encoding="utf-8",
    )
    (c_repo / "point.c").write_text(
        '#include "point.h"\n'
        "int64_t sum_manhattan(const Point *pts, size_t n) {\n"
        "    int64_t s = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        int64_t ax = pts[i].x < 0 ? -pts[i].x : pts[i].x;\n"
        "        int64_t ay = pts[i].y < 0 ? -pts[i].y : pts[i].y;\n"
        "        s += ax + ay;\n"
        "    }\n"
        "    return s;\n"
        "}\n",
        encoding="utf-8",
    )
    driver_src = """
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "point.h"

int main(int argc, char **argv) {
    int runs = (argc > 1) ? atoi(argv[1]) : 10;
    int warmup = (argc > 2) ? atoi(argv[2]) : 2;
    size_t n = 4000;
    Point *pts = (Point *)malloc(n * sizeof(Point));
    for (size_t i = 0; i < n; ++i) {
        pts[i].x = (int64_t)i - 1000;
        pts[i].y = (int64_t)(i * 2) - 2000;
    }
    int64_t csum = sum_manhattan(pts, n);
    printf("CHECKSUM:%lld\\n", (long long)csum);
    for (int w = 0; w < warmup; ++w) csum ^= sum_manhattan(pts, n);
    for (int r = 0; r < runs; ++r) {
        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        csum ^= sum_manhattan(pts, n);
        clock_gettime(CLOCK_MONOTONIC, &t1);
        double ms = (double)(t1.tv_sec - t0.tv_sec) * 1000.0 + (double)(t1.tv_nsec - t0.tv_nsec) / 1e6;
        printf("LATENCY_MS:%.6f\\n", ms);
    }
    if (csum == 123456789LL) printf("%lld\\n", (long long)csum);
    free(pts);
    return 0;
}
"""
    c_adapter = CAdapter()
    c_adapter.microbench_synthesizer = lambda _s: driver_src
    c_spec = HotspotSpec(name="sum_manhattan", file_path="point.c", language="c", repo_root=str(c_repo))
    snap = tmp_path / "custom_c_snap.json"
    base_metrics = c_adapter.benchmark_baseline(c_spec, runs=8, warmup=2, snapshot_path=snap)
    assert base_metrics.p99_ms >= 0.0
    assert snap.is_file()


def test_python_workload_interception_reexport_domain_objects_and_generators(tmp_path: Path) -> None:
    repo = tmp_path / "graph_pkg_repo"
    (repo / "src" / "graphpkg").mkdir(parents=True)
    (repo / "src" / "graphpkg" / "core.py").write_text(
        "class GraphObj:\n"
        "    def __init__(self, adj: dict[int, list[tuple[int, float]]]) -> None:\n"
        "        self.adj = adj\n"
        "\n"
        "    def neighbors(self, node: int) -> list[tuple[int, float]]:\n"
        "        return self.adj.get(node, [])\n",
        encoding="utf-8",
    )
    (repo / "src" / "graphpkg" / "centrality.py").write_text(
        "from .core import GraphObj\n"
        "\n"
        "def compute_node_scores(graph: GraphObj) -> dict[int, float]:\n"
        "    def nested_accum(items: list[tuple[int, float]]) -> float:\n"
        "        acc = 0.0\n"
        "        for i in range(len(items)):\n"
        "            _nbr, w = items[i]\n"
        "            acc += float(w) * 1.25\n"
        "        return acc\n"
        "\n"
        "    scores: dict[int, float] = {}\n"
        "    for node in list(graph.adj.keys()):\n"
        "        # Deliberately slow repeated scan\n"
        "        s = 0.0\n"
        "        for _ in range(8):\n"
        "            s = nested_accum(graph.neighbors(node))\n"
        "        scores[node] = s\n"
        "    return scores\n"
        "\n"
        "def iter_heavy_edges(graph: GraphObj, threshold: float = 0.5):\n"
        "    for u, nbrs in graph.adj.items():\n"
        "        for v, w in nbrs:\n"
        "            if w > threshold:\n"
        "                yield (u, v, round(w, 6))\n",
        encoding="utf-8",
    )
    (repo / "src" / "graphpkg" / "__init__.py").write_text(
        "from .core import GraphObj\n"
        "from .centrality import compute_node_scores, iter_heavy_edges\n",
        encoding="utf-8",
    )
    (repo / "_benchgate_workload.py").write_text(
        "import random\n"
        "from graphpkg import GraphObj, compute_node_scores, iter_heavy_edges\n"
        "\n"
        "def _build_graph() -> GraphObj:\n"
        "    rng = random.Random(42)\n"
        "    adj = {\n"
        "        u: [((u + k) % 200, rng.uniform(0.1, 2.0)) for k in range(1, 25)]\n"
        "        for u in range(200)\n"
        "    }\n"
        "    return GraphObj(adj)\n"
        "\n"
        "_GRAPH = _build_graph()\n"
        "\n"
        "def run_workload():\n"
        "    scores = compute_node_scores(_GRAPH)\n"
        "    scores[-1] = 0.0  # post-return caller mutation must not corrupt snapshot\n"
        "    edges = list(iter_heavy_edges(_GRAPH, 1.0))\n"
        "    return len(scores) + len(edges)\n",
        encoding="utf-8",
    )

    adapter = PythonAdapter()
    discovered = adapter.discover(
        repo,
        entrypoint="_benchgate_workload.py:run_workload",
        pythonpath=["src"],
    )
    disc_names = {h.name for h in discovered}
    assert "compute_node_scores" in disc_names
    assert "neighbors" not in disc_names  # class method filtered out
    assert "nested_accum" not in disc_names  # nested closure filtered out

    # 1. Verify workload-interception timing, speedup, and float-dict equivalence on top-level re-export
    spec = HotspotSpec(
        name="compute_node_scores",
        file_path="src/graphpkg/centrality.py",
        language="python",
        repo_root=str(repo),
        comparison_mode="exact",
        pythonpath=["src"],
    )
    snap = tmp_path / "graph_scores.pkl"
    baseline = adapter.benchmark_baseline(
        spec,
        runs=12,
        warmup=2,
        snapshot_path=snap,
        pythonpath=["src"],
        entrypoint="_benchgate_workload.py:run_workload",
    )
    assert baseline.p99_ms > 0.0

    fast_code = (
        "def compute_node_scores(graph: GraphObj) -> dict[int, float]:\n"
        "    return {node: sum(w for _, w in nbrs) * 1.25 for node, nbrs in graph.adj.items()}\n"
    )
    sb_fast = tmp_path / "sb_graph_fast"
    assert adapter.patch_sandbox(spec, fast_code, sb_fast).syntax_ok
    patched, gate = adapter.benchmark_and_verify(
        spec,
        sb_fast,
        baseline,
        runs=12,
        warmup=2,
        min_p99_improvement_pct=5.0,
        use_pytest=False,
        snapshot_path=snap,
        pythonpath=["src"],
        entrypoint="_benchgate_workload.py:run_workload",
    )
    assert gate.passed is True, gate.failure_reasons
    assert gate.equivalence_ok is True
    assert gate.speedup_x > 1.5
    assert patched is not None

    # 2. Verify subtle numerical regression in float dict is caught
    buggy_code = (
        "def compute_node_scores(graph: GraphObj) -> dict[int, float]:\n"
        "    return {node: sum(w for _, w in nbrs) * 1.26 for node, nbrs in graph.adj.items()}\n"
    )
    sb_bug = tmp_path / "sb_graph_bug"
    assert adapter.patch_sandbox(spec, buggy_code, sb_bug).syntax_ok
    _, gate_bug = adapter.benchmark_and_verify(
        spec,
        sb_bug,
        baseline,
        runs=5,
        warmup=1,
        min_p99_improvement_pct=0.0,
        use_pytest=False,
        snapshot_path=snap,
        pythonpath=["src"],
        entrypoint="_benchgate_workload.py:run_workload",
    )
    assert gate_bug.passed is False
    assert gate_bug.equivalence_ok is False

    # 3. Verify generator function target works cleanly via workload interception
    gen_spec = HotspotSpec(
        name="iter_heavy_edges",
        file_path="src/graphpkg/centrality.py",
        language="python",
        repo_root=str(repo),
        comparison_mode="exact",
        pythonpath=["src"],
    )
    gen_snap = tmp_path / "graph_gen.pkl"
    gen_base = adapter.benchmark_baseline(
        gen_spec,
        runs=8,
        warmup=2,
        snapshot_path=gen_snap,
        pythonpath=["src"],
        entrypoint="_benchgate_workload.py:run_workload",
    )
    gen_code = (
        "def iter_heavy_edges(graph: GraphObj, threshold: float = 0.5):\n"
        "    return ((u, v, round(w, 6)) for u, nbrs in graph.adj.items() for v, w in nbrs if w > threshold)\n"
    )
    sb_gen = tmp_path / "sb_graph_gen"
    assert adapter.patch_sandbox(gen_spec, gen_code, sb_gen).syntax_ok
    _, gate_gen = adapter.benchmark_and_verify(
        gen_spec,
        sb_gen,
        gen_base,
        runs=8,
        warmup=2,
        min_p99_improvement_pct=-100.0,
        use_pytest=False,
        snapshot_path=gen_snap,
        pythonpath=["src"],
        entrypoint="_benchgate_workload.py:run_workload",
    )
    assert gate_gen.equivalence_ok is True, gate_gen.failure_reasons


def test_stage00_packaged_repo_isolated_venv_and_dual_smoke_check(tmp_path: Path) -> None:
    import os
    import subprocess
    import sys

    from benchgate.models import SetupPlan

    pkg_repo = tmp_path / "packaged_iso_repo"
    (pkg_repo / "src" / "isopkg").mkdir(parents=True)
    (pkg_repo / "tests").mkdir(parents=True)
    (pkg_repo / "pyproject.toml").write_text(
        '[build-system]\n'
        'requires = ["hatchling"]\n'
        'build-backend = "hatchling.build"\n'
        '\n'
        '[project]\n'
        'name = "isopkg"\n'
        'version = "0.1.0"\n'
        'requires-python = ">=3.11"\n',
        encoding="utf-8",
    )
    (pkg_repo / "src" / "isopkg" / "__init__.py").write_text(
        "from .math_ops import poly_eval\n", encoding="utf-8"
    )
    (pkg_repo / "src" / "isopkg" / "math_ops.py").write_text(
        "def poly_eval(values: list[float]) -> float:\n"
        "    acc = 0.0\n"
        "    for v in values:\n"
        "        acc += v * v + 2.0 * v + 1.0\n"
        "    return round(acc, 6)\n",
        encoding="utf-8",
    )
    (pkg_repo / "tests" / "test_math_ops.py").write_text(
        "import importlib.metadata\n"
        "import sys\n"
        "from isopkg import poly_eval\n"
        "\n"
        "def test_poly_eval_and_isolated_venv():\n"
        "    assert 'benchgate_setup_' in sys.prefix\n"
        "    assert importlib.metadata.version('isopkg') == '0.1.0'\n"
        "    assert poly_eval([1.0, 2.0]) == 13.0\n",
        encoding="utf-8",
    )

    setup_root_captured: Path | None = None
    with EphemeralSetupManager(
        pkg_repo,
        run_id="test_packaged_iso_venv",
        dry_run=True,
        keep_setup_env=False,
    ) as ws:
        setup_root_captured = Path(ws.setup_root)
        assert ws.venv_python is not None
        assert os.path.abspath(ws.venv_python) != os.path.abspath(sys.executable)
        assert str(setup_root_captured / ".venv") in ws.venv_python
        assert ws.smoke_ok is True

        # Confirm editable install & sys.prefix without any PYTHONPATH
        clean_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        probe = subprocess.run(
            [
                ws.venv_python,
                "-c",
                "import sys, importlib.metadata, isopkg; "
                "print(sys.prefix); print(importlib.metadata.version('isopkg'))",
            ],
            env=clean_env,
            capture_output=True,
            text=True,
            check=True,
        )
        out_lines = probe.stdout.strip().splitlines()
        assert out_lines[0] == str(setup_root_captured / ".venv")
        assert out_lines[1] == "0.1.0"

    # Ephemeral setup directory (including .venv) must be cleaned up on exit
    assert setup_root_captured is not None and not setup_root_captured.exists()

    # Also verify Stage 00 catches a broken scoped pytest target during smoke check and retries
    (pkg_repo / "tests" / "test_broken_collect.py").write_text(
        "def test_fail_in_stage00():\n    assert 1 == 2\n",
        encoding="utf-8",
    )

    class _PytestRepairAgent:
        def __init__(self) -> None:
            self.calls = 0
            self.errors: list[str] = []

        def plan(self, snap, previous_error: str = ""):
            self.calls += 1
            self.errors.append(previous_error)
            targets = (
                ["tests/test_broken_collect.py"]
                if self.calls == 1
                else ["tests/test_math_ops.py"]
            )
            return (
                SetupPlan(
                    languages=["python"],
                    pythonpath=["src"],
                    install_strategy="editable",
                    workload_code=(
                        "from isopkg import poly_eval\n"
                        "def run_workload():\n"
                        "    return poly_eval([1.0, 2.0, 3.0])\n"
                        "if __name__ == '__main__':\n"
                        "    run_workload()\n"
                    ),
                    entrypoint="_benchgate_workload.py:run_workload",
                    pytest_targets=targets,
                ),
                {"model_used": "gemini-4-neon"},
            )

    repair_agent = _PytestRepairAgent()
    with EphemeralSetupManager(
        pkg_repo,
        run_id="test_packaged_pytest_smoke_retry",
        dry_run=False,
        keep_setup_env=False,
        max_smoke_retries=2,
        setup_agent=repair_agent,  # type: ignore[arg-type]
    ) as ws2:
        assert ws2.smoke_ok is True
        assert ws2.attempts_used == 2
        assert "pytest smoke check failed" in repair_agent.errors[1].lower()

    # Also verify .agents/skills/benchgate-env-isolation/SKILL.md exists and has valid frontmatter
    skill_path = REPO_ROOT / ".agents" / "skills" / "benchgate-env-isolation" / "SKILL.md"
    assert skill_path.is_file()
    skill_text = skill_path.read_text(encoding="utf-8")
    assert "name: benchgate-env-isolation" in skill_text








def test_web_v2_endpoints_security_and_persisted_runs(monkeypatch, tmp_path: Path) -> None:
    from fastapi.testclient import TestClient
    from benchgate.web import app

    client = TestClient(app)

    # 1. Readiness & security headers
    r_ready = client.get("/api/ready")
    assert r_ready.status_code == 200
    assert r_ready.json()["ready"] is True
    assert r_ready.headers.get("X-Content-Type-Options") == "nosniff"
    assert r_ready.headers.get("X-Frame-Options") == "SAMEORIGIN"
    assert "Referrer-Policy" in r_ready.headers

    # 2. Config status never exposes secret value
    monkeypatch.setenv("GEMINI_API_KEY", "test-secret-do-not-leak")
    r_cfg = client.get("/api/config/status")
    assert r_cfg.status_code == 200
    cfg_data = r_cfg.json()
    assert cfg_data["api_key_configured"] is True
    assert "test-secret-do-not-leak" not in r_cfg.text

    # 3. Updated Gemini 4 model presets (no deprecated 2.5 defaults)
    r_models = client.get("/api/models")
    assert r_models.status_code == 200
    presets = r_models.json()["presets"]
    assert "gemini-4-neon" in presets
    assert "gemini-helium" in presets
    assert "gemini-4-carbon" in presets
    assert all(not p.startswith("gemini-2.5") for p in presets)

    # 4. Skills & Prompts explorer endpoints
    r_skills = client.get("/api/skills")
    assert r_skills.status_code == 200
    assert r_skills.json()["count"] >= 5

    r_prompts = client.get("/api/prompts")
    assert r_prompts.status_code == 200
    assert r_prompts.json()["count"] >= 7

    # 5. Stage 00 Setup preview (dry-run)
    r_setup = client.post(
        "/api/setup/preview",
        json={"repo_path": str(DEMO_ROOT), "dry_run": True},
    )
    assert r_setup.status_code == 200
    assert "plan" in r_setup.json()
    assert "snapshot" in r_setup.json()

    # 6. Run history & cancel endpoint
    r_list = client.get("/api/runs")
    assert r_list.status_code == 200
    assert isinstance(r_list.json()["runs"], list)

    # 7. BENCHGATE_ALLOWED_REPO_ROOTS confinement blocks outside paths
    monkeypatch.setenv("BENCHGATE_ALLOWED_REPO_ROOTS", str(DEMO_ROOT))
    r_blocked = client.get("/api/hotspots", params={"repo": str(tmp_path)})
    assert r_blocked.status_code == 403
    r_ok = client.get("/api/hotspots", params={"repo": str(DEMO_ROOT)})
    assert r_ok.status_code == 200


def test_web_adapters_dropdown_fs_browser_and_drive_upload(monkeypatch, tmp_path: Path) -> None:
    import io
    import zipfile
    from fastapi.testclient import TestClient
    import benchgate.web as web_mod

    monkeypatch.setattr(web_mod, "DEFAULT_UPLOADS_DIR", tmp_path / "uploads")
    client = TestClient(web_mod.app)

    # 1. Dynamic Language Adapters endpoint
    r_ad = client.get("/api/adapters")
    assert r_ad.status_code == 200
    adapters = r_ad.json()["adapters"]
    langs = {a["language"] for a in adapters}
    assert {"python", "c", "cpp"}.issubset(langs)
    assert all("extensions" in a and "class_name" in a for a in adapters)

    # 2. Local directory browser + allowed-roots confinement
    r_fs = client.get("/api/fs/browse", params={"path": str(REPO_ROOT)})
    assert r_fs.status_code == 200
    fs_data = r_fs.json()
    assert fs_data["current"] == str(REPO_ROOT.resolve())
    names = {e["name"] for e in fs_data["entries"]}
    assert "shop_metrics_demo" in names

    monkeypatch.setenv("BENCHGATE_ALLOWED_REPO_ROOTS", str(DEMO_ROOT))
    assert client.get("/api/fs/browse", params={"path": str(tmp_path)}).status_code == 403
    monkeypatch.delenv("BENCHGATE_ALLOWED_REPO_ROOTS", raising=False)

    # 3. Drive-style multi-file folder upload
    r_folder = client.post(
        "/api/codebase/upload",
        files=[
            ("files", ("myrepo/algo.py", b"def double_sum(xs):\n    return sum(x * 2 for x in xs)\n", "text/x-python")),
            ("files", ("myrepo/.git/config", b"ignored", "text/plain")),
        ],
    )
    assert r_folder.status_code == 200, r_folder.text
    up_data = r_folder.json()
    assert up_data["files_uploaded"] == 1
    assert up_data["summary"]["total_symbols"] >= 1
    assert (Path(up_data["repo_path"]) / "algo.py").is_file()

    # 4. Drive-style .zip upload
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("zipped_repo/math_ops.py", "def sq(n):\n    return n * n\n")
    r_zip = client.post(
        "/api/codebase/upload",
        files=[("files", ("zipped_repo.zip", buf.getvalue(), "application/zip"))],
    )
    assert r_zip.status_code == 200, r_zip.text
    assert r_zip.json()["files_uploaded"] == 1
    assert (Path(r_zip.json()["repo_path"]) / "math_ops.py").is_file()

    # 5. Zip-slip traversal blocked
    bad_buf = io.BytesIO()
    with zipfile.ZipFile(bad_buf, "w") as zf:
        zf.writestr("../escape.py", "print('pwned')\n")
    r_bad = client.post(
        "/api/codebase/upload",
        files=[("files", ("evil.zip", bad_buf.getvalue(), "application/zip"))],
    )
    assert r_bad.status_code == 400


def test_host_pythonpath_and_pytest11_plugin_isolation(tmp_path: Path, monkeypatch) -> None:
    import os
    import subprocess
    import sys

    from benchgate import sanitize_venv_sys_path

    fake_ros_sp = tmp_path / "opt_ros" / "lib" / "python3.12" / "site-packages"
    dist_info = fake_ros_sp / "broken_ros_launch-0.1.0.dist-info"
    dist_info.mkdir(parents=True)
    (fake_ros_sp / "broken_ros_launch.py").write_text(
        "from nonexistent_lark_dependency_xyz import Lark  # pragma: no cover\n",
        encoding="utf-8",
    )
    (dist_info / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: broken-ros-launch\nVersion: 0.1.0\n",
        encoding="utf-8",
    )
    (dist_info / "entry_points.txt").write_text(
        "[pytest11]\nbroken_ros_launch = broken_ros_launch\n",
        encoding="utf-8",
    )

    # 1. Verify sanitize_venv_sys_path strips external site-packages while keeping venv's own
    if sys.prefix != sys.base_prefix:
        venv_prefix = Path(sys.prefix).resolve()
        venv_sps = [
            p
            for p in sys.path
            if p
            and ("site-packages" in Path(p).resolve().parts or "dist-packages" in Path(p).resolve().parts)
            and Path(p).resolve().is_relative_to(venv_prefix)
        ]
        monkeypatch.setattr(sys, "path", [str(fake_ros_sp), *sys.path])
        removed = sanitize_venv_sys_path()
        assert str(fake_ros_sp) in removed
        assert str(fake_ros_sp) not in sys.path
        for sp in venv_sps:
            assert sp in sys.path

    # 2. Verify pytest subprocess ignores broken external pytest11 plugin via pyproject.toml addopts
    pp_entries = [str(fake_ros_sp)]
    real_ros_sp = Path("/opt/ros/jazzy/lib/python3.12/site-packages")
    if real_ros_sp.is_dir():
        pp_entries.append(str(real_ros_sp))

    env = {**os.environ, "PYTHONPATH": os.pathsep.join(pp_entries)}
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "tests/test_benchgate.py",
            "-k",
            "test_declarative_manifest_zero_demo_hardcoding",
            "-q",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "passed" in proc.stdout


def test_web_ui_workbench_contracts_and_js_syntax(tmp_path: Path) -> None:
    import re
    import shutil
    import subprocess

    client = TestClient(app)
    r = client.get("/")
    assert r.status_code == 200
    html = r.text

    # 4 workbench views only — no Skills & Prompts tab in Web UI
    for panel_id in ("panel-studio", "panel-pipeline", "panel-memory", "panel-history"):
        assert f'id="{panel_id}"' in html
    assert 'data-tab="skills"' not in html

    # Theme toggle, toast stack, zero blocking alert() calls
    assert 'data-theme="light"' in html
    assert "toggleTheme" in html
    assert "showToast" in html

    script_match = re.search(r"<script>(.*)</script>", html, re.DOTALL)
    assert script_match is not None, "Missing inline <script> block in index.html"
    js_src = script_match.group(1)
    assert not re.search(r"\balert\s*\(", js_src), "Blocking alert() found in index.html"

    # Defaults preserved: Live Gemini ADK, Apply patches checked, no hotspot dropdown
    assert '<option value="live" selected>Live Gemini ADK</option>' in html
    assert 'id="apply-patches" type="checkbox" checked' in html
    assert 'id="hotspot-select"' not in html

    # No deprecated Gemini 2.5 model references
    assert "gemini-2.5" not in html

    # JS syntax validation via node --check when available
    node_bin = shutil.which("node")
    if node_bin:
        js_file = tmp_path / "ui_check.js"
        js_file.write_text(js_src, encoding="utf-8")
        check = subprocess.run(
            [node_bin, "--check", str(js_file)],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        assert check.returncode == 0, f"JS syntax error:\n{check.stderr}"


# ---------------------------------------------------------------------------
# 14. Global CLI Lifecycle, Outside-CWD Execution, and Cross-Platform Portability
# ---------------------------------------------------------------------------


def test_global_cli_install_doctor_config_and_outside_cwd_execution(tmp_path: Path) -> None:
    import os
    import subprocess
    import sys

    tmp_bin = tmp_path / "bin"
    cfg_dir = tmp_path / "cfg"
    work_cwd = tmp_path / "outside_cwd"
    work_cwd.mkdir(parents=True)

    env = {
        **os.environ,
        "BENCHGATE_CONFIG_DIR": str(cfg_dir),
        "PATH": f"{tmp_bin}{os.pathsep}{os.environ.get('PATH', '')}",
    }

    # 1. Install global shim into tmp_bin without touching shell rc files
    r_inst = subprocess.run(
        [
            sys.executable,
            "-m",
            "benchgate.cli",
            "install-global",
            "--bin-dir",
            str(tmp_bin),
            "--no-shell-rc",
        ],
        cwd=str(work_cwd),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert r_inst.returncode == 0, f"stdout:\n{r_inst.stdout}\nstderr:\n{r_inst.stderr}"

    shim = tmp_bin / ("benchgate.cmd" if os.name == "nt" else "benchgate")
    assert shim.is_file()

    # 2. Configure API key globally and verify --show masks secret in stdout
    dummy_secret = "test-dummy-key-12345"
    r_set = subprocess.run(
        [str(shim), "config", "--set-key", dummy_secret],
        cwd=str(work_cwd),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert r_set.returncode == 0, r_set.stderr
    assert (cfg_dir / ".env").is_file()
    if os.name != "nt":
        assert ((cfg_dir / ".env").stat().st_mode & 0o777) == 0o600

    r_show = subprocess.run(
        [str(shim), "config", "--show"],
        cwd=str(work_cwd),
        env={k: v for k, v in env.items() if k != "GEMINI_API_KEY"},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert r_show.returncode == 0, r_show.stderr
    assert dummy_secret not in r_show.stdout
    assert "test" in r_show.stdout and "2345" in r_show.stdout

    # 3. benchgate doctor from outside CWD
    r_doc = subprocess.run(
        [str(shim), "doctor"],
        cwd=str(work_cwd),
        env=env,
        capture_output=True,
        text=True,
        timeout=45,
        check=False,
    )
    assert r_doc.returncode == 0, f"stdout:\n{r_doc.stdout}\nstderr:\n{r_doc.stderr}"

    # 4. Run bundled shop_metrics_demo from outside repo CWD
    r_run = subprocess.run(
        [
            str(shim),
            "run",
            "--repo",
            "shop_metrics_demo",
            "--target",
            "score_order_amounts",
            "--lang",
            "python",
            "--dry-run",
            "--auto",
            "--runs",
            "6",
            "--warmup",
            "1",
        ],
        cwd=str(work_cwd),
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert r_run.returncode == 0, f"stdout:\n{r_run.stdout}\nstderr:\n{r_run.stderr}"

    # 5. Positional standalone single-file index & setup from outside CWD
    standalone_hot = work_cwd / "standalone_hot.py"
    standalone_hot.write_text(
        "def slow_sum(xs: list[int]) -> int:\n"
        "    total = 0\n"
        "    for x in xs:\n"
        "        total += x\n"
        "    return total\n",
        encoding="utf-8",
    )

    r_idx = subprocess.run(
        [str(shim), "index", str(standalone_hot)],
        cwd=str(work_cwd),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert r_idx.returncode == 0, f"stdout:\n{r_idx.stdout}\nstderr:\n{r_idx.stderr}"
    assert "slow_sum" in r_idx.stdout

    r_setup = subprocess.run(
        [str(shim), "setup", str(standalone_hot), "--dry-run"],
        cwd=str(work_cwd),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert r_setup.returncode == 0, f"stdout:\n{r_setup.stdout}\nstderr:\n{r_setup.stderr}"
    assert "slow_sum" in r_setup.stdout

    # 6. Uninstall global shim and verify removal
    r_uninst = subprocess.run(
        [str(shim), "uninstall-global", "--bin-dir", str(tmp_bin)],
        cwd=str(work_cwd),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert r_uninst.returncode == 0, r_uninst.stderr
    assert not shim.exists()


def test_cross_platform_compiler_and_sanitizer_fallback_portability() -> None:
    from benchgate.languages.c_cpp_adapter import (
        _probe_sanitizer_flags,
        resolve_c_compiler,
        resolve_cpp_compiler,
    )

    c_comp = resolve_c_compiler()
    cpp_comp = resolve_cpp_compiler()
    assert isinstance(c_comp, str) and len(c_comp.strip()) > 0
    assert isinstance(cpp_comp, str) and len(cpp_comp.strip()) > 0

    fallback = _probe_sanitizer_flags("nonexistent-compiler-xyz", "-std=c11")
    assert fallback == (("-fstack-protector-strong",), False)


def test_cloud_db_pep249_bigquery_query_count_and_rollback_isolation(
    tmp_path: Path,
    monkeypatch,
) -> None:
    import sqlite3

    repo = tmp_path / "cloud_db_repo"
    repo.mkdir()
    state_file = repo / "db_state.json"
    state_file.write_text(
        json.dumps(
            {
                "balances": {str(i): float(i * 10) for i in range(1, 21)},
                "audit_log": [],
            }
        ),
        encoding="utf-8",
    )

    # 1. PEP 249 Cloud SQL / Postgres mock (NOT sqlite3.Connection)
    (repo / "pg_driver.py").write_text(
        "import json, time\n"
        "from pathlib import Path\n"
        "\n"
        "STATE_FILE = Path(__file__).resolve().parent / 'db_state.json'\n"
        "\n"
        "class PgMockCursor:\n"
        "    def __init__(self, conn):\n"
        "        self._conn = conn\n"
        "        self._rows = []\n"
        "    def execute(self, sql, params=None):\n"
        "        s = sql.strip().upper()\n"
        "        if s.startswith('SELECT') and 'ANY' in s:\n"
        "            ids = list(params[0])\n"
        "            self._rows = [(int(i), self._conn._state['balances'][str(i)]) for i in ids if str(i) in self._conn._state['balances']]\n"
        "        elif s.startswith('SELECT'):\n"
        "            time.sleep(0.002)\n"
        "            aid = str(params[0])\n"
        "            self._rows = [(int(aid), self._conn._state['balances'][aid])] if aid in self._conn._state['balances'] else []\n"
        "        elif s.startswith('INSERT'):\n"
        "            self._conn._pending_audit.append(str(params[0]) if params else 'write')\n"
        "            self._rows = []\n"
        "    def fetchall(self):\n"
        "        return list(self._rows)\n"
        "    def fetchone(self):\n"
        "        return self._rows[0] if self._rows else None\n"
        "    def close(self):\n"
        "        pass\n"
        "    def __enter__(self):\n"
        "        return self\n"
        "    def __exit__(self, *args):\n"
        "        return False\n"
        "\n"
        "class PgMockConnection:\n"
        "    def __init__(self):\n"
        "        self._state = json.loads(STATE_FILE.read_text(encoding='utf-8'))\n"
        "        self._pending_audit = []\n"
        "    def cursor(self):\n"
        "        return PgMockCursor(self)\n"
        "    def commit(self):\n"
        "        self._state['audit_log'].extend(self._pending_audit)\n"
        "        self._pending_audit.clear()\n"
        "        STATE_FILE.write_text(json.dumps(self._state), encoding='utf-8')\n"
        "    def rollback(self):\n"
        "        self._pending_audit.clear()\n"
        "\n"
        "def make_inputs():\n"
        "    return (PgMockConnection(), list(range(1, 11)))\n",
        encoding="utf-8",
    )

    (repo / "service.py").write_text(
        "def fetch_account_balances(conn, account_ids):\n"
        "    out = {}\n"
        "    with conn.cursor() as cur:\n"
        "        for aid in account_ids:\n"
        "            cur.execute('SELECT id, balance FROM accounts WHERE id = %s', (aid,))\n"
        "            row = cur.fetchone()\n"
        "            if row:\n"
        "                out[row[0]] = row[1]\n"
        "        cur.execute('INSERT INTO audit_log (note) VALUES (%s)', ('read_batch',))\n"
        "    conn.commit()\n"
        "    return out\n",
        encoding="utf-8",
    )

    adapter = PythonAdapter()
    spec_pg = HotspotSpec(
        name="fetch_account_balances",
        file_path="service.py",
        language="python",
        repo_root=str(repo),
        input_factory="pg_driver.py:make_inputs",
        comparison_mode="exact",
        max_sql_queries=2,
    )
    snap_pg = tmp_path / "pg_snap.pkl"
    base_pg = adapter.benchmark_baseline(spec_pg, runs=6, warmup=2, snapshot_path=snap_pg)
    assert base_pg.sql_query_count == 11  # 10 N+1 SELECTs + 1 INSERT
    # Every commit must have been suppressed and rolled back!
    assert len(json.loads(state_file.read_text(encoding="utf-8"))["audit_log"]) == 0

    # N+1 cheat patch must be rejected by sql_gate_ok
    sb_n1 = tmp_path / "sb_pg_n1"
    cheat_code = (
        "def fetch_account_balances(conn, account_ids):\n"
        "    out = {}\n"
        "    with conn.cursor() as cur:\n"
        "        for aid in account_ids:\n"
        "            cur.execute('SELECT id, balance FROM accounts WHERE id = %s', (aid,))\n"
        "            row = cur.fetchone()\n"
        "            if row:\n"
        "                out[row[0]] = row[1]\n"
        "        cur.execute('INSERT INTO audit_log (note) VALUES (%s)', ('read_batch',))\n"
        "    conn.commit()\n"
        "    return out\n"
    )
    assert adapter.patch_sandbox(spec_pg, cheat_code, sb_n1).syntax_ok
    patched_n1, gate_n1 = adapter.benchmark_and_verify(
        spec_pg, sb_n1, base_pg, runs=5, warmup=1, use_pytest=False, snapshot_path=snap_pg
    )
    assert gate_n1.passed is False
    assert gate_n1.sql_gate_ok is False
    assert patched_n1 is not None and patched_n1.sql_query_count == 11

    # Batched query (1 SELECT ANY + 1 INSERT = 2 <= max_sql_queries=2) passes with 0 persisted commits
    sb_batched = tmp_path / "sb_pg_batch"
    fast_code = (
        "def fetch_account_balances(conn, account_ids):\n"
        "    with conn.cursor() as cur:\n"
        "        cur.execute('SELECT id, balance FROM accounts WHERE id = ANY(%s)', (account_ids,))\n"
        "        out = {row[0]: row[1] for row in cur.fetchall()}\n"
        "        cur.execute('INSERT INTO audit_log (note) VALUES (%s)', ('read_batch',))\n"
        "    conn.commit()\n"
        "    return out\n"
    )
    assert adapter.patch_sandbox(spec_pg, fast_code, sb_batched).syntax_ok
    patched_ok, gate_ok = adapter.benchmark_and_verify(
        spec_pg, sb_batched, base_pg, runs=6, warmup=2, use_pytest=False, snapshot_path=snap_pg
    )
    assert gate_ok.passed is True, gate_ok.failure_reasons
    assert gate_ok.sql_gate_ok is True
    assert patched_ok is not None and patched_ok.sql_query_count == 2
    assert len(json.loads(state_file.read_text(encoding="utf-8"))["audit_log"]) == 0

    # 2. BENCHGATE_DB_READONLY=1 blocks mutating INSERT on PEP 249
    monkeypatch.setenv("BENCHGATE_DB_READONLY", "1")
    with pytest.raises(RuntimeError, match="BenchGate blocked mutating"):
        adapter.benchmark_baseline(spec_pg, runs=2, warmup=1)
    monkeypatch.delenv("BENCHGATE_DB_READONLY")

    # 3. Google Cloud BigQuery Client query counting & default DML block
    (repo / "bq_driver.py").write_text(
        "class Client:\n"
        "    __module__ = 'google.cloud.bigquery.client'\n"
        "    project = 'demo-gcp-project'\n"
        "    def dataset(self, name):\n"
        "        return name\n"
        "    def query(self, sql):\n"
        "        return [{'sql': sql}]\n"
        "\n"
        "def make_bq_inputs():\n"
        "    return (Client(), ['a', 'b', 'c', 'd'])\n",
        encoding="utf-8",
    )
    (repo / "bq_service.py").write_text(
        "def load_metrics_bq(client, ids):\n"
        "    rows = []\n"
        "    for item in ids:\n"
        "        rows.extend(client.query(f'SELECT * FROM analytics.events WHERE id = \"{item}\"'))\n"
        "    return len(rows)\n",
        encoding="utf-8",
    )
    spec_bq = HotspotSpec(
        name="load_metrics_bq",
        file_path="bq_service.py",
        language="python",
        repo_root=str(repo),
        input_factory="bq_driver.py:make_bq_inputs",
        comparison_mode="exact",
        max_sql_queries=1,
    )
    snap_bq = tmp_path / "bq_snap.pkl"
    base_bq = adapter.benchmark_baseline(spec_bq, runs=4, warmup=1, snapshot_path=snap_bq)
    assert base_bq.sql_query_count == 4

    # Default DML block on BigQuery even WITHOUT BENCHGATE_DB_READONLY
    sb_bq_dml = tmp_path / "sb_bq_dml"
    dml_code = (
        "def load_metrics_bq(client, ids):\n"
        "    client.query('DELETE FROM prod.events WHERE true')\n"
        "    return len(ids)\n"
    )
    assert adapter.patch_sandbox(spec_bq, dml_code, sb_bq_dml).syntax_ok
    _, gate_bq_dml = adapter.benchmark_and_verify(
        spec_bq, sb_bq_dml, base_bq, runs=3, warmup=1, use_pytest=False, snapshot_path=snap_bq
    )
    assert gate_bq_dml.passed is False
    assert any("BenchGate blocked mutating BigQuery statement" in r for r in gate_bq_dml.failure_reasons)

    # 4. File-backed SQLite savepoint rollback isolation across repeated runs
    sqlite_file = repo / "local_test.db"
    init_conn = sqlite3.connect(str(sqlite_file))
    init_conn.execute("CREATE TABLE events (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT)")
    init_conn.commit()
    init_conn.close()

    (repo / "sqlite_service.py").write_text(
        "import sqlite3\n"
        "from pathlib import Path\n"
        "\n"
        "_DB_PATH = Path(__file__).resolve().parent / 'local_test.db'\n"
        "\n"
        "def make_sqlite_inputs():\n"
        "    return (sqlite3.connect(str(_DB_PATH)),)\n"
        "\n"
        "def write_and_count(conn):\n"
        "    conn.execute('INSERT INTO events (name) VALUES (?)', ('ping',))\n"
        "    return conn.execute('SELECT COUNT(*) FROM events').fetchone()[0]\n",
        encoding="utf-8",
    )
    spec_sq = HotspotSpec(
        name="write_and_count",
        file_path="sqlite_service.py",
        language="python",
        repo_root=str(repo),
        input_factory="sqlite_service.py:make_sqlite_inputs",
        comparison_mode="exact",
    )
    base_sq = adapter.benchmark_baseline(spec_sq, runs=6, warmup=2)
    assert base_sq.sql_query_count == 2
    check_conn = sqlite3.connect(str(sqlite_file))
    try:
        remaining = check_conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
    finally:
        check_conn.close()
    assert remaining == 0


def test_vendor_agnostic_api_keys_custom_models_cli_and_web(
    tmp_path: Path,
    monkeypatch,
) -> None:
    import asyncio
    import os
    import subprocess
    import sys

    import httpx

    from benchgate.agents.routing import (
        build_adk_model,
        provider_env_var,
        resolve_credentials_for_model,
    )

    cfg_dir = tmp_path / "cfg"
    monkeypatch.setenv("BENCHGATE_CONFIG_DIR", str(cfg_dir))

    # 1. Provider env var & credential resolution
    assert provider_env_var("gemini") == "GEMINI_API_KEY"
    assert provider_env_var("openai") == "OPENAI_API_KEY"
    assert provider_env_var("anthropic") == "ANTHROPIC_API_KEY"
    assert provider_env_var("novacloud") == "NOVACLOUD_API_KEY"

    key, base, explicit = resolve_credentials_for_model(
        "novacloud/coder-x",
        api_keys={"*": "wildcard-key-123"},
        api_base="https://api.novacloud.test/v1",
    )
    assert key == "wildcard-key-123"
    assert base == "https://api.novacloud.test/v1"
    assert explicit is True

    # 2. Native Gemini per-request key builds Gemini instance with client_kwargs without mutating env
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    gem = build_adk_model("gemini-4-neon", api_keys={"gemini": "gem-per-run-key"})
    assert getattr(gem, "model", None) == "gemini-4-neon"
    assert getattr(gem, "client_kwargs", {}).get("api_key") == "gem-per-run-key"
    assert os.environ.get("GEMINI_API_KEY") is None

    # 3. Zero-dependency VendorAgnosticHttpLlm works for OpenAI & Anthropic (including tool call round-trip)
    from google.genai import types as genai_types

    class _FakeResp:
        def __init__(self, data: dict):
            self._data = data

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return self._data

    class _FakeAsyncClient:
        def __init__(self, payload: dict):
            self._payload = payload
            self.last_url = ""
            self.last_headers: dict = {}

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, headers=None, json=None):
            self.last_url = url
            self.last_headers = headers or {}
            return _FakeResp(self._payload)

    oai_llm = build_adk_model("openai/gpt-4.1", api_keys={"openai": "sk-oai-test"})
    assert type(oai_llm).__name__ == "VendorAgnosticHttpLlm"

    fake_oai = _FakeAsyncClient(
        {
            "choices": [
                {
                    "message": {
                        "content": "hello from openai",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "function": {"name": "get_symbol", "arguments": '{"name": "foo"}'},
                            }
                        ],
                    }
                }
            ]
        }
    )
    monkeypatch.setattr(httpx, "AsyncClient", lambda timeout=120.0: fake_oai)

    class _ReqStub:
        config = genai_types.GenerateContentConfig(system_instruction="sys", temperature=0.1)
        contents = [genai_types.Content(role="user", parts=[genai_types.Part.from_text(text="hi")])]

    async def _run_turn(llm):
        items = []
        async for r in llm.generate_content_async(_ReqStub()):
            items.append(r)
        return items

    oai_res = asyncio.run(_run_turn(oai_llm))
    assert fake_oai.last_url.endswith("/chat/completions")
    assert fake_oai.last_headers.get("Authorization") == "Bearer sk-oai-test"
    assert oai_res[0].content.parts[0].text == "hello from openai"
    assert oai_res[0].content.parts[1].function_call.name == "get_symbol"

    ant_llm = build_adk_model("anthropic/claude-sonnet-4-5", api_keys={"anthropic": "sk-ant-test"})
    fake_ant = _FakeAsyncClient(
        {
            "content": [
                {"type": "text", "text": "hello from anthropic"},
                {"type": "tool_use", "id": "toolu_1", "name": "get_symbol", "input": {"name": "bar"}},
            ]
        }
    )
    monkeypatch.setattr(httpx, "AsyncClient", lambda timeout=120.0: fake_ant)
    ant_res = asyncio.run(_run_turn(ant_llm))
    assert fake_ant.last_url.endswith("/messages")
    assert fake_ant.last_headers.get("x-api-key") == "sk-ant-test"
    assert ant_res[0].content.parts[0].text == "hello from anthropic"
    assert ant_res[0].content.parts[1].function_call.name == "get_symbol"

    # 4. CLI config --provider + --add-model + masked --show + --api-key never written to session.json
    env = {**os.environ, "BENCHGATE_CONFIG_DIR": str(cfg_dir)}
    r_cfg = subprocess.run(
        [
            sys.executable,
            "-m",
            "benchgate.cli",
            "config",
            "--provider",
            "openai",
            "--set-key",
            "sk-test-openai-9999",
            "--add-model",
            "openai/gpt-4.1",
            "--show",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert r_cfg.returncode == 0, r_cfg.stdout + r_cfg.stderr
    assert "sk-test-openai-9999" not in r_cfg.stdout
    assert "openai/gpt-4.1" in r_cfg.stdout
    assert "OPENAI_API_KEY" in (cfg_dir / ".env").read_text(encoding="utf-8")

    # 5. Web API endpoints never leak secrets
    client = TestClient(app)
    r_status = client.get("/api/config/status")
    assert r_status.status_code == 200
    assert "providers" in r_status.json()
    assert "allow_persist_keys" in r_status.json()

    r_add = client.post(
        "/api/config/models",
        json={"action": "add", "model": "openrouter/qwen/qwen3-coder", "api_base": "https://openrouter.ai/api/v1"},
    )
    assert r_add.status_code == 200
    assert "openrouter/qwen/qwen3-coder" in r_add.json()["presets"]

    r_run = client.post(
        "/api/runs",
        json={
            "repo_path": str(DEMO_ROOT),
            "targets": ["score_order_amounts"],
            "languages": ["python"],
            "runs": 5,
            "warmup": 1,
            "dry_run": True,
            "auto_approve": True,
            "discover": False,
            "api_keys": {"anthropic": "sk-ant-web-secret-do-not-leak"},
        },
    )
    assert r_run.status_code == 200
    run_id = r_run.json()["run_id"]
    with client.stream("GET", f"/api/runs/{run_id}/events") as stream:
        for _ in stream.iter_lines():
            pass
    r_rep = client.get(f"/api/runs/{run_id}/report", params={"format": "json"})
    assert r_rep.status_code == 200
    assert "sk-ant-web-secret-do-not-leak" not in r_rep.text

    # 6. Keys & Models modal contracts in index.html
    html = client.get("/").text
    assert 'id="keys-modal"' in html
    assert "openKeysModal" in html
    assert "sessionStorage" in html


def test_setup_agent_falls_back_on_llm_timeout_and_preserves_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stage 00 SetupAgent must fall back cleanly on TimeoutError while still propagating RunCancelledError."""
    import benchgate.agents.setup_agent as setup_mod
    from benchgate.agents.factory import RunCancelledError

    (tmp_path / "app.py").write_text("def compute(x):\n    return sum(range(x))\n", encoding="utf-8")
    snapshot = setup_mod.inspect_repo(tmp_path)
    agent = setup_mod.SetupAgent(repo_path=tmp_path)

    monkeypatch.setattr(agent, "_build", lambda snap, prev="": (object(), "gemini-4-neon", []))

    def _raise_timeout(*args, **kwargs):
        raise TimeoutError("LLM role 'setup' (gemini-4-neon) timed out after 120s.")

    monkeypatch.setattr(setup_mod, "run_adk_agent_sync", _raise_timeout)
    plan, meta = agent.plan(snapshot)
    assert plan.languages == ["python"]
    assert "(fallback)" in meta.model_used
    assert "timed out after 120s" in meta.text

    def _raise_cancel(*args, **kwargs):
        raise RunCancelledError("Run cancelled by user.")

    monkeypatch.setattr(setup_mod, "run_adk_agent_sync", _raise_cancel)
    with pytest.raises(RunCancelledError):
        agent.plan(snapshot)

