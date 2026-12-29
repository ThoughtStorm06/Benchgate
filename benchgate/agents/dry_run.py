"""Deterministic offline Dry-Run showcase agents for BenchGate.

Demonstrates the full dual-loop self-healing Retry Loop & Sanitizer gates
without requiring a live network connection or API key:
1. `get_user_order_summaries`:
   - Attempt 1: INNER JOIN (drops zero-order users 481-500 -> caught by differential gate!)
   - Attempt 2: Single-query LEFT JOIN + COALESCE + COUNT(DISTINCT o.id) preserving order.
2. `compute_discounted_revenue`:
   - Calls `memory.get_symbol("apply_vip_discount")`
   - Attempt 1: Vectorized NumPy omitting `qty >= 10` bulk 5% discount -> caught by differential/edge gate!
   - Attempt 2: Full vectorized NumPy with both VIP 15% and bulk 5% discounts.
3. `compute_rolling_revenue_c`:
   - Attempt 1: O(N) sliding window with off-by-one `cents[i - window]` out-of-bounds read
     when `i < window` -> caught by AddressSanitizer (`heap-buffer-overflow`)!
   - Attempt 2: Clean O(N) sliding window passing ASan/UBSan + massive p99 speedup.
4. `score_order_amounts`, `serialize_order_feed`, `count_matching_skus_cpp`:
   - Clean, verified optimizations passing on Attempt 1.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from benchgate.agents.factory import AgentInvocationResult
from benchgate.agents.routing import resolve_all_models
from benchgate.models import (
    BenchmarkMetrics,
    HotspotResult,
    HotspotSpec,
    ProfiledHotspot,
    SliceResult,
)
from benchgate.skills.loader import select_skills

# --- Scripted Dry-Run Patches ---

_SQL_ATTEMPT_1_BUGGY = """def get_user_order_summaries(conn, user_ids):
    if not user_ids:
        return []
    placeholders = ",".join("?" for _ in user_ids)
    query = f'''
        SELECT
            u.id AS user_id,
            u.name,
            u.tier,
            COUNT(DISTINCT o.id) AS order_count,
            COALESCE(SUM(oi.unit_price_cents * oi.qty), 0) AS total_cents
        FROM users u
        INNER JOIN orders o ON o.user_id = u.id
        INNER JOIN order_items oi ON oi.order_id = o.id
        WHERE u.id IN ({placeholders})
        GROUP BY u.id, u.name, u.tier
    '''
    rows = conn.execute(query, list(user_ids)).fetchall()
    by_id = {
        row[0]: {
            "user_id": row[0],
            "name": row[1],
            "tier": row[2],
            "order_count": int(row[3]),
            "total_cents": int(row[4]),
        }
        for row in rows
    }
    return [by_id[uid] for uid in user_ids if uid in by_id]
"""

_SQL_ATTEMPT_2_FIXED = """def get_user_order_summaries(conn, user_ids):
    if not user_ids:
        return []
    placeholders = ",".join("?" for _ in user_ids)
    query = f'''
        SELECT
            u.id AS user_id,
            u.name,
            u.tier,
            COUNT(DISTINCT o.id) AS order_count,
            COALESCE(SUM(oi.unit_price_cents * oi.qty), 0) AS total_cents
        FROM users u
        LEFT JOIN orders o ON o.user_id = u.id
        LEFT JOIN order_items oi ON oi.order_id = o.id
        WHERE u.id IN ({placeholders})
        GROUP BY u.id, u.name, u.tier
    '''
    rows = conn.execute(query, list(user_ids)).fetchall()
    by_id = {
        row[0]: {
            "user_id": row[0],
            "name": row[1],
            "tier": row[2],
            "order_count": int(row[3]),
            "total_cents": int(row[4]),
        }
        for row in rows
    }
    return [by_id[uid] for uid in user_ids if uid in by_id]
"""

_NUMPY_FIXED = """import numpy as np

def score_order_amounts(amounts: np.ndarray) -> np.ndarray:
    arr = np.asarray(amounts, dtype=np.float64)
    return np.where(arr < 80.0, arr * 0.5, np.where(arr < 120.0, arr, arr * 2.0)).astype(np.float64)
"""

_PANDAS_ATTEMPT_1_BUGGY = """import numpy as np
import pandas as pd

def compute_discounted_revenue(df: pd.DataFrame) -> np.ndarray:
    if len(df) == 0:
        return np.empty(0, dtype=np.float64)
    price = df["price"].to_numpy(dtype=np.float64, copy=False)
    qty = df["qty"].to_numpy(dtype=np.float64, copy=False)
    is_vip = df["is_vip"].to_numpy(dtype=bool, copy=False)
    gross = price * qty
    # Deliberate dry-run trap: omits the qty >= 10 bulk 5% discount from apply_vip_discount!
    return np.where(is_vip, gross * 0.85, gross).astype(np.float64)
"""

_PANDAS_ATTEMPT_2_FIXED = """import numpy as np
import pandas as pd

def compute_discounted_revenue(df: pd.DataFrame) -> np.ndarray:
    if len(df) == 0:
        return np.empty(0, dtype=np.float64)
    price = df["price"].to_numpy(dtype=np.float64, copy=False)
    qty = df["qty"].to_numpy(dtype=np.float64, copy=False)
    is_vip = df["is_vip"].to_numpy(dtype=bool, copy=False)
    total = price * qty
    total = np.where(is_vip, total * 0.85, total)
    total = np.where(qty >= 10, total * 0.95, total)
    return total.astype(np.float64)
"""

_JSON_FIXED = """import json

def serialize_order_feed(records: list[dict]) -> str:
    formatted = [
        {
            "order_id": r["order_id"],
            "user_id": r["user_id"],
            "customer": r["customer"],
            "tier": r["tier"],
            "total_dollars": round(r["total_cents"] / 100.0, 2),
            "status": str(r["status"]).upper(),
        }
        for r in records
    ]
    return json.dumps(formatted)
"""

_C_ATTEMPT_1_ASAN_BUG = """void compute_rolling_revenue_c(const int64_t *cents, size_t n, size_t window, int64_t *out) {
    if (n == 0 || cents == NULL || out == NULL) {
        return;
    }
    if (window == 0) {
        for (size_t i = 0; i < n; ++i) {
            out[i] = 0;
        }
        return;
    }
    int64_t running = 0;
    for (size_t i = 0; i < n; ++i) {
        running += cents[i];
        /* Deliberate dry-run ASan trap: missing (i >= window) guard causes OOB read! */
        running -= cents[i - window];
        out[i] = running;
    }
}
"""

_C_ATTEMPT_2_FIXED = """void compute_rolling_revenue_c(const int64_t *cents, size_t n, size_t window, int64_t *out) {
    if (n == 0 || cents == NULL || out == NULL) {
        return;
    }
    if (window == 0) {
        for (size_t i = 0; i < n; ++i) {
            out[i] = 0;
        }
        return;
    }
    int64_t running = 0;
    for (size_t i = 0; i < n; ++i) {
        running += cents[i];
        if (i >= window) {
            running -= cents[i - window];
        }
        out[i] = running;
    }
}
"""

_CPP_FIXED = """#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

size_t count_matching_skus_cpp(const std::vector<std::string>& catalog, const std::vector<std::string>& queries) {
    if (catalog.empty() || queries.empty()) {
        return 0;
    }
    std::unordered_set<std::string_view> lookup;
    lookup.reserve(catalog.size() * 2);
    for (const auto& sku : catalog) {
        lookup.emplace(sku);
    }
    size_t matches = 0;
    for (const auto& q : queries) {
        if (lookup.find(std::string_view(q)) != lookup.end()) {
            ++matches;
        }
    }
    return matches;
}
"""


class DryRunAgents:
    """Deterministic offline agents that exercise every stage, tool, sanitizer, and retry gate."""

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
        self.role_models = resolve_all_models(overrides=self.overrides, repo_path=self.repo_path)

    def profile_summary(
        self, hotspots: list[ProfiledHotspot], languages: list[str]
    ) -> AgentInvocationResult:
        ranked = ", ".join(h.name for h in hotspots[:6]) or "none"
        return AgentInvocationResult(
            role="profiler",
            model_used=f"{self.role_models['profiler']} (dry-run)",
            text=f"[Dry-Run Profiler] Prioritized {len(hotspots)} hotspots across {', '.join(languages)}: {ranked}.",
            skills_used=[],
        )

    def diagnose(
        self,
        spec: HotspotSpec,
        slice_info: SliceResult,
        baseline: BenchmarkMetrics,
        attempt: int = 1,
        previous_failure: str = "",
    ) -> AgentInvocationResult:
        matched = select_skills(
            language=spec.language,
            role="analyzer",
            code_context=slice_info.source,
            repo_path=self.repo_path,
        )
        skill_names = [s.name for s in matched]

        diagnoses = {
            "get_user_order_summaries": (
                "SQL N+1 loop issuing thousands of per-user/per-order queries. "
                "Collapse into a single LEFT JOIN + COALESCE + COUNT(DISTINCT o.id) query "
                "so zero-order users (481-500) are preserved."
            ),
            "score_order_amounts": (
                "Python element-wise for-loop over 50k float64 NumPy elements. "
                "Replace with nested vectorized np.where preserving 80.0 and 120.0 boundaries."
            ),
            "compute_discounted_revenue": (
                "Row-wise Pandas df.apply(axis=1) calling apply_vip_discount per row. "
                "Fetch apply_vip_discount via get_symbol() and vectorize both VIP (15%) and bulk qty>=10 (5%) discounts in NumPy."
            ),
            "serialize_order_feed": (
                "Redundant per-record json.dumps/json.loads roundtrip over 5,000 items. "
                "Inspect format_order_record via get_symbol() and emit a single batch json.dumps()."
            ),
            "compute_rolling_revenue_c": (
                "O(N * W) nested C11 loop recomputing each rolling window from scratch. "
                "Replace with an O(N) sliding window guarding (i >= window) to prevent ASan heap-buffer-overflow."
            ),
            "count_matching_skus_cpp": (
                "O(N * M) nested linear scan copying std::string by value in C++17. "
                "Build a reserved std::unordered_set<std::string_view> for O(N + M) zero-copy lookup."
            ),
        }
        diag = diagnoses.get(
            spec.name,
            f"Analyze `{spec.name}` ({spec.language}, baseline p99={baseline.p99_ms:.2f}ms) for algorithmic and allocation bottlenecks.",
        )
        if attempt > 1 and previous_failure:
            diag = f"[Retry #{attempt} Diagnosis] Addressing prior gate rejection: {previous_failure} -> {diag}"

        return AgentInvocationResult(
            role="analyzer",
            model_used=f"{self.role_models['analyzer']} (dry-run)",
            text=diag,
            skills_used=skill_names,
        )

    def optimize(
        self,
        spec: HotspotSpec,
        slice_info: SliceResult,
        attempt: int = 1,
        on_symbol_lookup: Callable[[str], None] | None = None,
    ) -> AgentInvocationResult:
        matched = select_skills(
            language=spec.language,
            role="optimizer",
            code_context=slice_info.source,
            repo_path=self.repo_path,
        )
        skill_names = [s.name for s in matched]
        fetched: list[str] = []

        def _fetch(sym: str) -> None:
            fetched.append(sym)
            if on_symbol_lookup is not None:
                on_symbol_lookup(sym)
            if self.memory is not None:
                self.memory.get_symbol(sym)

        name = spec.name
        if name == "get_user_order_summaries":
            code = _SQL_ATTEMPT_1_BUGGY if attempt == 1 else _SQL_ATTEMPT_2_FIXED
        elif name == "score_order_amounts":
            code = _NUMPY_FIXED
        elif name == "compute_discounted_revenue":
            _fetch("apply_vip_discount")
            code = _PANDAS_ATTEMPT_1_BUGGY if attempt == 1 else _PANDAS_ATTEMPT_2_FIXED
        elif name == "serialize_order_feed":
            _fetch("format_order_record")
            code = _JSON_FIXED
        elif name == "compute_rolling_revenue_c":
            code = _C_ATTEMPT_1_ASAN_BUG if attempt == 1 else _C_ATTEMPT_2_FIXED
        elif name == "count_matching_skus_cpp":
            code = _CPP_FIXED
        else:
            code = slice_info.source

        return AgentInvocationResult(
            role="optimizer",
            model_used=f"{self.role_models['optimizer']} (dry-run)",
            text=code.strip(),
            skills_used=skill_names,
            symbols_fetched=fetched,
        )

    def summarize(
        self,
        run_id: str,
        results: list[HotspotResult],
    ) -> AgentInvocationResult:
        accepted = [r for r in results if r.accepted]
        healed = [
            r.spec.name
            for r in accepted
            if any(not a.gate.passed for a in r.attempts)
        ]
        speedups = []
        for r in accepted:
            if r.final_metrics and r.final_metrics.p99_ms > 0:
                speedups.append(
                    f"`{r.spec.name}` ({r.baseline.p99_ms / r.final_metrics.p99_ms:.1f}x p99)"
                )
        lines = [
            f"- **Verified & Accepted**: {len(accepted)}/{len(results)} hotspots passed all deterministic correctness, sanitizer, and tail-latency (`p99`) gates.",
            f"- **Headline Speedups**: {', '.join(speedups) if speedups else 'None'}.",
            f"- **Self-Healed Traps**: {', '.join(healed) if healed else 'No retries needed'} — caught automatically by differential & AddressSanitizer gates and healed on retry.",
            f"- **Merge Verdict**: Ready to merge verified patches from session `{run_id}`.",
        ]
        return AgentInvocationResult(
            role="reporter",
            model_used=f"{self.role_models['reporter']} (dry-run)",
            text="\n".join(lines),
            skills_used=[],
        )
