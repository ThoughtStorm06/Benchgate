"""Deterministic input factories and full workload runner for Shop Metrics demo."""

from __future__ import annotations

import ctypes
import random
import sqlite3
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from db import seed_db
from service import (
    compute_discounted_revenue,
    get_user_order_summaries,
    score_order_amounts,
    serialize_order_feed,
)

DEMO_DIR = Path(__file__).resolve().parent
NATIVE_DIR = DEMO_DIR / "native"


def make_sql_inputs(seed: int = 42) -> tuple[sqlite3.Connection, list[int]]:
    """Build an in-memory SQLite DB and the ordered list of 500 user IDs."""
    conn = seed_db(":memory:", seed=seed)
    user_ids = list(range(1, 501))
    return conn, user_ids


def make_numpy_inputs(n: int = 50_000, seed: int = 42) -> np.ndarray:
    """Build a deterministic 1D float64 array of order amounts."""
    rng = np.random.default_rng(seed)
    return rng.uniform(10.0, 200.0, size=n).astype(np.float64)


def make_pandas_inputs(n: int = 20_000, seed: int = 42) -> pd.DataFrame:
    """Build a deterministic DataFrame with price, qty, and is_vip columns."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "price": rng.uniform(5.0, 250.0, size=n).astype(np.float64),
            "qty": rng.integers(1, 21, size=n, dtype=np.int64),
            "is_vip": rng.random(size=n) < 0.25,
        }
    )


def make_json_inputs(n: int = 5_000, seed: int = 42) -> list[dict[str, Any]]:
    """Build a deterministic list of raw order records for JSON serialization."""
    rng = random.Random(seed)
    tiers = ("standard", "silver", "gold", "vip")
    statuses = ("pending", "paid", "shipped", "delivered", "cancelled")
    records: list[dict[str, Any]] = []
    for idx in range(1, n + 1):
        records.append(
            {
                "order_id": idx,
                "user_id": rng.randint(1, 500),
                "customer": f"Customer {idx:04d}",
                "tier": rng.choice(tiers),
                "total_cents": rng.randint(250, 250_000),
                "status": rng.choice(statuses),
            }
        )
    return records


def _run_optional_native_benchmarks() -> dict[str, dict[str, Any]]:
    """Run compiled C/C++ shared libraries if present in ``native/``."""
    results: dict[str, dict[str, Any]] = {}

    c_lib_path = NATIVE_DIR / "liborder_rollup.so"
    if c_lib_path.exists():
        lib = ctypes.CDLL(str(c_lib_path))
        lib.compute_rolling_revenue_c.argtypes = [
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_int64),
        ]
        lib.compute_rolling_revenue_c.restype = None

        n = 50_000
        window = 500
        rng = np.random.default_rng(42)
        cents = rng.integers(100, 50_000, size=n, dtype=np.int64)
        out = np.zeros(n, dtype=np.int64)

        t0 = time.perf_counter()
        lib.compute_rolling_revenue_c(
            cents.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            n,
            window,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        results["compute_rolling_revenue_c"] = {
            "elapsed_ms": round(elapsed_ms, 3),
            "checksum": int(out[-1]),
        }

    cpp_lib_path = NATIVE_DIR / "libsku_matcher.so"
    if cpp_lib_path.exists():
        lib = ctypes.CDLL(str(cpp_lib_path))
        lib.count_matching_skus_c_abi.argtypes = [
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.c_size_t,
        ]
        lib.count_matching_skus_c_abi.restype = ctypes.c_size_t

        rng = random.Random(42)
        catalog_bytes = [f"SKU-{rng.randint(1, 5000):05d}".encode() for _ in range(4000)]
        queries_bytes = [f"SKU-{rng.randint(1, 7500):05d}".encode() for _ in range(1500)]
        cat_arr = (ctypes.c_char_p * len(catalog_bytes))(*catalog_bytes)
        qry_arr = (ctypes.c_char_p * len(queries_bytes))(*queries_bytes)

        t0 = time.perf_counter()
        matches = lib.count_matching_skus_c_abi(
            cat_arr,
            len(catalog_bytes),
            qry_arr,
            len(queries_bytes),
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        results["count_matching_skus_cpp"] = {
            "elapsed_ms": round(elapsed_ms, 3),
            "matches": int(matches),
        }

    return results


def run_full_workload() -> dict[str, dict[str, Any]]:
    """Execute all four Python hotspots (plus optional native libs) and return timings."""
    results: dict[str, dict[str, Any]] = {}

    # 1. SQLite N+1 hotspot
    conn, user_ids = make_sql_inputs()
    query_count = 0

    def _trace(_sql: str) -> None:
        nonlocal query_count
        query_count += 1

    conn.set_trace_callback(_trace)
    t0 = time.perf_counter()
    summaries = get_user_order_summaries(conn, user_ids)
    sql_ms = (time.perf_counter() - t0) * 1000.0
    conn.set_trace_callback(None)
    conn.close()
    results["get_user_order_summaries"] = {
        "elapsed_ms": round(sql_ms, 3),
        "rows": len(summaries),
        "query_count": query_count,
    }

    # 2. NumPy loop hotspot
    amounts = make_numpy_inputs()
    t0 = time.perf_counter()
    scores = score_order_amounts(amounts)
    np_ms = (time.perf_counter() - t0) * 1000.0
    results["score_order_amounts"] = {
        "elapsed_ms": round(np_ms, 3),
        "rows": int(len(scores)),
        "sum": round(float(scores.sum()), 2),
    }

    # 3. Pandas row-wise apply hotspot
    df = make_pandas_inputs()
    t0 = time.perf_counter()
    rev = compute_discounted_revenue(df)
    pd_ms = (time.perf_counter() - t0) * 1000.0
    results["compute_discounted_revenue"] = {
        "elapsed_ms": round(pd_ms, 3),
        "rows": int(len(rev)),
        "sum": round(float(rev.sum()), 2),
    }

    # 4. JSON roundtrip hotspot
    records = make_json_inputs()
    t0 = time.perf_counter()
    payload = serialize_order_feed(records)
    json_ms = (time.perf_counter() - t0) * 1000.0
    results["serialize_order_feed"] = {
        "elapsed_ms": round(json_ms, 3),
        "records": len(records),
        "bytes": len(payload.encode("utf-8")),
    }

    results.update(_run_optional_native_benchmarks())
    return results


if __name__ == "__main__":
    summary = run_full_workload()
    for name, metrics in summary.items():
        print(f"{name}: {metrics}")
