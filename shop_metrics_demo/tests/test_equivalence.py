"""Equivalence and edge-case test suite for the Shop Metrics demo hotspots."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from helpers import apply_vip_discount, format_order_record
from service import (
    compute_discounted_revenue,
    get_user_order_summaries,
    score_order_amounts,
    serialize_order_feed,
)
from workload import (
    make_json_inputs,
    make_numpy_inputs,
    make_pandas_inputs,
    make_sql_inputs,
)


def _reference_sql_summaries(conn, user_ids: list[int]) -> list[dict]:
    if not user_ids:
        return []
    rows = conn.execute(
        """
        SELECT
            u.id,
            u.name,
            u.tier,
            COUNT(DISTINCT o.id) AS order_count,
            COALESCE(SUM(oi.unit_price_cents * oi.qty), 0) AS total_cents
        FROM users u
        LEFT JOIN orders o ON o.user_id = u.id
        LEFT JOIN order_items oi ON oi.order_id = o.id
        GROUP BY u.id, u.name, u.tier
        """
    ).fetchall()
    by_id = {
        int(r[0]): {
            "user_id": int(r[0]),
            "name": r[1],
            "tier": r[2],
            "order_count": int(r[3]),
            "total_cents": int(r[4]),
        }
        for r in rows
    }
    return [by_id[int(uid)] for uid in user_ids if int(uid) in by_id]


def test_get_user_order_summaries_full_and_zero_order_users():
    conn, user_ids = make_sql_inputs()
    try:
        actual = get_user_order_summaries(conn, user_ids)
        expected = _reference_sql_summaries(conn, user_ids)
    finally:
        conn.close()

    assert len(actual) == 500
    assert actual == expected

    # Users 481..500 must be present with zero orders and zero spend.
    zero_order_users = [row for row in actual if row["user_id"] >= 481]
    assert len(zero_order_users) == 20
    for row in zero_order_users:
        assert row["order_count"] == 0
        assert row["total_cents"] == 0


def test_get_user_order_summaries_order_preservation_and_empty():
    conn, _ = make_sql_inputs()
    try:
        assert get_user_order_summaries(conn, []) == []
        subset = [500, 1, 485, 42, 481]
        actual = get_user_order_summaries(conn, subset)
        expected = _reference_sql_summaries(conn, subset)
    finally:
        conn.close()

    assert [row["user_id"] for row in actual] == subset
    assert actual == expected


def test_score_order_amounts_boundaries_and_empty():
    empty = np.array([], dtype=np.float64)
    empty_out = score_order_amounts(empty)
    assert empty_out.shape == (0,)
    assert empty_out.dtype == np.float64

    boundaries = np.array(
        [-10.0, 0.0, 79.9999, 80.0, 80.0001, 119.9999, 120.0, 120.0001, 250.0],
        dtype=np.float64,
    )
    expected = np.array(
        [
            -10.0 * 0.5,
            0.0 * 0.5,
            79.9999 * 0.5,
            80.0 * 1.0,
            80.0001 * 1.0,
            119.9999 * 1.0,
            120.0 * 2.0,
            120.0001 * 2.0,
            250.0 * 2.0,
        ],
        dtype=np.float64,
    )
    actual = score_order_amounts(boundaries)
    assert actual.dtype == np.float64
    assert np.allclose(actual, expected, rtol=1e-6, atol=1e-8)


def test_score_order_amounts_full_workload():
    amounts = make_numpy_inputs()
    actual = score_order_amounts(amounts)
    expected = np.where(
        amounts < 80.0,
        amounts * 0.5,
        np.where(amounts < 120.0, amounts * 1.0, amounts * 2.0),
    )
    assert actual.shape == amounts.shape
    assert actual.dtype == np.float64
    assert np.allclose(actual, expected, rtol=1e-6, atol=1e-8)


def test_compute_discounted_revenue_qty_and_vip_edges():
    empty_df = pd.DataFrame(
        {
            "price": pd.Series([], dtype=np.float64),
            "qty": pd.Series([], dtype=np.int64),
            "is_vip": pd.Series([], dtype=bool),
        }
    )
    empty_out = compute_discounted_revenue(empty_df)
    assert empty_out.shape == (0,)
    assert empty_out.dtype == np.float64

    edge_df = pd.DataFrame(
        {
            "price": [100.0, 100.0, 100.0, 100.0],
            "qty": [9, 10, 9, 10],
            "is_vip": [False, False, True, True],
        }
    )
    expected = np.array(
        [
            100.0 * 9,
            100.0 * 10 * 0.95,
            100.0 * 9 * 0.85,
            100.0 * 10 * 0.85 * 0.95,
        ],
        dtype=np.float64,
    )
    actual = compute_discounted_revenue(edge_df)
    assert actual.dtype == np.float64
    assert np.allclose(actual, expected, rtol=1e-6, atol=1e-8)


def test_compute_discounted_revenue_full_workload():
    df = make_pandas_inputs()
    actual = compute_discounted_revenue(df)
    expected = (
        df["price"].to_numpy(dtype=np.float64)
        * df["qty"].to_numpy(dtype=np.float64)
        * np.where(df["is_vip"].to_numpy(dtype=bool), 0.85, 1.0)
        * np.where(df["qty"].to_numpy(dtype=np.int64) >= 10, 0.95, 1.0)
    )
    assert actual.shape == (len(df),)
    assert actual.dtype == np.float64
    assert np.allclose(actual, expected, rtol=1e-6, atol=1e-8)

    # Sanity-check helper directly
    assert np.isclose(apply_vip_discount(50.0, 10, True), 50.0 * 10 * 0.85 * 0.95)


def test_serialize_order_feed_unicode_and_empty():
    assert json.loads(serialize_order_feed([])) == []

    unicode_records = [
        {
            "order_id": 101,
            "user_id": 7,
            "customer": "Renée Müller",
            "tier": "vip",
            "total_cents": 12345,
            "status": "shipped",
        },
        {
            "order_id": 102,
            "user_id": 8,
            "customer": "山田太郎 — Café 🚀",
            "tier": "gold",
            "total_cents": 99,
            "status": "Pending",
        },
    ]
    serialized = serialize_order_feed(unicode_records)
    parsed = json.loads(serialized)
    expected = [format_order_record(r) for r in unicode_records]
    assert parsed == expected
    assert parsed[0]["total_dollars"] == 123.45
    assert parsed[0]["status"] == "SHIPPED"
    assert parsed[1]["customer"] == "山田太郎 — Café 🚀"
    assert parsed[1]["total_dollars"] == 0.99
    assert parsed[1]["status"] == "PENDING"


def test_serialize_order_feed_full_workload():
    records = make_json_inputs()
    serialized = serialize_order_feed(records)
    parsed = json.loads(serialized)
    assert len(parsed) == len(records)
    assert parsed[0] == format_order_record(records[0])
    assert parsed[-1] == format_order_record(records[-1])
