"""Shop Metrics service containing four deliberately slow Python hotspots."""

from __future__ import annotations

import json
import sqlite3

import numpy as np
import pandas as pd

from helpers import apply_vip_discount, format_order_record


def get_user_order_summaries(
    conn: sqlite3.Connection,
    user_ids: list[int],
) -> list[dict]:
    """Return per-user order counts and total spend in cents, preserving user_ids order.

    Deliberately implemented with an N+1 SQLite query pattern (~5,501+ queries for
    500 users / 5,000 orders). Users with no orders (e.g. ids 481..500) must still
    be returned with ``order_count=0`` and ``total_cents=0``.
    """
    if not user_ids:
        return []

    cur = conn.cursor()
    user_rows = cur.execute("SELECT id, name, tier FROM users").fetchall()
    users_by_id = {int(row[0]): (row[1], row[2]) for row in user_rows}

    summaries: list[dict] = []
    for uid in user_ids:
        uid_int = int(uid)
        user_info = users_by_id.get(uid_int)
        if user_info is None:
            continue
        name, tier = user_info

        order_rows = cur.execute(
            "SELECT id FROM orders WHERE user_id = ?",
            (uid_int,),
        ).fetchall()

        total_cents = 0
        for (order_id,) in order_rows:
            item_rows = cur.execute(
                "SELECT unit_price_cents, qty FROM order_items WHERE order_id = ?",
                (order_id,),
            ).fetchall()
            for unit_price_cents, qty in item_rows:
                total_cents += int(unit_price_cents) * int(qty)

        summaries.append(
            {
                "user_id": uid_int,
                "name": name,
                "tier": tier,
                "order_count": len(order_rows),
                "total_cents": int(total_cents),
            }
        )
    return summaries


def score_order_amounts(amounts: np.ndarray) -> np.ndarray:
    """Assign risk-weighted scores to order amounts.

    Rules:
    - ``val < 80.0``  -> ``val * 0.5``
    - ``val < 120.0`` -> ``val * 1.0``
    - ``else``        -> ``val * 2.0``
    """
    n = len(amounts)
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        val = float(amounts[i])
        if val < 80.0:
            out[i] = val * 0.5
        elif val < 120.0:
            out[i] = val * 1.0
        else:
            out[i] = val * 2.0
    return out


def compute_discounted_revenue(df: pd.DataFrame) -> np.ndarray:
    """Compute discounted revenue for each row using ``apply_vip_discount``."""
    if len(df) == 0:
        return np.empty(0, dtype=np.float64)
    return df.apply(
        lambda row: apply_vip_discount(row["price"], row["qty"], row["is_vip"]),
        axis=1,
    ).to_numpy(dtype=np.float64)


def serialize_order_feed(records: list[dict]) -> str:
    """Format and serialize an order feed to a JSON array string."""
    normalized: list[dict] = []
    for record in records:
        formatted = format_order_record(record)
        encoded = json.dumps(formatted, ensure_ascii=False)
        normalized.append(json.loads(encoded))
    return json.dumps(normalized, ensure_ascii=False)
