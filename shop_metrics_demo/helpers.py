"""Shared helper functions used by service.py hotspots."""

from __future__ import annotations


def apply_vip_discount(price: float, qty: int, is_vip: bool) -> float:
    """Compute discounted line-item revenue.

    Applies a 15% discount when ``is_vip`` is True, plus an additional 5% bulk
    discount when ``qty >= 10``.
    """
    total = float(price) * int(qty)
    if is_vip:
        total *= 0.85
    if qty >= 10:
        total *= 0.95
    return total


def format_order_record(record: dict) -> dict:
    """Normalize a raw order record for external JSON feed serialization."""
    return {
        "order_id": record["order_id"],
        "user_id": record["user_id"],
        "customer": record["customer"],
        "tier": record["tier"],
        "total_dollars": round(record["total_cents"] / 100.0, 2),
        "status": str(record["status"]).upper(),
    }
