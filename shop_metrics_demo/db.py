"""Deterministic SQLite database seeder for the Shop Metrics demo."""

from __future__ import annotations

import random
import sqlite3

TIERS = ("standard", "silver", "gold", "vip")
STATUSES = ("pending", "paid", "shipped", "delivered", "cancelled")


def seed_db(db_path: str = "shop.db", seed: int = 42) -> sqlite3.Connection:
    """Drop, recreate, and deterministically populate the demo SQLite database.

    Populates:
    - ``users``: 500 rows (ids 1..500)
    - ``orders``: 5,000 rows assigned ONLY to users 1..480 (users 481..500 have 0 orders)
    - ``order_items``: ~15,000 rows (1..5 items per order, integer cents)

    Deliberately creates NO secondary indexes on ``orders.user_id`` or
    ``order_items.order_id`` so N+1 query patterns remain measurable.
    """
    rng = random.Random(seed)
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    cur.executescript(
        """
        DROP TABLE IF EXISTS order_items;
        DROP TABLE IF EXISTS orders;
        DROP TABLE IF EXISTS users;

        CREATE TABLE users (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            tier TEXT NOT NULL
        );

        CREATE TABLE orders (
            id INTEGER PRIMARY KEY,
            user_id INTEGER NOT NULL,
            status TEXT NOT NULL,
            created_at TEXT NOT NULL
        );

        CREATE TABLE order_items (
            id INTEGER PRIMARY KEY,
            order_id INTEGER NOT NULL,
            sku TEXT NOT NULL,
            unit_price_cents INTEGER NOT NULL,
            qty INTEGER NOT NULL
        );
        """
    )

    users = [
        (uid, f"Customer {uid:03d}", rng.choice(TIERS))
        for uid in range(1, 501)
    ]
    cur.executemany("INSERT INTO users (id, name, tier) VALUES (?, ?, ?)", users)

    orders = []
    order_items = []
    item_id = 1
    for oid in range(1, 5001):
        # Deliberately restrict orders to users 1..480 so users 481..500 have 0 orders.
        uid = rng.randint(1, 480)
        status = rng.choice(STATUSES)
        day = rng.randint(1, 28)
        month = rng.randint(1, 12)
        orders.append((oid, uid, status, f"2026-{month:02d}-{day:02d}"))

        num_items = rng.randint(1, 5)
        for _ in range(num_items):
            sku = f"SKU-{rng.randint(1, 2500):05d}"
            unit_price_cents = rng.randint(199, 25000)
            qty = rng.randint(1, 12)
            order_items.append((item_id, oid, sku, unit_price_cents, qty))
            item_id += 1

    cur.executemany(
        "INSERT INTO orders (id, user_id, status, created_at) VALUES (?, ?, ?, ?)",
        orders,
    )
    cur.executemany(
        "INSERT INTO order_items (id, order_id, sku, unit_price_cents, qty) "
        "VALUES (?, ?, ?, ?, ?)",
        order_items,
    )
    conn.commit()
    return conn
