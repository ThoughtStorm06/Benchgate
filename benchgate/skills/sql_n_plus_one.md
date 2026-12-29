---
name: sql_n_plus_one
languages: [python]
triggers: [sqlite3, SELECT, execute, fetchall, fetchone, cursor, conn, JOIN, orders, order_items]
roles: [analyzer, optimizer]
description: Eliminating SQL N+1 query loops with set-based LEFT JOIN aggregation while preserving zero-row entities and exact counts.
---

## Pattern: SQL N+1 Loop Elimination
- **Symptom**: Calling `conn.execute(...)` inside a Python `for` loop (e.g., per user, then per order), producing thousands of roundtrips.
- **Fix**: Collapse into a **single parameterized SQL query** (using `WHERE u.id IN (?, ?, ...)` or a CTE / derived table).

## Critical Correctness Traps
1. **Zero-match parent rows (Users 481–500 trap)**:
   - NEVER use `INNER JOIN` from parent (`users`) to child (`orders` / `order_items`) — it silently drops parents with 0 children!
   - Always use `LEFT JOIN` + `COALESCE(SUM(...), 0)`.
2. **Fan-out count inflation**:
   - When joining `users -> orders -> order_items`, `COUNT(o.id)` counts `order_items` rows instead of distinct orders!
   - Use `COUNT(DISTINCT o.id)` or pre-aggregate `order_items` per `order_id` in a subquery/CTE before joining to `users`.
3. **Preserve input ordering & empty input**:
   - If `not user_ids`: return `[]` immediately without issuing broken `IN ()` SQL.
   - Map SQL rows by `user_id` and rebuild the result list in the exact order of `user_ids`.
4. **Do NOT cheat with `CREATE INDEX` alone**:
   - BenchGate tracks exact SQL query count via `conn.set_trace_callback`. You MUST reduce query count to O(1) (1 query).
