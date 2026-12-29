---
name: json_serialization
languages: [python]
triggers: [json.dumps, json.loads, serialize, format_order_record, dumps, loads]
roles: [analyzer, optimizer]
description: Removing redundant per-record json.dumps/json.loads roundtrips and overhead in Python serialization pipelines.
---

## Pattern: Single-Pass Batch JSON Serialization
- **Symptom**: Calling `json.dumps` / `json.loads` per item inside a loop, or building intermediate dicts redundantly.
- **Fix**: Build the list of formatted dicts in a single tight list comprehension (inlining the helper after checking it via `get_symbol`), then call `json.dumps(items)` ONCE at the end.

## Critical Correctness Traps
1. **Inspect formatting helpers via `get_symbol()`**:
   - Verify exact output keys, rounding (`round(total_cents / 100.0, 2)`), and casing (`str(status).upper()`).
2. **JSON equivalence & Unicode**:
   - `json.loads(patched) == json.loads(baseline)` must hold for empty lists `[]`, Unicode customer names, and edge numeric values.
3. **Keep standard library `json.dumps`** so no extra third-party dependency is required.
