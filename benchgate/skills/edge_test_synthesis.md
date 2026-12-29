---
name: edge_test_synthesis
languages: [all]
triggers: [def , void , size_t, if , elif , >=, <=, <, >, JOIN, window, empty]
roles: [verifier]
description: Synthesizing high-signal adversarial edge test cases from AST/brace slices, branch constants, and helper call graphs.
---

## Adversarial Edge-Test Synthesis Playbook
When unit tests are absent or incomplete, synthesize compact inputs that target the exact failure modes LLMs introduce when optimizing:

1. **Empty & Singleton Inputs**:
   - Empty list `[]`, empty NumPy array, empty DataFrame, `n = 0`, `n = 1`, empty `catalog` / `queries`.
2. **Branch Boundary Constants**:
   - For every numeric literal `K` extracted from `if/elif` conditions (e.g., `80.0`, `120.0`, `10`), test `K - eps`, `K`, and `K + eps` (or `K - 1`, `K`, `K + 1` for integers).
3. **Zero-Match / Outer-Join Entities**:
   - For SQL/relational queries, explicitly include IDs with 0 child rows alongside IDs with multiple child rows and multi-item orders.
4. **C/C++ Memory & Window Boundaries**:
   - `window == 0`, `window == 1`, `window == n`, `window > n`, negative `int64_t` values.
   - Duplicate catalog entries, duplicate query entries, case-sensitivity differences (`"SKU-1"` vs `"sku-1"`).
5. **Encoding & Formatting**:
   - Unicode strings, mixed-case status values, zero cents, fractional dollar rounding.
