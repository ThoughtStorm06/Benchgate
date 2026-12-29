---
name: numpy_pandas_vectorization
languages: [python]
triggers: [numpy, np., ndarray, pandas, pd., DataFrame, .apply(, iterrows, axis=1, float64]
roles: [analyzer, optimizer]
description: Replacing Python element-wise loops and Pandas row-wise .apply() with vectorized NumPy array operations.
---

## Pattern: Vectorized NumPy / Pandas Evaluation
- **Symptom**: Python `for` loops over `np.ndarray` or `df.apply(lambda row: ..., axis=1)`.
- **Fix**: Extract underlying NumPy arrays (`df["col"].to_numpy(dtype=np.float64, copy=False)`) and apply vectorized element-wise arithmetic, `np.where`, or `np.select`.

## Critical Correctness Traps
1. **Always inspect called helpers via `get_symbol()`**:
   - Before inlining a helper like `apply_vip_discount(price, qty, is_vip)`, fetch its exact source with `get_symbol("apply_vip_discount")` so you don't miss secondary branches (e.g., `qty >= 10` bulk 5% discount `* 0.95` in addition to `is_vip` `* 0.85`).
2. **Exact boundary conditions**:
   - Preserve `<` vs `<=` and `>` vs `>=` (e.g., `val < 80.0`, `val < 120.0`, `qty >= 10`).
3. **Return dtype & empty inputs**:
   - Ensure the return type matches baseline (`np.ndarray` with `dtype=np.float64`), even for empty arrays (`len == 0`).
   - Avoid unnecessary copies and watch floating-point equivalence (`rtol=1e-6, atol=1e-8`).
