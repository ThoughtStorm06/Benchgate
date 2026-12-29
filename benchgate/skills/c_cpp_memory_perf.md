---
name: c_cpp_memory_perf
languages: [c, cpp]
triggers: [int64_t, size_t, std::vector, std::string, window, rolling, catalog, queries, for (]
roles: [analyzer, optimizer]
description: Algorithmic O(N) sliding windows, hash-set lookups, and zero-copy views in C11/C++17 with strict ASan/UBSan safety.
---

## Pattern 1: C11 O(N * W) -> O(N) Sliding Window
- Maintain a running `int64_t sum = 0`.
- At each index `i` in `0..n-1`:
  - Add `cents[i]` to `sum`.
  - **ONLY IF `i >= window`**, subtract `cents[i - window]`!
  - Store `out[i] = sum`.
- **ASan Trap**: Subtracting `cents[i - window]` when `i < window` causes unsigned `size_t` underflow and a catastrophic `heap-buffer-overflow` caught immediately by AddressSanitizer!
- **Edge cases**: Guard `if (n == 0 || cents == NULL || out == NULL) return;` and `if (window == 0) { for (size_t i = 0; i < n; ++i) out[i] = 0; return; }`.

## Pattern 2: C++17 O(N * M) -> O(N + M) Hash Lookup
- Replace nested linear scans copying `std::string` by value with `std::unordered_set<std::string_view>`.
- Call `set.reserve(catalog.size())` to avoid rehashing.
- Insert `std::string_view(s)` for each `const auto& s : catalog` (safe because `catalog` outlives the local set!).
- Count queries with `if (set.find(std::string_view(q)) != set.end()) ++matches;` — each matching query is counted once even when `catalog` has duplicates.
- **UBSan/ASan Trap**: Never store a `std::string_view` to a temporary `std::string` that is destroyed before lookup!
