#ifndef SHOP_METRICS_SKU_MATCHER_HPP
#define SHOP_METRICS_SKU_MATCHER_HPP

#include <cstddef>
#include <string>
#include <vector>

/**
 * Count how many entries in `queries` exist in `catalog`.
 *
 * Each matching query is counted once even if `catalog` contains duplicate SKUs.
 */
std::size_t count_matching_skus_cpp(
    const std::vector<std::string>& catalog,
    const std::vector<std::string>& queries
);

extern "C" {
/**
 * C-ABI wrapper around `count_matching_skus_cpp` for ctypes/FFI harnesses.
 */
std::size_t count_matching_skus_c_abi(
    const char* const* catalog,
    std::size_t catalog_len,
    const char* const* queries,
    std::size_t queries_len
);
}

#endif // SHOP_METRICS_SKU_MATCHER_HPP
