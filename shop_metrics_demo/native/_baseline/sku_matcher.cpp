#include "sku_matcher.hpp"

std::size_t count_matching_skus_cpp(
    const std::vector<std::string>& catalog,
    const std::vector<std::string>& queries
) {
    /* Deliberately O(N * M) linear scan with by-value string copies. */
    std::size_t matches = 0;
    for (std::size_t q = 0; q < queries.size(); ++q) {
        std::string query_copy = queries[q];
        bool found = false;
        for (std::size_t c = 0; c < catalog.size(); ++c) {
            std::string catalog_copy = catalog[c];
            if (catalog_copy == query_copy) {
                found = true;
                break;
            }
        }
        if (found) {
            ++matches;
        }
    }
    return matches;
}

extern "C" std::size_t count_matching_skus_c_abi(
    const char* const* catalog,
    std::size_t catalog_len,
    const char* const* queries,
    std::size_t queries_len
) {
    if (catalog == nullptr || queries == nullptr || catalog_len == 0 || queries_len == 0) {
        return 0;
    }

    std::vector<std::string> catalog_vec;
    catalog_vec.reserve(catalog_len);
    for (std::size_t i = 0; i < catalog_len; ++i) {
        catalog_vec.emplace_back(catalog[i] != nullptr ? catalog[i] : "");
    }

    std::vector<std::string> queries_vec;
    queries_vec.reserve(queries_len);
    for (std::size_t i = 0; i < queries_len; ++i) {
        queries_vec.emplace_back(queries[i] != nullptr ? queries[i] : "");
    }

    return count_matching_skus_cpp(catalog_vec, queries_vec);
}
