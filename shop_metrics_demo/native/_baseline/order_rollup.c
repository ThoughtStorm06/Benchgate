#include "order_rollup.h"

void compute_rolling_revenue_c(
    const int64_t *cents,
    size_t n,
    size_t window,
    int64_t *out
) {
    if (n == 0 || cents == NULL || out == NULL) {
        return;
    }

    if (window == 0) {
        for (size_t i = 0; i < n; ++i) {
            out[i] = 0;
        }
        return;
    }

    /* Deliberately O(N * W) nested loop baseline for BenchGate optimization. */
    for (size_t i = 0; i < n; ++i) {
        size_t start = (i + 1 > window) ? (i + 1 - window) : 0;
        int64_t sum = 0;
        for (size_t j = start; j <= i; ++j) {
            sum += cents[j];
        }
        out[i] = sum;
    }
}
