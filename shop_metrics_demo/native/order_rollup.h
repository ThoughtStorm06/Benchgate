#ifndef SHOP_METRICS_ORDER_ROLLUP_H
#define SHOP_METRICS_ORDER_ROLLUP_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Compute trailing rolling revenue sums in cents.
 *
 * For each index i in [0, n), writes the sum of
 * cents[max(0, i + 1 - window) .. i] into out[i].
 *
 * If n == 0, cents == NULL, or out == NULL, returns immediately.
 * If window == 0, sets out[i] = 0 for all i in [0, n).
 */
void compute_rolling_revenue_c(
    const int64_t *cents,
    size_t n,
    size_t window,
    int64_t *out
);

#ifdef __cplusplus
}
#endif

#endif /* SHOP_METRICS_ORDER_ROLLUP_H */
