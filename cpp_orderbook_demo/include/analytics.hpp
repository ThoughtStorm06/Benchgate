#ifndef OB_ANALYTICS_HPP
#define OB_ANALYTICS_HPP

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "order_book.hpp"
#include "types.hpp"

namespace ob::analytics {

struct SymbolStats {
    std::string symbol;
    std::size_t trade_count = 0;
    std::int64_t total_volume = 0;
    double vwap = 0.0;
    double realized_volatility = 0.0;
    std::int64_t min_price_ticks = 0;
    std::int64_t max_price_ticks = 0;
    std::int64_t last_spread_ticks = 0;
};

struct AnalyticsSummary {
    std::size_t total_trades = 0;
    std::int64_t total_volume = 0;
    double overall_vwap = 0.0;
    std::vector<SymbolStats> top_symbols;
    std::vector<double> rolling_volatilities;
};

double compute_vwap(const std::vector<Trade>& trades);

std::vector<double> compute_rolling_volatility(
    const std::vector<Trade>& trades,
    std::size_t window
);

std::vector<SymbolStats> compute_top_k_symbols(
    const std::vector<Trade>& trades,
    const MatchingEngine& engine,
    std::size_t k
);

AnalyticsSummary summarize_session(
    const std::vector<Trade>& trades,
    const MatchingEngine& engine,
    std::size_t top_k = 5,
    std::size_t vol_window = 50
);

}  // namespace ob::analytics

#endif  // OB_ANALYTICS_HPP
