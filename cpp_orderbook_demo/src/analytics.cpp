#include "analytics.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_map>

namespace ob::analytics {

double compute_vwap(const std::vector<Trade>& trades) {
    if (trades.empty()) {
        return 0.0;
    }

    double notional = 0.0;
    std::int64_t volume = 0;
    for (const auto& t : trades) {
        notional += ticks_to_dollars(t.price_ticks) * static_cast<double>(t.quantity);
        volume += t.quantity;
    }
    return volume > 0 ? (notional / static_cast<double>(volume)) : 0.0;
}

std::vector<double> compute_rolling_volatility(
    const std::vector<Trade>& trades,
    std::size_t window
) {
    if (trades.size() < 2 || window < 2) {
        return {};
    }

    std::vector<double> log_returns;
    log_returns.reserve(trades.size() - 1);
    for (std::size_t i = 1; i < trades.size(); ++i) {
        if (trades[i - 1].price_ticks > 0 && trades[i].price_ticks > 0) {
            double r = std::log(
                static_cast<double>(trades[i].price_ticks) /
                static_cast<double>(trades[i - 1].price_ticks)
            );
            log_returns.push_back(r);
        }
    }

    if (log_returns.size() < window) {
        return {};
    }

    std::vector<double> vols;
    vols.reserve(log_returns.size() - window + 1);
    for (std::size_t i = window - 1; i < log_returns.size(); ++i) {
        std::size_t start = i + 1 - window;
        double mean = 0.0;
        for (std::size_t j = start; j <= i; ++j) {
            mean += log_returns[j];
        }
        mean /= static_cast<double>(window);

        double sq_sum = 0.0;
        for (std::size_t j = start; j <= i; ++j) {
            double diff = log_returns[j] - mean;
            sq_sum += diff * diff;
        }
        vols.push_back(std::sqrt(sq_sum / static_cast<double>(window - 1)));
    }

    return vols;
}

std::vector<SymbolStats> compute_top_k_symbols(
    const std::vector<Trade>& trades,
    const MatchingEngine& engine,
    std::size_t k
) {
    std::unordered_map<std::string, std::vector<Trade>> by_symbol;
    for (const auto& t : trades) {
        by_symbol[t.symbol].push_back(t);
    }

    std::vector<SymbolStats> stats;
    stats.reserve(by_symbol.size());

    for (const auto& [sym, sym_trades] : by_symbol) {
        SymbolStats s;
        s.symbol = sym;
        s.trade_count = sym_trades.size();
        s.min_price_ticks = std::numeric_limits<std::int64_t>::max();
        s.max_price_ticks = std::numeric_limits<std::int64_t>::min();

        for (const auto& t : sym_trades) {
            s.total_volume += t.quantity;
            s.min_price_ticks = std::min(s.min_price_ticks, t.price_ticks);
            s.max_price_ticks = std::max(s.max_price_ticks, t.price_ticks);
        }
        s.vwap = compute_vwap(sym_trades);

        auto vols = compute_rolling_volatility(sym_trades, 20);
        if (!vols.empty()) {
            s.realized_volatility = vols.back();
        }

        auto snap = engine.snapshot(sym, 3);
        s.last_spread_ticks = snap.spread_ticks;
        stats.push_back(std::move(s));
    }

    std::sort(
        stats.begin(),
        stats.end(),
        [](const SymbolStats& a, const SymbolStats& b) {
            if (a.total_volume != b.total_volume) {
                return a.total_volume > b.total_volume;
            }
            return a.symbol < b.symbol;
        }
    );

    if (k < stats.size()) {
        stats.resize(k);
    }
    return stats;
}

AnalyticsSummary summarize_session(
    const std::vector<Trade>& trades,
    const MatchingEngine& engine,
    std::size_t top_k,
    std::size_t vol_window
) {
    AnalyticsSummary summary;
    summary.total_trades = trades.size();
    for (const auto& t : trades) {
        summary.total_volume += t.quantity;
    }
    summary.overall_vwap = compute_vwap(trades);
    summary.top_symbols = compute_top_k_symbols(trades, engine, top_k);
    summary.rolling_volatilities = compute_rolling_volatility(trades, vol_window);
    return summary;
}

}  // namespace ob::analytics
