#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>

#include "analytics.hpp"
#include "feed_parser.hpp"
#include "order_book.hpp"

int main(int argc, char* argv[]) {
    std::size_t num_events = 120000;
    if (argc > 1) {
        long parsed = std::strtol(argv[1], nullptr, 10);
        if (parsed > 0) {
            num_events = static_cast<std::size_t>(parsed);
        }
    }

    using Clock = std::chrono::steady_clock;
    auto ms_since = [](Clock::time_point start) {
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    };

    ob::FeedParser parser;

    auto t0 = Clock::now();
    auto raw_feed = parser.generate_synthetic_feed(num_events, 42);
    double gen_ms = ms_since(t0);

    auto t1 = Clock::now();
    auto orders = parser.parse_batch(raw_feed);
    double parse_ms = ms_since(t1);

    auto t2 = Clock::now();
    ob::MatchingEngine engine;
    auto trades = engine.process_batch(orders);
    double match_ms = ms_since(t2);

    auto t3 = Clock::now();
    auto summary = ob::analytics::summarize_session(trades, engine, 5, 50);
    double analytics_ms = ms_since(t3);

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "=== C++17 Order Book Benchmark ===\n";
    std::cout << "Events generated : " << raw_feed.size() << " (" << gen_ms << " ms)\n";
    std::cout << "Orders parsed    : " << orders.size() << " (" << parse_ms << " ms)\n";
    std::cout << "Trades matched   : " << summary.total_trades << " (" << match_ms << " ms)\n";
    std::cout << "Analytics pass   : " << summary.rolling_volatilities.size()
              << " vol points (" << analytics_ms << " ms)\n";
    std::cout << "Active orders    : " << engine.total_active_orders()
              << " across " << engine.symbols().size() << " symbols\n";
    std::cout << "Total volume     : " << summary.total_volume
              << " | Overall VWAP: $" << summary.overall_vwap << "\n\n";

    std::cout << "Top Active Symbols:\n";
    for (const auto& s : summary.top_symbols) {
        std::cout << "  " << std::setw(5) << std::left << s.symbol << std::right
                  << " | trades=" << std::setw(5) << s.trade_count
                  << " | vol=" << std::setw(8) << s.total_volume
                  << " | vwap=$" << std::setw(7) << s.vwap
                  << " | spread=" << s.last_spread_ticks << " ticks"
                  << " | rvol=" << std::setprecision(5) << s.realized_volatility
                  << std::setprecision(2) << "\n";
    }

    return 0;
}
