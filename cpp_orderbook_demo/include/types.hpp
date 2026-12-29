#ifndef OB_TYPES_HPP
#define OB_TYPES_HPP

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ob {

enum class Side : std::uint8_t {
    Buy = 0,
    Sell = 1,
};

enum class EventType : std::uint8_t {
    New = 0,
    Cancel = 1,
    Modify = 2,
};

struct Order {
    std::uint64_t order_id = 0;
    std::uint64_t timestamp_us = 0;
    std::string symbol;
    Side side = Side::Buy;
    std::int64_t price_ticks = 0;  // 1 tick = $0.01
    std::int64_t quantity = 0;
    EventType type = EventType::New;
};

struct Trade {
    std::uint64_t trade_id = 0;
    std::uint64_t timestamp_us = 0;
    std::string symbol;
    std::uint64_t buy_order_id = 0;
    std::uint64_t sell_order_id = 0;
    std::int64_t price_ticks = 0;
    std::int64_t quantity = 0;
};

struct PriceLevel {
    std::int64_t price_ticks = 0;
    std::int64_t total_quantity = 0;
    std::size_t order_count = 0;
};

struct MarketSnapshot {
    std::string symbol;
    std::int64_t best_bid = 0;
    std::int64_t best_ask = 0;
    std::int64_t spread_ticks = 0;
    double mid_price = 0.0;
    std::vector<PriceLevel> bid_depth;
    std::vector<PriceLevel> ask_depth;
};

inline std::string side_to_string(Side side) {
    return side == Side::Buy ? "BUY" : "SELL";
}

inline double ticks_to_dollars(std::int64_t ticks) {
    return static_cast<double>(ticks) * 0.01;
}

}  // namespace ob

#endif  // OB_TYPES_HPP
