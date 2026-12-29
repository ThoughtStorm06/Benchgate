#ifndef OB_FEED_PARSER_HPP
#define OB_FEED_PARSER_HPP

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "types.hpp"

namespace ob {

/**
 * Parses CSV/FIX-like order feed lines into typed Order events and generates
 * deterministic synthetic multi-symbol market feeds.
 *
 * Line format:
 *   TYPE,ORDER_ID,TIMESTAMP_US,SYMBOL,SIDE,PRICE_TICKS,QUANTITY
 * Example:
 *   NEW,10001,1700000001234,AAPL,B,18250,100
 */
class FeedParser {
public:
    std::optional<Order> parse_line(const std::string& line) const;
    std::vector<Order> parse_batch(const std::vector<std::string>& lines) const;
    std::vector<std::string> generate_synthetic_feed(
        std::size_t num_events,
        std::uint64_t seed = 42
    ) const;
};

}  // namespace ob

#endif  // OB_FEED_PARSER_HPP
