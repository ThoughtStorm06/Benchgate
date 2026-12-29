#ifndef OB_ORDER_BOOK_HPP
#define OB_ORDER_BOOK_HPP

#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "types.hpp"

namespace ob {

/**
 * Single-symbol price-time priority limit order book.
 */
class SymbolOrderBook {
public:
    explicit SymbolOrderBook(std::string symbol);

    std::vector<Trade> process_order(const Order& order, std::uint64_t& next_trade_id);
    bool cancel_order(std::uint64_t order_id);
    MarketSnapshot snapshot(std::size_t max_levels = 5) const;
    std::size_t active_order_count() const;
    const std::string& symbol() const { return symbol_; }

private:
    std::vector<Trade> match_buy(Order incoming, std::uint64_t& next_trade_id);
    std::vector<Trade> match_sell(Order incoming, std::uint64_t& next_trade_id);

    std::string symbol_;
    std::map<std::int64_t, std::deque<Order>, std::greater<std::int64_t>> bids_;
    std::map<std::int64_t, std::deque<Order>> asks_;
    std::unordered_map<std::uint64_t, std::pair<Side, std::int64_t>> order_index_;
};

/**
 * Multi-symbol matching engine routing incoming order events to per-symbol books.
 */
class MatchingEngine {
public:
    std::vector<Trade> submit(const Order& order);
    std::vector<Trade> process_batch(const std::vector<Order>& orders);
    MarketSnapshot snapshot(const std::string& symbol, std::size_t max_levels = 5) const;
    std::vector<std::string> symbols() const;
    std::size_t total_active_orders() const;

private:
    std::unordered_map<std::string, SymbolOrderBook> books_;
    std::uint64_t next_trade_id_ = 1;
};

}  // namespace ob

#endif  // OB_ORDER_BOOK_HPP
