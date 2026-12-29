#include "order_book.hpp"

#include <algorithm>

namespace ob {

SymbolOrderBook::SymbolOrderBook(std::string symbol) : symbol_(std::move(symbol)) {}

std::vector<Trade> SymbolOrderBook::process_order(
    const Order& order,
    std::uint64_t& next_trade_id
) {
    if (order.type == EventType::Cancel) {
        cancel_order(order.order_id);
        return {};
    }
    if (order.type == EventType::Modify) {
        cancel_order(order.order_id);
    }
    if (order.quantity <= 0 || order.price_ticks <= 0) {
        return {};
    }

    if (order.side == Side::Buy) {
        return match_buy(order, next_trade_id);
    }
    return match_sell(order, next_trade_id);
}

std::vector<Trade> SymbolOrderBook::match_buy(
    Order incoming,
    std::uint64_t& next_trade_id
) {
    std::vector<Trade> trades;

    while (incoming.quantity > 0 && !asks_.empty()) {
        auto best_ask_it = asks_.begin();
        if (best_ask_it->first > incoming.price_ticks) {
            break;
        }

        auto& queue = best_ask_it->second;
        while (incoming.quantity > 0 && !queue.empty()) {
            Order& resting = queue.front();
            std::int64_t fill_qty = std::min(incoming.quantity, resting.quantity);

            trades.push_back(Trade{
                next_trade_id++,
                incoming.timestamp_us,
                symbol_,
                incoming.order_id,
                resting.order_id,
                resting.price_ticks,
                fill_qty,
            });

            incoming.quantity -= fill_qty;
            resting.quantity -= fill_qty;
            if (resting.quantity == 0) {
                order_index_.erase(resting.order_id);
                queue.pop_front();
            }
        }

        if (queue.empty()) {
            asks_.erase(best_ask_it);
        }
    }

    if (incoming.quantity > 0) {
        order_index_[incoming.order_id] = {Side::Buy, incoming.price_ticks};
        bids_[incoming.price_ticks].push_back(std::move(incoming));
    }

    return trades;
}

std::vector<Trade> SymbolOrderBook::match_sell(
    Order incoming,
    std::uint64_t& next_trade_id
) {
    std::vector<Trade> trades;

    while (incoming.quantity > 0 && !bids_.empty()) {
        auto best_bid_it = bids_.begin();
        if (best_bid_it->first < incoming.price_ticks) {
            break;
        }

        auto& queue = best_bid_it->second;
        while (incoming.quantity > 0 && !queue.empty()) {
            Order& resting = queue.front();
            std::int64_t fill_qty = std::min(incoming.quantity, resting.quantity);

            trades.push_back(Trade{
                next_trade_id++,
                incoming.timestamp_us,
                symbol_,
                resting.order_id,
                incoming.order_id,
                resting.price_ticks,
                fill_qty,
            });

            incoming.quantity -= fill_qty;
            resting.quantity -= fill_qty;
            if (resting.quantity == 0) {
                order_index_.erase(resting.order_id);
                queue.pop_front();
            }
        }

        if (queue.empty()) {
            bids_.erase(best_bid_it);
        }
    }

    if (incoming.quantity > 0) {
        order_index_[incoming.order_id] = {Side::Sell, incoming.price_ticks};
        asks_[incoming.price_ticks].push_back(std::move(incoming));
    }

    return trades;
}

bool SymbolOrderBook::cancel_order(std::uint64_t order_id) {
    auto idx_it = order_index_.find(order_id);
    if (idx_it == order_index_.end()) {
        return false;
    }

    auto [side, price] = idx_it->second;
    order_index_.erase(idx_it);

    auto remove_from_queue = [&](auto& side_map) -> bool {
        auto lvl_it = side_map.find(price);
        if (lvl_it == side_map.end()) {
            return false;
        }
        auto& queue = lvl_it->second;
        for (auto it = queue.begin(); it != queue.end(); ++it) {
            if (it->order_id == order_id) {
                queue.erase(it);
                if (queue.empty()) {
                    side_map.erase(lvl_it);
                }
                return true;
            }
        }
        return false;
    };

    if (side == Side::Buy) {
        return remove_from_queue(bids_);
    }
    return remove_from_queue(asks_);
}

MarketSnapshot SymbolOrderBook::snapshot(std::size_t max_levels) const {
    MarketSnapshot snap;
    snap.symbol = symbol_;

    if (!bids_.empty()) {
        snap.best_bid = bids_.begin()->first;
    }
    if (!asks_.empty()) {
        snap.best_ask = asks_.begin()->first;
    }
    if (snap.best_bid > 0 && snap.best_ask > 0) {
        snap.spread_ticks = snap.best_ask - snap.best_bid;
        snap.mid_price = ticks_to_dollars(snap.best_bid + snap.best_ask) * 0.5;
    }

    std::size_t count = 0;
    for (const auto& [price, queue] : bids_) {
        if (count++ >= max_levels) {
            break;
        }
        std::int64_t qty = 0;
        for (const auto& o : queue) {
            qty += o.quantity;
        }
        snap.bid_depth.push_back(PriceLevel{price, qty, queue.size()});
    }

    count = 0;
    for (const auto& [price, queue] : asks_) {
        if (count++ >= max_levels) {
            break;
        }
        std::int64_t qty = 0;
        for (const auto& o : queue) {
            qty += o.quantity;
        }
        snap.ask_depth.push_back(PriceLevel{price, qty, queue.size()});
    }

    return snap;
}

std::size_t SymbolOrderBook::active_order_count() const {
    return order_index_.size();
}

std::vector<Trade> MatchingEngine::submit(const Order& order) {
    auto it = books_.find(order.symbol);
    if (it == books_.end()) {
        it = books_.emplace(order.symbol, SymbolOrderBook(order.symbol)).first;
    }
    return it->second.process_order(order, next_trade_id_);
}

std::vector<Trade> MatchingEngine::process_batch(const std::vector<Order>& orders) {
    std::vector<Trade> all_trades;
    all_trades.reserve(orders.size() / 2);
    for (const auto& order : orders) {
        auto trades = submit(order);
        for (auto& t : trades) {
            all_trades.push_back(std::move(t));
        }
    }
    return all_trades;
}

MarketSnapshot MatchingEngine::snapshot(
    const std::string& symbol,
    std::size_t max_levels
) const {
    auto it = books_.find(symbol);
    if (it == books_.end()) {
        MarketSnapshot empty;
        empty.symbol = symbol;
        return empty;
    }
    return it->second.snapshot(max_levels);
}

std::vector<std::string> MatchingEngine::symbols() const {
    std::vector<std::string> out;
    out.reserve(books_.size());
    for (const auto& [sym, _] : books_) {
        out.push_back(sym);
    }
    std::sort(out.begin(), out.end());
    return out;
}

std::size_t MatchingEngine::total_active_orders() const {
    std::size_t total = 0;
    for (const auto& [_, book] : books_) {
        total += book.active_order_count();
    }
    return total;
}

}  // namespace ob
