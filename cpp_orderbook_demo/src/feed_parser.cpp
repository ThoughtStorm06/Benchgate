#include "feed_parser.hpp"

#include <algorithm>
#include <array>
#include <random>
#include <sstream>
#include <stdexcept>

namespace ob {

namespace {

bool parse_event_type(const std::string& token, EventType& out) {
    if (token == "NEW" || token == "D") {
        out = EventType::New;
        return true;
    }
    if (token == "CANCEL" || token == "F") {
        out = EventType::Cancel;
        return true;
    }
    if (token == "MOD" || token == "G") {
        out = EventType::Modify;
        return true;
    }
    return false;
}

bool parse_side_token(const std::string& token, Side& out) {
    if (token == "B" || token == "BUY" || token == "1") {
        out = Side::Buy;
        return true;
    }
    if (token == "S" || token == "SELL" || token == "2") {
        out = Side::Sell;
        return true;
    }
    return false;
}

}  // namespace

std::optional<Order> FeedParser::parse_line(const std::string& line) const {
    if (line.empty() || line[0] == '#') {
        return std::nullopt;
    }

    std::vector<std::string> fields;
    fields.reserve(7);
    std::istringstream iss(line);
    std::string token;
    while (std::getline(iss, token, ',')) {
        fields.push_back(token);
    }

    if (fields.size() != 7) {
        return std::nullopt;
    }

    Order order;
    if (!parse_event_type(fields[0], order.type)) {
        return std::nullopt;
    }
    if (!parse_side_token(fields[4], order.side)) {
        return std::nullopt;
    }

    try {
        order.order_id = std::stoull(fields[1]);
        order.timestamp_us = std::stoull(fields[2]);
        order.symbol = fields[3];
        order.price_ticks = std::stoll(fields[5]);
        order.quantity = std::stoll(fields[6]);
    } catch (const std::exception&) {
        return std::nullopt;
    }

    if (order.symbol.empty()) {
        return std::nullopt;
    }
    return order;
}

std::vector<Order> FeedParser::parse_batch(const std::vector<std::string>& lines) const {
    std::vector<Order> orders;
    orders.reserve(lines.size());
    for (const auto& line : lines) {
        auto parsed = parse_line(line);
        if (parsed.has_value()) {
            orders.push_back(std::move(*parsed));
        }
    }
    return orders;
}

std::vector<std::string> FeedParser::generate_synthetic_feed(
    std::size_t num_events,
    std::uint64_t seed
) const {
    static const std::array<const char*, 16> kSymbols = {
        "AAPL", "MSFT", "GOOG", "AMZN", "NVDA", "META", "TSLA", "NFLX",
        "AMD",  "INTC", "ORCL", "CRM",  "ADBE", "CSCO", "AVGO", "QCOM",
    };
    static const std::array<std::int64_t, 16> kBasePrices = {
        18250, 41500, 17400, 18600, 12800, 51200, 24500, 63800,
        16200,  3100, 14100, 29400, 53600,  5150, 17200, 19800,
    };

    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<std::size_t> sym_dist(0, kSymbols.size() - 1);
    std::uniform_int_distribution<int> action_dist(0, 99);
    std::uniform_int_distribution<int> side_dist(0, 1);
    std::normal_distribution<double> offset_dist(0.0, 6.0);
    std::uniform_int_distribution<std::int64_t> qty_dist(10, 500);
    std::uniform_int_distribution<std::uint64_t> dt_dist(5, 250);

    std::array<std::int64_t, 16> fair_prices = kBasePrices;
    std::vector<std::pair<std::uint64_t, std::size_t>> live_orders;
    live_orders.reserve(num_events);

    std::vector<std::string> lines;
    lines.reserve(num_events);

    std::uint64_t next_order_id = 100001;
    std::uint64_t ts_us = 1700000000000ULL;

    for (std::size_t i = 0; i < num_events; ++i) {
        ts_us += dt_dist(rng);
        int action = action_dist(rng);

        if (action < 12 && !live_orders.empty()) {
            std::uniform_int_distribution<std::size_t> pick(0, live_orders.size() - 1);
            std::size_t idx = pick(rng);
            auto [oid, sym_idx] = live_orders[idx];
            live_orders[idx] = live_orders.back();
            live_orders.pop_back();

            std::ostringstream oss;
            oss << "CANCEL," << oid << ',' << ts_us << ',' << kSymbols[sym_idx] << ",B,0,0";
            lines.push_back(oss.str());
            continue;
        }

        std::size_t sym_idx = sym_dist(rng);
        if ((i & 7U) == 0U) {
            std::int64_t step = static_cast<std::int64_t>(offset_dist(rng) * 0.25);
            fair_prices[sym_idx] = std::max<std::int64_t>(100, fair_prices[sym_idx] + step);
        }

        bool is_buy = (side_dist(rng) == 0);
        std::int64_t offset = static_cast<std::int64_t>(offset_dist(rng));
        std::int64_t price = std::max<std::int64_t>(
            100,
            fair_prices[sym_idx] + (is_buy ? -offset : offset)
        );
        std::int64_t qty = (qty_dist(rng) / 10) * 10;
        if (qty <= 0) {
            qty = 10;
        }

        std::uint64_t oid = next_order_id++;
        live_orders.emplace_back(oid, sym_idx);

        std::ostringstream oss;
        oss << "NEW," << oid << ',' << ts_us << ',' << kSymbols[sym_idx] << ','
            << (is_buy ? 'B' : 'S') << ',' << price << ',' << qty;
        lines.push_back(oss.str());
    }

    return lines;
}

}  // namespace ob
