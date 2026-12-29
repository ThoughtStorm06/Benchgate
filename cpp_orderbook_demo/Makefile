CXX      := g++
CXXFLAGS := -std=c++17 -O2 -Wall -Wextra -Iinclude
PROF_FLAGS := -std=c++17 -O2 -g -pg -Wall -Wextra -Iinclude
ASAN_FLAGS := -std=c++17 -O1 -g -Wall -Wextra -fsanitize=address,undefined -fno-omit-frame-pointer -Iinclude

BUILD_DIR := build
TARGET    := $(BUILD_DIR)/orderbook_bench
PROF_TGT  := $(BUILD_DIR)/orderbook_bench_prof
ASAN_TGT  := $(BUILD_DIR)/orderbook_bench_asan

SRCS := src/feed_parser.cpp src/order_book.cpp src/analytics.cpp src/main.cpp
HDRS := include/types.hpp include/feed_parser.hpp include/order_book.hpp include/analytics.hpp

.PHONY: all profile sanitize run clean

all: $(TARGET)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(TARGET): $(SRCS) $(HDRS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(SRCS) -o $(TARGET)

profile: $(SRCS) $(HDRS) | $(BUILD_DIR)
	$(CXX) $(PROF_FLAGS) $(SRCS) -o $(PROF_TGT)

sanitize: $(SRCS) $(HDRS) | $(BUILD_DIR)
	$(CXX) $(ASAN_FLAGS) $(SRCS) -o $(ASAN_TGT)

run: $(TARGET)
	./$(TARGET)

clean:
	rm -rf $(BUILD_DIR) gmon.out
