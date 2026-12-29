cmake_minimum_required(VERSION 3.16)
project(cpp_orderbook_demo LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

add_library(orderbook_lib STATIC
    src/feed_parser.cpp
    src/order_book.cpp
    src/analytics.cpp
)
target_include_directories(orderbook_lib PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_compile_options(orderbook_lib PRIVATE -Wall -Wextra)

add_executable(orderbook_bench
    src/main.cpp
)
target_link_libraries(orderbook_bench PRIVATE orderbook_lib)
target_compile_options(orderbook_bench PRIVATE -Wall -Wextra)
