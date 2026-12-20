cmake_minimum_required(VERSION 3.20)

# Emit build/compile_commands.json so clangd (and other LSPs) see the real
# C++20 standard and include paths (-Isrc) instead of guessing C-mode flags.
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# HTTP library decision (Task 1, for Task 22): cpp-httplib, vendored.
# Rationale: single-header, header-only integration (no ABI/link surface
# beyond std::thread), built-in chunked/SSE streaming needed by the
# OpenAI-compatible handlers, no mandatory TLS dependency (OpenSSL stays
# optional), and a small auditable surface compared with Drogon/Boost.Beast.
# Vendored at third_party/cpp-httplib/ (httplib.h + LICENSE, version 0.18.5,
# upstream https://github.com/yhirose/cpp-httplib, MIT) and exposed as the
# httplib::httplib INTERFACE target below; Task 22 links it and must not
# re-litigate this choice without amending Task 1.
#
# CUDA is enabled opportunistically: on the target (dedicated V100 server,
# Linux+CUDA toolkit) the build is C++20+CUDA for every .cu target added by
# later tasks — arch is sm70 (V100); cmake/sm75.cmake is retargeted in the
# V100 code follow-up. On hosts without a toolkit (e.g. macOS dev machines)
# the CPU-only config library and its tests still build; pass
# -DENGINE_REQUIRE_CUDA=ON to make a missing toolkit a hard error
# (recommended for production/CI GPU builds).

option(ENGINE_ENABLE_CUDA "Enable CUDA language/targets when a toolkit is present" ON)
option(ENGINE_REQUIRE_CUDA "Fail configuration if no CUDA toolkit is found" OFF)

project(engine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(ENGINE_ENABLE_CUDA)
    find_package(CUDAToolkit QUIET)
    if(CUDAToolkit_FOUND)
        enable_language(CUDA)
        set(CMAKE_CUDA_STANDARD 20)
        set(CMAKE_CUDA_STANDARD_REQUIRED ON)
        include(cmake/sm75.cmake)
        message(STATUS "engine: CUDA enabled, architectures=${CMAKE_CUDA_ARCHITECTURES} (sm75)")
    elseif(ENGINE_REQUIRE_CUDA)
        message(FATAL_ERROR "engine: ENGINE_REQUIRE_CUDA=ON but no CUDA toolkit found")
    else()
        message(STATUS "engine: no CUDA toolkit found; building CPU-only config library "
                       "(pass -DENGINE_REQUIRE_CUDA=ON on the V100 server)")
    endif()
endif()

# Task 1: build scaffold, EngineConfig/load_config, MemoryBudget/compute_budget.
add_library(engine_config STATIC
    src/config/engine_config.cpp
    src/config/memory_budget.cpp)
add_library(engine::config ALIAS engine_config)
target_include_directories(engine_config PUBLIC src)
target_compile_options(engine_config PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic>
    $<$<CXX_COMPILER_ID:MSVC>:/W4>)

# Vendored cpp-httplib (see decision note at top). Header-only INTERFACE
# target; consumers (Task 22) link httplib::httplib and #include <httplib.h>.
add_library(httplib INTERFACE)
add_library(httplib::httplib ALIAS httplib)
target_include_directories(httplib INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/third_party/cpp-httplib)
target_compile_features(httplib INTERFACE cxx_std_20)

include(CTest)
if(BUILD_TESTING)
    add_executable(engine_config_test tests/config/test_engine_config.cpp)
    target_link_libraries(engine_config_test PRIVATE engine_config)
    add_test(NAME engine_config_test COMMAND engine_config_test)
endif()
