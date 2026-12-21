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
# later tasks — arch is sm70 (V100), set in cmake/sm70.cmake. On hosts
# without a toolkit (e.g. macOS dev machines)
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
        include(cmake/sm70.cmake)
        message(STATUS "engine: CUDA enabled, architectures=${CMAKE_CUDA_ARCHITECTURES} (sm70)")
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

# KV tier: block-store interface, pinned-RAM backend, staged gather kernel.
add_library(engine_kv STATIC
    src/kv/ram_backend.cpp
    src/kv/file_backend.cpp
    src/kv/block_manager.cpp
    src/kv/paged_kv_accessor.cpp
    src/kv/prefix_cache.cpp
    src/kv/nvme_backend.cpp)
add_library(engine::kv ALIAS engine_kv)
target_include_directories(engine_kv PUBLIC src)
target_link_libraries(engine_kv PUBLIC engine_config)
target_compile_options(engine_kv PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic>
    $<$<CXX_COMPILER_ID:MSVC>:/W4>)
if(CUDAToolkit_FOUND)
    target_sources(engine_kv PRIVATE src/kernels/staged_fetch.cu)
    target_compile_definitions(engine_kv PUBLIC ENGINE_HAS_CUDA=1)
    target_link_libraries(engine_kv PUBLIC CUDA::cudart)

    add_library(engine_kernels STATIC
        src/kernels/quant_gemv.cu
        src/kernels/quant_matmul.cu
        src/kernels/quant_gemm_moe.cu
        src/kernels/gdn_prefill.cu
        src/kernels/gdn_decode.cu
        src/kernels/indexer.cu
        src/kernels/sparse_attention_contiguous.cu
        src/kernels/sparse_attention_paged.cu
        src/kernels/mtp_head.cu
        src/executor/cuda_layer_ops.cu)
    add_library(engine::kernels ALIAS engine_kernels)
    target_include_directories(engine_kernels PUBLIC src)
    target_link_libraries(engine_kernels PUBLIC CUDA::cudart engine_gguf)
endif()

# GGUF parsing and model inventory.
add_library(engine_gguf STATIC
    src/gguf/gguf_reader.cpp
    src/gguf/gguf_loader.cpp)
add_library(engine::gguf ALIAS engine_gguf)
target_include_directories(engine_gguf PUBLIC src)
target_compile_options(engine_gguf PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic>
    $<$<CXX_COMPILER_ID:MSVC>:/W4>)

# Tokenizer and chat template.
add_library(engine_tokenizer STATIC
    src/tokenizer/tokenizer.cpp)
add_library(engine::tokenizer ALIAS engine_tokenizer)
target_include_directories(engine_tokenizer PUBLIC src)
target_link_libraries(engine_tokenizer PUBLIC engine_gguf)
target_compile_options(engine_tokenizer PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic>
    $<$<CXX_COMPILER_ID:MSVC>:/W4>)

# OpenAI-compatible HTTP API.
find_package(Threads REQUIRED)
add_library(engine_api STATIC
    src/api/json.cpp
    src/api/streaming.cpp
    src/api/openai_handlers.cpp
    src/api/server.cpp)
add_library(engine::api ALIAS engine_api)
target_include_directories(engine_api PUBLIC src)
target_link_libraries(engine_api PUBLIC engine_tokenizer httplib::httplib Threads::Threads)
target_compile_options(engine_api PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic>
    $<$<CXX_COMPILER_ID:MSVC>:/W4>)

# Next-step KV prefetcher.
add_library(engine_prefetcher STATIC
    src/prefetcher/prefetcher.cpp)
add_library(engine::prefetcher ALIAS engine_prefetcher)
target_include_directories(engine_prefetcher PUBLIC src)
target_link_libraries(engine_prefetcher PUBLIC engine_kv)
target_compile_options(engine_prefetcher PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic>
    $<$<CXX_COMPILER_ID:MSVC>:/W4>)

# Continuous-batching scheduler.
add_library(engine_scheduler STATIC
    src/scheduler/scheduler.cpp)
add_library(engine::scheduler ALIAS engine_scheduler)
target_include_directories(engine_scheduler PUBLIC src)
target_compile_options(engine_scheduler PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic>
    $<$<CXX_COMPILER_ID:MSVC>:/W4>)

# Executor: layer dispatch and contiguous KV accessor.
add_library(engine_executor STATIC
    src/executor/executor.cpp
    src/executor/layers.cpp
    src/executor/forward.cpp
    src/executor/mtp_verify.cpp
    src/executor/mtp_policy.cpp
    src/executor/cuda_layer_ops.cpp
    src/executor/debug_dump.cpp)
add_library(engine::executor ALIAS engine_executor)
target_include_directories(engine_executor PUBLIC src)
target_link_libraries(engine_executor PUBLIC engine_config engine_gguf)
target_compile_options(engine_executor PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic>
    $<$<CXX_COMPILER_ID:MSVC>:/W4>)

# Sparse n-gram table reader (mmap, hashed row lookup, readahead pretouch).
add_library(engine_ngram STATIC
    src/ngram/ngram_service.cpp)
add_library(engine::ngram ALIAS engine_ngram)
target_include_directories(engine_ngram PUBLIC src)
target_link_libraries(engine_ngram PUBLIC engine_gguf)
target_compile_options(engine_ngram PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic>
    $<$<CXX_COMPILER_ID:MSVC>:/W4>)

# GDN recurrent/conv state layout and per-sequence pool.
add_library(engine_state STATIC
    src/state/gdn_state_pool.cpp)
add_library(engine::state ALIAS engine_state)
target_include_directories(engine_state PUBLIC src)
target_compile_options(engine_state PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic>
    $<$<CXX_COMPILER_ID:MSVC>:/W4>)

# Engine wiring: object graph, step loop, API bridge.
add_library(engine_runtime STATIC
    src/engine/engine.cpp)
add_library(engine::runtime ALIAS engine_runtime)
target_include_directories(engine_runtime PUBLIC src)
target_link_libraries(engine_runtime PUBLIC
    engine_config
    engine_kv
    engine_gguf
    engine_tokenizer
    engine_ngram
    engine_state
    engine_scheduler
    engine_prefetcher
    engine_api)
if(CUDAToolkit_FOUND)
    target_link_libraries(engine_runtime PUBLIC engine_kernels engine_executor)
else()
    target_link_libraries(engine_runtime PUBLIC engine_executor)
endif()
target_compile_options(engine_runtime PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic>
    $<$<CXX_COMPILER_ID:MSVC>:/W4>)

add_executable(engine_main src/main.cpp)
target_link_libraries(engine_main PRIVATE engine_runtime)
set_target_properties(engine_main PROPERTIES OUTPUT_NAME engine)

# GGUF header dump used during model bring-up (no tensor data read).
add_executable(model_info tools/model_info/main.cpp)
target_link_libraries(model_info PRIVATE engine_gguf)

# CUDA model plan summary for a real GGUF snapshot.
add_executable(model_plan tools/model_plan/main.cpp)
target_link_libraries(model_plan PRIVATE engine_executor)

include(CTest)
if(BUILD_TESTING)
    add_executable(engine_config_test tests/config/test_engine_config.cpp)
    target_link_libraries(engine_config_test PRIVATE engine_config)
    add_test(NAME engine_config_test COMMAND engine_config_test)

    add_executable(ram_backend_test tests/kv/test_ram_backend.cpp)
    target_link_libraries(ram_backend_test PRIVATE engine_kv)
    add_test(NAME ram_backend_test COMMAND ram_backend_test)

    add_executable(file_backend_test tests/kv/test_file_backend.cpp)
    target_link_libraries(file_backend_test PRIVATE engine_kv)
    add_test(NAME file_backend_test COMMAND file_backend_test)

    add_executable(block_manager_test tests/kv/test_block_manager.cpp)
    target_link_libraries(block_manager_test PRIVATE engine_kv)
    add_test(NAME block_manager_test COMMAND block_manager_test)

    add_executable(paged_kv_accessor_test tests/kv/test_paged_kv_accessor.cpp)
    target_link_libraries(paged_kv_accessor_test PRIVATE engine_kv)
    add_test(NAME paged_kv_accessor_test COMMAND paged_kv_accessor_test)

    add_executable(kv_row_test tests/kv/test_kv_row.cpp)
    target_link_libraries(kv_row_test PRIVATE engine_kv engine_gguf)
    add_test(NAME kv_row_test COMMAND kv_row_test)

    add_executable(prefix_cache_test tests/kv/test_prefix_cache.cpp)
    target_link_libraries(prefix_cache_test PRIVATE engine_kv)
    add_test(NAME prefix_cache_test COMMAND prefix_cache_test)

    add_executable(nvme_backend_test tests/kv/test_nvme_backend.cpp)
    target_link_libraries(nvme_backend_test PRIVATE engine_kv)
    add_test(NAME nvme_backend_test COMMAND nvme_backend_test)

    add_executable(gguf_loader_test tests/gguf/test_gguf_loader.cpp)
    target_link_libraries(gguf_loader_test PRIVATE engine_gguf)
    add_test(NAME gguf_loader_test COMMAND gguf_loader_test)

    add_executable(tokenizer_test tests/tokenizer/test_tokenizer.cpp)
    target_link_libraries(tokenizer_test PRIVATE engine_tokenizer)
    add_test(NAME tokenizer_test COMMAND tokenizer_test)

    add_executable(ngram_service_test tests/ngram/test_ngram_service.cpp)
    target_link_libraries(ngram_service_test PRIVATE engine_ngram)
    add_test(NAME ngram_service_test COMMAND ngram_service_test)

    add_executable(gdn_state_pool_test tests/state/test_gdn_state_pool.cpp)
    target_link_libraries(gdn_state_pool_test PRIVATE engine_state)
    add_test(NAME gdn_state_pool_test COMMAND gdn_state_pool_test)

    add_executable(block_table_invariant_fuzz tests/fuzz/block_table_invariant_fuzz.cpp)
    target_include_directories(block_table_invariant_fuzz PRIVATE src)
    add_test(NAME block_table_invariant_fuzz COMMAND block_table_invariant_fuzz)

    if(CUDAToolkit_FOUND)
        add_executable(staged_fetch_test tests/kv/test_staged_fetch.cu)
        target_link_libraries(staged_fetch_test PRIVATE engine_kv CUDA::cudart)
        add_test(NAME staged_fetch_test COMMAND staged_fetch_test)
        set_tests_properties(staged_fetch_test PROPERTIES LABELS gpu)

        add_executable(kv_quant_test tests/kv/test_kv_quant.cu)
        target_link_libraries(kv_quant_test PRIVATE engine_kv engine_gguf CUDA::cudart)
        add_test(NAME kv_quant_test COMMAND kv_quant_test)
        set_tests_properties(kv_quant_test PROPERTIES LABELS gpu)

        add_executable(quant_matmul_test tests/kernels/test_quant_matmul.cu)
        target_link_libraries(quant_matmul_test PRIVATE engine_kernels CUDA::cudart)
        add_test(NAME quant_matmul_test COMMAND quant_matmul_test)
        set_tests_properties(quant_matmul_test PROPERTIES LABELS gpu)

        add_executable(sparse_attention_paged_device_test
            tests/kernels/test_sparse_attention_paged_device.cu)
        target_link_libraries(sparse_attention_paged_device_test
            PRIVATE engine_kernels engine_kv CUDA::cudart)
        add_test(NAME sparse_attention_paged_device_test
            COMMAND sparse_attention_paged_device_test)
        set_tests_properties(sparse_attention_paged_device_test
            PROPERTIES LABELS gpu)
    endif()

    add_executable(quant_types_test tests/kernels/test_quant_types.cpp)
    target_link_libraries(quant_types_test PRIVATE engine_gguf)
    add_test(NAME quant_types_test COMMAND quant_types_test)

    add_executable(gdn_ops_test tests/kernels/test_gdn_ops.cpp)
    target_link_libraries(gdn_ops_test PRIVATE engine_state)
    add_test(NAME gdn_ops_test COMMAND gdn_ops_test)

    add_executable(sparse_attention_test tests/kernels/test_sparse_attention.cpp)
    target_include_directories(sparse_attention_test PRIVATE src)
    add_test(NAME sparse_attention_test COMMAND sparse_attention_test)

    add_executable(sparse_attention_paged_test tests/kernels/test_sparse_attention_paged.cpp)
    target_include_directories(sparse_attention_paged_test PRIVATE src)
    add_test(NAME sparse_attention_paged_test COMMAND sparse_attention_paged_test)

    add_executable(executor_test tests/executor/test_executor.cpp)
    target_link_libraries(executor_test PRIVATE engine_executor)
    add_test(NAME executor_test COMMAND executor_test)

    add_executable(mtp_head_test tests/executor/test_mtp_head.cpp)
    target_link_libraries(mtp_head_test PRIVATE engine_executor)
    add_test(NAME mtp_head_test COMMAND mtp_head_test)

    add_executable(mtp_policy_test tests/executor/test_mtp_policy.cpp)
    target_link_libraries(mtp_policy_test PRIVATE engine_executor)
    add_test(NAME mtp_policy_test COMMAND mtp_policy_test)

    add_executable(cuda_layer_plan_test tests/executor/test_cuda_layer_plan.cpp)
    target_link_libraries(cuda_layer_plan_test PRIVATE engine_executor)
    add_test(NAME cuda_layer_plan_test COMMAND cuda_layer_plan_test)

    add_executable(scheduler_test tests/scheduler/test_scheduler.cpp)
    target_link_libraries(scheduler_test PRIVATE engine_scheduler)
    add_test(NAME scheduler_test COMMAND scheduler_test)

    add_executable(prefetcher_test tests/prefetcher/test_prefetcher.cpp)
    target_link_libraries(prefetcher_test PRIVATE engine_prefetcher)
    add_test(NAME prefetcher_test COMMAND prefetcher_test)

    add_executable(openai_handlers_test tests/api/test_openai_handlers.cpp)
    target_link_libraries(openai_handlers_test PRIVATE engine_api)
    add_test(NAME openai_handlers_test COMMAND openai_handlers_test)

    add_executable(api_server_test tests/api/test_api_server.cpp)
    target_link_libraries(api_server_test PRIVATE engine_api)
    add_test(NAME api_server_test COMMAND api_server_test)

    add_executable(engine_test tests/engine/test_engine.cpp)
    target_link_libraries(engine_test PRIVATE engine_runtime)
    add_test(NAME engine_test COMMAND engine_test)
endif()
