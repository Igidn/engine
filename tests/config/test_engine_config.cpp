#include <filesystem>
#include <fstream>
#include <limits>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "config/engine_config.h"
#include "config/memory_budget.h"

namespace {

int failures = 0;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << ": " #cond \
                      << "\n";                                                 \
            ++failures;                                                        \
        }                                                                      \
    } while (0)

#define CHECK_THROWS(expr)                                                     \
    do {                                                                       \
        bool threw = false;                                                    \
        try {                                                                  \
            expr;                                                              \
        } catch (const std::runtime_error&) {                                  \
            threw = true;                                                      \
        }                                                                      \
        if (!threw) {                                                          \
            std::cerr << "FAIL " << __FILE__ << ":" << __LINE__                \
                      << ": expected throw: " #expr "\n";                      \
            ++failures;                                                        \
        }                                                                      \
    } while (0)

engine::EngineConfig load(std::vector<const char*> args) {
    std::vector<const char*> argv{"engine"};
    argv.insert(argv.end(), args.begin(), args.end());
    return engine::load_config(static_cast<int>(argv.size()), argv.data());
}

void test_defaults_reproduce_design_section5() {
    const engine::EngineConfig cfg;
    CHECK(cfg.shape == engine::Shape::HighRam);
    CHECK(cfg.kv_tier == engine::KvTier::Ram);
    CHECK(cfg.kv_dtype == engine::KvDtype::Q8_0);
    CHECK(cfg.gpu_pool_tokens == 131072);
    CHECK(cfg.host_pool_bytes == engine::gib(30));
    CHECK(cfg.max_logical_ctx == 204800);
    CHECK(cfg.chunked_prefill_tokens == 1024);
    CHECK(cfg.idle_timeout_s == 240);
    CHECK(!cfg.mtp_enabled);
    CHECK(cfg.api_port == 8080);
    CHECK(engine::validate_config(cfg).empty());

    const engine::MemoryBudget budget = engine::compute_budget(cfg);
    // 131,072 tokens * 10,880 B/token (q8_0, 10 QSA layers, DESIGN 2/5).
    CHECK(budget.bytes_per_token == 10880);
    CHECK(budget.gpu_kv_bytes == 10880ULL * 131072ULL);
    CHECK(budget.gpu_kv_bytes == 1426063360ULL);
    // ~1.36 GiB example budget, alongside ~11.9 GiB weights+runtime, inside
    // the 15,360 MiB VRAM of a T4.
    CHECK(engine::kVramTotalBytes == engine::mib(15360));
    CHECK(engine::kWeightsRuntimeBytes == engine::mib(11963));
    CHECK(engine::kWeightsRuntimeBytes + budget.gpu_kv_bytes < engine::kVramTotalBytes);
    CHECK(budget.reserve == engine::mib(2037));
    CHECK(engine::kWeightsRuntimeBytes + budget.gpu_kv_bytes + budget.reserve ==
          engine::kVramTotalBytes);
    CHECK(budget.gdn_state_bytes == 0);  // exact bytes land with Task 9
    CHECK(budget.host_kv_tokens == engine::gib(30) / 10880);
    CHECK(budget.total_logical_tokens == 131072 + budget.host_kv_tokens);
    CHECK(cfg.max_logical_ctx <= budget.total_logical_tokens);
}

void test_shapes_and_dtypes() {
    {  // Standard shape default host pool: 4 GiB line of the DESIGN 5 table.
        const auto cfg = load({"--shape", "standard"});
        CHECK(cfg.host_pool_bytes == engine::gib(4));
        const auto budget = engine::compute_budget(cfg);
        CHECK(budget.host_kv_tokens == engine::gib(4) / 10880);
    }
    {  // Explicit host pool wins over shape derivation, either order.
        const auto cfg = load({"--shape", "standard", "--host-pool-bytes", "6GiB"});
        CHECK(cfg.host_pool_bytes == engine::gib(6));
        const auto cfg2 = load({"--host-pool-bytes", "0", "--shape", "standard",
                                "--max-logical-ctx", "131072"});
        CHECK(cfg2.host_pool_bytes == 0);
    }
    {  // q4_0 halves KV cost.
        const auto cfg = load({"--kv-dtype=q4_0", "--shape", "standard"});
        const auto budget = engine::compute_budget(cfg);
        CHECK(budget.bytes_per_token == 5440);
        CHECK(budget.gpu_kv_bytes == 5440ULL * 131072ULL);
        CHECK(budget.host_kv_tokens == engine::gib(4) / 5440);
    }
    {  // GDN charge path reserved for Task 9.
        const auto budget = engine::compute_budget(engine::EngineConfig{}, 1000, 4);
        CHECK(budget.gdn_state_bytes == 4000);
        CHECK(budget.reserve == engine::mib(2037) - 4000);
    }
}

void test_cli_flags_and_errors() {
    const auto cfg = load({"--model", "/m.gguf", "--ngram=/n.gguf", "--kv-tier", "file",
                           "--api-port=9999", "--mtp", "--idle-timeout-s", "300",
                           "--chunked-prefill-tokens", "512"});
    CHECK(cfg.model_path == "/m.gguf");
    CHECK(cfg.ngram_path == "/n.gguf");
    CHECK(cfg.kv_tier == engine::KvTier::File);
    CHECK(cfg.api_port == 9999);
    CHECK(cfg.mtp_enabled);
    CHECK(cfg.idle_timeout_s == 300);
    CHECK(cfg.chunked_prefill_tokens == 512);

    CHECK(load({"--mtp", "--no-mtp"}).mtp_enabled == false);
    CHECK_THROWS(load({"--nope"}));
    CHECK_THROWS(load({"--model"}));
    CHECK_THROWS(load({"positional"}));
    CHECK_THROWS(load({"--kv-tier", "tape"}));
    CHECK_THROWS(load({"--kv-dtype", "fp8"}));
    CHECK_THROWS(load({"--shape", "huge"}));
    CHECK_THROWS(load({"--api-port", "70000"}));
    CHECK_THROWS(load({"--api-port", "0"}));
    CHECK_THROWS(load({"--chunked-prefill-tokens", "256"}));   // below DESIGN 4.4 range
    CHECK_THROWS(load({"--chunked-prefill-tokens", "4096"}));  // above DESIGN 4.4 range
    CHECK_THROWS(load({"--shape", "standard", "--host-pool-bytes", "7GiB"}));
    CHECK_THROWS(load({"--host-pool-bytes", "31GiB"}));  // above High-RAM cap
    CHECK_THROWS(load({"--max-logical-ctx", "999999999"}));
    CHECK_THROWS(load({"--gpu-pool-tokens", "100000000"}));  // cannot fit VRAM
    CHECK_THROWS(load({"--gpu-pool-tokens", "0"}));
}

void test_config_file() {
    {  // Stream parsing: comments, blank lines, suffixes, booleans.
        engine::EngineConfig cfg;
        std::istringstream in(
            "# comment\n\nmodel_path=/x.gguf\nkv_dtype=q4_0\nshape=standard\n"
            "host_pool_bytes=4GiB\nmtp_enabled=true\napi_port=1234\n");
        engine::parse_config_stream(cfg, in);
        CHECK(cfg.model_path == "/x.gguf");
        CHECK(cfg.kv_dtype == engine::KvDtype::Q4_0);
        CHECK(cfg.shape == engine::Shape::Standard);
        CHECK(cfg.host_pool_bytes == engine::gib(4));
        CHECK(cfg.mtp_enabled);
        CHECK(cfg.api_port == 1234);
        CHECK_THROWS(
            { std::istringstream bad("bogus=1\n"); engine::parse_config_stream(cfg, bad); });
        CHECK_THROWS(
            { std::istringstream bad("no-equals-here\n"); engine::parse_config_stream(cfg, bad); });
    }

    const auto path = std::filesystem::temp_directory_path() / "engine_task1_test.cfg";
    {
        std::ofstream out(path);
        out << "shape=standard\nkv_dtype=q4_0\napi_port=2000\n";
    }
    {  // File supplies shape/dtype/port; CLI overrides port only.
        const auto cfg = load({"--config", path.string().c_str(), "--api-port", "3000"});
        CHECK(cfg.shape == engine::Shape::Standard);
        CHECK(cfg.kv_dtype == engine::KvDtype::Q4_0);
        CHECK(cfg.api_port == 3000);
        CHECK(cfg.host_pool_bytes == engine::gib(4));  // standard default from file shape
    }
    {  // load_config_from_file alone applies the same derivation.
        const auto cfg = engine::load_config_from_file(path);
        CHECK(cfg.api_port == 2000);
        CHECK(cfg.host_pool_bytes == engine::gib(4));
    }
    std::filesystem::remove(path);
    CHECK_THROWS(load({"--config", "/nonexistent/engine.cfg"}));
}

void test_overflow_and_file_validation() {
    // Overflow must saturate and fail validation, never wrap to a fitting size.
    {
        engine::EngineConfig cfg;
        cfg.gpu_pool_tokens = (1ULL << 60);  // * 10880 would wrap to 0 unchecked
        const auto budget = engine::compute_budget(cfg);
        CHECK(budget.gpu_kv_bytes == std::numeric_limits<std::uint64_t>::max());
        CHECK(budget.reserve == 0);
        CHECK(!engine::validate_config(cfg).empty());
        CHECK_THROWS(load({"--gpu-pool-tokens", "1152921504606846976"}));
    }
    CHECK_THROWS(load({"--host-pool-bytes", "18446744073709551615GiB"}));
    {  // GDN product saturates too.
        const auto budget = engine::compute_budget(engine::EngineConfig{},
                                                   std::numeric_limits<std::uint64_t>::max(), 2);
        CHECK(budget.gdn_state_bytes == std::numeric_limits<std::uint64_t>::max());
        CHECK(budget.reserve == 0);
    }
    // load_config_from_file enforces the same hard caps as load_config.
    const auto bad = std::filesystem::temp_directory_path() / "engine_task1_bad.cfg";
    {
        std::ofstream out(bad);
        out << "shape=standard\nhost_pool_bytes=30GiB\nchunked_prefill_tokens=8\n"
               "api_port=70000\ngpu_pool_tokens=100000000\n";
    }
    CHECK_THROWS(engine::load_config_from_file(bad));
    std::filesystem::remove(bad);
    // "--key=" is an empty value, not a missing one: it must not consume the
    // next argv token.
    {
        const auto cfg = load({"--model=", "--shape", "standard"});
        CHECK(cfg.model_path.empty());
        CHECK(cfg.shape == engine::Shape::Standard);
    }
    CHECK_THROWS(load({"--api-port=", "--shape", "standard"}));
    CHECK_THROWS(load({"--config="}));
}

}  // namespace

int main() {
    test_defaults_reproduce_design_section5();
    test_shapes_and_dtypes();
    test_cli_flags_and_errors();
    test_config_file();
    test_overflow_and_file_validation();
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "all engine_config checks passed\n";
    return 0;
}
