#pragma once

#include <cstdint>
#include <filesystem>
#include <iosfwd>
#include <string>
#include <string_view>
#include <vector>

namespace engine {

enum class KvTier { Ram, Nvme, File };
enum class KvDtype { Q8_0, Q4_0 };
enum class Shape { HighRam, Standard };

// KV cost across the 10 QSA layers (DESIGN sections 2 and 5, measured).
inline constexpr std::uint64_t kKvBytesPerTokenQ8_0 = 10880;
inline constexpr std::uint64_t kKvBytesPerTokenQ4_0 = 5440;

inline constexpr std::uint64_t kib(std::uint64_t n) { return n * 1024ULL; }
inline constexpr std::uint64_t mib(std::uint64_t n) { return n * 1024ULL * 1024ULL; }
inline constexpr std::uint64_t gib(std::uint64_t n) { return n * 1024ULL * 1024ULL * 1024ULL; }

// T4 VRAM and the measured non-KV GPU footprint (weights + runtime + compute
// buffers, DESIGN sections 3.2 and 5).
inline constexpr std::uint64_t kVramTotalBytes = mib(15360);
inline constexpr std::uint64_t kWeightsRuntimeBytes = mib(11963);

// Pinned host-pool caps / defaults per shape (DESIGN section 5). The standard
// shape table is 0 / 4 / 6 GiB; 4 GiB is the default. High-RAM allows up to
// ~30 GiB (31,457,280 KiB), which is also its default.
inline constexpr std::uint64_t kStandardPinnedPoolDefaultBytes = gib(4);
inline constexpr std::uint64_t kStandardPinnedPoolMaxBytes = gib(6);
inline constexpr std::uint64_t kHighRamPinnedPoolDefaultBytes = gib(30);
inline constexpr std::uint64_t kHighRamPinnedPoolMaxBytes = gib(30);

inline constexpr std::uint64_t bytes_per_token(KvDtype dtype) {
    return dtype == KvDtype::Q8_0 ? kKvBytesPerTokenQ8_0 : kKvBytesPerTokenQ4_0;
}

std::string_view to_string(KvTier tier);
std::string_view to_string(KvDtype dtype);
std::string_view to_string(Shape shape);

struct EngineConfig {
    std::string model_path;
    std::string ngram_path;
    KvTier kv_tier = KvTier::Ram;
    KvDtype kv_dtype = KvDtype::Q8_0;
    std::uint64_t gpu_pool_tokens = 131072;
    // Coherent with the default HighRam shape; when a config file / argv does
    // not set host_pool_bytes explicitly, load_config re-derives it from the
    // final shape (see load_config docs in engine_config.cpp).
    std::uint64_t host_pool_bytes = kHighRamPinnedPoolDefaultBytes;
    std::uint64_t max_logical_ctx = 204800;  // 200K design target per stream
    std::uint32_t chunked_prefill_tokens = 1024;  // DESIGN 4.4: 512..2048
    Shape shape = Shape::HighRam;
    std::uint32_t idle_timeout_s = 240;  // DESIGN 4.9: 3-5 min
    bool mtp_enabled = false;            // DESIGN 4.8: opt-in initially
    std::uint32_t api_port = 8080;
};

// Returns human-readable problems; empty means valid. Hard caps enforced:
// budgets are hard caps for every dependent task (WORK_SPLIT contracts).
std::vector<std::string> validate_config(const EngineConfig& cfg);

// Parses "key=value" lines (# comments and blank lines ignored). Throws
// std::runtime_error on unknown keys / malformed values. Recognised keys are
// the EngineConfig field names, with enum values as in to_string(), booleans
// as true/false/1/0, and byte counts optionally suffixed KiB/MiB/GiB/KB/MB/GB.
void parse_config_stream(EngineConfig& cfg, std::istream& in);
// Like load_config: derives shape-default host pool and throws
// std::runtime_error on unknown/malformed values or an invalid config.
EngineConfig load_config_from_file(const std::filesystem::path& path);

// Loads file (if --config <path> present, applied first) then applies CLI
// overrides: --model --ngram --kv-tier --kv-dtype --gpu-pool-tokens
// --host-pool-bytes --max-logical-ctx --chunked-prefill-tokens --shape
// --idle-timeout-s --mtp / --no-mtp --api-port (all "--key value" or
// "--key=value"). Throws std::runtime_error on unknown flags, malformed
// values, or a config that validate_config rejects.
EngineConfig load_config(int argc, const char* const argv[]);

}  // namespace engine
