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

// KV cost per token across the 10 QSA layers of this engine's packed rows:
// 36 whole 32-element blocks per row (k, v and the indexer key), 1,224 B for
// q8_0 and 648 B for q4_0, plus the per-block tail padding to the 4 KiB
// transport unit (64 rows per block: 56 B q8_0 / 56 B q4_0 per row). That is
// 1,280 / 704 B per row, 12,800 / 7,040 B per token across the 10 layers.
// (llama.cpp's K+V layout is 10,880 / 5,440 B and under-estimates capacity.)
inline constexpr std::uint64_t kKvBytesPerTokenQ8_0 = 12800;
inline constexpr std::uint64_t kKvBytesPerTokenQ4_0 = 7040;

inline constexpr std::uint64_t kib(std::uint64_t n) { return n * 1024ULL; }
inline constexpr std::uint64_t mib(std::uint64_t n) { return n * 1024ULL * 1024ULL; }
inline constexpr std::uint64_t gib(std::uint64_t n) { return n * 1024ULL * 1024ULL * 1024ULL; }

// Target hardware profile: one V100 (16 GiB VRAM) with a measured non-KV GPU
// footprint for weights, runtime and compute buffers.
inline constexpr std::uint64_t kVramTotalBytes = mib(16384);
inline constexpr std::uint64_t kWeightsRuntimeBytes = mib(11963);

// Pinned host-pool sizing against the shared 43 GiB host RAM: a conservative
// default that leaves room for co-tenant workloads and the file-backed n-gram
// cache, and a hard ceiling to raise toward only after measuring real
// co-tenant pressure.
inline constexpr std::uint64_t kPinnedPoolDefaultBytes = gib(20);
inline constexpr std::uint64_t kPinnedPoolMaxBytes = gib(25);

inline constexpr std::uint64_t bytes_per_token(KvDtype dtype) {
    return dtype == KvDtype::Q8_0 ? kKvBytesPerTokenQ8_0 : kKvBytesPerTokenQ4_0;
}

std::string_view to_string(KvTier tier);
std::string_view to_string(KvDtype dtype);

struct EngineConfig {
    std::string model_path;
    std::string ngram_path;
    KvTier kv_tier = KvTier::Ram;
    KvDtype kv_dtype = KvDtype::Q8_0;
    std::uint64_t gpu_pool_tokens = 131072;
    std::uint64_t host_pool_bytes = kPinnedPoolDefaultBytes;
    std::uint64_t max_logical_ctx = 204800;  // 200K design target per stream
    std::uint32_t chunked_prefill_tokens = 1024;  // scheduler token budget
    bool mtp_enabled = false;                     // opt-in initially
    // MTP concurrency policy: the draft-verify path is only a win at low
    // stream counts and while drafts keep being accepted.
    std::uint32_t mtp_max_running_seqs = 1;
    float mtp_min_acceptance = 0.3f;
    std::uint32_t api_port = 8080;  // 0 = bind any free port
};

// Returns human-readable problems; empty means valid. Budgets are hard caps
// for every dependent task.
std::vector<std::string> validate_config(const EngineConfig& cfg);

// Parses "key=value" lines (# comments and blank lines ignored). Throws
// std::runtime_error on unknown keys / malformed values. Recognised keys are
// the EngineConfig field names, with enum values as in to_string(), booleans
// as true/false/1/0, and byte counts optionally suffixed KiB/MiB/GiB/KB/MB/GB.
void parse_config_stream(EngineConfig& cfg, std::istream& in);
// Like load_config: throws std::runtime_error on unknown/malformed values or
// an invalid config.
EngineConfig load_config_from_file(const std::filesystem::path& path);

// Loads file (if --config <path> present, applied first) then applies CLI
// overrides: --model --ngram --kv-tier --kv-dtype --gpu-pool-tokens
// --host-pool-bytes --max-logical-ctx --chunked-prefill-tokens --mtp / --no-mtp
// --mtp-max-running-seqs --mtp-min-acceptance --api-port (all "--key value" or
// "--key=value"). Throws std::runtime_error
// on unknown flags, malformed values, or a config that validate_config
// rejects.
EngineConfig load_config(int argc, const char* const argv[]);

}  // namespace engine
