#include "config/engine_config.h"

#include <charconv>
#include <fstream>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <system_error>

#include "config/memory_budget.h"

namespace engine {
namespace {

[[noreturn]] void fail(const std::string& msg) { throw std::runtime_error(msg); }

std::uint64_t parse_u64(std::string_view text, std::string_view what) {
    if (text.empty()) fail(std::string("empty value for ") + std::string(what));
    std::uint64_t value = 0;
    const auto* first = text.data();
    const auto* last = text.data() + text.size();
    const auto result = std::from_chars(first, last, value);
    if (result.ec != std::errc{} || result.ptr != last) {
        fail(std::string("invalid unsigned integer for ") + std::string(what) + ": '" +
             std::string(text) + "'");
    }
    return value;
}

std::uint32_t parse_u32(std::string_view text, std::string_view what) {
    const std::uint64_t value = parse_u64(text, what);
    if (value > 0xffffffffULL) fail(std::string("value out of range for ") + std::string(what));
    return static_cast<std::uint32_t>(value);
}

// Byte counts may carry a KiB/MiB/GiB/KB/MB/GB suffix (binary units; the
// bare "KB"/"MB"/"GB" spellings are treated as binary for config sanity).
std::uint64_t parse_bytes(std::string_view text, std::string_view what) {
    std::uint64_t multiplier = 1;
    auto strip_suffix = [&](std::string_view suffix, std::uint64_t mult) {
        if (text.size() > suffix.size() &&
            text.substr(text.size() - suffix.size()) == suffix) {
            text.remove_suffix(suffix.size());
            multiplier = mult;
            return true;
        }
        return false;
    };
    // Longest suffixes first.
    if (!strip_suffix("KiB", kib(1)) && !strip_suffix("MiB", mib(1)) &&
        !strip_suffix("GiB", gib(1)) && !strip_suffix("KB", kib(1)) &&
        !strip_suffix("MB", mib(1)) && !strip_suffix("GB", gib(1))) {
        // bare bytes
    }
    const std::uint64_t value = parse_u64(text, what);
    if (multiplier != 0 && value > std::numeric_limits<std::uint64_t>::max() / multiplier)
        fail(std::string("byte value out of range for ") + std::string(what) + ": '" +
             std::string(text) + "'");
    return value * multiplier;
}

bool parse_bool(std::string_view text, std::string_view what) {
    if (text == "true" || text == "1") return true;
    if (text == "false" || text == "0") return false;
    fail(std::string("invalid boolean for ") + std::string(what) + ": '" + std::string(text) +
         "' (expected true/false)");
}

KvTier parse_kv_tier(std::string_view text) {
    if (text == "ram") return KvTier::Ram;
    if (text == "nvme") return KvTier::Nvme;
    if (text == "file") return KvTier::File;
    fail(std::string("invalid kv_tier '") + std::string(text) + "' (expected ram|nvme|file)");
}

KvDtype parse_kv_dtype(std::string_view text) {
    if (text == "q8_0") return KvDtype::Q8_0;
    if (text == "q4_0") return KvDtype::Q4_0;
    fail(std::string("invalid kv_dtype '") + std::string(text) + "' (expected q8_0|q4_0)");
}

Shape parse_shape(std::string_view text) {
    if (text == "high_ram" || text == "HighRam") return Shape::HighRam;
    if (text == "standard" || text == "Standard") return Shape::Standard;
    fail(std::string("invalid shape '") + std::string(text) + "' (expected high_ram|standard)");
}

void trim(std::string& s) {
    const auto first = s.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) {
        s.clear();
        return;
    }
    const auto last = s.find_last_not_of(" \t\r\n");
    s = s.substr(first, last - first + 1);
}

// Applies one key=value assignment. Returns true iff the key was recognised.
bool apply_kv(EngineConfig& cfg, std::string_view key, std::string_view value) {
    if (key == "model_path") cfg.model_path = std::string(value);
    else if (key == "ngram_path") cfg.ngram_path = std::string(value);
    else if (key == "kv_tier") cfg.kv_tier = parse_kv_tier(value);
    else if (key == "kv_dtype") cfg.kv_dtype = parse_kv_dtype(value);
    else if (key == "gpu_pool_tokens") cfg.gpu_pool_tokens = parse_u64(value, key);
    else if (key == "host_pool_bytes") cfg.host_pool_bytes = parse_bytes(value, key);
    else if (key == "max_logical_ctx") cfg.max_logical_ctx = parse_u64(value, key);
    else if (key == "chunked_prefill_tokens")
        cfg.chunked_prefill_tokens = parse_u32(value, key);
    else if (key == "shape") cfg.shape = parse_shape(value);
    else if (key == "idle_timeout_s") cfg.idle_timeout_s = parse_u32(value, key);
    else if (key == "mtp_enabled") cfg.mtp_enabled = parse_bool(value, key);
    else if (key == "api_port") cfg.api_port = parse_u32(value, key);
    else return false;
    return true;
}

void parse_config_stream_impl(EngineConfig& cfg, std::istream& in, bool& host_explicit) {
    std::string line;
    std::uint64_t lineno = 0;
    while (std::getline(in, line)) {
        ++lineno;
        trim(line);
        if (line.empty() || line.front() == '#') continue;
        const auto eq = line.find('=');
        if (eq == std::string::npos)
            fail("config line " + std::to_string(lineno) + ": expected key=value");
        std::string key = line.substr(0, eq);
        std::string value = line.substr(eq + 1);
        trim(key);
        trim(value);
        if (!apply_kv(cfg, key, value))
            fail("config line " + std::to_string(lineno) + ": unknown key '" + key + "'");
        if (key == "host_pool_bytes") host_explicit = true;
    }
}

std::uint64_t shape_default_host_pool(Shape shape) {
    return shape == Shape::HighRam ? kHighRamPinnedPoolDefaultBytes
                                   : kStandardPinnedPoolDefaultBytes;
}

// Every public load path (argv and file) must enforce the same hard caps.
void throw_if_invalid(const EngineConfig& cfg) {
    if (const auto errors = validate_config(cfg); !errors.empty()) {
        std::string msg = "invalid engine config:";
        for (const auto& e : errors) msg += "\n  - " + e;
        fail(msg);
    }
}

}  // namespace

std::string_view to_string(KvTier tier) {
    switch (tier) {
        case KvTier::Ram: return "ram";
        case KvTier::Nvme: return "nvme";
        case KvTier::File: return "file";
    }
    return "unknown";
}

std::string_view to_string(KvDtype dtype) {
    switch (dtype) {
        case KvDtype::Q8_0: return "q8_0";
        case KvDtype::Q4_0: return "q4_0";
    }
    return "unknown";
}

std::string_view to_string(Shape shape) {
    switch (shape) {
        case Shape::HighRam: return "high_ram";
        case Shape::Standard: return "standard";
    }
    return "unknown";
}

std::vector<std::string> validate_config(const EngineConfig& cfg) {
    std::vector<std::string> errors;
    if (cfg.api_port == 0 || cfg.api_port > 65535)
        errors.push_back("api_port must be in 1..65535");
    if (cfg.chunked_prefill_tokens < 512 || cfg.chunked_prefill_tokens > 2048)
        errors.push_back("chunked_prefill_tokens must be in 512..2048 (DESIGN 4.4)");
    if (cfg.gpu_pool_tokens == 0) errors.push_back("gpu_pool_tokens must be > 0");

    const std::uint64_t host_max = cfg.shape == Shape::HighRam
                                       ? kHighRamPinnedPoolMaxBytes
                                       : kStandardPinnedPoolMaxBytes;
    if (cfg.host_pool_bytes > host_max) {
        errors.push_back(std::string("host_pool_bytes exceeds the ") +
                         std::string(to_string(cfg.shape)) +
                         " pinned-pool cap of " + std::to_string(host_max) + " bytes");
    }

    const MemoryBudget budget = compute_budget(cfg);
    // Subtraction form (kWeightsRuntimeBytes < kVramTotalBytes): the additive
    // form would wrap when gpu_kv_bytes saturates at UINT64_MAX on overflow.
    if (budget.gpu_kv_bytes >= kVramTotalBytes - kWeightsRuntimeBytes)
        errors.push_back("gpu_pool_tokens does not fit in VRAM alongside weights+runtime");
    if (cfg.max_logical_ctx > budget.total_logical_tokens)
        errors.push_back("max_logical_ctx exceeds total logical capacity "
                         "(gpu_pool_tokens + host_kv_tokens)");

    return errors;
}

void parse_config_stream(EngineConfig& cfg, std::istream& in) {
    bool ignored = false;
    parse_config_stream_impl(cfg, in, ignored);
}

EngineConfig load_config_from_file(const std::filesystem::path& path) {
    std::ifstream in(path);
    if (!in) fail("cannot open config file: " + path.string());
    EngineConfig cfg;
    bool host_explicit = false;
    parse_config_stream_impl(cfg, in, host_explicit);
    if (!host_explicit) cfg.host_pool_bytes = shape_default_host_pool(cfg.shape);
    throw_if_invalid(cfg);
    return cfg;
}

EngineConfig load_config(int argc, const char* const argv[]) {
    EngineConfig cfg;
    bool host_explicit = false;

    struct Flag {
        std::string_view token;
        std::string_view key;
    };
    const Flag flags[] = {
        {"model", "model_path"},   {"ngram", "ngram_path"},
        {"kv-tier", "kv_tier"},    {"kv-dtype", "kv_dtype"},
        {"gpu-pool-tokens", "gpu_pool_tokens"},
        {"host-pool-bytes", "host_pool_bytes"},
        {"max-logical-ctx", "max_logical_ctx"},
        {"chunked-prefill-tokens", "chunked_prefill_tokens"},
        {"shape", "shape"},
        {"idle-timeout-s", "idle_timeout_s"},
        {"api-port", "api_port"},
    };

    std::vector<std::string> args(argv + 1, argv + argc);
    // First pass: --config only; file values are then overridden by argv.
    for (std::size_t i = 0; i < args.size(); ++i) {
        std::string_view arg = args[i];
        // nullopt = "--config" form (value is the next argv token); an engaged
        // but empty optional = "--config=" (empty value, must not fall through
        // to consuming the next token).
        std::optional<std::string_view> value;
        auto take_value = [&](std::string_view name) -> std::string_view {
            if (value.has_value()) return *value;
            if (i + 1 >= args.size())
                fail(std::string("missing value for --") + std::string(name));
            return args[++i];
        };
        if (arg == "--config" || arg.starts_with("--config=")) {
            if (arg.starts_with("--config=")) value = arg.substr(9);
            const std::filesystem::path path{std::string(take_value("config"))};
            std::ifstream in(path);
            if (!in) fail("cannot open config file: " + path.string());
            bool file_host_explicit = false;
            parse_config_stream_impl(cfg, in, file_host_explicit);
            host_explicit = host_explicit || file_host_explicit;
        }
    }

    for (std::size_t i = 0; i < args.size(); ++i) {
        std::string_view arg = args[i];
        if (arg == "--config" || arg.starts_with("--config=")) {
            if (arg == "--config") ++i;  // skip its value; already consumed
            continue;
        }
        if (arg == "--mtp") {
            cfg.mtp_enabled = true;
            continue;
        }
        if (arg == "--no-mtp") {
            cfg.mtp_enabled = false;
            continue;
        }
        if (!arg.starts_with("--")) fail("unexpected argument: '" + std::string(arg) + "'");
        std::string_view name = arg.substr(2);
        std::optional<std::string_view> value;
        if (const auto eq = name.find('='); eq != std::string_view::npos) {
            value = name.substr(eq + 1);
            name = name.substr(0, eq);
        }
        bool matched = false;
        for (const auto& flag : flags) {
            if (name != flag.token) continue;
            matched = true;
            if (!value.has_value()) {
                if (i + 1 >= args.size())
                    fail(std::string("missing value for --") + std::string(name));
                value = args[++i];
            }
            if (!apply_kv(cfg, flag.key, *value))
                fail(std::string("internal error: unhandled flag --") + std::string(name));
            if (flag.key == "host_pool_bytes") host_explicit = true;
            break;
        }
        if (!matched) fail(std::string("unknown flag: --") + std::string(name));
    }

    if (!host_explicit) cfg.host_pool_bytes = shape_default_host_pool(cfg.shape);

    throw_if_invalid(cfg);
    return cfg;
}

}  // namespace engine
