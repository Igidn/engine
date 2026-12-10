#include "config/memory_budget.h"

#include <limits>

namespace engine {
namespace {

// Saturating arithmetic: budgets are hard caps, so an overflowing product
// must saturate at UINT64_MAX (and then fail validate_config) rather than
// wrap around to a small, apparently-fitting value.
std::uint64_t mul_sat(std::uint64_t a, std::uint64_t b) {
    constexpr auto cap = std::numeric_limits<std::uint64_t>::max();
    return (b != 0 && a > cap / b) ? cap : a * b;
}

std::uint64_t add_sat(std::uint64_t a, std::uint64_t b) {
    constexpr auto cap = std::numeric_limits<std::uint64_t>::max();
    return (a > cap - b) ? cap : a + b;
}

}  // namespace

MemoryBudget compute_budget(const EngineConfig& cfg,
                            std::uint64_t gdn_state_bytes_per_seq,
                            std::uint64_t max_seqs) {
    MemoryBudget budget;
    budget.bytes_per_token = bytes_per_token(cfg.kv_dtype);
    budget.gpu_kv_bytes = mul_sat(cfg.gpu_pool_tokens, budget.bytes_per_token);
    budget.host_kv_tokens =
        budget.bytes_per_token == 0 ? 0 : cfg.host_pool_bytes / budget.bytes_per_token;
    budget.gdn_state_bytes = mul_sat(gdn_state_bytes_per_seq, max_seqs);
    budget.total_logical_tokens = add_sat(cfg.gpu_pool_tokens, budget.host_kv_tokens);

    const std::uint64_t spent =
        add_sat(add_sat(kWeightsRuntimeBytes, budget.gpu_kv_bytes), budget.gdn_state_bytes);
    budget.reserve = spent >= kVramTotalBytes ? 0 : kVramTotalBytes - spent;
    return budget;
}

}  // namespace engine
