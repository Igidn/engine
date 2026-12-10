#include "config/memory_budget.h"

namespace engine {

MemoryBudget compute_budget(const EngineConfig& cfg,
                            std::uint64_t gdn_state_bytes_per_seq,
                            std::uint64_t max_seqs) {
    MemoryBudget budget;
    budget.bytes_per_token = bytes_per_token(cfg.kv_dtype);
    budget.gpu_kv_bytes = cfg.gpu_pool_tokens * budget.bytes_per_token;
    budget.host_kv_tokens =
        budget.bytes_per_token == 0 ? 0 : cfg.host_pool_bytes / budget.bytes_per_token;
    budget.gdn_state_bytes = gdn_state_bytes_per_seq * max_seqs;
    budget.total_logical_tokens = cfg.gpu_pool_tokens + budget.host_kv_tokens;

    const std::uint64_t spent =
        kWeightsRuntimeBytes + budget.gpu_kv_bytes + budget.gdn_state_bytes;
    budget.reserve = spent >= kVramTotalBytes ? 0 : kVramTotalBytes - spent;
    return budget;
}

}  // namespace engine
