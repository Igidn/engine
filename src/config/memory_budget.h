#pragma once

#include <cstdint>

#include "config/engine_config.h"

namespace engine {

struct MemoryBudget {
    std::uint64_t gpu_kv_bytes = 0;
    std::uint64_t host_kv_tokens = 0;
    // Exact GDN state bytes are a Task 9 deliverable (WORK_SPLIT risk 5);
    // Task 1 reports 0 unless the caller supplies per-seq bytes (below).
    std::uint64_t gdn_state_bytes = 0;
    // VRAM headroom in bytes after weights+runtime, the GPU KV pool, and any
    // GDN state: kVramTotalBytes - kWeightsRuntimeBytes - gpu_kv_bytes -
    // gdn_state_bytes, saturating at 0. This is the field named `reserve`
    // in the Task 1 contract.
    std::uint64_t reserve = 0;
    std::uint64_t bytes_per_token = 0;
    std::uint64_t total_logical_tokens = 0;  // gpu_pool_tokens + host_kv_tokens
};

// Computes the budget for a (presumably validated) config. When
// gdn_state_bytes_per_seq / max_seqs are given (Task 9's layout), their
// product is charged against VRAM reserve as gdn_state_bytes.
MemoryBudget compute_budget(const EngineConfig& cfg,
                            std::uint64_t gdn_state_bytes_per_seq = 0,
                            std::uint64_t max_seqs = 1);

}  // namespace engine
