#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

#include "core/block_table.h"

namespace engine {

// Sparse-attention indexer geometry. block_tokens and top_blocks are fixed
// by the shared block-table contract; heads and dim come from the model.
struct IndexerDesc {
  std::uint32_t q_heads = 4;
  std::uint32_t kv_heads = 1;
  std::uint32_t dim = 128;
  std::uint32_t block_tokens = kIndexerBlockTokens;
  std::uint32_t top_blocks = kTopIndexerBlocks;
};

// Architecture inventory of a loaded model. The defaults describe the target
// Qwen4-35B-A3B build; the GGUF loader overrides them from file metadata and
// tensor names when present.
struct ModelDesc {
  // Trunk layers only; the nextn/MTP blocks at the end of the file are
  // counted in mtp_layers.
  std::uint32_t n_layers = 40;
  std::uint32_t mtp_layers = 0;
  std::vector<LayerId> qsa_layers;
  std::vector<LayerId> gdn_layers;
  std::uint32_t q_heads = 16;
  std::uint32_t kv_heads = 2;
  std::uint32_t head_dim = 256;
  IndexerDesc indexer;
  std::uint32_t n_experts = 256;
  std::uint32_t top_k = 8;
  std::uint32_t shared_expert = 1;
  bool mtp_present = false;

  std::uint32_t hidden_dim = 0;
  std::uint32_t vocab_size = 0;

  // Recurrent (GDN) geometry, 0 when the model has no recurrent layers.
  std::uint32_t ssm_value_heads = 0;  // time-step rank
  std::uint32_t ssm_key_heads = 0;    // group count
  std::uint32_t ssm_state_size = 0;
  std::uint32_t ssm_conv_kernel = 0;
  std::uint32_t ssm_inner_size = 0;

  // Hyper-connection width.
  std::uint32_t hc_count = 0;
  std::uint32_t hc_low_rank = 0;

  bool is_qsa(LayerId layer) const {
    return std::find(qsa_layers.begin(), qsa_layers.end(), layer) != qsa_layers.end();
  }
  bool is_gdn(LayerId layer) const {
    return std::find(gdn_layers.begin(), gdn_layers.end(), layer) != gdn_layers.end();
  }
};

}  // namespace engine
