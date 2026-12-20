#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "core/contracts.h"
#include "executor/executor.h"
#include "gguf/gguf_loader.h"
#include "kv/paged_kv_accessor.h"
#include "model/model_desc.h"

namespace engine {

class GdnStatePool;

// One resolved weight tensor of the model plan: `cols` is the contiguous
// (input) dimension, `rows` the output dimension, `experts` the third
// dimension of a stacked expert tensor.
struct WeightBinding {
  const TensorView* tensor = nullptr;
  std::uint64_t cols = 0;
  std::uint64_t rows = 0;
  std::uint64_t experts = 1;

  bool valid() const { return tensor != nullptr; }
  std::uint64_t elements() const { return cols * rows * experts; }
};

// Hyper-connection mixer weights: one grouped RMSNorm over hc streams, a
// low-rank down/inject projection and its up projection.
struct HyperConnectionPlan {
  WeightBinding norm;         // [n_embd * hc] flat, gamma folded as 1 + w
  WeightBinding down_inject;  // [hc_dim, hc_low_rank + hc]
  WeightBinding up;           // [hc_low_rank, hc_dim]
};

struct CudaAttentionPlan {
  WeightBinding wq;       // [n_embd, q_dim * 2]: per head q then gate
  WeightBinding wk;       // [n_embd, kv_dim]
  WeightBinding wv;       // [n_embd, kv_dim]
  WeightBinding wo;       // [q_dim, n_embd]
  WeightBinding q_norm;   // [head_dim]
  WeightBinding k_norm;   // [head_dim]
  WeightBinding indexer_q_proj;
  WeightBinding indexer_k_proj;
  WeightBinding indexer_q_norm;
  WeightBinding indexer_k_norm;
};

struct CudaGdnPlan {
  WeightBinding wqkv_z;    // [n_embd, qkv_dim + value_dim]
  WeightBinding beta_alpha;  // [n_embd, 2 * value_heads]
  WeightBinding conv;      // [conv_kernel, conv_channels]
  WeightBinding dt_bias;   // [value_heads]
  WeightBinding a;         // [value_heads]
  WeightBinding norm;      // [head_v_dim]
  WeightBinding out;       // [value_dim, n_embd]
};

struct CudaMoePlan {
  WeightBinding router;
  WeightBinding router_shared;  // [n_embd] sigmoid gate for the shared expert
  WeightBinding gate_exps, up_exps, down_exps;
  WeightBinding gate_shared, up_shared, down_shared;
};

struct CudaPlePlan {
  WeightBinding key;         // [n_embd, hc_dim]
  WeightBinding value;       // [n_embd, n_embd]
  WeightBinding norm_key;    // [n_embd * hc]
  WeightBinding norm_query;  // [n_embd * hc]
  WeightBinding norm_conv;   // [n_embd * hc]
  WeightBinding conv;        // [ple_conv_kernel, hc_dim]
};

struct CudaLayerPlan {
  LayerId layer = kInvalidLayerId;
  LayerKind kind = LayerKind::Gdn;
  HyperConnectionPlan attn_hc;
  HyperConnectionPlan ffn_hc;
  CudaAttentionPlan attention;
  CudaGdnPlan gdn;
  CudaMoePlan moe;
  CudaPlePlan ple;  // only on PLE layers
};

// Everything the CUDA backend needs to know about the loaded model. Built by
// name from the GGUF inventory; every binding is validated for shape
// consistency so a wrong inventory fails at startup, not mid-forward.
struct CudaModelPlan {
  WeightBinding token_embd;
  WeightBinding ple_table;  // per_layer_token_embd [ple_head_dim, rows]
  WeightBinding output;
  HyperConnectionPlan output_hc;
  std::vector<CudaLayerPlan> layers;

  std::uint32_t hidden_dim = 0;
  std::uint32_t vocab_size = 0;
  std::uint32_t hc = 4;
  std::uint32_t hc_dim = 0;
  std::uint32_t hc_low_rank = 0;

  std::uint32_t q_heads = 0;
  std::uint32_t kv_heads = 0;
  std::uint32_t head_dim = 0;
  std::uint32_t indexer_heads = 0;
  std::uint32_t indexer_dim = 0;
  std::uint32_t indexer_top_k = 0;
  std::uint32_t compress_ratio = 0;

  std::uint32_t value_heads = 0;   // ssm time-step rank
  std::uint32_t key_heads = 0;     // ssm group count
  std::uint32_t head_v_dim = 0;    // ssm state size
  std::uint32_t ssm_inner = 0;
  std::uint32_t conv_kernel = 0;
  std::uint32_t conv_channels = 0;

  std::uint32_t n_experts = 0;
  std::uint32_t top_k = 0;
  std::uint32_t expert_ff = 0;
  std::uint32_t shared_ff = 0;

  std::uint32_t ple_head_dim = 0;
  std::uint32_t ple_heads = 0;
  std::uint32_t ple_conv_kernel = 0;
  std::uint32_t ple_ngram = 0;
  std::uint32_t ple_heads_per_ngram = 0;
  std::uint32_t ple_eos_token = 0;
  std::vector<std::uint64_t> ple_layer_multipliers;
  std::vector<std::uint32_t> ple_head_offsets;
  std::vector<std::uint32_t> ple_head_vocab_sizes;
  LayerId ple_layer = kInvalidLayerId;

  std::uint32_t rope_dims = 0;
  std::vector<std::uint32_t> rope_sections;
  float rope_theta = 10000000.0f;
  float rms_epsilon = 1e-6f;

  std::uint32_t trunk_layers = 0;
  bool has_mtp = false;
  LayerId mtp_layer = kInvalidLayerId;

  const CudaLayerPlan& layer(LayerId id) const { return layers.at(id); }
  std::uint32_t q_dim() const { return q_heads * head_dim; }
  std::uint32_t kv_dim() const { return kv_heads * head_dim; }
  std::uint32_t value_dim() const { return value_heads * head_v_dim; }
  std::uint32_t key_dim() const { return key_heads * head_v_dim; }
  std::uint32_t qkv_dim() const { return 2 * key_dim() + value_dim(); }
};

// Resolves every required tensor from the loaded model. Throws
// std::runtime_error naming the first missing or inconsistent tensor.
CudaModelPlan build_cuda_model_plan(const LoadedModel& model);

// Creates the CUDA compute backend. Declared here so the engine can construct
// it; the definition lives in cuda_layer_ops.cu and only exists in CUDA
// builds.
std::unique_ptr<LayerOps> make_cuda_layer_ops(const LoadedModel& model,
                                             GdnStatePool& state_pool,
                                             BlockManager& blocks,
                                             const PagedKvLayout& layout);

}  // namespace engine
