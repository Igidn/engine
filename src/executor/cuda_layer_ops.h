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

struct CudaAttentionPlan {
  WeightBinding wq, wk, wv, wo;
  WeightBinding indexer_q;
};

struct CudaGdnPlan {
  WeightBinding wq, wk, wv, wout;
  WeightBinding a, beta;
};

struct CudaMoePlan {
  WeightBinding router;
  WeightBinding gate_exps, up_exps, down_exps;
  WeightBinding gate_shared, up_shared, down_shared;
};

struct CudaLayerPlan {
  LayerId layer = kInvalidLayerId;
  LayerKind kind = LayerKind::Gdn;
  WeightBinding attn_norm, ffn_norm;
  CudaAttentionPlan attention;
  CudaGdnPlan gdn;
  CudaMoePlan moe;
};

// Everything the CUDA backend needs to know about the loaded model. Built by
// name from the GGUF inventory; every binding is validated for shape
// consistency so a wrong inventory fails at startup, not mid-forward.
struct CudaModelPlan {
  WeightBinding token_embd;
  WeightBinding output_norm;
  WeightBinding output;
  std::vector<CudaLayerPlan> layers;

  std::uint32_t hidden_dim = 0;
  std::uint32_t vocab_size = 0;
  std::uint32_t q_heads = 0;
  std::uint32_t kv_heads = 0;
  std::uint32_t head_dim = 0;
  std::uint32_t indexer_heads = 0;
  std::uint32_t indexer_dim = 0;
  std::uint32_t gdn_heads = 0;
  std::uint32_t gdn_dim_k = 0;
  std::uint32_t gdn_dim_v = 0;
  std::uint32_t n_experts = 0;
  std::uint32_t top_k = 0;
  std::uint32_t expert_ff = 0;
  std::uint32_t shared_ff = 0;
  float rope_theta = 1000000.0f;
  float rms_epsilon = 1e-6f;

  const CudaLayerPlan& layer(LayerId id) const { return layers.at(id); }
  std::uint32_t q_dim() const { return q_heads * head_dim; }
  std::uint32_t kv_dim() const { return kv_heads * head_dim; }
  std::uint32_t gdn_q_dim() const { return gdn_heads * gdn_dim_k; }
  std::uint32_t gdn_v_dim() const { return gdn_heads * gdn_dim_v; }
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
