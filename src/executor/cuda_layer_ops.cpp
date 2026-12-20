#include "executor/cuda_layer_ops.h"

#include <algorithm>
#include <stdexcept>
#include <string>

#include "gguf/gguf_reader.h"

namespace engine {
namespace {

WeightBinding bind(const TensorView& tensor) {
  WeightBinding binding;
  binding.tensor = &tensor;
  binding.cols = tensor.shape.empty() ? 0 : tensor.shape[0];
  binding.rows = tensor.shape.size() > 1 ? tensor.shape[1] : 1;
  binding.experts = tensor.shape.size() > 2 ? tensor.shape[2] : 1;
  return binding;
}

WeightBinding require(const LoadedModel& model, const std::string& name) {
  const TensorView* tensor = model.find(name);
  if (tensor == nullptr)
    throw std::runtime_error("cuda backend: missing tensor '" + name + "'");
  const WeightBinding binding = bind(*tensor);
  if (binding.cols == 0)
    throw std::runtime_error("cuda backend: tensor '" + name + "' has no columns");
  return binding;
}

WeightBinding optional(const LoadedModel& model, const std::string& name) {
  const TensorView* tensor = model.find(name);
  return tensor == nullptr ? WeightBinding{} : bind(*tensor);
}

std::string layer_name(LayerId layer, std::string_view suffix) {
  return "blk." + std::to_string(layer) + "." + std::string(suffix);
}

void require_float(const WeightBinding& binding, const std::string& what) {
  if (binding.tensor->quant_type != GgufType::F32)
    throw std::runtime_error("cuda backend: '" + what + "' must be f32");
}

void require_shape(const WeightBinding& binding, std::uint64_t cols,
                   std::uint64_t rows, const std::string& what) {
  if (binding.cols == cols && binding.rows == rows) return;
  throw std::runtime_error("cuda backend: '" + what + "' has shape [" +
                           std::to_string(binding.cols) + ", " +
                           std::to_string(binding.rows) + "], expected [" +
                           std::to_string(cols) + ", " + std::to_string(rows) + "]");
}

}  // namespace

CudaModelPlan build_cuda_model_plan(const LoadedModel& model) {
  const ModelDesc& desc = model.desc();
  CudaModelPlan plan;

  plan.token_embd = require(model, "token_embd.weight");
  plan.output_norm = require(model, "output_norm.weight");
  plan.hidden_dim = static_cast<std::uint32_t>(plan.token_embd.cols);
  plan.vocab_size = static_cast<std::uint32_t>(plan.token_embd.rows);
  plan.output = optional(model, "output.weight");
  if (!plan.output.valid()) plan.output = plan.token_embd;
  if (plan.output.cols != plan.hidden_dim || plan.output.rows != plan.vocab_size)
    throw std::runtime_error("cuda backend: LM head shape does not match the embedding");
  require_shape(plan.output_norm, plan.hidden_dim, 1, "output_norm.weight");
  require_float(plan.output_norm, "output_norm.weight");

  plan.q_heads = desc.q_heads;
  plan.kv_heads = desc.kv_heads;
  plan.head_dim = desc.head_dim;
  plan.indexer_heads = desc.indexer.q_heads;
  plan.indexer_dim = desc.indexer.dim;
  plan.n_experts = desc.n_experts;
  if (plan.indexer_dim > plan.kv_heads * plan.head_dim)
    throw std::runtime_error("cuda backend: indexer dim exceeds the KV head width");
  plan.top_k = desc.top_k;
  if (plan.q_heads == 0 || plan.kv_heads == 0 || plan.head_dim == 0)
    throw std::runtime_error("cuda backend: model description has no attention geometry");

  const GgufReader reader = GgufReader::open(model.shard_paths().front());
  const std::string arch = reader.get_string("general.architecture").value_or("");
  const std::string prefix = arch.empty() ? "" : arch + ".";
  if (const auto theta = reader.get_f64(prefix + "rope.freq_base"))
    plan.rope_theta = static_cast<float>(*theta);
  if (const auto epsilon = reader.get_f64(prefix + "attention.layer_norm_rms_epsilon"))
    plan.rms_epsilon = static_cast<float>(*epsilon);

  plan.layers.resize(desc.n_layers);
  for (LayerId layer = 0; layer < desc.n_layers; ++layer) {
    CudaLayerPlan& entry = plan.layers[layer];
    entry.layer = layer;
    entry.kind = desc.is_qsa(layer) ? LayerKind::Qsa : LayerKind::Gdn;
    entry.attn_norm = require(model, layer_name(layer, "attn_norm.weight"));
    entry.ffn_norm = require(model, layer_name(layer, "ffn_norm.weight"));
    require_shape(entry.attn_norm, plan.hidden_dim, 1, layer_name(layer, "attn_norm.weight"));
    require_shape(entry.ffn_norm, plan.hidden_dim, 1, layer_name(layer, "ffn_norm.weight"));
    require_float(entry.attn_norm, layer_name(layer, "attn_norm.weight"));
    require_float(entry.ffn_norm, layer_name(layer, "ffn_norm.weight"));

    if (entry.kind == LayerKind::Qsa) {
      CudaAttentionPlan& attention = entry.attention;
      attention.wq = require(model, layer_name(layer, "attn_q.weight"));
      attention.wk = require(model, layer_name(layer, "attn_k.weight"));
      attention.wv = require(model, layer_name(layer, "attn_v.weight"));
      attention.wo = require(model, layer_name(layer, "attn_output.weight"));
      attention.indexer_q = require(model, layer_name(layer, "indexer.q.weight"));
      require_shape(attention.wq, plan.hidden_dim, plan.q_dim(), "attn_q.weight");
      require_shape(attention.wk, plan.hidden_dim, plan.kv_dim(), "attn_k.weight");
      require_shape(attention.wv, plan.hidden_dim, plan.kv_dim(), "attn_v.weight");
      require_shape(attention.wo, plan.q_dim(), plan.hidden_dim, "attn_output.weight");
      require_shape(attention.indexer_q, plan.hidden_dim,
                    static_cast<std::uint64_t>(plan.indexer_heads) * plan.indexer_dim,
                    "indexer.q.weight");
    } else {
      CudaGdnPlan& gdn = entry.gdn;
      gdn.wq = require(model, layer_name(layer, "ssm_q.weight"));
      gdn.wk = require(model, layer_name(layer, "ssm_k.weight"));
      gdn.wv = require(model, layer_name(layer, "ssm_v.weight"));
      gdn.wout = require(model, layer_name(layer, "ssm_out.weight"));
      gdn.a = require(model, layer_name(layer, "ssm_a.weight"));
      gdn.beta = require(model, layer_name(layer, "ssm_beta.weight"));

      if (plan.gdn_heads == 0) {
        if (gdn.wq.rows % plan.head_dim != 0)
          throw std::runtime_error("cuda backend: ssm_q width is not a multiple of head_dim");
        plan.gdn_heads = static_cast<std::uint32_t>(gdn.wq.rows / plan.head_dim);
        plan.gdn_dim_k = plan.head_dim;
        plan.gdn_dim_v = plan.head_dim;
      }
      require_shape(gdn.wq, plan.hidden_dim, plan.gdn_q_dim(), "ssm_q.weight");
      require_shape(gdn.wk, plan.hidden_dim, plan.gdn_q_dim(), "ssm_k.weight");
      require_shape(gdn.wv, plan.hidden_dim, plan.gdn_v_dim(), "ssm_v.weight");
      require_shape(gdn.wout, plan.gdn_v_dim(), plan.hidden_dim, "ssm_out.weight");
      require_shape(gdn.a, plan.gdn_heads, 1, "ssm_a.weight");
      require_float(gdn.a, "ssm_a.weight");
      require_shape(gdn.beta, plan.hidden_dim, plan.gdn_heads, "ssm_beta.weight");
    }

    CudaMoePlan& moe = entry.moe;
    moe.router = require(model, layer_name(layer, "ffn_gate_inp.weight"));
    moe.gate_exps = require(model, layer_name(layer, "ffn_gate_exps.weight"));
    moe.up_exps = require(model, layer_name(layer, "ffn_up_exps.weight"));
    moe.down_exps = require(model, layer_name(layer, "ffn_down_exps.weight"));
    moe.gate_shared = require(model, layer_name(layer, "ffn_gate_shexp.weight"));
    moe.up_shared = require(model, layer_name(layer, "ffn_up_shexp.weight"));
    moe.down_shared = require(model, layer_name(layer, "ffn_down_shexp.weight"));

    require_shape(moe.router, plan.hidden_dim, plan.n_experts, "ffn_gate_inp.weight");
    if (moe.gate_exps.cols != plan.hidden_dim)
      throw std::runtime_error("cuda backend: expert stack input width mismatch");
    if (moe.gate_exps.experts != plan.n_experts)
      throw std::runtime_error("cuda backend: expert stack count does not match the router");
    if (moe.up_exps.cols != moe.gate_exps.cols || moe.up_exps.rows != moe.gate_exps.rows ||
        moe.down_exps.cols != moe.gate_exps.rows || moe.down_exps.rows != moe.gate_exps.cols)
      throw std::runtime_error("cuda backend: expert MLP shapes are inconsistent");
    if (moe.gate_shared.cols != plan.hidden_dim ||
        moe.up_shared.cols != plan.hidden_dim ||
        moe.up_shared.rows != moe.gate_shared.rows ||
        moe.down_shared.cols != moe.gate_shared.rows ||
        moe.down_shared.rows != plan.hidden_dim)
      throw std::runtime_error("cuda backend: shared expert shapes are inconsistent");

    if (plan.expert_ff == 0) plan.expert_ff = static_cast<std::uint32_t>(moe.gate_exps.rows);
    if (plan.shared_ff == 0) plan.shared_ff = static_cast<std::uint32_t>(moe.gate_shared.rows);
    if (moe.gate_exps.rows != plan.expert_ff || moe.gate_shared.rows != plan.shared_ff)
      throw std::runtime_error("cuda backend: FFN widths differ across layers");
  }

  return plan;
}

}  // namespace engine
