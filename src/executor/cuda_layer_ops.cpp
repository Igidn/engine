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

std::string layer_name(LayerId layer, std::string_view suffix) {
  return "blk." + std::to_string(layer) + "." + std::string(suffix);
}

void require_shape(const WeightBinding& binding, std::uint64_t cols,
                   std::uint64_t rows, const std::string& what) {
  if (binding.cols == cols && binding.rows == rows) return;
  throw std::runtime_error("cuda backend: '" + what + "' has shape [" +
                           std::to_string(binding.cols) + ", " +
                           std::to_string(binding.rows) + "], expected [" +
                           std::to_string(cols) + ", " + std::to_string(rows) + "]");
}

void require_at_least(const WeightBinding& binding, std::uint64_t cols,
                      const std::string& what) {
  if (binding.cols >= cols) return;
  throw std::runtime_error("cuda backend: '" + what + "' is too small: " +
                           std::to_string(binding.cols) + " < " + std::to_string(cols));
}

std::vector<std::uint64_t> meta_array(const GgufReader& reader, const std::string& key) {
  const GgufValue* value = reader.find(key);
  if (value == nullptr || value->type != GgufValueType::Array) return {};
  std::vector<std::uint64_t> out;
  out.reserve(value->array.size());
  for (const GgufValue& element : value->array) {
    if (const auto number = element.as_u64()) out.push_back(*number);
  }
  return out;
}

template <typename T>
std::vector<T> narrow(const std::vector<std::uint64_t>& values) {
  return std::vector<T>(values.begin(), values.end());
}

HyperConnectionPlan resolve_hyper_connection(const LoadedModel& model,
                                             const std::string& prefix,
                                             std::uint32_t hc_dim,
                                             std::uint32_t hc_low_rank,
                                             std::uint32_t hc) {
  HyperConnectionPlan plan;
  plan.norm = require(model, prefix + "_norm.weight");
  const TensorView* merged = model.find(prefix + "_down_inject.weight");
  if (merged != nullptr) {
    plan.down_inject = bind(*merged);
    require_shape(plan.down_inject, hc_dim, hc_low_rank + hc, prefix + "_down_inject.weight");
  } else {
    plan.down_inject = require(model, prefix + "_down.weight");
    require_shape(plan.down_inject, hc_dim, hc_low_rank, prefix + "_down.weight");
  }
  plan.up = require(model, prefix + "_up.weight");

  require_at_least(plan.norm, hc_dim, prefix + "_norm.weight");
  require_shape(plan.up, hc_low_rank, hc_dim, prefix + "_up.weight");
  return plan;
}

}  // namespace

CudaModelPlan build_cuda_model_plan(const LoadedModel& model) {
  const ModelDesc& desc = model.desc();
  CudaModelPlan plan;

  const GgufReader reader = GgufReader::open(model.shard_paths().front());
  const std::string arch = reader.get_string("general.architecture").value_or("");
  const std::string prefix = arch.empty() ? "" : arch + ".";
  const auto meta = [&](std::string_view key) { return reader.get_u64(prefix + std::string(key)); };
  const auto meta_float = [&](std::string_view key) { return reader.get_f64(prefix + std::string(key)); };

  plan.token_embd = require(model, "token_embd.weight");
  plan.output = require(model, "output.weight");
  plan.hidden_dim = static_cast<std::uint32_t>(plan.token_embd.cols);
  plan.vocab_size = static_cast<std::uint32_t>(plan.token_embd.rows);
  require_shape(plan.output, plan.hidden_dim, plan.vocab_size, "output.weight");

  plan.hc = static_cast<std::uint32_t>(meta("hyper_connection.count").value_or(4));
  plan.hc_low_rank = static_cast<std::uint32_t>(meta("hyper_connection.low_rank").value_or(256));
  plan.hc_dim = plan.hc * plan.hidden_dim;
  plan.output_hc = resolve_hyper_connection(model, "output_hc", plan.hc_dim,
                                            plan.hc_low_rank, plan.hc);

  plan.q_heads = desc.q_heads;
  plan.kv_heads = desc.kv_heads;
  plan.head_dim = desc.head_dim;
  plan.indexer_heads = desc.indexer.q_heads;
  plan.indexer_dim = desc.indexer.dim;
  plan.indexer_top_k = static_cast<std::uint32_t>(meta("attention.indexer.top_k").value_or(2048));
  plan.value_heads = static_cast<std::uint32_t>(meta("ssm.time_step_rank").value_or(0));
  plan.key_heads = static_cast<std::uint32_t>(meta("ssm.group_count").value_or(0));
  plan.head_v_dim = static_cast<std::uint32_t>(meta("ssm.state_size").value_or(0));
  plan.ssm_inner = static_cast<std::uint32_t>(meta("ssm.inner_size").value_or(0));
  plan.conv_kernel = static_cast<std::uint32_t>(meta("ssm.conv_kernel").value_or(0));
  plan.conv_channels = 2 * plan.key_dim() + plan.value_dim();
  plan.n_experts = desc.n_experts;
  plan.top_k = desc.top_k;

  const std::vector<std::uint64_t> ratios = meta_array(reader, prefix + "attention.compress_ratios");
  for (const std::uint64_t ratio : ratios) {
    if (ratio == 0) continue;
    plan.compress_ratio = static_cast<std::uint32_t>(ratio);
    break;
  }

  plan.ple_head_dim = static_cast<std::uint32_t>(
      meta("embedding_length_per_layer_input").value_or(0));
  plan.ple_ngram = static_cast<std::uint32_t>(meta("ple.ngram_size").value_or(0));
  plan.ple_heads_per_ngram = static_cast<std::uint32_t>(meta("ple.heads_per_ngram").value_or(0));
  plan.ple_heads = plan.ple_ngram > 1
                       ? (plan.ple_ngram - 1) * plan.ple_heads_per_ngram
                       : 0;
  plan.ple_conv_kernel = static_cast<std::uint32_t>(meta("ple.conv_kernel").value_or(0));
  plan.ple_eos_token = static_cast<std::uint32_t>(meta("ple.eos_token_id").value_or(0));
  plan.ple_layer_multipliers = meta_array(reader, prefix + "ple.layer_multipliers");
  plan.ple_head_offsets = narrow<std::uint32_t>(meta_array(reader, prefix + "ple.head_offsets"));
  plan.ple_head_vocab_sizes =
      narrow<std::uint32_t>(meta_array(reader, prefix + "ple.head_vocab_sizes"));
  if (const auto ple_layers = meta_array(reader, prefix + "ple.layers"); !ple_layers.empty())
    plan.ple_layer = static_cast<LayerId>(ple_layers.front());

  plan.rope_dims = static_cast<std::uint32_t>(meta("rope.dimension_count").value_or(0));
  plan.rope_sections = narrow<std::uint32_t>(meta_array(reader, prefix + "rope.dimension_sections"));
  if (const auto theta = meta_float("rope.freq_base"))
    plan.rope_theta = static_cast<float>(*theta);
  if (const auto epsilon = meta_float("attention.layer_norm_rms_epsilon"))
    plan.rms_epsilon = static_cast<float>(*epsilon);

  const std::uint32_t nextn =
      static_cast<std::uint32_t>(meta("nextn_predict_layers").value_or(0));
  plan.has_mtp = nextn > 0;
  plan.trunk_layers = desc.n_layers > nextn ? desc.n_layers - nextn : desc.n_layers;
  if (plan.has_mtp) plan.mtp_layer = plan.trunk_layers;

  if (plan.ple_heads > 0) {
    plan.ple_table = require(model, "per_layer_token_embd.weight");
    require_shape(plan.ple_table, plan.ple_head_dim, plan.ple_table.rows,
                  "per_layer_token_embd.weight");
  }

  plan.layers.resize(desc.n_layers);
  for (LayerId layer = 0; layer < desc.n_layers; ++layer) {
    CudaLayerPlan& entry = plan.layers[layer];
    entry.layer = layer;
    entry.kind = desc.is_qsa(layer) ? LayerKind::Qsa : LayerKind::Gdn;

    entry.attn_hc = resolve_hyper_connection(model, layer_name(layer, "hc_attn"),
                                             plan.hc_dim, plan.hc_low_rank, plan.hc);
    entry.ffn_hc = resolve_hyper_connection(model, layer_name(layer, "hc_ffn"),
                                            plan.hc_dim, plan.hc_low_rank, plan.hc);

    if (entry.kind == LayerKind::Qsa) {
      CudaAttentionPlan& attention = entry.attention;
      attention.wq = require(model, layer_name(layer, "attn_q.weight"));
      attention.wk = require(model, layer_name(layer, "attn_k.weight"));
      attention.wv = require(model, layer_name(layer, "attn_v.weight"));
      attention.wo = require(model, layer_name(layer, "attn_output.weight"));
      attention.q_norm = require(model, layer_name(layer, "attn_q_norm.weight"));
      attention.k_norm = require(model, layer_name(layer, "attn_k_norm.weight"));
      attention.indexer_q_proj = require(model, layer_name(layer, "indexer.q_proj.weight"));
      attention.indexer_k_proj = require(model, layer_name(layer, "indexer.k_proj.weight"));
      attention.indexer_q_norm = require(model, layer_name(layer, "indexer.q_norm.weight"));
      attention.indexer_k_norm = require(model, layer_name(layer, "indexer.k_norm.weight"));

      require_shape(attention.wq, plan.hidden_dim, 2 * plan.q_dim(), "attn_q.weight");
      require_shape(attention.wk, plan.hidden_dim, plan.kv_dim(), "attn_k.weight");
      require_shape(attention.wv, plan.hidden_dim, plan.kv_dim(), "attn_v.weight");
      require_shape(attention.wo, plan.q_dim(), plan.hidden_dim, "attn_output.weight");
      require_shape(attention.q_norm, plan.head_dim, 1, "attn_q_norm.weight");
      require_shape(attention.k_norm, plan.head_dim, 1, "attn_k_norm.weight");
      require_shape(attention.indexer_q_proj, plan.hidden_dim,
                    static_cast<std::uint64_t>(plan.indexer_heads) * plan.indexer_dim,
                    "indexer.q_proj.weight");
      require_shape(attention.indexer_k_proj, plan.hidden_dim, plan.indexer_dim,
                    "indexer.k_proj.weight");
      require_shape(attention.indexer_q_norm, plan.indexer_dim, 1, "indexer.q_norm.weight");
      require_shape(attention.indexer_k_norm, plan.indexer_dim, 1, "indexer.k_norm.weight");
    } else {
      CudaGdnPlan& gdn = entry.gdn;
      gdn.wqkv_z = require(model, layer_name(layer, "attn_qkv_gate.weight"));
      gdn.beta_alpha = require(model, layer_name(layer, "ssm_beta_alpha.weight"));
      gdn.conv = require(model, layer_name(layer, "ssm_conv1d.weight"));
      gdn.dt_bias = require(model, layer_name(layer, "ssm_dt.bias"));
      gdn.a = require(model, layer_name(layer, "ssm_a"));
      gdn.norm = require(model, layer_name(layer, "ssm_norm.weight"));
      gdn.out = require(model, layer_name(layer, "ssm_out.weight"));

      require_shape(gdn.wqkv_z, plan.hidden_dim, plan.qkv_dim() + plan.value_dim(),
                    "attn_qkv_gate.weight");
      require_shape(gdn.beta_alpha, plan.hidden_dim, 2 * plan.value_heads,
                    "ssm_beta_alpha.weight");
      require_shape(gdn.conv, plan.conv_kernel, plan.conv_channels, "ssm_conv1d.weight");
      require_shape(gdn.dt_bias, plan.value_heads, 1, "ssm_dt.bias");
      require_shape(gdn.a, plan.value_heads, 1, "ssm_a");
      require_shape(gdn.norm, plan.head_v_dim, 1, "ssm_norm.weight");
      require_shape(gdn.out, plan.value_dim(), plan.hidden_dim, "ssm_out.weight");
    }

    CudaMoePlan& moe = entry.moe;
    moe.router = require(model, layer_name(layer, "ffn_gate_inp.weight"));
    moe.router_shared = require(model, layer_name(layer, "ffn_gate_inp_shexp.weight"));
    moe.gate_exps = require(model, layer_name(layer, "ffn_gate_exps.weight"));
    moe.up_exps = require(model, layer_name(layer, "ffn_up_exps.weight"));
    moe.down_exps = require(model, layer_name(layer, "ffn_down_exps.weight"));
    moe.gate_shared = require(model, layer_name(layer, "ffn_gate_shexp.weight"));
    moe.up_shared = require(model, layer_name(layer, "ffn_up_shexp.weight"));
    moe.down_shared = require(model, layer_name(layer, "ffn_down_shexp.weight"));

    require_shape(moe.router, plan.hidden_dim, plan.n_experts, "ffn_gate_inp.weight");
    require_shape(moe.router_shared, plan.hidden_dim, 1, "ffn_gate_inp_shexp.weight");
    if (moe.gate_exps.cols != plan.hidden_dim || moe.gate_exps.experts != plan.n_experts)
      throw std::runtime_error("cuda backend: routed expert stack is inconsistent");
    if (moe.up_exps.cols != moe.gate_exps.cols || moe.up_exps.rows != moe.gate_exps.rows ||
        moe.down_exps.cols != moe.gate_exps.rows || moe.down_exps.rows != moe.gate_exps.cols)
      throw std::runtime_error("cuda backend: routed expert MLP shapes are inconsistent");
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

    if (layer == plan.ple_layer && plan.ple_heads > 0) {
      CudaPlePlan& ple = entry.ple;
      ple.key = require(model, layer_name(layer, "ple_key.weight"));
      ple.value = require(model, layer_name(layer, "ple_value.weight"));
      ple.norm_key = require(model, layer_name(layer, "ple_norm_key.weight"));
      ple.norm_query = require(model, layer_name(layer, "ple_norm_query.weight"));
      ple.norm_conv = require(model, layer_name(layer, "ple_norm_conv.weight"));
      ple.conv = require(model, layer_name(layer, "ple_conv1d.weight"));
      require_shape(ple.key, plan.hidden_dim, plan.hc_dim, "ple_key.weight");
      require_shape(ple.value, plan.hidden_dim, plan.hidden_dim, "ple_value.weight");
      require_at_least(ple.norm_key, plan.hc_dim, "ple_norm_key.weight");
      require_at_least(ple.norm_query, plan.hc_dim, "ple_norm_query.weight");
      require_at_least(ple.norm_conv, plan.hc_dim, "ple_norm_conv.weight");
      require_shape(ple.conv, plan.ple_conv_kernel, plan.hc_dim, "ple_conv1d.weight");
    }
  }
  return plan;
}

}  // namespace engine
