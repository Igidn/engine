// Loads a GGUF snapshot and prints the CUDA model plan: geometry, layer kinds
// and which per-layer weight families resolved. Used to validate the plan
// against a real model before running the backend.

#include <cstdint>
#include <iostream>
#include <string>

#include "executor/cuda_layer_ops.h"
#include "gguf/gguf_loader.h"

namespace {

const char* kind_name(engine::LayerKind kind) {
  return kind == engine::LayerKind::Qsa ? "qsa" : "gdn";
}

const char* present(const engine::WeightBinding& binding) {
  return binding.valid() ? "yes" : "no";
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: model_plan <split-dir>\n";
    return 1;
  }
  try {
    const engine::LoadedModel model = engine::load_model(argv[1]);
    const engine::CudaModelPlan plan = engine::build_cuda_model_plan(model);
    std::cout << "hidden " << plan.hidden_dim << " vocab " << plan.vocab_size
              << " hc " << plan.hc << " hc_dim " << plan.hc_dim
              << " hc_low_rank " << plan.hc_low_rank << "\n";
    std::cout << "q_heads " << plan.q_heads << " kv_heads " << plan.kv_heads
              << " head_dim " << plan.head_dim << " indexer " << plan.indexer_heads
              << "x" << plan.indexer_dim << " top_k " << plan.indexer_top_k
              << " compress " << plan.compress_ratio << "\n";
    std::cout << "value_heads " << plan.value_heads << " key_heads " << plan.key_heads
              << " head_v_dim " << plan.head_v_dim << " conv " << plan.conv_kernel
              << "x" << plan.conv_channels << "\n";
    std::cout << "experts " << plan.n_experts << " top_k " << plan.top_k << " ff "
              << plan.expert_ff << " shared_ff " << plan.shared_ff << "\n";
    std::cout << "ple heads " << plan.ple_heads << " head_dim " << plan.ple_head_dim
              << " conv " << plan.ple_conv_kernel << " ngram " << plan.ple_ngram
              << " layer " << plan.ple_layer << "\n";
    std::cout << "trunk_layers " << plan.trunk_layers << " has_mtp " << plan.has_mtp
              << " mtp_layer " << plan.mtp_layer << " rope_dims " << plan.rope_dims
              << " sections";
    for (const std::uint32_t section : plan.rope_sections) std::cout << " " << section;
    std::cout << " theta " << plan.rope_theta << " eps " << plan.rms_epsilon << "\n";
    for (const engine::CudaLayerPlan& layer : plan.layers) {
      std::cout << "layer " << layer.layer << " " << kind_name(layer.kind)
                << " attn_hc " << present(layer.attn_hc.up)
                << " ffn_hc " << present(layer.ffn_hc.up)
                << " qsa " << present(layer.attention.wq)
                << " gdn " << present(layer.gdn.wqkv_z)
                << " ple " << present(layer.ple.key)
                << " moe " << present(layer.moe.gate_exps) << "\n";
    }
  } catch (const std::exception& error) {
    std::cerr << "model_plan: " << error.what() << "\n";
    return 1;
  }
  return 0;
}
