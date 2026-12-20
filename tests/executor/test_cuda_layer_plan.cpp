#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>

#include "../support/gguf_builder.h"
#include "executor/cuda_layer_ops.h"
#include "gguf/gguf_loader.h"

namespace {

int failures = 0;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << ": " #cond \
                      << "\n";                                                 \
            ++failures;                                                        \
        }                                                                      \
    } while (0)

constexpr std::uint64_t kHidden = 64;
constexpr std::uint64_t kVocab = 100;
constexpr std::uint64_t kHc = 2;
constexpr std::uint64_t kHcDim = kHc * kHidden;
constexpr std::uint64_t kHcLowRank = 8;
constexpr std::uint64_t kQHeads = 4;
constexpr std::uint64_t kKvHeads = 2;
constexpr std::uint64_t kHeadDim = 8;
constexpr std::uint64_t kExperts = 4;
constexpr std::uint64_t kExpertFf = 16;
constexpr std::uint64_t kSharedFf = 8;
constexpr std::uint64_t kValueHeads = 2;
constexpr std::uint64_t kKeyHeads = 2;
constexpr std::uint64_t kHeadVDim = 4;
constexpr std::uint64_t kConvKernel = 4;
constexpr std::uint64_t kConvChannels = 2 * kKeyHeads * kHeadVDim + kValueHeads * kHeadVDim;
constexpr std::uint64_t kPleHeads = 2;
constexpr std::uint64_t kPleHeadDim = 4;

struct ModelOptions {
    bool complete = true;
    bool bad_attention_shape = false;
};

test_support::GgufBuilder model_builder(const ModelOptions& options) {
    test_support::GgufBuilder builder;
    builder.meta_string("general.architecture", "qwen4exp")
        .meta_u32("qwen4exp.block_count", 4)
        .meta_u32("qwen4exp.embedding_length", static_cast<std::uint32_t>(kHidden))
        .meta_u32("qwen4exp.attention.head_count", static_cast<std::uint32_t>(kQHeads))
        .meta_u32("qwen4exp.attention.head_count_kv", static_cast<std::uint32_t>(kKvHeads))
        .meta_u32("qwen4exp.attention.key_length", static_cast<std::uint32_t>(kHeadDim))
        .meta_u32("qwen4exp.attention.indexer.head_count", 2)
        .meta_u32("qwen4exp.attention.indexer.key_length", 4)
        .meta_u32("qwen4exp.attention.indexer.top_k", 8)
        .meta_u32("qwen4exp.attention.compress_ratios", 0)
        .meta_u32("qwen4exp.expert_count", static_cast<std::uint32_t>(kExperts))
        .meta_u32("qwen4exp.expert_used_count", 2)
        .meta_u32("qwen4exp.ssm.time_step_rank", static_cast<std::uint32_t>(kValueHeads))
        .meta_u32("qwen4exp.ssm.group_count", static_cast<std::uint32_t>(kKeyHeads))
        .meta_u32("qwen4exp.ssm.state_size", static_cast<std::uint32_t>(kHeadVDim))
        .meta_u32("qwen4exp.ssm.inner_size", static_cast<std::uint32_t>(kValueHeads * kHeadVDim))
        .meta_u32("qwen4exp.ssm.conv_kernel", static_cast<std::uint32_t>(kConvKernel))
        .meta_u32("qwen4exp.hyper_connection.count", static_cast<std::uint32_t>(kHc))
        .meta_u32("qwen4exp.hyper_connection.low_rank", static_cast<std::uint32_t>(kHcLowRank))
        .meta_u32("qwen4exp.embedding_length_per_layer_input", static_cast<std::uint32_t>(kPleHeadDim))
        .meta_u32("qwen4exp.ple.ngram_size", 3)
        .meta_u32("qwen4exp.ple.heads_per_ngram", 1)
        .meta_u32("qwen4exp.ple.conv_kernel", 4)
        .meta_u32_array("qwen4exp.ple.layers", {1});

    builder.tensor("token_embd.weight", {kHidden, kVocab}, engine::GgufType::Q4_0)
        .tensor("output.weight", {kHidden, kVocab}, engine::GgufType::Q4_0)
        .tensor("per_layer_token_embd.weight", {kPleHeadDim, 64}, engine::GgufType::IQ4_NL)
        .tensor("output_hc_norm.weight", {kHcDim}, engine::GgufType::F32)
        .tensor("output_hc_down.weight", {kHcDim, kHcLowRank}, engine::GgufType::Q8_0)
        .tensor("output_hc_up.weight", {kHcLowRank, kHcDim}, engine::GgufType::Q8_0);

    const std::uint64_t q_dim = kQHeads * kHeadDim;
    const std::uint64_t kv_dim = kKvHeads * kHeadDim;
    const std::uint64_t value_dim = kValueHeads * kHeadVDim;
    const std::uint64_t key_dim = kKeyHeads * kHeadVDim;

    for (std::uint32_t layer = 0; layer < 4; ++layer) {
        const std::string base = "blk." + std::to_string(layer) + ".";
        for (const char* side : {"hc_attn", "hc_ffn"}) {
            const std::string hc = base + side;
            builder.tensor(hc + "_norm.weight", {kHcDim}, engine::GgufType::F32)
                .tensor(hc + "_down_inject.weight", {kHcDim, kHcLowRank + kHc},
                        engine::GgufType::Q8_0)
                .tensor(hc + "_up.weight", {kHcLowRank, kHcDim}, engine::GgufType::Q8_0);
        }
        if (layer % 4 == 3) {
            builder
                .tensor(base + "attn_q.weight",
                        {kHidden, options.bad_attention_shape ? q_dim : 2 * q_dim},
                        engine::GgufType::Q8_0)
                .tensor(base + "attn_k.weight", {kHidden, kv_dim}, engine::GgufType::Q8_0)
                .tensor(base + "attn_v.weight", {kHidden, kv_dim}, engine::GgufType::Q8_0)
                .tensor(base + "attn_output.weight", {q_dim, kHidden}, engine::GgufType::Q8_0)
                .tensor(base + "attn_q_norm.weight", {kHeadDim}, engine::GgufType::F32)
                .tensor(base + "attn_k_norm.weight", {kHeadDim}, engine::GgufType::F32)
                .tensor(base + "indexer.q_proj.weight", {kHidden, 2 * 4}, engine::GgufType::BF16)
                .tensor(base + "indexer.k_proj.weight", {kHidden, 4}, engine::GgufType::BF16)
                .tensor(base + "indexer.q_norm.weight", {4}, engine::GgufType::F32)
                .tensor(base + "indexer.k_norm.weight", {4}, engine::GgufType::F32);
        } else {
            builder
                .tensor(base + "attn_qkv_gate.weight",
                        {kHidden, 2 * key_dim + 2 * value_dim}, engine::GgufType::Q8_0)
                .tensor(base + "ssm_beta_alpha.weight", {kHidden, 2 * kValueHeads},
                        engine::GgufType::Q8_0)
                .tensor(base + "ssm_conv1d.weight", {kConvKernel, kConvChannels},
                        engine::GgufType::F32)
                .tensor(base + "ssm_dt.bias", {kValueHeads}, engine::GgufType::F32)
                .tensor(base + "ssm_a", {kValueHeads}, engine::GgufType::F32)
                .tensor(base + "ssm_norm.weight", {kHeadVDim}, engine::GgufType::F32)
                .tensor(base + "ssm_out.weight", {value_dim, kHidden}, engine::GgufType::Q8_0);
        }
        builder
            .tensor(base + "ffn_gate_inp.weight", {kHidden, kExperts}, engine::GgufType::F32)
            .tensor(base + "ffn_gate_inp_shexp.weight", {kHidden}, engine::GgufType::F32)
            .tensor(base + "ffn_gate_exps.weight", {kHidden, kExpertFf, kExperts},
                    engine::GgufType::Q8_0)
            .tensor(base + "ffn_down_exps.weight", {kExpertFf, kHidden, kExperts},
                    engine::GgufType::Q8_0)
            .tensor(base + "ffn_gate_shexp.weight", {kHidden, kSharedFf},
                    engine::GgufType::Q8_0)
            .tensor(base + "ffn_up_shexp.weight", {kHidden, kSharedFf},
                    engine::GgufType::Q8_0)
            .tensor(base + "ffn_down_shexp.weight", {kSharedFf, kHidden},
                    engine::GgufType::Q8_0);
        if (options.complete || layer != 2) {
            builder.tensor(base + "ffn_up_exps.weight", {kHidden, kExpertFf, kExperts},
                           engine::GgufType::Q8_0);
        }
        if (layer == 1) {
            builder
                .tensor(base + "ple_key.weight", {kHidden, kHcDim}, engine::GgufType::BF16)
                .tensor(base + "ple_value.weight", {kHidden, kHidden}, engine::GgufType::BF16)
                .tensor(base + "ple_norm_key.weight", {kHcDim}, engine::GgufType::F32)
                .tensor(base + "ple_norm_query.weight", {kHcDim}, engine::GgufType::F32)
                .tensor(base + "ple_norm_conv.weight", {kHcDim}, engine::GgufType::F32)
                .tensor(base + "ple_conv1d.weight", {4, kHcDim}, engine::GgufType::BF16);
        }
    }
    return builder;
}

void write_model(const test_support::TempDir& dir, const ModelOptions& options) {
    test_support::GgufBuilder builder = model_builder(options);
    builder.write(dir.path / "model.gguf");
}

void test_plan_resolution() {
    const test_support::TempDir dir;
    write_model(dir, {});
    const engine::LoadedModel model = engine::load_model(dir.path);
    const engine::CudaModelPlan plan = engine::build_cuda_model_plan(model);

    CHECK(plan.hidden_dim == kHidden);
    CHECK(plan.vocab_size == kVocab);
    CHECK(plan.hc == kHc);
    CHECK(plan.hc_dim == kHcDim);
    CHECK(plan.hc_low_rank == kHcLowRank);
    CHECK(plan.q_heads == kQHeads);
    CHECK(plan.kv_heads == kKvHeads);
    CHECK(plan.head_dim == kHeadDim);
    CHECK(plan.value_heads == kValueHeads);
    CHECK(plan.key_heads == kKeyHeads);
    CHECK(plan.head_v_dim == kHeadVDim);
    CHECK(plan.conv_channels == kConvChannels);
    CHECK(plan.conv_kernel == kConvKernel);
    CHECK(plan.n_experts == kExperts);
    CHECK(plan.top_k == 2);
    CHECK(plan.expert_ff == kExpertFf);
    CHECK(plan.shared_ff == kSharedFf);
    CHECK(plan.ple_heads == kPleHeads);
    CHECK(plan.ple_head_dim == kPleHeadDim);
    CHECK(plan.ple_layer == 1);
    CHECK(plan.trunk_layers == 4);
    CHECK(!plan.has_mtp);
    CHECK(plan.output_hc.down_inject.rows == kHcLowRank);

    CHECK(plan.layers.size() == 4);
    CHECK(plan.layer(0).kind == engine::LayerKind::Gdn);
    CHECK(plan.layer(3).kind == engine::LayerKind::Qsa);
    CHECK(plan.layer(0).gdn.wqkv_z.rows == 2 * kKeyHeads * kHeadVDim + 2 * kValueHeads * kHeadVDim);
    CHECK(plan.layer(3).attention.wq.rows == 2 * kQHeads * kHeadDim);
    CHECK(plan.layer(3).attention.indexer_q_proj.rows == 2 * 4);
    CHECK(plan.layer(1).ple.key.valid());
    CHECK(!plan.layer(0).ple.key.valid());
    CHECK(plan.layer(0).attn_hc.down_inject.cols == kHcDim);
    CHECK(plan.layer(0).moe.gate_exps.experts == kExperts);
}

void test_missing_and_bad_shapes() {
    {  // Missing tensor is named.
        const test_support::TempDir dir;
        write_model(dir, {.complete = false});
        const engine::LoadedModel model = engine::load_model(dir.path);
        std::string message;
        try {
            (void)engine::build_cuda_model_plan(model);
        } catch (const std::runtime_error& error) {
            message = error.what();
        }
        CHECK(message.find("blk.2.ffn_up_exps.weight") != std::string::npos);
    }
    {  // Fused QKV width must hold q and gate per head.
        const test_support::TempDir dir;
        write_model(dir, {.bad_attention_shape = true});
        const engine::LoadedModel model = engine::load_model(dir.path);
        bool threw = false;
        try {
            (void)engine::build_cuda_model_plan(model);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw);
    }
}

}  // namespace

int main() {
    test_plan_resolution();
    test_missing_and_bad_shapes();
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "all CUDA layer plan checks passed\n";
    return 0;
}
