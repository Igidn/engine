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
constexpr std::uint64_t kQHeads = 4;
constexpr std::uint64_t kKvHeads = 2;
constexpr std::uint64_t kHeadDim = 8;
constexpr std::uint64_t kExperts = 4;
constexpr std::uint64_t kExpertFf = 16;
constexpr std::uint64_t kSharedFf = 8;

struct ModelOptions {
    bool complete = true;
    bool bad_ssm_k = false;
};

test_support::GgufBuilder model_builder(const ModelOptions& options) {
    test_support::GgufBuilder builder;
    builder.meta_string("general.architecture", "qwen4")
        .meta_u32("qwen4.block_count", 4)
        .meta_u32("qwen4.attention.head_count", static_cast<std::uint32_t>(kQHeads))
        .meta_u32("qwen4.attention.head_count_kv", static_cast<std::uint32_t>(kKvHeads))
        .meta_u32("qwen4.attention.key_length", static_cast<std::uint32_t>(kHeadDim))
        .meta_u32("qwen4.indexer.head_count", 2)
        .meta_u32("qwen4.indexer.key_length", 4)
        .meta_u32("qwen4.embedding_length", static_cast<std::uint32_t>(kHidden))
        .meta_u32("qwen4.expert_count", static_cast<std::uint32_t>(kExperts))
        .meta_u32("qwen4.expert_used_count", 2);

    builder.tensor("token_embd.weight", {kHidden, kVocab}, engine::GgufType::Q4_0)
        .tensor("output_norm.weight", {kHidden}, engine::GgufType::F32)
        .tensor("output.weight", {kHidden, kVocab}, engine::GgufType::Q4_0);

    const std::uint64_t q_dim = kQHeads * kHeadDim;
    const std::uint64_t kv_dim = kKvHeads * kHeadDim;
    const std::uint64_t gdn_dim = kKvHeads * kHeadDim;

    for (std::uint32_t layer = 0; layer < 4; ++layer) {
        const std::string base = "blk." + std::to_string(layer) + ".";
        builder.tensor(base + "attn_norm.weight", {kHidden}, engine::GgufType::F32)
            .tensor(base + "ffn_norm.weight", {kHidden}, engine::GgufType::F32);
        if (layer % 4 == 3) {
            builder.tensor(base + "attn_q.weight", {kHidden, q_dim}, engine::GgufType::Q4_0)
                .tensor(base + "attn_k.weight", {kHidden, kv_dim}, engine::GgufType::Q4_0)
                .tensor(base + "attn_v.weight", {kHidden, kv_dim}, engine::GgufType::Q4_0)
                .tensor(base + "attn_output.weight", {q_dim, kHidden},
                        engine::GgufType::Q4_0)
                .tensor(base + "indexer.q.weight", {kHidden, 2 * 4},
                        engine::GgufType::Q4_0);
        } else {
            builder
                .tensor(base + "ssm_q.weight", {kHidden, gdn_dim}, engine::GgufType::Q4_0)
                .tensor(base + "ssm_k.weight",
                        {kHidden, options.bad_ssm_k ? gdn_dim / 2 : gdn_dim},
                        engine::GgufType::Q4_0)
                .tensor(base + "ssm_v.weight", {kHidden, gdn_dim}, engine::GgufType::Q4_0)
                .tensor(base + "ssm_out.weight", {gdn_dim, kHidden}, engine::GgufType::Q4_0)
                .tensor(base + "ssm_a.weight", {kKvHeads}, engine::GgufType::F32)
                .tensor(base + "ssm_beta.weight", {kHidden, kKvHeads},
                        engine::GgufType::F32);
        }
        builder
            .tensor(base + "ffn_gate_inp.weight", {kHidden, kExperts}, engine::GgufType::F32)
            .tensor(base + "ffn_gate_exps.weight", {kHidden, kExpertFf, kExperts},
                    engine::GgufType::Q4_0)
            .tensor(base + "ffn_down_exps.weight", {kExpertFf, kHidden, kExperts},
                    engine::GgufType::Q4_0)
            .tensor(base + "ffn_gate_shexp.weight", {kHidden, kSharedFf},
                    engine::GgufType::Q4_0)
            .tensor(base + "ffn_up_shexp.weight", {kHidden, kSharedFf},
                    engine::GgufType::Q4_0)
            .tensor(base + "ffn_down_shexp.weight", {kSharedFf, kHidden},
                    engine::GgufType::Q4_0);
        if (options.complete || layer != 2)
            builder.tensor(base + "ffn_up_exps.weight", {kHidden, kExpertFf, kExperts},
                           engine::GgufType::Q4_0);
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
    CHECK(plan.q_heads == kQHeads);
    CHECK(plan.kv_heads == kKvHeads);
    CHECK(plan.head_dim == kHeadDim);
    CHECK(plan.q_dim() == kQHeads * kHeadDim);
    CHECK(plan.kv_dim() == kKvHeads * kHeadDim);
    CHECK(plan.gdn_heads == kKvHeads);
    CHECK(plan.gdn_dim_k == kHeadDim);
    CHECK(plan.gdn_dim_v == kHeadDim);
    CHECK(plan.n_experts == kExperts);
    CHECK(plan.top_k == 2);
    CHECK(plan.expert_ff == kExpertFf);
    CHECK(plan.shared_ff == kSharedFf);
    CHECK(plan.layers.size() == 4);
    CHECK(plan.layer(0).kind == engine::LayerKind::Gdn);
    CHECK(plan.layer(3).kind == engine::LayerKind::Qsa);
    CHECK(plan.layer(3).attention.wq.rows == kQHeads * kHeadDim);
    CHECK(plan.layer(0).gdn.wq.rows == kKvHeads * kHeadDim);
    CHECK(plan.layer(0).moe.gate_exps.experts == kExperts);
    CHECK(plan.output.tensor != nullptr);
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
    {  // Inconsistent GDN projection width.
        const test_support::TempDir dir;
        write_model(dir, {.bad_ssm_k = true});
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
