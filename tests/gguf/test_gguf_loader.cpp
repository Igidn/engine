#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "../support/gguf_builder.h"
#include "gguf/gguf_loader.h"

namespace {

using test_support::GgufBuilder;
using test_support::TempDir;

int failures = 0;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << ": " #cond \
                      << "\n";                                                 \
            ++failures;                                                        \
        }                                                                      \
    } while (0)

#define CHECK_THROWS(expr)                                                     \
    do {                                                                       \
        bool threw = false;                                                    \
        try {                                                                  \
            expr;                                                              \
        } catch (const std::exception&) {                                       \
            threw = true;                                                      \
        }                                                                      \
        if (!threw) {                                                          \
            std::cerr << "FAIL " << __FILE__ << ":" << __LINE__                \
                      << ": expected throw: " #expr "\n";                      \
            ++failures;                                                        \
        }                                                                      \
    } while (0)

GgufBuilder model_builder(std::uint32_t layers) {
    constexpr std::string_view kArch = "qwen4";
    const std::string prefix(kArch);
    GgufBuilder builder;
    builder.meta_string("general.architecture", prefix)
        .meta_u32(prefix + ".block_count", layers)
        .meta_u32(prefix + ".attention.head_count", 16)
        .meta_u32(prefix + ".attention.head_count_kv", 2)
        .meta_u32(prefix + ".attention.key_length", 256)
        .meta_u32(prefix + ".indexer.head_count", 4)
        .meta_u32(prefix + ".indexer.head_count_kv", 1)
        .meta_u32(prefix + ".indexer.key_length", 128)
        .meta_u32(prefix + ".expert_count", 256)
        .meta_u32(prefix + ".expert_used_count", 8)
        .meta_u32(prefix + ".expert_shared_count", 1)
        .meta_u32(prefix + ".embedding_length", 2560)
        .meta_u32(prefix + ".vocab_size", 100);
    for (std::uint32_t layer = 0; layer < layers; ++layer) {
        const std::string base = "blk." + std::to_string(layer) + ".";
        if (layer % 4 == 3) {
            builder.tensor(base + "attn_k.weight", {256, 256}, engine::GgufType::Q8_0)
                .tensor(base + "indexer.q.weight", {128, 256}, engine::GgufType::Q4_0);
        } else {
            builder.tensor(base + "ssm_conv1d.weight", {512, 4}, engine::GgufType::Q4_0)
                .tensor(base + "ssm_a.weight", {32}, engine::GgufType::F32);
        }
    }
    builder.tensor("token_embd.weight", {2560, 100}, engine::GgufType::Q4_0);
    return builder;
}

void test_model_inventory() {
    TempDir dir;
    model_builder(8).write(dir.path / "model.gguf");
    engine::LoadedModel model = engine::load_model(dir.path);
    const engine::ModelDesc& desc = model.desc();

    CHECK(desc.n_layers == 8);
    CHECK(desc.q_heads == 16);
    CHECK(desc.kv_heads == 2);
    CHECK(desc.head_dim == 256);
    CHECK(desc.indexer.q_heads == 4);
    CHECK(desc.indexer.kv_heads == 1);
    CHECK(desc.indexer.dim == 128);
    CHECK(desc.indexer.block_tokens == engine::kIndexerBlockTokens);
    CHECK(desc.indexer.top_blocks == engine::kTopIndexerBlocks);
    CHECK(desc.n_experts == 256);
    CHECK(desc.top_k == 8);
    CHECK(desc.shared_expert == 1);
    CHECK(desc.hidden_dim == 2560);
    CHECK(desc.vocab_size == 100);
    CHECK(!desc.mtp_present);
    CHECK((desc.qsa_layers == std::vector<engine::LayerId>{3, 7}));
    CHECK((desc.gdn_layers ==
           std::vector<engine::LayerId>{0, 1, 2, 4, 5, 6}));
    CHECK(desc.is_qsa(3));
    CHECK(desc.is_gdn(2));
    CHECK(!desc.is_qsa(2));

    const engine::TensorView* tensor = model.find("blk.3.attn_k.weight");
    CHECK(tensor != nullptr);
    if (tensor != nullptr) {
        CHECK(tensor->file_id == 0);
        CHECK(tensor->quant_type == engine::GgufType::Q8_0);
        CHECK(tensor->data != nullptr);
        CHECK(tensor->elements() == 256 * 256);
        CHECK(tensor->shape.size() == 2);
    }
    CHECK(model.find("missing.weight") == nullptr);
    CHECK(model.ngram_path().empty());
    CHECK(model.shard_paths().size() == 1);

    const engine::QuantInventory summary = engine::inventory(model);
    CHECK(summary.tensor_count.at(engine::GgufType::Q8_0) == 2);
    CHECK(summary.tensor_count.at(engine::GgufType::Q4_0) == 9);
    CHECK(summary.tensor_count.at(engine::GgufType::F32) == 6);
    CHECK(summary.element_count.at(engine::GgufType::Q8_0) == 2ULL * 256 * 256);

    const std::string report = engine::format_inventory(model);
    CHECK(report.find("blk.3.attn_k.weight\tq8_0\t[256, 256]") != std::string::npos);
    CHECK(report.find("# type q4_0: 9 tensors") != std::string::npos);
}

void test_split_ordering() {
    TempDir dir;
    GgufBuilder second;
    second.meta_u32("split.no", 1)
        .tensor("extra.weight", {32}, engine::GgufType::F32);
    second.write(dir.path / "aaa-first-by-name.gguf");

    GgufBuilder first = model_builder(4);
    first.meta_u32("split.no", 0);
    first.write(dir.path / "zzz-second-by-name.gguf");

    engine::LoadedModel model = engine::load_model(dir.path);
    CHECK(model.shard_paths().size() == 2);
    CHECK(model.shard_paths()[0].filename() == "zzz-second-by-name.gguf");
    const engine::TensorView* embedding = model.find("token_embd.weight");
    CHECK(embedding != nullptr);
    if (embedding != nullptr) CHECK(embedding->file_id == 0);
    const engine::TensorView* extra = model.find("extra.weight");
    CHECK(extra != nullptr);
    if (extra != nullptr) CHECK(extra->file_id == 1);
}

void test_ngram_file_is_not_weights() {
    TempDir dir;
    model_builder(4).write(dir.path / "model.gguf");
    GgufBuilder ngram;
    ngram.tensor("ngram_table.weight", {100, 32}, engine::GgufType::IQ4_NL);
    ngram.write(dir.path / "ngram.gguf");

    engine::LoadedModel model = engine::load_model(dir.path);
    CHECK(model.ngram_path() == dir.path / "ngram.gguf");
    CHECK(model.find("ngram_table.weight") == nullptr);
    CHECK(model.shard_paths().size() == 1);
}

void test_layer_types_metadata() {
    TempDir dir;
    GgufBuilder builder;
    const std::string prefix = "qwen4";
    builder.meta_string("general.architecture", prefix)
        .meta_u32(prefix + ".block_count", 4)
        .meta_string_array(prefix + ".layer_types", {"gdn", "gdn", "gdn", "qsa"});
    for (std::uint32_t layer = 0; layer < 4; ++layer) {
        const std::string base = "blk." + std::to_string(layer) + ".";
        if (layer == 3)
            builder.tensor(base + "attn_k.weight", {8, 8}, engine::GgufType::Q8_0);
        else
            builder.tensor(base + "ssm_a.weight", {8}, engine::GgufType::F32);
    }
    builder.write(dir.path / "model.gguf");

    engine::LoadedModel model = engine::load_model(dir.path);
    CHECK((model.desc().qsa_layers == std::vector<engine::LayerId>{3}));
    CHECK((model.desc().gdn_layers == std::vector<engine::LayerId>{0, 1, 2}));
}

void test_mtp_detection() {
    TempDir dir;
    GgufBuilder builder = model_builder(4);
    builder.meta_bool("qwen4.mtp", true);
    builder.write(dir.path / "model.gguf");
    CHECK(engine::load_model(dir.path).desc().mtp_present);

    TempDir tensor_dir;
    GgufBuilder tensor_builder = model_builder(4);
    tensor_builder.tensor("mtp.fc.weight", {8, 8}, engine::GgufType::F16);
    tensor_builder.write(tensor_dir.path / "model.gguf");
    CHECK(engine::load_model(tensor_dir.path).desc().mtp_present);
}

void test_errors() {
    {  // No GGUF files.
        TempDir dir;
        CHECK_THROWS(engine::load_model(dir.path));
    }
    {  // Bad magic.
        TempDir dir;
        std::ofstream out(dir.path / "bad.gguf", std::ios::binary);
        out << "not a gguf file";
        CHECK_THROWS(engine::load_model(dir.path));
    }
    {  // Truncated header.
        TempDir dir;
        model_builder(4).write(dir.path / "model.gguf");
        std::filesystem::resize_file(dir.path / "model.gguf", 12);
        CHECK_THROWS(engine::load_model(dir.path));
    }
    {  // Duplicate tensor across shards.
        TempDir dir;
        model_builder(4).write(dir.path / "one.gguf");
        GgufBuilder extra;
        extra.tensor("token_embd.weight", {8, 8}, engine::GgufType::F16);
        extra.write(dir.path / "two.gguf");
        CHECK_THROWS(engine::load_model(dir.path));
    }
    {  // One layer with both GDN and QSA tensors.
        TempDir dir;
        GgufBuilder builder;
        builder.meta_string("general.architecture", "qwen4")
            .meta_u32("qwen4.block_count", 2)
            .tensor("blk.0.ssm_a.weight", {8}, engine::GgufType::F32)
            .tensor("blk.0.attn_k.weight", {8, 8}, engine::GgufType::Q8_0);
        builder.write(dir.path / "model.gguf");
        CHECK_THROWS(engine::load_model(dir.path));
    }
    {  // Metadata and tensor evidence disagree.
        TempDir dir;
        GgufBuilder builder;
        builder.meta_string("general.architecture", "qwen4")
            .meta_u32("qwen4.block_count", 2)
            .meta_string_array("qwen4.layer_types", {"qsa", "gdn"})
            .tensor("blk.0.ssm_a.weight", {8}, engine::GgufType::F32)
            .tensor("blk.1.ssm_a.weight", {8}, engine::GgufType::F32);
        builder.write(dir.path / "model.gguf");
        CHECK_THROWS(engine::load_model(dir.path));
    }
    {  // layer_types length mismatch.
        TempDir dir;
        GgufBuilder builder;
        builder.meta_string("general.architecture", "qwen4")
            .meta_u32("qwen4.block_count", 4)
            .meta_string_array("qwen4.layer_types", {"gdn", "qsa"});
        builder.write(dir.path / "model.gguf");
        CHECK_THROWS(engine::load_model(dir.path));
    }
    {  // Split shards must be numbered contiguously from zero.
        TempDir dir;
        GgufBuilder shard;
        shard.meta_u32("split.no", 3).tensor("blk.0.ssm_a.weight", {8}, engine::GgufType::F32);
        shard.write(dir.path / "shard.gguf");
        CHECK_THROWS(engine::load_model(dir.path));
    }
}

}  // namespace

int main() {
    test_model_inventory();
    test_split_ordering();
    test_ngram_file_is_not_weights();
    test_layer_types_metadata();
    test_mtp_detection();
    test_errors();
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "all gguf loader checks passed\n";
    return 0;
}
