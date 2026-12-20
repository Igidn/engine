#include <atomic>
#include <chrono>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <httplib.h>

#include "../support/gguf_builder.h"
#include "api/json.h"
#include "config/engine_config.h"
#include "engine/engine.h"
#include "executor/executor.h"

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
                      << ": expected throw: " #expr "\n";                     \
            ++failures;                                                        \
        }                                                                      \
    } while (0)

void write_model(const std::filesystem::path& dir) {
    test_support::GgufBuilder builder;
    builder.meta_string("general.architecture", "qwen4")
        .meta_u32("qwen4.block_count", 4)
        .meta_u32("qwen4.attention.head_count", 16)
        .meta_u32("qwen4.attention.head_count_kv", 2)
        .meta_u32("qwen4.attention.key_length", 256)
        .meta_u32("qwen4.embedding_length", 2560);
    builder.meta_string_array("tokenizer.ggml.tokens",
                              {"a", "b", "c", "d", "<s>", "<|user|>", "<|assistant|>", "hi", " "});
    builder.meta_string("tokenizer.chat_template",
                        "{% for m in messages %}{{ m['content'] }}{% endfor %}");
    for (std::uint32_t layer = 0; layer < 4; ++layer) {
        const std::string base = "blk." + std::to_string(layer) + ".";
        if (layer == 3) {
            builder.tensor(base + "attn_k.weight", {256, 256}, engine::GgufType::Q8_0)
                .tensor(base + "indexer.q.weight", {128, 256}, engine::GgufType::Q4_0);
        } else {
            builder.tensor(base + "ssm_conv1d.weight", {512, 4}, engine::GgufType::Q4_0)
                .tensor(base + "ssm_a.weight", {32}, engine::GgufType::F32);
        }
    }
    builder.tensor("token_embd.weight", {2560, 100}, engine::GgufType::Q4_0);
    builder.write(dir / "model.gguf");
}

engine::EngineConfig test_config(const std::filesystem::path& model_dir) {
    engine::EngineConfig config;
    config.model_path = model_dir.string();
    config.kv_tier = engine::KvTier::Ram;
    config.gpu_pool_tokens = 128;
    config.host_pool_bytes = 4 * 1024 * 1024;
    config.max_logical_ctx = 256;
    config.chunked_prefill_tokens = 512;
    config.api_port = 0;
    return config;
}

class ToyLayerOps : public engine::LayerOps {
public:
    void gdn_layer(engine::LayerContext&) override {}
    std::vector<engine::IndexerSelection> qsa_layer(engine::LayerContext& ctx) override {
        std::vector<engine::IndexerSelection> selections;
        for (std::size_t token = 0; token < ctx.tokens.size(); ++token) {
            engine::IndexerSelection selection;
            selection.layer = ctx.layer;
            selection.partial_block = 0;
            selections.push_back(selection);
        }
        return selections;
    }
    void moe(engine::LayerContext&) override {}
    void lm_head(engine::Sequence&, engine::TokenId last,
                 std::vector<float>& logits) override {
        logits.assign(8, 0.0f);
        logits[static_cast<std::size_t>(last) % logits.size()] = 1.0f;
    }
};

void test_drive_steps() {
    const test_support::TempDir dir;
    write_model(dir.path);
    engine::Engine engine(test_config(dir.path));
    engine.set_layer_ops(std::make_unique<ToyLayerOps>());
    engine.initialize();
    CHECK(engine.initialized());
    CHECK(engine.config().model_path == dir.path.string());
    CHECK(!engine.step_once());  // nothing submitted yet

    const engine::SeqId seq = engine.generation_service().submit({{0, 1}, 2});
    int guard = 0;
    while (!engine.scheduler().finished(seq) && guard++ < 100) engine.step_once();
    CHECK(engine.scheduler().finished(seq));
    CHECK(engine.scheduler().generated(seq).size() == 2);
    if (guard >= 100) return;

    const std::vector<engine::TokenId> generated = engine.scheduler().generated(seq);
    std::vector<engine::TokenId> streamed;
    for (;;) {
        const engine::GenerationService::Update update =
            engine.generation_service().next(seq);
        streamed.insert(streamed.end(), update.tokens.begin(), update.tokens.end());
        if (update.finished) break;
    }
    CHECK(streamed == generated);
}

void test_generate_trace() {
    const test_support::TempDir dir;
    write_model(dir.path);
    engine::Engine engine(test_config(dir.path));
    engine.set_layer_ops(std::make_unique<ToyLayerOps>());
    engine.initialize();

    const std::vector<engine::TokenId> prompt{0, 1};
    const engine::GenerationTrace trace = engine.generate(prompt, 2);
    CHECK(trace.tokens.size() == 2);
    CHECK(trace.logits.size() == trace.tokens.size());
    for (const auto& row : trace.logits) CHECK(row.size() == 8);
    CHECK(engine.tokenizer().vocab_size() > 0);

    bool threw = false;
    try {
        const std::vector<engine::TokenId> empty;
        engine.generate(empty, 1);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);
    threw = false;
    try {
        const std::vector<engine::TokenId> one{0};
        engine.generate(one, 0);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);
}

void test_api_roundtrip() {
    const test_support::TempDir dir;
    write_model(dir.path);
    engine::Engine engine(test_config(dir.path));
    engine.set_layer_ops(std::make_unique<ToyLayerOps>());
    engine.initialize();
    CHECK(engine.start_api());
    CHECK(engine.api_port() != 0);

    std::atomic<bool> stop{false};
    std::thread driver([&] {
        while (!stop) {
            if (!engine.step_once()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    });

    httplib::Client client("127.0.0.1", engine.api_port());
    client.set_read_timeout(20, 0);
    const auto response = client.Post("/v1/completions", R"({"prompt":"ab","max_tokens":2})",
                                      "application/json");
    CHECK(response && response->status == 200);
    if (response && response->status == 200) {
        const engine::JsonValue body = engine::parse_json(response->body);
        CHECK(body.at("usage").at("completion_tokens").as_number() == 2);
        CHECK(!body.at("choices").as_array()[0].at("text").as_string().empty());
    }
    const auto health = client.Get("/health");
    CHECK(health && health->status == 200);

    stop = true;
    driver.join();
}

void test_run_and_stop() {
    const test_support::TempDir dir;
    write_model(dir.path);
    engine::Engine engine(test_config(dir.path));
    engine.set_layer_ops(std::make_unique<ToyLayerOps>());

    std::exception_ptr error;
    std::thread loop([&] {
        try {
            engine.run();
        } catch (...) {
            error = std::current_exception();
        }
    });
    for (int i = 0; i < 2000 && engine.api_port() == 0; ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    CHECK(engine.api_port() != 0);
    engine.stop();
    loop.join();
    if (error) std::rethrow_exception(error);
}

void test_startup_errors() {
    const test_support::TempDir dir;
    write_model(dir.path);

    {  // Missing model path.
        engine::Engine engine(engine::EngineConfig{});
        CHECK_THROWS(engine.initialize());
    }
    {  // Host pool smaller than one KV block.
        engine::EngineConfig config = test_config(dir.path);
        config.host_pool_bytes = 1024;
        engine::Engine engine(config);
        CHECK_THROWS(engine.initialize());
    }
    {  // Unsupported NVMe tier on this hardware.
        engine::EngineConfig config = test_config(dir.path);
        config.kv_tier = engine::KvTier::Nvme;
        engine::Engine engine(config);
        CHECK_THROWS(engine.initialize());
    }
#if !defined(ENGINE_HAS_CUDA) || !ENGINE_HAS_CUDA
    {  // No compute backend (CUDA builds auto-install the CUDA backend).
        engine::Engine engine(test_config(dir.path));
        engine.initialize();
        CHECK_THROWS(engine.step_once());
        CHECK_THROWS(engine.run());
    }
#endif
}

}  // namespace

int main() {
    test_drive_steps();
    test_generate_trace();
    test_api_roundtrip();
    test_run_and_stop();
    test_startup_errors();
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "all engine checks passed\n";
    return 0;
}
