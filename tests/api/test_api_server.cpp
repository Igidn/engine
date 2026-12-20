#include <httplib.h>

#include <cstdint>
#include <deque>
#include <iostream>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <vector>

#include "api/json.h"
#include "api/server.h"
#include "tokenizer/tokenizer.h"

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

engine::GgufValue text_value(std::string text) {
    engine::GgufValue value;
    value.type = engine::GgufValueType::String;
    value.string_value = std::move(text);
    return value;
}

engine::GgufValue uint_value(std::uint64_t number) {
    engine::GgufValue value;
    value.type = engine::GgufValueType::Uint32;
    value.unsigned_value = number;
    return value;
}

engine::GgufValue array_value(engine::GgufValueType element,
                              std::vector<engine::GgufValue> items) {
    engine::GgufValue value;
    value.type = engine::GgufValueType::Array;
    value.element_type = element;
    value.array = std::move(items);
    return value;
}

engine::Tokenizer test_tokenizer() {
    std::map<std::string, engine::GgufValue> meta;
    std::vector<engine::GgufValue> tokens;
    for (const char* token : {"a", "b", "c", "d", "<|user|>", "<|assistant|>", "hi", " "})
        tokens.push_back(text_value(token));
    meta["tokenizer.ggml.tokens"] = array_value(engine::GgufValueType::String, tokens);
    std::vector<engine::GgufValue> types;
    for (const std::uint32_t type : {1u, 1u, 1u, 1u, 3u, 3u, 1u, 1u})
        types.push_back(uint_value(type));
    meta["tokenizer.ggml.token_type"] = array_value(engine::GgufValueType::Uint32, types);
    meta["tokenizer.chat_template"] = text_value(
        "{% for m in messages %}"
        "{% if m['role'] == 'user' %}<|user|>{% else %}<|assistant|>{% endif %}"
        "{{ m['content'] }}{% endfor %}");
    return engine::Tokenizer::from_metadata(meta);
}

using SeqId = engine::SeqId;

class FakeGenerationService : public engine::GenerationService {
public:
    SeqId submit(Request request) override {
        std::lock_guard<std::mutex> lock(mutex_);
        const SeqId id = next_++;
        last_seq_ = id;
        requests_[id] = std::move(request);
        updates_[id] = {Update{{2}, false}, Update{{3}, true}};
        return id;
    }
    Update next(SeqId seq) override {
        std::lock_guard<std::mutex> lock(mutex_);
        Update update = updates_.at(seq).front();
        updates_[seq].pop_front();
        return update;
    }
    void cancel(SeqId seq) override {
        std::lock_guard<std::mutex> lock(mutex_);
        cancelled_.insert(seq);
    }
    Health health() const override { return Health{1, 2, 0}; }

    std::vector<engine::TokenId> last_prompt() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return requests_.at(last_seq_).prompt;
    }
    std::uint32_t last_max_tokens() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return requests_.at(last_seq_).max_tokens;
    }

private:
    mutable std::mutex mutex_;
    SeqId next_ = 1;
    SeqId last_seq_ = 0;
    std::map<SeqId, Request> requests_;
    std::map<SeqId, std::deque<Update>> updates_;
    std::set<SeqId> cancelled_;
};

void test_endpoints() {
    FakeGenerationService service;
    const engine::Tokenizer tokenizer = test_tokenizer();
    engine::ApiServer server("test-model", service, tokenizer);
    CHECK(!server.running());
    CHECK(server.start(0));
    CHECK(server.running());
    const std::uint16_t port = server.port();
    CHECK(port != 0);

    httplib::Client client("127.0.0.1", port);
    client.set_read_timeout(10, 0);

    {  // health
        const auto response = client.Get("/health");
        CHECK(response && response->status == 200);
        if (response) {
            const auto body = engine::parse_json(response->body);
            CHECK(body.at("status").as_string() == "ok");
            CHECK(body.at("running").as_number() == 2);
        }
    }
    {  // models
        const auto response = client.Get("/v1/models");
        CHECK(response && response->status == 200);
        if (response) {
            const auto body = engine::parse_json(response->body);
            CHECK(body.at("data").as_array()[0].at("id").as_string() == "test-model");
        }
    }
    {  // non-streaming completion
        const auto response =
            client.Post("/v1/completions", R"({"prompt":"ab","max_tokens":2})",
                        "application/json");
        CHECK(response && response->status == 200);
        if (response) {
            const auto body = engine::parse_json(response->body);
            CHECK(body.at("object").as_string() == "text_completion");
            CHECK(body.at("choices").as_array()[0].at("text").as_string() == "cd");
            CHECK(body.at("usage").at("completion_tokens").as_number() == 2);
        }
        CHECK((service.last_prompt() == std::vector<engine::TokenId>{0, 1}));
        CHECK(service.last_max_tokens() == 2);
    }
    {  // streaming completion
        const auto response =
            client.Post("/v1/completions", R"({"prompt":"ab","stream":true})",
                        "application/json");
        CHECK(response && response->status == 200);
        if (response) {
            CHECK(response->body.find("data: ") != std::string::npos);
            CHECK(response->body.find("\"text\":\"c\"") != std::string::npos);
            CHECK(response->body.find("\"text\":\"d\"") != std::string::npos);
            CHECK(response->body.find("[DONE]") != std::string::npos);
        }
    }
    {  // chat: the prompt is the rendered template
        const auto response = client.Post(
            "/v1/chat/completions",
            R"({"messages":[{"role":"user","content":"hi"}]})", "application/json");
        CHECK(response && response->status == 200);
        if (response) {
            const auto body = engine::parse_json(response->body);
            CHECK(body.at("object").as_string() == "chat.completion");
            CHECK(body.at("choices").as_array()[0].at("message").at("content").as_string() ==
                  "cd");
        }
        const std::vector<engine::ChatMessage> messages{{"user", "hi"}};
        CHECK(service.last_prompt() == tokenizer.apply_chat_template(messages, true));
    }
    {  // streaming chat
        const auto response = client.Post(
            "/v1/chat/completions",
            R"({"messages":[{"role":"user","content":"hi"}],"stream":true})",
            "application/json");
        CHECK(response && response->status == 200);
        if (response) {
            CHECK(response->body.find("chat.completion.chunk") != std::string::npos);
            CHECK(response->body.find("[DONE]") != std::string::npos);
        }
    }
    {  // malformed body and missing fields
        const auto malformed = client.Post("/v1/completions", "{", "application/json");
        CHECK(malformed && malformed->status == 400);
        const auto missing =
            client.Post("/v1/completions", R"({"max_tokens":1})", "application/json");
        CHECK(missing && missing->status == 400);
        if (missing) {
            const auto body = engine::parse_json(missing->body);
            CHECK(body.at("error").at("message").as_string().find("prompt") !=
                  std::string::npos);
        }
    }
    {  // unknown route
        const auto response = client.Get("/nope");
        CHECK(response && response->status == 404);
    }

    server.stop();
    CHECK(!server.running());
}

}  // namespace

int main() {
    test_endpoints();
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "all API server checks passed\n";
    return 0;
}
