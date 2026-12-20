#include <cstdint>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "api/json.h"
#include "api/openai_handlers.h"
#include "api/streaming.h"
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

template <typename Fn>
int api_error_status(Fn&& fn) {
    try {
        fn();
    } catch (const engine::ApiError& error) {
        return error.status();
    } catch (...) {
        return -1;
    }
    return 0;
}

#define CHECK_API_ERROR(expr, expected) \
    CHECK(api_error_status([&] { expr; }) == (expected))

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
    for (const char* token : {"a", "b", "c", "d", "<s>", "<|user|>", "<|assistant|>", "hi", " "})
        tokens.push_back(text_value(token));
    meta["tokenizer.ggml.tokens"] = array_value(engine::GgufValueType::String, tokens);
    std::vector<engine::GgufValue> types;
    for (const std::uint32_t type : {1u, 1u, 1u, 1u, 3u, 3u, 3u, 1u, 1u})
        types.push_back(uint_value(type));
    meta["tokenizer.ggml.token_type"] = array_value(engine::GgufValueType::Uint32, types);
    meta["tokenizer.ggml.bos_token_id"] = uint_value(4);
    meta["tokenizer.chat_template"] = text_value(
        "{% for m in messages %}"
        "{% if m['role'] == 'user' %}<|user|>{% else %}<|assistant|>{% endif %}"
        "{{ m['content'] }}{% endfor %}");
    return engine::Tokenizer::from_metadata(meta);
}

void test_json() {
    const engine::JsonValue value = engine::parse_json(
        R"({"name":"x","n":3,"pi":3.5,"flag":true,"none":null,"list":[1,2,{"k":"v"}],"esc":"a\nb"})");
    CHECK(value.is_object());
    CHECK(value.at("name").as_string() == "x");
    CHECK(value.at("n").as_number() == 3.0);
    CHECK(value.at("pi").as_number() == 3.5);
    CHECK(value.at("flag").as_bool());
    CHECK(value.at("none").is_null());
    CHECK(value.at("list").as_array().size() == 3);
    CHECK(value.at("esc").as_string() == "a\nb");
    CHECK(value.find("missing") == nullptr);

    const std::string round_trip = engine::to_json(value);
    CHECK(engine::to_json(engine::parse_json(round_trip)) == round_trip);

    const engine::JsonValue unicode = engine::parse_json(R"("h\u00e9llo \ud83d\ude00")");
    CHECK(unicode.as_string() == "h\xc3\xa9llo \xf0\x9f\x98\x80");

    for (const char* bad : {"", "{", "{\"a\":}", "[1,]", "{\"a\":1} trailing",
                            R"("\q")", R"("unterminated)", "{\"a\":1,\"a\":2}"}) {
        bool threw = false;
        try {
            engine::parse_json(bad);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw);
    }
}

void test_completion_parsing() {
    const engine::Tokenizer tokenizer = test_tokenizer();
    const engine::JsonValue text_body =
        engine::parse_json(R"({"prompt":"ab","max_tokens":4,"stream":true,"model":"m"})");
    const engine::GenerationParams text =
        engine::parse_completion_request(text_body, tokenizer, "default");
    CHECK((text.prompt_tokens == std::vector<engine::TokenId>{0, 1}));
    CHECK(text.max_tokens == 4);
    CHECK(text.stream);
    CHECK(text.model == "m");
    CHECK(!text.request_id.empty());

    const engine::JsonValue id_body = engine::parse_json(R"({"prompt":[2,3]})");
    const engine::GenerationParams ids =
        engine::parse_completion_request(id_body, tokenizer, "default");
    CHECK((ids.prompt_tokens == std::vector<engine::TokenId>{2, 3}));
    CHECK(ids.model == "default");
    CHECK(!ids.stream);

    CHECK_API_ERROR(engine::parse_completion_request(engine::parse_json("{}"), tokenizer, "m"),
                    400);
    CHECK_API_ERROR(
        engine::parse_completion_request(engine::parse_json(R"({"prompt":""})"), tokenizer, "m"),
        400);
    CHECK_API_ERROR(
        engine::parse_completion_request(engine::parse_json(R"({"prompt":[99]})"), tokenizer, "m"),
        400);
    CHECK_API_ERROR(
        engine::parse_completion_request(engine::parse_json(R"({"prompt":[-1]})"), tokenizer, "m"),
        400);
    CHECK_API_ERROR(
        engine::parse_completion_request(engine::parse_json(R"({"prompt":["a"]})"), tokenizer, "m"),
        400);
    CHECK_API_ERROR(engine::parse_completion_request(
                        engine::parse_json(R"({"prompt":"a","max_tokens":-1})"), tokenizer, "m"),
                    400);
    CHECK_API_ERROR(engine::parse_completion_request(
                        engine::parse_json(R"({"prompt":"a","max_tokens":1.5})"), tokenizer, "m"),
                    400);
    CHECK_API_ERROR(engine::parse_completion_request(
                        engine::parse_json(R"({"prompt":"a","stream":1})"), tokenizer, "m"),
                    400);
    CHECK_API_ERROR(engine::parse_completion_request(engine::parse_json("[]"), tokenizer, "m"),
                    400);
}

void test_chat_parsing() {
    const engine::Tokenizer tokenizer = test_tokenizer();
    const engine::JsonValue body = engine::parse_json(
        R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":2})");
    const engine::GenerationParams params = engine::parse_chat_request(body, tokenizer, "m");
    const std::vector<engine::ChatMessage> messages{{"user", "hi"}};
    CHECK(params.prompt_tokens == tokenizer.apply_chat_template(messages, true));
    CHECK(params.max_tokens == 2);

    CHECK_API_ERROR(engine::parse_chat_request(engine::parse_json("{}"), tokenizer, "m"), 400);
    CHECK_API_ERROR(
        engine::parse_chat_request(engine::parse_json(R"({"messages":[]})"), tokenizer, "m"),
        400);
    CHECK_API_ERROR(engine::parse_chat_request(
                        engine::parse_json(R"({"messages":[{"role":1,"content":"x"}]})"),
                        tokenizer, "m"),
                    400);
    CHECK_API_ERROR(engine::parse_chat_request(
                        engine::parse_json(R"({"messages":[{"content":"x"}]})"), tokenizer, "m"),
                    400);
}

void test_responses_and_streaming() {
    const engine::JsonValue completion =
        engine::completion_response("cmpl-1", "m", "hello", 3, 2);
    CHECK(completion.at("object").as_string() == "text_completion");
    CHECK(completion.at("choices").as_array()[0].at("text").as_string() == "hello");
    CHECK(completion.at("usage").at("total_tokens").as_number() == 5);

    const engine::JsonValue chunk = engine::completion_stream_chunk("cmpl-1", "m", "h", false);
    CHECK(chunk.at("choices").as_array()[0].at("finish_reason").is_null());
    const engine::JsonValue last = engine::completion_stream_chunk("cmpl-1", "m", "", true);
    CHECK(last.at("choices").as_array()[0].at("finish_reason").as_string() == "stop");

    const engine::JsonValue chat = engine::chat_response("chatcmpl-1", "m", "hi", 1, 1);
    CHECK(chat.at("object").as_string() == "chat.completion");
    CHECK(chat.at("choices").as_array()[0].at("message").at("role").as_string() ==
          "assistant");

    const engine::JsonValue first = engine::chat_stream_chunk("id", "m", "h", true, false);
    const engine::JsonValue& delta = first.at("choices").as_array()[0].at("delta");
    CHECK(delta.at("role").as_string() == "assistant");
    CHECK(delta.at("content").as_string() == "h");
    const engine::JsonValue final_chunk = engine::chat_stream_chunk("id", "m", "", false, true);
    CHECK(final_chunk.at("choices").as_array()[0].at("delta").size() == 0);

    CHECK(engine::models_response("m").at("data").as_array()[0].at("id").as_string() == "m");
    CHECK(engine::health_response(1, 2, 3).at("running").as_number() == 2);
    CHECK(engine::error_response("bad").at("error").at("message").as_string() == "bad");

    const std::string event = engine::sse_event(engine::JsonValue::object({{"a", engine::JsonValue::number(1)}}));
    CHECK(event == "data: {\"a\":1}\n\n");
    CHECK(engine::sse_done() == "data: [DONE]\n\n");
}

}  // namespace

int main() {
    test_json();
    test_completion_parsing();
    test_chat_parsing();
    test_responses_and_streaming();
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "all OpenAI handler checks passed\n";
    return 0;
}
