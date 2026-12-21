#include <cstdint>
#include <iostream>
#include <map>
#include <string>
#include <vector>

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

engine::GgufValue string_value(std::string text) {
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

engine::GgufValue bool_value(bool flag) {
    engine::GgufValue value;
    value.type = engine::GgufValueType::Bool;
    value.bool_value = flag;
    return value;
}

engine::GgufValue array_value(engine::GgufValueType element_type,
                             std::vector<engine::GgufValue> items) {
    engine::GgufValue value;
    value.type = engine::GgufValueType::Array;
    value.element_type = element_type;
    value.array = std::move(items);
    return value;
}

std::map<std::string, engine::GgufValue> spm_metadata() {
    std::map<std::string, engine::GgufValue> meta;
    std::vector<engine::GgufValue> tokens;
    for (const char* token : {"<unk>", "<s>", "</s>", "\xE2\x96\x81hello",
                              "\xE2\x96\x81world", "hello", "world",
                              "\xE2\x96\x81", "<0x41>"})
        tokens.push_back(string_value(token));
    meta["tokenizer.ggml.tokens"] = array_value(engine::GgufValueType::String, tokens);
    std::vector<engine::GgufValue> types;
    for (const std::uint32_t type : {2u, 3u, 3u, 1u, 1u, 1u, 1u, 1u, 6u})
        types.push_back(uint_value(type));
    meta["tokenizer.ggml.token_type"] = array_value(engine::GgufValueType::Uint32, types);
    meta["tokenizer.ggml.model"] = string_value("llama");
    meta["tokenizer.ggml.bos_token_id"] = uint_value(1);
    meta["tokenizer.ggml.eos_token_id"] = uint_value(2);
    meta["tokenizer.ggml.unknown_token_id"] = uint_value(0);
    meta["tokenizer.ggml.add_bos_token"] = bool_value(true);
    return meta;
}

void test_vocabulary_and_encode() {
    const engine::Tokenizer tokenizer = engine::Tokenizer::from_metadata(spm_metadata());
    CHECK(tokenizer.vocab_size() == 9);
    CHECK(tokenizer.bos_token() == 1);
    CHECK(tokenizer.eos_token() == 2);
    CHECK(tokenizer.unk_token() == 0);
    CHECK(tokenizer.add_bos());

    const auto hello_world = tokenizer.encode("hello world");
    CHECK((hello_world == std::vector<engine::TokenId>{5, 4}));

    const auto leading_space = tokenizer.encode(" hello world");
    CHECK((leading_space == std::vector<engine::TokenId>{3, 4}));

    const auto with_bos = tokenizer.encode("hello", true);
    CHECK((with_bos == std::vector<engine::TokenId>{1, 5}));

    CHECK(tokenizer.decode(std::vector<engine::TokenId>{3, 4}) == " hello world");
    // Control tokens are dropped from text, byte tokens become raw bytes.
    CHECK(tokenizer.decode(std::vector<engine::TokenId>{1, 5, 2}) == "hello");
    CHECK(tokenizer.decode(std::vector<engine::TokenId>{8}) == "A");
}

std::map<std::string, engine::GgufValue> bpe_metadata() {
    std::map<std::string, engine::GgufValue> meta;
    std::vector<engine::GgufValue> tokens;
    for (const char* token : {"a", "b", "c", "ab", "abc", "d"})
        tokens.push_back(string_value(token));
    meta["tokenizer.ggml.tokens"] = array_value(engine::GgufValueType::String, tokens);
    std::vector<engine::GgufValue> merges;
    merges.push_back(string_value("a b"));
    merges.push_back(string_value("ab c"));
    meta["tokenizer.ggml.merges"] = array_value(engine::GgufValueType::String, merges);
    meta["tokenizer.ggml.model"] = string_value("gpt2");
    return meta;
}

void test_bpe_merges() {
    const engine::Tokenizer tokenizer = engine::Tokenizer::from_metadata(bpe_metadata());
    const auto ids = tokenizer.encode("abc");
    CHECK(ids.size() == 1);
    CHECK(ids.front() == 4);  // "abc" after both merges
    CHECK(tokenizer.decode(ids) == "abc");
}

std::map<std::string, engine::GgufValue> chat_metadata() {
    std::map<std::string, engine::GgufValue> meta;
    std::vector<engine::GgufValue> tokens;
    for (const char* token : {"<|user|>", "<|assistant|>", "hello", "hi", "<s>"})
        tokens.push_back(string_value(token));
    std::vector<engine::GgufValue> types;
    for (const std::uint32_t type : {3u, 3u, 1u, 1u, 3u})
        types.push_back(uint_value(type));
    meta["tokenizer.ggml.tokens"] = array_value(engine::GgufValueType::String, tokens);
    meta["tokenizer.ggml.token_type"] = array_value(engine::GgufValueType::Uint32, types);
    meta["tokenizer.chat_template"] = string_value(
        "{% for message in messages %}"
        "{% if message['role'] == 'user' %}<|user|>{{ message['content'] }}"
        "{% else %}<|assistant|>{{ message['content'] }}{% endif %}"
        "{% endfor %}"
        "{% if add_generation_prompt %}<|assistant|>{% endif %}");
    return meta;
}

void test_chat_template() {
    const engine::Tokenizer tokenizer = engine::Tokenizer::from_metadata(chat_metadata());
    const std::vector<engine::ChatMessage> messages{{"user", "hello"}, {"assistant", "hi"}};

    const std::string rendered = tokenizer.render_chat_template(messages, true);
    CHECK(rendered == "<|user|>hello<|assistant|>hi<|assistant|>");
    CHECK(tokenizer.render_chat_template(messages, false) == "<|user|>hello<|assistant|>hi");

    const auto ids = tokenizer.apply_chat_template(messages, true);
    CHECK((ids == std::vector<engine::TokenId>{0, 2, 1, 3, 1}));
}

void test_template_engine_features() {
    std::map<std::string, engine::GgufValue> meta = chat_metadata();
    meta["tokenizer.chat_template"] = string_value(
        "{% set count = messages | length %}"
        "{{ count }}:"
        "{% for message in messages %}"
        "{% if loop.first %}[first]{% elif loop.last %}[last]{% else %}[mid]{% endif %}"
        "{{ message.role | upper }}={{ message.content | trim }}"
        "{% endfor %}"
        "{% if count > 1 and not add_generation_prompt %}[quiet]{% endif %}");
    const engine::Tokenizer tokenizer = engine::Tokenizer::from_metadata(meta);
    const std::vector<engine::ChatMessage> messages{
        {"user", "  hello  "}, {"assistant", "hi"}, {"user", "again"}};
    const std::string rendered = tokenizer.render_chat_template(messages, false);
    CHECK(rendered == "3:[first]USER=hello[mid]ASSISTANT=hi[last]USER=again[quiet]");
}

void test_eog_tokens() {
    {  // The EOS id is always an EOG token.
        const engine::Tokenizer tokenizer = engine::Tokenizer::from_metadata(spm_metadata());
        CHECK((tokenizer.eog_tokens() == std::vector<engine::TokenId>{2}));
    }
    {  // Named chat markers join it (Qwen's <|endoftext|> is not the EOS id).
        auto meta = spm_metadata();
        std::vector<engine::GgufValue> tokens;
        for (const char* token : {"a", "<|endoftext|>", "<|im_end|>", "<|im_start|>"})
            tokens.push_back(string_value(token));
        meta["tokenizer.ggml.tokens"] = array_value(engine::GgufValueType::String, tokens);
        meta["tokenizer.ggml.token_type"] = array_value(
            engine::GgufValueType::Uint32,
            {uint_value(1), uint_value(3), uint_value(3), uint_value(3)});
        meta["tokenizer.ggml.eos_token_id"] = uint_value(2);
        const engine::Tokenizer tokenizer = engine::Tokenizer::from_metadata(meta);
        CHECK((tokenizer.eog_tokens() == std::vector<engine::TokenId>{1, 2}));
    }
}

void test_fallback_template() {
    const engine::Tokenizer tokenizer = engine::Tokenizer::from_metadata(spm_metadata());
    const std::vector<engine::ChatMessage> messages{{"user", "hello"}};
    const std::string rendered = tokenizer.render_chat_template(messages, true);
    CHECK(rendered == "user: hello\nassistant: ");
}

}  // namespace

int main() {
    test_vocabulary_and_encode();
    test_bpe_merges();
    test_chat_template();
    test_template_engine_features();
    test_eog_tokens();
    test_fallback_template();
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "all tokenizer checks passed\n";
    return 0;
}
