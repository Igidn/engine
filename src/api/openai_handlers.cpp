#include "api/openai_handlers.h"

#include <atomic>
#include <cmath>
#include <ctime>
#include <map>
#include <utility>

namespace engine {
namespace {

constexpr std::uint32_t kMaxRequestTokens = 1u << 20;

std::uint64_t now_seconds() { return static_cast<std::uint64_t>(std::time(nullptr)); }

std::string next_request_id(const char* prefix) {
  static std::atomic<std::uint64_t> counter{1};
  return std::string(prefix) + std::to_string(counter.fetch_add(1));
}

const JsonValue& require_member(const JsonValue& body, std::string_view key) {
  const JsonValue* value = body.find(key);
  if (value == nullptr) throw ApiError(400, "missing required field: " + std::string(key));
  return *value;
}

std::uint32_t optional_u32(const JsonValue& body, std::string_view key,
                           std::uint32_t fallback) {
  const JsonValue* value = body.find(key);
  if (value == nullptr || value->is_null()) return fallback;
  double number = 0.0;
  try {
    number = value->as_number();
  } catch (const std::exception&) {
    throw ApiError(400, std::string(key) + " must be a number");
  }
  if (number < 0 || number > kMaxRequestTokens || std::floor(number) != number)
    throw ApiError(400, std::string(key) + " must be an integer in range");
  return static_cast<std::uint32_t>(number);
}

bool optional_bool(const JsonValue& body, std::string_view key, bool fallback) {
  const JsonValue* value = body.find(key);
  if (value == nullptr || value->is_null()) return fallback;
  try {
    return value->as_bool();
  } catch (const std::exception&) {
    throw ApiError(400, std::string(key) + " must be a boolean");
  }
}

std::string optional_string(const JsonValue& body, std::string_view key,
                            const std::string& fallback) {
  const JsonValue* value = body.find(key);
  if (value == nullptr || value->is_null()) return fallback;
  try {
    return value->as_string();
  } catch (const std::exception&) {
    throw ApiError(400, std::string(key) + " must be a string");
  }
}

void require_object(const JsonValue& value, std::string_view what) {
  if (!value.is_object()) throw ApiError(400, std::string(what) + " must be an object");
}

GenerationParams common_params(const JsonValue& body, const std::string& default_model,
                                   const char* id_prefix) {
  require_object(body, "request body");
  GenerationParams params;
  params.model = optional_string(body, "model", default_model);
  params.stream = optional_bool(body, "stream", false);
  params.max_tokens = optional_u32(body, "max_tokens", 0);
  params.request_id = next_request_id(id_prefix);
  return params;
}

}  // namespace

GenerationParams parse_completion_request(const JsonValue& body,
                                          const Tokenizer& tokenizer,
                                          const std::string& default_model) {
  GenerationParams params = common_params(body, default_model, "cmpl-");
  const JsonValue& prompt = require_member(body, "prompt");
  if (prompt.is_array()) {
    for (const JsonValue& element : prompt.as_array()) {
      double number = 0.0;
      try {
        number = element.as_number();
      } catch (const std::exception&) {
        throw ApiError(400, "prompt token ids must be numbers");
      }
      if (std::floor(number) != number || number < 0 ||
          number >= static_cast<double>(tokenizer.vocab_size()))
        throw ApiError(400, "prompt token id out of range");
      params.prompt_tokens.push_back(static_cast<TokenId>(number));
    }
  } else {
    std::string text;
    try {
      text = prompt.as_string();
    } catch (const std::exception&) {
      throw ApiError(400, "prompt must be a string or an array of token ids");
    }
    params.prompt_tokens = tokenizer.encode(text, tokenizer.add_bos());
  }
  if (params.prompt_tokens.empty()) throw ApiError(400, "prompt is empty");
  return params;
}

GenerationParams parse_chat_request(const JsonValue& body,
                                    const Tokenizer& tokenizer,
                                    const std::string& default_model) {
  GenerationParams params = common_params(body, default_model, "chatcmpl-");
  const JsonValue& messages = require_member(body, "messages");
  if (!messages.is_array() || messages.as_array().empty())
    throw ApiError(400, "messages must be a non-empty array");

  std::vector<ChatMessage> chat;
  for (const JsonValue& message : messages.as_array()) {
    require_object(message, "message");
    const JsonValue& role = require_member(message, "role");
    const JsonValue& content = require_member(message, "content");
    std::string role_text;
    std::string content_text;
    try {
      role_text = role.as_string();
      content_text = content.as_string();
    } catch (const std::exception&) {
      throw ApiError(400, "message role and content must be strings");
    }
    chat.push_back({std::move(role_text), std::move(content_text)});
  }
  params.prompt_tokens = tokenizer.apply_chat_template(chat, true);
  if (params.prompt_tokens.empty()) throw ApiError(400, "rendered prompt is empty");
  return params;
}

JsonValue completion_response(const std::string& id, const std::string& model,
                              const std::string& text, std::uint32_t prompt_tokens,
                              std::uint32_t completion_tokens) {
  return JsonValue::object({
      {"id", JsonValue::string(id)},
      {"object", JsonValue::string("text_completion")},
      {"created", JsonValue::number(static_cast<double>(now_seconds()))},
      {"model", JsonValue::string(model)},
      {"choices",
       JsonValue::array({JsonValue::object({
           {"index", JsonValue::number(0)},
           {"text", JsonValue::string(text)},
           {"logprobs", JsonValue()},
           {"finish_reason", JsonValue::string("stop")},
       })})},
      {"usage", JsonValue::object({
                    {"prompt_tokens", JsonValue::number(prompt_tokens)},
                    {"completion_tokens", JsonValue::number(completion_tokens)},
                    {"total_tokens",
                     JsonValue::number(static_cast<double>(prompt_tokens) + completion_tokens)},
                })},
  });
}

JsonValue completion_stream_chunk(const std::string& id, const std::string& model,
                                  const std::string& text, bool finished) {
  return JsonValue::object({
      {"id", JsonValue::string(id)},
      {"object", JsonValue::string("text_completion")},
      {"created", JsonValue::number(static_cast<double>(now_seconds()))},
      {"model", JsonValue::string(model)},
      {"choices",
       JsonValue::array({JsonValue::object({
           {"index", JsonValue::number(0)},
           {"text", JsonValue::string(text)},
           {"logprobs", JsonValue()},
           {"finish_reason", finished ? JsonValue::string("stop") : JsonValue()},
       })})},
  });
}

JsonValue chat_response(const std::string& id, const std::string& model,
                        const std::string& content, std::uint32_t prompt_tokens,
                        std::uint32_t completion_tokens) {
  return JsonValue::object({
      {"id", JsonValue::string(id)},
      {"object", JsonValue::string("chat.completion")},
      {"created", JsonValue::number(static_cast<double>(now_seconds()))},
      {"model", JsonValue::string(model)},
      {"choices",
       JsonValue::array({JsonValue::object({
           {"index", JsonValue::number(0)},
           {"message", JsonValue::object({
                           {"role", JsonValue::string("assistant")},
                           {"content", JsonValue::string(content)},
                       })},
           {"finish_reason", JsonValue::string("stop")},
       })})},
      {"usage", JsonValue::object({
                    {"prompt_tokens", JsonValue::number(prompt_tokens)},
                    {"completion_tokens", JsonValue::number(completion_tokens)},
                    {"total_tokens",
                     JsonValue::number(static_cast<double>(prompt_tokens) + completion_tokens)},
                })},
  });
}

JsonValue chat_stream_chunk(const std::string& id, const std::string& model,
                            const std::string& content, bool first, bool finished) {
  std::map<std::string, JsonValue> delta;
  if (first) delta.emplace("role", JsonValue::string("assistant"));
  if (!content.empty()) delta.emplace("content", JsonValue::string(content));
  return JsonValue::object({
      {"id", JsonValue::string(id)},
      {"object", JsonValue::string("chat.completion.chunk")},
      {"created", JsonValue::number(static_cast<double>(now_seconds()))},
      {"model", JsonValue::string(model)},
      {"choices",
       JsonValue::array({JsonValue::object({
           {"index", JsonValue::number(0)},
           {"delta", JsonValue::object(std::move(delta))},
           {"finish_reason", finished ? JsonValue::string("stop") : JsonValue()},
       })})},
  });
}

JsonValue models_response(const std::string& model) {
  return JsonValue::object({
      {"object", JsonValue::string("list")},
      {"data",
       JsonValue::array({JsonValue::object({
           {"id", JsonValue::string(model)},
           {"object", JsonValue::string("model")},
           {"created", JsonValue::number(static_cast<double>(now_seconds()))},
           {"owned_by", JsonValue::string("engine")},
       })})},
  });
}

JsonValue health_response(std::size_t waiting, std::size_t running,
                          std::size_t swapped) {
  return JsonValue::object({
      {"status", JsonValue::string("ok")},
      {"waiting", JsonValue::number(static_cast<double>(waiting))},
      {"running", JsonValue::number(static_cast<double>(running))},
      {"swapped", JsonValue::number(static_cast<double>(swapped))},
  });
}

JsonValue error_response(const std::string& message) {
  return JsonValue::object({
      {"error", JsonValue::object({
                    {"message", JsonValue::string(message)},
                    {"type", JsonValue::string("invalid_request_error")},
                    {"param", JsonValue()},
                    {"code", JsonValue()},
                })},
  });
}

}  // namespace engine
