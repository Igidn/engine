#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "api/json.h"
#include "core/block_table.h"
#include "tokenizer/tokenizer.h"

namespace engine {

// Request error carrying the HTTP status the server should answer with.
class ApiError : public std::runtime_error {
 public:
  ApiError(int status, const std::string& message)
      : std::runtime_error(message), status_(status) {}
  int status() const { return status_; }

 private:
  int status_;
};

// Validated, tokenized generation request.
struct GenerationParams {
  std::vector<TokenId> prompt_tokens;
  std::uint32_t max_tokens = 0;  // 0 = server default
  bool stream = false;
  std::string model;
  std::string request_id;
};

// Parse /v1/completions (`prompt` string or array of token ids).
GenerationParams parse_completion_request(const JsonValue& body,
                                          const Tokenizer& tokenizer,
                                          const std::string& default_model);
// Parse /v1/chat/completions and render the chat template.
GenerationParams parse_chat_request(const JsonValue& body,
                                    const Tokenizer& tokenizer,
                                    const std::string& default_model);

JsonValue completion_response(const std::string& id, const std::string& model,
                              const std::string& text, std::uint32_t prompt_tokens,
                              std::uint32_t completion_tokens);
JsonValue completion_stream_chunk(const std::string& id, const std::string& model,
                                  const std::string& text, bool finished);
JsonValue chat_response(const std::string& id, const std::string& model,
                        const std::string& content, std::uint32_t prompt_tokens,
                        std::uint32_t completion_tokens);
JsonValue chat_stream_chunk(const std::string& id, const std::string& model,
                            const std::string& content, bool first, bool finished);
JsonValue models_response(const std::string& model);
JsonValue health_response(std::size_t waiting, std::size_t running,
                          std::size_t swapped);
JsonValue error_response(const std::string& message);

}  // namespace engine
