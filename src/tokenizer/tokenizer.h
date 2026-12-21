#pragma once

#include <cstdint>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "core/block_table.h"
#include "gguf/gguf_reader.h"

namespace engine {

struct ChatMessage {
  std::string role;
  std::string content;
};

// Tokenizer built from GGUF tokenizer metadata: vocabulary, merges, special
// token ids and the chat template. Encoding matches control/user-defined
// special tokens first, then applies BPE merges (when the file carries them)
// or greedy longest-match over the vocabulary. Byte tokens ("<0xNN>"),
// SentencePiece space markers and the GPT-2 "Ġ" space form are normalised on
// decode; control tokens are omitted from decoded text.
class Tokenizer {
 public:
  // Throws std::runtime_error when the metadata carries no token list.
  static Tokenizer from_metadata(const std::map<std::string, GgufValue>& metadata);

  std::vector<TokenId> encode(std::string_view text, bool add_special = false) const;
  std::string decode(std::span<const TokenId> tokens) const;

  // Renders the GGUF chat template with the given messages and encodes the
  // result. Falls back to a ChatML-style transcript when no template is
  // stored.
  std::string render_chat_template(std::span<const ChatMessage> messages,
                                   bool add_generation_prompt = true) const;
  std::vector<TokenId> apply_chat_template(std::span<const ChatMessage> messages,
                                          bool add_generation_prompt = true) const;

  std::size_t vocab_size() const { return id_to_token_.size(); }
  TokenId bos_token() const { return bos_token_; }
  TokenId eos_token() const { return eos_token_; }
  // Every token that ends generation: the EOS id plus vocabulary entries
  // named like the standard end-of-generation markers (<|endoftext|>,
  // <|im_end|>, ...), sorted ascending. llama.cpp stops on all of them.
  const std::vector<TokenId>& eog_tokens() const { return eog_tokens_; }
  TokenId unk_token() const { return unk_token_; }
  bool add_bos() const { return add_bos_; }
  std::string_view model_type() const { return model_type_; }
  std::string_view chat_template() const { return chat_template_; }

 private:
  TokenId token_id(std::string_view token) const;
  std::vector<TokenId> encode_plain(std::string_view text) const;
  std::vector<TokenId> encode_greedy(std::string_view text) const;
  std::vector<TokenId> encode_bpe(std::string_view text) const;

  std::vector<std::string> id_to_token_;
  std::vector<std::uint32_t> token_type_;
  std::map<std::string, TokenId, std::less<>> token_to_id_;
  std::map<std::pair<std::string, std::string>, std::uint32_t> merge_rank_;
  std::vector<std::pair<std::string, TokenId>> special_tokens_;
  std::size_t max_token_bytes_ = 0;

  std::string chat_template_;
  std::string model_type_;
  TokenId bos_token_ = kInvalidTokenId;
  TokenId eos_token_ = kInvalidTokenId;
  TokenId unk_token_ = kInvalidTokenId;
  std::vector<TokenId> eog_tokens_;
  bool add_bos_ = false;
};

}  // namespace engine
