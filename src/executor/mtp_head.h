#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "core/block_table.h"

namespace engine {

// Multi-token-prediction head: proposes draft tokens and verifies them
// against the target model's per-position logits. Proposal is a device-side
// argmax over the head's logits; verification is plain host logic shared with
// the executor.
class MtpHead {
 public:
  struct Verification {
    std::uint32_t accepted = 0;
    // Target token at the first rejected position, or the bonus token when
    // every draft was accepted (kInvalidTokenId when no logits remain).
    TokenId next_token = kInvalidTokenId;
  };

  // One greedy draft per logits row (ties resolve to the lowest token id).
  // Throws std::invalid_argument for an empty row.
  static std::vector<TokenId> propose_from_logits(
      std::span<const std::vector<float>> draft_logits);

  // Device path: fills one draft per position from a [positions][vocab]
  // device logits buffer. Implemented in src/kernels/mtp_head.cu.
  static std::vector<TokenId> propose(const float* device_logits,
                                     std::uint32_t positions, std::uint32_t vocab,
                                     void* stream);

  // Accepts the longest matching prefix of drafts against the target logits
  // (one row per draft, optionally one bonus row). Throws std::invalid_argument
  // when a row is missing or empty.
  static Verification verify_and_accept(
      std::span<const TokenId> drafts,
      std::span<const std::vector<float>> target_logits);
};

}  // namespace engine
