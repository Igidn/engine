#include "executor/mtp_head.h"

#include <limits>
#include <stdexcept>

namespace engine {
namespace {

TokenId greedy(std::span<const float> logits) {
  if (logits.empty()) throw std::invalid_argument("MTP: empty logits row");
  TokenId best = kInvalidTokenId;
  float best_value = -std::numeric_limits<float>::infinity();
  for (std::size_t i = 0; i < logits.size(); ++i) {
    if (logits[i] > best_value) {
      best_value = logits[i];
      best = static_cast<TokenId>(i);
    }
  }
  return best;
}

}  // namespace

std::vector<TokenId> MtpHead::propose_from_logits(
    std::span<const std::vector<float>> draft_logits) {
  std::vector<TokenId> drafts;
  drafts.reserve(draft_logits.size());
  for (const std::vector<float>& row : draft_logits) drafts.push_back(greedy(row));
  return drafts;
}

MtpHead::Verification MtpHead::verify_and_accept(
    std::span<const TokenId> drafts, std::span<const std::vector<float>> target_logits) {
  if (target_logits.size() < drafts.size())
    throw std::invalid_argument("MTP: fewer target logits rows than drafts");

  Verification result;
  for (std::size_t i = 0; i < drafts.size(); ++i) {
    const TokenId predicted = greedy(target_logits[i]);
    if (predicted != drafts[i]) {
      result.next_token = predicted;
      return result;
    }
    ++result.accepted;
  }
  if (target_logits.size() > drafts.size())
    result.next_token = greedy(target_logits[drafts.size()]);
  return result;
}

}  // namespace engine
