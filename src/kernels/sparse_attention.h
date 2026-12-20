#pragma once

// Sparse-attention primitives: the indexer that picks the top blocks of 4
// tokens, and the contiguous-KV attention op that reads them. Host reference
// implementations live here so the CUDA kernels and the CPU tests share one
// definition of the math.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "core/block_table.h"
#include "core/contracts.h"

namespace engine {

// Indexer geometry of the target architecture (one KV head, four query
// heads, 128-wide keys).
inline constexpr std::uint32_t kIndexerQueryHeads = 4;
inline constexpr std::uint32_t kIndexerDim = 128;

// Block score: the best token in the block, scored as the sum over query
// heads of q_h . kv_t, scaled by 1/sqrt(dim). Blocks are ranked by
// descending score, ties by ascending block id; the in-progress partial
// block is never listed in block_ids.
inline IndexerSelection indexer_select_reference(LayerId layer, const float* q,
                                                 const float* kv,
                                                 std::uint32_t seq_len,
                                                 std::uint32_t q_heads,
                                                 std::uint32_t dim) {
  IndexerSelection selection;
  selection.layer = layer;
  if (seq_len == 0) return selection;

  const IndexerBlockId partial = indexer_block_for_token(seq_len - 1);
  selection.partial_block = partial;
  const std::uint32_t n_blocks = partial;  // fully completed blocks before it
  if (n_blocks == 0) return selection;

  const float scale = 1.0f / std::sqrt(static_cast<float>(dim));
  std::vector<std::pair<float, IndexerBlockId>> scored;
  scored.reserve(n_blocks);
  for (IndexerBlockId block = 0; block < n_blocks; ++block) {
    float best = -std::numeric_limits<float>::infinity();
    const std::uint32_t first = block * kIndexerBlockTokens;
    const std::uint32_t last = std::min(seq_len, first + kIndexerBlockTokens);
    for (std::uint32_t token = first; token < last; ++token) {
      float dot = 0.0f;
      for (std::uint32_t head = 0; head < q_heads; ++head) {
        for (std::uint32_t d = 0; d < dim; ++d)
          dot += q[head * dim + d] * kv[token * dim + d];
      }
      best = std::max(best, dot * scale);
    }
    scored.emplace_back(best, block);
  }
  std::sort(scored.begin(), scored.end(),
            [](const auto& a, const auto& b) {
              if (a.first != b.first) return a.first > b.first;
              return a.second < b.second;
            });
  const std::size_t keep = std::min<std::size_t>(kTopIndexerBlocks, scored.size());
  selection.block_ids.reserve(keep);
  for (std::size_t i = 0; i < keep; ++i) selection.block_ids.push_back(scored[i].second);
  return selection;
}

// Attended token set: every token of a selected block, then the partial
// block's tokens, deduplicated, in first-seen order.
inline std::vector<std::uint32_t> attended_tokens(const IndexerSelection& selection,
                                                  std::uint32_t seq_len) {
  std::vector<std::uint32_t> tokens;
  std::vector<bool> seen(seq_len, false);
  const auto add = [&](std::uint32_t token) {
    if (token >= seq_len || seen[token]) return;
    seen[token] = true;
    tokens.push_back(token);
  };
  for (const IndexerBlockId block : selection.block_ids) {
    for (std::uint32_t i = 0; i < kIndexerBlockTokens; ++i)
      add(block * kIndexerBlockTokens + i);
  }
  if (selection.partial_block != kInvalidIndexerBlock) {
    for (std::uint32_t i = 0; i < kIndexerBlockTokens; ++i)
      add(selection.partial_block * kIndexerBlockTokens + i);
  }
  return tokens;
}

// Contiguous sparse attention: q is [q_heads][head_dim], k/v are
// [seq_len][kv_heads][head_dim], and the output is [q_heads][head_dim].
// Query head h reads KV head h / (q_heads / kv_heads).
inline std::vector<float> sparse_attn_contiguous_reference(
    const float* q, const float* k, const float* v, const IndexerSelection& selection,
    std::uint32_t seq_len, std::uint32_t q_heads, std::uint32_t kv_heads,
    std::uint32_t head_dim) {
  if (head_dim == 0) throw std::invalid_argument("sparse_attn: zero head_dim");
  if (kv_heads == 0 || q_heads % kv_heads != 0)
    throw std::invalid_argument("sparse_attn: q_heads must be a multiple of kv_heads");

  std::vector<float> out(static_cast<std::size_t>(q_heads) * head_dim, 0.0f);
  const std::vector<std::uint32_t> tokens = attended_tokens(selection, seq_len);
  if (tokens.empty()) return out;

  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  const std::uint32_t group = q_heads / kv_heads;
  std::vector<float> scores(tokens.size());
  for (std::uint32_t head = 0; head < q_heads; ++head) {
    const std::uint32_t kv_head = head / group;
    float best = -std::numeric_limits<float>::infinity();
    for (std::size_t i = 0; i < tokens.size(); ++i) {
      float dot = 0.0f;
      const float* key = k + (static_cast<std::size_t>(tokens[i]) * kv_heads + kv_head) * head_dim;
      const float* query = q + static_cast<std::size_t>(head) * head_dim;
      for (std::uint32_t d = 0; d < head_dim; ++d) dot += query[d] * key[d];
      scores[i] = dot * scale;
      best = std::max(best, scores[i]);
    }
    float total = 0.0f;
    for (float& score : scores) {
      score = std::exp(score - best);
      total += score;
    }
    for (std::uint32_t d = 0; d < head_dim; ++d) {
      float acc = 0.0f;
      for (std::size_t i = 0; i < tokens.size(); ++i) {
        const float* value =
            v + (static_cast<std::size_t>(tokens[i]) * kv_heads + kv_head) * head_dim;
        acc += scores[i] / total * value[d];
      }
      out[static_cast<std::size_t>(head) * head_dim + d] = acc;
    }
  }
  return out;
}

// Device entry points (indexer.cu / sparse_attention_contiguous.cu).
IndexerSelection indexer_select(LayerId layer, const float* q, const float* kv,
                                std::uint32_t seq_len);
void sparse_attn_contiguous(const float* q, const float* k, const float* v,
                            const IndexerSelection& selection, std::uint32_t seq_len,
                            std::uint32_t q_heads, std::uint32_t kv_heads,
                            std::uint32_t head_dim, float* out, void* stream);

}  // namespace engine
