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
#include "kv/kv_row.h"

namespace engine {

// Indexer geometry of the target architecture (one KV head, four query
// heads, 128-wide keys).
inline constexpr std::uint32_t kIndexerQueryHeads = 4;
inline constexpr std::uint32_t kIndexerDim = 128;

// RMS norm with the same reduction as the attention kernels: x scaled by
// 1/sqrt(mean(x^2) + epsilon) and the per-element weight.
inline void rms_norm_in_place(float* x, const float* weight, std::uint32_t n,
                             float epsilon) {
  float sum = 0.0f;
  for (std::uint32_t i = 0; i < n; ++i) sum += x[i] * x[i];
  const float scale = 1.0f / std::sqrt(sum / static_cast<float>(n) + epsilon);
  for (std::uint32_t i = 0; i < n; ++i) x[i] = x[i] * scale * weight[i];
}

// Rotary embedding over the first rope_dims of one head (NeoX halves: element
// i rotates with i + rope_dims/2).
inline void rope_in_place(float* x, std::uint32_t rope_dims,
                          std::uint32_t position, float theta) {
  const std::uint32_t pairs = rope_dims / 2;
  for (std::uint32_t pair = 0; pair < pairs; ++pair) {
    const float frequency =
        std::pow(theta, -2.0f * static_cast<float>(pair) /
                            static_cast<float>(rope_dims));
    const float angle = static_cast<float>(position) * frequency;
    const float cosine = std::cos(angle);
    const float sine = std::sin(angle);
    const float x0 = x[pair];
    const float x1 = x[pair + pairs];
    x[pair] = x0 * cosine - x1 * sine;
    x[pair + pairs] = x0 * sine + x1 * cosine;
  }
}

// Pooled indexer key of one block: the mean of the members' raw keys, RMS
// normed with the indexer k weight and rotated at the block's first position.
inline void indexer_pool_key_reference(const float* raw_keys,
                                       const float* k_norm, std::uint32_t dim,
                                       std::uint32_t first_pos,
                                       std::uint32_t rope_dims, float theta,
                                       float epsilon, float* out) {
  for (std::uint32_t d = 0; d < dim; ++d) {
    float sum = 0.0f;
    for (std::uint32_t member = 0; member < kIndexerBlockTokens; ++member)
      sum += raw_keys[member * dim + d];
    out[d] = sum / static_cast<float>(kIndexerBlockTokens);
  }
  rms_norm_in_place(out, k_norm, dim, epsilon);
  rope_in_place(out, rope_dims, first_pos, theta);
}

// Indexer score of one query token against one pooled key: the sum of the
// rectified query-head dot products, scaled by 1/sqrt(dim).
inline float indexer_score_reference(const float* q, const float* pooled,
                                     std::uint32_t q_heads,
                                     std::uint32_t dim) {
  float total = 0.0f;
  for (std::uint32_t head = 0; head < q_heads; ++head) {
    float dot = 0.0f;
    for (std::uint32_t d = 0; d < dim; ++d)
      dot += q[head * dim + d] * pooled[d];
    total += std::max(dot, 0.0f);
  }
  return total / std::sqrt(static_cast<float>(dim));
}

// Full indexer selection for one query token over contiguous raw keys
// [seq_len][dim]: the query is RMS normed and rotated at the last position,
// every completed block is pooled/normed/rotated at its first position and
// scored, and the top-k blocks are ranked by descending score, ties by
// ascending block id. The in-progress block is the partial block and is only
// set when seq_len is not a multiple of the block size (a complete last block
// is scored like any other).
inline IndexerSelection indexer_select_reference(
    LayerId layer, const float* q_raw, const float* q_norm, const float* raw_k,
    std::uint32_t seq_len, std::uint32_t q_heads, std::uint32_t dim,
    const float* k_norm, std::uint32_t rope_dims, float theta, float epsilon) {
  IndexerSelection selection;
  selection.layer = layer;
  if (seq_len == 0) return selection;

  selection.partial_block =
      seq_len % kIndexerBlockTokens == 0
          ? kInvalidIndexerBlock
          : indexer_block_for_token(seq_len - 1);
  const std::uint32_t n_blocks = seq_len / kIndexerBlockTokens;
  if (n_blocks == 0) return selection;
  if (q_raw == nullptr || q_norm == nullptr || raw_k == nullptr || k_norm == nullptr)
    throw std::invalid_argument("indexer_select_reference: null buffer");

  std::vector<float> q(static_cast<std::size_t>(q_heads) * dim);
  std::copy(q_raw, q_raw + q.size(), q.begin());
  for (std::uint32_t head = 0; head < q_heads; ++head) {
    float* head_q = q.data() + static_cast<std::size_t>(head) * dim;
    rms_norm_in_place(head_q, q_norm, dim, epsilon);
    rope_in_place(head_q, rope_dims, seq_len - 1, theta);
  }

  std::vector<std::pair<float, IndexerBlockId>> scored;
  scored.reserve(n_blocks);
  std::vector<float> pooled(dim);
  for (IndexerBlockId block = 0; block < n_blocks; ++block) {
    indexer_pool_key_reference(
        raw_k + static_cast<std::size_t>(block) * kIndexerBlockTokens * dim,
        k_norm, dim, block * kIndexerBlockTokens, rope_dims, theta, epsilon,
        pooled.data());
    scored.emplace_back(
        indexer_score_reference(q.data(), pooled.data(), q_heads, dim), block);
  }
  std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
    if (a.first != b.first) return a.first > b.first;
    return a.second < b.second;
  });
  const std::size_t keep = std::min<std::size_t>(kTopIndexerBlocks, scored.size());
  selection.block_ids.reserve(keep);
  for (std::size_t i = 0; i < keep; ++i)
    selection.block_ids.push_back(scored[i].second);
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
// Pooled indexer keys [n_blocks][dim] from the raw keys cached in the KV
// pool: each completed block's members are averaged, RMS normed with k_norm
// and rotated at the block's first position. Rows are stored in the KV dtype
// described by `rows` (kv/kv_row.h).
void indexer_pool_paged(const BlockTableEntry* table, const std::uint8_t* gpu_pool,
                        const std::uint8_t* host_pool, std::uint64_t block_bytes,
                        const KvRowLayout& rows, std::uint32_t n_blocks,
                        const float* k_norm, std::uint32_t dim,
                        std::uint32_t rope_dims, float theta, float epsilon,
                        std::uint32_t first_block, float* pooled, void* stream);
// Indexer scores [n_blocks] of one query token (already normed and rotated)
// against pooled keys: sum over heads of the rectified dot product, scaled by
// 1/sqrt(dim).
void indexer_score_paged(const float* q, const float* pooled,
                         std::uint32_t n_blocks, std::uint32_t q_heads,
                         std::uint32_t dim, float* scores, void* stream);
void sparse_attn_contiguous(const float* q, const float* k, const float* v,
                            const IndexerSelection& selection, std::uint32_t seq_len,
                            std::uint32_t q_heads, std::uint32_t kv_heads,
                            std::uint32_t head_dim, float* out, void* stream);

}  // namespace engine
