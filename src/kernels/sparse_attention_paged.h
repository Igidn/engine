#pragma once

// Sparse attention over a block-table addressed KV pool. A physical block
// holds kPhysicalBlockTokens tokens of one QSA layer, each token row laid out
// as k [kv_heads][head_dim], v [kv_heads][head_dim], then the layer's raw
// indexer key, all in the configured KV dtype (see kv/kv_row.h). Blocks live
// in the GPU pool or in the (mapped) host tier; the block table says which.

#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

#include "core/block_table.h"
#include "core/contracts.h"
#include "kernels/kv_quant.h"
#include "kernels/sparse_attention.h"
#include "kv/kv_row.h"

namespace engine {

// Attention split geometry (sparse_attention_paged.cu): the score pass of one
// query head runs in up to kAttnSplitGroups blocks; the value pass is split
// over kValueSplitGroups token ranges per head (Tier S: the weighted V sum is
// re-associated across groups).
inline constexpr int kAttnSplitGroups = 16;
inline constexpr int kValueSplitGroups = 16;

// Floats of scratch paged_sparse_attn needs: decoded K and V of the attended
// tokens (2 * kv_heads * max attended * head_dim), the per-head score buffer
// (q_heads * max attended), then the value pass's per-group partial sums
// (q_heads * kValueSplitGroups * head_dim).
inline std::uint64_t paged_sparse_attn_scratch_floats(std::uint32_t q_heads,
                                                     std::uint32_t kv_heads,
                                                     std::uint32_t head_dim) {
  const std::uint64_t attended =
      static_cast<std::uint64_t>(kTopIndexerBlocks) * kIndexerBlockTokens +
      kIndexerBlockTokens;
  return 2 * kv_heads * attended * head_dim + q_heads * attended +
         static_cast<std::uint64_t>(q_heads) * kValueSplitGroups * head_dim;
}

// Host reference: resolves every token through the block table, dequantizes
// its row and runs the contiguous attention math on the resolved KV. Throws
// std::invalid_argument on an unusable layout and std::out_of_range when the
// table is too short.
inline std::vector<float> paged_sparse_attn_reference(
    const float* q, std::span<const BlockTableEntry> table,
    const IndexerSelection& selection, const std::uint8_t* gpu_pool,
    const std::uint8_t* host_pool, std::uint64_t block_bytes,
    std::uint32_t seq_len, std::uint32_t q_heads, std::uint32_t kv_heads,
    std::uint32_t head_dim, const KvRowLayout& rows) {
  rows.validate();
  if (rows.kv_dim != kv_heads * head_dim)
    throw std::invalid_argument("paged_sparse_attn: row width does not match kv geometry");
  if (block_bytes < static_cast<std::uint64_t>(kPhysicalBlockTokens) * rows.row_bytes())
    throw std::invalid_argument("paged_sparse_attn: block smaller than its token rows");

  const std::uint32_t kv_row = kv_heads * head_dim;
  std::vector<float> k(static_cast<std::size_t>(seq_len) * kv_row, 0.0f);
  std::vector<float> v(k.size(), 0.0f);
  for (std::uint32_t token = 0; token < seq_len; ++token) {
    const std::uint64_t logical = token / kPhysicalBlockTokens;
    if (logical >= table.size())
      throw std::out_of_range("paged_sparse_attn: block table does not cover the sequence");
    const BlockTableEntry& entry = table[logical];
    if (!entry.allocated())
      throw std::invalid_argument("paged_sparse_attn: unallocated block in the table");
    const std::uint8_t* base = entry.tier == BlockTier::Gpu ? gpu_pool : host_pool;
    if (base == nullptr)
      throw std::invalid_argument("paged_sparse_attn: block tier has no pool pointer");
    const std::uint8_t* row = base + entry.physical_slot * block_bytes +
                             (token % kPhysicalBlockTokens) * rows.row_bytes();
    for (std::uint32_t i = 0; i < kv_row; ++i) {
      k[static_cast<std::size_t>(token) * kv_row + i] = kv_row_element(row, rows, i);
      v[static_cast<std::size_t>(token) * kv_row + i] =
          kv_row_element(row, rows, kv_row + i);
    }
  }
  return sparse_attn_contiguous_reference(q, k.data(), v.data(), selection, seq_len,
                                          q_heads, kv_heads, head_dim);
}

// Device entry point (sparse_attention_paged.cu). `table` is the host block
// table; `table_device` is a caller-owned staging buffer of at least table_len
// entries (persistent across calls so the per-call allocation disappears).
// gpu_pool/host_pool are device-visible bases. `scratch` holds the decoded K
// and V of the attended tokens, 2 * kv_heads * kMaxAttendedTokens * head_dim
// floats (kMaxAttendedTokens = kTopIndexerBlocks * kIndexerBlockTokens +
// kIndexerBlockTokens): the query heads of one KV head share the decode.
void paged_sparse_attn(const float* q, const BlockTableEntry* table,
                       BlockTableEntry* table_device, std::uint32_t table_len,
                       const IndexerSelection& selection, const std::uint8_t* gpu_pool,
                       const std::uint8_t* host_pool, std::uint64_t block_bytes,
                       std::uint32_t seq_len, std::uint32_t q_heads,
                       std::uint32_t kv_heads, std::uint32_t head_dim,
                       const KvRowLayout& rows, float* scratch, float* out,
                       void* stream);

}  // namespace engine
