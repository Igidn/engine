#pragma once

// Sparse attention over a block-table addressed KV pool. A physical block
// holds kPhysicalBlockTokens tokens of one QSA layer, each token row laid out
// as k [kv_heads][head_dim], v [kv_heads][head_dim], then the layer's raw
// indexer key; row_floats is the full row stride. Blocks live in the GPU pool
// or in the (mapped) host tier; the block table says which.

#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

#include "core/block_table.h"
#include "core/contracts.h"
#include "kernels/sparse_attention.h"

namespace engine {

// Host reference: resolves every token through the block table and runs the
// contiguous attention math on the resolved KV. Throws std::invalid_argument
// on an unusable layout and std::out_of_range when the table is too short.
inline std::vector<float> paged_sparse_attn_reference(
    const float* q, std::span<const BlockTableEntry> table,
    const IndexerSelection& selection, const float* gpu_pool,
    const float* host_pool, std::uint64_t block_bytes, std::uint32_t seq_len,
    std::uint32_t q_heads, std::uint32_t kv_heads, std::uint32_t head_dim,
    std::uint32_t row_floats) {
  if (block_bytes % sizeof(float) != 0)
    throw std::invalid_argument("paged_sparse_attn: block bytes not float aligned");
  const std::uint64_t kv_row = static_cast<std::uint64_t>(kv_heads) * head_dim;
  if (row_floats < 2 * kv_row)
    throw std::invalid_argument("paged_sparse_attn: row smaller than its k/v pair");
  if (block_bytes < static_cast<std::uint64_t>(kPhysicalBlockTokens) * row_floats *
                         sizeof(float))
    throw std::invalid_argument("paged_sparse_attn: block smaller than its token rows");

  std::vector<float> k(static_cast<std::size_t>(seq_len) * kv_heads * head_dim, 0.0f);
  std::vector<float> v(k.size(), 0.0f);
  const std::uint64_t block_floats = block_bytes / sizeof(float);
  for (std::uint32_t token = 0; token < seq_len; ++token) {
    const std::uint64_t logical = token / kPhysicalBlockTokens;
    if (logical >= table.size())
      throw std::out_of_range("paged_sparse_attn: block table does not cover the sequence");
    const BlockTableEntry& entry = table[logical];
    if (!entry.allocated())
      throw std::invalid_argument("paged_sparse_attn: unallocated block in the table");
    const float* base = entry.tier == BlockTier::Gpu ? gpu_pool : host_pool;
    if (base == nullptr)
      throw std::invalid_argument("paged_sparse_attn: block tier has no pool pointer");
    const float* row = base + entry.physical_slot * block_floats +
                       (token % kPhysicalBlockTokens) * row_floats;
    for (std::uint64_t i = 0; i < kv_row; ++i) {
      k[static_cast<std::size_t>(token) * kv_row + i] = row[i];
      v[static_cast<std::size_t>(token) * kv_row + i] = row[kv_row + i];
    }
  }
  return sparse_attn_contiguous_reference(q, k.data(), v.data(), selection, seq_len,
                                          q_heads, kv_heads, head_dim);
}

// Device entry point (sparse_attention_paged.cu). `table` is the host block
// table; `table_device` is a caller-owned staging buffer of at least table_len
// entries (persistent across calls so the per-call allocation disappears).
// gpu_pool/host_pool are device-visible bases.
void paged_sparse_attn(const float* q, const BlockTableEntry* table,
                       BlockTableEntry* table_device, std::uint32_t table_len,
                       const IndexerSelection& selection, const float* gpu_pool,
                       const float* host_pool, std::uint64_t block_bytes,
                       std::uint32_t seq_len, std::uint32_t q_heads,
                       std::uint32_t kv_heads, std::uint32_t head_dim,
                       std::uint32_t row_floats, float* out, void* stream);

}  // namespace engine
