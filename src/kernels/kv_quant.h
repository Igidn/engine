#pragma once

// Element codecs for KV rows: quantize one 32-element block into the row and
// read elements back. Host reference code and the CUDA kernels share these
// helpers, so tests exercise the exact arithmetic the kernels run.

#include <cmath>
#include <cstdint>

#include "kernels/quant_types.h"
#include "kv/kv_row.h"

namespace engine {

// One dtype's codec over a KV row: `element` reads the logical element at
// `index` (k, then v, then indexer key), `store` quantizes 32 consecutive
// floats into the block at `dst`.
struct KvCodecQ8_0 {
  static constexpr KvDtype kDtype = KvDtype::Q8_0;

  static ENGINE_HD float element(const std::uint8_t* row, std::uint32_t index) {
    const auto* block = reinterpret_cast<const BlockQ8_0*>(
        row + static_cast<std::size_t>(index / kKvBlockElements) * kv_block_bytes(kDtype));
    return block_element(*block, static_cast<int>(index % kKvBlockElements));
  }

  static ENGINE_HD void store(std::uint8_t* dst, const float* x) {
    BlockQ8_0& block = *reinterpret_cast<BlockQ8_0*>(dst);
    float amax = 0.0f;
    for (std::uint32_t i = 0; i < kKvBlockElements; ++i)
      amax = fmaxf(amax, fabsf(x[i]));
    const float d = amax / 127.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    block.d = float_to_half(d);
    for (std::uint32_t i = 0; i < kKvBlockElements; ++i)
      block.qs[i] = static_cast<std::int8_t>(roundf(x[i] * id));
  }
};

struct KvCodecQ4_0 {
  static constexpr KvDtype kDtype = KvDtype::Q4_0;

  static ENGINE_HD float element(const std::uint8_t* row, std::uint32_t index) {
    const auto* block = reinterpret_cast<const BlockQ4_0*>(
        row + static_cast<std::size_t>(index / kKvBlockElements) * kv_block_bytes(kDtype));
    return block_element(*block, static_cast<int>(index % kKvBlockElements));
  }

  static ENGINE_HD void store(std::uint8_t* dst, const float* x) {
    BlockQ4_0& block = *reinterpret_cast<BlockQ4_0*>(dst);
    float amax = 0.0f;
    float max = 0.0f;
    for (std::uint32_t i = 0; i < kKvBlockElements; ++i) {
      const float magnitude = fabsf(x[i]);
      if (amax < magnitude) {
        amax = magnitude;
        max = x[i];
      }
    }
    const float d = max / -8.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    block.d = float_to_half(d);
    for (std::uint32_t j = 0; j < kKvBlockElements / 2; ++j) {
      const int q0 = static_cast<int>(roundf(x[j] * id)) + 8;
      const int q1 = static_cast<int>(roundf(x[j + kKvBlockElements / 2] * id)) + 8;
      block.qs[j] = static_cast<std::uint8_t>(
          (q0 < 0 ? 0 : q0 > 15 ? 15 : q0) | ((q1 < 0 ? 0 : q1 > 15 ? 15 : q1) << 4));
    }
  }
};

// Runtime-dtype facade for host reference code (kernels dispatch on a template
// parameter instead).
ENGINE_HD inline float kv_row_element(const std::uint8_t* row,
                                     const KvRowLayout& layout,
                                     std::uint32_t index) {
  if (layout.dtype == KvDtype::Q8_0) return KvCodecQ8_0::element(row, index);
  return KvCodecQ4_0::element(row, index);
}

ENGINE_HD inline void kv_store_block(std::uint8_t* dst, KvDtype dtype, const float* x) {
  if (dtype == KvDtype::Q8_0) {
    KvCodecQ8_0::store(dst, x);
    return;
  }
  KvCodecQ4_0::store(dst, x);
}

// Source floats of block `block` of a row: k, then v, then the indexer key.
ENGINE_HD inline const float* kv_block_source(const KvRowLayout& layout,
                                              std::uint32_t block, const float* k,
                                              const float* v, const float* indexer_k) {
  const std::uint32_t first = block * kKvBlockElements;
  if (first < layout.kv_dim) return k + first;
  if (first < layout.indexer_offset()) return v + (first - layout.kv_dim);
  return indexer_k + (first - layout.indexer_offset());
}

// Quantizes the k, v and indexer sections of one token row.
ENGINE_HD inline void kv_store_row(std::uint8_t* row, const KvRowLayout& layout,
                                   const float* k, const float* v,
                                   const float* indexer_k) {
  for (std::uint32_t block = 0; block < layout.blocks(); ++block) {
    kv_store_block(row + static_cast<std::size_t>(block) * kv_block_bytes(layout.dtype),
                   layout.dtype, kv_block_source(layout, block, k, v, indexer_k));
  }
}

}  // namespace engine
