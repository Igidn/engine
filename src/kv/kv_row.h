#pragma once

// Layout of one token row of a QSA KV block. A row holds, in order, the
// layer's k vector, its v vector and the raw indexer key, each stored as
// whole 32-element blocks of the configured dtype. Rows are packed back to
// back inside a physical block (kPhysicalBlockTokens rows) and the block is
// padded to the 4 KiB transport unit, so fetch/demote stay dtype-agnostic
// byte copies.

#include <cstdint>
#include <stdexcept>

#include "config/engine_config.h"
#include "core/block_table.h"
#include "kv/block_store.h"

// The geometry helpers are plain arithmetic and also run inside the CUDA
// kernels; host-only builds see them as ordinary inline functions.
#if defined(__CUDACC__)
#define ENGINE_KV_HD __host__ __device__
#else
#define ENGINE_KV_HD
#endif

namespace engine {

// Elements of one quantized KV block (ggml block size).
inline constexpr std::uint32_t kKvBlockElements = 32;

// Bytes of one 32-element KV block: q8_0 is an fp16 scale plus 32 int8
// values, q4_0 an fp16 scale plus 16 packed nibble pairs.
ENGINE_KV_HD constexpr std::uint32_t kv_block_bytes(KvDtype dtype) {
  switch (dtype) {
    case KvDtype::Q8_0: return 34;
    case KvDtype::Q4_0: return 18;
  }
  return 0;
}

// Element geometry of a KV row. Every section length must be a multiple of
// kKvBlockElements, so an element index maps to its block by plain division
// and the k/v/indexer sections never share a block.
struct KvRowLayout {
  KvDtype dtype = KvDtype::Q8_0;
  std::uint32_t kv_dim = 0;       // k elements (v has the same width)
  std::uint32_t indexer_dim = 0;  // raw indexer key elements

  ENGINE_KV_HD std::uint32_t elements() const { return 2 * kv_dim + indexer_dim; }
  ENGINE_KV_HD std::uint32_t indexer_offset() const { return 2 * kv_dim; }
  ENGINE_KV_HD std::uint32_t blocks() const { return elements() / kKvBlockElements; }
  ENGINE_KV_HD std::uint32_t row_bytes() const { return blocks() * kv_block_bytes(dtype); }

  // One physical block: kPhysicalBlockTokens rows plus tail padding up to the
  // transport unit.
  std::uint64_t physical_block_bytes() const {
    const std::uint64_t raw =
        static_cast<std::uint64_t>(kPhysicalBlockTokens) * row_bytes();
    return (raw + kFetchBlockBytes - 1) / kFetchBlockBytes * kFetchBlockBytes;
  }

  void validate() const {
    if (kv_dim == 0) throw std::invalid_argument("KV row: empty k/v vectors");
    if (kv_block_bytes(dtype) == 0) throw std::invalid_argument("KV row: unknown dtype");
    if (kv_dim % kKvBlockElements != 0 || indexer_dim % kKvBlockElements != 0)
      throw std::invalid_argument("KV row: sections must be whole 32-element blocks");
  }
};

}  // namespace engine

#undef ENGINE_KV_HD
