#pragma once

// Quantized weight formats shared by the GEMV/GEMM kernels and their host
// reference code. Block structs mirror the ggml layouts byte for byte; the
// dequant helpers are host/device portable so the CUDA kernels and the CPU
// tests run the exact same arithmetic.

#include <bit>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "gguf/gguf_loader.h"
#include "kernels/quant_tables.h"
#include "gguf/gguf_reader.h"

#if defined(__CUDACC__)
#define ENGINE_HD __host__ __device__
#else
#define ENGINE_HD
#endif

namespace engine {

// ---------------------------------------------------------------- fp16

ENGINE_HD inline float half_to_float(std::uint16_t half) {
  const std::uint32_t sign = static_cast<std::uint32_t>(half & 0x8000u) << 16;
  const std::uint32_t exponent = (half >> 10) & 0x1fu;
  std::uint32_t mantissa = half & 0x3ffu;
  std::uint32_t bits = 0;
  if (exponent == 0) {
    if (mantissa == 0) {
      bits = sign;
    } else {
      int shift = 0;
      while ((mantissa & 0x400u) == 0) {
        mantissa <<= 1;
        ++shift;
      }
      mantissa &= 0x3ffu;
      bits = sign | (static_cast<std::uint32_t>(127 - 14 - shift) << 23) |
             (mantissa << 13);
    }
  } else if (exponent == 31) {
    bits = sign | 0x7f800000u | (mantissa << 13);
  } else {
    bits = sign | ((exponent - 15 + 127) << 23) | (mantissa << 13);
  }
#if defined(__CUDA_ARCH__)
  return __int_as_float(static_cast<int>(bits));
#else
  return std::bit_cast<float>(bits);
#endif
}

// Round-to-nearest-even fp32 -> fp16, the inverse of half_to_float and the
// same rounding ggml's GGML_FP32_TO_FP16 performs.
ENGINE_HD inline std::uint16_t float_to_half(float value) {
#if defined(__CUDA_ARCH__)
  const std::uint32_t bits = __float_as_uint(value);
#else
  const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
#endif
  const std::uint32_t sign = bits & 0x80000000u;
  const std::uint32_t magnitude = bits & 0x7fffffffu;
  std::uint32_t half = 0;
  if (magnitude >= 0x47800000u) {  // overflow to inf, or inf/nan
    half = magnitude > 0x7f800000u ? 0x7e00u : 0x7c00u;
  } else if (magnitude < 0x38800000u) {  // half subnormal range
    const std::uint32_t exponent = magnitude >> 23;
    if (exponent >= 102) {  // >= 2^-25: rounds into the subnormal mantissa
      const std::uint32_t mantissa = (magnitude & 0x7fffffu) | 0x800000u;
      const std::uint32_t shift = 126 - exponent;
      half = (mantissa + (1u << (shift - 1)) - 1 + ((mantissa >> shift) & 1u)) >> shift;
    }
  } else {  // normal: rebias the exponent and round the mantissa to 10 bits
    const std::uint32_t exponent = (magnitude >> 23) - 112;
    std::uint32_t mantissa = magnitude & 0x7fffffu;
    mantissa += 0x0fffu + ((mantissa >> 13) & 1u);
    const std::uint32_t carry = mantissa >> 23;
    half = ((exponent + carry) << 10) | ((mantissa & 0x7fffffu) >> 13);
  }
  return static_cast<std::uint16_t>((sign >> 16) | half);
}

// ---------------------------------------------------------------- blocks

// 32 elements in 18 bytes: fp16 scale + 16 bytes of nibbles. Elements
// [0, 16) use the low nibbles, [16, 32) the high nibbles.
struct BlockQ4_0 {
  std::uint16_t d;
  std::uint8_t qs[16];
};
static_assert(sizeof(BlockQ4_0) == 18);

struct BlockQ4_1 {
  std::uint16_t d;
  std::uint16_t m;
  std::uint8_t qs[16];
};
static_assert(sizeof(BlockQ4_1) == 20);

struct BlockQ5_0 {
  std::uint16_t d;
  std::uint8_t qh[4];
  std::uint8_t qs[16];
};
static_assert(sizeof(BlockQ5_0) == 22);

struct BlockQ5_1 {
  std::uint16_t d;
  std::uint16_t m;
  std::uint8_t qh[4];
  std::uint8_t qs[16];
};
static_assert(sizeof(BlockQ5_1) == 24);

struct BlockQ8_0 {
  std::uint16_t d;
  std::int8_t qs[32];
};
static_assert(sizeof(BlockQ8_0) == 34);

// Non-linear 4-bit codebook (ggml iq4_nl), same nibble packing as Q4_0.
struct BlockIQ4Nl {
  std::uint16_t d;
  std::uint8_t qs[16];
};
static_assert(sizeof(BlockIQ4Nl) == 18);

// Super-block formats: 256 elements per block (ggml QK_K).
struct BlockQ4K {
  std::uint16_t d;
  std::uint16_t dmin;
  std::uint8_t scales[12];
  std::uint8_t qs[128];
};
static_assert(sizeof(BlockQ4K) == 144);

struct BlockQ5K {
  std::uint16_t d;
  std::uint16_t dmin;
  std::uint8_t scales[12];
  std::uint8_t qh[32];
  std::uint8_t qs[128];
};
static_assert(sizeof(BlockQ5K) == 176);

struct BlockQ6K {
  std::uint8_t ql[128];
  std::uint8_t qh[64];
  std::int8_t scales[16];
  std::uint16_t d;
};
static_assert(sizeof(BlockQ6K) == 210);

struct BlockIQ2Xxs {
  std::uint16_t d;
  std::uint16_t qs[32];
};
static_assert(sizeof(BlockIQ2Xxs) == 66);

struct BlockIQ2Xs {
  std::uint16_t d;
  std::uint16_t qs[32];
  std::uint8_t scales[8];
};
static_assert(sizeof(BlockIQ2Xs) == 74);

struct BlockIQ2S {
  std::uint16_t d;
  std::uint8_t qs[64];
  std::uint8_t qh[8];
  std::uint8_t scales[8];
};
static_assert(sizeof(BlockIQ2S) == 82);

struct BlockIQ3S {
  std::uint16_t d;
  std::uint8_t qs[64];
  std::uint8_t qh[8];
  std::uint8_t signs[32];
  std::uint8_t scales[4];
};
static_assert(sizeof(BlockIQ3S) == 110);

struct BlockIQ4Xs {
  std::uint16_t d;
  std::uint16_t scales_h;
  std::uint8_t scales_l[4];
  std::uint8_t qs[128];
};
static_assert(sizeof(BlockIQ4Xs) == 136);

struct BlockBF16 {
  std::uint16_t bits;
};
static_assert(sizeof(BlockBF16) == 2);

// Plain f32 element, so dense f32 weights share the same matvec path.
struct BlockF32 {
  float value;
};
static_assert(sizeof(BlockF32) == 4);

inline constexpr std::int8_t kIq4NlValues[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

#if defined(__CUDACC__)
// Device copy in global memory: the nibble index is different in every lane,
// and a divergent __constant__ lookup serializes per distinct address while
// a global lookup coalesces into one sector. Not const so nvcc keeps it in
// global memory instead of the constant bank.
__device__ std::int8_t kIq4NlValuesDevice[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
#endif

// Host reference on the array above; device code reads the global table.
ENGINE_HD inline std::int8_t iq4nl_value(int index) {
#if defined(__CUDA_ARCH__)
  return kIq4NlValuesDevice[index];
#else
  switch (index) {
    case 0: return -127;
    case 1: return -104;
    case 2: return -83;
    case 3: return -65;
    case 4: return -49;
    case 5: return -35;
    case 6: return -22;
    case 7: return -10;
    case 8: return 1;
    case 9: return 13;
    case 10: return 25;
    case 11: return 38;
    case 12: return 53;
    case 13: return 69;
    case 14: return 89;
    case 15: return 113;
  }
  return 0;
#endif
}

template <typename Block>
struct BlockTraits;

template <>
struct BlockTraits<BlockQ4_0> {
  static constexpr std::uint32_t kElements = 32;
  static constexpr GgufType kType = GgufType::Q4_0;
};
template <>
struct BlockTraits<BlockQ4_1> {
  static constexpr std::uint32_t kElements = 32;
  static constexpr GgufType kType = GgufType::Q4_1;
};
template <>
struct BlockTraits<BlockQ5_0> {
  static constexpr std::uint32_t kElements = 32;
  static constexpr GgufType kType = GgufType::Q5_0;
};
template <>
struct BlockTraits<BlockQ5_1> {
  static constexpr std::uint32_t kElements = 32;
  static constexpr GgufType kType = GgufType::Q5_1;
};
template <>
struct BlockTraits<BlockQ8_0> {
  static constexpr std::uint32_t kElements = 32;
  static constexpr GgufType kType = GgufType::Q8_0;
};
template <>
struct BlockTraits<BlockIQ4Nl> {
  static constexpr std::uint32_t kElements = 32;
  static constexpr GgufType kType = GgufType::IQ4_NL;
};

template <>
struct BlockTraits<BlockQ4K> {
  static constexpr std::uint32_t kElements = 256;
  static constexpr GgufType kType = GgufType::Q4_K;
};
template <>
struct BlockTraits<BlockQ5K> {
  static constexpr std::uint32_t kElements = 256;
  static constexpr GgufType kType = GgufType::Q5_K;
};
template <>
struct BlockTraits<BlockQ6K> {
  static constexpr std::uint32_t kElements = 256;
  static constexpr GgufType kType = GgufType::Q6_K;
};
template <>
struct BlockTraits<BlockIQ2Xxs> {
  static constexpr std::uint32_t kElements = 256;
  static constexpr GgufType kType = GgufType::IQ2_XXS;
};
template <>
struct BlockTraits<BlockIQ2Xs> {
  static constexpr std::uint32_t kElements = 256;
  static constexpr GgufType kType = GgufType::IQ2_XS;
};
template <>
struct BlockTraits<BlockIQ2S> {
  static constexpr std::uint32_t kElements = 256;
  static constexpr GgufType kType = GgufType::IQ2_S;
};
template <>
struct BlockTraits<BlockIQ3S> {
  static constexpr std::uint32_t kElements = 256;
  static constexpr GgufType kType = GgufType::IQ3_S;
};
template <>
struct BlockTraits<BlockIQ4Xs> {
  static constexpr std::uint32_t kElements = 256;
  static constexpr GgufType kType = GgufType::IQ4_XS;
};
template <>
struct BlockTraits<BlockBF16> {
  static constexpr std::uint32_t kElements = 1;
  static constexpr GgufType kType = GgufType::BF16;
};
template <>
struct BlockTraits<BlockF32> {
  static constexpr std::uint32_t kElements = 1;
  static constexpr GgufType kType = GgufType::F32;
};

// ------------------------------------------------------------ dequant

ENGINE_HD inline float block_element(const BlockQ4_0& block, int index) {
  const int q = index < 16 ? (block.qs[index] & 0x0f) : (block.qs[index - 16] >> 4);
  return half_to_float(block.d) * static_cast<float>(q - 8);
}

ENGINE_HD inline float block_element(const BlockQ4_1& block, int index) {
  const int q = index < 16 ? (block.qs[index] & 0x0f) : (block.qs[index - 16] >> 4);
  return half_to_float(block.d) * static_cast<float>(q) + half_to_float(block.m);
}

ENGINE_HD inline float block_element(const BlockQ5_0& block, int index) {
  const std::uint8_t high =
      static_cast<std::uint8_t>((block.qh[index / 8] >> (index % 8)) & 1u);
  const int q = index < 16 ? (block.qs[index] & 0x0f) : (block.qs[index - 16] >> 4);
  return half_to_float(block.d) * static_cast<float>((q | (high << 4)) - 16);
}

ENGINE_HD inline float block_element(const BlockQ5_1& block, int index) {
  const std::uint8_t high =
      static_cast<std::uint8_t>((block.qh[index / 8] >> (index % 8)) & 1u);
  const int q = index < 16 ? (block.qs[index] & 0x0f) : (block.qs[index - 16] >> 4);
  return half_to_float(block.d) * static_cast<float>(q | (high << 4)) +
         half_to_float(block.m);
}

ENGINE_HD inline float block_element(const BlockQ8_0& block, int index) {
  return half_to_float(block.d) * static_cast<float>(block.qs[index]);
}

ENGINE_HD inline float block_element(const BlockIQ4Nl& block, int index) {
  const int q = index < 16 ? (block.qs[index] & 0x0f) : (block.qs[index - 16] >> 4);
  return half_to_float(block.d) * static_cast<float>(iq4nl_value(q));
}

ENGINE_HD inline void get_scale_min_k4(int j, const std::uint8_t* q, std::uint8_t& d,
                                      std::uint8_t& m) {
  if (j < 4) {
    d = q[j] & 63;
    m = q[j + 4] & 63;
  } else {
    d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
    m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
  }
}

ENGINE_HD inline float block_element(const BlockQ4K& block, int index) {
  const int il = index / 64;
  const int within = index % 64;
  const int half = within / 32;
  const int w = within % 32;
  const int ir = w / 4;
  const int l = w % 4;
  const std::uint8_t q = block.qs[32 * il + 4 * ir + l];
  const int nibble = half == 0 ? (q & 0x0F) : (q >> 4);
  std::uint8_t scale = 0;
  std::uint8_t min = 0;
  get_scale_min_k4(2 * il + half, block.scales, scale, min);
  return half_to_float(block.d) * static_cast<float>(scale) * static_cast<float>(nibble) -
         half_to_float(block.dmin) * static_cast<float>(min);
}

ENGINE_HD inline float block_element(const BlockQ5K& block, int index) {
  const int il = index / 64;
  const int within = index % 64;
  const int half = within / 32;
  const int w = within % 32;
  const int ir = w / 2;
  const int offset = w % 2;
  const std::uint8_t ql = block.qs[32 * il + 2 * ir + offset];
  const int nibble = half == 0 ? (ql & 0x0F) : (ql >> 4);
  const int high = (block.qh[2 * ir + offset] & (1 << (2 * il + half))) ? 16 : 0;
  std::uint8_t scale = 0;
  std::uint8_t min = 0;
  get_scale_min_k4(2 * il + half, block.scales, scale, min);
  return half_to_float(block.d) * static_cast<float>(scale) *
             static_cast<float>(nibble + high) -
         half_to_float(block.dmin) * static_cast<float>(min);
}

ENGINE_HD inline float block_element(const BlockQ6K& block, int index) {
  const int ip = index / 128;
  const int within = index % 128;
  const int il = within % 32;
  const int quarter = within / 32;
  const int ql_index = 64 * ip + il + ((quarter == 1 || quarter == 3) ? 32 : 0);
  const std::uint8_t ql = block.ql[ql_index];
  const int shift = (quarter >= 2) ? 4 : 0;
  const int qh = block.qh[32 * ip + il];
  const int q = ((ql >> shift) & 0x0F) | (((qh >> (2 * quarter)) & 3) << 4);
  const int is = 8 * ip + il / 16;
  return half_to_float(block.d) * static_cast<float>(block.scales[is + 2 * quarter]) *
         static_cast<float>(q - 32);
}

ENGINE_HD inline float block_element(const BlockF32& block, int) { return block.value; }

ENGINE_HD inline float block_element(const BlockBF16& block, int) {
  const std::uint32_t bits = static_cast<std::uint32_t>(block.bits) << 16;
#if defined(__CUDA_ARCH__)
  return __uint_as_float(bits);
#else
  return std::bit_cast<float>(bits);
#endif
}

ENGINE_HD inline float grid_byte(std::uint64_t entry, int index) {
  return static_cast<float>((entry >> (8 * index)) & 0xFF);
}

ENGINE_HD inline float signed_grid_byte(std::uint64_t entry, std::uint8_t signs,
                                       int index) {
  const float magnitude = grid_byte(entry, index);
  return (signs & quant_tables::kmask_iq2xs[index]) ? -magnitude : magnitude;
}

ENGINE_HD inline float block_element(const BlockIQ2Xxs& block, int index) {
  const int ib = index / 32;
  const int within = index % 32;
  const int il = within / 8;
  const int j = within % 8;
  const std::uint16_t* q2 = block.qs + 4 * ib;
  const std::uint8_t aux8 = reinterpret_cast<const std::uint8_t*>(q2)[il];
  const std::uint32_t aux32 =
      static_cast<std::uint32_t>(q2[2]) | (static_cast<std::uint32_t>(q2[3]) << 16);
  const float d = half_to_float(block.d) * (0.5f + static_cast<float>(aux32 >> 28)) * 0.25f;
  const std::uint8_t signs = quant_tables::ksigns_iq2xs[(aux32 >> (7 * il)) & 127];
  return d * signed_grid_byte(quant_tables::iq2xxs_grid[aux8], signs, j);
}

ENGINE_HD inline float block_element(const BlockIQ2Xs& block, int index) {
  const int ib = index / 32;
  const int within = index % 32;
  const int il = within / 8;
  const int j = within % 8;
  const std::uint16_t q = block.qs[4 * ib + il];
  const float d = half_to_float(block.d) *
                  (0.5f + static_cast<float>((block.scales[ib] >> (4 * (il / 2))) & 0xF)) *
                  0.25f;
  const std::uint8_t signs = quant_tables::ksigns_iq2xs[q >> 9];
  return d * signed_grid_byte(quant_tables::iq2xs_grid[q & 511], signs, j);
}

ENGINE_HD inline float block_element(const BlockIQ2S& block, int index) {
  const int ib = index / 32;
  const int within = index % 32;
  const int il = within / 8;
  const int j = within % 8;
  const std::uint32_t grid_index =
      block.qs[4 * ib + il] | ((block.qh[ib] << (8 - 2 * il)) & 0x300);
  const float d = half_to_float(block.d) *
                  (0.5f + static_cast<float>((block.scales[ib] >> (4 * (il / 2))) & 0xF)) *
                  0.25f;
  const std::uint8_t signs = block.qs[32 + 4 * ib + il];
  return d * signed_grid_byte(quant_tables::iq2s_grid[grid_index], signs, j);
}

ENGINE_HD inline float block_element(const BlockIQ3S& block, int index) {
  const int ib = index / 32;
  const int within = index % 32;
  const int il = within / 8;
  const int j = within % 8;
  const std::uint8_t* qs = block.qs + 8 * ib;
  const std::uint32_t grid1 =
      qs[2 * il] | ((static_cast<std::uint32_t>(block.qh[ib]) << (8 - 2 * il)) & 256);
  const std::uint32_t grid2 =
      qs[2 * il + 1] | ((static_cast<std::uint32_t>(block.qh[ib]) << (7 - 2 * il)) & 256);
  const float d = half_to_float(block.d) *
                  (1.0f + 2.0f * static_cast<float>((block.scales[ib / 2] >> (4 * (ib % 2))) & 0xF));
  const std::uint8_t signs = block.signs[4 * ib + il];
  const std::uint32_t entry = j < 4 ? quant_tables::iq3s_grid[grid1]
                                   : quant_tables::iq3s_grid[grid2];
  const float magnitude = grid_byte(entry, j % 4);
  return (signs & quant_tables::kmask_iq2xs[j]) ? -d * magnitude : d * magnitude;
}

ENGINE_HD inline float block_element(const BlockIQ4Xs& block, int index) {
  const int ib = index / 32;
  const int within = index % 32;
  const int half = within / 16;
  const int position = within % 16;
  const int il = position / 4;
  const int j = position % 4;
  const std::uint8_t q = block.qs[16 * ib + 4 * il + j];
  const int scale = ((block.scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF) |
                    ((static_cast<int>(block.scales_h >> (2 * ib)) & 3) << 4);
  const float d = half_to_float(block.d) * static_cast<float>(scale - 32);
  const int nibble = half == 0 ? (q & 0xF) : (q >> 4);
  return d * static_cast<float>(iq4nl_value(nibble));
}

template <typename Block>
ENGINE_HD void dequantize_block_row(const Block* blocks, float* out, int elements) {
  constexpr int kElements = static_cast<int>(BlockTraits<Block>::kElements);
  for (int i = 0; i < elements; ++i) {
    out[i] = block_element(blocks[i / kElements], i % kElements);
  }
}

// ------------------------------------------------------- chunked dot product

// A 32-element chunk of one quant block: the block header (scale, min, grid
// entry) is decoded once per chunk instead of once per element, and the chunk's
// weight bytes are one contiguous run. `dot(block, chunk, x)` returns
// sum_i x[i] * dequant(block, chunk * 32 + i).
constexpr int kChunkElements = 32;

template <typename Block>
struct ChunkDot {
  static constexpr int kElements = static_cast<int>(BlockTraits<Block>::kElements);
  static constexpr int kChunk = kElements < kChunkElements ? kElements : kChunkElements;
  static constexpr int kChunksPerBlock = kElements / kChunk;
  ENGINE_HD static float dot(const Block& block, int chunk, const float* x) {
    float sum = 0.0f;
    for (int i = 0; i < kChunk; ++i)
      sum += x[i] * block_element(block, chunk * kChunk + i);
    return sum;
  }
};

// 32 elements packed as 16 bytes: qs[i]'s low nibble is element i, its high
// nibble element i + 16. `offset` is added to every nibble (Q4_0 uses -8).
ENGINE_HD inline float nibble_pair_dot(const std::uint8_t* qs, const float* x,
                                      int offset) {
  float sum = 0.0f;
  for (int i = 0; i < 16; ++i) {
    const std::uint8_t q = qs[i];
    sum += x[i] * static_cast<float>(static_cast<int>(q & 0x0F) + offset) +
           x[i + 16] * static_cast<float>(static_cast<int>(q >> 4) + offset);
  }
  return sum;
}

template <>
struct ChunkDot<BlockQ4_0> {
  static constexpr int kChunk = 32;
  static constexpr int kChunksPerBlock = 1;
  ENGINE_HD static float dot(const BlockQ4_0& block, int, const float* x) {
    return half_to_float(block.d) * nibble_pair_dot(block.qs, x, -8);
  }
};

template <>
struct ChunkDot<BlockQ8_0> {
  static constexpr int kChunk = 32;
  static constexpr int kChunksPerBlock = 1;
  ENGINE_HD static float dot(const BlockQ8_0& block, int, const float* x) {
    float sum = 0.0f;
    for (int i = 0; i < 32; ++i) sum += x[i] * static_cast<float>(block.qs[i]);
    return half_to_float(block.d) * sum;
  }
};

template <>
struct ChunkDot<BlockIQ4Nl> {
  static constexpr int kChunk = 32;
  static constexpr int kChunksPerBlock = 1;
  ENGINE_HD static float dot(const BlockIQ4Nl& block, int, const float* x) {
    const std::uint8_t* qs = block.qs;
    float sum = 0.0f;
    for (int i = 0; i < 16; ++i) {
      const std::uint8_t q = qs[i];
      sum += x[i] * static_cast<float>(iq4nl_value(q & 0x0F)) +
             x[i + 16] * static_cast<float>(iq4nl_value(q >> 4));
    }
    return half_to_float(block.d) * sum;
  }
};

template <>
struct ChunkDot<BlockIQ4Xs> {
  static constexpr int kChunk = 32;
  static constexpr int kChunksPerBlock = 8;
  ENGINE_HD static float dot(const BlockIQ4Xs& block, int chunk, const float* x) {
    const int scale = ((block.scales_l[chunk / 2] >> (4 * (chunk % 2))) & 0xF) |
                      ((static_cast<int>(block.scales_h >> (2 * chunk)) & 3) << 4);
    const float d = half_to_float(block.d) * static_cast<float>(scale - 32);
    const std::uint8_t* qs = block.qs + 16 * chunk;
    float sum = 0.0f;
    for (int i = 0; i < 16; ++i) {
      const std::uint8_t q = qs[i];
      sum += x[i] * static_cast<float>(iq4nl_value(q & 0x0F)) +
             x[i + 16] * static_cast<float>(iq4nl_value(q >> 4));
    }
    return d * sum;
  }
};

// One 8-element grid group of the IQ2/IQ3 codebooks: entry is the packed
// magnitudes, signs the sign mask.
ENGINE_HD inline float grid_group_dot(std::uint64_t entry, std::uint8_t signs,
                                      const float* x) {
  float sum = 0.0f;
  for (int j = 0; j < 8; ++j) {
    const float magnitude = static_cast<float>((entry >> (8 * j)) & 0xFF);
    sum += x[j] * ((signs & quant_tables::kmask_iq2xs[j]) ? -magnitude : magnitude);
  }
  return sum;
}

template <>
struct ChunkDot<BlockIQ2Xxs> {
  static constexpr int kChunk = 32;
  static constexpr int kChunksPerBlock = 8;
  ENGINE_HD static float dot(const BlockIQ2Xxs& block, int chunk, const float* x) {
    const std::uint16_t* q2 = block.qs + 4 * chunk;
    const std::uint32_t aux32 = static_cast<std::uint32_t>(q2[2]) |
                                (static_cast<std::uint32_t>(q2[3]) << 16);
    const float d =
        half_to_float(block.d) * (0.5f + static_cast<float>(aux32 >> 28)) * 0.25f;
    const std::uint8_t* aux8 = reinterpret_cast<const std::uint8_t*>(q2);
    float sum = 0.0f;
    for (int il = 0; il < 4; ++il) {
      sum += grid_group_dot(quant_tables::iq2xxs_grid[aux8[il]],
                            quant_tables::ksigns_iq2xs[(aux32 >> (7 * il)) & 127],
                            x + 8 * il);
    }
    return d * sum;
  }
};

template <>
struct ChunkDot<BlockIQ2Xs> {
  static constexpr int kChunk = 32;
  static constexpr int kChunksPerBlock = 8;
  ENGINE_HD static float dot(const BlockIQ2Xs& block, int chunk, const float* x) {
    const float base = half_to_float(block.d) * 0.25f;
    float sum = 0.0f;
    for (int pair = 0; pair < 2; ++pair) {
      const float d = base * (0.5f + static_cast<float>((block.scales[chunk] >> (4 * pair)) & 0xF));
      for (int k = 0; k < 2; ++k) {
        const int il = 2 * pair + k;
        const std::uint16_t q = block.qs[4 * chunk + il];
        sum += d * grid_group_dot(quant_tables::iq2xs_grid[q & 511],
                                  quant_tables::ksigns_iq2xs[q >> 9], x + 8 * il);
      }
    }
    return sum;
  }
};

template <>
struct ChunkDot<BlockIQ2S> {
  static constexpr int kChunk = 32;
  static constexpr int kChunksPerBlock = 8;
  ENGINE_HD static float dot(const BlockIQ2S& block, int chunk, const float* x) {
    const float base = half_to_float(block.d) * 0.25f;
    float sum = 0.0f;
    for (int pair = 0; pair < 2; ++pair) {
      const float d = base * (0.5f + static_cast<float>((block.scales[chunk] >> (4 * pair)) & 0xF));
      for (int k = 0; k < 2; ++k) {
        const int il = 2 * pair + k;
        const std::uint32_t grid_index =
            block.qs[4 * chunk + il] |
            ((static_cast<std::uint32_t>(block.qh[chunk]) << (8 - 2 * il)) & 0x300);
        sum += d * grid_group_dot(quant_tables::iq2s_grid[grid_index],
                                  block.qs[32 + 4 * chunk + il], x + 8 * il);
      }
    }
    return sum;
  }
};


// ------------------------------------------------------------- tables

struct QuantTypeInfo {
  std::uint32_t block_elements = 0;
  std::uint32_t block_bytes = 0;
  bool supported = false;
};

constexpr QuantTypeInfo quant_type_info(GgufType type) {
  switch (type) {
    case GgufType::F32: return {1, 4, true};
    case GgufType::F16: return {1, 2, true};
    case GgufType::BF16: return {1, 2, true};
    case GgufType::Q4_0: return {32, 18, true};
    case GgufType::Q4_1: return {32, 20, true};
    case GgufType::Q5_0: return {32, 22, true};
    case GgufType::Q5_1: return {32, 24, true};
    case GgufType::Q8_0: return {32, 34, true};
    case GgufType::IQ4_NL: return {32, 18, true};
    case GgufType::Q4_K: return {256, 144, true};
    case GgufType::Q5_K: return {256, 176, true};
    case GgufType::Q6_K: return {256, 210, true};
    case GgufType::IQ2_XXS: return {256, 66, true};
    case GgufType::IQ2_XS: return {256, 74, true};
    case GgufType::IQ2_S: return {256, 82, true};
    case GgufType::IQ3_S: return {256, 110, true};
    case GgufType::IQ4_XS: return {256, 136, true};
    case GgufType::Q2_K: return {256, 84, false};
    case GgufType::Q3_K: return {256, 110, false};
    default: return {};
  }
}

inline std::uint64_t quantized_row_bytes(GgufType type, std::uint64_t elements) {
  const QuantTypeInfo info = quant_type_info(type);
  if (!info.supported)
    throw std::invalid_argument("unsupported quant type: " +
                                std::string(to_string(type)));
  if (elements % info.block_elements != 0)
    throw std::invalid_argument("element count is not a multiple of the type block");
  return elements / info.block_elements * info.block_bytes;
}

// Host-side dispatch over the supported simple types.
inline void dequantize_row(GgufType type, const std::uint8_t* source, float* out,
                           std::uint64_t elements) {
  switch (type) {
    case GgufType::Q4_0:
      dequantize_block_row(reinterpret_cast<const BlockQ4_0*>(source), out,
                           static_cast<int>(elements));
      return;
    case GgufType::Q4_1:
      dequantize_block_row(reinterpret_cast<const BlockQ4_1*>(source), out,
                           static_cast<int>(elements));
      return;
    case GgufType::Q5_0:
      dequantize_block_row(reinterpret_cast<const BlockQ5_0*>(source), out,
                           static_cast<int>(elements));
      return;
    case GgufType::Q5_1:
      dequantize_block_row(reinterpret_cast<const BlockQ5_1*>(source), out,
                           static_cast<int>(elements));
      return;
    case GgufType::Q8_0:
      dequantize_block_row(reinterpret_cast<const BlockQ8_0*>(source), out,
                           static_cast<int>(elements));
      return;
    case GgufType::IQ4_NL:
      dequantize_block_row(reinterpret_cast<const BlockIQ4Nl*>(source), out,
                           static_cast<int>(elements));
      return;
    case GgufType::Q4_K:
      dequantize_block_row(reinterpret_cast<const BlockQ4K*>(source), out,
                           static_cast<int>(elements));
      return;
    case GgufType::Q5_K:
      dequantize_block_row(reinterpret_cast<const BlockQ5K*>(source), out,
                           static_cast<int>(elements));
      return;
    case GgufType::Q6_K:
      dequantize_block_row(reinterpret_cast<const BlockQ6K*>(source), out,
                           static_cast<int>(elements));
      return;
    case GgufType::IQ4_XS:
      dequantize_block_row(reinterpret_cast<const BlockIQ4Xs*>(source), out,
                           static_cast<int>(elements));
      return;
    case GgufType::BF16:
      dequantize_block_row(reinterpret_cast<const BlockBF16*>(source), out,
                           static_cast<int>(elements));
      return;
#if !defined(__CUDACC__)
    // Grid-based formats are host-reference only: the CUDA build keeps the
    // codebook tables in device constant memory.
    case GgufType::IQ2_XXS:
      dequantize_block_row(reinterpret_cast<const BlockIQ2Xxs*>(source), out,
                           static_cast<int>(elements));
      return;
    case GgufType::IQ2_XS:
      dequantize_block_row(reinterpret_cast<const BlockIQ2Xs*>(source), out,
                           static_cast<int>(elements));
      return;
    case GgufType::IQ2_S:
      dequantize_block_row(reinterpret_cast<const BlockIQ2S*>(source), out,
                           static_cast<int>(elements));
      return;
    case GgufType::IQ3_S:
      dequantize_block_row(reinterpret_cast<const BlockIQ3S*>(source), out,
                           static_cast<int>(elements));
      return;
#endif
    default:
      throw std::invalid_argument("dequantize_row: unsupported type " +
                                  std::string(to_string(type)));
  }
}

// CPU reference for y = W x over a quantized row-major matrix.
inline std::vector<float> matvec_reference(GgufType type,
                                           const std::uint8_t* weights,
                                           const std::vector<float>& x,
                                           std::uint64_t rows,
                                           std::uint64_t cols) {
  if (x.size() != cols) throw std::invalid_argument("matvec_reference: bad x size");
  const std::uint64_t row_bytes = quantized_row_bytes(type, cols);
  std::vector<float> y(rows, 0.0f);
  std::vector<float> row(cols);
  for (std::uint64_t r = 0; r < rows; ++r) {
    dequantize_row(type, weights + r * row_bytes, row.data(), cols);
    float sum = 0.0f;
    for (std::uint64_t c = 0; c < cols; ++c) sum += row[c] * x[c];
    y[r] = sum;
  }
  return y;
}

// ------------------------------------------------------------ launches

// y = W x for a quantized weight matrix; stream is a cudaStream_t as an
// opaque pointer. Implemented in src/kernels/quant_gemv.cu.
void launch_matvec(GgufType type, const std::uint8_t* weights, const float* x,
                   float* y, std::uint64_t rows, std::uint64_t cols, void* stream);
// TensorView overload: shape is GGUF order, shape[0] = input, shape[1] = output.
void launch_matvec(const TensorView& weights, const float* x, float* y,
                   void* stream);

// Y[t][r] = sum_c X[t][c] * W[r][c] for `tokens` input rows (X is
// [tokens][cols], Y is [tokens][rows]): the batched form of launch_matvec.
// Implemented in src/kernels/quant_matmul.cu.
void launch_matmul(GgufType type, const std::uint8_t* weights, const float* x,
                   float* y, std::uint64_t rows, std::uint64_t cols,
                   std::uint64_t tokens, void* stream);
// Same, with an explicit per-token stride of Y (elements between consecutive
// token rows), for outputs carved out of a padded arena.
void launch_matmul(GgufType type, const std::uint8_t* weights, const float* x,
                   float* y, std::uint64_t rows, std::uint64_t cols,
                   std::uint64_t tokens, std::uint64_t y_stride, void* stream);

// Shared expert stack for the grouped MoE kernel. Every expert has the same
// quant type and [expert_rows, expert_cols] shape, `expert_stride_bytes`
// apart in `data`.
struct MoeWeights {
  GgufType type = GgufType::F32;
  const std::uint8_t* data = nullptr;
  std::uint64_t expert_rows = 0;
  std::uint64_t expert_cols = 0;
  std::uint64_t expert_stride_bytes = 0;
};

// y[token] = sum over the token's top-k experts of
// scale * expert_matvec(x[token]). ids and scales are device pointers with
// top_k entries per token. Implemented in src/kernels/quant_gemm_moe.cu.
void launch_grouped_moe(const MoeWeights& weights, const float* x,
                        const std::uint32_t* token_expert_ids,
                        const float* token_expert_scales, std::uint32_t n_tokens,
                        std::uint32_t top_k, float* y, void* stream);

}  // namespace engine
