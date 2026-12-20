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
      bits = sign | (static_cast<std::uint32_t>(127 - 15 - shift) << 23) |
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

inline constexpr std::int8_t kIq4NlValues[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// Indexed as a switch, not through the array above, so device code never
// odr-uses host storage.
ENGINE_HD constexpr std::int8_t iq4nl_value(int index) {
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

template <typename Block>
ENGINE_HD void dequantize_block_row(const Block* blocks, float* out, int elements) {
  constexpr int kElements = static_cast<int>(BlockTraits<Block>::kElements);
  for (int i = 0; i < elements; ++i) {
    out[i] = block_element(blocks[i / kElements], i % kElements);
  }
}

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
    case GgufType::Q2_K: return {256, 84, false};
    case GgufType::Q3_K: return {256, 110, false};
    case GgufType::Q4_K: return {256, 144, false};
    case GgufType::Q5_K: return {256, 176, false};
    case GgufType::Q6_K: return {256, 210, false};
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
