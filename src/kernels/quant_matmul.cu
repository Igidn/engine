// Batched quantized matmul: Y[t][r] = sum_c X[t][c] * W[r][c] for `tokens`
// input rows. Same dequantization as quant_gemv.cu, but one weight tile serves
// a whole tile of tokens, so the weight bytes are read once per token tile
// instead of once per token.
//
// Two kernels:
// - SIMT (sm70 fallback and small chunks): 256 threads, 64x64 output tile,
//   register tile 4x4 per thread, K step of 32 elements. Shared tiles are
//   padded so the transposed weight stores and the strided inner-loop reads
//   stay bank-conflict free; the inner loop is shared-load bound at one FFMA
//   per 0.5 shared floats.
// - Tensor core (Volta fp16 mma, tokens >= kWmmaMinTokens): the weight and
//   activation tiles are dequantized into fp16 shared memory once per K step
//   and multiplied with nvcuda::wmma m16n16k16 fragments, fp32 accumulate.
//   The weights are quantized to a handful of bits, so the fp16 tile stores
//   the dequantized values at the same precision the grid codebook needs; the
//   accumulation stays fp32.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <cstdint>
#include <stdexcept>
#include <string>

#include "kernels/quant_types.h"

namespace engine {
namespace {

constexpr int kBM = 64;   // output rows per block
constexpr int kBT = 64;   // tokens per block
constexpr int kBK = 32;   // reduction elements per step
constexpr int kTM = 4;    // rows per thread
constexpr int kTT = 4;    // tokens per thread
constexpr int kThreads = (kBM / kTM) * (kBT / kTT);
constexpr int kThreadTokens = kBT / kTT;

template <typename Block>
__global__ void __launch_bounds__(kThreads)
    matmul_kernel(const Block* __restrict__ weights, const float* __restrict__ x,
                  float* __restrict__ y, int rows, int cols, int tokens,
                  std::int64_t y_stride) {
  constexpr int kElements = static_cast<int>(BlockTraits<Block>::kElements);
  const int row0 = blockIdx.y * kBM;
  const int token0 = blockIdx.x * kBT;
  const int tid = threadIdx.x;
  const int thread_row = (tid / kThreadTokens) * kTM;
  const int thread_token = (tid % kThreadTokens) * kTT;
  const int blocks_per_row = cols / kElements;

  __shared__ float ws[kBK][kBM + 1];
  __shared__ float xs[kBT][kBK + 1];

  float acc[kTM][kTT];
#pragma unroll
  for (int i = 0; i < kTM; ++i)
#pragma unroll
    for (int j = 0; j < kTT; ++j) acc[i][j] = 0.0f;

  for (int k0 = 0; k0 < cols; k0 += kBK) {
    for (int e = tid; e < kBM * kBK; e += kThreads) {
      const int row = e / kBK;
      const int k = e % kBK;
      const int column = k0 + k;
      float value = 0.0f;
      if (row0 + row < rows && column < cols)
        value = block_element(
            weights[static_cast<std::int64_t>(row0 + row) * blocks_per_row +
                    column / kElements],
            column % kElements);
      ws[k][row] = value;
    }
    for (int e = tid; e < kBT * kBK; e += kThreads) {
      const int token = e / kBK;
      const int k = e % kBK;
      const int global_token = token0 + token;
      xs[token][k] = global_token < tokens && k0 + k < cols
                         ? x[static_cast<std::int64_t>(global_token) * cols + k0 + k]
                         : 0.0f;
    }
    __syncthreads();

#pragma unroll
    for (int k = 0; k < kBK; ++k) {
      float w[kTM];
      float v[kTT];
#pragma unroll
      for (int i = 0; i < kTM; ++i) w[i] = ws[k][thread_row + i];
#pragma unroll
      for (int j = 0; j < kTT; ++j) v[j] = xs[thread_token + j][k];
#pragma unroll
      for (int i = 0; i < kTM; ++i)
#pragma unroll
        for (int j = 0; j < kTT; ++j) acc[i][j] += w[i] * v[j];
    }
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < kTM; ++i) {
    const int row = row0 + thread_row + i;
    if (row >= rows) continue;
#pragma unroll
    for (int j = 0; j < kTT; ++j) {
      const int token = token0 + thread_token + j;
      if (token < tokens)
        y[static_cast<std::int64_t>(token) * y_stride + row] = acc[i][j];
    }
  }
}

// ------------------------------------------------------------ tensor cores

constexpr int kWmmaBM = 64;      // output rows per block
constexpr int kWmmaBT = 128;     // tokens per block
constexpr int kWmmaBK = 32;      // reduction elements per step
constexpr int kWmmaWarps = 8;
constexpr int kWmmaThreads = kWmmaWarps * 32;
constexpr int kWmmaWarpRows = 16;                       // output rows per warp tile
constexpr int kWmmaRowGroups = kWmmaBM / kWmmaWarpRows;
constexpr int kWmmaTokenGroups = kWmmaWarps / kWmmaRowGroups;
constexpr int kWmmaTokenFrags = kWmmaBT / 16 / kWmmaTokenGroups;
// Shared row stride: a multiple of 16 halves keeps every wmma tile pointer
// 32-byte aligned (the fragment load/store alignment requirement) and the
// padding off the bank a row would otherwise start on.
constexpr int kWmmaStride = kWmmaBK + 16;
constexpr std::uint64_t kWmmaMinTokens = 128;

// One block computes a kWmmaBM x kWmmaBT output tile with fp16 mma fragments.
// A = the token tile (row major), B = the transposed weight tile (column
// major: weight row r is contiguous over k), C = the fp32 accumulators.
template <typename Block>
__global__ void __launch_bounds__(kWmmaThreads)
    matmul_wmma_kernel(const Block* __restrict__ weights,
                       const float* __restrict__ x, float* __restrict__ y,
                       int rows, int cols, int tokens, std::int64_t y_stride,
                       bool direct_store) {
#if __CUDA_ARCH__ >= 700
  using namespace nvcuda;
  constexpr int kElements = static_cast<int>(BlockTraits<Block>::kElements);
  const int row0 = blockIdx.y * kWmmaBM;
  const int token0 = blockIdx.x * kWmmaBT;
  const int tid = threadIdx.x;
  const int warp = tid / 32;
  const int lane = tid % 32;
  const int blocks_per_row = cols / kElements;

  // The main tiles are dead once the K loop is done, so the tail store reuses
  // the same memory as a per-warp 16x16 fp32 staging buffer.
  __shared__ union {
    struct {
      __half w[kWmmaBM][kWmmaStride];
      __half x[kWmmaBT][kWmmaStride];
    } main;
    float warp_stage[kWmmaWarps][16 * 16];
  } smem;

  const int warp_row = (warp % kWmmaRowGroups) * kWmmaWarpRows;
  const int warp_token = (warp / kWmmaRowGroups) * (kWmmaTokenFrags * 16);

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[kWmmaTokenFrags];
#pragma unroll
  for (int t = 0; t < kWmmaTokenFrags; ++t) wmma::fill_fragment(acc[t], 0.0f);

  for (int k0 = 0; k0 < cols; k0 += kWmmaBK) {
    for (int e = tid; e < kWmmaBM * kWmmaBK; e += kWmmaThreads) {
      const int row = e / kWmmaBK;
      const int k = e % kWmmaBK;
      const int column = k0 + k;
      float value = 0.0f;
      if (row0 + row < rows && column < cols)
        value = block_element(
            weights[static_cast<std::int64_t>(row0 + row) * blocks_per_row +
                    column / kElements],
            column % kElements);
      smem.main.w[row][k] = __float2half_rn(value);
    }
    for (int e = tid; e < kWmmaBT * kWmmaBK; e += kWmmaThreads) {
      const int token = e / kWmmaBK;
      const int k = e % kWmmaBK;
      const int global_token = token0 + token;
      smem.main.x[token][k] =
          __float2half_rn(global_token < tokens && k0 + k < cols
                              ? x[static_cast<std::int64_t>(global_token) * cols + k0 + k]
                              : 0.0f);
    }
    __syncthreads();

    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b;
    for (int kk = 0; kk < kWmmaBK; kk += 16) {
      wmma::load_matrix_sync(b, &smem.main.w[warp_row][kk], kWmmaStride);
#pragma unroll
      for (int t = 0; t < kWmmaTokenFrags; ++t) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
        wmma::load_matrix_sync(a, &smem.main.x[warp_token + 16 * t][kk], kWmmaStride);
        wmma::mma_sync(acc[t], a, b, acc[t]);
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int t = 0; t < kWmmaTokenFrags; ++t) {
    const int token = token0 + warp_token + 16 * t;
    const int row = row0 + warp_row;
    if (direct_store && token + 16 <= tokens && row + 16 <= rows) {
      wmma::store_matrix_sync(y + static_cast<std::int64_t>(token) * y_stride + row,
                              acc[t], static_cast<int>(y_stride), wmma::mem_row_major);
      continue;
    }
    float* stage = smem.warp_stage[warp];
    wmma::store_matrix_sync(stage, acc[t], 16, wmma::mem_row_major);
    __syncwarp();
    for (int i = lane; i < 16 * 16; i += 32) {
      const int m = i / 16;
      const int n = i % 16;
      if (token + m < tokens && row + n < rows)
        y[static_cast<std::int64_t>(token + m) * y_stride + row + n] = stage[i];
    }
    __syncwarp();
  }
#endif
}

template <typename Block>
void launch_matmul_simt_typed(const std::uint8_t* weights, const float* x,
                              float* y, std::uint64_t rows, std::uint64_t cols,
                              std::uint64_t tokens, std::uint64_t y_stride,
                              cudaStream_t stream) {
  const dim3 grid(static_cast<unsigned>((tokens + kBT - 1) / kBT),
                  static_cast<unsigned>((rows + kBM - 1) / kBM));
  matmul_kernel<Block><<<grid, kThreads, 0, stream>>>(
      reinterpret_cast<const Block*>(weights), x, y, static_cast<int>(rows),
      static_cast<int>(cols), static_cast<int>(tokens),
      static_cast<std::int64_t>(y_stride));
}

template <typename Block>
void launch_matmul_typed(const std::uint8_t* weights, const float* x, float* y,
                         std::uint64_t rows, std::uint64_t cols,
                         std::uint64_t tokens, std::uint64_t y_stride,
                         cudaStream_t stream) {
  constexpr std::uint64_t kElements = BlockTraits<Block>::kElements;
  if (weights == nullptr || x == nullptr || y == nullptr)
    throw std::invalid_argument("launch_matmul: null buffer");
  if (cols == 0 || cols % kElements != 0)
    throw std::invalid_argument("launch_matmul: column count is not a multiple of the type block");
  if (rows == 0 || tokens == 0) return;
  if (rows > 0x7fffffffULL || cols > 0x7fffffffULL || tokens > 0x7fffffffULL ||
      y_stride > 0x7fffffffffffffffULL)
    throw std::invalid_argument("launch_matmul: dimensions exceed int range");

  if (tokens < kWmmaMinTokens || y_stride > 0x7fffffffULL) {
    launch_matmul_simt_typed<Block>(weights, x, y, rows, cols, tokens, y_stride, stream);
    return;
  }
  // store_matrix_sync needs a 32-byte aligned tile: an 8-float multiple stride
  // and an aligned base. Otherwise the kernel stages the tile in shared memory.
  const bool direct_store =
      y_stride % 8 == 0 &&
      (reinterpret_cast<std::uintptr_t>(y) % 32) == 0;
  const dim3 grid(static_cast<unsigned>((tokens + kWmmaBT - 1) / kWmmaBT),
                  static_cast<unsigned>((rows + kWmmaBM - 1) / kWmmaBM));
  matmul_wmma_kernel<Block><<<grid, kWmmaThreads, 0, stream>>>(
      reinterpret_cast<const Block*>(weights), x, y, static_cast<int>(rows),
      static_cast<int>(cols), static_cast<int>(tokens),
      static_cast<std::int64_t>(y_stride), direct_store);
}

}  // namespace

void launch_matmul(GgufType type, const std::uint8_t* weights, const float* x,
                   float* y, std::uint64_t rows, std::uint64_t cols,
                   std::uint64_t tokens, void* stream) {
  launch_matmul(type, weights, x, y, rows, cols, tokens, rows, stream);
}

void launch_matmul(GgufType type, const std::uint8_t* weights, const float* x,
                   float* y, std::uint64_t rows, std::uint64_t cols,
                   std::uint64_t tokens, std::uint64_t y_stride, void* stream) {
  const auto cuda_stream = static_cast<cudaStream_t>(stream);
  switch (type) {
    case GgufType::Q4_0: launch_matmul_typed<BlockQ4_0>(weights, x, y, rows, cols, tokens, y_stride, cuda_stream); return;
    case GgufType::Q4_1: launch_matmul_typed<BlockQ4_1>(weights, x, y, rows, cols, tokens, y_stride, cuda_stream); return;
    case GgufType::Q5_0: launch_matmul_typed<BlockQ5_0>(weights, x, y, rows, cols, tokens, y_stride, cuda_stream); return;
    case GgufType::Q5_1: launch_matmul_typed<BlockQ5_1>(weights, x, y, rows, cols, tokens, y_stride, cuda_stream); return;
    case GgufType::Q8_0: launch_matmul_typed<BlockQ8_0>(weights, x, y, rows, cols, tokens, y_stride, cuda_stream); return;
    case GgufType::IQ4_NL: launch_matmul_typed<BlockIQ4Nl>(weights, x, y, rows, cols, tokens, y_stride, cuda_stream); return;
    case GgufType::Q4_K: launch_matmul_typed<BlockQ4K>(weights, x, y, rows, cols, tokens, y_stride, cuda_stream); return;
    case GgufType::Q5_K: launch_matmul_typed<BlockQ5K>(weights, x, y, rows, cols, tokens, y_stride, cuda_stream); return;
    case GgufType::Q6_K: launch_matmul_typed<BlockQ6K>(weights, x, y, rows, cols, tokens, y_stride, cuda_stream); return;
    case GgufType::IQ2_XXS: launch_matmul_typed<BlockIQ2Xxs>(weights, x, y, rows, cols, tokens, y_stride, cuda_stream); return;
    case GgufType::IQ2_XS: launch_matmul_typed<BlockIQ2Xs>(weights, x, y, rows, cols, tokens, y_stride, cuda_stream); return;
    case GgufType::IQ2_S: launch_matmul_typed<BlockIQ2S>(weights, x, y, rows, cols, tokens, y_stride, cuda_stream); return;
    case GgufType::IQ3_S: launch_matmul_typed<BlockIQ3S>(weights, x, y, rows, cols, tokens, y_stride, cuda_stream); return;
    case GgufType::IQ4_XS: launch_matmul_typed<BlockIQ4Xs>(weights, x, y, rows, cols, tokens, y_stride, cuda_stream); return;
    case GgufType::BF16: launch_matmul_typed<BlockBF16>(weights, x, y, rows, cols, tokens, y_stride, cuda_stream); return;
    case GgufType::F32: launch_matmul_typed<BlockF32>(weights, x, y, rows, cols, tokens, y_stride, cuda_stream); return;
    default:
      throw std::invalid_argument("launch_matmul: unsupported type " +
                                  std::string(to_string(type)));
  }
}

void launch_matmul_simt(GgufType type, const std::uint8_t* weights, const float* x,
                        float* y, std::uint64_t rows, std::uint64_t cols,
                        std::uint64_t tokens, std::uint64_t y_stride,
                        void* stream) {
  const auto cuda_stream = static_cast<cudaStream_t>(stream);
  switch (type) {
    case GgufType::Q4_0: launch_matmul_simt_typed<BlockQ4_0>(weights, x, y, rows, cols, tokens, y_stride, cuda_stream); return;
    case GgufType::Q4_1: launch_matmul_simt_typed<BlockQ4_1>(weights, x, y, rows, cols, tokens, y_stride, cuda_stream); return;
    case GgufType::Q5_0: launch_matmul_simt_typed<BlockQ5_0>(weights, x, y, rows, cols, tokens, y_stride, cuda_stream); return;
    case GgufType::Q5_1: launch_matmul_simt_typed<BlockQ5_1>(weights, x, y, rows, cols, tokens, y_stride, cuda_stream); return;
    case GgufType::Q8_0: launch_matmul_simt_typed<BlockQ8_0>(weights, x, y, rows, cols, tokens, y_stride, cuda_stream); return;
    case GgufType::IQ4_NL: launch_matmul_simt_typed<BlockIQ4Nl>(weights, x, y, rows, cols, tokens, y_stride, cuda_stream); return;
    case GgufType::Q4_K: launch_matmul_simt_typed<BlockQ4K>(weights, x, y, rows, cols, tokens, y_stride, cuda_stream); return;
    case GgufType::Q5_K: launch_matmul_simt_typed<BlockQ5K>(weights, x, y, rows, cols, tokens, y_stride, cuda_stream); return;
    case GgufType::Q6_K: launch_matmul_simt_typed<BlockQ6K>(weights, x, y, rows, cols, tokens, y_stride, cuda_stream); return;
    case GgufType::IQ2_XXS: launch_matmul_simt_typed<BlockIQ2Xxs>(weights, x, y, rows, cols, tokens, y_stride, cuda_stream); return;
    case GgufType::IQ2_XS: launch_matmul_simt_typed<BlockIQ2Xs>(weights, x, y, rows, cols, tokens, y_stride, cuda_stream); return;
    case GgufType::IQ2_S: launch_matmul_simt_typed<BlockIQ2S>(weights, x, y, rows, cols, tokens, y_stride, cuda_stream); return;
    case GgufType::IQ3_S: launch_matmul_simt_typed<BlockIQ3S>(weights, x, y, rows, cols, tokens, y_stride, cuda_stream); return;
    case GgufType::IQ4_XS: launch_matmul_simt_typed<BlockIQ4Xs>(weights, x, y, rows, cols, tokens, y_stride, cuda_stream); return;
    case GgufType::BF16: launch_matmul_simt_typed<BlockBF16>(weights, x, y, rows, cols, tokens, y_stride, cuda_stream); return;
    case GgufType::F32: launch_matmul_simt_typed<BlockF32>(weights, x, y, rows, cols, tokens, y_stride, cuda_stream); return;
    default:
      throw std::invalid_argument("launch_matmul_simt: unsupported type " +
                                  std::string(to_string(type)));
  }
}

}  // namespace engine
