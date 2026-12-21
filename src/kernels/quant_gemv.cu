// Quantized GEMV: y = W x with dequantization fused into the inner loop.
//
// sm70 (Volta): plain FP32 accumulation with fp16 tensor-core input would
// need the mma path; this kernel is the correctness-first scalar version.
// Each block covers several output rows: the threads per row scale with the
// row length (~8 elements per thread), so short rows do not pay a full-block
// tree reduction per row and long rows keep full-width coalescing.

#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>

#include "kernels/quant_types.h"

namespace engine {
namespace {

constexpr int kThreads = 256;

template <typename Block, int kThreadsPerRow>
__global__ void matvec_kernel(const Block* weights, const float* x, float* y,
                             int rows, int cols) {
  constexpr int kRowsPerBlock = kThreads / kThreadsPerRow;
  using Chunk = ChunkDot<Block>;
  const int row_index = blockIdx.x * kRowsPerBlock + threadIdx.x / kThreadsPerRow;
  const bool active = row_index < rows;
  // Out-of-range groups of the tail block keep participating in the block-wide
  // barriers but compute (and write) a harmless duplicate of the last row.
  const int row = active ? row_index : rows - 1;
  const int lane = threadIdx.x % kThreadsPerRow;

  const int chunks = cols / Chunk::kChunk;
  const Block* row_weights =
      weights + static_cast<std::size_t>(row) * (cols / BlockTraits<Block>::kElements);

  float sum0 = 0.0f;
  float sum1 = 0.0f;
  float sum2 = 0.0f;
  float sum3 = 0.0f;
  int chunk = lane;
  // Four independent accumulators: the dequant chain is long and the FMA
  // dependency would otherwise serialize each thread's iterations.
  for (; chunk + 3 * kThreadsPerRow < chunks; chunk += 4 * kThreadsPerRow) {
    sum0 += Chunk::dot(row_weights[chunk / Chunk::kChunksPerBlock],
                       chunk % Chunk::kChunksPerBlock, x + chunk * Chunk::kChunk);
    sum1 += Chunk::dot(row_weights[(chunk + kThreadsPerRow) / Chunk::kChunksPerBlock],
                       (chunk + kThreadsPerRow) % Chunk::kChunksPerBlock,
                       x + (chunk + kThreadsPerRow) * Chunk::kChunk);
    sum2 += Chunk::dot(row_weights[(chunk + 2 * kThreadsPerRow) / Chunk::kChunksPerBlock],
                       (chunk + 2 * kThreadsPerRow) % Chunk::kChunksPerBlock,
                       x + (chunk + 2 * kThreadsPerRow) * Chunk::kChunk);
    sum3 += Chunk::dot(row_weights[(chunk + 3 * kThreadsPerRow) / Chunk::kChunksPerBlock],
                       (chunk + 3 * kThreadsPerRow) % Chunk::kChunksPerBlock,
                       x + (chunk + 3 * kThreadsPerRow) * Chunk::kChunk);
  }
  for (; chunk < chunks; chunk += kThreadsPerRow)
    sum0 += Chunk::dot(row_weights[chunk / Chunk::kChunksPerBlock],
                       chunk % Chunk::kChunksPerBlock, x + chunk * Chunk::kChunk);
  float sum = (sum0 + sum1) + (sum2 + sum3);

  if constexpr (kThreadsPerRow <= 32) {
    for (int offset = kThreadsPerRow / 2; offset > 0; offset /= 2)
      sum += __shfl_down_sync(0xffffffffu, sum, offset);
    if (lane == 0 && active) y[row_index] = sum;
  } else {
    __shared__ float scratch[kThreads];
    scratch[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = kThreadsPerRow / 2; stride > 0; stride /= 2) {
      if (lane < stride) scratch[threadIdx.x] += scratch[threadIdx.x + stride];
      __syncthreads();
    }
    if (lane == 0 && active) y[row_index] = scratch[threadIdx.x];
  }
}

// A few 32-element chunks per thread, rounded to warp granularity, capped at
// one block.
inline int threads_per_row(std::uint64_t cols) {
  const int chunks = static_cast<int>(cols / kChunkElements);
  int tpr = 32;
  while (tpr < kThreads && chunks > tpr * 4) tpr *= 2;
  return tpr;
}

template <typename Block>
void launch_gemv(const std::uint8_t* weights, const float* x, float* y,
                 std::uint64_t rows, std::uint64_t cols, cudaStream_t stream) {
  constexpr std::uint64_t kElements = BlockTraits<Block>::kElements;
  if (weights == nullptr || x == nullptr || y == nullptr)
    throw std::invalid_argument("launch_matvec: null buffer");
  if (cols == 0 || cols % kElements != 0)
    throw std::invalid_argument("launch_matvec: column count is not a multiple of the type block");
  if (rows == 0) return;
  if (rows > 0x7fffffffULL || cols > 0x7fffffffULL)
    throw std::invalid_argument("launch_matvec: dimensions exceed int range");

  const auto* blocks = reinterpret_cast<const Block*>(weights);
  const auto r = static_cast<int>(rows);
  const auto c = static_cast<int>(cols);
  switch (threads_per_row(cols)) {
    case 32:
      matvec_kernel<Block, 32><<<(r + kThreads / 32 - 1) / (kThreads / 32), kThreads, 0, stream>>>(
          blocks, x, y, r, c);
      return;
    case 64:
      matvec_kernel<Block, 64><<<(r + kThreads / 64 - 1) / (kThreads / 64), kThreads, 0, stream>>>(
          blocks, x, y, r, c);
      return;
    case 128:
      matvec_kernel<Block, 128><<<(r + kThreads / 128 - 1) / (kThreads / 128), kThreads, 0, stream>>>(
          blocks, x, y, r, c);
      return;
    default:
      matvec_kernel<Block, 256><<<r, kThreads, 0, stream>>>(blocks, x, y, r, c);
      return;
  }
}

}  // namespace

void launch_matvec(GgufType type, const std::uint8_t* weights, const float* x,
                   float* y, std::uint64_t rows, std::uint64_t cols,
                   void* stream) {
  const auto cuda_stream = static_cast<cudaStream_t>(stream);
  switch (type) {
    case GgufType::Q4_0: launch_gemv<BlockQ4_0>(weights, x, y, rows, cols, cuda_stream); return;
    case GgufType::Q4_1: launch_gemv<BlockQ4_1>(weights, x, y, rows, cols, cuda_stream); return;
    case GgufType::Q5_0: launch_gemv<BlockQ5_0>(weights, x, y, rows, cols, cuda_stream); return;
    case GgufType::Q5_1: launch_gemv<BlockQ5_1>(weights, x, y, rows, cols, cuda_stream); return;
    case GgufType::Q8_0: launch_gemv<BlockQ8_0>(weights, x, y, rows, cols, cuda_stream); return;
    case GgufType::IQ4_NL: launch_gemv<BlockIQ4Nl>(weights, x, y, rows, cols, cuda_stream); return;
    case GgufType::Q4_K: launch_gemv<BlockQ4K>(weights, x, y, rows, cols, cuda_stream); return;
    case GgufType::Q5_K: launch_gemv<BlockQ5K>(weights, x, y, rows, cols, cuda_stream); return;
    case GgufType::Q6_K: launch_gemv<BlockQ6K>(weights, x, y, rows, cols, cuda_stream); return;
    case GgufType::IQ2_XXS: launch_gemv<BlockIQ2Xxs>(weights, x, y, rows, cols, cuda_stream); return;
    case GgufType::IQ2_XS: launch_gemv<BlockIQ2Xs>(weights, x, y, rows, cols, cuda_stream); return;
    case GgufType::IQ2_S: launch_gemv<BlockIQ2S>(weights, x, y, rows, cols, cuda_stream); return;
    case GgufType::IQ3_S: launch_gemv<BlockIQ3S>(weights, x, y, rows, cols, cuda_stream); return;
    case GgufType::IQ4_XS: launch_gemv<BlockIQ4Xs>(weights, x, y, rows, cols, cuda_stream); return;
    case GgufType::BF16: launch_gemv<BlockBF16>(weights, x, y, rows, cols, cuda_stream); return;
    case GgufType::F32: launch_gemv<BlockF32>(weights, x, y, rows, cols, cuda_stream); return;
    default:
      throw std::invalid_argument("launch_matvec: unsupported type " +
                                  std::string(to_string(type)));
  }
}

void launch_matvec(const TensorView& weights, const float* x, float* y,
                   void* stream) {
  if (weights.shape.size() < 2)
    throw std::invalid_argument("launch_matvec: weight tensor is not a matrix");
  if (weights.data == nullptr)
    throw std::invalid_argument("launch_matvec: weight tensor has no data");
  const std::uint64_t cols = weights.shape[0];
  const std::uint64_t rows = weights.shape[1];
  launch_matvec(weights.quant_type, weights.data, x, y, rows, cols, stream);
}

}  // namespace engine
