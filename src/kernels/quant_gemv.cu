// Quantized GEMV: y = W x with dequantization fused into the inner loop.
//
// sm70 (Volta): plain FP32 accumulation with fp16 tensor-core input would
// need the mma path; this kernel is the correctness-first scalar version,
// one thread block per output row, warp-reduced.

#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>

#include "kernels/quant_types.h"

namespace engine {
namespace {

constexpr int kThreads = 256;

template <typename Block>
__global__ void matvec_kernel(const Block* weights, const float* x, float* y,
                             int rows, int cols) {
  const int row = blockIdx.x;
  if (row >= rows) return;

  constexpr int kElements = static_cast<int>(BlockTraits<Block>::kElements);
  const int blocks_per_row = cols / kElements;
  const Block* row_weights =
      weights + static_cast<std::size_t>(row) * static_cast<std::size_t>(blocks_per_row);

  float sum = 0.0f;
  for (int element = threadIdx.x; element < cols; element += blockDim.x) {
    sum += x[element] * block_element(row_weights[element / kElements], element % kElements);
  }

  __shared__ float scratch[kThreads];
  scratch[threadIdx.x] = sum;
  __syncthreads();
  for (int stride = kThreads / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride) scratch[threadIdx.x] += scratch[threadIdx.x + stride];
    __syncthreads();
  }
  if (threadIdx.x == 0) y[row] = scratch[0];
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
  matvec_kernel<Block><<<static_cast<unsigned>(rows), kThreads, 0, stream>>>(
      reinterpret_cast<const Block*>(weights), x, y,
      static_cast<int>(rows), static_cast<int>(cols));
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
