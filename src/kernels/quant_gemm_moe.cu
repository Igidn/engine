// Grouped MoE GEMM: every token is routed to top_k experts and the expert
// outputs are scaled and summed. One thread block per token; each thread
// owns one or more output elements and walks the routed experts' quantized
// rows with fused dequantization.

#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

#include "kernels/quant_types.h"

namespace engine {
namespace {

constexpr int kThreads = 256;

template <typename Block>
__global__ void grouped_moe_kernel(const Block* weights, const float* x,
                                   const std::uint32_t* expert_ids,
                                   const float* expert_scales, int n_tokens,
                                   int top_k, int out_dim, int in_dim,
                                   std::uint64_t expert_stride_blocks, float* y) {
  const int token = blockIdx.x;
  if (token >= n_tokens) return;

  constexpr int kElements = static_cast<int>(BlockTraits<Block>::kElements);
  const int blocks_per_row = in_dim / kElements;

  for (int out = threadIdx.x; out < out_dim; out += blockDim.x) {
    float sum = 0.0f;
    for (int slot = 0; slot < top_k; ++slot) {
      const std::uint32_t expert =
          expert_ids[static_cast<std::int64_t>(token) * top_k + slot];
      const Block* row = weights + expert * expert_stride_blocks +
                         static_cast<std::uint64_t>(out) * blocks_per_row;
      float dot = 0.0f;
      for (int in = 0; in < in_dim; ++in) {
        dot += x[static_cast<std::int64_t>(token) * in_dim + in] *
               block_element(row[in / kElements], in % kElements);
      }
      sum += expert_scales[static_cast<std::int64_t>(token) * top_k + slot] * dot;
    }
    y[static_cast<std::int64_t>(token) * out_dim + out] = sum;
  }
}

template <typename Block>
void launch_moe(const MoeWeights& weights, const float* x,
                const std::uint32_t* expert_ids, const float* expert_scales,
                std::uint32_t n_tokens, std::uint32_t top_k, float* y,
                cudaStream_t stream) {
  constexpr std::uint64_t kElements = BlockTraits<Block>::kElements;
  if (weights.expert_cols % kElements != 0)
    throw std::invalid_argument("launch_grouped_moe: expert cols not a multiple of the block");
  if (weights.expert_stride_bytes % sizeof(Block) != 0)
    throw std::invalid_argument("launch_grouped_moe: expert stride is not block aligned");
  if (n_tokens == 0) return;
  if (n_tokens > 0x7fffffffULL || top_k > 0x7fffffffULL ||
      weights.expert_rows > 0x7fffffffULL || weights.expert_cols > 0x7fffffffULL)
    throw std::invalid_argument("launch_grouped_moe: dimensions exceed int range");

  grouped_moe_kernel<Block><<<n_tokens, kThreads, 0, stream>>>(
      reinterpret_cast<const Block*>(weights.data), x, expert_ids, expert_scales,
      static_cast<int>(n_tokens), static_cast<int>(top_k),
      static_cast<int>(weights.expert_rows), static_cast<int>(weights.expert_cols),
      weights.expert_stride_bytes / sizeof(Block), y);
}

}  // namespace

void launch_grouped_moe(const MoeWeights& weights, const float* x,
                        const std::uint32_t* token_expert_ids,
                        const float* token_expert_scales, std::uint32_t n_tokens,
                        std::uint32_t top_k, float* y, void* stream) {
  if (weights.data == nullptr || x == nullptr || token_expert_ids == nullptr ||
      token_expert_scales == nullptr || y == nullptr)
    throw std::invalid_argument("launch_grouped_moe: null buffer");
  const auto cuda_stream = static_cast<cudaStream_t>(stream);
  switch (weights.type) {
    case GgufType::Q4_0:
      launch_moe<BlockQ4_0>(weights, x, token_expert_ids, token_expert_scales, n_tokens, top_k, y, cuda_stream);
      return;
    case GgufType::Q4_1:
      launch_moe<BlockQ4_1>(weights, x, token_expert_ids, token_expert_scales, n_tokens, top_k, y, cuda_stream);
      return;
    case GgufType::Q5_0:
      launch_moe<BlockQ5_0>(weights, x, token_expert_ids, token_expert_scales, n_tokens, top_k, y, cuda_stream);
      return;
    case GgufType::Q5_1:
      launch_moe<BlockQ5_1>(weights, x, token_expert_ids, token_expert_scales, n_tokens, top_k, y, cuda_stream);
      return;
    case GgufType::Q8_0:
      launch_moe<BlockQ8_0>(weights, x, token_expert_ids, token_expert_scales, n_tokens, top_k, y, cuda_stream);
      return;
    case GgufType::IQ4_NL:
      launch_moe<BlockIQ4Nl>(weights, x, token_expert_ids, token_expert_scales, n_tokens, top_k, y, cuda_stream);
      return;
    case GgufType::Q4_K:
      launch_moe<BlockQ4K>(weights, x, token_expert_ids, token_expert_scales, n_tokens, top_k, y, cuda_stream);
      return;
    case GgufType::Q5_K:
      launch_moe<BlockQ5K>(weights, x, token_expert_ids, token_expert_scales, n_tokens, top_k, y, cuda_stream);
      return;
    case GgufType::Q6_K:
      launch_moe<BlockQ6K>(weights, x, token_expert_ids, token_expert_scales, n_tokens, top_k, y, cuda_stream);
      return;
    case GgufType::IQ2_XS:
      launch_moe<BlockIQ2Xs>(weights, x, token_expert_ids, token_expert_scales, n_tokens, top_k, y, cuda_stream);
      return;
    case GgufType::IQ4_XS:
      launch_moe<BlockIQ4Xs>(weights, x, token_expert_ids, token_expert_scales, n_tokens, top_k, y, cuda_stream);
      return;
    default:
      throw std::invalid_argument("launch_grouped_moe: unsupported type " +
                                  std::string(to_string(weights.type)));
  }
}

}  // namespace engine
