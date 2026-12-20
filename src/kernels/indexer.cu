// Indexer block scoring: for every completed 4-token block, the best token's
// summed query-head dot product against the single KV head, scaled by
// 1/sqrt(dim). Block scores are reduced on the device and ranked on the host.

#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "kernels/sparse_attention.h"

namespace engine {
namespace {

constexpr int kThreads = 128;

__global__ void indexer_scores_kernel(const float* q, const float* kv, int n_blocks,
                                      int q_heads, int dim, float scale,
                                      float* scores) {
  const int block = blockIdx.x;
  if (block >= n_blocks) return;

  __shared__ float reduction[kThreads];
  float best = -CUDART_INF_F;
  for (int token_in_block = 0;
       token_in_block < static_cast<int>(kIndexerBlockTokens); ++token_in_block) {
    const int token = block * static_cast<int>(kIndexerBlockTokens) + token_in_block;
    float dot = 0.0f;
    for (int head = 0; head < q_heads; ++head) {
      float head_dot = 0.0f;
      for (int d = threadIdx.x; d < dim; d += blockDim.x)
        head_dot += q[head * dim + d] * kv[token * dim + d];
      reduction[threadIdx.x] = head_dot;
      __syncthreads();
      for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) reduction[threadIdx.x] += reduction[threadIdx.x + stride];
        __syncthreads();
      }
      dot += reduction[0];
      __syncthreads();
    }
    best = fmaxf(best, dot * scale);
  }
  if (threadIdx.x == 0) scores[block] = best;
}

}  // namespace

IndexerSelection indexer_select(LayerId layer, const float* q, const float* kv,
                                std::uint32_t seq_len) {
  IndexerSelection selection;
  selection.layer = layer;
  if (seq_len == 0) return selection;

  const IndexerBlockId partial = indexer_block_for_token(seq_len - 1);
  selection.partial_block = partial;
  const std::uint32_t n_blocks = partial;
  if (n_blocks == 0) return selection;
  if (q == nullptr || kv == nullptr)
    throw std::invalid_argument("indexer_select: null buffer");

  float* device_scores = nullptr;
  if (cudaMalloc(reinterpret_cast<void**>(&device_scores), n_blocks * sizeof(float)) !=
      cudaSuccess) {
    cudaGetLastError();
    throw std::runtime_error("indexer_select: cudaMalloc failed");
  }
  indexer_scores_kernel<<<n_blocks, kThreads>>>(
      q, kv, static_cast<int>(n_blocks), static_cast<int>(kIndexerQueryHeads),
      static_cast<int>(kIndexerDim),
      1.0f / std::sqrt(static_cast<float>(kIndexerDim)), device_scores);

  std::vector<float> scores(n_blocks, 0.0f);
  const cudaError_t copy = cudaMemcpy(scores.data(), device_scores,
                                     n_blocks * sizeof(float), cudaMemcpyDeviceToHost);
  cudaFree(device_scores);
  if (copy != cudaSuccess) {
    cudaGetLastError();
    throw std::runtime_error("indexer_select: score copy failed");
  }

  std::vector<std::uint32_t> order(n_blocks);
  std::iota(order.begin(), order.end(), 0u);
  std::sort(order.begin(), order.end(), [&scores](std::uint32_t a, std::uint32_t b) {
    if (scores[a] != scores[b]) return scores[a] > scores[b];
    return a < b;
  });
  const std::size_t keep = std::min<std::size_t>(kTopIndexerBlocks, order.size());
  selection.block_ids.reserve(keep);
  for (std::size_t i = 0; i < keep; ++i)
    selection.block_ids.push_back(static_cast<IndexerBlockId>(order[i]));
  return selection;
}

}  // namespace engine
