// Indexer block scoring for QSA: the raw indexer keys cached in the KV pool are
// pooled per 4-token block, RMS normed, rotated at the block's first position,
// and scored against the query token's indexer heads.

#include <cuda_runtime.h>
#include <math_constants.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>

#include "kernels/sparse_attention.h"

namespace engine {
namespace {

constexpr int kThreads = 128;

__device__ void block_sum(float* reduction, float value) {
  reduction[threadIdx.x] = value;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride) reduction[threadIdx.x] += reduction[threadIdx.x + stride];
    __syncthreads();
  }
}

__device__ const float* token_row(const BlockTableEntry* table,
                                  const float* gpu_pool, const float* host_pool,
                                  std::uint64_t block_floats, int row_floats,
                                  int token) {
  const BlockTableEntry entry = table[token / static_cast<int>(kPhysicalBlockTokens)];
  const float* base = entry.tier == BlockTier::Gpu ? gpu_pool : host_pool;
  return base + entry.physical_slot * block_floats +
         static_cast<std::uint64_t>(token % kPhysicalBlockTokens) * row_floats;
}

__global__ void indexer_pool_kernel(
    const BlockTableEntry* table, const float* gpu_pool, const float* host_pool,
    std::uint64_t block_floats, int row_floats, int indexer_offset,
    const float* k_norm, int dim, int rope_dims, float theta, float epsilon,
    float* pooled) {
  const int block = blockIdx.x;
  const int first = block * static_cast<int>(kIndexerBlockTokens);
  extern __shared__ float key[];
  __shared__ float reduction[kThreads];

  for (int d = threadIdx.x; d < dim; d += blockDim.x) {
    float sum = 0.0f;
    for (int member = 0; member < static_cast<int>(kIndexerBlockTokens); ++member) {
      const float* row =
          token_row(table, gpu_pool, host_pool, block_floats, row_floats,
                    first + member) + indexer_offset;
      sum += row[d];
    }
    key[d] = sum / static_cast<float>(kIndexerBlockTokens);
  }
  __syncthreads();

  float squares = 0.0f;
  for (int d = threadIdx.x; d < dim; d += blockDim.x) squares += key[d] * key[d];
  block_sum(reduction, squares);
  const float scale = rsqrtf(reduction[0] / static_cast<float>(dim) + epsilon);
  for (int d = threadIdx.x; d < dim; d += blockDim.x) key[d] *= scale * k_norm[d];
  __syncthreads();

  const int pairs = rope_dims / 2;
  for (int pair = threadIdx.x; pair < pairs; pair += blockDim.x) {
    const float frequency =
        powf(theta, -2.0f * static_cast<float>(pair) / static_cast<float>(rope_dims));
    const float angle = static_cast<float>(first) * frequency;
    const float cosine = cosf(angle);
    const float sine = sinf(angle);
    const float x0 = key[pair];
    const float x1 = key[pair + pairs];
    key[pair] = x0 * cosine - x1 * sine;
    key[pair + pairs] = x0 * sine + x1 * cosine;
  }
  __syncthreads();

  for (int d = threadIdx.x; d < dim; d += blockDim.x)
    pooled[static_cast<std::int64_t>(block) * dim + d] = key[d];
}

__global__ void indexer_score_kernel(const float* q, const float* pooled,
                                     int n_blocks, int q_heads, int dim,
                                     float* scores) {
  const int block = blockIdx.x;
  if (block >= n_blocks) return;
  __shared__ float reduction[kThreads];
  const float* key = pooled + static_cast<std::int64_t>(block) * dim;

  float total = 0.0f;
  for (int head = 0; head < q_heads; ++head) {
    float dot = 0.0f;
    for (int d = threadIdx.x; d < dim; d += blockDim.x)
      dot += q[head * dim + d] * key[d];
    block_sum(reduction, dot);
    total += fmaxf(reduction[0], 0.0f);
    __syncthreads();
  }
  if (threadIdx.x == 0) scores[block] = total * rsqrtf(static_cast<float>(dim));
}

}  // namespace

void indexer_pool_paged(const BlockTableEntry* table, const float* gpu_pool,
                        const float* host_pool, std::uint64_t block_floats,
                        std::uint32_t row_floats, std::uint32_t indexer_offset,
                        std::uint32_t n_blocks, const float* k_norm,
                        std::uint32_t dim, std::uint32_t rope_dims, float theta,
                        float epsilon, float* pooled, void* stream) {
  if (n_blocks == 0) return;
  if (table == nullptr || gpu_pool == nullptr || k_norm == nullptr ||
      pooled == nullptr)
    throw std::invalid_argument("indexer_pool_paged: null buffer");
  if (dim == 0 || dim > static_cast<std::uint32_t>(kThreads))
    throw std::invalid_argument("indexer_pool_paged: unsupported dim");
  if (indexer_offset + dim > row_floats)
    throw std::invalid_argument("indexer_pool_paged: indexer slot outside the row");

  indexer_pool_kernel<<<n_blocks, kThreads, dim * sizeof(float),
                        static_cast<cudaStream_t>(stream)>>>(
      table, gpu_pool, host_pool, block_floats, static_cast<int>(row_floats),
      static_cast<int>(indexer_offset), k_norm, static_cast<int>(dim),
      static_cast<int>(rope_dims), theta, epsilon, pooled);
}

void indexer_score_paged(const float* q, const float* pooled,
                         std::uint32_t n_blocks, std::uint32_t q_heads,
                         std::uint32_t dim, float* scores, void* stream) {
  if (n_blocks == 0) return;
  if (q == nullptr || pooled == nullptr || scores == nullptr)
    throw std::invalid_argument("indexer_score_paged: null buffer");
  indexer_score_kernel<<<n_blocks, kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
      q, pooled, static_cast<int>(n_blocks), static_cast<int>(q_heads),
      static_cast<int>(dim), scores);
}

}  // namespace engine
