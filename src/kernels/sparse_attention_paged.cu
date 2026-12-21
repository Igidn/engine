// Paged sparse attention: same softmax as the contiguous op, but every token's
// KV row is resolved through the block table (GPU pool or mapped host tier).
// sm70: no cp.async/TMA; scalar loads with one block per query head.

#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

#include "kernels/sparse_attention_paged.h"

namespace engine {
namespace {

constexpr int kThreads = 128;
constexpr int kMaxAttended =
    static_cast<int>(kTopIndexerBlocks * kIndexerBlockTokens + kIndexerBlockTokens);

struct SelectionParams {
  int n_blocks;
  int partial_block;
  int block_ids[kTopIndexerBlocks];
};

// Block-wide max/sum over the first `count` entries of `values`.
template <typename Op>
__device__ float block_reduce(float* values, int count, float initial, Op op) {
  __shared__ float warp_sums[kThreads / 32];
  float local = initial;
  for (int i = threadIdx.x; i < count; i += blockDim.x) local = op(local, values[i]);
  for (int stride = 16; stride > 0; stride /= 2)
    local = op(local, __shfl_down_sync(0xffffffffu, local, stride));
  if (threadIdx.x % 32 == 0) warp_sums[threadIdx.x / 32] = local;
  __syncthreads();
  if (threadIdx.x < 32) {
    local = threadIdx.x < blockDim.x / 32 ? warp_sums[threadIdx.x] : initial;
    for (int stride = 16; stride > 0; stride /= 2)
      local = op(local, __shfl_down_sync(0xffffffffu, local, stride));
    if (threadIdx.x == 0) warp_sums[0] = local;
  }
  __syncthreads();
  const float result = warp_sums[0];
  __syncthreads();
  return result;
}

struct MaxOp {
  __device__ float operator()(float a, float b) const { return fmaxf(a, b); }
};
struct AddOp {
  __device__ float operator()(float a, float b) const { return a + b; }
};

__global__ void paged_sparse_attn_kernel(const float* q, const BlockTableEntry* table,
                                         SelectionParams selection,
                                         const float* gpu_pool, const float* host_pool,
                                         std::uint64_t block_floats, int seq_len,
                                         int q_heads, int kv_heads, int head_dim,
                                         int row_floats, float* out) {
  const int head = blockIdx.x;
  const int group = q_heads / kv_heads;
  const int kv_head = head / group;
  const int kv_row = kv_heads * head_dim;
  const int token_floats = row_floats;

  __shared__ int token_ids[kMaxAttended];
  __shared__ float scores[kMaxAttended];

  // Selected tokens in first-seen order: every token of each selected block,
  // then the in-progress partial block. Blocks never repeat and the partial
  // block is disjoint from them, so no dedupe pass is needed.
  const int full = selection.n_blocks * static_cast<int>(kIndexerBlockTokens);
  int count = min(full, seq_len);
  if (selection.partial_block >= 0)
    count += min(static_cast<int>(kIndexerBlockTokens),
                 max(0, seq_len - selection.partial_block * static_cast<int>(kIndexerBlockTokens)));
  for (int i = threadIdx.x; i < count; i += blockDim.x) {
    const int block = i < full ? selection.block_ids[i / static_cast<int>(kIndexerBlockTokens)]
                               : selection.partial_block;
    token_ids[i] = block * static_cast<int>(kIndexerBlockTokens) +
                   i % static_cast<int>(kIndexerBlockTokens);
  }
  __syncthreads();
  if (count == 0) {
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) out[head * head_dim + d] = 0.0f;
    return;
  }

  const auto kv_row_ptr = [&](int token) -> const float* {
    const BlockTableEntry entry = table[token / static_cast<int>(kPhysicalBlockTokens)];
    const float* base = entry.tier == BlockTier::Gpu ? gpu_pool : host_pool;
    return base + entry.physical_slot * block_floats +
           static_cast<std::uint64_t>(token % kPhysicalBlockTokens) * token_floats;
  };

  const float scale = rsqrtf(static_cast<float>(head_dim));
  for (int i = threadIdx.x; i < count; i += blockDim.x) {
    const float* row = kv_row_ptr(token_ids[i]);
    float dot = 0.0f;
    for (int d = 0; d < head_dim; ++d)
      dot += q[head * head_dim + d] * row[kv_head * head_dim + d];
    scores[i] = dot * scale;
  }
  __syncthreads();

  const float best = block_reduce(scores, count, -CUDART_INF_F, MaxOp{});
  for (int i = threadIdx.x; i < count; i += blockDim.x) scores[i] = expf(scores[i] - best);
  const float total = block_reduce(scores, count, 0.0f, AddOp{});
  for (int i = threadIdx.x; i < count; i += blockDim.x) scores[i] /= total;
  __syncthreads();

  for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
    float acc = 0.0f;
    for (int i = 0; i < count; ++i) {
      const float* row = kv_row_ptr(token_ids[i]);
      acc += scores[i] * row[kv_row + kv_head * head_dim + d];
    }
    out[head * head_dim + d] = acc;
  }
}

}  // namespace

void paged_sparse_attn(const float* q, const BlockTableEntry* table,
                       BlockTableEntry* table_device, std::uint32_t table_len,
                       const IndexerSelection& selection, const float* gpu_pool,
                       const float* host_pool, std::uint64_t block_bytes,
                       std::uint32_t seq_len, std::uint32_t q_heads,
                       std::uint32_t kv_heads, std::uint32_t head_dim,
                       std::uint32_t row_floats, float* out, void* stream) {
  if (seq_len == 0 || q_heads == 0 || head_dim == 0) return;
  if (q == nullptr || table == nullptr || gpu_pool == nullptr || out == nullptr)
    throw std::invalid_argument("paged_sparse_attn: null buffer");
  if (table_device == nullptr)
    throw std::invalid_argument("paged_sparse_attn: null staging buffer");
  if (kv_heads == 0 || q_heads % kv_heads != 0)
    throw std::invalid_argument("paged_sparse_attn: q_heads must be a multiple of kv_heads");
  if (block_bytes % sizeof(float) != 0)
    throw std::invalid_argument("paged_sparse_attn: block bytes not float aligned");
  if (row_floats < 2 * kv_heads * head_dim)
    throw std::invalid_argument("paged_sparse_attn: row smaller than its k/v pair");
  if (block_bytes < static_cast<std::uint64_t>(kPhysicalBlockTokens) * row_floats *
                         sizeof(float))
    throw std::invalid_argument("paged_sparse_attn: block smaller than its token rows");
  if (static_cast<std::uint64_t>(table_len) * kPhysicalBlockTokens < seq_len)
    throw std::invalid_argument("paged_sparse_attn: block table does not cover the sequence");
  if (selection.block_ids.size() > kTopIndexerBlocks)
    throw std::invalid_argument("paged_sparse_attn: selection exceeds the block contract");

  const auto cuda_stream = static_cast<cudaStream_t>(stream);
  if (cudaMemcpyAsync(table_device, table, table_len * sizeof(BlockTableEntry),
                      cudaMemcpyHostToDevice, cuda_stream) != cudaSuccess) {
    cudaGetLastError();
    throw std::runtime_error("paged_sparse_attn: table copy failed");
  }

  SelectionParams params{};
  params.n_blocks = static_cast<int>(selection.block_ids.size());
  params.partial_block = selection.partial_block == kInvalidIndexerBlock
                             ? -1
                             : static_cast<int>(selection.partial_block);
  std::vector<IndexerBlockId> ordered = selection.block_ids;
  std::sort(ordered.begin(), ordered.end());
  for (std::size_t i = 0; i < ordered.size(); ++i)
    params.block_ids[i] = static_cast<int>(ordered[i]);

  paged_sparse_attn_kernel<<<q_heads, kThreads, 0, cuda_stream>>>(
      q, table_device, params, gpu_pool, host_pool, block_bytes / sizeof(float),
      static_cast<int>(seq_len), static_cast<int>(q_heads), static_cast<int>(kv_heads),
      static_cast<int>(head_dim), static_cast<int>(row_floats), out);
}

}  // namespace engine
