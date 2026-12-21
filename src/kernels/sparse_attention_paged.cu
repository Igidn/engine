// Paged sparse attention: same softmax as the contiguous op, but every token's
// KV row is resolved through the block table (GPU pool or mapped host tier)
// and decoded from the configured KV dtype (q8_0 / q4_0) on the fly.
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

// Codec is KvCodecQ8_0 or KvCodecQ4_0 (kernels/kv_quant.h): a uniform template
// parameter keeps the dtype switch out of the per-element loop.
template <typename Codec>
__global__ void paged_sparse_attn_kernel(const float* q, const BlockTableEntry* table,
                                         SelectionParams selection,
                                         const std::uint8_t* gpu_pool,
                                         const std::uint8_t* host_pool,
                                         std::uint64_t block_bytes, KvRowLayout rows,
                                         int seq_len, int q_heads, int kv_heads,
                                         int head_dim, float* out) {
  const int head = blockIdx.x;
  const int group = q_heads / kv_heads;
  const int kv_head = head / group;
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  constexpr int kWarps = kThreads / 32;

  __shared__ const std::uint8_t* row_ptrs[kMaxAttended];
  __shared__ float scores[kMaxAttended];
  extern __shared__ float partial[];  // [kWarps][head_dim]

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
    const int token = block * static_cast<int>(kIndexerBlockTokens) +
                      i % static_cast<int>(kIndexerBlockTokens);
    const BlockTableEntry entry = table[token / static_cast<int>(kPhysicalBlockTokens)];
    const std::uint8_t* base = entry.tier == BlockTier::Gpu ? gpu_pool : host_pool;
    row_ptrs[i] = base + entry.physical_slot * block_bytes +
                  static_cast<std::uint64_t>(token % kPhysicalBlockTokens) * rows.row_bytes();
  }
  __syncthreads();
  if (count == 0) {
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) out[head * head_dim + d] = 0.0f;
    return;
  }

  // Eight lanes per token: lanes cover the head's slice of the row in
  // coalesced steps and a three-step shuffle reduces the dot. Four tokens per
  // warp are in flight, sixteen per block.
  constexpr int kLanesPerToken = 8;
  constexpr int kTokensPerWarp = 32 / kLanesPerToken;
  constexpr int kTokensInFlight = kWarps * kTokensPerWarp;
  const int lane_in_token = lane % kLanesPerToken;
  const int token_in_warp = lane / kLanesPerToken;
  const float scale = rsqrtf(static_cast<float>(head_dim));
  for (int base = 0; base < count; base += kTokensInFlight) {
    const int i = base + warp * kTokensPerWarp + token_in_warp;
    float dot = 0.0f;
    if (i < count) {
      const std::uint8_t* row = row_ptrs[i];
      for (int d = lane_in_token; d < head_dim; d += kLanesPerToken)
        dot += q[head * head_dim + d] *
               Codec::element(row, static_cast<std::uint32_t>(kv_head * head_dim + d));
    }
    // Every lane group of the warp must reach the shuffles together.
#pragma unroll
    for (int offset = kLanesPerToken / 2; offset > 0; offset /= 2)
      dot += __shfl_down_sync(0xffffffffu, dot, offset, kLanesPerToken);
    if (i < count && lane_in_token == 0) scores[i] = dot * scale;
  }
  __syncthreads();

  const float best = block_reduce(scores, count, -CUDART_INF_F, MaxOp{});
  for (int i = threadIdx.x; i < count; i += blockDim.x) scores[i] = expf(scores[i] - best);
  const float total = block_reduce(scores, count, 0.0f, AddOp{});
  for (int i = threadIdx.x; i < count; i += blockDim.x) scores[i] /= total;
  __syncthreads();

  // Each warp accumulates its slice of the attended tokens for every d (lanes
  // cover d strided by 32, so every warp covers all of head_dim), then the
  // warps' partials are summed per d.
  const int begin = static_cast<int>(static_cast<std::int64_t>(warp) * count / kWarps);
  const int end = static_cast<int>(static_cast<std::int64_t>(warp + 1) * count / kWarps);
  for (int d = lane; d < head_dim; d += 32) {
    float acc = 0.0f;
    for (int i = begin; i < end; ++i)
      acc += scores[i] * Codec::element(
                             row_ptrs[i], static_cast<std::uint32_t>(rows.kv_dim +
                                                                    kv_head * head_dim + d));
    partial[warp * head_dim + d] = acc;
  }
  __syncthreads();
  for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
    float acc = 0.0f;
    for (int w = 0; w < kWarps; ++w) acc += partial[w * head_dim + d];
    out[head * head_dim + d] = acc;
  }
}

}  // namespace

void paged_sparse_attn(const float* q, const BlockTableEntry* table,
                       BlockTableEntry* table_device, std::uint32_t table_len,
                       const IndexerSelection& selection, const std::uint8_t* gpu_pool,
                       const std::uint8_t* host_pool, std::uint64_t block_bytes,
                       std::uint32_t seq_len, std::uint32_t q_heads,
                       std::uint32_t kv_heads, std::uint32_t head_dim,
                       const KvRowLayout& rows, float* out, void* stream) {
  if (seq_len == 0 || q_heads == 0 || head_dim == 0) return;
  if (q == nullptr || table == nullptr || gpu_pool == nullptr || out == nullptr)
    throw std::invalid_argument("paged_sparse_attn: null buffer");
  if (table_device == nullptr)
    throw std::invalid_argument("paged_sparse_attn: null staging buffer");
  if (kv_heads == 0 || q_heads % kv_heads != 0)
    throw std::invalid_argument("paged_sparse_attn: q_heads must be a multiple of kv_heads");
  rows.validate();
  if (rows.kv_dim != kv_heads * head_dim)
    throw std::invalid_argument("paged_sparse_attn: row width does not match kv geometry");
  if (block_bytes < static_cast<std::uint64_t>(kPhysicalBlockTokens) * rows.row_bytes())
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

  const std::size_t partial_bytes = (kThreads / 32) * head_dim * sizeof(float);

  if (rows.dtype == KvDtype::Q8_0) {
    paged_sparse_attn_kernel<KvCodecQ8_0><<<q_heads, kThreads, partial_bytes, cuda_stream>>>(
        q, table_device, params, gpu_pool, host_pool, block_bytes, rows,
        static_cast<int>(seq_len), static_cast<int>(q_heads), static_cast<int>(kv_heads),
        static_cast<int>(head_dim), out);
  } else {
    paged_sparse_attn_kernel<KvCodecQ4_0><<<q_heads, kThreads, partial_bytes, cuda_stream>>>(
        q, table_device, params, gpu_pool, host_pool, block_bytes, rows,
        static_cast<int>(seq_len), static_cast<int>(q_heads), static_cast<int>(kv_heads),
        static_cast<int>(head_dim), out);
  }
}

}  // namespace engine
