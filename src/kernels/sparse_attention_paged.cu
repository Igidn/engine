// Paged sparse attention: same softmax as the contiguous op, but every token's
// KV row is resolved through the block table (GPU pool or mapped host tier)
// and decoded from the configured KV dtype (q8_0 / q4_0) on the fly.
// sm70: no cp.async/TMA; scalar loads with one block per query head.
//
// The query heads of one KV head all read the same rows, so the rows are
// decoded once into a dense scratch ([kv_heads][count][head_dim] for K and V)
// and the per-head attention math reads plain floats. Every product and every
// partial sum is evaluated in the same order as a single-block kernel would,
// so results are bit-identical to it.
//
// The score pass (one serial dot per attended token) is spread over up to
// kAttnSplitGroups blocks per head and reads keys four floats at a time while
// keeping the per-element order; the max/exp/sum/normalize keeps the original
// order, and the weighted V sum is split over kValueSplitGroups token ranges
// per head and combined in group order.

#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

#include "kernels/sparse_attention_paged.h"

namespace engine {
namespace {

constexpr int kThreads = 256;

// Attended tokens per score block: enough blocks to fill the SMs.
constexpr int kMinTokensPerBlock = 64;

struct SelectionParams {
  int n_blocks;
  int partial_block;
  int block_ids[kTopIndexerBlocks];
};

// Attended token list length: every token of the selected blocks, then the
// in-progress partial block. Kept in sync with the loop in the gather kernel.
int attended_count(const SelectionParams& selection, int seq_len) {
  int count = std::min(selection.n_blocks * static_cast<int>(kIndexerBlockTokens), seq_len);
  if (selection.partial_block >= 0)
    count += std::min(static_cast<int>(kIndexerBlockTokens),
                      std::max(0, seq_len - selection.partial_block *
                                           static_cast<int>(kIndexerBlockTokens)));
  return count;
}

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

// One block per (token tile, KV head): decode the tile's K and V slices into
// the dense scratch. Codec is KvCodecQ8_0 or KvCodecQ4_0. A tile of tokens per
// block keeps the launch at a few hundred blocks instead of one per token.
constexpr int kGatherTokensPerBlock = 8;

template <typename Codec>
__global__ void gather_selected_kv_kernel(const BlockTableEntry* table,
                                          SelectionParams selection,
                                          const std::uint8_t* gpu_pool,
                                          const std::uint8_t* host_pool,
                                          std::uint64_t block_bytes, KvRowLayout rows,
                                          int seq_len, int count, int head_dim,
                                          float* k_scratch, float* v_scratch) {
  const int kv_head = blockIdx.y;
  const int first = blockIdx.x * kGatherTokensPerBlock;
  const int full = selection.n_blocks * static_cast<int>(kIndexerBlockTokens);
  const std::uint32_t k_base = static_cast<std::uint32_t>(kv_head * head_dim);
  const std::uint32_t v_base = rows.kv_dim + static_cast<std::uint32_t>(kv_head * head_dim);
  for (int i = first; i < first + kGatherTokensPerBlock && i < count; ++i) {
    const int block = i < full ? selection.block_ids[i / static_cast<int>(kIndexerBlockTokens)]
                              : selection.partial_block;
    const int token = block * static_cast<int>(kIndexerBlockTokens) +
                      i % static_cast<int>(kIndexerBlockTokens);
    if (token >= seq_len) continue;

    const BlockTableEntry entry = table[token / static_cast<int>(kPhysicalBlockTokens)];
    const std::uint8_t* base = entry.tier == BlockTier::Gpu ? gpu_pool : host_pool;
    const std::uint8_t* row = base + entry.physical_slot * block_bytes +
                             static_cast<std::uint64_t>(token % kPhysicalBlockTokens) *
                                 rows.row_bytes();
    const std::int64_t offset = (static_cast<std::int64_t>(kv_head) * count + i) * head_dim;
    float* k_dst = k_scratch + offset;
    float* v_dst = v_scratch + offset;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
      k_dst[d] = Codec::element(row, k_base + static_cast<std::uint32_t>(d));
      v_dst[d] = Codec::element(row, v_base + static_cast<std::uint32_t>(d));
    }
  }
}

// Same as the scalar kernel below, but keys and queries are read as float4.
// The four products of a vector are still added one at a time in dimension
// order, so the accumulated value is bit-identical; only the loads widen.
__global__ void paged_sparse_attn_score_vec4_kernel(const float* q, int count,
                                                    int q_heads, int kv_heads,
                                                    int head_dim,
                                                    const float* k_scratch,
                                                    float* scores) {
  const int head = blockIdx.x;
  const int groups = gridDim.y;
  const int group = blockIdx.y;
  const int group_heads = q_heads / kv_heads;
  const int kv_head = head / group_heads;
  const int chunk = (count + groups - 1) / groups;
  const int first = group * chunk;
  const int last = min(count, first + chunk);
  const float* k_base =
      k_scratch + static_cast<std::int64_t>(kv_head) * count * head_dim;
  const float4* query = reinterpret_cast<const float4*>(q + head * head_dim);
  const float scale = rsqrtf(static_cast<float>(head_dim));
  for (int i = first + threadIdx.x; i < last; i += blockDim.x) {
    const float4* key = reinterpret_cast<const float4*>(
        k_base + static_cast<std::int64_t>(i) * head_dim);
    float dot = 0.0f;
    for (int d = 0; d < head_dim / 4; ++d) {
      const float4 k = key[d];
      const float4 query4 = query[d];
      dot += query4.x * k.x;
      dot += query4.y * k.y;
      dot += query4.z * k.z;
      dot += query4.w * k.w;
    }
    scores[static_cast<std::int64_t>(head) * count + i] = dot * scale;
  }
}

// One block per (query head, token group): the serial per-token dot products of
// one head's attended tokens, written to the [q_heads][count] score buffer. The
// dot is scalar and in dimension order, exactly as the single-block kernel.
__global__ void paged_sparse_attn_score_kernel(const float* q, int count,
                                               int q_heads, int kv_heads, int head_dim,
                                               const float* k_scratch, float* scores) {
  const int head = blockIdx.x;
  const int groups = gridDim.y;
  const int group = blockIdx.y;
  const int group_heads = q_heads / kv_heads;
  const int kv_head = head / group_heads;
  const int chunk = (count + groups - 1) / groups;
  const int first = group * chunk;
  const int last = min(count, first + chunk);
  const float* k_base =
      k_scratch + static_cast<std::int64_t>(kv_head) * count * head_dim;
  const float* query = q + head * head_dim;
  const float scale = rsqrtf(static_cast<float>(head_dim));
  for (int i = first + threadIdx.x; i < last; i += blockDim.x) {
    const float* key = k_base + static_cast<std::int64_t>(i) * head_dim;
    float dot = 0.0f;
    for (int d = 0; d < head_dim; ++d) dot += query[d] * key[d];
    scores[static_cast<std::int64_t>(head) * count + i] = dot * scale;
  }
}

// One block per query head: max, exp, sum and normalize the attended tokens'
// scores in place, in the original order. The value pass then reads them.
__global__ void paged_sparse_attn_norm_kernel(float* scores, int count) {
  const int head = blockIdx.x;
  float* head_scores = scores + static_cast<std::int64_t>(head) * count;

  const float best = block_reduce(head_scores, count, -CUDART_INF_F, MaxOp{});
  for (int i = threadIdx.x; i < count; i += blockDim.x)
    head_scores[i] = expf(head_scores[i] - best);
  const float total = block_reduce(head_scores, count, 0.0f, AddOp{});
  for (int i = threadIdx.x; i < count; i += blockDim.x) head_scores[i] /= total;
}

// One block per (query head, token group): accumulate the normalized score
// weighted V rows of the group's token range, writing one partial per group.
// The combine kernel sums the partials in group order.
__global__ void paged_sparse_attn_value_split_kernel(const float* scores, int count,
                                                     int q_heads, int kv_heads,
                                                     int head_dim,
                                                     const float* v_scratch,
                                                     float* out_partial) {
  const int head = blockIdx.x;
  const int group = blockIdx.y;
  const int group_heads = q_heads / kv_heads;
  const int kv_head = head / group_heads;
  const int chunk = (count + kValueSplitGroups - 1) / kValueSplitGroups;
  const int first = group * chunk;
  const int last = min(count, first + chunk);
  const float* v_base =
      v_scratch + static_cast<std::int64_t>(kv_head) * count * head_dim;
  const float* head_scores = scores + static_cast<std::int64_t>(head) * count;
  for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
    float acc = 0.0f;
    for (int i = first; i < last; ++i)
      acc += head_scores[i] * v_base[static_cast<std::int64_t>(i) * head_dim + d];
    out_partial[(static_cast<std::int64_t>(head) * kValueSplitGroups + group) *
                    head_dim + d] = acc;
  }
}

// One thread per (query head, dimension): sum the group partials in order.
__global__ void paged_sparse_attn_value_combine_kernel(const float* out_partial,
                                                       int q_heads, int head_dim,
                                                       float* out) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= q_heads * head_dim) return;
  const int head = index / head_dim;
  const int d = index % head_dim;
  float acc = 0.0f;
  for (int group = 0; group < kValueSplitGroups; ++group)
    acc += out_partial[(static_cast<std::int64_t>(head) * kValueSplitGroups + group) *
                           head_dim + d];
  out[index] = acc;
}

}  // namespace

void paged_sparse_attn(const float* q, const BlockTableEntry* table,
                       BlockTableEntry* table_device, std::uint32_t table_len,
                       const IndexerSelection& selection, const std::uint8_t* gpu_pool,
                       const std::uint8_t* host_pool, std::uint64_t block_bytes,
                       std::uint32_t seq_len, std::uint32_t q_heads,
                       std::uint32_t kv_heads, std::uint32_t head_dim,
                       const KvRowLayout& rows, float* scratch, float* out, void* stream) {
  if (seq_len == 0 || q_heads == 0 || head_dim == 0) return;
  if (q == nullptr || table == nullptr || gpu_pool == nullptr || out == nullptr ||
      scratch == nullptr)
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

  const int count = attended_count(params, static_cast<int>(seq_len));
  const int head_dim_int = static_cast<int>(head_dim);
  const int q_heads_int = static_cast<int>(q_heads);
  const int kv_heads_int = static_cast<int>(kv_heads);
  float* v_scratch =
      scratch + static_cast<std::int64_t>(kv_heads_int) * count * head_dim_int;
  if (count > 0) {
    const dim3 gather_grid(static_cast<unsigned>((count + kGatherTokensPerBlock - 1) /
                                                 kGatherTokensPerBlock),
                           kv_heads);
    if (rows.dtype == KvDtype::Q8_0) {
      gather_selected_kv_kernel<KvCodecQ8_0><<<gather_grid, kThreads, 0, cuda_stream>>>(
          table_device, params, gpu_pool, host_pool, block_bytes, rows,
          static_cast<int>(seq_len), count, head_dim_int, scratch, v_scratch);
    } else {
      gather_selected_kv_kernel<KvCodecQ4_0><<<gather_grid, kThreads, 0, cuda_stream>>>(
          table_device, params, gpu_pool, host_pool, block_bytes, rows,
          static_cast<int>(seq_len), count, head_dim_int, scratch, v_scratch);
    }

    const int groups = std::max(1, std::min(kAttnSplitGroups, count / kMinTokensPerBlock));
    float* scores =
        v_scratch + static_cast<std::int64_t>(kv_heads_int) * count * head_dim_int;
    float* out_partial = scores + static_cast<std::int64_t>(q_heads_int) * count;
    const dim3 score_grid(q_heads, static_cast<unsigned>(groups));
    if (head_dim_int % 4 == 0) {
      paged_sparse_attn_score_vec4_kernel<<<score_grid, kThreads, 0, cuda_stream>>>(
          q, count, q_heads_int, kv_heads_int, head_dim_int, scratch, scores);
    } else {
      paged_sparse_attn_score_kernel<<<score_grid, kThreads, 0, cuda_stream>>>(
          q, count, q_heads_int, kv_heads_int, head_dim_int, scratch, scores);
    }
    paged_sparse_attn_norm_kernel<<<q_heads_int, kThreads, 0, cuda_stream>>>(
        scores, count);
    paged_sparse_attn_value_split_kernel<<<dim3(q_heads, kValueSplitGroups), kThreads,
                                          0, cuda_stream>>>(
        scores, count, q_heads_int, kv_heads_int, head_dim_int, v_scratch, out_partial);
    const int combine_threads = 256;
    paged_sparse_attn_value_combine_kernel<<<
        (q_heads_int * head_dim_int + combine_threads - 1) / combine_threads,
        combine_threads, 0, cuda_stream>>>(out_partial, q_heads_int, head_dim_int, out);
  } else if (cudaMemsetAsync(out, 0, static_cast<std::size_t>(q_heads) * head_dim *
                                           sizeof(float), cuda_stream) != cudaSuccess) {
    cudaGetLastError();
    throw std::runtime_error("paged_sparse_attn: output clear failed");
  }
}

}  // namespace engine
