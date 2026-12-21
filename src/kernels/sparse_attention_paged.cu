// Paged sparse attention: same softmax as the contiguous op, but every token's
// KV row is resolved through the block table (GPU pool or mapped host tier)
// and decoded from the configured KV dtype (q8_0 / q4_0) on the fly.
// sm70: no cp.async/TMA; scalar loads, one block per query head.
//
// The query heads of one KV head all read the same rows, so the rows are
// decoded once into a dense scratch ([kv_heads][count][head_dim] for K and V)
// and the per-head attention math reads plain floats.
//
// The attention is split over the attended tokens: one block per (head, token
// group) keeps a running max, sum and value accumulator for its slice (flash
// attention with online softmax), and a combine kernel merges the slices with
// the exp(max_g - max) rescale. Two sub-groups per block halve the serial
// value chain again.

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

// Tokens per group: enough groups to fill the SMs, and never so few tokens per
// group that the per-block reductions dominate.
constexpr int kMinTokensPerGroup = 64;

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

struct MaxOp {
  __device__ float operator()(float a, float b) const { return fmaxf(a, b); }
};
struct AddOp {
  __device__ float operator()(float a, float b) const { return a + b; }
};

// Reduction over the `width` threads of one sub-group (a multiple of 32). All
// sub-groups of the block run the same barrier sequence, so __syncthreads is
// safe. `scratch` is this sub-group's own slice of at least width/32 floats.
template <typename Op>
__device__ float subgroup_reduce(float* scratch, float value, int width, Op op) {
  for (int stride = 16; stride > 0; stride /= 2)
    value = op(value, __shfl_down_sync(0xffffffffu, value, stride));
  const int lane = threadIdx.x % 32;
  const int within = threadIdx.x % width;
  const int warps = width / 32;
  if (lane == 0) scratch[within / 32] = value;
  __syncthreads();
  float total = scratch[0];
  for (int w = 1; w < warps; ++w) total = op(total, scratch[w]);
  __syncthreads();
  return total;
}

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

// One block per (query head, token group). Each thread owns a few query dims
// of one sub-group; the score pass assigns one attended token per thread at a
// time (the dot is serial over the dims), and the value pass keeps one
// accumulator per owned dim over the sub-group's tokens.
__global__ void paged_sparse_attn_split_kernel(
    const float* q, int count, int chunk, int groups, int q_heads, int kv_heads,
    int head_dim, const float* k_scratch, const float* v_scratch, float* part_acc,
    float* part_m, float* part_s) {
  const int head = blockIdx.x;
  const int group = blockIdx.y;
  const int group_heads = q_heads / kv_heads;
  const int kv_head = head / group_heads;
  const int width = blockDim.x / kAttnSubGroups;
  const int sub = threadIdx.x / width;
  const int lane = threadIdx.x % width;

  const int first = group * chunk;
  if (first >= count) return;
  const int last = min(count, first + chunk);
  const int len = last - first;
  const int start = first + (sub * len) / kAttnSubGroups;
  const int end = first + ((sub + 1) * len) / kAttnSubGroups;

  extern __shared__ float scores[];  // chunk floats, indexed by i - first
  __shared__ float reduce_scratch[kAttnSubGroups * 8];

  const float* k_base =
      k_scratch + static_cast<std::int64_t>(kv_head) * count * head_dim;
  const float* v_base =
      v_scratch + static_cast<std::int64_t>(kv_head) * count * head_dim;
  const float* query = q + head * head_dim;
  const float scale = rsqrtf(static_cast<float>(head_dim));
  const bool vectorized =
      head_dim % 4 == 0 &&
      ((reinterpret_cast<std::uintptr_t>(k_base) |
        reinterpret_cast<std::uintptr_t>(query)) & 15u) == 0;

  for (int i = start + lane; i < end; i += width) {
    const float* key = k_base + static_cast<std::int64_t>(i) * head_dim;
    float dot = 0.0f;
    if (vectorized) {
      const float4* key4 = reinterpret_cast<const float4*>(key);
      const float4* query4 = reinterpret_cast<const float4*>(query);
      for (int d = 0; d < head_dim / 4; ++d) {
        const float4 k = key4[d];
        const float4 v = query4[d];
        dot += k.x * v.x + k.y * v.y + k.z * v.z + k.w * v.w;
      }
    } else {
      for (int d = 0; d < head_dim; ++d) dot += query[d] * key[d];
    }
    scores[i - first] = dot * scale;
  }

  float local_max = -CUDART_INF_F;
  for (int i = start + lane; i < end; i += width)
    local_max = fmaxf(local_max, scores[i - first]);
  const float max = subgroup_reduce(reduce_scratch + sub * 8, local_max, width, MaxOp{});

  float local_sum = 0.0f;
  for (int i = start + lane; i < end; i += width) {
    const float p = expf(scores[i - first] - max);
    scores[i - first] = p;
    local_sum += p;
  }
  const float sum = subgroup_reduce(reduce_scratch + sub * 8, local_sum, width, AddOp{});

  const int part = (head * groups + group) * kAttnSubGroups + sub;
  for (int d = lane; d < head_dim; d += width) {
    float acc = 0.0f;
    for (int i = start; i < end; ++i)
      acc += scores[i - first] * v_base[static_cast<std::int64_t>(i) * head_dim + d];
    part_acc[static_cast<std::int64_t>(part) * head_dim + d] = acc;
  }
  if (lane == 0) {
    part_m[part] = max;
    part_s[part] = sum;
  }
}

// One block per query head: merge the token groups with the online-softmax
// rescale. weights[p] = exp(max_p - max), out = sum_p acc_p * weights[p] / sum.
__global__ void paged_sparse_attn_combine_kernel(int groups, int head_dim,
                                                 const float* part_acc,
                                                 const float* part_m,
                                                 const float* part_s, float* out) {
  const int head = blockIdx.x;
  const int parts = groups * kAttnSubGroups;
  const float* head_acc = part_acc + static_cast<std::int64_t>(head) * parts * head_dim;
  const float* head_m = part_m + head * parts;
  const float* head_s = part_s + head * parts;
  extern __shared__ float weights[];  // parts weights + the inverse total

  if (threadIdx.x == 0) {
    float max = -CUDART_INF_F;
    for (int p = 0; p < parts; ++p) max = fmaxf(max, head_m[p]);
    float total = 0.0f;
    for (int p = 0; p < parts; ++p) {
      const float w = head_m[p] == -CUDART_INF_F ? 0.0f : expf(head_m[p] - max);
      weights[p] = w;
      total += head_s[p] * w;
    }
    weights[parts] = total > 0.0f ? 1.0f / total : 0.0f;
  }
  __syncthreads();

  for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
    float acc = 0.0f;
    for (int p = 0; p < parts; ++p)
      acc += head_acc[static_cast<std::int64_t>(p) * head_dim + d] * weights[p];
    out[head * head_dim + d] = acc * weights[parts];
  }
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

    const int groups =
        std::max(1, std::min(kAttnSplitGroups, count / kMinTokensPerGroup));
    const int chunk = (count + groups - 1) / groups;
    const int parts = groups * kAttnSubGroups;
    float* part_acc = v_scratch + static_cast<std::int64_t>(kv_heads_int) * count * head_dim_int;
    float* part_m = part_acc + static_cast<std::int64_t>(q_heads_int) * parts * head_dim_int;
    float* part_s = part_m + static_cast<std::int64_t>(q_heads_int) * parts;

    const dim3 attn_grid(q_heads, static_cast<unsigned>(groups));
    paged_sparse_attn_split_kernel<<<attn_grid, kThreads,
                                    static_cast<std::size_t>(chunk) * sizeof(float),
                                    cuda_stream>>>(
        q, count, chunk, groups, q_heads_int, kv_heads_int, head_dim_int, scratch,
        v_scratch, part_acc, part_m, part_s);
    paged_sparse_attn_combine_kernel<<<q_heads_int, 128,
                                      static_cast<std::size_t>(parts + 1) * sizeof(float),
                                      cuda_stream>>>(groups, head_dim_int, part_acc,
                                                     part_m, part_s, out);
  } else if (cudaMemsetAsync(out, 0, static_cast<std::size_t>(q_heads) * head_dim *
                                           sizeof(float), cuda_stream) != cudaSuccess) {
    cudaGetLastError();
    throw std::runtime_error("paged_sparse_attn: output clear failed");
  }
}

}  // namespace engine
