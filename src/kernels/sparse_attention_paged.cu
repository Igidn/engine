// Paged sparse attention: same softmax as the contiguous op, but every token's
// KV row is resolved through the block table (GPU pool or mapped host tier).
// sm70: no cp.async/TMA; scalar loads with one block per query head.

#include <cuda_runtime.h>
#include <math_constants.h>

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

__global__ void paged_sparse_attn_kernel(const float* q, const BlockTableEntry* table,
                                         SelectionParams selection,
                                         const float* gpu_pool, const float* host_pool,
                                         std::uint64_t block_floats, int seq_len,
                                         int q_heads, int kv_heads, int head_dim,
                                         float* out) {
  const int head = blockIdx.x;
  const int group = q_heads / kv_heads;
  const int kv_head = head / group;
  const int kv_row = kv_heads * head_dim;
  const int token_floats = 2 * kv_row;

  __shared__ int token_ids[kMaxAttended];
  __shared__ float scores[kMaxAttended];
  __shared__ int selected_count;

  if (threadIdx.x == 0) {
    int count = 0;
    const auto add = [&](int token) {
      if (token >= seq_len) return;
      for (int i = 0; i < count; ++i) {
        if (token_ids[i] == token) return;
      }
      token_ids[count++] = token;
    };
    for (int block = 0; block < selection.n_blocks; ++block) {
      for (int i = 0; i < static_cast<int>(kIndexerBlockTokens); ++i)
        add(selection.block_ids[block] * static_cast<int>(kIndexerBlockTokens) + i);
    }
    if (selection.partial_block >= 0) {
      for (int i = 0; i < static_cast<int>(kIndexerBlockTokens); ++i)
        add(selection.partial_block * static_cast<int>(kIndexerBlockTokens) + i);
    }
    selected_count = count;
  }
  __syncthreads();

  const auto kv_row_ptr = [&](int token) -> const float* {
    const BlockTableEntry entry = table[token / static_cast<int>(kPhysicalBlockTokens)];
    const float* base = entry.tier == BlockTier::Gpu ? gpu_pool : host_pool;
    return base + entry.physical_slot * block_floats +
           static_cast<std::uint64_t>(token % kPhysicalBlockTokens) * token_floats;
  };

  const int count = selected_count;
  const float scale = rsqrtf(static_cast<float>(head_dim));
  for (int i = threadIdx.x; i < count; i += blockDim.x) {
    const float* row = kv_row_ptr(token_ids[i]);
    float dot = 0.0f;
    for (int d = 0; d < head_dim; ++d)
      dot += q[head * head_dim + d] * row[kv_head * head_dim + d];
    scores[i] = dot * scale;
  }
  __syncthreads();

  if (threadIdx.x == 0 && count > 0) {
    float best = -CUDART_INF_F;
    for (int i = 0; i < count; ++i) best = fmaxf(best, scores[i]);
    float total = 0.0f;
    for (int i = 0; i < count; ++i) {
      scores[i] = expf(scores[i] - best);
      total += scores[i];
    }
    for (int i = 0; i < count; ++i) scores[i] /= total;
  }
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
                       std::uint32_t table_len, const IndexerSelection& selection,
                       const float* gpu_pool, const float* host_pool,
                       std::uint64_t block_bytes, std::uint32_t seq_len,
                       std::uint32_t q_heads, std::uint32_t kv_heads,
                       std::uint32_t head_dim, float* out, void* stream) {
  if (seq_len == 0 || q_heads == 0 || head_dim == 0) return;
  if (q == nullptr || table == nullptr || gpu_pool == nullptr || out == nullptr)
    throw std::invalid_argument("paged_sparse_attn: null buffer");
  if (kv_heads == 0 || q_heads % kv_heads != 0)
    throw std::invalid_argument("paged_sparse_attn: q_heads must be a multiple of kv_heads");
  if (block_bytes % sizeof(float) != 0)
    throw std::invalid_argument("paged_sparse_attn: block bytes not float aligned");
  if (static_cast<std::uint64_t>(table_len) * kPhysicalBlockTokens < seq_len)
    throw std::invalid_argument("paged_sparse_attn: block table does not cover the sequence");

  BlockTableEntry* device_table = nullptr;
  if (cudaMalloc(reinterpret_cast<void**>(&device_table),
                 table_len * sizeof(BlockTableEntry)) != cudaSuccess) {
    cudaGetLastError();
    throw std::runtime_error("paged_sparse_attn: table allocation failed");
  }
  if (cudaMemcpy(device_table, table, table_len * sizeof(BlockTableEntry),
                 cudaMemcpyHostToDevice) != cudaSuccess) {
    cudaFree(device_table);
    cudaGetLastError();
    throw std::runtime_error("paged_sparse_attn: table copy failed");
  }

  SelectionParams params{};
  params.n_blocks = static_cast<int>(selection.block_ids.size());
  params.partial_block = selection.partial_block == kInvalidIndexerBlock
                             ? -1
                             : static_cast<int>(selection.partial_block);
  for (std::size_t i = 0; i < selection.block_ids.size(); ++i)
    params.block_ids[i] = static_cast<int>(selection.block_ids[i]);

  paged_sparse_attn_kernel<<<q_heads, kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
      q, device_table, params, gpu_pool, host_pool, block_bytes / sizeof(float),
      static_cast<int>(seq_len), static_cast<int>(q_heads), static_cast<int>(kv_heads),
      static_cast<int>(head_dim), out);

  cudaFree(device_table);
}

}  // namespace engine
