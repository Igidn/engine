// Contiguous sparse attention: softmax over the selected token set, read from
// a contiguous KV buffer. sm70 path: warp-cooperative scalar loads (Volta has
// no cp.async/TMA), one block per query head.

#include <cuda_runtime.h>
#include <math_constants.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>

#include "kernels/sparse_attention.h"

namespace engine {
namespace {

constexpr int kThreads = 128;
constexpr int kMaxAttended =
    static_cast<int>(kTopIndexerBlocks * kIndexerBlockTokens + kIndexerBlockTokens);

// Passed by value: at most 512 block ids plus the partial block.
struct SelectionParams {
  int n_blocks;
  int partial_block;
  int block_ids[kTopIndexerBlocks];
};

__global__ void sparse_attn_kernel(const float* q, const float* k, const float* v,
                                   SelectionParams selection, int seq_len,
                                   int q_heads, int kv_heads, int head_dim,
                                   float* out) {
  const int head = blockIdx.x;
  const int group = q_heads / kv_heads;
  const int kv_head = head / group;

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

  const int count = selected_count;
  const float scale = rsqrtf(static_cast<float>(head_dim));
  for (int i = threadIdx.x; i < count; i += blockDim.x) {
    const int token = token_ids[i];
    float dot = 0.0f;
    for (int d = 0; d < head_dim; ++d)
      dot += q[head * head_dim + d] *
             k[(static_cast<std::int64_t>(token) * kv_heads + kv_head) * head_dim + d];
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
      acc += scores[i] *
             v[(static_cast<std::int64_t>(token_ids[i]) * kv_heads + kv_head) * head_dim + d];
    }
    out[head * head_dim + d] = acc;
  }
}

}  // namespace

void sparse_attn_contiguous(const float* q, const float* k, const float* v,
                            const IndexerSelection& selection, std::uint32_t seq_len,
                            std::uint32_t q_heads, std::uint32_t kv_heads,
                            std::uint32_t head_dim, float* out, void* stream) {
  if (seq_len == 0 || q_heads == 0 || head_dim == 0) return;
  if (q == nullptr || k == nullptr || v == nullptr || out == nullptr)
    throw std::invalid_argument("sparse_attn_contiguous: null buffer");
  if (kv_heads == 0 || q_heads % kv_heads != 0)
    throw std::invalid_argument("sparse_attn_contiguous: q_heads must be a multiple of kv_heads");
  if (selection.block_ids.size() > kTopIndexerBlocks)
    throw std::invalid_argument("sparse_attn_contiguous: selection exceeds the block contract");

  SelectionParams params{};
  params.n_blocks = static_cast<int>(selection.block_ids.size());
  params.partial_block = selection.partial_block == kInvalidIndexerBlock
                             ? -1
                             : static_cast<int>(selection.partial_block);
  for (std::size_t i = 0; i < selection.block_ids.size(); ++i)
    params.block_ids[i] = static_cast<int>(selection.block_ids[i]);

  sparse_attn_kernel<<<q_heads, kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
      q, k, v, params, static_cast<int>(seq_len), static_cast<int>(q_heads),
      static_cast<int>(kv_heads), static_cast<int>(head_dim), out);
}

}  // namespace engine
