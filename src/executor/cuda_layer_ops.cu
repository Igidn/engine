// CUDA implementation of the executor's LayerOps for the Qwen4 architecture:
// hyper-connection residual streams, gated DeltaNet layers with convolution,
// gated full attention, MoE FFN with a gated shared expert, and the final
// hyper-connection mixer + LM head. Decode-oriented: one token at a time,
// stream-synchronized between layers.

#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <bit>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "executor/cuda_layer_ops.h"
#include "executor/debug_dump.h"
#include "kernels/quant_types.h"
#include "kernels/sparse_attention_paged.h"
#include "kv/block_manager.h"
#include "state/gdn_state_pool.h"

namespace engine {
namespace {

constexpr int kThreads = 256;
constexpr int kMaxGdnHeadDim = 128;

// The 64-token-wide matmul tile only pays off once a chunk is wide enough;
// below that the token-serial GEMV path does less total work. ENGINE_PREFILL_BATCH=0
// keeps the token-serial path for A/B runs.
bool batched_prefill(std::size_t tokens) {
  const char* flag = std::getenv("ENGINE_PREFILL_BATCH");
  if (flag != nullptr && std::string(flag) == "0") return false;
  return tokens >= 16;
}

#define CUDA_CHECK(expr)                                                       \
  do {                                                                         \
    const cudaError_t error_ = (expr);                                          \
    if (error_ != cudaSuccess) {                                                \
      throw std::runtime_error(std::string("cuda backend: ") +                  \
                               cudaGetErrorString(error_) + " at " + __FILE__ + \
                               ":" + std::to_string(__LINE__));                 \
    }                                                                          \
  } while (0)

__global__ void rmsnorm_kernel(float* out, const float* x, const float* weight,
                              int n, float epsilon) {
  __shared__ float reduction[kThreads];
  float sum = 0.0f;
  for (int i = threadIdx.x; i < n; i += blockDim.x) sum += x[i] * x[i];
  reduction[threadIdx.x] = sum;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride) reduction[threadIdx.x] += reduction[threadIdx.x + stride];
    __syncthreads();
  }
  const float scale = rsqrtf(reduction[0] / static_cast<float>(n) + epsilon);
  for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = x[i] * scale * weight[i];
}

__global__ void head_rmsnorm_kernel(float* data, const float* weight, int heads,
                                    int dim, float epsilon) {
  const int head = blockIdx.x;
  float* x = data + static_cast<std::int64_t>(head) * dim;
  __shared__ float reduction[kThreads];
  float sum = 0.0f;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) sum += x[i] * x[i];
  reduction[threadIdx.x] = sum;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride) reduction[threadIdx.x] += reduction[threadIdx.x + stride];
    __syncthreads();
  }
  const float scale = rsqrtf(reduction[0] / static_cast<float>(dim) + epsilon);
  for (int i = threadIdx.x; i < dim; i += blockDim.x) x[i] = x[i] * scale * weight[i];
}

__global__ void hc_finalize_kernel(float* mixed, float* inject, const float* xn,
                                  const float* gate, const float* lo_inject,
                                  int hidden, int hc, int hc_lr) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < hidden) {
    float sum = 0.0f;
    for (int stream = 0; stream < hc; ++stream)
      sum += xn[stream * hidden + i] * (1.0f / (1.0f + expf(-gate[stream * hidden + i])));
    mixed[i] = sum / static_cast<float>(hc);
  }
  if (inject != nullptr && i < hc)
    inject[i] = lo_inject[hc_lr + i] / static_cast<float>(hc);
}

__global__ void hc_combine_kernel(float* residual, const float* block_out,
                                  const float* inject, int hidden, int hc) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= hidden) return;
  for (int stream = 0; stream < hc; ++stream) {
    const float weight = 2.0f * (1.0f / (1.0f + expf(-inject[stream])));
    residual[stream * hidden + i] += block_out[i] * weight;
  }
}

// One RMS norm per (token, hyper-connection stream): blockIdx.x indexes the
// token-major stream array, so a chunk normalizes with one launch.
__global__ void grouped_rmsnorm_batch_kernel(float* out, const float* x,
                                             const float* gamma, int n, int hc,
                                             float epsilon) {
  const int stream = blockIdx.x % hc;
  const float* xs = x + static_cast<std::int64_t>(blockIdx.x) * n;
  float* os = out + static_cast<std::int64_t>(blockIdx.x) * n;
  const float* gs = gamma + static_cast<std::int64_t>(stream) * n;
  __shared__ float reduction[kThreads];
  float sum = 0.0f;
  for (int i = threadIdx.x; i < n; i += blockDim.x) sum += xs[i] * xs[i];
  reduction[threadIdx.x] = sum;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride) reduction[threadIdx.x] += reduction[threadIdx.x + stride];
    __syncthreads();
  }
  const float scale = rsqrtf(reduction[0] / static_cast<float>(n) + epsilon);
  for (int i = threadIdx.x; i < n; i += blockDim.x) os[i] = xs[i] * scale * gs[i];
}

__global__ void hc_finalize_batch_kernel(float* mixed, float* inject, const float* xn,
                                         const float* gate, const float* lo_inject,
                                         int hidden, int hc, int hc_lr) {
  const int t = blockIdx.y;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < hidden) {
    float sum = 0.0f;
    for (int stream = 0; stream < hc; ++stream) {
      const std::int64_t at = static_cast<std::int64_t>(t) * hc * hidden + stream * hidden + i;
      sum += xn[at] * (1.0f / (1.0f + expf(-gate[at])));
    }
    mixed[static_cast<std::int64_t>(t) * hidden + i] = sum / static_cast<float>(hc);
  }
  if (i < hc)
    inject[t * hc + i] =
        lo_inject[static_cast<std::int64_t>(t) * (hc_lr + hc) + hc_lr + i] /
        static_cast<float>(hc);
}

__global__ void hc_combine_batch_kernel(float* residual, const float* block_out,
                                        const float* inject, int hidden, int hc) {
  const int t = blockIdx.y;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= hidden) return;
  for (int stream = 0; stream < hc; ++stream) {
    const float weight = 2.0f * (1.0f / (1.0f + expf(-inject[t * hc + stream])));
    residual[static_cast<std::int64_t>(t) * hc * hidden + stream * hidden + i] +=
        block_out[static_cast<std::int64_t>(t) * hidden + i] * weight;
  }
}

__global__ void silu_scale_batch_kernel(float* out, const float* in, int in_stride,
                                        float scale, int n) {
  const int t = blockIdx.y;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float x = in[static_cast<std::int64_t>(t) * in_stride + i] * scale;
  out[static_cast<std::int64_t>(t) * n + i] = x / (1.0f + expf(-x));
}

__global__ void silu_multiply_batch_kernel(float* gate, const float* up,
                                           int up_stride, int n) {
  const int t = blockIdx.y;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const std::int64_t at = static_cast<std::int64_t>(t) * n + i;
  const float g = gate[at];
  gate[at] = (g / (1.0f + expf(-g))) * up[static_cast<std::int64_t>(t) * up_stride + i];
}

__global__ void moe_reduce_batch_kernel(float* out, const float* down,
                                        const float* scales, const float* shared_out,
                                        const float* shared_scale, int hidden,
                                        int top_k) {
  const int t = blockIdx.y;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= hidden) return;
  float acc = 0.0f;
  for (int slot = 0; slot < top_k; ++slot)
    acc += scales[t * top_k + slot] *
           down[(static_cast<std::int64_t>(t) * top_k + slot) * hidden + i];
  const float gate = 1.0f / (1.0f + expf(-shared_scale[t]));
  out[static_cast<std::int64_t>(t) * hidden + i] =
      acc + shared_out[static_cast<std::int64_t>(t) * hidden + i] * gate;
}

// ---------------------------------------------------- grouped routed experts
//
// A chunk routes every token to top_k experts; the same expert row then serves
// all its assigned tokens. The assignments are bucketed by expert on the
// device (count, prefix sum, atomic scatter into sorted order), and one block
// per (expert, output row) walks its bucket so the weight row is dequantized
// once per eight assignments instead of once per assignment.

__global__ void moe_count_assignments_kernel(const std::uint32_t* ids, int total,
                                             int* counts) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < total;
       i += blockDim.x * gridDim.x)
    atomicAdd(&counts[ids[i]], 1);
}

__global__ void moe_prefix_sum_kernel(const int* counts, int* offsets, int* cursor,
                                      int experts) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  int sum = 0;
  for (int i = 0; i < experts; ++i) {
    offsets[i] = sum;
    cursor[i] = sum;
    sum += counts[i];
  }
}

__global__ void moe_scatter_assignments_kernel(const std::uint32_t* ids,
                                               int* cursor, int* assignments,
                                               int total) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < total;
       i += blockDim.x * gridDim.x) {
    const int expert = static_cast<int>(ids[i]);
    // cursor starts at each expert's offset, so the atomic result is the
    // assignment's final position in sorted order.
    assignments[atomicAdd(&cursor[expert], 1)] = i;
  }
}

constexpr int kMoeTokenTile = 8;

// Block-wide sums of the kMoeTokenTile accumulators each thread holds.
__device__ void moe_reduce_tile(float* accumulators, float* shared,
                                float* result) {
  constexpr int kWarps = kThreads / 32;
  const int lane = threadIdx.x % 32;
  const int warp = threadIdx.x / 32;
#pragma unroll
  for (int t = 0; t < kMoeTokenTile; ++t) {
    float value = accumulators[t];
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2)
      value += __shfl_down_sync(0xffffffffu, value, offset);
    if (lane == 0) shared[t * kWarps + warp] = value;
  }
  __syncthreads();
  if (threadIdx.x < kMoeTokenTile) {
    float sum = 0.0f;
    for (int w = 0; w < kWarps; ++w) sum += shared[threadIdx.x * kWarps + w];
    result[threadIdx.x] = sum;
  }
  __syncthreads();
}

// One (expert, row) of a gate or up stack over the expert's assignment bucket.
// The weight row is dequantized once per tile of eight tokens; with
// multiply_silu the previous kernel's gate value is gated and overwritten.
//
// Each block now serves a tile of kMoeRowTile output rows: the activation
// value is loaded once and multiplied into every row's accumulator, so the
// activation reads per weight element drop by the tile size. Each row still
// accumulates over exactly the same elements in the same order and reduces
// through the same tree, so the output is bit-identical.
constexpr int kMoeRowTile = 4;

template <typename Block, int kRows>
__global__ void moe_expert_rows_kernel(const Block* weights, const float* x,
                                       const int* counts, const int* offsets,
                                       const int* assignments, float* out,
                                       int rows, int cols, int top_k,
                                       bool multiply_silu) {
  constexpr int kElements = static_cast<int>(BlockTraits<Block>::kElements);
  const int row_groups = (rows + kRows - 1) / kRows;
  const int expert = blockIdx.x / row_groups;
  const int row0 = (blockIdx.x % row_groups) * kRows;
  const int assigned = counts[expert];
  if (assigned == 0) return;
  const int blocks_per_row = cols / kElements;
  const Block* weight_rows = weights +
                             (static_cast<std::int64_t>(expert) * rows + row0) *
                                 blocks_per_row;
  const int per_thread = cols / blockDim.x;
  __shared__ float shared[kMoeTokenTile * (kThreads / 32)];
  __shared__ float sums[kMoeTokenTile];

  for (int tile_start = 0; tile_start < assigned; tile_start += kMoeTokenTile) {
    const int tile = min(kMoeTokenTile, assigned - tile_start);
    // Constant-bound unrolled loops: the tile index has to stay a compile-time
    // constant or the arrays below spill to local memory.
    int tokens[kMoeTokenTile];
#pragma unroll
    for (int t = 0; t < kMoeTokenTile; ++t)
      tokens[t] = t < tile ? assignments[offsets[expert] + tile_start + t] / top_k : 0;
    float accumulators[kRows][kMoeTokenTile] = {};
    for (int j = 0; j < per_thread; ++j) {
      const int element = threadIdx.x + j * blockDim.x;
      float values[kMoeTokenTile];
#pragma unroll
      for (int t = 0; t < kMoeTokenTile; ++t)
        values[t] = t < tile ? x[static_cast<std::int64_t>(tokens[t]) * cols + element] : 0.0f;
      for (int r = 0; r < kRows; ++r) {
        if (row0 + r >= rows) continue;
        const float weight = block_element(
            weight_rows[static_cast<std::int64_t>(r) * blocks_per_row + element / kElements],
            element % kElements);
#pragma unroll
        for (int t = 0; t < kMoeTokenTile; ++t) accumulators[r][t] += weight * values[t];
      }
    }
    for (int r = 0; r < kRows; ++r) {
      moe_reduce_tile(accumulators[r], shared, sums);
      if (threadIdx.x < tile && row0 + r < rows) {
        const int position = offsets[expert] + tile_start + threadIdx.x;
        float value = sums[threadIdx.x];
        if (multiply_silu) {
          const float gate = out[static_cast<std::int64_t>(position) * rows + row0 + r];
          value = (gate / (1.0f + expf(-gate))) * value;
        }
        out[static_cast<std::int64_t>(position) * rows + row0 + r] = value;
      }
      __syncthreads();
    }
  }
}

// Fused gate+up over an expert's assignment bucket: the same tiling as the
// single-stack kernel, but one block computes both dots per element and writes
// silu(gate) * up. Per-dot accumulation order is unchanged, so the activation
// is bit-identical to the two-launch path. Two row tiles share each activation
// load, and the gate/up row pair shares the element walk.
template <typename Block, int kRows>
__global__ void moe_expert_rows_pair_kernel(const Block* gate_weights,
                                            const Block* up_weights, const float* x,
                                            const int* counts, const int* offsets,
                                            const int* assignments, float* out,
                                            int rows, int cols, int top_k) {
  constexpr int kElements = static_cast<int>(BlockTraits<Block>::kElements);
  const int row_groups = (rows + kRows - 1) / kRows;
  const int expert = blockIdx.x / row_groups;
  const int row0 = (blockIdx.x % row_groups) * kRows;
  const int assigned = counts[expert];
  if (assigned == 0) return;
  const int blocks_per_row = cols / kElements;
  const std::int64_t expert_base =
      static_cast<std::int64_t>(expert) * rows * blocks_per_row;
  const Block* gate_rows = gate_weights + expert_base +
                           static_cast<std::int64_t>(row0) * blocks_per_row;
  const Block* up_rows = up_weights + expert_base +
                         static_cast<std::int64_t>(row0) * blocks_per_row;
  const int per_thread = cols / blockDim.x;
  __shared__ float shared[kMoeTokenTile * (kThreads / 32)];
  __shared__ float sums[kMoeTokenTile];
  __shared__ float gate_sums[kMoeTokenTile];

  for (int tile_start = 0; tile_start < assigned; tile_start += kMoeTokenTile) {
    const int tile = min(kMoeTokenTile, assigned - tile_start);
    int tokens[kMoeTokenTile];
#pragma unroll
    for (int t = 0; t < kMoeTokenTile; ++t)
      tokens[t] = t < tile ? assignments[offsets[expert] + tile_start + t] / top_k : 0;
    float gate_acc[kRows][kMoeTokenTile] = {};
    float up_acc[kRows][kMoeTokenTile] = {};
    for (int j = 0; j < per_thread; ++j) {
      const int element = threadIdx.x + j * blockDim.x;
      float values[kMoeTokenTile];
#pragma unroll
      for (int t = 0; t < kMoeTokenTile; ++t)
        values[t] = t < tile ? x[static_cast<std::int64_t>(tokens[t]) * cols + element] : 0.0f;
      for (int r = 0; r < kRows; ++r) {
        if (row0 + r >= rows) continue;
        const std::int64_t offset =
            static_cast<std::int64_t>(r) * blocks_per_row + element / kElements;
        const float gate_weight = block_element(gate_rows[offset], element % kElements);
        const float up_weight = block_element(up_rows[offset], element % kElements);
#pragma unroll
        for (int t = 0; t < kMoeTokenTile; ++t) {
          gate_acc[r][t] += gate_weight * values[t];
          up_acc[r][t] += up_weight * values[t];
        }
      }
    }
    for (int r = 0; r < kRows; ++r) {
      moe_reduce_tile(gate_acc[r], shared, gate_sums);
      if (threadIdx.x < kMoeTokenTile)
        sums[threadIdx.x] = gate_sums[threadIdx.x];
      __syncthreads();
      moe_reduce_tile(up_acc[r], shared, sums);
      if (threadIdx.x < tile && row0 + r < rows) {
        const int position = offsets[expert] + tile_start + threadIdx.x;
        const float gate = gate_sums[threadIdx.x];
        out[static_cast<std::int64_t>(position) * rows + row0 + r] =
            (gate / (1.0f + expf(-gate))) * sums[threadIdx.x];
      }
      __syncthreads();
    }
  }
}

// One (expert, row) of the down stack: the activation rows are stored in
// sorted-expert order, the result goes back to the assignment's own row. As in
// the gate/up kernel, a block serves kRows output rows and shares each
// activation load across them, with each row's accumulation and reduction
// order unchanged.
template <typename Block, int kRows>
__global__ void moe_expert_down_kernel(const Block* weights, const float* act,
                                       const int* counts, const int* offsets,
                                       const int* assignments, float* out,
                                       int rows, int cols) {
  constexpr int kElements = static_cast<int>(BlockTraits<Block>::kElements);
  const int row_groups = (rows + kRows - 1) / kRows;
  const int expert = blockIdx.x / row_groups;
  const int row0 = (blockIdx.x % row_groups) * kRows;
  const int assigned = counts[expert];
  if (assigned == 0) return;
  const int blocks_per_row = cols / kElements;
  const Block* weight_rows = weights +
                             (static_cast<std::int64_t>(expert) * rows + row0) *
                                 blocks_per_row;
  const int per_thread = cols / blockDim.x;
  __shared__ float shared[kMoeTokenTile * (kThreads / 32)];
  __shared__ float sums[kMoeTokenTile];

  for (int tile_start = 0; tile_start < assigned; tile_start += kMoeTokenTile) {
    const int tile = min(kMoeTokenTile, assigned - tile_start);
    int positions[kMoeTokenTile];
#pragma unroll
    for (int t = 0; t < kMoeTokenTile; ++t)
      positions[t] = t < tile ? offsets[expert] + tile_start + t : 0;
    float accumulators[kRows][kMoeTokenTile] = {};
    for (int j = 0; j < per_thread; ++j) {
      const int element = threadIdx.x + j * blockDim.x;
      float values[kMoeTokenTile];
#pragma unroll
      for (int t = 0; t < kMoeTokenTile; ++t)
        values[t] = t < tile ? act[static_cast<std::int64_t>(positions[t]) * cols + element] : 0.0f;
      for (int r = 0; r < kRows; ++r) {
        if (row0 + r >= rows) continue;
        const float weight = block_element(
            weight_rows[static_cast<std::int64_t>(r) * blocks_per_row + element / kElements],
            element % kElements);
#pragma unroll
        for (int t = 0; t < kMoeTokenTile; ++t) accumulators[r][t] += weight * values[t];
      }
    }
    for (int r = 0; r < kRows; ++r) {
      moe_reduce_tile(accumulators[r], shared, sums);
      if (threadIdx.x < tile && row0 + r < rows) {
        out[static_cast<std::int64_t>(assignments[positions[threadIdx.x]]) * rows + row0 + r] =
            sums[threadIdx.x];
      }
      __syncthreads();
    }
  }
}

__global__ void broadcast_kernel(float* out, const float* value, int n, int copies) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= n * copies) return;
  out[index] = value[index % n];
}

__global__ void silu_scale_kernel(float* out, const float* in, float scale, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float x = in[i] * scale;
  out[i] = x / (1.0f + expf(-x));
}

__global__ void add_kernel(float* x, const float* y, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] += y[i];
}

__global__ void mul_kernel(float* x, const float* y, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] *= y[i];
}

__global__ void split_q_gate_kernel(const float* source, float* q, float* gate,
                                    int heads, int dim) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= heads * dim) return;
  const int head = index / dim;
  const int d = index % dim;
  q[index] = source[head * 2 * dim + d];
  gate[index] = source[head * 2 * dim + dim + d];
}

__global__ void gate_attention_kernel(float* out, const float* gate, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] *= 1.0f / (1.0f + expf(-gate[i]));
}

__global__ void rope_partial_kernel(float* data, int heads, int head_dim,
                                    int rotary_dims, int position, float theta) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int pairs_per_head = rotary_dims / 2;
  if (index >= heads * pairs_per_head) return;
  const int head = index / pairs_per_head;
  const int pair = index % pairs_per_head;
  const float frequency = powf(theta, -2.0f * static_cast<float>(pair) /
                                        static_cast<float>(rotary_dims));
  const float angle = static_cast<float>(position) * frequency;
  const float cosine = cosf(angle);
  const float sine = sinf(angle);
  float* base = data + static_cast<std::int64_t>(head) * head_dim;
  const float x0 = base[pair];
  const float x1 = base[pair + pairs_per_head];
  base[pair] = x0 * cosine - x1 * sine;
  base[pair + pairs_per_head] = x0 * sine + x1 * cosine;
}

// Quantizes one token's k, v and indexer key into its KV row. One thread per
// 32-element block.
template <typename Codec>
__global__ void kv_append_kernel(std::uint8_t* block, int token_in_block,
                                 const float* k, const float* v,
                                 const float* indexer_k, KvRowLayout rows) {
  std::uint8_t* row =
      block + static_cast<std::int64_t>(token_in_block) * rows.row_bytes();
  for (std::uint32_t index = threadIdx.x; index < rows.blocks(); index += blockDim.x) {
    Codec::store(row + static_cast<std::size_t>(index) * kv_block_bytes(rows.dtype),
                 kv_block_source(rows, index, k, v, indexer_k));
  }
}

__global__ void l2norm_heads_kernel(float* data, int heads, int dim, float epsilon) {
  const int head = blockIdx.x;
  float* x = data + static_cast<std::int64_t>(head) * dim;
  __shared__ float reduction[kThreads];
  float sum = 0.0f;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) sum += x[i] * x[i];
  reduction[threadIdx.x] = sum;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride) reduction[threadIdx.x] += reduction[threadIdx.x + stride];
    __syncthreads();
  }
  const float scale = rsqrtf(reduction[0] + epsilon);
  for (int i = threadIdx.x; i < dim; i += blockDim.x) x[i] *= scale;
}

// Causal depthwise convolution with a per-channel history of (kernel - 1).
__global__ void gdn_conv_kernel(float* out, const float* input, float* state,
                                const float* weights, int channels, int kernel) {
  const int channel = blockIdx.x * blockDim.x + threadIdx.x;
  if (channel >= channels) return;
  float* history = state + static_cast<std::int64_t>(channel) * (kernel - 1);
  float acc = 0.0f;
  for (int j = 0; j < kernel - 1; ++j)
    acc += weights[channel * kernel + j] * history[j];
  acc += weights[channel * kernel + (kernel - 1)] * input[channel];
  for (int j = 0; j + 1 < kernel - 1; ++j) history[j] = history[j + 1];
  if (kernel > 1) history[kernel - 2] = input[channel];
  out[channel] = acc;
}

__global__ void gdn_gates_kernel(const float* a, const float* dt,
                                 const float* beta_alpha, float* gate, float* beta,
                                 int heads) {
  const int head = blockIdx.x * blockDim.x + threadIdx.x;
  if (head >= heads) return;
  beta[head] = 1.0f / (1.0f + expf(-beta_alpha[head]));
  const float alpha = beta_alpha[heads + head];
  gate[head] = a[head] * log1pf(expf(alpha + dt[head]));
}

// One value head: S <- decay*S + beta*outer(k, v - decay*S^T k), out = S^T q.
__global__ void gdn_delta_kernel(const float* q, const float* k, const float* v,
                                const float* gate, const float* beta, float* state,
                                float* out, int key_heads, int value_heads,
                                int dk, int dv) {
  const int head = blockIdx.x;
  // ggml's gated delta op pairs value head h with q/k head h % H_k (see
  // ggml_compute_forward_gated_delta_net: iq1 = iv1 % neq1), not the
  // contiguous h / group grouping.
  const int key_head = head % key_heads;
  float* matrix = state + static_cast<std::int64_t>(head) * dk * dv;
  const float* kh = k + static_cast<std::int64_t>(key_head) * dk;
  const float* qh = q + static_cast<std::int64_t>(key_head) * dk;
  const float* vh = v + static_cast<std::int64_t>(head) * dv;
  const float decay = expf(gate[head]);
  const float b = beta[head];

  __shared__ float delta[kMaxGdnHeadDim];
  __shared__ float key[kMaxGdnHeadDim];
  for (int i = threadIdx.x; i < dk; i += blockDim.x) key[i] = kh[i];
  __syncthreads();

  for (int j = threadIdx.x; j < dv; j += blockDim.x) {
    float prediction = 0.0f;
    for (int i = 0; i < dk; ++i) {
      matrix[i * dv + j] *= decay;
      prediction += key[i] * matrix[i * dv + j];
    }
    delta[j] = (vh[j] - prediction) * b;
  }
  __syncthreads();

  for (int index = threadIdx.x; index < dk * dv; index += blockDim.x) {
    const int i = index / dv;
    const int j = index % dv;
    matrix[index] += key[i] * delta[j];
  }
  __syncthreads();

  const float output_scale = rsqrtf(static_cast<float>(dv));
  for (int j = threadIdx.x; j < dv; j += blockDim.x) {
    float sum = 0.0f;
    for (int i = 0; i < dk; ++i) sum += qh[i] * matrix[i * dv + j];
    out[head * dv + j] = sum * output_scale;
  }
}

// Gated RMS norm: rms over one value head, gamma per head dim, sigmoid z gate.
__global__ void gdn_norm_gate_kernel(float* data, const float* z, const float* weight,
                                     int dim, float epsilon) {
  const int head = blockIdx.x;
  float* x = data + static_cast<std::int64_t>(head) * dim;
  const float* zh = z + static_cast<std::int64_t>(head) * dim;
  __shared__ float reduction[kThreads];
  float sum = 0.0f;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) sum += x[i] * x[i];
  reduction[threadIdx.x] = sum;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride) reduction[threadIdx.x] += reduction[threadIdx.x + stride];
    __syncthreads();
  }
  const float scale = rsqrtf(reduction[0] / static_cast<float>(dim) + epsilon);
  for (int i = threadIdx.x; i < dim; i += blockDim.x)
    x[i] = x[i] * scale * weight[i] * (1.0f / (1.0f + expf(-zh[i])));
}

// Per-stream signed-sqrt gate of the PLE key/query dot products, applied to
// the broadcast value.
__global__ void ple_gate_kernel(float* gated, const float* key, const float* query,
                                const float* value, int n, int hc) {
  __shared__ float reduction[kThreads];
  __shared__ float gates[8];
  for (int stream = 0; stream < hc; ++stream) {
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
      sum += key[stream * n + i] * query[stream * n + i];
    reduction[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
      if (threadIdx.x < stride) reduction[threadIdx.x] += reduction[threadIdx.x + stride];
      __syncthreads();
    }
    if (threadIdx.x == 0) {
      const float scaled = reduction[0] / sqrtf(static_cast<float>(n));
      const float magnitude = sqrtf(fmaxf(fabsf(scaled), 1e-6f));
      gates[stream] = 1.0f / (1.0f + expf(-copysignf(magnitude, scaled)));
    }
    __syncthreads();
  }
  for (int index = blockIdx.x * blockDim.x + threadIdx.x; index < n * hc;
       index += blockDim.x * gridDim.x) {
    const int stream = index / n;
    gated[index] = value[index % n] * gates[stream];
  }
}

// Dilated causal convolution of the PLE stream over a per-sequence device
// history. Each thread owns one channel, so the history shift needs no
// cross-thread coordination.
__global__ void ple_conv_kernel(float* out, const float* input, float* history,
                                const BlockBF16* weights, int channels, int taps,
                                int ngram) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= channels) return;
  const int history_len = (taps - 1) * ngram;
  float acc = 0.0f;
  for (int tap = 0; tap < taps; ++tap) {
    const float weight = block_element(weights[c * taps + tap], 0);
    const int step = (taps - 1 - tap) * ngram;
    const float value = step == 0 ? input[c] : history[(history_len - step) * channels + c];
    acc += weight * value;
  }
  for (int j = 0; j + 1 < history_len; ++j)
    history[j * channels + c] = history[(j + 1) * channels + c];
  if (history_len > 0) history[(history_len - 1) * channels + c] = input[c];
  out[c] = acc;
}

// Same routing, one block per token: every thread scans its experts, the
// block reduces (max, then lowest index on ties) and the winners are masked
// out of the shared copy between slots.
__global__ void moe_router_batch_kernel(const float* logits, int n_experts, int top_k,
                                        std::uint32_t* ids, float* scales) {
  const int t = blockIdx.x;
  const float* row = logits + static_cast<std::int64_t>(t) * n_experts;
  extern __shared__ float scratch[];
  __shared__ float reduction[kThreads];
  __shared__ float values[kThreads];
  __shared__ int indices[kThreads];
  __shared__ float peak_shared;

  float local = -CUDART_INF_F;
  for (int e = threadIdx.x; e < n_experts; e += blockDim.x) {
    scratch[e] = row[e];
    local = fmaxf(local, row[e]);
  }
  reduction[threadIdx.x] = local;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride) reduction[threadIdx.x] = fmaxf(reduction[threadIdx.x], reduction[threadIdx.x + stride]);
    __syncthreads();
  }
  const float peak = reduction[0];
  __syncthreads();

  float total = 0.0f;
  for (int e = threadIdx.x; e < n_experts; e += blockDim.x) total += expf(row[e] - peak);
  reduction[threadIdx.x] = total;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride) reduction[threadIdx.x] += reduction[threadIdx.x + stride];
    __syncthreads();
  }
  const float normalizer = reduction[0];

  for (int slot = 0; slot < top_k; ++slot) {
    float best_value = -CUDART_INF_F;
    int best_index = n_experts;
    for (int e = threadIdx.x; e < n_experts; e += blockDim.x) {
      if (scratch[e] > best_value) {
        best_value = scratch[e];
        best_index = e;
      }
    }
    values[threadIdx.x] = best_value;
    indices[threadIdx.x] = best_index;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
      if (threadIdx.x < stride) {
        const float other_value = values[threadIdx.x + stride];
        const int other_index = indices[threadIdx.x + stride];
        if (other_value > values[threadIdx.x] ||
            (other_value == values[threadIdx.x] && other_index < indices[threadIdx.x])) {
          values[threadIdx.x] = other_value;
          indices[threadIdx.x] = other_index;
        }
      }
      __syncthreads();
    }
    const int best = indices[0];
    if (threadIdx.x == 0) {
      ids[t * top_k + slot] = static_cast<std::uint32_t>(best);
      scales[t * top_k + slot] = expf(values[0] - peak) / normalizer;
    }
    __syncthreads();
    if (threadIdx.x == 0) scratch[best] = -CUDART_INF_F;
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    float selected = 0.0f;
    for (int slot = 0; slot < top_k; ++slot) selected += scales[t * top_k + slot];
    for (int slot = 0; slot < top_k; ++slot) scales[t * top_k + slot] /= selected;
  }
}

// One quantized weight row dotted with x, reduced across the block. Same
// arithmetic order as the GEMV kernel in quant_gemv.cu (each thread keeps a
// fixed offset inside a block, so the header decode is loop-invariant); the
// scratch lives in the caller so several rows can run back to back in one block.
template <typename Block>
__device__ float row_dot(const Block* row_weights, const float* x, int cols,
                         float* scratch) {
  constexpr int kElements = static_cast<int>(BlockTraits<Block>::kElements);
  const int blocks_per_row = cols / kElements;
  float sum = 0.0f;
  if constexpr (kThreads >= kElements) {
    constexpr int kBlockStep = kThreads / kElements;
    const int within = threadIdx.x % kElements;
    for (int block = threadIdx.x / kElements; block < blocks_per_row;
         block += kBlockStep)
      sum += x[block * kElements + within] * block_element(row_weights[block], within);
  } else {
    for (int element = threadIdx.x; element < cols; element += blockDim.x)
      sum += x[element] * block_element(row_weights[element / kElements], element % kElements);
  }
  scratch[threadIdx.x] = sum;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride) scratch[threadIdx.x] += scratch[threadIdx.x + stride];
    __syncthreads();
  }
  const float result = scratch[0];
  __syncthreads();
  return result;
}

// One expert row of a stacked matrix, one block per (slot, row). With
// multiply_silu the result multiplies the silu of the value already in the
// output slot (the gate activation written by the previous launch).
template <typename Block>
__global__ void moe_row_kernel(const Block* weights, const float* x,
                               const std::uint32_t* ids, float* act, int rows,
                               int cols, bool multiply_silu) {
  __shared__ float scratch[kThreads];
  const int slot = blockIdx.x / rows;
  const int row = blockIdx.x % rows;
  const int blocks_per_row = cols / static_cast<int>(BlockTraits<Block>::kElements);
  const std::int64_t expert_base =
      (ids != nullptr ? static_cast<std::int64_t>(ids[slot]) : 0) * rows * blocks_per_row;
  const float value = row_dot(weights + expert_base +
                                  static_cast<std::int64_t>(row) * blocks_per_row,
                              x, cols, scratch);
  if (threadIdx.x == 0) {
    float* target = act + static_cast<std::int64_t>(slot) * rows + row;
    if (!multiply_silu) {
      *target = value;
      return;
    }
    const float gate = *target;
    *target = (gate / (1.0f + expf(-gate))) * value;
  }
}

// Fused gate+up row: both dots run in the same block, so the gate activation
// never round-trips through global memory and the pair costs one launch. The
// arithmetic per dot is identical to two moe_row_kernel launches, so the
// activation is bit-identical to the split gate-then-silu(up) path.
template <typename Block>
__global__ void moe_row_pair_kernel(const Block* gate_weights,
                                    const Block* up_weights, const float* x,
                                    const std::uint32_t* ids, float* act, int rows,
                                    int cols) {
  __shared__ float scratch[kThreads];
  const int slot = blockIdx.x / rows;
  const int row = blockIdx.x % rows;
  const int blocks_per_row = cols / static_cast<int>(BlockTraits<Block>::kElements);
  const std::int64_t expert_base =
      (ids != nullptr ? static_cast<std::int64_t>(ids[slot]) : 0) * rows * blocks_per_row;
  const std::int64_t row_offset =
      expert_base + static_cast<std::int64_t>(row) * blocks_per_row;
  const float gate = row_dot(gate_weights + row_offset, x, cols, scratch);
  const float value = row_dot(up_weights + row_offset, x, cols, scratch);
  if (threadIdx.x == 0)
    act[static_cast<std::int64_t>(slot) * rows + row] =
        (gate / (1.0f + expf(-gate))) * value;
}

// Down projection of every routed expert into per-slot buffers; the caller
// reduces them in slot order. Same conventions as moe_row_kernel.
template <typename Block>
__global__ void moe_down_kernel(const Block* weights, const float* act,
                                const std::uint32_t* ids, float* out,
                                int rows, int cols) {
  __shared__ float scratch[kThreads];
  const int slot = blockIdx.x / rows;
  const int row = blockIdx.x % rows;
  const int blocks_per_row = cols / static_cast<int>(BlockTraits<Block>::kElements);
  const std::int64_t expert_base =
      (ids != nullptr ? static_cast<std::int64_t>(ids[slot]) : 0) * rows * blocks_per_row;
  const Block* weight_row =
      weights + expert_base + static_cast<std::int64_t>(row) * blocks_per_row;
  const float value = row_dot(weight_row, act + static_cast<std::int64_t>(slot) * cols,
                              cols, scratch);
  if (threadIdx.x == 0) out[static_cast<std::int64_t>(slot) * rows + row] = value;
}

// Combines the routed expert outputs (fixed slot order, deterministic) and the
// gated shared expert into the MoE output.
__global__ void moe_reduce_kernel(float* out, const float* down, const float* scales,
                                  const float* shared_out, const float* shared_scale,
                                  int hidden, int top_k) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= hidden) return;
  float acc = 0.0f;
  for (int slot = 0; slot < top_k; ++slot)
    acc += scales[slot] * down[static_cast<std::int64_t>(slot) * hidden + i];
  const float gate = 1.0f / (1.0f + expf(-shared_scale[0]));
  out[i] = acc + shared_out[i] * gate;
}

template <typename Block>
void launch_row(const std::uint8_t* weights, const float* x, const std::uint32_t* ids,
                float* act, int rows, int cols, int slots, bool multiply_silu,
                cudaStream_t stream) {
  moe_row_kernel<Block><<<slots * rows, kThreads, 0, stream>>>(
      reinterpret_cast<const Block*>(weights), x, ids, act, rows, cols, multiply_silu);
}

template <typename Block>
void launch_row_pair(const std::uint8_t* gate, const std::uint8_t* up, const float* x,
                     const std::uint32_t* ids, float* act, int rows, int cols,
                     int slots, cudaStream_t stream) {
  moe_row_pair_kernel<Block><<<slots * rows, kThreads, 0, stream>>>(
      reinterpret_cast<const Block*>(gate), reinterpret_cast<const Block*>(up), x, ids,
      act, rows, cols);
}

void launch_row_pair_dispatch(GgufType type, const std::uint8_t* gate,
                              const std::uint8_t* up, const float* x,
                              const std::uint32_t* ids, float* act, int rows, int cols,
                              int slots, cudaStream_t stream) {
  switch (type) {
    case GgufType::Q4_0: launch_row_pair<BlockQ4_0>(gate, up, x, ids, act, rows, cols, slots, stream); return;
    case GgufType::Q4_1: launch_row_pair<BlockQ4_1>(gate, up, x, ids, act, rows, cols, slots, stream); return;
    case GgufType::Q5_0: launch_row_pair<BlockQ5_0>(gate, up, x, ids, act, rows, cols, slots, stream); return;
    case GgufType::Q5_1: launch_row_pair<BlockQ5_1>(gate, up, x, ids, act, rows, cols, slots, stream); return;
    case GgufType::Q8_0: launch_row_pair<BlockQ8_0>(gate, up, x, ids, act, rows, cols, slots, stream); return;
    case GgufType::IQ4_NL: launch_row_pair<BlockIQ4Nl>(gate, up, x, ids, act, rows, cols, slots, stream); return;
    case GgufType::Q4_K: launch_row_pair<BlockQ4K>(gate, up, x, ids, act, rows, cols, slots, stream); return;
    case GgufType::Q5_K: launch_row_pair<BlockQ5K>(gate, up, x, ids, act, rows, cols, slots, stream); return;
    case GgufType::Q6_K: launch_row_pair<BlockQ6K>(gate, up, x, ids, act, rows, cols, slots, stream); return;
    case GgufType::IQ2_XXS: launch_row_pair<BlockIQ2Xxs>(gate, up, x, ids, act, rows, cols, slots, stream); return;
    case GgufType::IQ2_XS: launch_row_pair<BlockIQ2Xs>(gate, up, x, ids, act, rows, cols, slots, stream); return;
    case GgufType::IQ2_S: launch_row_pair<BlockIQ2S>(gate, up, x, ids, act, rows, cols, slots, stream); return;
    case GgufType::IQ3_S: launch_row_pair<BlockIQ3S>(gate, up, x, ids, act, rows, cols, slots, stream); return;
    case GgufType::IQ4_XS: launch_row_pair<BlockIQ4Xs>(gate, up, x, ids, act, rows, cols, slots, stream); return;
    case GgufType::BF16: launch_row_pair<BlockBF16>(gate, up, x, ids, act, rows, cols, slots, stream); return;
    case GgufType::F32: launch_row_pair<BlockF32>(gate, up, x, ids, act, rows, cols, slots, stream); return;
    default:
      throw std::invalid_argument("cuda backend: unsupported MoE gate/up type " +
                                  std::string(to_string(type)));
  }
}

template <typename Block>
void launch_down(const std::uint8_t* down, const float* act, const std::uint32_t* ids,
                 float* out, int ff, int hidden, int slots, cudaStream_t stream) {
  moe_down_kernel<Block><<<slots * hidden, kThreads, 0, stream>>>(
      reinterpret_cast<const Block*>(down), act, ids, out, hidden, ff);
}

template <typename Block>
void launch_expert_rows_typed(const std::uint8_t* weights, const float* x,
                              const int* counts, const int* offsets,
                              const int* assignments, float* out, int experts,
                              int rows, int cols, int top_k, bool multiply_silu,
                              cudaStream_t stream) {
  moe_expert_rows_kernel<Block, kMoeRowTile>
      <<<experts * ((rows + kMoeRowTile - 1) / kMoeRowTile), kThreads, 0, stream>>>(
      reinterpret_cast<const Block*>(weights), x, counts, offsets, assignments, out,
      rows, cols, top_k, multiply_silu);
}

void launch_expert_rows(GgufType type, const std::uint8_t* weights, const float* x,
                        const int* counts, const int* offsets, const int* assignments,
                        float* out, int experts, int rows, int cols, int top_k,
                        bool multiply_silu, cudaStream_t stream) {
  switch (type) {
    case GgufType::Q4_0: launch_expert_rows_typed<BlockQ4_0>(weights, x, counts, offsets, assignments, out, experts, rows, cols, top_k, multiply_silu, stream); return;
    case GgufType::Q4_1: launch_expert_rows_typed<BlockQ4_1>(weights, x, counts, offsets, assignments, out, experts, rows, cols, top_k, multiply_silu, stream); return;
    case GgufType::Q5_0: launch_expert_rows_typed<BlockQ5_0>(weights, x, counts, offsets, assignments, out, experts, rows, cols, top_k, multiply_silu, stream); return;
    case GgufType::Q5_1: launch_expert_rows_typed<BlockQ5_1>(weights, x, counts, offsets, assignments, out, experts, rows, cols, top_k, multiply_silu, stream); return;
    case GgufType::Q8_0: launch_expert_rows_typed<BlockQ8_0>(weights, x, counts, offsets, assignments, out, experts, rows, cols, top_k, multiply_silu, stream); return;
    case GgufType::IQ4_NL: launch_expert_rows_typed<BlockIQ4Nl>(weights, x, counts, offsets, assignments, out, experts, rows, cols, top_k, multiply_silu, stream); return;
    case GgufType::Q4_K: launch_expert_rows_typed<BlockQ4K>(weights, x, counts, offsets, assignments, out, experts, rows, cols, top_k, multiply_silu, stream); return;
    case GgufType::Q5_K: launch_expert_rows_typed<BlockQ5K>(weights, x, counts, offsets, assignments, out, experts, rows, cols, top_k, multiply_silu, stream); return;
    case GgufType::Q6_K: launch_expert_rows_typed<BlockQ6K>(weights, x, counts, offsets, assignments, out, experts, rows, cols, top_k, multiply_silu, stream); return;
    case GgufType::IQ2_XXS: launch_expert_rows_typed<BlockIQ2Xxs>(weights, x, counts, offsets, assignments, out, experts, rows, cols, top_k, multiply_silu, stream); return;
    case GgufType::IQ2_XS: launch_expert_rows_typed<BlockIQ2Xs>(weights, x, counts, offsets, assignments, out, experts, rows, cols, top_k, multiply_silu, stream); return;
    case GgufType::IQ2_S: launch_expert_rows_typed<BlockIQ2S>(weights, x, counts, offsets, assignments, out, experts, rows, cols, top_k, multiply_silu, stream); return;
    case GgufType::IQ3_S: launch_expert_rows_typed<BlockIQ3S>(weights, x, counts, offsets, assignments, out, experts, rows, cols, top_k, multiply_silu, stream); return;
    case GgufType::IQ4_XS: launch_expert_rows_typed<BlockIQ4Xs>(weights, x, counts, offsets, assignments, out, experts, rows, cols, top_k, multiply_silu, stream); return;
    case GgufType::BF16: launch_expert_rows_typed<BlockBF16>(weights, x, counts, offsets, assignments, out, experts, rows, cols, top_k, multiply_silu, stream); return;
    case GgufType::F32: launch_expert_rows_typed<BlockF32>(weights, x, counts, offsets, assignments, out, experts, rows, cols, top_k, multiply_silu, stream); return;
    default:
      throw std::invalid_argument("cuda backend: unsupported MoE expert type " +
                                  std::string(to_string(type)));
  }
}

template <typename Block>
void launch_expert_rows_pair_typed(const std::uint8_t* gate, const std::uint8_t* up,
                                   const float* x, const int* counts,
                                   const int* offsets, const int* assignments,
                                   float* out, int experts, int rows, int cols,
                                   int top_k, cudaStream_t stream) {
  moe_expert_rows_pair_kernel<Block, kMoeRowTile>
      <<<experts * ((rows + kMoeRowTile - 1) / kMoeRowTile), kThreads, 0, stream>>>(
      reinterpret_cast<const Block*>(gate), reinterpret_cast<const Block*>(up), x,
      counts, offsets, assignments, out, rows, cols, top_k);
}

void launch_expert_rows_pair(GgufType type, const std::uint8_t* gate,
                             const std::uint8_t* up, const float* x,
                             const int* counts, const int* offsets,
                             const int* assignments, float* out, int experts,
                             int rows, int cols, int top_k, cudaStream_t stream) {
  switch (type) {
    case GgufType::Q4_0: launch_expert_rows_pair_typed<BlockQ4_0>(gate, up, x, counts, offsets, assignments, out, experts, rows, cols, top_k, stream); return;
    case GgufType::Q4_1: launch_expert_rows_pair_typed<BlockQ4_1>(gate, up, x, counts, offsets, assignments, out, experts, rows, cols, top_k, stream); return;
    case GgufType::Q5_0: launch_expert_rows_pair_typed<BlockQ5_0>(gate, up, x, counts, offsets, assignments, out, experts, rows, cols, top_k, stream); return;
    case GgufType::Q5_1: launch_expert_rows_pair_typed<BlockQ5_1>(gate, up, x, counts, offsets, assignments, out, experts, rows, cols, top_k, stream); return;
    case GgufType::Q8_0: launch_expert_rows_pair_typed<BlockQ8_0>(gate, up, x, counts, offsets, assignments, out, experts, rows, cols, top_k, stream); return;
    case GgufType::IQ4_NL: launch_expert_rows_pair_typed<BlockIQ4Nl>(gate, up, x, counts, offsets, assignments, out, experts, rows, cols, top_k, stream); return;
    case GgufType::Q4_K: launch_expert_rows_pair_typed<BlockQ4K>(gate, up, x, counts, offsets, assignments, out, experts, rows, cols, top_k, stream); return;
    case GgufType::Q5_K: launch_expert_rows_pair_typed<BlockQ5K>(gate, up, x, counts, offsets, assignments, out, experts, rows, cols, top_k, stream); return;
    case GgufType::Q6_K: launch_expert_rows_pair_typed<BlockQ6K>(gate, up, x, counts, offsets, assignments, out, experts, rows, cols, top_k, stream); return;
    case GgufType::IQ2_XXS: launch_expert_rows_pair_typed<BlockIQ2Xxs>(gate, up, x, counts, offsets, assignments, out, experts, rows, cols, top_k, stream); return;
    case GgufType::IQ2_XS: launch_expert_rows_pair_typed<BlockIQ2Xs>(gate, up, x, counts, offsets, assignments, out, experts, rows, cols, top_k, stream); return;
    case GgufType::IQ2_S: launch_expert_rows_pair_typed<BlockIQ2S>(gate, up, x, counts, offsets, assignments, out, experts, rows, cols, top_k, stream); return;
    case GgufType::IQ3_S: launch_expert_rows_pair_typed<BlockIQ3S>(gate, up, x, counts, offsets, assignments, out, experts, rows, cols, top_k, stream); return;
    case GgufType::IQ4_XS: launch_expert_rows_pair_typed<BlockIQ4Xs>(gate, up, x, counts, offsets, assignments, out, experts, rows, cols, top_k, stream); return;
    case GgufType::BF16: launch_expert_rows_pair_typed<BlockBF16>(gate, up, x, counts, offsets, assignments, out, experts, rows, cols, top_k, stream); return;
    case GgufType::F32: launch_expert_rows_pair_typed<BlockF32>(gate, up, x, counts, offsets, assignments, out, experts, rows, cols, top_k, stream); return;
    default:
      throw std::invalid_argument("cuda backend: unsupported MoE expert type " +
                                  std::string(to_string(type)));
  }
}

template <typename Block>
void launch_expert_down_typed(const std::uint8_t* weights, const float* act,
                              const int* counts, const int* offsets,
                              const int* assignments, float* out, int experts,
                              int rows, int cols, cudaStream_t stream) {
  moe_expert_down_kernel<Block, kMoeRowTile>
      <<<experts * ((rows + kMoeRowTile - 1) / kMoeRowTile), kThreads, 0, stream>>>(
      reinterpret_cast<const Block*>(weights), act, counts, offsets, assignments, out,
      rows, cols);
}

void launch_expert_down(GgufType type, const std::uint8_t* weights, const float* act,
                        const int* counts, const int* offsets, const int* assignments,
                        float* out, int experts, int rows, int cols,
                        cudaStream_t stream) {
  switch (type) {
    case GgufType::Q4_0: launch_expert_down_typed<BlockQ4_0>(weights, act, counts, offsets, assignments, out, experts, rows, cols, stream); return;
    case GgufType::Q4_1: launch_expert_down_typed<BlockQ4_1>(weights, act, counts, offsets, assignments, out, experts, rows, cols, stream); return;
    case GgufType::Q5_0: launch_expert_down_typed<BlockQ5_0>(weights, act, counts, offsets, assignments, out, experts, rows, cols, stream); return;
    case GgufType::Q5_1: launch_expert_down_typed<BlockQ5_1>(weights, act, counts, offsets, assignments, out, experts, rows, cols, stream); return;
    case GgufType::Q8_0: launch_expert_down_typed<BlockQ8_0>(weights, act, counts, offsets, assignments, out, experts, rows, cols, stream); return;
    case GgufType::IQ4_NL: launch_expert_down_typed<BlockIQ4Nl>(weights, act, counts, offsets, assignments, out, experts, rows, cols, stream); return;
    case GgufType::Q4_K: launch_expert_down_typed<BlockQ4K>(weights, act, counts, offsets, assignments, out, experts, rows, cols, stream); return;
    case GgufType::Q5_K: launch_expert_down_typed<BlockQ5K>(weights, act, counts, offsets, assignments, out, experts, rows, cols, stream); return;
    case GgufType::Q6_K: launch_expert_down_typed<BlockQ6K>(weights, act, counts, offsets, assignments, out, experts, rows, cols, stream); return;
    case GgufType::IQ2_XXS: launch_expert_down_typed<BlockIQ2Xxs>(weights, act, counts, offsets, assignments, out, experts, rows, cols, stream); return;
    case GgufType::IQ2_XS: launch_expert_down_typed<BlockIQ2Xs>(weights, act, counts, offsets, assignments, out, experts, rows, cols, stream); return;
    case GgufType::IQ2_S: launch_expert_down_typed<BlockIQ2S>(weights, act, counts, offsets, assignments, out, experts, rows, cols, stream); return;
    case GgufType::IQ3_S: launch_expert_down_typed<BlockIQ3S>(weights, act, counts, offsets, assignments, out, experts, rows, cols, stream); return;
    case GgufType::IQ4_XS: launch_expert_down_typed<BlockIQ4Xs>(weights, act, counts, offsets, assignments, out, experts, rows, cols, stream); return;
    case GgufType::BF16: launch_expert_down_typed<BlockBF16>(weights, act, counts, offsets, assignments, out, experts, rows, cols, stream); return;
    case GgufType::F32: launch_expert_down_typed<BlockF32>(weights, act, counts, offsets, assignments, out, experts, rows, cols, stream); return;
    default:
      throw std::invalid_argument("cuda backend: unsupported MoE down type " +
                                  std::string(to_string(type)));
  }
}

// Dispatches the routed-expert batch (or one dense expert when ids is null).
// Every matrix is dispatched on its own quant type: Ora mixes types across
// the gate/up/down stacks.
void launch_moe_stack(GgufType gate_type, GgufType up_type, GgufType down_type,
                      const std::uint8_t* gate, const std::uint8_t* up,
                      const std::uint8_t* down, const float* x,
                      const std::uint32_t* ids, float* act, float* down_out,
                      int ff, int hidden, int slots, cudaStream_t stream) {
  // Gate and up share a quant type in the shipped model, so one block can
  // compute both dots and write silu(gate) * up directly; the result is
  // bit-identical to the split launches. Mixed types keep the split path.
  const bool fused = gate_type == up_type;
  if (fused)
    launch_row_pair_dispatch(gate_type, gate, up, x, ids, act, ff, hidden, slots,
                             stream);
  if (!fused) switch (gate_type) {
    case GgufType::Q4_0: launch_row<BlockQ4_0>(gate, x, ids, act, ff, hidden, slots, false, stream); break;
    case GgufType::Q4_1: launch_row<BlockQ4_1>(gate, x, ids, act, ff, hidden, slots, false, stream); break;
    case GgufType::Q5_0: launch_row<BlockQ5_0>(gate, x, ids, act, ff, hidden, slots, false, stream); break;
    case GgufType::Q5_1: launch_row<BlockQ5_1>(gate, x, ids, act, ff, hidden, slots, false, stream); break;
    case GgufType::Q8_0: launch_row<BlockQ8_0>(gate, x, ids, act, ff, hidden, slots, false, stream); break;
    case GgufType::IQ4_NL: launch_row<BlockIQ4Nl>(gate, x, ids, act, ff, hidden, slots, false, stream); break;
    case GgufType::Q4_K: launch_row<BlockQ4K>(gate, x, ids, act, ff, hidden, slots, false, stream); break;
    case GgufType::Q5_K: launch_row<BlockQ5K>(gate, x, ids, act, ff, hidden, slots, false, stream); break;
    case GgufType::Q6_K: launch_row<BlockQ6K>(gate, x, ids, act, ff, hidden, slots, false, stream); break;
    case GgufType::IQ2_XXS: launch_row<BlockIQ2Xxs>(gate, x, ids, act, ff, hidden, slots, false, stream); break;
    case GgufType::IQ2_XS: launch_row<BlockIQ2Xs>(gate, x, ids, act, ff, hidden, slots, false, stream); break;
    case GgufType::IQ2_S: launch_row<BlockIQ2S>(gate, x, ids, act, ff, hidden, slots, false, stream); break;
    case GgufType::IQ3_S: launch_row<BlockIQ3S>(gate, x, ids, act, ff, hidden, slots, false, stream); break;
    case GgufType::IQ4_XS: launch_row<BlockIQ4Xs>(gate, x, ids, act, ff, hidden, slots, false, stream); break;
    case GgufType::BF16: launch_row<BlockBF16>(gate, x, ids, act, ff, hidden, slots, false, stream); break;
    case GgufType::F32: launch_row<BlockF32>(gate, x, ids, act, ff, hidden, slots, false, stream); break;
    default:
      throw std::invalid_argument("cuda backend: unsupported MoE gate type " +
                                  std::string(to_string(gate_type)));
  }
  if (!fused) switch (up_type) {
    case GgufType::Q4_0: launch_row<BlockQ4_0>(up, x, ids, act, ff, hidden, slots, true, stream); break;
    case GgufType::Q4_1: launch_row<BlockQ4_1>(up, x, ids, act, ff, hidden, slots, true, stream); break;
    case GgufType::Q5_0: launch_row<BlockQ5_0>(up, x, ids, act, ff, hidden, slots, true, stream); break;
    case GgufType::Q5_1: launch_row<BlockQ5_1>(up, x, ids, act, ff, hidden, slots, true, stream); break;
    case GgufType::Q8_0: launch_row<BlockQ8_0>(up, x, ids, act, ff, hidden, slots, true, stream); break;
    case GgufType::IQ4_NL: launch_row<BlockIQ4Nl>(up, x, ids, act, ff, hidden, slots, true, stream); break;
    case GgufType::Q4_K: launch_row<BlockQ4K>(up, x, ids, act, ff, hidden, slots, true, stream); break;
    case GgufType::Q5_K: launch_row<BlockQ5K>(up, x, ids, act, ff, hidden, slots, true, stream); break;
    case GgufType::Q6_K: launch_row<BlockQ6K>(up, x, ids, act, ff, hidden, slots, true, stream); break;
    case GgufType::IQ2_XXS: launch_row<BlockIQ2Xxs>(up, x, ids, act, ff, hidden, slots, true, stream); break;
    case GgufType::IQ2_XS: launch_row<BlockIQ2Xs>(up, x, ids, act, ff, hidden, slots, true, stream); break;
    case GgufType::IQ2_S: launch_row<BlockIQ2S>(up, x, ids, act, ff, hidden, slots, true, stream); break;
    case GgufType::IQ3_S: launch_row<BlockIQ3S>(up, x, ids, act, ff, hidden, slots, true, stream); break;
    case GgufType::IQ4_XS: launch_row<BlockIQ4Xs>(up, x, ids, act, ff, hidden, slots, true, stream); break;
    case GgufType::BF16: launch_row<BlockBF16>(up, x, ids, act, ff, hidden, slots, true, stream); break;
    case GgufType::F32: launch_row<BlockF32>(up, x, ids, act, ff, hidden, slots, true, stream); break;
    default:
      throw std::invalid_argument("cuda backend: unsupported MoE up type " +
                                  std::string(to_string(up_type)));
  }
  switch (down_type) {
    case GgufType::Q4_0: launch_down<BlockQ4_0>(down, act, ids, down_out, ff, hidden, slots, stream); return;
    case GgufType::Q4_1: launch_down<BlockQ4_1>(down, act, ids, down_out, ff, hidden, slots, stream); return;
    case GgufType::Q5_0: launch_down<BlockQ5_0>(down, act, ids, down_out, ff, hidden, slots, stream); return;
    case GgufType::Q5_1: launch_down<BlockQ5_1>(down, act, ids, down_out, ff, hidden, slots, stream); return;
    case GgufType::Q8_0: launch_down<BlockQ8_0>(down, act, ids, down_out, ff, hidden, slots, stream); return;
    case GgufType::IQ4_NL: launch_down<BlockIQ4Nl>(down, act, ids, down_out, ff, hidden, slots, stream); return;
    case GgufType::Q4_K: launch_down<BlockQ4K>(down, act, ids, down_out, ff, hidden, slots, stream); return;
    case GgufType::Q5_K: launch_down<BlockQ5K>(down, act, ids, down_out, ff, hidden, slots, stream); return;
    case GgufType::Q6_K: launch_down<BlockQ6K>(down, act, ids, down_out, ff, hidden, slots, stream); return;
    case GgufType::IQ2_XXS: launch_down<BlockIQ2Xxs>(down, act, ids, down_out, ff, hidden, slots, stream); return;
    case GgufType::IQ2_XS: launch_down<BlockIQ2Xs>(down, act, ids, down_out, ff, hidden, slots, stream); return;
    case GgufType::IQ2_S: launch_down<BlockIQ2S>(down, act, ids, down_out, ff, hidden, slots, stream); return;
    case GgufType::IQ3_S: launch_down<BlockIQ3S>(down, act, ids, down_out, ff, hidden, slots, stream); return;
    case GgufType::IQ4_XS: launch_down<BlockIQ4Xs>(down, act, ids, down_out, ff, hidden, slots, stream); return;
    case GgufType::BF16: launch_down<BlockBF16>(down, act, ids, down_out, ff, hidden, slots, stream); return;
    case GgufType::F32: launch_down<BlockF32>(down, act, ids, down_out, ff, hidden, slots, stream); return;
    default:
      throw std::invalid_argument("cuda backend: unsupported MoE down type " +
                                  std::string(to_string(down_type)));
  }
}

template <typename Block>
__global__ void dequantize_row_kernel(const Block* blocks, float* out, int elements) {
  constexpr int kElements = static_cast<int>(BlockTraits<Block>::kElements);
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < elements;
       i += blockDim.x * gridDim.x)
    out[i] = block_element(blocks[i / kElements], i % kElements);
}

void launch_dequantize_row(GgufType type, const std::uint8_t* source, float* out,
                           int elements, cudaStream_t stream) {
  const int blocks = (elements + 255) / 256;
  switch (type) {
    case GgufType::Q4_0:
      dequantize_row_kernel<BlockQ4_0><<<blocks, 256, 0, stream>>>(
          reinterpret_cast<const BlockQ4_0*>(source), out, elements);
      return;
    case GgufType::Q5_0:
      dequantize_row_kernel<BlockQ5_0><<<blocks, 256, 0, stream>>>(
          reinterpret_cast<const BlockQ5_0*>(source), out, elements);
      return;
    case GgufType::Q8_0:
      dequantize_row_kernel<BlockQ8_0><<<blocks, 256, 0, stream>>>(
          reinterpret_cast<const BlockQ8_0*>(source), out, elements);
      return;
    case GgufType::Q4_K:
      dequantize_row_kernel<BlockQ4K><<<blocks, 256, 0, stream>>>(
          reinterpret_cast<const BlockQ4K*>(source), out, elements);
      return;
    case GgufType::Q5_K:
      dequantize_row_kernel<BlockQ5K><<<blocks, 256, 0, stream>>>(
          reinterpret_cast<const BlockQ5K*>(source), out, elements);
      return;
    case GgufType::Q6_K:
      dequantize_row_kernel<BlockQ6K><<<blocks, 256, 0, stream>>>(
          reinterpret_cast<const BlockQ6K*>(source), out, elements);
      return;
    case GgufType::IQ4_NL:
      dequantize_row_kernel<BlockIQ4Nl><<<blocks, 256, 0, stream>>>(
          reinterpret_cast<const BlockIQ4Nl*>(source), out, elements);
      return;
    case GgufType::IQ4_XS:
      dequantize_row_kernel<BlockIQ4Xs><<<blocks, 256, 0, stream>>>(
          reinterpret_cast<const BlockIQ4Xs*>(source), out, elements);
      return;
    case GgufType::BF16:
      dequantize_row_kernel<BlockBF16><<<blocks, 256, 0, stream>>>(
          reinterpret_cast<const BlockBF16*>(source), out, elements);
      return;
    case GgufType::IQ2_XXS:
      dequantize_row_kernel<BlockIQ2Xxs><<<blocks, 256, 0, stream>>>(
          reinterpret_cast<const BlockIQ2Xxs*>(source), out, elements);
      return;
    case GgufType::IQ2_XS:
      dequantize_row_kernel<BlockIQ2Xs><<<blocks, 256, 0, stream>>>(
          reinterpret_cast<const BlockIQ2Xs*>(source), out, elements);
      return;
    case GgufType::IQ2_S:
      dequantize_row_kernel<BlockIQ2S><<<blocks, 256, 0, stream>>>(
          reinterpret_cast<const BlockIQ2S*>(source), out, elements);
      return;
    case GgufType::IQ3_S:
      dequantize_row_kernel<BlockIQ3S><<<blocks, 256, 0, stream>>>(
          reinterpret_cast<const BlockIQ3S*>(source), out, elements);
      return;
    default:
      throw std::invalid_argument("cuda backend: unsupported embedding type " +
                                  std::string(to_string(type)));
  }
}

}  // namespace

class CudaLayerOps final : public LayerOps {
 public:
  CudaLayerOps(CudaModelPlan plan, std::span<const TensorView> tensors,
               GdnStatePool& state_pool, BlockManager& blocks, PagedKvLayout layout)
      : plan_(std::move(plan)),
        state_pool_(state_pool),
        blocks_(blocks),
        layout_(layout) {
    layout_.rows.validate();
    if (layout_.rows.kv_dim != plan_.kv_dim() ||
        layout_.rows.indexer_dim != plan_.indexer_dim)
      throw std::runtime_error(
          "cuda backend: KV row layout does not match the model geometry");
    CUDA_CHECK(cudaStreamCreate(&stream_));
    pooled_cache_.assign(plan_.layers.size(), nullptr);
    pooled_cache_seq_.assign(plan_.layers.size(), kInvalidSeqId);
    pooled_cached_blocks_.assign(plan_.layers.size(), 0);
    upload_weights(tensors);
    allocate_scratch();
  }

  ~CudaLayerOps() override {
    if (stream_ != nullptr) cudaStreamDestroy(stream_);
    if (scratch_ != nullptr) cudaFree(scratch_);
    if (residual_ != nullptr) cudaFree(residual_);
    for (float*& cache : pooled_cache_)
      if (cache != nullptr) cudaFree(cache);
    if (indexer_scores_ != nullptr) cudaFree(indexer_scores_);
    if (attn_scratch_ != nullptr) cudaFree(attn_scratch_);
    if (block_table_device_ != nullptr) cudaFree(block_table_device_);
    if (batch_.base != nullptr) cudaFree(batch_.base);
    for (const auto& [seq, history] : ple_history_device_) cudaFree(history);
    for (std::uint8_t* allocation : weight_allocations_) cudaFree(allocation);
  }

  CudaLayerOps(const CudaLayerOps&) = delete;
  CudaLayerOps& operator=(const CudaLayerOps&) = delete;

  void gdn_layer(LayerContext& ctx) override;
  std::vector<IndexerSelection> qsa_layer(LayerContext& ctx) override;
  void moe(LayerContext& ctx) override;
  void lm_head(Sequence& seq, TokenId last_token, std::vector<float>& logits) override;
  void release_sequence_state(SeqId seq, GdnStateHandle handle) override;

 private:
  void upload_weights(std::span<const TensorView> tensors);
  void allocate_scratch();
  void ensure_residual(std::uint32_t tokens);
  const std::uint8_t* device_weight(const TensorView* tensor) const;

  void hc_mix(const HyperConnectionPlan& hc, float* residual, float* mixed,
              float* inject);
  void hc_combine(float* residual, const float* block_out, const float* inject);
  void matvec(const WeightBinding& weight, const float* x, float* y);
  void matmul(const WeightBinding& weight, const float* x, float* y,
              std::uint32_t tokens);
  void matmul(const WeightBinding& weight, const float* x, float* y,
              std::uint32_t tokens, std::uint64_t y_stride);
  void embed(TokenId token, float* out);
  void seed_residual(std::span<const TokenId> tokens);
  void append_kv(LayerId layer, Sequence& seq, const float* k, const float* v,
                 const float* indexer_k, std::uint32_t position);
  IndexerSelection select_blocks(LayerId layer, SeqId seq, std::uint32_t seq_len,
                                 const BlockTableEntry* table_device,
                                 float* indexer_q);
  void ensure_indexer_capacity(std::uint32_t blocks);
  void run_moe(const CudaMoePlan& moe, const float* x);
  void dump(const std::string& name, const float* device_data, std::size_t count);
  void ple_mix(SeqId seq, TokenId token, const CudaPlePlan& ple, float* residual);
  void ple_rows(SeqId seq, TokenId token, float* host_out);

  // Batched prefill path: every per-token buffer above gets a `tokens`-wide
  // slice in one arena, so a chunk runs its dense projections as matmuls while
  // the attention/GDN recurrence stays token-serial.
  void gdn_layer_prefill(LayerContext& ctx);
  std::vector<IndexerSelection> qsa_layer_prefill(LayerContext& ctx);
  void moe_prefill(LayerContext& ctx);
  void ensure_batch(std::uint32_t tokens);
  void hc_mix_batch(const HyperConnectionPlan& hc, std::uint32_t tokens);
  void hc_combine_batch(std::uint32_t tokens, const float* block_out);
  void ple_mix_batch(SeqId seq, std::span<const TokenId> tokens,
                     const CudaPlePlan& ple);
  std::uint64_t lo_inject_stride() const {
    return std::max<std::uint64_t>(
        plan_.hc_low_rank + plan_.hc,
        2 * static_cast<std::uint64_t>(plan_.value_heads));
  }

  CudaModelPlan plan_;
  GdnStatePool& state_pool_;
  BlockManager& blocks_;
  PagedKvLayout layout_;
  cudaStream_t stream_ = nullptr;

  float* scratch_ = nullptr;
  float* residual_ = nullptr;
  std::uint32_t residual_capacity_ = 0;

  float* xn_ = nullptr;          // hc_dim
  float* lo_inject_ = nullptr;   // hc_lr + hc
  float* lo_ = nullptr;          // hc_lr
  float* hc_gate_ = nullptr;     // hc_dim
  float* inject_ = nullptr;      // hc
  float* mixed_ = nullptr;       // hidden
  float* block_out_ = nullptr;   // hidden

  float* q_full_ = nullptr;      // 2 * q_dim
  float* q_ = nullptr;          // q_dim
  float* q_gate_ = nullptr;      // q_dim
  float* k_ = nullptr;          // kv_dim
  float* v_ = nullptr;          // kv_dim
  float* attn_out_ = nullptr;    // q_dim

  float* qkv_ = nullptr;        // qkv_dim
  float* z_ = nullptr;          // value_dim
  float* conv_ = nullptr;       // conv_channels
  float* gdn_gate_ = nullptr;   // value_heads
  float* gdn_beta_ = nullptr;   // value_heads
  float* gdn_out_ = nullptr;    // value_dim
  float* gdn_normed_ = nullptr; // value_dim

  float* router_ = nullptr;     // n_experts
  std::uint32_t* expert_ids_ = nullptr;
  float* expert_scales_ = nullptr;
  float* expert_gate_ = nullptr;  // top_k * expert_ff activations
  float* expert_down_ = nullptr;  // top_k * hidden expert outputs
  float* moe_out_ = nullptr;
  float* shared_gate_ = nullptr;
  float* shared_out_ = nullptr;
  float* shared_scale_ = nullptr;  // 1

  float* logits_ = nullptr;      // vocab
  float* ple_emb_ = nullptr;     // ple_heads * ple_head_dim
  float* ple_key_ = nullptr;     // hc_dim
  float* ple_query_ = nullptr;   // hc_dim
  float* ple_value_ = nullptr;   // hidden
  float* ple_gated_ = nullptr;   // hc_dim
  float* ple_conv_ = nullptr;    // hc_dim
  std::vector<float> ple_emb_host_;
  std::map<SeqId, float*> ple_history_device_;  // PLE conv history per sequence
  std::map<SeqId, std::vector<TokenId>> ple_recent_;
  float* indexer_q_ = nullptr;     // indexer_heads * indexer_dim
  float* indexer_k_ = nullptr;     // indexer_dim, raw (not normed or rotated)
  float* pooled_keys_ = nullptr;   // points at the current layer's cache
  float* indexer_scores_ = nullptr;  // indexer_capacity_
  // Per-layer cache of pooled indexer keys. A block's pooled key does not
  // depend on the query token, so it is computed once and reused across the
  // tokens of a prefill chunk and across decode steps; only appending a new
  // block does work. Keyed by sequence: SeqIds are never reused.
  std::vector<float*> pooled_cache_;
  std::vector<SeqId> pooled_cache_seq_;
  std::vector<std::uint32_t> pooled_cached_blocks_;
  // Decoded K/V of the attended tokens for paged attention: the query heads of
  // one KV head share the decode. 2 * kv_heads * kMaxAttended * head_dim.
  float* attn_scratch_ = nullptr;
  std::uint32_t indexer_capacity_ = 0;
  BlockTableEntry* block_table_device_ = nullptr;  // paged-attention table staging
  std::uint32_t block_table_capacity_ = 0;
  std::uint32_t tokens_in_step_ = 1;

  // Chunked-prefill arena. Each pointer is `tokens` slices of its per-token
  // width, carved from one allocation by ensure_batch.
  struct Batch {
    std::uint32_t capacity = 0;
    float* base = nullptr;
    float* mixed = nullptr;
    float* xn = nullptr;
    float* lo_inject = nullptr;
    float* lo = nullptr;
    float* hc_gate = nullptr;
    float* inject = nullptr;
    float* block_out = nullptr;
    float* qkv = nullptr;
    float* conv = nullptr;
    float* gdn_gate = nullptr;
    float* gdn_beta = nullptr;
    float* gdn_out = nullptr;
    float* q_full = nullptr;
    float* q = nullptr;
    float* q_gate = nullptr;
    float* k = nullptr;
    float* v = nullptr;
    float* indexer_q = nullptr;
    float* indexer_k = nullptr;
    float* attn_out = nullptr;
    float* router = nullptr;
    std::uint32_t* expert_ids = nullptr;
    float* expert_scales = nullptr;
    float* expert_gate = nullptr;
    float* expert_down = nullptr;
    int* expert_counts = nullptr;
    int* expert_offsets = nullptr;
    int* expert_cursor = nullptr;
    int* assignments = nullptr;
    float* moe_out = nullptr;
    float* shared_gate = nullptr;
    float* shared_out = nullptr;
    float* shared_scale = nullptr;
    float* ple_emb = nullptr;
    float* ple_key = nullptr;
    float* ple_query = nullptr;
    float* ple_value = nullptr;
    float* ple_gated = nullptr;
    float* ple_conv = nullptr;
    std::vector<float> ple_emb_host;
  } batch_;

  std::vector<std::uint32_t> host_ids_;
  std::vector<float> host_scales_;
  std::vector<float> dump_host_;
  bool debug_once_ = true;  // one dump set per prefill step, none for decode
  std::map<const TensorView*, std::uint8_t*> device_weights_;
  std::vector<std::uint8_t*> weight_allocations_;
};

const std::uint8_t* CudaLayerOps::device_weight(const TensorView* tensor) const {
  const auto it = device_weights_.find(tensor);
  if (it == device_weights_.end())
    throw std::runtime_error("cuda backend: weight not resident on the device: " +
                             tensor->name);
  return it->second;
}

void CudaLayerOps::upload_weights(std::span<const TensorView> tensors) {
  for (const TensorView& tensor : tensors) {
    if (plan_.ple_table.tensor != nullptr && &tensor == plan_.ple_table.tensor)
      continue;  // the n-gram table stays in host memory and is gathered sparsely
    const std::uint64_t bytes = quantized_row_bytes(tensor.quant_type, tensor.shape[0]) *
                                (tensor.shape.size() > 1 ? tensor.shape[1] : 1) *
                                (tensor.shape.size() > 2 ? tensor.shape[2] : 1);
    std::uint8_t* device = nullptr;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&device), bytes));
    CUDA_CHECK(cudaMemcpyAsync(device, tensor.data, bytes, cudaMemcpyHostToDevice, stream_));
    device_weights_.emplace(&tensor, device);
    weight_allocations_.push_back(device);
  }
  CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void CudaLayerOps::allocate_scratch() {
  const std::uint32_t hidden = plan_.hidden_dim;
  const std::uint32_t hc_dim = plan_.hc_dim;
  const std::uint32_t hc_lr = plan_.hc_low_rank;
  const std::uint32_t hc = plan_.hc;
  const std::uint32_t q_dim = plan_.q_dim();
  const std::uint32_t kv_dim = plan_.kv_dim();
  const std::uint32_t value_heads = plan_.value_heads;
  const std::uint32_t value_dim = plan_.value_dim();
  const std::uint32_t conv_channels = plan_.conv_channels;

  const std::uint64_t counts[] = {
      static_cast<std::uint64_t>(hc_dim),            // xn
      static_cast<std::uint64_t>(hc_lr + hc),        // lo_inject
      static_cast<std::uint64_t>(hc_lr),             // lo
      static_cast<std::uint64_t>(hc_dim),            // hc gate
      static_cast<std::uint64_t>(hc),                // inject
      static_cast<std::uint64_t>(hidden),            // mixed
      static_cast<std::uint64_t>(hidden),            // block out
      static_cast<std::uint64_t>(2) * q_dim,         // q full
      static_cast<std::uint64_t>(q_dim),             // q
      static_cast<std::uint64_t>(q_dim),             // q gate
      static_cast<std::uint64_t>(kv_dim),            // k
      static_cast<std::uint64_t>(kv_dim),            // v
      static_cast<std::uint64_t>(plan_.indexer_heads) * plan_.indexer_dim,  // indexer q
      static_cast<std::uint64_t>(plan_.indexer_dim),  // indexer k raw
      static_cast<std::uint64_t>(q_dim),             // attn out
      static_cast<std::uint64_t>(plan_.qkv_dim()) + plan_.value_dim(),  // qkv + z
      static_cast<std::uint64_t>(conv_channels),     // conv
      static_cast<std::uint64_t>(value_heads),       // gdn gate
      static_cast<std::uint64_t>(value_heads),       // gdn beta
      static_cast<std::uint64_t>(value_dim),         // gdn out
      static_cast<std::uint64_t>(value_dim),         // gdn normed
      static_cast<std::uint64_t>(plan_.n_experts),   // router
      static_cast<std::uint64_t>(plan_.top_k),       // expert ids
      static_cast<std::uint64_t>(plan_.top_k),       // expert scales
      static_cast<std::uint64_t>(plan_.top_k) * plan_.expert_ff,  // expert gate
      static_cast<std::uint64_t>(plan_.top_k) * hidden,            // expert down
      static_cast<std::uint64_t>(hidden),            // moe out
      static_cast<std::uint64_t>(plan_.shared_ff),   // shared gate
      static_cast<std::uint64_t>(hidden),            // shared out
      1,                                            // shared scale
      static_cast<std::uint64_t>(plan_.vocab_size),  // logits
      static_cast<std::uint64_t>(plan_.ple_head_dim) * plan_.ple_heads,  // ple emb
      static_cast<std::uint64_t>(hc_dim),            // ple key
      static_cast<std::uint64_t>(hc_dim),            // ple query
      static_cast<std::uint64_t>(hidden),            // ple value
      static_cast<std::uint64_t>(hc_dim),            // ple gated
      static_cast<std::uint64_t>(hc_dim),            // ple conv
  };
  std::uint64_t total = 0;
  for (const std::uint64_t count : counts) total += count;

  CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&scratch_), total * sizeof(float)));
  float* cursor = scratch_;
  const auto carve = [&cursor](std::uint64_t count) {
    float* result = cursor;
    cursor += count;
    return result;
  };
  xn_ = carve(hc_dim);
  lo_inject_ = carve(hc_lr + hc);
  lo_ = carve(hc_lr);
  hc_gate_ = carve(hc_dim);
  inject_ = carve(hc);
  mixed_ = carve(hidden);
  block_out_ = carve(hidden);
  q_full_ = carve(2 * q_dim);
  q_ = carve(q_dim);
  q_gate_ = carve(q_dim);
  k_ = carve(kv_dim);
  v_ = carve(kv_dim);
  indexer_q_ = carve(static_cast<std::uint64_t>(plan_.indexer_heads) * plan_.indexer_dim);
  indexer_k_ = carve(plan_.indexer_dim);
  attn_out_ = carve(q_dim);
  qkv_ = carve(plan_.qkv_dim() + value_dim);
  z_ = qkv_ + plan_.qkv_dim();  // the gate half of the fused qkv projection
  conv_ = carve(conv_channels);
  gdn_gate_ = carve(value_heads);
  gdn_beta_ = carve(value_heads);
  gdn_out_ = carve(value_dim);
  gdn_normed_ = carve(value_dim);
  router_ = carve(plan_.n_experts);
  expert_ids_ = reinterpret_cast<std::uint32_t*>(carve(plan_.top_k));
  expert_scales_ = carve(plan_.top_k);
  expert_gate_ = carve(static_cast<std::uint64_t>(plan_.top_k) * plan_.expert_ff);
  expert_down_ = carve(static_cast<std::uint64_t>(plan_.top_k) * hidden);
  moe_out_ = carve(hidden);
  shared_gate_ = carve(plan_.shared_ff);
  shared_out_ = carve(hidden);
  shared_scale_ = carve(1);
  logits_ = carve(plan_.vocab_size);
  ple_emb_ = carve(static_cast<std::uint64_t>(plan_.ple_head_dim) * plan_.ple_heads);
  ple_key_ = carve(hc_dim);
  ple_query_ = carve(hc_dim);
  ple_value_ = carve(hidden);
  ple_gated_ = carve(hc_dim);
  ple_conv_ = carve(hc_dim);
  // The size table and the carve list must agree exactly, or later buffers
  // silently point past the allocation.
  if (cursor != scratch_ + total)
    throw std::runtime_error("cuda backend: scratch size table does not match the carve list");

  ple_emb_host_.assign(static_cast<std::size_t>(plan_.ple_head_dim) * plan_.ple_heads, 0.0f);
  ensure_residual(1);

  const std::uint64_t attended_max =
      static_cast<std::uint64_t>(kTopIndexerBlocks) * kIndexerBlockTokens +
      kIndexerBlockTokens;
  CUDA_CHECK(cudaMalloc(
      reinterpret_cast<void**>(&attn_scratch_),
      paged_sparse_attn_scratch_floats(plan_.q_heads, plan_.kv_heads, plan_.head_dim) *
          sizeof(float)));
}

void CudaLayerOps::ensure_residual(std::uint32_t tokens) {
  if (tokens <= residual_capacity_) return;
  if (residual_ != nullptr) cudaFree(residual_);
  residual_capacity_ = tokens;
  CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&residual_),
                        static_cast<std::size_t>(tokens) * plan_.hc_dim * sizeof(float)));
}

void CudaLayerOps::hc_mix(const HyperConnectionPlan& hc, float* residual,
                          float* mixed, float* inject) {
  grouped_rmsnorm_batch_kernel<<<plan_.hc, kThreads, 0, stream_>>>(
      xn_, residual, reinterpret_cast<const float*>(device_weight(hc.norm.tensor)),
      static_cast<int>(plan_.hidden_dim), static_cast<int>(plan_.hc),
      plan_.rms_epsilon);
  matvec(hc.down_inject, xn_, lo_inject_);
  silu_scale_kernel<<<(static_cast<int>(plan_.hc_low_rank) + kThreads - 1) / kThreads,
                      kThreads, 0, stream_>>>(
      lo_, lo_inject_, 1.0f / static_cast<float>(plan_.hc), static_cast<int>(plan_.hc_low_rank));
  matvec(hc.up, lo_, hc_gate_);
  hc_finalize_kernel<<<(static_cast<int>(plan_.hc_dim) + kThreads - 1) / kThreads,
                       kThreads, 0, stream_>>>(
      mixed, inject, xn_, hc_gate_, lo_inject_, static_cast<int>(plan_.hidden_dim),
      static_cast<int>(plan_.hc), static_cast<int>(plan_.hc_low_rank));
}

void CudaLayerOps::hc_combine(float* residual, const float* block_out,
                              const float* inject) {
  hc_combine_kernel<<<(static_cast<int>(plan_.hidden_dim) + kThreads - 1) / kThreads,
                      kThreads, 0, stream_>>>(residual, block_out, inject,
                                             static_cast<int>(plan_.hidden_dim),
                                             static_cast<int>(plan_.hc));
}

void CudaLayerOps::ensure_batch(std::uint32_t tokens) {
  if (tokens <= batch_.capacity) return;
  if (batch_.base != nullptr) cudaFree(batch_.base);
  batch_.base = nullptr;
  const std::uint64_t hidden = plan_.hidden_dim;
  const std::uint64_t hc_dim = plan_.hc_dim;
  const std::uint64_t hc_lr = plan_.hc_low_rank;
  const std::uint64_t hc = plan_.hc;
  const std::uint64_t q_dim = plan_.q_dim();
  const std::uint64_t kv_dim = plan_.kv_dim();
  const std::uint64_t value_dim = plan_.value_dim();
  const std::uint64_t qkv_total = plan_.qkv_dim() + value_dim;
  const std::uint64_t indexer_q = static_cast<std::uint64_t>(plan_.indexer_heads) * plan_.indexer_dim;
  const std::uint64_t router = plan_.n_experts;
  const std::uint64_t expert_gate = static_cast<std::uint64_t>(plan_.top_k) * plan_.expert_ff;
  const std::uint64_t expert_down = static_cast<std::uint64_t>(plan_.top_k) * hidden;
  const std::uint64_t ple_emb = static_cast<std::uint64_t>(plan_.ple_head_dim) * plan_.ple_heads;

  const std::uint64_t counts[] = {
      hidden, hidden, hc_dim, lo_inject_stride(),
      hc_lr, hc_dim, hc, qkv_total, plan_.conv_channels, plan_.value_heads,
      plan_.value_heads, value_dim, 2 * q_dim, q_dim, q_dim, kv_dim, kv_dim,
      indexer_q, plan_.indexer_dim, q_dim, router, plan_.top_k, plan_.top_k,
      expert_gate, expert_down, hidden, plan_.shared_ff, hidden, 1, ple_emb,
      hc_dim, hc_dim, hidden, hc_dim, hc_dim,
      router, router, router, plan_.top_k,
  };
  std::uint64_t per_token = 0;
  for (const std::uint64_t count : counts) per_token += count;

  CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&batch_.base),
                        static_cast<std::size_t>(per_token) * tokens * sizeof(float)));
  std::uint64_t offset = 0;
  const auto carve = [&](std::uint64_t count) {
    float* result = batch_.base + offset * tokens;
    offset += count;
    return result;
  };
  batch_.mixed = carve(hidden);
  batch_.block_out = carve(hidden);
  batch_.xn = carve(hc_dim);
  batch_.lo_inject = carve(counts[3]);
  batch_.lo = carve(hc_lr);
  batch_.hc_gate = carve(hc_dim);
  batch_.inject = carve(hc);
  batch_.qkv = carve(qkv_total);
  batch_.conv = carve(plan_.conv_channels);
  batch_.gdn_gate = carve(plan_.value_heads);
  batch_.gdn_beta = carve(plan_.value_heads);
  batch_.gdn_out = carve(value_dim);
  batch_.q_full = carve(2 * q_dim);
  batch_.q = carve(q_dim);
  batch_.q_gate = carve(q_dim);
  batch_.k = carve(kv_dim);
  batch_.v = carve(kv_dim);
  batch_.indexer_q = carve(indexer_q);
  batch_.indexer_k = carve(plan_.indexer_dim);
  batch_.attn_out = carve(q_dim);
  batch_.router = carve(router);
  batch_.expert_ids = reinterpret_cast<std::uint32_t*>(carve(plan_.top_k));
  batch_.expert_scales = carve(plan_.top_k);
  batch_.expert_gate = carve(expert_gate);
  batch_.expert_down = carve(expert_down);
  batch_.moe_out = carve(hidden);
  batch_.shared_gate = carve(plan_.shared_ff);
  batch_.shared_out = carve(hidden);
  batch_.shared_scale = carve(1);
  batch_.ple_emb = carve(ple_emb);
  batch_.ple_key = carve(hc_dim);
  batch_.ple_query = carve(hc_dim);
  batch_.ple_value = carve(hidden);
  batch_.ple_gated = carve(hc_dim);
  batch_.ple_conv = carve(hc_dim);
  batch_.expert_counts = reinterpret_cast<int*>(carve(router));
  batch_.expert_offsets = reinterpret_cast<int*>(carve(router));
  batch_.expert_cursor = reinterpret_cast<int*>(carve(router));
  batch_.assignments = reinterpret_cast<int*>(carve(plan_.top_k));
  if (offset != per_token)
    throw std::runtime_error("cuda backend: batch size table does not match the carve list");
  batch_.capacity = tokens;
  batch_.ple_emb_host.resize(static_cast<std::size_t>(tokens) * ple_emb);
}

void CudaLayerOps::hc_mix_batch(const HyperConnectionPlan& hc, std::uint32_t tokens) {
  const std::uint32_t hidden = plan_.hidden_dim;
  const std::uint32_t hc_dim = plan_.hc_dim;
  const std::uint32_t hc_lr = plan_.hc_low_rank;
  const std::uint32_t streams = plan_.hc;

  grouped_rmsnorm_batch_kernel<<<tokens * streams, kThreads, 0, stream_>>>(
      batch_.xn, residual_, reinterpret_cast<const float*>(device_weight(hc.norm.tensor)),
      static_cast<int>(hidden), static_cast<int>(streams), plan_.rms_epsilon);
  matmul(hc.down_inject, batch_.xn, batch_.lo_inject, tokens);
  silu_scale_batch_kernel<<<dim3((hc_lr + kThreads - 1) / kThreads, tokens), kThreads, 0,
                            stream_>>>(
      batch_.lo, batch_.lo_inject, static_cast<int>(lo_inject_stride()),
      1.0f / static_cast<float>(streams), static_cast<int>(hc_lr));
  matmul(hc.up, batch_.lo, batch_.hc_gate, tokens);
  hc_finalize_batch_kernel<<<dim3((hidden + kThreads - 1) / kThreads, tokens), kThreads, 0,
                             stream_>>>(
      batch_.mixed, batch_.inject, batch_.xn, batch_.hc_gate, batch_.lo_inject,
      static_cast<int>(hidden), static_cast<int>(streams), static_cast<int>(hc_lr));
}

void CudaLayerOps::hc_combine_batch(std::uint32_t tokens, const float* block_out) {
  const std::uint32_t hidden = plan_.hidden_dim;
  hc_combine_batch_kernel<<<dim3((hidden + kThreads - 1) / kThreads, tokens), kThreads, 0,
                            stream_>>>(residual_, block_out, batch_.inject,
                                       static_cast<int>(hidden), static_cast<int>(plan_.hc));
}

void CudaLayerOps::dump(const std::string& name, const float* device_data,
                        std::size_t count) {
  DebugDump& debug = DebugDump::instance();
  if (!debug.enabled() || !debug_once_ || device_data == nullptr) return;
  dump_host_.resize(count);
  cudaMemcpyAsync(dump_host_.data(), device_data, count * sizeof(float),
                  cudaMemcpyDeviceToHost, stream_);
  cudaStreamSynchronize(stream_);
  debug.append(name, dump_host_.data(), count);
}

void CudaLayerOps::matvec(const WeightBinding& weight, const float* x, float* y) {
  launch_matvec(weight.tensor->quant_type, device_weight(weight.tensor), x, y,
                weight.rows, weight.cols, stream_);
}

void CudaLayerOps::matmul(const WeightBinding& weight, const float* x, float* y,
                          std::uint32_t tokens) {
  launch_matmul(weight.tensor->quant_type, device_weight(weight.tensor), x, y,
                weight.rows, weight.cols, tokens, stream_);
}

void CudaLayerOps::matmul(const WeightBinding& weight, const float* x, float* y,
                          std::uint32_t tokens, std::uint64_t y_stride) {
  launch_matmul(weight.tensor->quant_type, device_weight(weight.tensor), x, y,
                weight.rows, weight.cols, tokens, y_stride, stream_);
}

void CudaLayerOps::embed(TokenId token, float* out) {
  if (token < 0 || static_cast<std::uint64_t>(token) >= plan_.token_embd.rows)
    throw std::out_of_range("cuda backend: token id out of range");
  const std::uint64_t row_bytes =
      quantized_row_bytes(plan_.token_embd.tensor->quant_type, plan_.token_embd.cols);
  const std::uint8_t* row =
      device_weight(plan_.token_embd.tensor) + static_cast<std::uint64_t>(token) * row_bytes;
  launch_dequantize_row(plan_.token_embd.tensor->quant_type, row, out,
                        static_cast<int>(plan_.hidden_dim), stream_);
}

void CudaLayerOps::seed_residual(std::span<const TokenId> tokens) {
  ensure_residual(static_cast<std::uint32_t>(tokens.size()));
  for (std::size_t t = 0; t < tokens.size(); ++t) {
    embed(tokens[t], mixed_);
    broadcast_kernel<<<(static_cast<int>(plan_.hc_dim) + kThreads - 1) / kThreads,
                       kThreads, 0, stream_>>>(
        residual_ + t * plan_.hc_dim, mixed_, static_cast<int>(plan_.hidden_dim),
        static_cast<int>(plan_.hc));
  }
  if (!tokens.empty())
    dump("embed", residual_ + (tokens.size() - 1) * plan_.hc_dim, plan_.hidden_dim);
}

void CudaLayerOps::append_kv(LayerId layer, Sequence& seq, const float* k,
                             const float* v, const float* indexer_k,
                             std::uint32_t position) {
  const LogicalBlockId logical = logical_block_for_token(position);
  BlockTableEntry* entry = blocks_.alloc_block(seq.id, layer, logical);
  if (entry == nullptr) throw std::runtime_error("cuda backend: KV pool exhausted");
  std::uint8_t* block = nullptr;
  if (entry->tier == BlockTier::Gpu) {
    block = layout_.gpu_pool + entry->physical_slot * layout_.gpu_block_bytes;
  } else if (entry->tier == BlockTier::Host && layout_.host_pool != nullptr) {
    block = layout_.host_pool + entry->physical_slot * layout_.host_block_bytes;
  }
  if (block == nullptr)
    throw std::runtime_error("cuda backend: KV block is not addressable");
  if (layout_.rows.dtype == KvDtype::Q8_0) {
    kv_append_kernel<KvCodecQ8_0><<<1, 128, 0, stream_>>>(
        block, static_cast<int>(position % kPhysicalBlockTokens), k, v, indexer_k,
        layout_.rows);
  } else {
    kv_append_kernel<KvCodecQ4_0><<<1, 128, 0, stream_>>>(
        block, static_cast<int>(position % kPhysicalBlockTokens), k, v, indexer_k,
        layout_.rows);
  }
}

void CudaLayerOps::ensure_indexer_capacity(std::uint32_t blocks) {
  if (blocks <= indexer_capacity_) return;
  // Geometric growth: decode adds one block every four tokens, so growing
  // exactly would reallocate (and drop the pooled cache) on almost every
  // step. The cache is invalidated because its buffers are reallocated.
  const std::uint32_t capacity =
      std::max(blocks, indexer_capacity_ + indexer_capacity_ / 2 + 64);
  if (indexer_scores_ != nullptr) cudaFree(indexer_scores_);
  CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&indexer_scores_),
                        static_cast<std::size_t>(capacity) * sizeof(float)));
  for (float*& cache : pooled_cache_) {
    if (cache != nullptr) cudaFree(cache);
    cache = nullptr;
  }
  pooled_cache_seq_.assign(pooled_cache_seq_.size(), kInvalidSeqId);
  pooled_cached_blocks_.assign(pooled_cached_blocks_.size(), 0);
  pooled_keys_ = nullptr;
  indexer_capacity_ = capacity;
}

IndexerSelection CudaLayerOps::select_blocks(LayerId layer, SeqId seq,
                                             std::uint32_t seq_len,
                                             const BlockTableEntry* table_device,
                                             float* indexer_q) {
  IndexerSelection selection;
  selection.layer = layer;
  if (seq_len == 0) return selection;
  if (seq_len % kIndexerBlockTokens != 0)
    selection.partial_block = indexer_block_for_token(seq_len - 1);

  const std::uint32_t n_blocks = seq_len / kIndexerBlockTokens;
  if (n_blocks == 0) return selection;
  ensure_indexer_capacity(n_blocks);

  const std::size_t layer_index = static_cast<std::size_t>(layer);
  float*& pooled = pooled_cache_[layer_index];
  if (pooled == nullptr) {
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&pooled),
                          static_cast<std::size_t>(indexer_capacity_) *
                              plan_.indexer_dim * sizeof(float)));
  }
  if (pooled_cache_seq_[layer_index] != seq ||
      pooled_cached_blocks_[layer_index] > n_blocks)
    pooled_cached_blocks_[layer_index] = 0;
  pooled_cache_seq_[layer_index] = seq;
  const std::uint32_t cached = pooled_cached_blocks_[layer_index];
  if (n_blocks > cached) {
    indexer_pool_paged(
        table_device, layout_.gpu_pool, layout_.host_pool, layout_.gpu_block_bytes,
        layout_.rows, n_blocks - cached,
        reinterpret_cast<const float*>(
            device_weight(plan_.layer(layer).attention.indexer_k_norm.tensor)),
        plan_.indexer_dim, plan_.rope_dims, plan_.rope_theta, plan_.rms_epsilon,
        cached, pooled, stream_);
    pooled_cached_blocks_[layer_index] = n_blocks;
  }
  pooled_keys_ = pooled;  // debug dumps read the current layer's cache
  indexer_score_paged(indexer_q, pooled, n_blocks, plan_.indexer_heads,
                      plan_.indexer_dim, indexer_scores_, stream_);

  std::vector<float> scores(n_blocks);
  if (cudaMemcpyAsync(scores.data(), indexer_scores_, n_blocks * sizeof(float),
                      cudaMemcpyDeviceToHost, stream_) != cudaSuccess) {
    cudaGetLastError();
    throw std::runtime_error("cuda backend: indexer score copy failed");
  }
  CUDA_CHECK(cudaStreamSynchronize(stream_));

  std::vector<std::uint32_t> order(n_blocks);
  std::iota(order.begin(), order.end(), 0u);
  const std::uint32_t top_blocks =
      std::max<std::uint32_t>(1, std::min(kTopIndexerBlocks,
                                         plan_.indexer_top_k / kIndexerBlockTokens));
  const std::uint32_t keep = std::min(top_blocks, n_blocks);
  std::partial_sort(order.begin(), order.begin() + keep, order.end(),
                    [&scores](std::uint32_t a, std::uint32_t b) {
                      if (scores[a] != scores[b]) return scores[a] > scores[b];
                      return a < b;
                    });
  selection.block_ids.assign(order.begin(), order.begin() + keep);
  return selection;
}

void CudaLayerOps::ple_rows(SeqId seq, TokenId token, float* host_out) {
  std::vector<TokenId>& recent = ple_recent_[seq];
  const std::uint32_t ngram = plan_.ple_ngram;
  std::vector<std::int64_t> context(ngram, static_cast<std::int64_t>(plan_.ple_eos_token));
  context[0] = token;
  bool cut = false;
  for (std::uint32_t s = 1; s < ngram; ++s) {
    const std::int64_t previous =
        s <= recent.size() ? recent[recent.size() - s] : -1;
    cut = cut || previous < 0 || previous == static_cast<std::int64_t>(plan_.ple_eos_token);
    context[s] = cut ? static_cast<std::int64_t>(plan_.ple_eos_token) : previous;
  }
  recent.push_back(token);
  while (recent.size() >= ngram) recent.erase(recent.begin());

  std::vector<std::uint32_t> rows(plan_.ple_heads, 0);
  for (std::uint32_t n = 2; n <= ngram; ++n) {
    std::uint64_t mixed =
        static_cast<std::uint64_t>(context[0]) * plan_.ple_layer_multipliers[0];
    for (std::uint32_t j = 1; j < n; ++j)
      mixed ^= static_cast<std::uint64_t>(context[j]) * plan_.ple_layer_multipliers[j];
    const std::uint32_t base = (n - 2) * plan_.ple_heads_per_ngram;
    for (std::uint32_t g = 0; g < plan_.ple_heads_per_ngram; ++g) {
      const std::uint32_t head = base + g;
      rows[head] = static_cast<std::uint32_t>(
          mixed % plan_.ple_head_vocab_sizes[head] + plan_.ple_head_offsets[head]);
    }
  }

  const std::uint64_t row_bytes =
      quantized_row_bytes(plan_.ple_table.tensor->quant_type, plan_.ple_head_dim);
  for (std::uint32_t head = 0; head < plan_.ple_heads; ++head) {
    const std::uint8_t* row = plan_.ple_table.tensor->data +
                             static_cast<std::uint64_t>(rows[head]) * row_bytes;
    dequantize_row(plan_.ple_table.tensor->quant_type, row,
                   host_out + static_cast<std::size_t>(head) * plan_.ple_head_dim,
                   plan_.ple_head_dim);
  }
}

void CudaLayerOps::ple_mix(SeqId seq, TokenId token, const CudaPlePlan& ple,
                           float* residual) {
  ple_rows(seq, token, ple_emb_host_.data());
  CUDA_CHECK(cudaMemcpyAsync(ple_emb_, ple_emb_host_.data(),
                             ple_emb_host_.size() * sizeof(float),
                             cudaMemcpyHostToDevice, stream_));
  matvec(ple.key, ple_emb_, ple_key_);
  matvec(ple.value, ple_emb_, ple_value_);
  grouped_rmsnorm_batch_kernel<<<plan_.hc, kThreads, 0, stream_>>>(
      ple_key_, ple_key_, reinterpret_cast<const float*>(device_weight(ple.norm_key.tensor)),
      static_cast<int>(plan_.hidden_dim), static_cast<int>(plan_.hc), plan_.rms_epsilon);
  grouped_rmsnorm_batch_kernel<<<plan_.hc, kThreads, 0, stream_>>>(
      ple_query_, residual,
      reinterpret_cast<const float*>(device_weight(ple.norm_query.tensor)),
      static_cast<int>(plan_.hidden_dim), static_cast<int>(plan_.hc), plan_.rms_epsilon);
  ple_gate_kernel<<<1, kThreads, 0, stream_>>>(
      ple_gated_, ple_key_, ple_query_, ple_value_, static_cast<int>(plan_.hidden_dim),
      static_cast<int>(plan_.hc));
  dump("ple_embd", ple_emb_, static_cast<std::size_t>(plan_.ple_head_dim) * plan_.ple_heads);
  dump("ple_gated_value-" + std::to_string(plan_.ple_layer), ple_gated_, plan_.hc_dim);
  // the normalized value feeds only the convolution; the residual gets the
  // pre-norm gated value (see the reference graph)
  grouped_rmsnorm_batch_kernel<<<plan_.hc, kThreads, 0, stream_>>>(
      ple_conv_, ple_gated_, reinterpret_cast<const float*>(device_weight(ple.norm_conv.tensor)),
      static_cast<int>(plan_.hidden_dim), static_cast<int>(plan_.hc), plan_.rms_epsilon);

  // Dilated causal convolution over the hc-wide stream; the history stays on
  // the device, one token per shift.
  const std::size_t history_len =
      static_cast<std::size_t>(plan_.ple_conv_kernel - 1) * plan_.ple_ngram;
  float*& history = ple_history_device_[seq];
  if (history == nullptr) {
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&history),
                          history_len * plan_.hc_dim * sizeof(float)));
    CUDA_CHECK(cudaMemsetAsync(history, 0, history_len * plan_.hc_dim * sizeof(float),
                              stream_));
  }
  ple_conv_kernel<<<(static_cast<int>(plan_.hc_dim) + kThreads - 1) / kThreads, kThreads,
                    0, stream_>>>(
      ple_conv_, ple_conv_,
      history, reinterpret_cast<const BlockBF16*>(device_weight(ple.conv.tensor)),
      static_cast<int>(plan_.hc_dim), static_cast<int>(plan_.ple_conv_kernel),
      static_cast<int>(plan_.ple_ngram));
  // the reference applies silu to the convolution output before the residual add
  silu_scale_kernel<<<(static_cast<int>(plan_.hc_dim) + kThreads - 1) / kThreads,
                      kThreads, 0, stream_>>>(ple_conv_, ple_conv_, 1.0f,
                                             static_cast<int>(plan_.hc_dim));
  dump("ple_conv_out-" + std::to_string(plan_.ple_layer), ple_conv_, plan_.hc_dim);

  add_kernel<<<(static_cast<int>(plan_.hc_dim) + kThreads - 1) / kThreads, kThreads, 0,
               stream_>>>(residual, ple_gated_, static_cast<int>(plan_.hc_dim));
  add_kernel<<<(static_cast<int>(plan_.hc_dim) + kThreads - 1) / kThreads, kThreads, 0,
               stream_>>>(residual, ple_conv_, static_cast<int>(plan_.hc_dim));
}

void CudaLayerOps::ple_mix_batch(SeqId seq, std::span<const TokenId> tokens,
                                 const CudaPlePlan& ple) {
  const std::uint32_t count = static_cast<std::uint32_t>(tokens.size());
  const std::uint64_t ple_emb = static_cast<std::uint64_t>(plan_.ple_head_dim) * plan_.ple_heads;
  const std::uint32_t hc = plan_.hc;
  const std::uint32_t hidden = plan_.hidden_dim;
  const std::uint32_t hc_dim = plan_.hc_dim;

  for (std::uint32_t t = 0; t < count; ++t)
    ple_rows(seq, tokens[t], batch_.ple_emb_host.data() + static_cast<std::size_t>(t) * ple_emb);
  CUDA_CHECK(cudaMemcpyAsync(batch_.ple_emb, batch_.ple_emb_host.data(),
                             count * ple_emb * sizeof(float),
                             cudaMemcpyHostToDevice, stream_));

  matmul(ple.key, batch_.ple_emb, batch_.ple_key, count);
  matmul(ple.value, batch_.ple_emb, batch_.ple_value, count);
  grouped_rmsnorm_batch_kernel<<<count * hc, kThreads, 0, stream_>>>(
      batch_.ple_key, batch_.ple_key,
      reinterpret_cast<const float*>(device_weight(ple.norm_key.tensor)),
      static_cast<int>(hidden), static_cast<int>(hc), plan_.rms_epsilon);
  grouped_rmsnorm_batch_kernel<<<count * hc, kThreads, 0, stream_>>>(
      batch_.ple_query, residual_,
      reinterpret_cast<const float*>(device_weight(ple.norm_query.tensor)),
      static_cast<int>(hidden), static_cast<int>(hc), plan_.rms_epsilon);
  for (std::uint32_t t = 0; t < count; ++t)
    ple_gate_kernel<<<1, kThreads, 0, stream_>>>(
        batch_.ple_gated + static_cast<std::int64_t>(t) * hc_dim,
        batch_.ple_key + static_cast<std::int64_t>(t) * hc_dim,
        batch_.ple_query + static_cast<std::int64_t>(t) * hc_dim,
        batch_.ple_value + static_cast<std::int64_t>(t) * hidden,
        static_cast<int>(hidden), static_cast<int>(hc));
  grouped_rmsnorm_batch_kernel<<<count * hc, kThreads, 0, stream_>>>(
      batch_.ple_conv, batch_.ple_gated,
      reinterpret_cast<const float*>(device_weight(ple.norm_conv.tensor)),
      static_cast<int>(hidden), static_cast<int>(hc), plan_.rms_epsilon);

  const std::size_t history_len =
      static_cast<std::size_t>(plan_.ple_conv_kernel - 1) * plan_.ple_ngram;
  float*& history = ple_history_device_[seq];
  if (history == nullptr) {
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&history),
                          history_len * hc_dim * sizeof(float)));
    CUDA_CHECK(cudaMemsetAsync(history, 0, history_len * hc_dim * sizeof(float), stream_));
  }
  for (std::uint32_t t = 0; t < count; ++t) {
    float* slice = batch_.ple_conv + static_cast<std::int64_t>(t) * hc_dim;
    ple_conv_kernel<<<(static_cast<int>(hc_dim) + kThreads - 1) / kThreads, kThreads, 0,
                      stream_>>>(
        slice, slice, history,
        reinterpret_cast<const BlockBF16*>(device_weight(ple.conv.tensor)),
        static_cast<int>(hc_dim), static_cast<int>(plan_.ple_conv_kernel),
        static_cast<int>(plan_.ple_ngram));
    silu_scale_kernel<<<(static_cast<int>(hc_dim) + kThreads - 1) / kThreads, kThreads, 0,
                        stream_>>>(slice, slice, 1.0f, static_cast<int>(hc_dim));
    float* residual = residual_ + static_cast<std::int64_t>(t) * hc_dim;
    add_kernel<<<(static_cast<int>(hc_dim) + kThreads - 1) / kThreads, kThreads, 0,
                 stream_>>>(residual, batch_.ple_gated + static_cast<std::int64_t>(t) * hc_dim,
                            static_cast<int>(hc_dim));
    add_kernel<<<(static_cast<int>(hc_dim) + kThreads - 1) / kThreads, kThreads, 0,
                 stream_>>>(residual, slice, static_cast<int>(hc_dim));
  }
}

void CudaLayerOps::gdn_layer_prefill(LayerContext& ctx) {
  const CudaLayerPlan& layer = plan_.layer(ctx.layer);
  const std::uint32_t count = static_cast<std::uint32_t>(ctx.tokens.size());
  tokens_in_step_ = count;
  debug_once_ = true;
  if (ctx.layer == 0) seed_residual(ctx.tokens);

  GdnStateHandle handle = ctx.seq.gdn_handle;
  if (!handle.valid()) {
    handle = state_pool_.alloc(ctx.seq.id);
    if (!handle.valid()) throw std::runtime_error("cuda backend: GDN state pool exhausted");
    ctx.seq.gdn_handle = handle;
  }
  std::uint8_t* state = state_pool_.state_ptr(handle);
  const std::uint64_t offset = state_pool_.layout().offset_of(ctx.layer).value_or(0);
  const GdnLayerLayout* layer_layout = state_pool_.layout().find_layer(ctx.layer);
  if (layer_layout == nullptr) throw std::runtime_error("cuda backend: missing GDN layout");
  if (layer_layout->head_dim_k > kMaxGdnHeadDim ||
      layer_layout->head_dim_v > kMaxGdnHeadDim)
    throw std::runtime_error("cuda backend: GDN head dim exceeds the kernel limit");

  float* recurrent = reinterpret_cast<float*>(state + offset);
  float* conv_state = recurrent + layer_layout->recurrent_state_bytes / sizeof(float);
  const auto heads = static_cast<int>(plan_.value_heads);
  const auto key_heads = static_cast<int>(plan_.key_heads);
  const auto dk = static_cast<int>(plan_.head_v_dim);
  const auto dv = static_cast<int>(plan_.head_v_dim);
  const auto value_dim = static_cast<int>(plan_.value_dim());
  const auto qkv_dim = static_cast<int>(plan_.qkv_dim());
  const auto conv_channels = static_cast<int>(plan_.conv_channels);

  ensure_batch(count);
  if (ctx.layer == plan_.ple_layer) ple_mix_batch(ctx.seq.id, ctx.tokens, layer.ple);
  hc_mix_batch(layer.attn_hc, count);
  {
    const std::string il = std::to_string(ctx.layer);
    const std::int64_t last = count - 1;
    dump("hc_input_attn-" + il, residual_ + last * plan_.hc_dim, plan_.hc_dim);
    dump("hc_norm-" + il, batch_.xn + last * plan_.hc_dim, plan_.hc_dim);
    dump("hc_gate-" + il, batch_.hc_gate + last * plan_.hc_dim, plan_.hc_dim);
    dump("hc_inject-" + il, batch_.inject + last * plan_.hc, plan_.hc);
    dump("hc_mixed-" + il, batch_.mixed + last * plan_.hidden_dim, plan_.hidden_dim);
  }
  matmul(layer.gdn.wqkv_z, batch_.mixed, batch_.qkv, count);
  matmul(layer.gdn.beta_alpha, batch_.mixed, batch_.lo_inject, count, lo_inject_stride());

  for (std::uint32_t t = 0; t < count; ++t) {
    const bool last = t + 1 == count;
    float* qkv = batch_.qkv + static_cast<std::int64_t>(t) * (qkv_dim + value_dim);
    float* z = qkv + qkv_dim;
    float* conv = batch_.conv + static_cast<std::int64_t>(t) * conv_channels;
    float* gate = batch_.gdn_gate + static_cast<std::int64_t>(t) * heads;
    float* beta = batch_.gdn_beta + static_cast<std::int64_t>(t) * heads;
    float* gdn_out = batch_.gdn_out + static_cast<std::int64_t>(t) * value_dim;
    float* beta_alpha = batch_.lo_inject + static_cast<std::int64_t>(t) * lo_inject_stride();

    gdn_gates_kernel<<<(heads + 31) / 32, 32, 0, stream_>>>(
        reinterpret_cast<const float*>(device_weight(layer.gdn.a.tensor)),
        reinterpret_cast<const float*>(device_weight(layer.gdn.dt_bias.tensor)),
        beta_alpha, gate, beta, heads);
    gdn_conv_kernel<<<(conv_channels + kThreads - 1) / kThreads, kThreads, 0, stream_>>>(
        conv, qkv, conv_state,
        reinterpret_cast<const float*>(device_weight(layer.gdn.conv.tensor)),
        conv_channels, static_cast<int>(plan_.conv_kernel));
    silu_scale_kernel<<<(conv_channels + kThreads - 1) / kThreads, kThreads, 0,
                        stream_>>>(conv, conv, 1.0f, conv_channels);

    const int q_width = key_heads * dk;
    const int k_width = key_heads * dk;
    float* q_conv = conv;
    float* k_conv = conv + q_width;
    float* v_conv = conv + q_width + k_width;
    l2norm_heads_kernel<<<key_heads, 128, 0, stream_>>>(q_conv, key_heads, dk,
                                                       plan_.rms_epsilon);
    l2norm_heads_kernel<<<key_heads, 128, 0, stream_>>>(k_conv, key_heads, dk,
                                                       plan_.rms_epsilon);

    if (last) {
      const std::string il = std::to_string(ctx.layer);
      dump("linear_attn_qkv_mixed-" + il, qkv, plan_.qkv_dim());
      dump("z-" + il, z, plan_.value_dim());
      dump("state_pre-" + il, recurrent, layer_layout->recurrent_state_bytes / sizeof(float));
      dump("beta_alpha-" + il, beta_alpha, 2 * plan_.value_heads);
      dump("beta_sigmoid-" + il, beta, plan_.value_heads);
      dump("gate-" + il, gate, plan_.value_heads);
      dump("conv_output_silu-" + il, conv, plan_.conv_channels);
      dump("q_conv_predelta-" + il, q_conv, plan_.key_dim());
      dump("k_conv_predelta-" + il, k_conv, plan_.key_dim());
      dump("v_conv_predelta-" + il, v_conv, plan_.value_dim());
    }
    gdn_delta_kernel<<<heads, 128, 0, stream_>>>(q_conv, k_conv, v_conv, gate, beta,
                                                recurrent, gdn_out, key_heads, heads,
                                                dk, dv);
    if (last) dump("state_predelta-" + std::to_string(ctx.layer), gdn_out, plan_.value_dim());
    gdn_norm_gate_kernel<<<heads, 128, 0, stream_>>>(
        gdn_out, z, reinterpret_cast<const float*>(device_weight(layer.gdn.norm.tensor)), dv,
        plan_.rms_epsilon);
    if (last) dump("final_output-" + std::to_string(ctx.layer), gdn_out, plan_.value_dim());
  }

  matmul(layer.gdn.out, batch_.gdn_out, batch_.block_out, count);
  if (debug_once_) {
    const std::string il = std::to_string(ctx.layer);
    dump("linear_attn_out-" + il,
         batch_.block_out + static_cast<std::int64_t>(count - 1) * plan_.hidden_dim,
         plan_.hidden_dim);
  }
  hc_combine_batch(count, batch_.block_out);
}

void CudaLayerOps::gdn_layer(LayerContext& ctx) {
  if (!ctx.decode && batched_prefill(ctx.tokens.size())) {
    gdn_layer_prefill(ctx);
    return;
  }
  const CudaLayerPlan& layer = plan_.layer(ctx.layer);
  tokens_in_step_ = static_cast<std::uint32_t>(ctx.tokens.size());
  if (ctx.layer == 0) {
    debug_once_ = !ctx.decode;
    seed_residual(ctx.tokens);
  }

  GdnStateHandle handle = ctx.seq.gdn_handle;
  if (!handle.valid()) {
    handle = state_pool_.alloc(ctx.seq.id);
    if (!handle.valid()) throw std::runtime_error("cuda backend: GDN state pool exhausted");
    ctx.seq.gdn_handle = handle;
  }
  std::uint8_t* state = state_pool_.state_ptr(handle);
  const std::uint64_t offset = state_pool_.layout().offset_of(ctx.layer).value_or(0);
  const GdnLayerLayout* layer_layout = state_pool_.layout().find_layer(ctx.layer);
  if (layer_layout == nullptr) throw std::runtime_error("cuda backend: missing GDN layout");
  if (layer_layout->head_dim_k > kMaxGdnHeadDim ||
      layer_layout->head_dim_v > kMaxGdnHeadDim)
    throw std::runtime_error("cuda backend: GDN head dim exceeds the kernel limit");

  float* recurrent = reinterpret_cast<float*>(state + offset);
  float* conv_state = recurrent + layer_layout->recurrent_state_bytes / sizeof(float);
  const auto heads = static_cast<int>(plan_.value_heads);
  const auto key_heads = static_cast<int>(plan_.key_heads);
  const auto dk = static_cast<int>(plan_.head_v_dim);
  const auto dv = static_cast<int>(plan_.head_v_dim);
  const auto value_dim = static_cast<int>(plan_.value_dim());

  for (std::size_t t = 0; t < ctx.tokens.size(); ++t) {
    float* residual = residual_ + t * plan_.hc_dim;
    if (ctx.layer == plan_.ple_layer) ple_mix(ctx.seq.id, ctx.tokens[t], layer.ple, residual);
    if (t + 1 == ctx.tokens.size())
      dump("hc_input_attn-" + std::to_string(ctx.layer), residual, plan_.hc_dim);
    hc_mix(layer.attn_hc, residual, mixed_, inject_);
    if (t + 1 == ctx.tokens.size()) {
      dump("hc_norm-" + std::to_string(ctx.layer), xn_, plan_.hc_dim);
      dump("hc_gate-" + std::to_string(ctx.layer), hc_gate_, plan_.hc_dim);
      dump("hc_inject-" + std::to_string(ctx.layer), inject_, plan_.hc);
      dump("hc_mixed-" + std::to_string(ctx.layer), mixed_, plan_.hidden_dim);
    }

    matvec(layer.gdn.wqkv_z, mixed_, qkv_);

    // beta/alpha come from the fused projection of the same input.
    matvec(layer.gdn.beta_alpha, mixed_, lo_inject_);
    gdn_gates_kernel<<<(heads + 31) / 32, 32, 0, stream_>>>(
        reinterpret_cast<const float*>(device_weight(layer.gdn.a.tensor)),
        reinterpret_cast<const float*>(device_weight(layer.gdn.dt_bias.tensor)), lo_inject_,
        gdn_gate_, gdn_beta_, heads);

    gdn_conv_kernel<<<(static_cast<int>(plan_.conv_channels) + kThreads - 1) / kThreads,
                      kThreads, 0, stream_>>>(
        conv_, qkv_,
        conv_state, reinterpret_cast<const float*>(device_weight(layer.gdn.conv.tensor)),
        static_cast<int>(plan_.conv_channels), static_cast<int>(plan_.conv_kernel));
    // silu in place
    silu_scale_kernel<<<(static_cast<int>(plan_.conv_channels) + kThreads - 1) / kThreads,
                        kThreads, 0, stream_>>>(
        conv_, conv_, 1.0f, static_cast<int>(plan_.conv_channels));

    const int q_width = key_heads * dk;
    const int k_width = key_heads * dk;
    float* q_conv = conv_;
    float* k_conv = conv_ + q_width;
    float* v_conv = conv_ + q_width + k_width;
    l2norm_heads_kernel<<<key_heads, 128, 0, stream_>>>(q_conv, key_heads, dk,
                                                       plan_.rms_epsilon);
    l2norm_heads_kernel<<<key_heads, 128, 0, stream_>>>(k_conv, key_heads, dk,
                                                       plan_.rms_epsilon);

    if (t + 1 == ctx.tokens.size()) {
      const std::string il = std::to_string(ctx.layer);
      dump("linear_attn_qkv_mixed-" + il, qkv_, plan_.qkv_dim());
      dump("z-" + il, z_, plan_.value_dim());
      dump("state_pre-" + il, recurrent, layer_layout->recurrent_state_bytes / sizeof(float));
      dump("beta_alpha-" + il, lo_inject_, 2 * plan_.value_heads);
      dump("beta_sigmoid-" + il, gdn_beta_, plan_.value_heads);
      dump("gate-" + il, gdn_gate_, plan_.value_heads);
      dump("conv_output_silu-" + il, conv_, plan_.conv_channels);
      dump("q_conv_predelta-" + il, q_conv, plan_.key_dim());
      dump("k_conv_predelta-" + il, k_conv, plan_.key_dim());
      dump("v_conv_predelta-" + il, v_conv, plan_.value_dim());
    }
    gdn_delta_kernel<<<heads, 128, 0, stream_>>>(q_conv, k_conv, v_conv, gdn_gate_,
                                                gdn_beta_, recurrent, gdn_out_, key_heads,
                                                heads, dk, dv);
    if (t + 1 == ctx.tokens.size())
      dump("state_predelta-" + std::to_string(ctx.layer), gdn_out_, plan_.value_dim());
    gdn_norm_gate_kernel<<<heads, 128, 0, stream_>>>(
        gdn_out_, z_, reinterpret_cast<const float*>(device_weight(layer.gdn.norm.tensor)), dv,
        plan_.rms_epsilon);
    if (t + 1 == ctx.tokens.size())
      dump("final_output-" + std::to_string(ctx.layer), gdn_out_, plan_.value_dim());
    matvec(layer.gdn.out, gdn_out_, block_out_);
    if (t + 1 == ctx.tokens.size())
      dump("linear_attn_out-" + std::to_string(ctx.layer), block_out_, plan_.hidden_dim);
    hc_combine(residual, block_out_, inject_);
  }
}

std::vector<IndexerSelection> CudaLayerOps::qsa_layer_prefill(LayerContext& ctx) {
  const CudaLayerPlan& layer = plan_.layer(ctx.layer);
  const std::uint32_t count = static_cast<std::uint32_t>(ctx.tokens.size());
  tokens_in_step_ = count;
  debug_once_ = true;
  if (ctx.layer == 0) seed_residual(ctx.tokens);

  ensure_batch(count);
  hc_mix_batch(layer.attn_hc, count);
  {
    const std::string il = std::to_string(ctx.layer);
    const std::int64_t last = count - 1;
    dump("hc_input_attn-" + il, residual_ + last * plan_.hc_dim, plan_.hc_dim);
    dump("hc_norm-" + il, batch_.xn + last * plan_.hc_dim, plan_.hc_dim);
    dump("hc_gate-" + il, batch_.hc_gate + last * plan_.hc_dim, plan_.hc_dim);
    dump("hc_inject-" + il, batch_.inject + last * plan_.hc, plan_.hc);
    dump("hc_mixed-" + il, batch_.mixed + last * plan_.hidden_dim, plan_.hidden_dim);
  }
  matmul(layer.attention.wq, batch_.mixed, batch_.q_full, count);
  matmul(layer.attention.wk, batch_.mixed, batch_.k, count);
  matmul(layer.attention.wv, batch_.mixed, batch_.v, count);
  matmul(layer.attention.indexer_q_proj, batch_.mixed, batch_.indexer_q, count);
  matmul(layer.attention.indexer_k_proj, batch_.mixed, batch_.indexer_k, count);

  const auto q_heads = static_cast<int>(plan_.q_heads);
  const auto kv_heads = static_cast<int>(plan_.kv_heads);
  const auto head_dim = static_cast<int>(plan_.head_dim);
  const auto q_dim = static_cast<int>(plan_.q_dim());
  const auto kv_dim = static_cast<int>(plan_.kv_dim());
  const auto indexer_q_stride =
      static_cast<std::int64_t>(plan_.indexer_heads) * plan_.indexer_dim;

  std::vector<IndexerSelection> selections;
  selections.reserve(count);
  for (std::uint32_t t = 0; t < count; ++t) {
    const bool last = t + 1 == count;
    const std::uint32_t position = ctx.seq.num_tokens + t;
    float* q_full = batch_.q_full + static_cast<std::int64_t>(t) * 2 * q_dim;
    float* q = batch_.q + static_cast<std::int64_t>(t) * q_dim;
    float* q_gate = batch_.q_gate + static_cast<std::int64_t>(t) * q_dim;
    float* k = batch_.k + static_cast<std::int64_t>(t) * kv_dim;
    float* v = batch_.v + static_cast<std::int64_t>(t) * kv_dim;
    float* indexer_q = batch_.indexer_q + static_cast<std::int64_t>(t) * indexer_q_stride;
    float* indexer_k = batch_.indexer_k + static_cast<std::int64_t>(t) * plan_.indexer_dim;
    float* attn_out = batch_.attn_out + static_cast<std::int64_t>(t) * q_dim;

    split_q_gate_kernel<<<(q_heads * head_dim + kThreads - 1) / kThreads, kThreads, 0,
                          stream_>>>(q_full, q, q_gate, q_heads, head_dim);
    head_rmsnorm_kernel<<<q_heads, 128, 0, stream_>>>(
        q, reinterpret_cast<const float*>(device_weight(layer.attention.q_norm.tensor)),
        q_heads, head_dim, plan_.rms_epsilon);
    head_rmsnorm_kernel<<<kv_heads, 128, 0, stream_>>>(
        k, reinterpret_cast<const float*>(device_weight(layer.attention.k_norm.tensor)),
        kv_heads, head_dim, plan_.rms_epsilon);
    if (last) {
      const std::string il = std::to_string(ctx.layer);
      dump("Qcur_full-" + il, q_full, 2 * plan_.q_dim());
      dump("Vcur-" + il, v, plan_.kv_dim());
      dump("Qcur_normed-" + il, q, plan_.q_dim());
      dump("Kcur_normed-" + il, k, plan_.kv_dim());
    }

    const int rope_blocks = static_cast<int>((std::max(q_heads, kv_heads) *
                                              (plan_.rope_dims / 2) + 127) / 128);
    rope_partial_kernel<<<rope_blocks, 128, 0, stream_>>>(
        q, q_heads, head_dim, static_cast<int>(plan_.rope_dims), static_cast<int>(position),
        plan_.rope_theta);
    rope_partial_kernel<<<rope_blocks, 128, 0, stream_>>>(
        k, kv_heads, head_dim, static_cast<int>(plan_.rope_dims), static_cast<int>(position),
        plan_.rope_theta);
    if (last) {
      const std::string il = std::to_string(ctx.layer);
      dump("Qcur-" + il, q, plan_.q_dim());
      dump("Kcur-" + il, k, plan_.kv_dim());
    }

    head_rmsnorm_kernel<<<static_cast<int>(plan_.indexer_heads), 128, 0, stream_>>>(
        indexer_q,
        reinterpret_cast<const float*>(device_weight(layer.attention.indexer_q_norm.tensor)),
        static_cast<int>(plan_.indexer_heads), static_cast<int>(plan_.indexer_dim),
        plan_.rms_epsilon);
    const int indexer_rope_blocks = static_cast<int>(
        (plan_.indexer_heads * (plan_.rope_dims / 2) + 127) / 128);
    rope_partial_kernel<<<indexer_rope_blocks, 128, 0, stream_>>>(
        indexer_q, static_cast<int>(plan_.indexer_heads),
        static_cast<int>(plan_.indexer_dim), static_cast<int>(plan_.rope_dims),
        static_cast<int>(position), plan_.rope_theta);
    if (last) dump("indexer_q-" + std::to_string(ctx.layer), indexer_q, indexer_q_stride);

    append_kv(ctx.layer, ctx.seq, k, v, indexer_k, position);

    const std::uint32_t seq_len = position + 1;
    const std::span<BlockTableEntry> table = blocks_.block_table(ctx.seq.id, ctx.layer);
    if (table.size() > block_table_capacity_) {
      if (block_table_device_ != nullptr) cudaFree(block_table_device_);
      block_table_capacity_ = static_cast<std::uint32_t>(table.size());
      CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&block_table_device_),
                            block_table_capacity_ * sizeof(BlockTableEntry)));
    }
    CUDA_CHECK(cudaMemcpyAsync(block_table_device_, table.data(),
                              table.size() * sizeof(BlockTableEntry),
                              cudaMemcpyHostToDevice, stream_));
    const IndexerSelection selection =
        select_blocks(ctx.layer, ctx.seq.id, seq_len, block_table_device_, indexer_q);
    paged_sparse_attn(q, table.data(), block_table_device_, static_cast<std::uint32_t>(table.size()),
                      selection, layout_.gpu_pool, layout_.host_pool, layout_.gpu_block_bytes,
                      seq_len, plan_.q_heads, plan_.kv_heads, plan_.head_dim,
                      layout_.rows, attn_scratch_, attn_out, stream_);
    if (last) dump("attn_pregate-" + std::to_string(ctx.layer), attn_out, plan_.q_dim());
    gate_attention_kernel<<<(q_heads * head_dim + kThreads - 1) / kThreads, kThreads, 0,
                            stream_>>>(attn_out, q_gate, q_heads * head_dim);
    if (last) {
      const std::string il = std::to_string(ctx.layer);
      const std::uint32_t n_blocks = seq_len / kIndexerBlockTokens;
      dump("gate_sigmoid-" + il, q_gate, plan_.q_dim());
      dump("attn_gated-" + il, attn_out, plan_.q_dim());
      if (n_blocks > 0) {
        dump("indexer_k-" + il, pooled_keys_,
             static_cast<std::size_t>(n_blocks) * plan_.indexer_dim);
        dump("indexer_score-" + il, indexer_scores_, n_blocks);
      }
    }
    selections.push_back(selection);
  }

  matmul(layer.attention.wo, batch_.attn_out, batch_.block_out, count);
  if (debug_once_)
    dump("attn_output-" + std::to_string(ctx.layer),
         batch_.block_out + static_cast<std::int64_t>(count - 1) * plan_.hidden_dim,
         plan_.hidden_dim);
  hc_combine_batch(count, batch_.block_out);
  return selections;
}

std::vector<IndexerSelection> CudaLayerOps::qsa_layer(LayerContext& ctx) {
  if (!ctx.decode && batched_prefill(ctx.tokens.size())) return qsa_layer_prefill(ctx);
  const CudaLayerPlan& layer = plan_.layer(ctx.layer);
  tokens_in_step_ = static_cast<std::uint32_t>(ctx.tokens.size());
  if (ctx.layer == 0) {
    debug_once_ = !ctx.decode;
    seed_residual(ctx.tokens);
  }

  std::vector<IndexerSelection> selections;
  selections.reserve(ctx.tokens.size());
  const auto q_heads = static_cast<int>(plan_.q_heads);
  const auto kv_heads = static_cast<int>(plan_.kv_heads);
  const auto head_dim = static_cast<int>(plan_.head_dim);

  for (std::size_t t = 0; t < ctx.tokens.size(); ++t) {
    const std::uint32_t position = ctx.seq.num_tokens + static_cast<std::uint32_t>(t);
    float* residual = residual_ + t * plan_.hc_dim;
    hc_mix(layer.attn_hc, residual, mixed_, inject_);
    if (t + 1 == ctx.tokens.size()) {
      dump("hc_norm-" + std::to_string(ctx.layer), xn_, plan_.hc_dim);
      dump("hc_gate-" + std::to_string(ctx.layer), hc_gate_, plan_.hc_dim);
      dump("hc_inject-" + std::to_string(ctx.layer), inject_, plan_.hc);
      dump("hc_mixed-" + std::to_string(ctx.layer), mixed_, plan_.hidden_dim);
    }

    matvec(layer.attention.wq, mixed_, q_full_);
    matvec(layer.attention.wk, mixed_, k_);
    matvec(layer.attention.wv, mixed_, v_);
    if (t + 1 == ctx.tokens.size()) {
      dump("Qcur_full-" + std::to_string(ctx.layer), q_full_, 2 * plan_.q_dim());
      dump("Vcur-" + std::to_string(ctx.layer), v_, plan_.kv_dim());
    }
    split_q_gate_kernel<<<(q_heads * head_dim + kThreads - 1) / kThreads, kThreads, 0,
                          stream_>>>(q_full_, q_, q_gate_, q_heads, head_dim);
    head_rmsnorm_kernel<<<q_heads, 128, 0, stream_>>>(
        q_, reinterpret_cast<const float*>(device_weight(layer.attention.q_norm.tensor)),
        q_heads, head_dim, plan_.rms_epsilon);
    head_rmsnorm_kernel<<<kv_heads, 128, 0, stream_>>>(
        k_, reinterpret_cast<const float*>(device_weight(layer.attention.k_norm.tensor)),
        kv_heads, head_dim, plan_.rms_epsilon);
    if (t + 1 == ctx.tokens.size()) {
      dump("Qcur_normed-" + std::to_string(ctx.layer), q_, plan_.q_dim());
      dump("Kcur_normed-" + std::to_string(ctx.layer), k_, plan_.kv_dim());
    }

    const int rope_blocks = static_cast<int>((std::max(q_heads, kv_heads) *
                                              (plan_.rope_dims / 2) + 127) / 128);
    rope_partial_kernel<<<rope_blocks, 128, 0, stream_>>>(
        q_, q_heads, head_dim, static_cast<int>(plan_.rope_dims), static_cast<int>(position),
        plan_.rope_theta);
    rope_partial_kernel<<<rope_blocks, 128, 0, stream_>>>(
        k_, kv_heads, head_dim, static_cast<int>(plan_.rope_dims), static_cast<int>(position),
        plan_.rope_theta);
    if (t + 1 == ctx.tokens.size()) {
      dump("Qcur-" + std::to_string(ctx.layer), q_, plan_.q_dim());
      dump("Kcur-" + std::to_string(ctx.layer), k_, plan_.kv_dim());
    }

    matvec(layer.attention.indexer_q_proj, mixed_, indexer_q_);
    matvec(layer.attention.indexer_k_proj, mixed_, indexer_k_);
    if (t + 1 == ctx.tokens.size()) {
      dump("indexer_q_raw-" + std::to_string(ctx.layer), indexer_q_,
           static_cast<std::size_t>(plan_.indexer_heads) * plan_.indexer_dim);
      dump("indexer_k_raw-" + std::to_string(ctx.layer), indexer_k_,
           plan_.indexer_dim);
    }
    head_rmsnorm_kernel<<<static_cast<int>(plan_.indexer_heads), 128, 0, stream_>>>(
        indexer_q_,
        reinterpret_cast<const float*>(device_weight(layer.attention.indexer_q_norm.tensor)),
        static_cast<int>(plan_.indexer_heads), static_cast<int>(plan_.indexer_dim),
        plan_.rms_epsilon);
    if (t + 1 == ctx.tokens.size())
      dump("indexer_q_normed-" + std::to_string(ctx.layer), indexer_q_,
           static_cast<std::size_t>(plan_.indexer_heads) * plan_.indexer_dim);
    const int indexer_rope_blocks = static_cast<int>(
        (plan_.indexer_heads * (plan_.rope_dims / 2) + 127) / 128);
    rope_partial_kernel<<<indexer_rope_blocks, 128, 0, stream_>>>(
        indexer_q_, static_cast<int>(plan_.indexer_heads),
        static_cast<int>(plan_.indexer_dim), static_cast<int>(plan_.rope_dims),
        static_cast<int>(position), plan_.rope_theta);
    if (t + 1 == ctx.tokens.size())
      dump("indexer_q-" + std::to_string(ctx.layer), indexer_q_,
           static_cast<std::size_t>(plan_.indexer_heads) * plan_.indexer_dim);

    append_kv(ctx.layer, ctx.seq, k_, v_, indexer_k_, position);

    const std::uint32_t seq_len = position + 1;
    const std::span<BlockTableEntry> table = blocks_.block_table(ctx.seq.id, ctx.layer);
    if (table.size() > block_table_capacity_) {
      if (block_table_device_ != nullptr) cudaFree(block_table_device_);
      block_table_capacity_ = static_cast<std::uint32_t>(table.size());
      CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&block_table_device_),
                            block_table_capacity_ * sizeof(BlockTableEntry)));
    }
    CUDA_CHECK(cudaMemcpyAsync(block_table_device_, table.data(),
                              table.size() * sizeof(BlockTableEntry),
                              cudaMemcpyHostToDevice, stream_));
    const IndexerSelection selection =
        select_blocks(ctx.layer, ctx.seq.id, seq_len, block_table_device_, indexer_q_);
    const std::uint32_t n_blocks = seq_len / kIndexerBlockTokens;
    if (t + 1 == ctx.tokens.size() && n_blocks > 0) {
      const std::string il = std::to_string(ctx.layer);
      dump("indexer_k-" + il, pooled_keys_,
           static_cast<std::size_t>(n_blocks) * plan_.indexer_dim);
      dump("indexer_score-" + il, indexer_scores_, n_blocks);
    }
    paged_sparse_attn(q_, table.data(), block_table_device_,
                      static_cast<std::uint32_t>(table.size()), selection,
                      layout_.gpu_pool, layout_.host_pool, layout_.gpu_block_bytes,
                      seq_len, plan_.q_heads, plan_.kv_heads, plan_.head_dim,
                      layout_.rows, attn_scratch_, attn_out_, stream_);

    if (t + 1 == ctx.tokens.size()) {
      dump("attn_pregate-" + std::to_string(ctx.layer), attn_out_, plan_.q_dim());
      dump("gate_sigmoid-" + std::to_string(ctx.layer), q_gate_, plan_.q_dim());
    }
    gate_attention_kernel<<<(q_heads * head_dim + kThreads - 1) / kThreads, kThreads, 0,
                            stream_>>>(attn_out_, q_gate_, q_heads * head_dim);
    if (t + 1 == ctx.tokens.size())
      dump("attn_gated-" + std::to_string(ctx.layer), attn_out_, plan_.q_dim());
    matvec(layer.attention.wo, attn_out_, block_out_);
    if (t + 1 == ctx.tokens.size())
      dump("attn_output-" + std::to_string(ctx.layer), block_out_, plan_.hidden_dim);
    hc_combine(residual, block_out_, inject_);
    selections.push_back(selection);
  }
  return selections;
}

void CudaLayerOps::run_moe(const CudaMoePlan& moe, const float* x) {
  matvec(moe.router, x, router_);
  moe_router_batch_kernel<<<1, kThreads, plan_.n_experts * sizeof(float), stream_>>>(
      router_, static_cast<int>(plan_.n_experts), static_cast<int>(plan_.top_k),
      expert_ids_, expert_scales_);

  // Routed experts: fused gate/up/silu + down per slot, ids kept on the device.
  launch_moe_stack(moe.gate_exps.tensor->quant_type, moe.up_exps.tensor->quant_type,
                   moe.down_exps.tensor->quant_type, device_weight(moe.gate_exps.tensor),
                   device_weight(moe.up_exps.tensor), device_weight(moe.down_exps.tensor),
                   x, expert_ids_, expert_gate_, expert_down_,
                   static_cast<int>(plan_.expert_ff), static_cast<int>(plan_.hidden_dim),
                   static_cast<int>(plan_.top_k), stream_);

  // Shared expert: the same batched kernels with one dense slot.
  launch_moe_stack(moe.gate_shared.tensor->quant_type, moe.up_shared.tensor->quant_type,
                   moe.down_shared.tensor->quant_type,
                   device_weight(moe.gate_shared.tensor),
                   device_weight(moe.up_shared.tensor),
                   device_weight(moe.down_shared.tensor), x, nullptr, shared_gate_,
                   shared_out_, static_cast<int>(plan_.shared_ff),
                   static_cast<int>(plan_.hidden_dim), 1, stream_);
  matvec(moe.router_shared, x, shared_scale_);

  moe_reduce_kernel<<<(static_cast<int>(plan_.hidden_dim) + kThreads - 1) / kThreads,
                      kThreads, 0, stream_>>>(
      moe_out_, expert_down_, expert_scales_, shared_out_, shared_scale_,
      static_cast<int>(plan_.hidden_dim), static_cast<int>(plan_.top_k));
}

void CudaLayerOps::moe_prefill(LayerContext& ctx) {
  const CudaLayerPlan& layer = plan_.layer(ctx.layer);
  const std::uint32_t count = static_cast<std::uint32_t>(ctx.tokens.size());
  const std::uint32_t hidden = plan_.hidden_dim;
  const std::uint32_t top_k = plan_.top_k;
  ensure_batch(count);
  hc_mix_batch(layer.ffn_hc, count);
  {
    const std::string il = std::to_string(ctx.layer);
    const std::int64_t last = count - 1;
    dump("hc_input_ffn-" + il, residual_ + last * plan_.hc_dim, plan_.hc_dim);
    dump("hc_norm-" + il, batch_.xn + last * plan_.hc_dim, plan_.hc_dim);
    dump("hc_gate-" + il, batch_.hc_gate + last * plan_.hc_dim, plan_.hc_dim);
    dump("hc_inject-" + il, batch_.inject + last * plan_.hc, plan_.hc);
    dump("hc_mixed-" + il, batch_.mixed + last * plan_.hidden_dim, plan_.hidden_dim);
  }

  matmul(layer.moe.router, batch_.mixed, batch_.router, count);
  moe_router_batch_kernel<<<count, kThreads, plan_.n_experts * sizeof(float), stream_>>>(
      batch_.router, static_cast<int>(plan_.n_experts), static_cast<int>(top_k),
      batch_.expert_ids, batch_.expert_scales);

  const int assignments = static_cast<int>(count * top_k);
  const int experts = static_cast<int>(plan_.n_experts);
  CUDA_CHECK(cudaMemsetAsync(batch_.expert_counts, 0, experts * sizeof(int), stream_));
  moe_count_assignments_kernel<<<(assignments + kThreads - 1) / kThreads, kThreads, 0,
                                 stream_>>>(batch_.expert_ids, assignments,
                                            batch_.expert_counts);
  moe_prefix_sum_kernel<<<1, 1, 0, stream_>>>(batch_.expert_counts,
                                              batch_.expert_offsets,
                                              batch_.expert_cursor, experts);
  moe_scatter_assignments_kernel<<<(assignments + kThreads - 1) / kThreads, kThreads, 0,
                                   stream_>>>(batch_.expert_ids, batch_.expert_cursor,
                                              batch_.assignments, assignments);
  const GgufType gate_type = layer.moe.gate_exps.tensor->quant_type;
  const GgufType up_type = layer.moe.up_exps.tensor->quant_type;
  if (gate_type == up_type) {
    launch_expert_rows_pair(
        gate_type, device_weight(layer.moe.gate_exps.tensor),
        device_weight(layer.moe.up_exps.tensor), batch_.mixed, batch_.expert_counts,
        batch_.expert_offsets, batch_.assignments, batch_.expert_gate, experts,
        static_cast<int>(plan_.expert_ff), static_cast<int>(hidden),
        static_cast<int>(top_k), stream_);
  } else {
    launch_expert_rows(gate_type, device_weight(layer.moe.gate_exps.tensor),
                       batch_.mixed, batch_.expert_counts, batch_.expert_offsets,
                       batch_.assignments, batch_.expert_gate, experts,
                       static_cast<int>(plan_.expert_ff), static_cast<int>(hidden),
                       static_cast<int>(top_k), false, stream_);
    launch_expert_rows(up_type, device_weight(layer.moe.up_exps.tensor), batch_.mixed,
                       batch_.expert_counts, batch_.expert_offsets,
                       batch_.assignments, batch_.expert_gate, experts,
                       static_cast<int>(plan_.expert_ff), static_cast<int>(hidden),
                       static_cast<int>(top_k), true, stream_);
  }
  launch_expert_down(layer.moe.down_exps.tensor->quant_type,
                     device_weight(layer.moe.down_exps.tensor), batch_.expert_gate,
                     batch_.expert_counts, batch_.expert_offsets, batch_.assignments,
                     batch_.expert_down, experts, static_cast<int>(hidden),
                     static_cast<int>(plan_.expert_ff), stream_);

  // Shared expert: one dense slot for every token, so it runs as matmuls.
  matmul(layer.moe.gate_shared, batch_.mixed, batch_.shared_gate, count);
  matmul(layer.moe.up_shared, batch_.mixed, batch_.shared_out, count, hidden);
  silu_multiply_batch_kernel<<<dim3((plan_.shared_ff + kThreads - 1) / kThreads, count),
                               kThreads, 0, stream_>>>(
      batch_.shared_gate, batch_.shared_out, static_cast<int>(hidden),
      static_cast<int>(plan_.shared_ff));
  matmul(layer.moe.down_shared, batch_.shared_gate, batch_.shared_out, count);
  matmul(layer.moe.router_shared, batch_.mixed, batch_.shared_scale, count);

  moe_reduce_batch_kernel<<<dim3((hidden + kThreads - 1) / kThreads, count), kThreads, 0,
                            stream_>>>(batch_.moe_out, batch_.expert_down,
                                       batch_.expert_scales, batch_.shared_out,
                                       batch_.shared_scale, static_cast<int>(hidden),
                                       static_cast<int>(top_k));
  hc_combine_batch(count, batch_.moe_out);

  if (debug_once_) {
    const std::string il = std::to_string(ctx.layer);
    const std::int64_t last = count - 1;
    dump("ffn_moe_logits-" + il, batch_.router + last * plan_.n_experts, plan_.n_experts);
    dump("ffn_moe_weights-" + il, batch_.expert_scales + last * top_k, top_k);
    dump("ffn_moe_plus_shexp-" + il, batch_.moe_out + last * hidden, hidden);
    dump("ffn_shexp-" + il, batch_.shared_out + last * hidden, hidden);
    dump("shared_expert_gate-" + il, batch_.shared_scale + last, 1);
    dump("ffn_out-" + il, batch_.moe_out + last * hidden, hidden);
    dump("l_last-" + il, residual_ + last * plan_.hc_dim, plan_.hc_dim);
  }
}

void CudaLayerOps::moe(LayerContext& ctx) {
  if (!ctx.decode && batched_prefill(ctx.tokens.size())) {
    moe_prefill(ctx);
    return;
  }
  const CudaLayerPlan& layer = plan_.layer(ctx.layer);
  for (std::size_t t = 0; t < ctx.tokens.size(); ++t) {
    float* residual = residual_ + t * plan_.hc_dim;
    if (t + 1 == ctx.tokens.size())
      dump("hc_input_ffn-" + std::to_string(ctx.layer), residual, plan_.hc_dim);
    hc_mix(layer.ffn_hc, residual, mixed_, inject_);
    if (t + 1 == ctx.tokens.size()) {
      dump("hc_norm-" + std::to_string(ctx.layer), xn_, plan_.hc_dim);
      dump("hc_gate-" + std::to_string(ctx.layer), hc_gate_, plan_.hc_dim);
      dump("hc_inject-" + std::to_string(ctx.layer), inject_, plan_.hc);
      dump("hc_mixed-" + std::to_string(ctx.layer), mixed_, plan_.hidden_dim);
    }
    run_moe(layer.moe, mixed_);
    if (t + 1 == ctx.tokens.size()) {
      const std::string il = std::to_string(ctx.layer);
      dump("ffn_moe_logits-" + il, router_, plan_.n_experts);
      dump("ffn_moe_weights-" + il, expert_scales_, plan_.top_k);
      // moe_out_ is already the routed sum plus the gated shared expert.
      dump("ffn_moe_plus_shexp-" + il, moe_out_, plan_.hidden_dim);
      dump("ffn_shexp-" + il, shared_out_, plan_.hidden_dim);
      dump("shared_expert_gate-" + il, shared_scale_, 1);
    }
    if (t + 1 == ctx.tokens.size())
      dump("ffn_out-" + std::to_string(ctx.layer), moe_out_, plan_.hidden_dim);
    hc_combine(residual, moe_out_, inject_);
    if (t + 1 == ctx.tokens.size())
      dump("l_last-" + std::to_string(ctx.layer), residual, plan_.hc_dim);
  }
}

void CudaLayerOps::lm_head(Sequence& seq, TokenId last_token,
                           std::vector<float>& logits) {
  (void)seq;
  (void)last_token;
  const std::uint32_t index = tokens_in_step_ == 0 ? 0 : tokens_in_step_ - 1;
  float* residual = residual_ + index * plan_.hc_dim;
  hc_mix(plan_.output_hc, residual, mixed_, nullptr);
  matvec(plan_.output, mixed_, logits_);
  dump("result_norm", mixed_, plan_.hidden_dim);
  dump("result_output", logits_, plan_.vocab_size);
  debug_once_ = false;
  logits.resize(plan_.vocab_size);
  CUDA_CHECK(cudaMemcpy(logits.data(), logits_, plan_.vocab_size * sizeof(float),
                        cudaMemcpyDeviceToHost));
}

void CudaLayerOps::release_sequence_state(SeqId seq, GdnStateHandle handle) {
  if (handle.valid()) state_pool_.free(handle);
  if (const auto it = ple_history_device_.find(seq); it != ple_history_device_.end()) {
    cudaFree(it->second);
    ple_history_device_.erase(it);
  }
  ple_recent_.erase(seq);
}

std::unique_ptr<LayerOps> make_cuda_layer_ops(const LoadedModel& model,
                                             GdnStatePool& state_pool,
                                             BlockManager& blocks,
                                             const PagedKvLayout& layout) {
  return std::make_unique<CudaLayerOps>(build_cuda_model_plan(model), model.tensors(),
                                       state_pool, blocks, layout);
}

}  // namespace engine
