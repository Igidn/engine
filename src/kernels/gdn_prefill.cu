// GDN recurrent state update on the GPU: one block per (layer, head), the
// token loop runs inside the block. The sm70 path is the reference
// recurrence (no tensor cores, warp-cooperative fp32 math).

#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>

#include "kernels/gdn_ops.h"

namespace engine {
namespace {

__global__ void gdn_layer_kernel(float* state, const float* input, int tokens,
                                 int heads, int dk, int dv, int token_stride,
                                 int layer_input_offset) {
  const int head = blockIdx.x;
  float* matrix = state + static_cast<std::size_t>(head) * dk * dv;
  extern __shared__ float shared[];
  float* k_shared = shared;
  float* delta = shared + dk;

  for (int token = 0; token < tokens; ++token) {
    const float* in =
        input + static_cast<std::int64_t>(token) * token_stride + layer_input_offset;
    const float* k = in + head * dk;
    const float* v = in + heads * dk + head * dv;
    const float beta = in[heads * (dk + dv) + head];
    const float decay = in[heads * (dk + dv) + heads + head];

    for (int i = threadIdx.x; i < dk; i += blockDim.x) k_shared[i] = k[i];
    __syncthreads();

    for (int j = threadIdx.x; j < dv; j += blockDim.x) {
      float prediction = 0.0f;
      for (int i = 0; i < dk; ++i) prediction += k_shared[i] * matrix[i * dv + j];
      delta[j] = v[j] - decay * prediction;
    }
    __syncthreads();

    for (int index = threadIdx.x; index < dk * dv; index += blockDim.x) {
      const int i = index / dv;
      const int j = index % dv;
      matrix[index] = decay * matrix[index] + beta * k_shared[i] * delta[j];
    }
    __syncthreads();
  }
}

void launch_layer(const GdnLayerLayout& layer, std::uint64_t state_offset_bytes,
                  std::uint8_t* state_ptr, const float* chunk_input,
                  std::uint32_t chunk_len, int token_stride, int layer_input_offset,
                  cudaStream_t stream) {
  auto* state = reinterpret_cast<float*>(state_ptr);
  float* layer_state = state + state_offset_bytes / sizeof(float);
  const int shared_bytes =
      static_cast<int>((layer.head_dim_k + layer.head_dim_v) * sizeof(float));
  gdn_layer_kernel<<<layer.num_heads, 128, shared_bytes, stream>>>(
      layer_state, chunk_input, static_cast<int>(chunk_len),
      static_cast<int>(layer.num_heads), static_cast<int>(layer.head_dim_k),
      static_cast<int>(layer.head_dim_v), token_stride, layer_input_offset);
}

}  // namespace

void gdn_prefill_chunk(const GdnStateLayout& layout, std::uint8_t* state_ptr,
                       const float* chunk_input, std::uint32_t chunk_len,
                       void* stream) {
  if (layout.empty() || chunk_len == 0) return;
  if (state_ptr == nullptr || chunk_input == nullptr)
    throw std::invalid_argument("gdn_prefill_chunk: null buffer");

  const auto token_stride = static_cast<int>(gdn_token_input_floats(layout));
  int layer_input_offset = 0;
  for (const GdnLayerLayout& layer : layout.layers) {
    const std::uint64_t state_offset = layout.offset_of(layer.layer).value_or(0);
    launch_layer(layer, state_offset, state_ptr, chunk_input, chunk_len,
                 token_stride, layer_input_offset, static_cast<cudaStream_t>(stream));
    layer_input_offset += static_cast<int>(
        layer.num_heads * (layer.head_dim_k + layer.head_dim_v + 2));
  }
}

void gdn_layer_chunk(const GdnLayerLayout& layer, std::uint64_t state_offset_bytes,
                     std::uint8_t* state_ptr, const float* chunk_input,
                     std::uint32_t chunk_len, void* stream) {
  if (chunk_len == 0) return;
  if (state_ptr == nullptr || chunk_input == nullptr)
    throw std::invalid_argument("gdn_layer_chunk: null buffer");
  const auto token_stride = static_cast<int>(
      layer.num_heads * (layer.head_dim_k + layer.head_dim_v + 2));
  launch_layer(layer, state_offset_bytes, state_ptr, chunk_input, chunk_len,
               token_stride, 0, static_cast<cudaStream_t>(stream));
}

void gdn_layer_step(const GdnLayerLayout& layer, std::uint64_t state_offset_bytes,
                    std::uint8_t* state_ptr, const float* token_input, void* stream) {
  gdn_layer_chunk(layer, state_offset_bytes, state_ptr, token_input, 1, stream);
}

}  // namespace engine
