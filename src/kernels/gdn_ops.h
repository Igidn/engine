#pragma once

// Gated DeltaNet state update shared by the prefill/decode kernels and their
// host reference. The recurrent state of one head is a [dk, dv] matrix S;
// one token with keys k, values v, gate beta and decay a updates it as
//
//   S <- a * S + beta * outer(k, v - a * S^T k)
//
// (the delta rule with decay). The convolution state is a rolling window and
// is not touched here.
//
// Kernel input layout per token: for each GDN layer in ascending order,
//   k      [num_heads][head_dim_k]
//   v      [num_heads][head_dim_v]
//   beta   [num_heads]
//   decay  [num_heads]
// packed contiguously; gdn_token_input_floats() is the per-token total.
// The state blob is a float view of GdnStateLayout's per-sequence allocation
// (byte offsets / sizeof(float)).

#include <cstddef>
#include <cstdint>
#include <vector>

#include "core/contracts.h"

namespace engine {

inline std::size_t gdn_token_input_floats(const GdnStateLayout& layout) {
  std::size_t total = 0;
  for (const GdnLayerLayout& layer : layout.layers)
    total += static_cast<std::size_t>(layer.num_heads) *
             (layer.head_dim_k + layer.head_dim_v + 2);
  return total;
}

// Host reference for one head, one token. state points at that head's
// [dk, dv] matrix.
inline void gdn_reference_head(const GdnLayerLayout& layer, float* state,
                               const float* k, const float* v, float beta,
                               float decay) {
  const int dk = static_cast<int>(layer.head_dim_k);
  const int dv = static_cast<int>(layer.head_dim_v);
  std::vector<float> delta(static_cast<std::size_t>(dv), 0.0f);
  for (int i = 0; i < dk; ++i)
    for (int j = 0; j < dv; ++j) state[i * dv + j] *= decay;
  for (int j = 0; j < dv; ++j) {
    float prediction = 0.0f;
    for (int i = 0; i < dk; ++i) prediction += k[i] * state[i * dv + j];
    delta[j] = v[j] - prediction;
  }
  for (int i = 0; i < dk; ++i)
    for (int j = 0; j < dv; ++j) state[i * dv + j] += beta * k[i] * delta[j];
}

// Host reference over every GDN layer for one token's packed input.
inline void gdn_reference_token(const GdnStateLayout& layout, float* state,
                                const float* token_input) {
  const float* cursor = token_input;
  for (const GdnLayerLayout& layer : layout.layers) {
    const std::size_t heads = layer.num_heads;
    const std::size_t dk = layer.head_dim_k;
    const std::size_t dv = layer.head_dim_v;
    float* layer_state =
        state + layout.offset_of(layer.layer).value_or(0) / sizeof(float);
    const float* k = cursor;
    const float* v = k + heads * dk;
    const float* beta = v + heads * dv;
    const float* decay = beta + heads;
    for (std::size_t head = 0; head < heads; ++head) {
      gdn_reference_head(layer, layer_state + head * dk * dv, k + head * dk,
                         v + head * dv, beta[head], decay[head]);
    }
    cursor = decay + heads;
  }
}

// Host reference over a chunk of packed token inputs.
inline void gdn_reference_chunk(const GdnStateLayout& layout, float* state,
                                const float* chunk_input, std::uint32_t chunk_len) {
  const std::size_t stride = gdn_token_input_floats(layout);
  for (std::uint32_t token = 0; token < chunk_len; ++token)
    gdn_reference_token(layout, state, chunk_input + token * stride);
}

// Device wrappers (cudaStream_t as an opaque pointer), implemented in
// src/kernels/gdn_prefill.cu and gdn_decode.cu.
void gdn_prefill_chunk(const GdnStateLayout& layout, std::uint8_t* state_ptr,
                       const float* chunk_input, std::uint32_t chunk_len,
                       void* stream);
void gdn_decode_step(const GdnStateLayout& layout, std::uint8_t* state_ptr,
                     const float* token_input, void* stream);

// One layer only: `state_ptr` is the per-sequence state blob and
// state_offset_bytes the layer's byte offset inside it. The executor
// dispatches layer by layer, so it uses these instead of the whole-layout
// wrappers above.
void gdn_layer_chunk(const GdnLayerLayout& layer, std::uint64_t state_offset_bytes,
                     std::uint8_t* state_ptr, const float* chunk_input,
                     std::uint32_t chunk_len, void* stream);
void gdn_layer_step(const GdnLayerLayout& layer, std::uint64_t state_offset_bytes,
                    std::uint8_t* state_ptr, const float* token_input, void* stream);

}  // namespace engine
