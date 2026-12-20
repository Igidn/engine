#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "core/contracts.h"
#include "core/sequence.h"
#include "model/model_desc.h"

namespace engine {

// Per-layer GDN dimensions used to size the recurrent and convolution state.
// The Qwen4 GDN shape is not in ModelDesc itself, so callers pass the exact
// numbers (from the model inventory) or use the ModelDesc-derived defaults.
struct GdnModelDims {
  std::uint32_t num_heads = 0;
  std::uint32_t head_dim_k = 0;
  std::uint32_t head_dim_v = 0;
  std::uint32_t conv_channels = 0;
  std::uint32_t conv_kernel_taps = 0;
  std::uint32_t alignment_bytes = 256;
};

// Plausible dims from the architecture inventory alone; exact values must
// come from the GGUF metadata when it is available.
GdnModelDims derive_gdn_dims(const ModelDesc& desc);

// Fills one GdnLayerLayout per GDN layer (ascending layer order), state in
// fp32: recurrent = heads * dim_k * dim_v, conv = channels * (taps - 1).
GdnStateLayout compute_layout(const ModelDesc& desc, const GdnModelDims& dims);
GdnStateLayout compute_layout(const ModelDesc& desc);

// Per-sequence pool stride: state_bytes_per_seq() rounded up to the largest
// layer alignment. The arena must hold capacity * stride.
std::uint64_t gdn_state_stride(const GdnStateLayout& layout);

// Copies state bytes between the pool arena and host snapshots. A null
// function pointer means memcpy, which is valid for host-accessible arenas
// (host memory or pinned mapped memory); a device-resident arena supplies
// cudaMemcpy-based callbacks.
struct GdnStateCopyOps {
  void (*to_host)(void* dst, const void* src, std::size_t bytes, void* user) = nullptr;
  void (*from_host)(void* dst, const void* src, std::size_t bytes, void* user) = nullptr;
  void* user = nullptr;
};

// Fixed-size per-sequence GDN state pool over an externally owned arena
// (device-resident in production, host memory in tests). Handles carry a
// generation so stale handles are rejected after reuse. The arena must
// outlive the pool.
class GdnStatePool {
 public:
  struct HostSnapshot {
    SeqId seq = kInvalidSeqId;
    std::vector<std::uint8_t> bytes;
  };

  // Throws std::invalid_argument when the layout is empty, the arena is not
  // large enough for `capacity` sequences, or `capacity` is zero.
  GdnStatePool(std::uint8_t* arena, std::uint64_t arena_bytes, std::size_t capacity,
               GdnStateLayout layout, GdnStateCopyOps copy_ops = {});

  // Returns an invalid handle when seq is invalid, already owns state, or
  // the pool is exhausted.
  GdnStateHandle alloc(SeqId seq);
  bool free(GdnStateHandle handle);

  std::uint8_t* state_ptr(GdnStateHandle handle);
  const std::uint8_t* state_ptr(GdnStateHandle handle) const;
  SeqId owner(GdnStateHandle handle) const;

  HostSnapshot snapshot_to_host(GdnStateHandle handle) const;
  bool restore(GdnStateHandle handle, const HostSnapshot& snapshot);

  const GdnStateLayout& layout() const { return layout_; }
  std::uint64_t state_bytes_per_seq() const { return stride_; }
  std::size_t capacity() const { return capacity_; }
  std::size_t in_use() const { return in_use_; }

 private:
  struct Slot {
    SeqId seq = kInvalidSeqId;
    std::uint32_t generation = 1;
    bool used = false;
  };

  bool valid(GdnStateHandle handle) const;
  std::uint8_t* slot_bytes(std::size_t index) const;
  void copy_to_host(void* dst, const void* src, std::size_t bytes) const;
  void copy_from_host(void* dst, const void* src, std::size_t bytes) const;

  std::uint8_t* arena_ = nullptr;
  std::uint64_t stride_ = 0;
  std::size_t capacity_ = 0;
  std::size_t in_use_ = 0;
  GdnStateLayout layout_;
  GdnStateCopyOps copy_ops_;
  std::vector<Slot> slots_;
  std::vector<std::uint32_t> free_slots_;
};

}  // namespace engine
