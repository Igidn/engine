#include "state/gdn_state_pool.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace engine {
namespace {

std::uint64_t round_up(std::uint64_t value, std::uint64_t alignment) {
  if (alignment <= 1) return value;
  return (value + alignment - 1) / alignment * alignment;
}

constexpr std::uint64_t kFp32Bytes = sizeof(float);

}  // namespace

GdnModelDims derive_gdn_dims(const ModelDesc& desc) {
  GdnModelDims dims;
  const std::uint32_t value_heads = desc.ssm_value_heads != 0 ? desc.ssm_value_heads
                                                              : (desc.kv_heads != 0 ? desc.kv_heads : 1);
  const std::uint32_t key_heads = desc.ssm_key_heads != 0 ? desc.ssm_key_heads : 1;
  const std::uint32_t state = desc.ssm_state_size != 0 ? desc.ssm_state_size : desc.head_dim;
  dims.num_heads = value_heads;
  dims.head_dim_k = state;
  dims.head_dim_v = state;
  dims.conv_channels = 2 * key_heads * state + value_heads * state;
  dims.conv_kernel_taps = desc.ssm_conv_kernel != 0 ? desc.ssm_conv_kernel : 4;
  dims.alignment_bytes = 256;
  return dims;
}

GdnStateLayout compute_layout(const ModelDesc& desc, const GdnModelDims& dims) {
  if (dims.num_heads == 0 || dims.head_dim_k == 0 || dims.head_dim_v == 0)
    throw std::invalid_argument("compute_layout: zero GDN head dimensions");
  if (dims.conv_channels == 0 || dims.conv_kernel_taps < 2)
    throw std::invalid_argument("compute_layout: invalid convolution state dims");

  GdnStateLayout layout;
  layout.layers.reserve(desc.gdn_layers.size());
  for (const LayerId layer : desc.gdn_layers) {
    GdnLayerLayout entry;
    entry.layer = layer;
    entry.num_heads = dims.num_heads;
    entry.head_dim_k = dims.head_dim_k;
    entry.head_dim_v = dims.head_dim_v;
    entry.conv_channels = dims.conv_channels;
    entry.conv_kernel_taps = dims.conv_kernel_taps;
    entry.recurrent_state_bytes = static_cast<std::uint64_t>(dims.num_heads) *
                                  dims.head_dim_k * dims.head_dim_v * kFp32Bytes;
    entry.conv_state_bytes = static_cast<std::uint64_t>(dims.conv_channels) *
                             (dims.conv_kernel_taps - 1) * kFp32Bytes;
    entry.alignment_bytes = dims.alignment_bytes;
    layout.layers.push_back(entry);
  }
  return layout;
}

GdnStateLayout compute_layout(const ModelDesc& desc) {
  return compute_layout(desc, derive_gdn_dims(desc));
}

std::uint64_t gdn_state_stride(const GdnStateLayout& layout) {
  std::uint64_t alignment = 1;
  for (const GdnLayerLayout& layer : layout.layers)
    alignment = std::max<std::uint64_t>(
        alignment, layer.alignment_bytes <= 1 ? 1u : layer.alignment_bytes);
  return round_up(layout.state_bytes_per_seq(), alignment);
}

GdnStatePool::GdnStatePool(std::uint8_t* arena, std::uint64_t arena_bytes,
                           std::size_t capacity, GdnStateLayout layout,
                           GdnStateCopyOps copy_ops)
    : arena_(arena),
      layout_(std::move(layout)),
      copy_ops_(copy_ops) {
  if (arena == nullptr) throw std::invalid_argument("GdnStatePool: null arena");
  if (capacity == 0) throw std::invalid_argument("GdnStatePool: zero capacity");
  if (layout_.empty()) throw std::invalid_argument("GdnStatePool: empty layout");

  stride_ = gdn_state_stride(layout_);
  if (stride_ == 0) throw std::invalid_argument("GdnStatePool: zero state per sequence");
  if (arena_bytes < static_cast<std::uint64_t>(capacity) * stride_)
    throw std::invalid_argument("GdnStatePool: arena too small for capacity");

  capacity_ = capacity;
  slots_.resize(capacity_);
  free_slots_.reserve(capacity_);
  for (std::size_t i = capacity_; i > 0; --i)
    free_slots_.push_back(static_cast<std::uint32_t>(i - 1));
}

bool GdnStatePool::valid(GdnStateHandle handle) const {
  if (!handle.valid()) return false;
  const auto index = static_cast<std::size_t>(handle.value >> 32);
  const auto generation = static_cast<std::uint32_t>(handle.value & 0xffffffffu);
  if (index >= slots_.size()) return false;
  const Slot& slot = slots_[index];
  return slot.used && slot.generation == generation;
}

std::uint8_t* GdnStatePool::slot_bytes(std::size_t index) const {
  return arena_ + index * stride_;
}

GdnStateHandle GdnStatePool::alloc(SeqId seq) {
  if (seq == kInvalidSeqId || free_slots_.empty()) return GdnStateHandle::invalid();
  for (const Slot& slot : slots_) {
    if (slot.used && slot.seq == seq) return GdnStateHandle::invalid();
  }
  const std::uint32_t index = free_slots_.back();
  free_slots_.pop_back();
  Slot& slot = slots_[index];
  slot.seq = seq;
  slot.used = true;
  ++in_use_;
  if (copy_ops_.from_host != nullptr) {
    const std::vector<std::uint8_t> zeros(static_cast<std::size_t>(stride_), 0);
    copy_from_host(slot_bytes(index), zeros.data(), zeros.size());
  } else {
    std::memset(slot_bytes(index), 0, static_cast<std::size_t>(stride_));
  }
  return GdnStateHandle{(static_cast<std::uint64_t>(index) << 32) | slot.generation};
}

bool GdnStatePool::free(GdnStateHandle handle) {
  if (!valid(handle)) return false;
  const auto index = static_cast<std::size_t>(handle.value >> 32);
  Slot& slot = slots_[index];
  slot.used = false;
  slot.seq = kInvalidSeqId;
  ++slot.generation;
  if (slot.generation == 0) slot.generation = 1;
  free_slots_.push_back(static_cast<std::uint32_t>(index));
  --in_use_;
  return true;
}

std::uint8_t* GdnStatePool::state_ptr(GdnStateHandle handle) {
  return valid(handle) ? slot_bytes(static_cast<std::size_t>(handle.value >> 32)) : nullptr;
}

const std::uint8_t* GdnStatePool::state_ptr(GdnStateHandle handle) const {
  return valid(handle) ? slot_bytes(static_cast<std::size_t>(handle.value >> 32)) : nullptr;
}

SeqId GdnStatePool::owner(GdnStateHandle handle) const {
  return valid(handle) ? slots_[static_cast<std::size_t>(handle.value >> 32)].seq
                        : kInvalidSeqId;
}

void GdnStatePool::copy_to_host(void* dst, const void* src, std::size_t bytes) const {
  if (copy_ops_.to_host != nullptr) {
    copy_ops_.to_host(dst, src, bytes, copy_ops_.user);
    return;
  }
  std::memcpy(dst, src, bytes);
}

void GdnStatePool::copy_from_host(void* dst, const void* src, std::size_t bytes) const {
  if (copy_ops_.from_host != nullptr) {
    copy_ops_.from_host(dst, src, bytes, copy_ops_.user);
    return;
  }
  std::memcpy(dst, src, bytes);
}

GdnStatePool::HostSnapshot GdnStatePool::snapshot_to_host(GdnStateHandle handle) const {
  HostSnapshot snapshot;
  if (!valid(handle)) return snapshot;
  snapshot.seq = owner(handle);
  snapshot.bytes.resize(static_cast<std::size_t>(stride_));
  copy_to_host(snapshot.bytes.data(), state_ptr(handle), snapshot.bytes.size());
  return snapshot;
}

bool GdnStatePool::restore(GdnStateHandle handle, const HostSnapshot& snapshot) {
  if (!valid(handle)) return false;
  if (snapshot.bytes.size() != stride_) return false;
  copy_from_host(state_ptr(handle), snapshot.bytes.data(), snapshot.bytes.size());
  return true;
}

}  // namespace engine
