#include "kv/paged_kv_accessor.h"

#include <stdexcept>

namespace engine {

PagedKvAccessor::PagedKvAccessor(BlockManager& manager, PagedKvLayout layout)
    : manager_(manager), layout_(layout) {
  if (layout_.gpu_pool == nullptr || layout_.gpu_block_bytes == 0)
    throw std::invalid_argument("PagedKvAccessor: incomplete GPU pool layout");
  if (layout_.host_pool != nullptr && layout_.host_block_bytes == 0)
    throw std::invalid_argument("PagedKvAccessor: host pool without a block size");
}

std::span<const BlockTableEntry> PagedKvAccessor::entries_for_layer(
    const Sequence& seq, LayerId layer) const {
  return manager_.block_table(seq.id, layer);
}

const std::uint8_t* PagedKvAccessor::block_data(LayerId layer,
                                                const BlockTableEntry& entry) const {
  (void)layer;
  if (!entry.allocated()) return nullptr;
  switch (entry.tier) {
    case BlockTier::Gpu:
      return layout_.gpu_pool + entry.physical_slot * layout_.gpu_block_bytes;
    case BlockTier::Host:
      if (layout_.host_pool == nullptr) return nullptr;
      return layout_.host_pool + entry.physical_slot * layout_.host_block_bytes;
    default: return nullptr;
  }
}

bool PagedKvAccessor::is_resident_at_attention(const BlockTableEntry& entry) const {
  if (!entry.allocated()) return false;
  if (entry.tier == BlockTier::Gpu) return true;
  return entry.tier == BlockTier::Host && layout_.host_pool != nullptr;
}

}  // namespace engine
