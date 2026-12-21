#pragma once

#include <cstdint>
#include <span>

#include "core/contracts.h"
#include "core/sequence.h"
#include "kv/block_manager.h"
#include "kv/kv_row.h"

namespace engine {

// Address space of the tiered KV pools as seen by the attention kernels.
struct PagedKvLayout {
  std::uint8_t* gpu_pool = nullptr;
  std::uint64_t gpu_block_bytes = 0;
  // Mapped pinned host tier; null when zero-copy reads are unavailable.
  std::uint8_t* host_pool = nullptr;
  std::uint64_t host_block_bytes = 0;
  // Token row format inside every block (same in both tiers).
  KvRowLayout rows;
};

// KvAccessor over a BlockManager's block tables: entries come from the
// manager, addresses from the pool layout, and a host-tier block is only
// resident-at-attention when the host pool is mapped.
class PagedKvAccessor final : public KvAccessor {
 public:
  PagedKvAccessor(BlockManager& manager, PagedKvLayout layout);

  std::span<const BlockTableEntry> entries_for_layer(const Sequence& seq,
                                                     LayerId layer) const override;
  const std::uint8_t* block_data(LayerId layer,
                                 const BlockTableEntry& entry) const override;
  bool is_resident_at_attention(const BlockTableEntry& entry) const override;

  const PagedKvLayout& layout() const { return layout_; }

 private:
  BlockManager& manager_;
  PagedKvLayout layout_;
};

}  // namespace engine
