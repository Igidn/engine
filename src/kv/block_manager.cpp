#include "kv/block_manager.h"

#include <algorithm>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

namespace engine {

struct BlockManager::Impl {
  struct BlockRef {
    SeqId seq;
    LayerId layer;
    LogicalBlockId logical;
  };

  struct PhysicalBlock {
    BlockTier tier = BlockTier::None;
    PhysicalSlot slot = kInvalidPhysicalSlot;
    std::uint32_t refcount = 0;
    std::uint32_t pin_count = 0;
    bool dirty = false;
    std::uint64_t last_use = 0;
    std::vector<BlockRef> refs;
  };

  Config config;
  IBlockStore* store = nullptr;
  std::uint64_t transport_blocks = 1;

  std::vector<PhysicalBlock> blocks;
  std::vector<BlockId> free_block_ids;
  std::vector<PhysicalSlot> free_gpu;
  std::vector<PhysicalSlot> free_host;
  std::map<SeqId, std::map<LayerId, BlockTable>> tables;
  std::map<SeqId, std::set<BlockId>> pinned;
  std::uint64_t clock = 0;

  BlockTableEntry* entry(SeqId seq, LayerId layer, LogicalBlockId logical) {
    const auto seq_it = tables.find(seq);
    if (seq_it == tables.end()) return nullptr;
    const auto layer_it = seq_it->second.find(layer);
    if (layer_it == seq_it->second.end()) return nullptr;
    auto& entries = layer_it->second.entries;
    return logical < entries.size() ? &entries[logical] : nullptr;
  }

  const BlockTableEntry* entry(SeqId seq, LayerId layer, LogicalBlockId logical) const {
    const auto seq_it = tables.find(seq);
    if (seq_it == tables.end()) return nullptr;
    const auto layer_it = seq_it->second.find(layer);
    if (layer_it == seq_it->second.end()) return nullptr;
    const auto& entries = layer_it->second.entries;
    return logical < entries.size() ? &entries[logical] : nullptr;
  }

  std::optional<BlockId> physical_of(BlockTier tier, PhysicalSlot slot) const {
    if (slot == kInvalidPhysicalSlot || tier == BlockTier::None) return std::nullopt;
    for (BlockId id = 0; id < blocks.size(); ++id) {
      if (blocks[id].tier == tier && blocks[id].slot == slot) return id;
    }
    return std::nullopt;
  }

  void update_refs(BlockId id) {
    const PhysicalBlock& block = blocks[id];
    for (const BlockRef& ref : block.refs) {
      if (ref.seq == kInvalidSeqId) continue;  // cache-held reference
      if (BlockTableEntry* table_entry = entry(ref.seq, ref.layer, ref.logical)) {
        table_entry->tier = block.tier;
        table_entry->physical_slot = block.slot;
        table_entry->refcount = block.refcount;
        table_entry->dirty = block.dirty;
      }
    }
  }

  bool transfer(PhysicalSlot gpu_slot, PhysicalSlot host_slot, bool to_gpu) {
    std::vector<FetchRequest> requests(static_cast<std::size_t>(transport_blocks));
    for (std::size_t i = 0; i < requests.size(); ++i) {
      FetchRequest& request = requests[i];
      request.block_id = host_slot * transport_blocks + i;
      request.gpu_addr =
          config.gpu_pool + gpu_slot * config.block_bytes + i * kFetchBlockBytes;
      request.host_addr = nullptr;
    }
    if (to_gpu) {
      store->submit(requests);
    } else {
      store->demote(requests);
    }
    store->finish(requests);
    return std::all_of(requests.begin(), requests.end(), [](const FetchRequest& request) {
      return request.status == FetchStatus::Done;
    });
  }

  void release_physical(BlockId id) {
    PhysicalBlock& block = blocks[id];
    if (block.tier == BlockTier::Gpu) free_gpu.push_back(block.slot);
    if (block.tier == BlockTier::Host) free_host.push_back(block.slot);
    block = PhysicalBlock{};
    free_block_ids.push_back(id);
  }

  std::optional<BlockId> acquire() {
    if (free_gpu.empty()) evict_one();
    BlockTier tier = BlockTier::None;
    PhysicalSlot slot = kInvalidPhysicalSlot;
    if (!free_gpu.empty()) {
      slot = free_gpu.back();
      free_gpu.pop_back();
      tier = BlockTier::Gpu;
    } else if (!free_host.empty()) {
      slot = free_host.back();
      free_host.pop_back();
      tier = BlockTier::Host;
    } else {
      return std::nullopt;
    }

    BlockId id = 0;
    if (!free_block_ids.empty()) {
      id = free_block_ids.back();
      free_block_ids.pop_back();
    } else {
      id = blocks.size();
      blocks.emplace_back();
    }
    PhysicalBlock& block = blocks[id];
    block = PhysicalBlock{};
    block.tier = tier;
    block.slot = slot;
    block.last_use = clock++;
    return id;
  }

  bool evict_one() {
    if (free_host.empty()) return false;
    BlockId victim = kInvalidBlockId;
    for (BlockId id = 0; id < blocks.size(); ++id) {
      const PhysicalBlock& block = blocks[id];
      if (block.tier != BlockTier::Gpu || block.pin_count != 0 || block.refcount == 0)
        continue;
      if (victim == kInvalidBlockId || block.last_use < blocks[victim].last_use)
        victim = id;
    }
    if (victim == kInvalidBlockId) return false;

    PhysicalBlock& block = blocks[victim];
    const PhysicalSlot gpu_slot = block.slot;
    const PhysicalSlot host_slot = free_host.back();
    if (!transfer(gpu_slot, host_slot, false)) return false;
    free_host.pop_back();
    free_gpu.push_back(gpu_slot);
    block.tier = BlockTier::Host;
    block.slot = host_slot;
    block.dirty = false;
    block.last_use = clock++;
    update_refs(victim);
    return true;
  }
};

BlockManager::BlockManager(const Config& config, IBlockStore& store)
    : impl_(std::make_unique<Impl>()) {
  if (config.gpu_blocks == 0 || config.host_blocks == 0)
    throw std::invalid_argument("BlockManager: both tiers must have capacity");
  if (config.gpu_pool == nullptr)
    throw std::invalid_argument("BlockManager: null GPU pool");
  if (config.block_bytes == 0 || config.block_bytes % kFetchBlockBytes != 0)
    throw std::invalid_argument("BlockManager: block size must be a multiple of the transport unit");

  impl_->config = config;
  impl_->store = &store;
  impl_->transport_blocks = config.block_bytes / kFetchBlockBytes;
  impl_->free_gpu.reserve(config.gpu_blocks);
  for (std::uint32_t slot = 0; slot < config.gpu_blocks; ++slot)
    impl_->free_gpu.push_back(slot);
  impl_->free_host.reserve(config.host_blocks);
  for (std::uint32_t slot = 0; slot < config.host_blocks; ++slot)
    impl_->free_host.push_back(slot);
}

BlockManager::~BlockManager() = default;

BlockTableEntry* BlockManager::alloc_block(SeqId seq, LayerId layer,
                                           LogicalBlockId logical_block) {
  if (seq == kInvalidSeqId) return nullptr;
  BlockTable& table = impl_->tables[seq][layer];
  table.layer = layer;
  if (logical_block >= table.entries.size()) table.entries.resize(logical_block + 1);
  BlockTableEntry& table_entry = table.entries[logical_block];
  if (table_entry.allocated()) {
    auto id = impl_->physical_of(table_entry.tier, table_entry.physical_slot);
    if (id) impl_->blocks[*id].last_use = impl_->clock++;
    return &table_entry;
  }

  const std::optional<BlockId> physical = impl_->acquire();
  if (!physical) return nullptr;
  Impl::PhysicalBlock& block = impl_->blocks[*physical];
  table_entry.logical_block = logical_block;
  table_entry.tier = block.tier;
  table_entry.physical_slot = block.slot;
  table_entry.refcount = 1;
  table_entry.dirty = true;
  block.refcount = 1;
  block.dirty = true;
  block.refs.push_back(Impl::BlockRef{seq, layer, logical_block});
  return &table_entry;
}

std::span<BlockTableEntry> BlockManager::block_table(SeqId seq, LayerId layer) {
  const auto seq_it = impl_->tables.find(seq);
  if (seq_it == impl_->tables.end()) return {};
  const auto layer_it = seq_it->second.find(layer);
  if (layer_it == seq_it->second.end()) return {};
  return layer_it->second.span();
}

std::span<const BlockTableEntry> BlockManager::block_table(SeqId seq, LayerId layer) const {
  const auto seq_it = impl_->tables.find(seq);
  if (seq_it == impl_->tables.end()) return {};
  const auto layer_it = seq_it->second.find(layer);
  if (layer_it == seq_it->second.end()) return {};
  return layer_it->second.span();
}

BlockTableEntry* BlockManager::find(SeqId seq, LayerId layer,
                                    LogicalBlockId logical_block) {
  BlockTableEntry* table_entry = impl_->entry(seq, layer, logical_block);
  return table_entry != nullptr && table_entry->allocated() ? table_entry : nullptr;
}

const BlockTableEntry* BlockManager::find(SeqId seq, LayerId layer,
                                          LogicalBlockId logical_block) const {
  const BlockTableEntry* table_entry = impl_->entry(seq, layer, logical_block);
  return table_entry != nullptr && table_entry->allocated() ? table_entry : nullptr;
}

BlockManager::PhysicalBlockHandle BlockManager::physical_block(
    SeqId seq, LayerId layer, LogicalBlockId logical_block) const {
  const BlockTableEntry* table_entry = impl_->entry(seq, layer, logical_block);
  if (table_entry == nullptr || !table_entry->allocated()) return kInvalidBlockId;
  const auto id = impl_->physical_of(table_entry->tier, table_entry->physical_slot);
  return id.value_or(kInvalidBlockId);
}

bool BlockManager::attach_block(SeqId seq, LayerId layer, LogicalBlockId logical_block,
                                PhysicalBlockHandle physical) {
  if (seq == kInvalidSeqId || physical >= impl_->blocks.size()) return false;
  Impl::PhysicalBlock& block = impl_->blocks[physical];
  if (block.refcount == 0 || block.tier == BlockTier::None) return false;

  BlockTable& table = impl_->tables[seq][layer];
  table.layer = layer;
  if (logical_block >= table.entries.size()) table.entries.resize(logical_block + 1);
  BlockTableEntry& table_entry = table.entries[logical_block];
  if (table_entry.allocated()) return false;

  table_entry.logical_block = logical_block;
  ++block.refcount;
  block.refs.push_back(Impl::BlockRef{seq, layer, logical_block});
  block.last_use = impl_->clock++;
  impl_->update_refs(physical);
  return true;
}

bool BlockManager::retain_block(PhysicalBlockHandle physical) {
  if (physical >= impl_->blocks.size()) return false;
  Impl::PhysicalBlock& block = impl_->blocks[physical];
  if (block.refcount == 0 || block.tier == BlockTier::None) return false;
  ++block.refcount;
  block.refs.push_back(Impl::BlockRef{kInvalidSeqId, kInvalidLayerId, kInvalidLogicalBlock});
  return true;
}

bool BlockManager::release_block(PhysicalBlockHandle physical) {
  if (physical >= impl_->blocks.size()) return false;
  Impl::PhysicalBlock& block = impl_->blocks[physical];
  const auto it = std::find_if(block.refs.begin(), block.refs.end(),
                               [](const Impl::BlockRef& ref) {
                                 return ref.seq == kInvalidSeqId;
                               });
  if (it == block.refs.end()) return false;
  block.refs.erase(it);
  --block.refcount;
  if (block.refcount == 0) {
    impl_->release_physical(physical);
  } else {
    impl_->update_refs(physical);
  }
  return true;
}

bool BlockManager::promote(SeqId seq, LayerId layer, LogicalBlockId logical_block) {
  const BlockTableEntry* table_entry = impl_->entry(seq, layer, logical_block);
  if (table_entry == nullptr || !table_entry->allocated()) return false;
  const auto id = impl_->physical_of(table_entry->tier, table_entry->physical_slot);
  if (!id) return false;
  if (impl_->blocks[*id].tier == BlockTier::Gpu) return true;

  if (impl_->free_gpu.empty()) impl_->evict_one();
  if (impl_->free_gpu.empty()) return false;
  Impl::PhysicalBlock& block = impl_->blocks[*id];
  const PhysicalSlot gpu_slot = impl_->free_gpu.back();
  if (!impl_->transfer(gpu_slot, block.slot, true)) return false;
  impl_->free_gpu.pop_back();
  impl_->free_host.push_back(block.slot);
  block.tier = BlockTier::Gpu;
  block.slot = gpu_slot;
  block.dirty = false;
  block.last_use = impl_->clock++;
  impl_->update_refs(*id);
  return true;
}

bool BlockManager::evict_lru_to_host() { return impl_->evict_one(); }

bool BlockManager::pin_working_set(SeqId seq, const IndexerSelection& selection) {
  bool complete = true;
  const auto pin_logical = [&](LogicalBlockId logical) {
    const BlockTableEntry* table_entry = impl_->entry(seq, selection.layer, logical);
    if (table_entry == nullptr || !table_entry->allocated()) {
      complete = false;
      return;
    }
    auto id = impl_->physical_of(table_entry->tier, table_entry->physical_slot);
    if (!id) {
      complete = false;
      return;
    }
    if (impl_->blocks[*id].tier != BlockTier::Gpu &&
        !promote(seq, selection.layer, logical)) {
      complete = false;
      return;
    }
    std::set<BlockId>& pins = impl_->pinned[seq];
    if (pins.insert(*id).second) {
      ++impl_->blocks[*id].pin_count;
      impl_->blocks[*id].last_use = impl_->clock++;
    }
  };

  for (const IndexerBlockId indexer : selection.block_ids)
    pin_logical(physical_block_for_indexer_block(indexer));
  if (selection.partial_block != kInvalidIndexerBlock)
    pin_logical(physical_block_for_indexer_block(selection.partial_block));
  return complete;
}

void BlockManager::unpin_all(SeqId seq) {
  const auto it = impl_->pinned.find(seq);
  if (it == impl_->pinned.end()) return;
  for (const BlockId id : it->second) {
    if (impl_->blocks[id].pin_count > 0) --impl_->blocks[id].pin_count;
  }
  impl_->pinned.erase(it);
}

void BlockManager::mark_dirty(SeqId seq, LayerId layer, LogicalBlockId logical_block) {
  const BlockTableEntry* table_entry = impl_->entry(seq, layer, logical_block);
  if (table_entry == nullptr || !table_entry->allocated()) return;
  const auto id = impl_->physical_of(table_entry->tier, table_entry->physical_slot);
  if (!id) return;
  impl_->blocks[*id].dirty = true;
  impl_->update_refs(*id);
}

void BlockManager::free_seq(SeqId seq) {
  unpin_all(seq);
  const auto it = impl_->tables.find(seq);
  if (it == impl_->tables.end()) return;
  for (const auto& [layer, table] : it->second) {
    for (const BlockTableEntry& table_entry : table.entries) {
      if (!table_entry.allocated()) continue;
      const auto id = impl_->physical_of(table_entry.tier, table_entry.physical_slot);
      if (!id) continue;
      Impl::PhysicalBlock& block = impl_->blocks[*id];
      if (block.refcount > 0) --block.refcount;
      block.refs.erase(
          std::remove_if(block.refs.begin(), block.refs.end(),
                         [&](const Impl::BlockRef& ref) {
                           return ref.seq == seq && ref.layer == layer &&
                                  ref.logical == table_entry.logical_block;
                         }),
          block.refs.end());
      if (block.refcount == 0)
        impl_->release_physical(*id);
      else
        impl_->update_refs(*id);
    }
  }
  impl_->tables.erase(it);
}

void BlockManager::sync_to_sequence(Sequence& seq) const {
  seq.block_table.clear();
  const auto it = impl_->tables.find(seq.id);
  if (it == impl_->tables.end()) return;
  for (const auto& [layer, table] : it->second) seq.block_table.push_back(table);
}

std::size_t BlockManager::gpu_used() const {
  return impl_->config.gpu_blocks - impl_->free_gpu.size();
}

std::size_t BlockManager::gpu_capacity() const { return impl_->config.gpu_blocks; }

std::size_t BlockManager::host_used() const {
  return impl_->config.host_blocks - impl_->free_host.size();
}

std::size_t BlockManager::host_capacity() const { return impl_->config.host_blocks; }

std::size_t BlockManager::live_blocks() const {
  std::size_t live = 0;
  for (const Impl::PhysicalBlock& block : impl_->blocks) {
    if (block.refcount != 0) ++live;
  }
  return live;
}

}  // namespace engine
