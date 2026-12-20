#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

#include "core/contracts.h"
#include "core/sequence.h"
#include "kv/block_store.h"

namespace engine {

// Shared tiered KV block pool with per-sequence block tables.
//
// Physical blocks live in one tier at a time: a GPU pool slot or a host-tier
// slot owned by the IBlockStore. GPU slots are a cache: a cold, unpinned block
// is demoted to the host tier (write-back through the store) to make room,
// and promoted back on demand. Blocks are refcounted so several entries can
// share one physical block; the block manager is the only writer of entries.
//
// No fixed per-stream partition exists: every sequence allocates on first
// touch from the same pools, and the logical context is bounded by the host
// tier capacity, not by VRAM.
class BlockManager {
 public:
  struct Config {
    std::uint32_t gpu_blocks = 0;
    std::uint32_t host_blocks = 0;
    // Bytes of one physical KV block (64 tokens of one QSA layer). Must be a
    // multiple of kFetchBlockBytes; a transfer uses one store request per
    // 4 KiB transport unit.
    std::uint64_t block_bytes = kFetchBlockBytes;
    // Base of the GPU KV pool; kernel/device memory in production, any
    // host-visible buffer for the CPU tests.
    std::uint8_t* gpu_pool = nullptr;
  };

  // The store provides the host tier and performs the copies; it must
  // outlive the manager.
  BlockManager(const Config& config, IBlockStore& store);
  ~BlockManager();
  BlockManager(const BlockManager&) = delete;
  BlockManager& operator=(const BlockManager&) = delete;

  // Returns the entry for (seq, layer, logical), allocating a physical block
  // on first touch. Null when both tiers are exhausted.
  BlockTableEntry* alloc_block(SeqId seq, LayerId layer, LogicalBlockId logical_block);

  // Entries of one (sequence, layer); empty when never allocated.
  std::span<BlockTableEntry> block_table(SeqId seq, LayerId layer);
  std::span<const BlockTableEntry> block_table(SeqId seq, LayerId layer) const;

  BlockTableEntry* find(SeqId seq, LayerId layer, LogicalBlockId logical_block);
  const BlockTableEntry* find(SeqId seq, LayerId layer, LogicalBlockId logical_block) const;

  // Opaque handle to a refcounted physical block, for sharing (prefix cache).
  using PhysicalBlockHandle = BlockId;

  PhysicalBlockHandle physical_block(SeqId seq, LayerId layer,
                                     LogicalBlockId logical_block) const;
  // Adds a fresh entry (seq, layer, logical) referencing `physical`, taking a
  // reference. False when the block is gone or the entry already exists.
  bool attach_block(SeqId seq, LayerId layer, LogicalBlockId logical_block,
                    PhysicalBlockHandle physical);
  // Holds/releases a reference that is not tied to any sequence entry.
  bool retain_block(PhysicalBlockHandle physical);
  bool release_block(PhysicalBlockHandle physical);

  // Pins the physical blocks covering the selection's indexer blocks (and the
  // partial block), promoting host-resident ones first. Returns true when
  // every selected block is GPU-resident and pinned.
  bool pin_working_set(SeqId seq, const IndexerSelection& selection);
  // Drops every pin held by `seq` (end of the step).
  void unpin_all(SeqId seq);

  // Moves one block to the GPU tier, evicting a cold block if the pool is
  // full. True when the entry ends up GPU-resident.
  bool promote(SeqId seq, LayerId layer, LogicalBlockId logical_block);
  // Demotes the least-recently-used unpinned GPU block to the host tier.
  // False when there is nothing evictable or the host tier is full.
  bool evict_lru_to_host();

  // Marks a GPU block's contents as newer than the host copy.
  void mark_dirty(SeqId seq, LayerId layer, LogicalBlockId logical_block);

  // Releases every block of a sequence (refcount to zero) and its table.
  void free_seq(SeqId seq);

  // Copies the manager's tables into seq.block_table for preemption
  // snapshots.
  void sync_to_sequence(Sequence& seq) const;

  std::size_t gpu_used() const;
  std::size_t gpu_capacity() const;
  std::size_t host_used() const;
  std::size_t host_capacity() const;
  std::size_t live_blocks() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace engine
