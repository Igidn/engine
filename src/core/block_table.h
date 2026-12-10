#pragma once

// Task 2 (WORK_SPLIT): KV block addressing shared by every dependent task.
// This is the lowest-level contract header: it defines the id aliases and
// the block-table types that sequence.h and contracts.h build on. Tier
// placement below the block manager (Task 17) is invisible above it.

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace engine {

// ---- Id aliases ------------------------------------------------------------

using SeqId = std::uint64_t;
using BlockId = std::uint64_t;        // physical block id in a tiered pool
using LayerId = std::uint32_t;
using TokenId = std::int32_t;
using LogicalBlockId = std::uint32_t;  // token_pos / kPhysicalBlockTokens
using IndexerBlockId = std::uint32_t;  // token_pos / kIndexerBlockTokens
using PhysicalSlot = BlockId;          // slot index within the entry's tier

inline constexpr SeqId kInvalidSeqId = UINT64_MAX;
inline constexpr PhysicalSlot kInvalidPhysicalSlot = UINT64_MAX;
inline constexpr BlockId kInvalidBlockId = kInvalidPhysicalSlot;
inline constexpr LayerId kInvalidLayerId = UINT32_MAX;
inline constexpr LogicalBlockId kInvalidLogicalBlock = UINT32_MAX;
inline constexpr IndexerBlockId kInvalidIndexerBlock = UINT32_MAX;
inline constexpr TokenId kInvalidTokenId = -1;

// ---- Fixed block geometry (DESIGN section 2, WORK_SPLIT shared contracts) --

// The QSA indexer scores context in blocks of 4 tokens and each query
// attends to the top-512 indexer blocks plus the current partial block.
inline constexpr std::uint32_t kIndexerBlockTokens = 4;
inline constexpr std::uint32_t kTopIndexerBlocks = 512;
inline constexpr std::uint32_t kSelectedIndexerTokens =
    kTopIndexerBlocks * kIndexerBlockTokens;  // 2,048

// Physical allocation block: 64 tokens of one QSA layer (16 indexer blocks).
// Tunable later, but every task must agree on one value.
inline constexpr std::uint32_t kPhysicalBlockTokens = 64;
inline constexpr std::uint32_t kIndexerBlocksPerPhysicalBlock =
    kPhysicalBlockTokens / kIndexerBlockTokens;  // 16

constexpr LogicalBlockId logical_block_for_token(std::uint64_t token_pos) {
  return static_cast<LogicalBlockId>(token_pos / kPhysicalBlockTokens);
}

constexpr IndexerBlockId indexer_block_for_token(std::uint64_t token_pos) {
  return static_cast<IndexerBlockId>(token_pos / kIndexerBlockTokens);
}

constexpr std::uint64_t logical_block_count(std::uint64_t num_tokens) {
  return (num_tokens + kPhysicalBlockTokens - 1) / kPhysicalBlockTokens;
}

// Indexer block -> physical block containing it (16 indexer blocks each).
// Tasks 12/18/20 all translate selections through this.
constexpr LogicalBlockId physical_block_for_indexer_block(
    IndexerBlockId indexer_block) {
  return static_cast<LogicalBlockId>(indexer_block /
                                     kIndexerBlocksPerPhysicalBlock);
}

// First indexer block of a physical (logical) block.
constexpr IndexerBlockId first_indexer_block_in_physical(
    LogicalBlockId logical_block) {
  return static_cast<IndexerBlockId>(logical_block *
                                     kIndexerBlocksPerPhysicalBlock);
}

// ---- Block tables ----------------------------------------------------------

// Where a physical block currently lives. Distinct from Task 1's
// engine_config KvTier (ram|nvme|file backend selection): a block's tier
// additionally distinguishes GPU-resident blocks, which is a placement
// fact, not a backend choice. BlockManager (Task 17) owns transitions.
enum class BlockTier : std::uint8_t { None, Gpu, Host, Nvme, File };

constexpr std::string_view to_string(BlockTier tier) {
  switch (tier) {
    case BlockTier::None: return "none";
    case BlockTier::Gpu: return "gpu";
    case BlockTier::Host: return "host";
    case BlockTier::Nvme: return "nvme";
    case BlockTier::File: return "file";
  }
  return "unknown";
}

struct BlockTableEntry {
  LogicalBlockId logical_block = kInvalidLogicalBlock;
  PhysicalSlot physical_slot = kInvalidPhysicalSlot;
  BlockTier tier = BlockTier::None;  // None until allocated by Task 17
  std::uint32_t refcount = 0;
  bool dirty = false;  // GPU copy newer than the host/NVMe/file copy

  bool allocated() const { return physical_slot != kInvalidPhysicalSlot; }
  bool gpu_resident() const { return allocated() && tier == BlockTier::Gpu; }
};

// Block table for one (sequence, QSA layer): entries[i].logical_block == i
// for every materialised block. GDN layers have no KV cache and no table.
struct BlockTable {
  LayerId layer = kInvalidLayerId;
  std::vector<BlockTableEntry> entries;

  bool empty() const { return entries.empty(); }
  std::size_t size() const { return entries.size(); }
  std::span<const BlockTableEntry> span() const { return entries; }
  std::span<BlockTableEntry> span() { return entries; }

  const BlockTableEntry* find(LogicalBlockId logical) const {
    return logical < entries.size() ? &entries[logical] : nullptr;
  }
  BlockTableEntry* find(LogicalBlockId logical) {
    return logical < entries.size() ? &entries[logical] : nullptr;
  }
};

}  // namespace engine
