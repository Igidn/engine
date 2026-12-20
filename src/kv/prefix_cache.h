#pragma once

#include <cstdint>
#include <list>
#include <map>
#include <span>
#include <vector>

#include "core/block_table.h"
#include "core/sequence.h"
#include "kv/block_manager.h"

namespace engine {

// Prefix-sharing cache over a BlockManager: the key is the token prefix up to
// the block boundary plus (layer, logical block). A hit hands the requesting
// sequence the same physical block (refcount++), a miss allocates through the
// manager and caches the block. Entries are LRU-evicted; the cache holds one
// reference per entry, so eviction never invalidates blocks still in use.
class PrefixCache {
 public:
  struct Config {
    std::size_t max_entries = 4096;
  };

  explicit PrefixCache(BlockManager& manager);
  PrefixCache(BlockManager& manager, Config config);
  ~PrefixCache();
  PrefixCache(const PrefixCache&) = delete;
  PrefixCache& operator=(const PrefixCache&) = delete;

  // Returns the entry for (seq, layer, logical), sharing a cached physical
  // block when the prefix matches or allocating a fresh one. Null when both
  // tiers are exhausted.
  BlockTableEntry* find_or_alloc(Sequence& seq, LayerId layer,
                                 LogicalBlockId logical_block,
                                 std::span<const TokenId> prefix_tokens);

  std::size_t size() const { return entries_.size(); }
  std::uint64_t hits() const { return hits_; }
  std::uint64_t misses() const { return misses_; }
  std::uint64_t evictions() const { return evictions_; }

  // Releases every cached reference (blocks still referenced by sequences
  // stay alive).
  void clear();

 private:
  struct Entry {
    std::vector<TokenId> tokens;
    LayerId layer = kInvalidLayerId;
    LogicalBlockId logical = kInvalidLogicalBlock;
    BlockManager::PhysicalBlockHandle physical = kInvalidBlockId;
    std::list<std::uint64_t>::iterator lru;
  };

  static std::uint64_t hash_key(std::span<const TokenId> tokens, LayerId layer,
                                LogicalBlockId logical);
  void touch(std::uint64_t key);
  void evict_over_capacity();

  BlockManager& manager_;
  Config config_;
  std::map<std::uint64_t, Entry> entries_;
  std::list<std::uint64_t> lru_;  // front = most recently used
  std::uint64_t hits_ = 0;
  std::uint64_t misses_ = 0;
  std::uint64_t evictions_ = 0;
};

}  // namespace engine
