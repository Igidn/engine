#include "kv/prefix_cache.h"

#include <algorithm>
#include <utility>

namespace engine {
namespace {

constexpr std::uint64_t kHashSeed = 1469598103934665603ull;
constexpr std::uint64_t kHashPrime = 1099511628211ull;

}  // namespace

PrefixCache::PrefixCache(BlockManager& manager)
    : PrefixCache(manager, Config{}) {}

PrefixCache::PrefixCache(BlockManager& manager, Config config)
    : manager_(manager), config_(config) {}

PrefixCache::~PrefixCache() { clear(); }

std::uint64_t PrefixCache::hash_key(std::span<const TokenId> tokens, LayerId layer,
                                    LogicalBlockId logical) {
  std::uint64_t hash = kHashSeed;
  const auto mix = [&hash](std::uint64_t value) {
    hash ^= value;
    hash *= kHashPrime;
  };
  for (const TokenId token : tokens)
    mix(static_cast<std::uint32_t>(token));
  mix(layer);
  mix(logical);
  return hash;
}

void PrefixCache::touch(std::uint64_t key) {
  const auto it = entries_.find(key);
  if (it == entries_.end()) return;
  lru_.splice(lru_.begin(), lru_, it->second.lru);
}

BlockTableEntry* PrefixCache::find_or_alloc(Sequence& seq, LayerId layer,
                                            LogicalBlockId logical_block,
                                            std::span<const TokenId> prefix_tokens) {
  if (BlockTableEntry* existing = manager_.find(seq.id, layer, logical_block))
    return existing;

  const std::uint64_t key = hash_key(prefix_tokens, layer, logical_block);
  const auto hit = entries_.find(key);
  if (hit != entries_.end()) {
    Entry& entry = hit->second;
    const bool matches =
        entry.layer == layer && entry.logical == logical_block &&
        entry.tokens.size() == prefix_tokens.size() &&
        std::equal(entry.tokens.begin(), entry.tokens.end(), prefix_tokens.begin());
    if (matches) {
      if (manager_.attach_block(seq.id, layer, logical_block, entry.physical)) {
        ++hits_;
        touch(key);
        return manager_.find(seq.id, layer, logical_block);
      }
      const auto lru = entry.lru;
      entries_.erase(hit);
      lru_.erase(lru);
    }
  }

  ++misses_;
  BlockTableEntry* table_entry = manager_.alloc_block(seq.id, layer, logical_block);
  if (table_entry == nullptr) return nullptr;
  const BlockManager::PhysicalBlockHandle physical =
      manager_.physical_block(seq.id, layer, logical_block);
  if (physical == kInvalidBlockId) return table_entry;
  if (!entries_.contains(key)) {
    if (manager_.retain_block(physical)) {
      lru_.push_front(key);
      entries_.emplace(key, Entry{std::vector<TokenId>(prefix_tokens.begin(),
                                                       prefix_tokens.end()),
                                  layer, logical_block, physical, lru_.begin()});
    }
  }
  evict_over_capacity();
  return table_entry;
}

void PrefixCache::evict_over_capacity() {
  while (entries_.size() > config_.max_entries && !lru_.empty()) {
    const std::uint64_t victim = lru_.back();
    lru_.pop_back();
    const auto it = entries_.find(victim);
    if (it == entries_.end()) continue;
    manager_.release_block(it->second.physical);
    entries_.erase(it);
    ++evictions_;
  }
}

void PrefixCache::clear() {
  for (auto& [key, entry] : entries_) manager_.release_block(entry.physical);
  entries_.clear();
  lru_.clear();
}

}  // namespace engine
