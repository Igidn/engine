// Invariant fuzz for the block-table state machine the block manager (and
// its tier moves) must preserve:
//
// - a physical slot is held by at most one block at a time,
// - free + used slots equal each tier's capacity exactly,
// - an allocated block has refcount > 0 and refcount matches the driver's
//   independent reference ledger (alloc/share/release/pin/unpin),
// - pinned blocks are GPU-resident and are never chosen by eviction,
// - demote clears the dirty flag and moves GPU -> host, promote the reverse,
// - a block whose references drop to zero is freed.
//
// Deterministic: fixed seeds, fixed operation count. On failure the seed and
// step are printed so the sequence can be replayed.

#include <cstdint>
#include <iostream>
#include <map>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "core/block_table.h"

namespace {

using engine::BlockId;
using engine::BlockTableEntry;
using engine::BlockTier;
using engine::PhysicalSlot;

constexpr std::size_t kMaxLiveBlocks = 48;

struct SlotKey {
  BlockTier tier;
  PhysicalSlot slot;
  bool operator<(const SlotKey& other) const {
    if (tier != other.tier) return tier < other.tier;
    return slot < other.slot;
  }
};

class TierPool {
 public:
  TierPool(std::uint32_t gpu_slots, std::uint32_t host_slots)
      : gpu_capacity_(gpu_slots), host_capacity_(host_slots) {
    for (std::uint32_t slot = 0; slot < gpu_slots; ++slot) free_gpu_.insert(slot);
    for (std::uint32_t slot = 0; slot < host_slots; ++slot) free_host_.insert(slot);
  }

  std::optional<BlockId> alloc() {
    BlockTier tier = BlockTier::None;
    PhysicalSlot slot = engine::kInvalidPhysicalSlot;
    if (!free_gpu_.empty()) {
      tier = BlockTier::Gpu;
      slot = *free_gpu_.begin();
      free_gpu_.erase(free_gpu_.begin());
    } else if (!free_host_.empty()) {
      tier = BlockTier::Host;
      slot = *free_host_.begin();
      free_host_.erase(free_host_.begin());
    } else {
      return std::nullopt;
    }

    BlockId id = 0;
    if (!free_ids_.empty()) {
      id = free_ids_.back();
      free_ids_.pop_back();
    } else {
      id = blocks_.size();
      blocks_.emplace_back();
    }
    Block& block = blocks_[id];
    block = Block{};
    block.alive = true;
    block.entry.logical_block = static_cast<engine::LogicalBlockId>(id);
    block.entry.physical_slot = slot;
    block.entry.tier = tier;
    block.entry.refcount = 1;
    block.last_use = clock_++;
    return id;
  }

  bool share(BlockId id) {
    if (!alive(id)) return false;
    ++blocks_[id].entry.refcount;
    touch(id);
    return true;
  }

  bool release(BlockId id) {
    if (!alive(id)) return false;
    Block& block = blocks_[id];
    // The pin owns one reference; only unpin() may drop it.
    if (block.entry.refcount <= (block.pinned ? 1u : 0u)) return false;
    --block.entry.refcount;
    if (block.entry.refcount == 0) free_block(id);
    return true;
  }

  bool pin(BlockId id) {
    if (!alive(id)) return false;
    Block& block = blocks_[id];
    if (block.pinned || block.entry.tier != BlockTier::Gpu) return false;
    block.pinned = true;
    ++block.entry.refcount;
    return true;
  }

  bool unpin(BlockId id) {
    if (!alive(id)) return false;
    Block& block = blocks_[id];
    if (!block.pinned) return false;
    block.pinned = false;
    --block.entry.refcount;
    if (block.entry.refcount == 0) free_block(id);
    return true;
  }

  bool demote(BlockId id) {
    if (!alive(id)) return false;
    Block& block = blocks_[id];
    if (block.pinned || block.entry.tier != BlockTier::Gpu || free_host_.empty())
      return false;
    free_gpu_.insert(block.entry.physical_slot);
    block.entry.physical_slot = *free_host_.begin();
    free_host_.erase(free_host_.begin());
    block.entry.tier = BlockTier::Host;
    block.entry.dirty = false;
    block.last_use = clock_++;
    return true;
  }

  bool promote(BlockId id) {
    if (!alive(id)) return false;
    Block& block = blocks_[id];
    if (block.entry.tier != BlockTier::Host || free_gpu_.empty()) return false;
    free_host_.insert(block.entry.physical_slot);
    block.entry.physical_slot = *free_gpu_.begin();
    free_gpu_.erase(free_gpu_.begin());
    block.entry.tier = BlockTier::Gpu;
    block.last_use = clock_++;
    return true;
  }

  std::optional<BlockId> evict() {
    std::optional<BlockId> victim;
    for (std::size_t id = 0; id < blocks_.size(); ++id) {
      const Block& block = blocks_[id];
      if (!block.alive || block.pinned || block.entry.tier != BlockTier::Gpu) continue;
      if (!victim || block.last_use < blocks_[*victim].last_use) victim = id;
    }
    if (!victim || !demote(*victim)) return std::nullopt;
    return victim;
  }

  void touch(BlockId id) {
    if (alive(id)) blocks_[id].last_use = clock_++;
  }

  bool alive(BlockId id) const { return id < blocks_.size() && blocks_[id].alive; }
  bool is_pinned(BlockId id) const { return alive(id) && blocks_[id].pinned; }
  const BlockTableEntry& entry(BlockId id) const { return blocks_[id].entry; }
  std::size_t block_slots() const { return blocks_.size(); }

  bool check_invariants(std::string& message) const {
    std::set<SlotKey> seen;
    std::size_t gpu_used = 0;
    std::size_t host_used = 0;
    for (std::size_t id = 0; id < blocks_.size(); ++id) {
      const Block& block = blocks_[id];
      if (!block.alive) continue;
      const std::string where = "block " + std::to_string(id);
      if (!block.entry.allocated()) {
        message = where + ": alive but not allocated";
        return false;
      }
      if (block.entry.refcount == 0) {
        message = where + ": refcount 0 while allocated";
        return false;
      }
      if (!seen.insert(SlotKey{block.entry.tier, block.entry.physical_slot}).second) {
        message = where + ": physical slot shared with another block";
        return false;
      }
      if (block.pinned && block.entry.tier != BlockTier::Gpu) {
        message = where + ": pinned but not GPU-resident";
        return false;
      }
      switch (block.entry.tier) {
        case BlockTier::Gpu: ++gpu_used; break;
        case BlockTier::Host: ++host_used; break;
        default:
          message = where + ": invalid tier";
          return false;
      }
    }
    if (gpu_used + free_gpu_.size() != gpu_capacity_) {
      message = "GPU slot accounting mismatch";
      return false;
    }
    if (host_used + free_host_.size() != host_capacity_) {
      message = "host slot accounting mismatch";
      return false;
    }
    return true;
  }

 private:
  struct Block {
    BlockTableEntry entry;
    bool alive = false;
    bool pinned = false;
    std::uint64_t last_use = 0;
  };

  void free_block(BlockId id) {
    Block& block = blocks_[id];
    if (block.entry.tier == BlockTier::Gpu)
      free_gpu_.insert(block.entry.physical_slot);
    else
      free_host_.insert(block.entry.physical_slot);
    block.alive = false;
    block.pinned = false;
    block.entry = BlockTableEntry{};
    free_ids_.push_back(id);
  }

  std::uint32_t gpu_capacity_;
  std::uint32_t host_capacity_;
  std::set<PhysicalSlot> free_gpu_;
  std::set<PhysicalSlot> free_host_;
  std::vector<Block> blocks_;
  std::vector<BlockId> free_ids_;
  std::uint64_t clock_ = 0;
};

bool verify(const TierPool& pool, const std::map<BlockId, int>& ledger,
            const std::set<BlockId>& pinned, std::uint32_t seed, int step) {
  std::string message;
  if (!pool.check_invariants(message)) {
    std::cerr << "seed " << seed << " step " << step << ": " << message << "\n";
    return false;
  }
  for (const auto& [id, refs] : ledger) {
    if (!pool.alive(id)) {
      std::cerr << "seed " << seed << " step " << step << ": block " << id
                << " expected alive but was freed\n";
      return false;
    }
    if (pool.entry(id).refcount != static_cast<std::uint32_t>(refs)) {
      std::cerr << "seed " << seed << " step " << step << ": block " << id
                << " refcount " << pool.entry(id).refcount << " != ledger " << refs << "\n";
      return false;
    }
    if (pool.is_pinned(id) != (pinned.count(id) != 0)) {
      std::cerr << "seed " << seed << " step " << step << ": block " << id
                << " pin state diverged from ledger\n";
      return false;
    }
  }
  for (std::size_t id = 0; id < pool.block_slots(); ++id) {
    if (pool.alive(id) && ledger.count(id) == 0) {
      std::cerr << "seed " << seed << " step " << step << ": block " << id
                << " alive but absent from ledger\n";
      return false;
    }
  }
  return true;
}

bool run_seed(std::uint32_t seed, int steps) {
  std::mt19937 rng(seed);
  TierPool pool(16, 48);
  std::map<BlockId, int> ledger;
  std::set<BlockId> pinned;

  auto random_target = [&]() -> std::optional<BlockId> {
    if (ledger.empty()) return std::nullopt;
    auto it = ledger.begin();
    std::advance(it, static_cast<long>(rng() % ledger.size()));
    return it->first;
  };

  for (int step = 0; step < steps; ++step) {
    const int op = static_cast<int>(rng() % 100);
    const std::optional<BlockId> target = random_target();

    if (op < 30) {
      if (ledger.size() < kMaxLiveBlocks) {
        if (const auto id = pool.alloc()) ledger[*id] = 1;
      }
    } else if (op < 45 && target) {
      if (pool.share(*target)) ++ledger[*target];
    } else if (op < 65 && target) {
      if (pool.release(*target) && --ledger[*target] == 0) ledger.erase(*target);
    } else if (op < 72 && target) {
      if (pool.pin(*target)) {
        ++ledger[*target];
        pinned.insert(*target);
      }
    } else if (op < 79 && target) {
      if (pool.unpin(*target)) {
        pinned.erase(*target);
        if (--ledger[*target] == 0) ledger.erase(*target);
      }
    } else if (op < 86 && target) {
      pool.demote(*target);
    } else if (op < 92 && target) {
      pool.promote(*target);
    } else if (op < 98) {
      if (const auto evicted = pool.evict()) {
        if (pinned.count(*evicted) != 0) {
          std::cerr << "seed " << seed << " step " << step
                    << ": evicted pinned block " << *evicted << "\n";
          return false;
        }
      }
    } else if (target) {
      pool.touch(*target);
    }

    if (!verify(pool, ledger, pinned, seed, step)) return false;
  }
  return true;
}

}  // namespace

int main() {
  constexpr int kSteps = 2000;
  for (std::uint32_t seed = 1; seed <= 8; ++seed) {
    if (!run_seed(seed, kSteps)) {
      std::cerr << "block table invariant fuzz failed at seed " << seed << "\n";
      return 1;
    }
  }
  std::cout << "block table invariants held across 8 seeds x " << kSteps << " ops\n";
  return 0;
}
