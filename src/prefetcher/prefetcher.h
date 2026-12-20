#pragma once

#include <cstdint>
#include <deque>
#include <set>
#include <span>
#include <tuple>
#include <vector>

#include "core/contracts.h"
#include "kv/block_manager.h"

namespace engine {

// Predicts the upcoming KV working set and promotes it into the GPU pool
// ahead of attention. Three sources, in order of preference:
//  - previous-step prediction: on_step_boundary() feeds the next step's
//    expected selections while the current step still runs;
//  - same-step early submit: on_early_indexer() as each layer's indexer
//    produces a selection;
//  - prefill warming: warm_prefill_tail() for the tail of a prompt.
// Work is queued, deduplicated and capped; flush() performs the promotions
// through the block manager, which owns the actual submit/finish waves.
class Prefetcher {
 public:
  struct Config {
    std::size_t max_pending = 1024;
  };
  struct Stats {
    std::uint64_t queued = 0;
    std::uint64_t resident = 0;
    std::uint64_t promoted = 0;
    std::uint64_t dropped = 0;
  };

  explicit Prefetcher(BlockManager& blocks);
  Prefetcher(BlockManager& blocks, Config config);

  void on_step_boundary(std::uint64_t step, SeqId seq,
                        std::span<const IndexerSelection> selections_by_layer);
  void on_early_indexer(SeqId seq, const IndexerSelection& selection);
  void warm_prefill_tail(SeqId seq, std::span<const IndexerSelection> tail_selections);

  // Promotes every queued block; returns how many were promoted.
  std::size_t flush();
  std::size_t pending() const { return queue_.size(); }
  std::uint64_t last_step() const { return last_step_; }
  const Stats& stats() const { return stats_; }

  void clear();

 private:
  struct Pending {
    SeqId seq = kInvalidSeqId;
    LayerId layer = kInvalidLayerId;
    LogicalBlockId logical = kInvalidLogicalBlock;
  };

  void enqueue(SeqId seq, const IndexerSelection& selection);

  BlockManager& blocks_;
  Config config_;
  std::deque<Pending> queue_;
  std::set<std::tuple<SeqId, LayerId, LogicalBlockId>> queued_;
  Stats stats_;
  std::uint64_t last_step_ = 0;
};

}  // namespace engine
