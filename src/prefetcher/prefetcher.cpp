#include "prefetcher/prefetcher.h"

#include <utility>

namespace engine {

Prefetcher::Prefetcher(BlockManager& blocks) : Prefetcher(blocks, Config{}) {}

Prefetcher::Prefetcher(BlockManager& blocks, Config config)
    : blocks_(blocks), config_(config) {}

void Prefetcher::enqueue(SeqId seq, const IndexerSelection& selection) {
  const auto add = [&](IndexerBlockId indexer) {
    const LogicalBlockId logical = physical_block_for_indexer_block(indexer);
    const auto key = std::make_tuple(seq, selection.layer, logical);
    if (!queued_.insert(key).second) return;

    const BlockTableEntry* entry = blocks_.find(seq, selection.layer, logical);
    if (entry == nullptr) {
      ++stats_.dropped;
      return;
    }
    if (entry->gpu_resident()) {
      ++stats_.resident;
      return;
    }
    if (queue_.size() >= config_.max_pending) {
      queued_.erase(key);
      ++stats_.dropped;
      return;
    }
    queue_.push_back(Pending{seq, selection.layer, logical});
    ++stats_.queued;
  };

  for (const IndexerBlockId indexer : selection.block_ids) add(indexer);
  if (selection.partial_block != kInvalidIndexerBlock) add(selection.partial_block);
}

void Prefetcher::on_step_boundary(std::uint64_t step, SeqId seq,
                                  std::span<const IndexerSelection> selections_by_layer) {
  last_step_ = step;
  for (const IndexerSelection& selection : selections_by_layer) enqueue(seq, selection);
}

void Prefetcher::on_early_indexer(SeqId seq, const IndexerSelection& selection) {
  enqueue(seq, selection);
}

void Prefetcher::warm_prefill_tail(SeqId seq,
                                   std::span<const IndexerSelection> tail_selections) {
  for (const IndexerSelection& selection : tail_selections) enqueue(seq, selection);
}

std::size_t Prefetcher::flush() {
  std::size_t promoted = 0;
  while (!queue_.empty()) {
    const Pending pending = queue_.front();
    queue_.pop_front();
    if (blocks_.promote(pending.seq, pending.layer, pending.logical))
      ++promoted;
    else
      ++stats_.dropped;
  }
  queued_.clear();
  stats_.promoted += promoted;
  return promoted;
}

void Prefetcher::clear() {
  queue_.clear();
  queued_.clear();
}

}  // namespace engine
