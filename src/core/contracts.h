#pragma once

// Task 2 (WORK_SPLIT, Batch 1): the single contract header every other
// engine task codes against. Depends on nothing (not even Task 1's config):
// dependents (6, 10-13, 15, 17-19) must compile against these types with
// stub implementations before their real ones exist. Any signature change
// here is a contract change affecting all dependents -- land it here and
// notify them.
//
// Invariants pinned here (WORK_SPLIT "Shared interface contracts"):
//  - Indexer selection: block = 4 tokens, top-512 + current partial block;
//    physical allocation block = 64 tokens. Selection sets are
//    IndexerSelection values end-to-end (Task 12 -> 18 -> 20).
//  - Block tables are the only KV addressing the executor/scheduler see;
//    tier placement is invisible above Task 17.
//  - Sequence state machine is Waiting -> Running -> Swapped; the
//    scheduler owns transitions, the API only observes.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <vector>

#include "core/block_table.h"
#include "core/sequence.h"

namespace engine {

// ---- Indexer selection -----------------------------------------------------

struct IndexerSelection {
  LayerId layer = kInvalidLayerId;
  // Top-k indexer blocks (4 tokens each) selected for this layer/step, in
  // descending indexer-score order. Empty when nothing is scorable yet
  // (e.g. seq_len == 0); partial_block still applies.
  std::vector<IndexerBlockId> block_ids;
  // Indexer block containing the most recent token (the in-progress block
  // of kIndexerBlockTokens). Attended to in addition to block_ids.
  IndexerBlockId partial_block = kInvalidIndexerBlock;

  bool empty() const { return block_ids.empty(); }
  std::size_t token_count() const {
    return block_ids.size() * kIndexerBlockTokens;
  }
  bool contains(IndexerBlockId block) const {
    if (block == partial_block) return true;
    for (IndexerBlockId b : block_ids) {
      if (b == block) return true;
    }
    return false;
  }
};

// ---- GDN state layout ------------------------------------------------------

// Per-layer fixed GDN state dims. Values are filled by Task 9's
// compute_layout(ModelDesc); Task 11's kernels consume this layout plus a
// per-sequence state pointer from Task 9's pool. Byte counts only: the
// element shapes come from ModelDesc (Task 6), which Task 11 also reads.
struct GdnLayerLayout {
  LayerId layer = kInvalidLayerId;
  std::uint64_t recurrent_state_bytes = 0;
  std::uint64_t conv_state_bytes = 0;

  std::uint64_t total_bytes() const {
    return recurrent_state_bytes + conv_state_bytes;
  }
};

struct GdnStateLayout {
  // One entry per GDN layer, in ascending layer order (30 of 40 layers).
  std::vector<GdnLayerLayout> layers;

  bool empty() const { return layers.empty(); }

  // Sum of per-layer state: the per-sequence GDN allocation (Task 9's
  // state_bytes_per_seq and Task 1's MemoryBudget charge derive from this).
  std::uint64_t state_bytes_per_seq() const {
    std::uint64_t total = 0;
    for (const GdnLayerLayout& layer : layers) total += layer.total_bytes();
    return total;
  }

  const GdnLayerLayout* find_layer(LayerId layer) const {
    for (const GdnLayerLayout& entry : layers) {
      if (entry.layer == layer) return &entry;
    }
    return nullptr;
  }

  // Byte offset of `layer`'s state inside one sequence's state blob, or
  // std::nullopt if `layer` is not a GDN layer in this layout.
  std::optional<std::uint64_t> offset_of(LayerId layer) const {
    std::uint64_t offset = 0;
    for (const GdnLayerLayout& entry : layers) {
      if (entry.layer == layer) return offset;
      offset += entry.total_bytes();
    }
    return std::nullopt;
  }
};

// ---- KV accessors ----------------------------------------------------------

// How the executor reaches a sequence's KV. Two implementations exist by
// design: ContiguousKvAccessor (Task 13, defined with the executor) for
// the single-sequence GPU-resident prototype, and PagedKvAccessor
// (Task 18, src/kv/paged_kv_accessor.*) for the tiered/block-table path.
// Only the base is pinned here; concrete accessors are derived in their
// owning tasks and selected by Task 23's wiring.
class KvAccessor {
 public:
  virtual ~KvAccessor() = default;

  // Entries for one QSA layer of one sequence; empty span if the layer has
  // no materialised table for that sequence.
  virtual std::span<const BlockTableEntry> entries_for_layer(
      const Sequence& seq, LayerId layer) const = 0;

  // Address of one physical block's bytes for `layer`. Device or mapped
  // host pointer depending on entry.tier (GPU pool, zero-copy pinned host,
  // ...); interpreting tier/placement is the accessor's and the attention
  // kernel's business, never the scheduler's. Caller must have checked
  // entry.allocated() -- returns nullptr for an unallocated entry.
  virtual const std::uint8_t* block_data(LayerId layer,
                                         const BlockTableEntry& entry) const = 0;

  // True iff the entry's bytes are readable device/GPU-resident at
  // attention time (resident GPU block, or mappable host block on the
  // zero-copy path). Prefetcher (Task 20) residency queries go through
  // Task 17, not this, but executor-side checks use it.
  virtual bool is_resident_at_attention(const BlockTableEntry& entry) const = 0;
};

// Forward declarations only: the concrete types are defined by Tasks 13
// and 18 respectively.
class ContiguousKvAccessor;
class PagedKvAccessor;

// ---- Engine step input/output ----------------------------------------------

struct SeqStepOutput {
  SeqId seq_id = kInvalidSeqId;
  // Logits for the next token after this step's last token. For a prefill
  // chunk that is not the prompt's end the scheduler may ignore these.
  std::vector<float> next_token_logits;
};

// One step's work for the executor, produced by Scheduler::step()
// (Task 19) and consumed by IExecutor (Tasks 13/18).
struct EngineStepInput {
  struct Item {
    // Non-owning; scheduler-owned, valid until on_step_done().
    Sequence* seq = nullptr;
    // Prefill: the token chunk to process (size >= 1).
    // Decode: exactly one token, the last generated token.
    // Non-owning view over scheduler-owned storage.
    std::span<const TokenId> tokens;
    bool decode = false;
  };

  std::vector<Item> items;

  bool empty() const { return items.empty(); }
  bool is_decode_only() const {
    for (const Item& item : items) {
      if (!item.decode) return false;
    }
    return !items.empty();
  }
};

struct EngineStepOutput {
  std::vector<SeqStepOutput> results;

  const SeqStepOutput* find(SeqId seq) const {
    for (const SeqStepOutput& result : results) {
      if (result.seq_id == seq) return &result;
    }
    return nullptr;
  }
};

// ---- Step hooks ------------------------------------------------------------

// Callbacks fired from inside the forward pass. The prefetcher (Task 20)
// registers on_indexer_selection to submit fetches for the current layer
// the moment its indexer runs (same-step early submit, strategy 2), while
// the previous-step selections (strategy 1) arrive via Scheduler::step().
// A hooks object is per-sequence-step: the executor runs sequences
// sequentially within a step, so implementations may capture the sequence.
struct StepHooks {
  std::function<void(LayerId layer, const IndexerSelection& selection)>
      on_indexer_selection;

  void fire_indexer_selection(LayerId layer,
                              const IndexerSelection& selection) const {
    if (on_indexer_selection) on_indexer_selection(layer, selection);
  }
};

// ---- Executor interface ----------------------------------------------------

// Templated over the KV accessor so the contiguous prototype (Task 13)
// and the paged production path (Task 18) implement the exact same
// signatures: IExecutor<ContiguousKvAccessor> / IExecutor<PagedKvAccessor>.
// Task 23 picks one; the scheduler never sees the accessor type.
//
// Mutation contract: prefill_chunk/decode_step may grow seq.block_table
// (via Task 17 in the paged path) and advance seq.num_tokens; the GDN
// state behind seq.gdn_handle is updated in place.
template <typename Accessor>
class IExecutorFor {
 public:
  virtual ~IExecutorFor() = default;

  // Process one prefill chunk of `seq`; returns next-token logits for the
  // chunk's last token. Hooks (if given) fire per QSA layer.
  virtual SeqStepOutput prefill_chunk(Accessor& accessor, Sequence& seq,
                                      std::span<const TokenId> tokens,
                                      const StepHooks* hooks = nullptr) = 0;

  // One decode step: consume the last generated token, return logits for
  // the next token.
  virtual SeqStepOutput decode_step(Accessor& accessor, Sequence& seq,
                                    TokenId token,
                                    const StepHooks* hooks = nullptr) = 0;

  // Batch entry point for Scheduler::step() output. Default implementation
  // dispatches each item to prefill_chunk/decode_step in order; executors
  // may override to fuse/batch across sequences.
  virtual EngineStepOutput step(Accessor& accessor,
                                const EngineStepInput& input,
                                const StepHooks* hooks = nullptr) {
    EngineStepOutput output;
    output.results.reserve(input.items.size());
    for (const EngineStepInput::Item& item : input.items) {
      if (item.seq == nullptr) continue;
      if (item.decode) {
        const TokenId token =
            item.tokens.empty() ? kInvalidTokenId : item.tokens.front();
        output.results.push_back(
            decode_step(accessor, *item.seq, token, hooks));
      } else {
        output.results.push_back(
            prefill_chunk(accessor, *item.seq, item.tokens, hooks));
      }
    }
    return output;
  }
};

template <typename Accessor>
using IExecutor = IExecutorFor<Accessor>;

}  // namespace engine
