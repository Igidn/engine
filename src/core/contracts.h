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

#include <cassert>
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
  // descending indexer-score order, deduplicated, and EXCLUDING
  // partial_block (the partial block is attended to in addition, never
  // also listed here -- DESIGN section 2). Empty when nothing is scorable
  // yet (e.g. seq_len == 0); partial_block still applies.
  std::vector<IndexerBlockId> block_ids;
  // Indexer block containing the most recent token (the in-progress block
  // of kIndexerBlockTokens). Attended to in addition to block_ids.
  IndexerBlockId partial_block = kInvalidIndexerBlock;

  bool empty() const { return block_ids.empty(); }
  // Tokens covered by block_ids alone (4 each). Excludes partial_block,
  // whose real token count (1..kIndexerBlockTokens) depends on seq_len,
  // which a selection does not carry; consumers needing it read
  // Sequence::num_tokens.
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
// per-sequence state pointer from Task 9's pool. Element counts/dims are
// pinned HERE (not re-read from ModelDesc by Task 11), so the layout alone
// plus the state pointer is sufficient to launch recurrent/conv kernels:
// recurrent state is num_heads matrices of head_dim_k x head_dim_v, conv
// state is conv_channels rows of (conv_kernel_taps - 1) past activations.
// Zero dims mean "not filled yet" and must be rejected by consumers.
struct GdnLayerLayout {
  LayerId layer = kInvalidLayerId;
  std::uint32_t num_heads = 0;
  std::uint32_t head_dim_k = 0;
  std::uint32_t head_dim_v = 0;
  std::uint32_t conv_channels = 0;
  std::uint32_t conv_kernel_taps = 0;
  std::uint64_t recurrent_state_bytes = 0;
  std::uint64_t conv_state_bytes = 0;
  // Alignment of this layer's blob inside one sequence's state allocation
  // (power of two; Task 9's pool must honour it). 0 = no padding required.
  std::uint32_t alignment_bytes = 0;

  std::uint64_t total_bytes() const {
    return recurrent_state_bytes + conv_state_bytes;
  }
  // total_bytes() rounded up to alignment_bytes (no-op when 0/1).
  std::uint64_t padded_bytes() const {
    const std::uint64_t total = total_bytes();
    if (alignment_bytes <= 1) return total;
    const std::uint64_t a = alignment_bytes;
    return (total + a - 1) / a * a;
  }
  bool filled() const {
    return num_heads != 0 && head_dim_k != 0 && head_dim_v != 0 &&
           recurrent_state_bytes != 0;
  }
};

struct GdnStateLayout {
  // One entry per GDN layer, in ascending layer order (30 of 40 layers).
  std::vector<GdnLayerLayout> layers;

  bool empty() const { return layers.empty(); }

  // Sum of padded per-layer state: the per-sequence GDN allocation (Task 9's
  // state_bytes_per_seq and Task 1's MemoryBudget charge derive from this).
  // offset_of() uses the same padded accumulation, so pool offsets match.
  std::uint64_t state_bytes_per_seq() const {
    std::uint64_t total = 0;
    for (const GdnLayerLayout& layer : layers) total += layer.padded_bytes();
    return total;
  }

  const GdnLayerLayout* find_layer(LayerId layer) const {
    for (const GdnLayerLayout& entry : layers) {
      if (entry.layer == layer) return &entry;
    }
    return nullptr;
  }

  // Byte offset of `layer`'s state inside one sequence's state blob, or
  // std::nullopt if `layer` is not a GDN layer in this layout. Offsets are
  // in padded_bytes() units (see state_bytes_per_seq).
  std::optional<std::uint64_t> offset_of(LayerId layer) const {
    std::uint64_t offset = 0;
    for (const GdnLayerLayout& entry : layers) {
      if (entry.layer == layer) return offset;
      offset += entry.padded_bytes();
    }
    return std::nullopt;
  }
};

// ---- KV accessors ----------------------------------------------------------

// How the executor reaches a sequence's KV. Two implementations exist by
// design: ContiguousKvAccessor (Task 13, defined with the executor) for
// the single-sequence GPU-resident prototype, and PagedKvAccessor
// (Task 18, src/kv/paged_kv_accessor.*) for the tiered/block-table path.
// Only the base is pinned here; concrete accessors are derived from
// KvAccessor in their owning tasks and selected by Task 23's wiring.
// IExecutor (below) takes KvAccessor&, so ONE executor implementation
// runs unchanged over either accessor -- that is the Task 18/19/23
// contract. Allocation on first touch is the accessor's business (the
// paged accessor delegates to BlockManager, Task 17, via its own
// non-const methods); the const base accessors here never allocate.
class KvAccessor {
 public:
  KvAccessor() = default;
  virtual ~KvAccessor() = default;
  KvAccessor(const KvAccessor&) = delete;
  KvAccessor& operator=(const KvAccessor&) = delete;

  // Entries for one QSA layer of one sequence; empty span if the layer has
  // no materialised table for that sequence. The span is valid until the
  // next mutating call on the accessor or on seq.block_table.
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
// One hooks object serves a whole EngineStepInput batch, so every firing
// carries the SeqId it belongs to and sequences are attributed
// unambiguously in multi-stream steps.
//
// Firing conditions (pinned for Task 20): fired on the host driver thread,
// after the selection has been materialised on the host (the executor may
// sync/copy the device indexer output first), in ascending layer order
// within a sequence. Callbacks must be quick and non-blocking (submit
// only; never finish/sync the store inside the hook).
struct StepHooks {
  std::function<void(SeqId seq, LayerId layer,
                     const IndexerSelection& selection)>
      on_indexer_selection;

  void fire_indexer_selection(SeqId seq, LayerId layer,
                              const IndexerSelection& selection) const {
    if (on_indexer_selection) on_indexer_selection(seq, layer, selection);
  }
};

// ---- Executor interface ----------------------------------------------------

// Non-templated, taking the KvAccessor base: one executor implementation
// (Task 13) runs unchanged over ContiguousKvAccessor (prototype) and
// PagedKvAccessor (Task 18, production), and the scheduler (Task 19) and
// engine wiring (Task 23) hold a plain IExecutor* / KvAccessor* -- the
// accessor choice is purely a Task 23 wiring decision, invisible above.
//
// Mutation contract: prefill_chunk/decode_step may grow seq.block_table
// (via the accessor / Task 17 in the paged path) and advance
// seq.num_tokens by the number of tokens consumed; the GDN state behind
// seq.gdn_handle is updated in place. Preconditions (asserted by the
// default step() dispatch): prefill tokens non-empty, decode items carry
// exactly one token, item.seq non-null.
class IExecutor {
 public:
  IExecutor() = default;
  virtual ~IExecutor() = default;
  IExecutor(const IExecutor&) = delete;
  IExecutor& operator=(const IExecutor&) = delete;

  // Process one prefill chunk of `seq`; returns next-token logits for the
  // chunk's last token. Hooks (if given) fire per QSA layer.
  virtual SeqStepOutput prefill_chunk(KvAccessor& accessor, Sequence& seq,
                                      std::span<const TokenId> tokens,
                                      const StepHooks* hooks = nullptr) = 0;

  // One decode step: consume the last generated token, return logits for
  // the next token.
  virtual SeqStepOutput decode_step(KvAccessor& accessor, Sequence& seq,
                                    TokenId token,
                                    const StepHooks* hooks = nullptr) = 0;

  // Batch entry point for Scheduler::step() output. Default implementation
  // dispatches each item to prefill_chunk/decode_step in order; executors
  // may override to fuse/batch across sequences.
  virtual EngineStepOutput step(KvAccessor& accessor,
                                const EngineStepInput& input,
                                const StepHooks* hooks = nullptr) {
    EngineStepOutput output;
    output.results.reserve(input.items.size());
    for (const EngineStepInput::Item& item : input.items) {
      assert(item.seq != nullptr &&
             "EngineStepInput::Item.seq must be non-null");
      if (item.decode) {
        assert(item.tokens.size() == 1 &&
               "decode items carry exactly one token");
        output.results.push_back(decode_step(accessor, *item.seq,
                                             item.tokens.front(), hooks));
      } else {
        assert(!item.tokens.empty() && "prefill items carry >= 1 token");
        output.results.push_back(
            prefill_chunk(accessor, *item.seq, item.tokens, hooks));
      }
    }
    return output;
  }
};

}  // namespace engine
