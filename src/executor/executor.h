#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "core/contracts.h"
#include "core/sequence.h"
#include "model/model_desc.h"

namespace engine {

// --------------------------------------------------------------- KV accessor

// One QSA layer's slice of a flat, GPU-resident KV arena: slot s of the layer
// starts at base + s * block_bytes.
struct ContiguousKvLayout {
  LayerId layer = kInvalidLayerId;
  std::uint8_t* base = nullptr;
  std::uint64_t block_bytes = 0;
  std::uint64_t slot_capacity = 0;
};

// KvAccessor over one contiguous arena per QSA layer (the single-sequence
// prototype). Entries come from the sequence's own block tables; no
// allocation happens here.
class ContiguousKvAccessor final : public KvAccessor {
 public:
  explicit ContiguousKvAccessor(std::vector<ContiguousKvLayout> layers);

  std::span<const BlockTableEntry> entries_for_layer(const Sequence& seq,
                                                     LayerId layer) const override;
  const std::uint8_t* block_data(LayerId layer,
                                 const BlockTableEntry& entry) const override;
  bool is_resident_at_attention(const BlockTableEntry& entry) const override;

  const ContiguousKvLayout* layout_for(LayerId layer) const;

 private:
  std::vector<ContiguousKvLayout> layers_;
};

// ------------------------------------------------------------- layer dispatch

enum class LayerKind : std::uint8_t { Gdn, Qsa };

// Everything one layer needs for one forward step.
struct LayerContext {
  Sequence& seq;
  LayerId layer = kInvalidLayerId;
  std::span<const TokenId> tokens;  // the whole step's tokens (chunk or 1)
  bool decode = false;
  KvAccessor& kv;
};

// Compute backend of the executor. The executor owns scheduling, sequence
// bookkeeping and hook firing; an implementation supplies the math (CUDA
// kernels in production, small references in tests). Implementations must be
// stateless with respect to the sequence: all state lives in the sequence, its
// GDN handle and the KV accessor.
class LayerOps {
 public:
  virtual ~LayerOps() = default;
  virtual void gdn_layer(LayerContext& ctx) = 0;
  // Indexer + attention for one QSA layer; returns one selection per token
  // (the executor fires them through StepHooks in ascending layer order).
  virtual std::vector<IndexerSelection> qsa_layer(LayerContext& ctx) = 0;
  virtual void moe(LayerContext& ctx) = 0;
  virtual void lm_head(Sequence& seq, TokenId last_token,
                       std::vector<float>& logits) = 0;
  // Optional n-gram epilogue, called once at the configured n-gram layer.
  virtual void ngram_epilogue(LayerContext& ctx) { (void)ctx; }
  // Returns per-sequence state (GDN handle, per-sequence caches) to its
  // owners when the scheduler retires a sequence. The handle comes from
  // Sequence::gdn_handle and must be released exactly once.
  virtual void release_sequence_state(SeqId seq, GdnStateHandle handle) {
    (void)seq;
    (void)handle;
  }
};

struct ExecutorOptions {
  LayerId ngram_layer = 2;
};

// Executor for one sequence at a time over any KvAccessor. The layer schedule
// is derived from ModelDesc (3x GDN + 1x QSA pattern); every layer must be
// classified as GDN or QSA.
class Executor final : public IExecutor {
 public:
  Executor(const ModelDesc& desc, LayerOps& ops, ExecutorOptions options = {});
  ~Executor() override;

  SeqStepOutput prefill_chunk(KvAccessor& accessor, Sequence& seq,
                             std::span<const TokenId> tokens,
                             const StepHooks* hooks = nullptr) override;
  SeqStepOutput decode_step(KvAccessor& accessor, Sequence& seq, TokenId token,
                            const StepHooks* hooks = nullptr) override;

  LayerKind kind_of(LayerId layer) const;
  std::size_t layer_count() const { return plan_.size(); }

 private:
  void build_plan();
  SeqStepOutput run(KvAccessor& accessor, Sequence& seq,
                    std::span<const TokenId> tokens, bool decode,
                    const StepHooks* hooks);

  ModelDesc desc_;
  LayerOps& ops_;
  ExecutorOptions options_;
  std::vector<LayerKind> plan_;
};

}  // namespace engine
