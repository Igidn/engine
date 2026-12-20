#include "executor/executor.h"

#include <set>
#include <stdexcept>
#include <utility>

namespace engine {

ContiguousKvAccessor::ContiguousKvAccessor(std::vector<ContiguousKvLayout> layers)
    : layers_(std::move(layers)) {
  std::set<LayerId> seen;
  for (const ContiguousKvLayout& layout : layers_) {
    if (layout.layer == kInvalidLayerId)
      throw std::invalid_argument("ContiguousKvAccessor: invalid layer id");
    if (layout.base == nullptr || layout.block_bytes == 0 || layout.slot_capacity == 0)
      throw std::invalid_argument("ContiguousKvAccessor: incomplete layout");
    if (!seen.insert(layout.layer).second)
      throw std::invalid_argument("ContiguousKvAccessor: duplicate layer");
  }
}

const ContiguousKvLayout* ContiguousKvAccessor::layout_for(LayerId layer) const {
  for (const ContiguousKvLayout& layout : layers_) {
    if (layout.layer == layer) return &layout;
  }
  return nullptr;
}

std::span<const BlockTableEntry> ContiguousKvAccessor::entries_for_layer(
    const Sequence& seq, LayerId layer) const {
  const BlockTable* table = seq.table_for_layer(layer);
  return table == nullptr ? std::span<const BlockTableEntry>{} : table->span();
}

const std::uint8_t* ContiguousKvAccessor::block_data(
    LayerId layer, const BlockTableEntry& entry) const {
  const ContiguousKvLayout* layout = layout_for(layer);
  if (layout == nullptr || !entry.allocated()) return nullptr;
  if (entry.physical_slot >= layout->slot_capacity) return nullptr;
  return layout->base + entry.physical_slot * layout->block_bytes;
}

bool ContiguousKvAccessor::is_resident_at_attention(const BlockTableEntry& entry) const {
  return entry.gpu_resident();
}

Executor::Executor(const ModelDesc& desc, LayerOps& ops, ExecutorOptions options)
    : desc_(desc), ops_(ops), options_(options) {
  build_plan();
}

Executor::~Executor() = default;

LayerKind Executor::kind_of(LayerId layer) const {
  if (layer >= plan_.size()) throw std::out_of_range("Executor::kind_of: layer out of range");
  return plan_[layer];
}

SeqStepOutput Executor::prefill_chunk(KvAccessor& accessor, Sequence& seq,
                                      std::span<const TokenId> tokens,
                                      const StepHooks* hooks) {
  if (tokens.empty()) throw std::invalid_argument("Executor::prefill_chunk: empty chunk");
  return run(accessor, seq, tokens, false, hooks);
}

SeqStepOutput Executor::decode_step(KvAccessor& accessor, Sequence& seq, TokenId token,
                                    const StepHooks* hooks) {
  return run(accessor, seq, std::span<const TokenId>(&token, 1), true, hooks);
}

}  // namespace engine
