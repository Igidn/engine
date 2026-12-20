#include "executor/executor.h"

#include <limits>
#include <stdexcept>

namespace engine {

SeqStepOutput Executor::run(KvAccessor& accessor, Sequence& seq,
                            std::span<const TokenId> tokens, bool decode,
                            const StepHooks* hooks) {
  if (seq.id == kInvalidSeqId)
    throw std::invalid_argument("Executor: sequence has no id");
  if (tokens.size() >
      std::numeric_limits<std::uint32_t>::max() - seq.num_tokens)
    throw std::overflow_error("Executor: sequence token count overflows");

  LayerContext context{seq, kInvalidLayerId, tokens, decode, accessor};
  for (LayerId layer = 0; layer < plan_.size(); ++layer) {
    context.layer = layer;
    if (layer == options_.ngram_layer) ops_.ngram_epilogue(context);
    if (plan_[layer] == LayerKind::Gdn) {
      ops_.gdn_layer(context);
    } else {
      const std::vector<IndexerSelection> selections = ops_.qsa_layer(context);
      if (hooks != nullptr) {
        for (const IndexerSelection& selection : selections)
          hooks->fire_indexer_selection(seq.id, layer, selection);
      }
    }
    ops_.moe(context);
  }

  seq.num_tokens += static_cast<std::uint32_t>(tokens.size());
  SeqStepOutput output;
  output.seq_id = seq.id;
  ops_.lm_head(seq, tokens.back(), output.next_token_logits);
  return output;
}

}  // namespace engine
