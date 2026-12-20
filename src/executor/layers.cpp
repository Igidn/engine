#include "executor/executor.h"

#include <stdexcept>
#include <string>

namespace engine {

void Executor::build_plan() {
  if (desc_.n_layers == 0)
    throw std::invalid_argument("Executor: model description has no layers");

  std::vector<int> assigned(desc_.n_layers, -1);
  const auto assign = [&](const std::vector<LayerId>& layers, int kind) {
    for (const LayerId layer : layers) {
      if (layer >= desc_.n_layers)
        throw std::invalid_argument("Executor: layer id out of range");
      if (assigned[layer] != -1)
        throw std::invalid_argument("Executor: layer " + std::to_string(layer) +
                                    " classified more than once");
      assigned[layer] = kind;
    }
  };
  assign(desc_.gdn_layers, 0);
  assign(desc_.qsa_layers, 1);

  plan_.resize(desc_.n_layers);
  for (LayerId layer = 0; layer < desc_.n_layers; ++layer) {
    if (assigned[layer] == -1)
      throw std::invalid_argument("Executor: layer " + std::to_string(layer) +
                                  " is neither GDN nor QSA");
    plan_[layer] = assigned[layer] == 0 ? LayerKind::Gdn : LayerKind::Qsa;
  }

  if (options_.ngram_layer != kInvalidLayerId && options_.ngram_layer >= desc_.n_layers)
    throw std::invalid_argument("Executor: n-gram layer out of range");
}

}  // namespace engine
