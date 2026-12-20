// Single-token GDN step: the same recurrent update as a one-token prefill
// chunk, kept as its own entry point for the decode loop.

#include <cstdint>

#include "kernels/gdn_ops.h"

namespace engine {

void gdn_decode_step(const GdnStateLayout& layout, std::uint8_t* state_ptr,
                     const float* token_input, void* stream) {
  gdn_prefill_chunk(layout, state_ptr, token_input, 1, stream);
}

}  // namespace engine
