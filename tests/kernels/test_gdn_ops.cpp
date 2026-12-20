#include <cstdint>
#include <iostream>
#include <vector>

#include "kernels/gdn_ops.h"
#include "state/gdn_state_pool.h"

namespace {

int failures = 0;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << ": " #cond \
                      << "\n";                                                 \
            ++failures;                                                        \
        }                                                                      \
    } while (0)

engine::GdnStateLayout test_layout() {
    engine::ModelDesc desc;
    desc.gdn_layers = {0, 2};
    desc.qsa_layers = {1, 3};
    engine::GdnModelDims dims;
    dims.num_heads = 2;
    dims.head_dim_k = 3;
    dims.head_dim_v = 2;
    dims.conv_channels = 8;
    dims.conv_kernel_taps = 3;
    dims.alignment_bytes = 64;
    return engine::compute_layout(desc, dims);
}

std::vector<float> make_inputs(std::uint32_t tokens, std::size_t per_token) {
    std::vector<float> input(tokens * per_token);
    for (std::size_t i = 0; i < input.size(); ++i) {
        input[i] = 0.1f * static_cast<float>(static_cast<int>(i % 9) - 4);
    }
    // Keep gates in a sane range: beta in [0.25, 1], decay in [0.5, 0.95].
    for (std::uint32_t t = 0; t < tokens; ++t) {
        float* base = input.data() + t * per_token;
        base[per_token - 4] = 0.25f + 0.1f * static_cast<float>(t % 4);
        base[per_token - 3] = 0.5f + 0.1f * static_cast<float>(t % 5);
        base[per_token - 2] = 0.9f;
        base[per_token - 1] = 0.8f;
    }
    return input;
}

void test_input_size() {
    const engine::GdnStateLayout layout = test_layout();
    // Per layer: heads * (dk + dv + 2) = 2 * (3 + 2 + 2) = 14.
    CHECK(engine::gdn_token_input_floats(layout) == 28);
    CHECK(engine::gdn_token_input_floats(engine::GdnStateLayout{}) == 0);
}

void test_chunked_equals_oneshot() {
    const engine::GdnStateLayout layout = test_layout();
    const std::size_t per_token = engine::gdn_token_input_floats(layout);
    constexpr std::uint32_t kTokens = 5;
    const std::vector<float> input = make_inputs(kTokens, per_token);
    const std::size_t state_floats = layout.state_bytes_per_seq() / sizeof(float);

    std::vector<float> one_shot(state_floats, 0.0f);
    engine::gdn_reference_chunk(layout, one_shot.data(), input.data(), kTokens);

    std::vector<float> chunked(state_floats, 0.0f);
    std::uint32_t position = 0;
    for (const std::uint32_t chunk : {1u, 2u, 2u}) {
        engine::gdn_reference_chunk(layout, chunked.data(),
                                    input.data() + position * per_token, chunk);
        position += chunk;
    }
    CHECK(position == kTokens);
    CHECK(one_shot == chunked);
    CHECK(one_shot != std::vector<float>(state_floats, 0.0f));
}

void test_single_step_math() {
    engine::ModelDesc desc;
    desc.gdn_layers = {0};
    engine::GdnModelDims dims;
    dims.num_heads = 1;
    dims.head_dim_k = 2;
    dims.head_dim_v = 2;
    dims.conv_channels = 4;
    dims.conv_kernel_taps = 2;
    dims.alignment_bytes = 1;
    const engine::GdnStateLayout layout = engine::compute_layout(desc, dims);

    std::vector<float> state(layout.state_bytes_per_seq() / sizeof(float), 0.0f);
    // S = [[1, 2], [3, 4]]
    state[0] = 1.0f;
    state[1] = 2.0f;
    state[2] = 3.0f;
    state[3] = 4.0f;

    // Token input: k = [1, 0], v = [5, 6], beta = 1, decay = 1.
    const std::vector<float> token{1.0f, 0.0f, 5.0f, 6.0f, 1.0f, 1.0f};
    engine::gdn_reference_chunk(layout, state.data(), token.data(), 1);
    CHECK(state[0] == 5.0f);
    CHECK(state[1] == 6.0f);
    CHECK(state[2] == 3.0f);
    CHECK(state[3] == 4.0f);

    std::vector<float> decayed(layout.state_bytes_per_seq() / sizeof(float), 0.0f);
    decayed[0] = 1.0f;
    decayed[1] = 2.0f;
    decayed[2] = 3.0f;
    decayed[3] = 4.0f;
    // beta = 1, decay = 0.5: S <- 0.5 S + outer(k, v - 0.5 S^T k)
    const std::vector<float> half{1.0f, 0.0f, 5.0f, 6.0f, 1.0f, 0.5f};
    engine::gdn_reference_chunk(layout, decayed.data(), half.data(), 1);
    CHECK(decayed[0] == 5.0f);   // 0.5*1 + (5 - 0.5*1)
    CHECK(decayed[1] == 6.0f);   // 0.5*2 + (6 - 0.5*2)
    CHECK(decayed[2] == 1.5f);   // 0.5*3
    CHECK(decayed[3] == 2.0f);   // 0.5*4
}

void test_layers_are_independent() {
    const engine::GdnStateLayout layout = test_layout();
    const std::size_t per_token = engine::gdn_token_input_floats(layout);
    const std::vector<float> input = make_inputs(1, per_token);
    const std::size_t state_floats = layout.state_bytes_per_seq() / sizeof(float);

    std::vector<float> full(state_floats, 0.0f);
    engine::gdn_reference_chunk(layout, full.data(), input.data(), 1);

    for (const engine::GdnLayerLayout& layer : layout.layers) {
        std::vector<float> single(state_floats, 0.0f);
        std::vector<float> layer_input(per_token, 0.0f);
        std::size_t offset = 0;
        for (const engine::GdnLayerLayout& other : layout.layers) {
            const std::size_t span = other.num_heads * (other.head_dim_k + other.head_dim_v + 2);
            if (other.layer == layer.layer) {
                for (std::size_t i = 0; i < span; ++i) layer_input[offset + i] = input[offset + i];
            }
            offset += span;
        }
        engine::gdn_reference_chunk(layout, single.data(), layer_input.data(), 1);
        const std::size_t begin = layout.offset_of(layer.layer).value_or(0) / sizeof(float);
        for (std::size_t i = 0; i < layer.recurrent_state_bytes / sizeof(float); ++i) {
            CHECK(full[begin + i] == single[begin + i]);
        }
    }
}

}  // namespace

int main() {
    test_input_size();
    test_chunked_equals_oneshot();
    test_single_step_math();
    test_layers_are_independent();
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "all gdn ops checks passed\n";
    return 0;
}
