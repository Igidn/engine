// Element-wise comparison of this engine's dequantization against ggml's
// reference implementations for every quant type in the shipped inventory.
// Build-time-only checker; runs on the server where llama.cpp's sources live.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

#include "ggml.h"
#include "ggml-quants.h"

#include "kernels/quant_types.h"

namespace {

int failures = 0;

template <typename GgmlBlock, typename GgmlRow>
void check(const char * name, GgmlRow ggml_row, engine::GgufType type, int elements) {
    std::mt19937 rng(1234);
    for (int trial = 0; trial < 8; ++trial) {
        GgmlBlock block{};
        auto * bytes = reinterpret_cast<std::uint8_t *>(&block);
        for (std::size_t i = 0; i < sizeof(GgmlBlock); ++i) bytes[i] = static_cast<std::uint8_t>(rng());
        std::vector<float> reference(elements);
        std::vector<float> mine(elements);
        ggml_row(&block, reference.data(), elements);
        engine::dequantize_row(type, bytes, mine.data(), elements);
        for (int i = 0; i < elements; ++i) {
            const bool both_nan = std::isnan(reference[i]) && std::isnan(mine[i]);
            const bool same = both_nan || std::memcmp(&reference[i], &mine[i], sizeof(float)) == 0;
            if (!same) {
                std::cerr << "FAIL " << name << " trial " << trial << " element " << i
                          << ": ggml " << reference[i] << " engine " << mine[i] << "\n";
                ++failures;
                return;
            }
        }
    }
    std::cout << "ok " << name << "\n";
}

}  // namespace

int main() {
    check<block_q4_K>("q4_k", dequantize_row_q4_K, engine::GgufType::Q4_K, 256);
    check<block_q5_K>("q5_k", dequantize_row_q5_K, engine::GgufType::Q5_K, 256);
    check<block_q6_K>("q6_k", dequantize_row_q6_K, engine::GgufType::Q6_K, 256);
    check<block_q8_0>("q8_0", dequantize_row_q8_0, engine::GgufType::Q8_0, 32);
    check<block_iq4_nl>("iq4_nl", dequantize_row_iq4_nl, engine::GgufType::IQ4_NL, 32);
    check<block_iq4_xs>("iq4_xs", dequantize_row_iq4_xs, engine::GgufType::IQ4_XS, 256);
    check<block_iq2_xxs>("iq2_xxs", dequantize_row_iq2_xxs, engine::GgufType::IQ2_XXS, 256);
    check<block_iq2_xs>("iq2_xs", dequantize_row_iq2_xs, engine::GgufType::IQ2_XS, 256);
    check<block_iq2_s>("iq2_s", dequantize_row_iq2_s, engine::GgufType::IQ2_S, 256);
    check<block_iq3_s>("iq3_s", dequantize_row_iq3_s, engine::GgufType::IQ3_S, 256);
    check<ggml_bf16_t>("bf16", ggml_bf16_to_fp32_row, engine::GgufType::BF16, 16);

    if (failures != 0) {
        std::cerr << failures << " type(s) diverged\n";
        return 1;
    }
    std::cout << "all dequant types match ggml\n";
    return 0;
}
