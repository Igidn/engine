// Host-side checks for the KV row codec: geometry, dtype round trips and the
// k / v / indexer section placement shared by the CUDA kernels.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "kernels/kv_quant.h"
#include "kv/kv_row.h"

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

void test_layout_geometry() {
    {  // Production geometry: 2 kv heads x 256, 128-wide indexer.
        const engine::KvRowLayout q8{engine::KvDtype::Q8_0, 512, 128};
        q8.validate();
        CHECK(q8.elements() == 1152);
        CHECK(q8.blocks() == 36);
        CHECK(q8.row_bytes() == 36 * 34);
        CHECK(q8.physical_block_bytes() == 20 * engine::kFetchBlockBytes);
        CHECK(q8.physical_block_bytes() % engine::kFetchBlockBytes == 0);

        const engine::KvRowLayout q4{engine::KvDtype::Q4_0, 512, 128};
        q4.validate();
        CHECK(q4.row_bytes() == 36 * 18);
        CHECK(q4.physical_block_bytes() == 11 * engine::kFetchBlockBytes);
    }
    const auto throws = [](const engine::KvRowLayout& rows) {
        try {
            rows.validate();
        } catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    };
    CHECK(throws({engine::KvDtype::Q8_0, 0, 32}));   // no k/v
    CHECK(throws({engine::KvDtype::Q8_0, 16, 32}));  // partial block
    CHECK(throws({engine::KvDtype::Q4_0, 32, 8}));   // indexer tail
    CHECK(!throws({engine::KvDtype::Q4_0, 32, 0}));  // no indexer key
}

void test_block_round_trip() {
    for (const engine::KvDtype dtype : {engine::KvDtype::Q8_0, engine::KvDtype::Q4_0}) {
        std::vector<std::uint8_t> block(engine::kv_block_bytes(dtype));
        std::vector<float> values(engine::kKvBlockElements);
        for (int trial = 0; trial < 8; ++trial) {
            float amax = 0.0f;
            for (std::size_t i = 0; i < values.size(); ++i) {
                values[i] = 3.0f * std::sin(0.7f * static_cast<float>(i) + 0.3f * trial) +
                            0.02f * trial;
                amax = std::fmax(amax, std::fabs(values[i]));
            }
            engine::kv_store_block(block.data(), dtype, values.data());
            const float step =
                dtype == engine::KvDtype::Q8_0 ? amax / 127.0f : amax / 8.0f;
            // Half-precision scale storage adds a relative error on top. q4_0
            // is asymmetric ([-8, 7] quanta), so its far extreme can clip one
            // whole step.
            const float tolerance =
                step * (dtype == engine::KvDtype::Q8_0 ? 0.5f : 1.0f) + amax * 6e-4f + 1e-6f;
            for (std::size_t i = 0; i < values.size(); ++i) {
                const float decoded = dtype == engine::KvDtype::Q8_0
                                          ? engine::KvCodecQ8_0::element(block.data(), i)
                                          : engine::KvCodecQ4_0::element(block.data(), i);
                CHECK(std::fabs(decoded - values[i]) <= tolerance);
            }
        }
        // An all-zero block stays zero (zero scale, no NaN).
        std::fill(values.begin(), values.end(), 0.0f);
        engine::kv_store_block(block.data(), dtype, values.data());
        for (std::size_t i = 0; i < values.size(); ++i) {
            const float decoded = dtype == engine::KvDtype::Q8_0
                                      ? engine::KvCodecQ8_0::element(block.data(), i)
                                      : engine::KvCodecQ4_0::element(block.data(), i);
            CHECK(decoded == 0.0f);
        }
    }
}

void test_row_sections() {
    const engine::KvRowLayout rows{engine::KvDtype::Q8_0, 32, 32};
    std::vector<std::uint8_t> row(rows.row_bytes());
    std::vector<float> k(32), v(32), indexer(32);
    for (std::uint32_t i = 0; i < 32; ++i) {
        k[i] = static_cast<float>(i + 1);
        v[i] = -static_cast<float>(i + 1);
        indexer[i] = 100.0f + static_cast<float>(i);
    }
    engine::kv_store_row(row.data(), rows, k.data(), v.data(), indexer.data());
    // q8_0 over 32-element blocks: half a step of the section's own scale plus
    // the fp16 scale rounding.
    const auto tolerance = [](float amax) { return amax / 127.0f * 0.5f + amax * 6e-4f + 1e-6f; };
    const float kv_tolerance = tolerance(32.0f);
    const float indexer_tolerance = tolerance(131.0f);
    for (std::uint32_t i = 0; i < 32; ++i) {
        CHECK(std::fabs(engine::kv_row_element(row.data(), rows, i) - k[i]) <= kv_tolerance);
        CHECK(std::fabs(engine::kv_row_element(row.data(), rows, rows.kv_dim + i) - v[i]) <=
              kv_tolerance);
        CHECK(std::fabs(engine::kv_row_element(row.data(), rows,
                                              rows.indexer_offset() + i) -
                        indexer[i]) <= indexer_tolerance);
    }
}

}  // namespace

int main() {
    test_layout_geometry();
    test_block_round_trip();
    test_row_sections();
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "all KV row checks passed\n";
    return 0;
}
