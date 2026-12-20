#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "kernels/quant_types.h"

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

template <typename Block>
void append(std::vector<std::uint8_t>& buffer, const Block& block) {
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(&block);
    buffer.insert(buffer.end(), bytes, bytes + sizeof(Block));
}

void test_block_sizes_and_traits() {
    CHECK(sizeof(engine::BlockQ4_0) == 18);
    CHECK(sizeof(engine::BlockQ4_1) == 20);
    CHECK(sizeof(engine::BlockQ5_0) == 22);
    CHECK(sizeof(engine::BlockQ5_1) == 24);
    CHECK(sizeof(engine::BlockQ8_0) == 34);
    CHECK(sizeof(engine::BlockIQ4Nl) == 18);

    CHECK(engine::quant_type_info(engine::GgufType::Q4_0).block_elements == 32);
    CHECK(engine::quant_type_info(engine::GgufType::Q4_0).block_bytes == 18);
    CHECK(engine::quant_type_info(engine::GgufType::Q8_0).supported);
    CHECK(!engine::quant_type_info(engine::GgufType::Q2_K).supported);
    CHECK(engine::quant_type_info(engine::GgufType::F32).block_elements == 1);

    CHECK(engine::quantized_row_bytes(engine::GgufType::Q8_0, 64) == 68);
    CHECK(engine::quantized_row_bytes(engine::GgufType::IQ4_NL, 32) == 18);
}

void test_half_conversion() {
    CHECK(engine::half_to_float(0x3c00) == 1.0f);
    CHECK(engine::half_to_float(0xbc00) == -1.0f);
    CHECK(engine::half_to_float(0x4000) == 2.0f);
    CHECK(engine::half_to_float(0x3800) == 0.5f);
    CHECK(engine::half_to_float(0x4900) == 10.0f);
    CHECK(engine::half_to_float(0x0000) == 0.0f);
    CHECK(engine::half_to_float(0x8000) == 0.0f);
}

void test_block_elements() {
    engine::BlockQ4_0 q4{0x3c00, {0x21, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}};
    CHECK(engine::block_element(q4, 0) == -7.0f);   // low nibble 1
    CHECK(engine::block_element(q4, 16) == -6.0f);  // high nibble 2

    engine::BlockQ8_0 q8{0x4000, {-5, 3, 0}};
    CHECK(engine::block_element(q8, 0) == -10.0f);
    CHECK(engine::block_element(q8, 1) == 6.0f);

    engine::BlockIQ4Nl iq{0x3c00, {0x0f, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}};
    CHECK(engine::block_element(iq, 0) == 113.0f);
    CHECK(engine::block_element(iq, 16) == -127.0f);

    engine::BlockQ4_1 q41{0x3c00, 0x4000, {0x03}};
    CHECK(engine::block_element(q41, 0) == 5.0f);  // 1 * 3 + 2
}

void test_dequantize_row() {
    std::vector<std::uint8_t> buffer;
    append(buffer, engine::BlockQ8_0{0x3c00, {-1, -2, -3}});
    append(buffer, engine::BlockQ8_0{0x4000, {1, 2, 3}});

    std::vector<float> out(64, 0.0f);
    engine::dequantize_row(engine::GgufType::Q8_0, buffer.data(), out.data(), out.size());
    CHECK(out[0] == -1.0f);
    CHECK(out[1] == -2.0f);
    CHECK(out[2] == -3.0f);
    CHECK(out[32] == 2.0f);
    CHECK(out[33] == 4.0f);
    CHECK(out[34] == 6.0f);
}

void test_matvec_reference() {
    constexpr std::uint64_t kRows = 3;
    constexpr std::uint64_t kCols = 64;  // two Q8_0 blocks per row
    std::vector<std::uint8_t> weights;
    for (std::uint64_t row = 0; row < kRows; ++row) {
        engine::BlockQ8_0 first{0x3c00, {}};
        engine::BlockQ8_0 second{0x3800, {}};
        for (int i = 0; i < 32; ++i) {
            first.qs[i] = static_cast<std::int8_t>(static_cast<int>(row) + i);
            second.qs[i] = static_cast<std::int8_t>(static_cast<int>(row) - i);
        }
        append(weights, first);
        append(weights, second);
    }

    std::vector<float> x(kCols);
    for (std::uint64_t i = 0; i < kCols; ++i) x[i] = static_cast<float>(i % 7) * 0.25f;

    const std::vector<float> y = engine::matvec_reference(
        engine::GgufType::Q8_0, weights.data(), x, kRows, kCols);
    CHECK(y.size() == kRows);

    std::vector<float> row(kCols);
    for (std::uint64_t r = 0; r < kRows; ++r) {
        engine::dequantize_row(engine::GgufType::Q8_0,
                               weights.data() + r * engine::quantized_row_bytes(
                                                                 engine::GgufType::Q8_0, kCols),
                               row.data(), kCols);
        float expected = 0.0f;
        for (std::uint64_t c = 0; c < kCols; ++c) expected += row[c] * x[c];
        CHECK(y[r] == expected);
    }

    bool threw = false;
    try {
        engine::matvec_reference(engine::GgufType::Q8_0, weights.data(), x, kRows, 63);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);
}

}  // namespace

int main() {
    test_block_sizes_and_traits();
    test_half_conversion();
    test_block_elements();
    test_dequantize_row();
    test_matvec_reference();
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "all quant type checks passed\n";
    return 0;
}
