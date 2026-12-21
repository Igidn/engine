#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

#include "kernels/quant_tables.h"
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

    CHECK(engine::float_to_half(1.0f) == 0x3c00);
    CHECK(engine::float_to_half(-2.0f) == 0xc000);
    CHECK(engine::float_to_half(0.5f) == 0x3800);
    CHECK(engine::float_to_half(0.1f) == 0x2e66);      // round-to-nearest-even
    CHECK(engine::float_to_half(65504.0f) == 0x7bff);
    CHECK(engine::float_to_half(65536.0f) == 0x7c00);  // overflow -> inf
    CHECK(engine::float_to_half(0.0f) == 0x0000);
    CHECK(engine::float_to_half(1e-30f) == 0x0000);    // underflow
    // Round trip through the half grid stays within one half ulp.
    for (const float value : {0.0f, 1.0f, -3.25f, 0.1f, 1234.5f, 1e-5f}) {
        const float round_trip = engine::half_to_float(engine::float_to_half(value));
        CHECK(std::fabs(round_trip - value) <= std::fmax(std::fabs(value) * 1e-3f, 6e-8f));
    }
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

void test_k_quant_super_blocks() {
    {  // q4_K with unit scale and full nibbles is 15 everywhere.
        engine::BlockQ4K block{};
        block.d = 0x3c00;
        block.dmin = 0;
        for (int i = 0; i < 4; ++i) block.scales[i] = 1;
        for (int i = 8; i < 12; ++i) block.scales[i] = 1;
        std::memset(block.qs, 0xff, sizeof(block.qs));
        bool uniform = true;
        for (int i = 0; i < 256; ++i) uniform = uniform && engine::block_element(block, i) == 15.0f;
        CHECK(uniform);
    }
    {  // q5_K: unit scale, full nibbles and every high bit set is 31.
        engine::BlockQ5K block{};
        block.d = 0x3c00;
        for (int i = 0; i < 4; ++i) block.scales[i] = 1;
        for (int i = 8; i < 12; ++i) block.scales[i] = 1;
        std::memset(block.qh, 0xff, sizeof(block.qh));
        std::memset(block.qs, 0xff, sizeof(block.qs));
        bool uniform = true;
        for (int i = 0; i < 256; ++i) uniform = uniform && engine::block_element(block, i) == 31.0f;
        CHECK(uniform);
    }
    {  // q6_K: unit scale and all bits set is 63 - 32 = 31.
        engine::BlockQ6K block{};
        block.d = 0x3c00;
        for (int i = 0; i < 16; ++i) block.scales[i] = 1;
        std::memset(block.ql, 0xff, sizeof(block.ql));
        std::memset(block.qh, 0xff, sizeof(block.qh));
        bool uniform = true;
        for (int i = 0; i < 256; ++i) uniform = uniform && engine::block_element(block, i) == 31.0f;
        CHECK(uniform);
    }
    CHECK(engine::quant_type_info(engine::GgufType::Q4_K).block_bytes == 144);
    CHECK(engine::quant_type_info(engine::GgufType::Q6_K).block_elements == 256);
    CHECK(engine::quantized_row_bytes(engine::GgufType::Q5_K, 512) == 2 * 176);
}

void test_iq_super_blocks() {
    // All-zero weights select grid entry 0 and sign mask 0; the expected
    // magnitude comes straight from the table entry's bytes.
    const auto zero_byte = [](std::uint64_t entry, int index) {
        return static_cast<float>((entry >> (8 * index)) & 0xff);
    };
    {
        engine::BlockIQ2Xxs block{};
        block.d = 0x3c00;
        const float d = 0.25f * 0.5f;
        bool ok = true;
        for (int i = 0; i < 256; ++i) {
            const int j = i % 8;
            ok = ok && engine::block_element(block, i) ==
                           d * zero_byte(engine::quant_tables::iq2xxs_grid[0], j);
        }
        CHECK(ok);
    }
    {
        engine::BlockIQ2Xs block{};
        block.d = 0x3c00;
        const float d = 0.25f * 0.5f;
        bool ok = true;
        for (int i = 0; i < 256; ++i) {
            const int j = i % 8;
            ok = ok && engine::block_element(block, i) ==
                           d * zero_byte(engine::quant_tables::iq2xs_grid[0], j);
        }
        CHECK(ok);
    }
    {
        engine::BlockIQ3S block{};
        block.d = 0x3c00;
        bool ok = true;
        for (int i = 0; i < 256; ++i) {
            const int j = i % 8;
            const int jj = j % 4;
            const std::uint32_t entry = engine::quant_tables::iq3s_grid[0];
            const float expected = static_cast<float>((entry >> (8 * jj)) & 0xff);
            ok = ok && engine::block_element(block, i) == expected;
        }
        CHECK(ok);
    }
    {
        engine::BlockIQ4Xs block{};
        block.d = 0x3c00;
        // scale 0 -> (0 - 32) * 1, nibble 0 -> iq4nl value -127.
        CHECK(engine::block_element(block, 0) == -127.0f * -32.0f);
    }
    CHECK(engine::quant_type_info(engine::GgufType::IQ2_XXS).block_bytes == 66);
    CHECK(engine::quant_type_info(engine::GgufType::IQ3_S).block_bytes == 110);
    CHECK(engine::quantized_row_bytes(engine::GgufType::IQ4_XS, 512) == 2 * 136);
}

void test_bf16() {
    engine::BlockBF16 one{0x3f80};  // 1.0
    CHECK(engine::block_element(one, 0) == 1.0f);
    std::vector<std::uint8_t> bytes;
    append(bytes, engine::BlockBF16{0xc000});  // -2.0
    std::vector<float> out(1, 0.0f);
    engine::dequantize_row(engine::GgufType::BF16, bytes.data(), out.data(), 1);
    CHECK(out[0] == -2.0f);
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

template <typename Block>
void check_chunk_dot(const char* name) {
    std::mt19937 rng(1234 + static_cast<unsigned>(sizeof(Block)));
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_real_distribution<float> value(-1.0f, 1.0f);
    constexpr int kElements = static_cast<int>(engine::BlockTraits<Block>::kElements);
    constexpr int kChunk = engine::ChunkDot<Block>::kChunk;
    constexpr int kChunks = engine::ChunkDot<Block>::kChunksPerBlock;
    int compared = 0;
    int failed = 0;
    float worst = 0.0f;
    for (int trial = 0; trial < 8; ++trial) {
        Block block{};
        auto* bytes = reinterpret_cast<std::uint8_t*>(&block);
        for (std::size_t i = 0; i < sizeof(Block); ++i)
            bytes[i] = static_cast<std::uint8_t>(byte(rng));
        std::vector<float> x(kElements);
        for (float& v : x) v = value(rng);
        for (int chunk = 0; chunk < kChunks; ++chunk) {
            float expected = 0.0f;
            for (int i = 0; i < kChunk; ++i)
                expected += x[i] * engine::block_element(block, chunk * kChunk + i);
            const float actual = engine::ChunkDot<Block>::dot(block, chunk, x.data());
            if (!std::isfinite(expected) || !std::isfinite(actual)) continue;
            ++compared;
            const float error = std::fabs(expected - actual) / (1.0f + std::fabs(expected));
            worst = std::fmax(worst, error);
            if (error > 1e-5f) ++failed;
        }
    }
    std::printf("%-12s chunks %d compared %3d failed %2d worst rel %.3e\n", name,
                kChunks, compared, failed, worst);
    CHECK(compared > 0);
    CHECK(failed == 0);
}

void test_chunk_dot() {
    check_chunk_dot<engine::BlockQ4_0>("q4_0");
    check_chunk_dot<engine::BlockQ8_0>("q8_0");
    check_chunk_dot<engine::BlockIQ4Nl>("iq4_nl");
    check_chunk_dot<engine::BlockIQ4Xs>("iq4_xs");
    check_chunk_dot<engine::BlockIQ2Xxs>("iq2_xxs");
    check_chunk_dot<engine::BlockIQ2Xs>("iq2_xs");
    check_chunk_dot<engine::BlockIQ2S>("iq2_s");
    check_chunk_dot<engine::BlockQ4K>("q4_k");
    check_chunk_dot<engine::BlockQ6K>("q6_k");
    check_chunk_dot<engine::BlockF32>("f32");
}

int main() {
    test_block_sizes_and_traits();
    test_half_conversion();
    test_block_elements();
    test_dequantize_row();
    test_k_quant_super_blocks();
    test_iq_super_blocks();
    test_bf16();
    test_matvec_reference();
    test_chunk_dot();
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "all quant type checks passed\n";
    return 0;
}
