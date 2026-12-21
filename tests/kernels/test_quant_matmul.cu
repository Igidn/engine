// Batched quantized matmul vs the per-token GEMV it generalizes: quantize a
// random matrix and input on the host, run launch_matvec once per token and
// launch_matmul over the whole chunk on the device, and require every output
// element (including row and token tails) to agree. Requires a CUDA device
// (CTest label "gpu").

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "kernels/quant_types.h"

namespace {

#define CUDA_CHECK(expr)                                                     \
    do {                                                                     \
        const cudaError_t error = (expr);                                     \
        if (error != cudaSuccess) {                                           \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n",                  \
                         cudaGetErrorString(error), __FILE__, __LINE__);      \
            return 1;                                                        \
        }                                                                    \
    } while (0)

struct Shape {
    std::uint64_t rows;
    std::uint64_t cols;
    std::uint64_t tokens;
};

// Model-like shapes plus tails that are not multiples of the 64x64 tile.
constexpr Shape kShapes[] = {
    {67, 256, 37}, {260, 8192, 8}, {8192, 256, 8}, {12288, 2048, 16}, {512, 2048, 100},
};

std::vector<float> random_values(std::size_t count, std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> values(count);
    for (float& value : values) value = dist(rng);
    return values;
}

template <typename Block>
void quantize_q8_0(std::vector<std::uint8_t>& bytes, const std::vector<float>& values) {
    constexpr int kElements = 32;
    for (std::size_t base = 0; base < values.size(); base += kElements) {
        Block block{};
        float amax = 0.0f;
        for (int i = 0; i < kElements; ++i) amax = std::max(amax, std::fabs(values[base + i]));
        const float d = amax / 127.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        block.d = engine::float_to_half(d);
        for (int i = 0; i < kElements; ++i) {
            block.qs[i] = static_cast<std::int8_t>(std::round(values[base + i] * id));
        }
        std::memcpy(bytes.data() + base / kElements * sizeof(Block), &block, sizeof(Block));
    }
}

template <typename Block>
void quantize_q4_0(std::vector<std::uint8_t>& bytes, const std::vector<float>& values) {
    constexpr int kElements = 32;
    for (std::size_t base = 0; base < values.size(); base += kElements) {
        Block block{};
        float amax = 0.0f;
        float max = 0.0f;
        for (int i = 0; i < kElements; ++i) {
            const float magnitude = std::fabs(values[base + i]);
            if (amax < magnitude) {
                amax = magnitude;
                max = values[base + i];
            }
        }
        const float d = max / -8.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        block.d = engine::float_to_half(d);
        for (int j = 0; j < kElements / 2; ++j) {
            const int q0 = static_cast<int>(std::round(values[base + j] * id)) + 8;
            const int q1 = static_cast<int>(std::round(values[base + j + kElements / 2] * id)) + 8;
            block.qs[j] = static_cast<std::uint8_t>((q0 < 0 ? 0 : q0 > 15 ? 15 : q0) |
                                                   ((q1 < 0 ? 0 : q1 > 15 ? 15 : q1) << 4));
        }
        std::memcpy(bytes.data() + base / kElements * sizeof(Block), &block, sizeof(Block));
    }
}

template <typename Block>
void quantize_f32(std::vector<std::uint8_t>& bytes, const std::vector<float>& values) {
    std::memcpy(bytes.data(), values.data(), values.size() * sizeof(float));
}

template <typename Block>
void quantize_bf16(std::vector<std::uint8_t>& bytes, const std::vector<float>& values) {
    const std::uint32_t* bits = reinterpret_cast<const std::uint32_t*>(values.data());
    std::uint16_t* out = reinterpret_cast<std::uint16_t*>(bytes.data());
    for (std::size_t i = 0; i < values.size(); ++i)
        out[i] = static_cast<std::uint16_t>((bits[i] + 0x7fffu + ((bits[i] >> 16) & 1u)) >> 16);
}

int check_type(engine::GgufType type, std::mt19937& rng, const char* name, Shape shape) {
    const std::uint64_t kRows = shape.rows;
    const std::uint64_t kCols = shape.cols;
    const std::uint64_t kTokens = shape.tokens;
    const std::uint64_t row_bytes = engine::quantized_row_bytes(type, kCols);
    std::vector<std::uint8_t> weights(static_cast<std::size_t>(row_bytes) * kRows);
    const std::vector<float> values = random_values(kRows * kCols, rng);
    switch (type) {
        case engine::GgufType::Q8_0:
            quantize_q8_0<engine::BlockQ8_0>(weights, values);
            break;
        case engine::GgufType::Q4_0:
            quantize_q4_0<engine::BlockQ4_0>(weights, values);
            break;
        case engine::GgufType::BF16:
            quantize_bf16<engine::BlockBF16>(weights, values);
            break;
        case engine::GgufType::F32:
            quantize_f32<engine::BlockF32>(weights, values);
            break;
        default:
            std::fprintf(stderr, "unsupported test type %s\n", name);
            return 1;
    }
    const std::vector<float> x = random_values(kTokens * kCols, rng);

    std::uint8_t* device_weights = nullptr;
    float* device_x = nullptr;
    float* device_batched = nullptr;
    float* device_single = nullptr;
    if (cudaMalloc(reinterpret_cast<void**>(&device_weights), weights.size()) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&device_x), x.size() * sizeof(float)) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&device_batched),
                   kTokens * kRows * sizeof(float)) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&device_single),
                   kTokens * kRows * sizeof(float)) != cudaSuccess) {
        std::fprintf(stderr, "%s: CUDA allocation failed\n", name);
        return 1;
    }
    cudaMemcpy(device_weights, weights.data(), weights.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(device_x, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice);
    for (std::uint64_t t = 0; t < kTokens; ++t) {
        engine::launch_matvec(type, device_weights, device_x + t * kCols,
                              device_single + t * kRows, kRows, kCols, nullptr);
    }
    engine::launch_matmul(type, device_weights, device_x, device_batched, kRows, kCols,
                          kTokens, nullptr);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        std::fprintf(stderr, "%s: kernel failed: %s\n", name,
                     cudaGetErrorString(cudaGetLastError()));
        return 1;
    }

    std::vector<float> batched(kTokens * kRows);
    std::vector<float> single(kTokens * kRows);
    cudaMemcpy(batched.data(), device_batched, batched.size() * sizeof(float),
               cudaMemcpyDeviceToHost);
    cudaMemcpy(single.data(), device_single, single.size() * sizeof(float),
               cudaMemcpyDeviceToHost);
    cudaFree(device_single);
    cudaFree(device_batched);
    cudaFree(device_x);
    cudaFree(device_weights);

    int failures = 0;
    float worst = 0.0f;
    for (std::size_t i = 0; i < batched.size(); ++i) {
        const float diff = std::fabs(batched[i] - single[i]);
        worst = std::max(worst, diff);
        const float tolerance = 2e-3f * (1.0f + std::fabs(single[i]));
        if (!(diff <= tolerance)) {
            if (failures < 5)
                std::fprintf(stderr, "%s element %zu: batched %f != gemv %f\n", name, i,
                             batched[i], single[i]);
            ++failures;
        }
    }
    std::printf("%-5s %5llu x %5llu x %4llu max |matmul - matvec| = %.3e\n", name,
                static_cast<unsigned long long>(kRows),
                static_cast<unsigned long long>(kCols),
                static_cast<unsigned long long>(kTokens), worst);
    return failures;
}

}  // namespace

int main() {
    CUDA_CHECK(cudaSetDevice(0));
    std::mt19937 rng(1234);
    int failures = 0;
    for (const Shape shape : kShapes) {
        failures += check_type(engine::GgufType::Q8_0, rng, "q8_0", shape);
        failures += check_type(engine::GgufType::Q4_0, rng, "q4_0", shape);
        failures += check_type(engine::GgufType::BF16, rng, "bf16", shape);
        failures += check_type(engine::GgufType::F32, rng, "f32", shape);
    }
    if (failures != 0) {
        std::fprintf(stderr, "%d batched matmul element(s) failed\n", failures);
        return 1;
    }
    std::printf("batched matmul matches per-token GEMV\n");
    return 0;
}
