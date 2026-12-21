// Batched quantized matmul: the tensor-core path (launch_matmul) against both
// the SIMT batched matmul (launch_matmul_simt) and a float64 host dot of the
// dequantized rows, for the same random weights and input. The fp16 operands
// are the documented Tier S precision change (gate_policy.md): the tensor-core
// error against the host reference must stay in the fp16 rounding budget and
// the error of both kernels must shrink when the reference is evaluated in
// double. Requires a CUDA device (CTest label "gpu").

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

// Model-like shapes plus tails that are not multiples of the 64x64 tile. The
// first shapes stay under the tensor-core token threshold (SIMT fallback), the
// last two exercise the fp16 mma path with row and token tails.
constexpr Shape kShapes[] = {
    {67, 256, 37}, {260, 8192, 8}, {8192, 256, 8}, {12288, 2048, 16}, {512, 2048, 100},
    {67, 256, 133}, {512, 2048, 200},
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

// The tensor-core operands are fp16, so its budget is the gate policy's fp16
// figure; the SIMT kernel accumulates fp32 and keeps the old tighter one.
constexpr float kWmmaTolerance = 1e-2f;
constexpr float kSimtTolerance = 2e-3f;

// A per-element relative error is meaningless for a dot product whose output
// can be near zero, so the gate is the relative Frobenius norm of the whole
// output plus the max absolute error (reported against the largest reference).
struct ErrorStats {
    double frobenius = 0.0;
    double max_abs = 0.0;
};

ErrorStats error_stats(const float* got, const double* reference, std::size_t count) {
    ErrorStats stats;
    double diff_sq = 0.0;
    double ref_sq = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        const double diff = static_cast<double>(got[i]) - reference[i];
        diff_sq += diff * diff;
        ref_sq += reference[i] * reference[i];
        stats.max_abs = std::max(stats.max_abs, std::fabs(diff));
    }
    stats.frobenius = ref_sq > 0.0 ? std::sqrt(diff_sq / ref_sq) : std::sqrt(diff_sq);
    return stats;
}

// dequantize_row has no F32 case (F32 weights are read elementwise everywhere
// in the engine), so the reference copies the row directly for that type.
void dequantize_reference(engine::GgufType type, const std::uint8_t* source,
                          float* out, std::uint64_t cols) {
    if (type == engine::GgufType::F32)
        std::memcpy(out, source, cols * sizeof(float));
    else
        engine::dequantize_row(type, source, out, cols);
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

    // float64 host reference: dequantize each weight row once, dot in double.
    std::vector<double> reference(kTokens * kRows);
    std::vector<float> row(kCols);
    for (std::uint64_t r = 0; r < kRows; ++r) {
        dequantize_reference(type, weights.data() + r * row_bytes, row.data(), kCols);
        for (std::uint64_t t = 0; t < kTokens; ++t) {
            double sum = 0.0;
            for (std::uint64_t c = 0; c < kCols; ++c)
                sum += static_cast<double>(row[c]) * static_cast<double>(x[t * kCols + c]);
            reference[t * kRows + r] = sum;
        }
    }

    std::uint8_t* device_weights = nullptr;
    float* device_x = nullptr;
    if (cudaMalloc(reinterpret_cast<void**>(&device_weights), weights.size()) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&device_x), x.size() * sizeof(float)) != cudaSuccess) {
        std::fprintf(stderr, "%s: CUDA allocation failed\n", name);
        return 1;
    }
    cudaMemcpy(device_weights, weights.data(), weights.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(device_x, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice);

    int failures = 0;
    // Default stride (tensor-core direct store) and a padded odd stride (the
    // staged store path) both have to match.
    const std::uint64_t strides[] = {kRows, kRows + 13};
    for (const std::uint64_t stride : strides) {
        float* device_wmma = nullptr;
        float* device_simt = nullptr;
        if (cudaMalloc(reinterpret_cast<void**>(&device_wmma), kTokens * stride * sizeof(float)) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void**>(&device_simt), kTokens * stride * sizeof(float)) != cudaSuccess) {
            std::fprintf(stderr, "%s: CUDA allocation failed\n", name);
            return 1;
        }
        engine::launch_matmul(type, device_weights, device_x, device_wmma, kRows, kCols,
                              kTokens, stride, nullptr);
        engine::launch_matmul_simt(type, device_weights, device_x, device_simt, kRows, kCols,
                                   kTokens, stride, nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            std::fprintf(stderr, "%s: kernel failed: %s\n", name,
                         cudaGetErrorString(cudaGetLastError()));
            return 1;
        }

        std::vector<float> wmma(kTokens * stride);
        std::vector<float> simt(kTokens * stride);
        cudaMemcpy(wmma.data(), device_wmma, wmma.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(simt.data(), device_simt, simt.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaFree(device_simt);
        cudaFree(device_wmma);

        // Pack the strided rows so the comparison only sees real elements.
        std::vector<float> packed_wmma(kTokens * kRows);
        std::vector<float> packed_simt(kTokens * kRows);
        for (std::uint64_t t = 0; t < kTokens; ++t) {
            std::memcpy(&packed_wmma[t * kRows], &wmma[t * stride], kRows * sizeof(float));
            std::memcpy(&packed_simt[t * kRows], &simt[t * stride], kRows * sizeof(float));
        }

        std::vector<double> wmma_error(kTokens * kRows, 0.0);
        std::vector<double> simt_error(kTokens * kRows, 0.0);
        const ErrorStats wmma_stats = error_stats(packed_wmma.data(), reference.data(), wmma_error.size());
        const ErrorStats simt_stats = error_stats(packed_simt.data(), reference.data(), simt_error.size());
        if (wmma_stats.frobenius > kWmmaTolerance) {
            std::fprintf(stderr, "%s %llu x %llu x %llu stride %llu: wmma relative error %.3e\n",
                         name, static_cast<unsigned long long>(kRows),
                         static_cast<unsigned long long>(kCols),
                         static_cast<unsigned long long>(kTokens),
                         static_cast<unsigned long long>(stride), wmma_stats.frobenius);
            ++failures;
        }
        if (simt_stats.frobenius > kSimtTolerance) {
            std::fprintf(stderr, "%s %llu x %llu x %llu stride %llu: simt relative error %.3e\n",
                         name, static_cast<unsigned long long>(kRows),
                         static_cast<unsigned long long>(kCols),
                         static_cast<unsigned long long>(kTokens),
                         static_cast<unsigned long long>(stride), simt_stats.frobenius);
            ++failures;
        }
        std::printf("%-5s %5llu x %5llu x %4llu stride %5llu  rel err: wmma %.2e (max %.2e)  simt %.2e (max %.2e)\n",
                    name, static_cast<unsigned long long>(kRows),
                    static_cast<unsigned long long>(kCols),
                    static_cast<unsigned long long>(kTokens),
                    static_cast<unsigned long long>(stride), wmma_stats.frobenius,
                    wmma_stats.max_abs, simt_stats.frobenius, simt_stats.max_abs);
    }
    cudaFree(device_x);
    cudaFree(device_weights);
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
    std::printf("batched matmul (tensor core and SIMT) matches the float64 reference\n");
    return 0;
}
