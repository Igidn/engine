// Device-side round trip of the KV row codec: quantize k/v/indexer blocks on
// the GPU, read every element back and compare with the host codec. Requires
// a CUDA device (CTest label "gpu").

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <vector>

#include "kernels/kv_quant.h"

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

__global__ void store_row_kernel(engine::KvRowLayout rows, std::uint8_t* row,
                                 const float* k, const float* v,
                                 const float* indexer) {
    for (std::uint32_t block = threadIdx.x; block < rows.blocks(); block += blockDim.x) {
        const std::uint32_t first = block * engine::kKvBlockElements;
        const float* source = nullptr;
        if (first < rows.kv_dim) {
            source = k + first;
        } else if (first < rows.indexer_offset()) {
            source = v + (first - rows.kv_dim);
        } else {
            source = indexer + (first - rows.indexer_offset());
        }
        engine::kv_store_block(
            row + static_cast<std::size_t>(block) * engine::kv_block_bytes(rows.dtype),
            rows.dtype, source);
    }
}

__global__ void load_row_kernel(engine::KvRowLayout rows, const std::uint8_t* row,
                               float* out) {
    for (std::uint32_t i = threadIdx.x; i < rows.elements(); i += blockDim.x)
        out[i] = engine::kv_row_element(row, rows, i);
}

int check_dtype(engine::KvDtype dtype) {
    const engine::KvRowLayout rows{dtype, 32, 32};
    std::vector<float> k(32), v(32), indexer(32);
    for (std::uint32_t i = 0; i < 32; ++i) {
        k[i] = 1.0f + 0.3f * static_cast<float>(i);
        v[i] = -2.0f + 0.1f * static_cast<float>(i);
        indexer[i] = 50.0f - 0.7f * static_cast<float>(i);
    }

    std::uint8_t* row = nullptr;
    float* device_k = nullptr;
    float* device_v = nullptr;
    float* device_indexer = nullptr;
    float* device_out = nullptr;
    if (cudaMalloc(reinterpret_cast<void**>(&row), rows.row_bytes()) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&device_k), k.size() * sizeof(float)) !=
            cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&device_v), v.size() * sizeof(float)) !=
            cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&device_indexer),
                   indexer.size() * sizeof(float)) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&device_out),
                   rows.elements() * sizeof(float)) != cudaSuccess) {
        std::fprintf(stderr, "CUDA allocation failed\n");
        return 1;
    }
    cudaMemcpy(device_k, k.data(), k.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(device_v, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(device_indexer, indexer.data(), indexer.size() * sizeof(float),
               cudaMemcpyHostToDevice);

    store_row_kernel<<<1, 128>>>(rows, row, device_k, device_v, device_indexer);
    load_row_kernel<<<1, 128>>>(rows, row, device_out);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        std::fprintf(stderr, "CUDA kernel failed: %s\n", cudaGetErrorString(cudaGetLastError()));
        return 1;
    }

    std::vector<float> device_values(rows.elements());
    cudaMemcpy(device_values.data(), device_out, rows.elements() * sizeof(float),
               cudaMemcpyDeviceToHost);

    std::vector<std::uint8_t> host_row(rows.row_bytes());
    engine::kv_store_row(host_row.data(), rows, k.data(), v.data(), indexer.data());
    int failures = 0;
    for (std::uint32_t i = 0; i < rows.elements(); ++i) {
        const float expected = engine::kv_row_element(host_row.data(), rows, i);
        if (std::fabs(device_values[i] - expected) > 1e-6f) {
            std::fprintf(stderr, "dtype %d element %u: device %f != host %f\n",
                         static_cast<int>(dtype), i, device_values[i], expected);
            ++failures;
        }
    }

    cudaFree(device_out);
    cudaFree(device_indexer);
    cudaFree(device_v);
    cudaFree(device_k);
    cudaFree(row);
    return failures;
}

}  // namespace

int main() {
    CUDA_CHECK(cudaSetDevice(0));
    int failures = 0;
    failures += check_dtype(engine::KvDtype::Q8_0);
    failures += check_dtype(engine::KvDtype::Q4_0);
    if (failures != 0) {
        std::fprintf(stderr, "%d KV element(s) failed\n", failures);
        return 1;
    }
    std::printf("KV row codec round-tripped on device for q8_0 and q4_0\n");
    return 0;
}
