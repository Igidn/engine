// Device-side check for the staged gather kernel: copy random host blocks
// into GPU slots, read them back, compare. Requires a CUDA device (CTest
// label "gpu").

#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>

#include "kv/block_store.h"

namespace {

#define CUDA_CHECK(expr)                                                     \
    do {                                                                     \
        const cudaError_t error = (expr);                                    \
        if (error != cudaSuccess) {                                           \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n",                  \
                         cudaGetErrorString(error), __FILE__, __LINE__);      \
            return 1;                                                        \
        }                                                                    \
    } while (0)

}  // namespace

int main() {
    constexpr int kBlocks = 4;
    const std::size_t pool_bytes = kBlocks * engine::kFetchBlockBytes;

    std::uint8_t* host_pool = nullptr;
    CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&host_pool), pool_bytes,
                             cudaHostAllocMapped));
    std::uint8_t* host_pool_device = nullptr;
    CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&host_pool_device),
                                       host_pool, 0));

    std::uint8_t* gpu_pool = nullptr;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&gpu_pool), pool_bytes));

    for (int block = 0; block < kBlocks; ++block) {
        std::memset(host_pool + block * engine::kFetchBlockBytes, block + 1,
                    engine::kFetchBlockBytes);
    }

    engine::GatherTransfer* transfers = nullptr;
    CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&transfers),
                             kBlocks * sizeof(engine::GatherTransfer),
                             cudaHostAllocMapped));
    engine::GatherTransfer* transfers_device = nullptr;
    CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&transfers_device),
                                       transfers, 0));
    for (int block = 0; block < kBlocks; ++block) {
        transfers[block].src = host_pool + block * engine::kFetchBlockBytes;
        transfers[block].dst = gpu_pool + block * engine::kFetchBlockBytes;
    }

    engine::launch_gather_kernel(transfers_device, kBlocks, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    int failures = 0;
    std::uint8_t* readback = new std::uint8_t[pool_bytes];
    CUDA_CHECK(cudaMemcpy(readback, gpu_pool, pool_bytes, cudaMemcpyDeviceToHost));
    for (int block = 0; block < kBlocks; ++block) {
        for (std::uint32_t i = 0; i < engine::kFetchBlockBytes; ++i) {
            if (readback[block * engine::kFetchBlockBytes + i] !=
                static_cast<std::uint8_t>(block + 1)) {
                std::fprintf(stderr, "block %d byte %u mismatch\n", block, i);
                ++failures;
                break;
            }
        }
    }

    delete[] readback;
    cudaFreeHost(transfers);
    cudaFree(gpu_pool);
    cudaFreeHost(host_pool);

    if (failures != 0) {
        std::fprintf(stderr, "%d block(s) failed\n", failures);
        return 1;
    }
    std::printf("staged gather copied %d blocks correctly\n", kBlocks);
    return 0;
}
