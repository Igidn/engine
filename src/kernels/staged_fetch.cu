// Staged gather between tiers: one 4 KiB block per GatherTransfer.
//
// sm70 (Volta) has no cp.async, TMA or mbarrier, so the copy is a plain
// warp-cooperative vector load/store: uint4 (16 B) accesses, 128 threads per
// block, two vectors per thread for a full 4 KiB block.

#include <cuda_runtime.h>

#include "kv/block_store.h"

namespace engine {
namespace {

__global__ void gather_blocks_kernel(const GatherTransfer* transfers, int count) {
    const int index = blockIdx.x;
    if (index >= count) return;

    const GatherTransfer transfer = transfers[index];
    const uint4* src = reinterpret_cast<const uint4*>(transfer.src);
    uint4* dst = reinterpret_cast<uint4*>(transfer.dst);

    constexpr int kVecsPerBlock = kFetchBlockBytes / sizeof(uint4);
    for (int vec = threadIdx.x; vec < kVecsPerBlock; vec += blockDim.x) {
        dst[vec] = src[vec];
    }
}

}  // namespace

void launch_gather_kernel(const GatherTransfer* device_transfers, int count,
                          void* stream) {
    if (count <= 0 || device_transfers == nullptr) return;
    gather_blocks_kernel<<<count, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        device_transfers, count);
}

}  // namespace engine
