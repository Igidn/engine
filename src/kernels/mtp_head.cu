// MTP draft proposal: greedy argmax per position over the head's logits,
// reduced on the device. Ties resolve to the lowest token id, matching the
// host reference.

#include <cuda_runtime.h>
#include <math_constants.h>

#include <cstdint>
#include <stdexcept>
#include <vector>

#include "executor/mtp_head.h"

namespace engine {
namespace {

constexpr int kThreads = 128;

__global__ void argmax_kernel(const float* logits, int vocab, int* out) {
    const int position = blockIdx.x;
    const float* row = logits + static_cast<std::int64_t>(position) * vocab;

    __shared__ float values[kThreads];
    __shared__ int indices[kThreads];

    float best = -CUDART_INF_F;
    int best_index = 0;
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
        if (row[i] > best) {
            best = row[i];
            best_index = i;
        }
    }
    values[threadIdx.x] = best;
    indices[threadIdx.x] = best_index;
    __syncthreads();

    for (int stride = kThreads / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            const bool take = values[threadIdx.x + stride] > values[threadIdx.x] ||
                              (values[threadIdx.x + stride] == values[threadIdx.x] &&
                               indices[threadIdx.x + stride] < indices[threadIdx.x]);
            if (take) {
                values[threadIdx.x] = values[threadIdx.x + stride];
                indices[threadIdx.x] = indices[threadIdx.x + stride];
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) out[position] = indices[0];
}

}  // namespace

std::vector<TokenId> MtpHead::propose(const float* device_logits,
                                     std::uint32_t positions, std::uint32_t vocab,
                                     void* stream) {
    if (positions == 0) return {};
    if (device_logits == nullptr || vocab == 0)
        throw std::invalid_argument("MtpHead::propose: empty logits");
    if (positions > 0x7fffffff || vocab > 0x7fffffff)
        throw std::invalid_argument("MtpHead::propose: dimensions exceed int range");

    int* device_out = nullptr;
    if (cudaMalloc(reinterpret_cast<void**>(&device_out), positions * sizeof(int)) != cudaSuccess) {
        cudaGetLastError();
        throw std::runtime_error("MtpHead::propose: allocation failed");
    }
    argmax_kernel<<<positions, kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        device_logits, static_cast<int>(vocab), device_out);

    std::vector<int> host(positions, 0);
    const cudaError_t copy = cudaMemcpy(host.data(), device_out, positions * sizeof(int),
                                       cudaMemcpyDeviceToHost);
    cudaFree(device_out);
    if (copy != cudaSuccess) {
        cudaGetLastError();
        throw std::runtime_error("MtpHead::propose: result copy failed");
    }
    return std::vector<TokenId>(host.begin(), host.end());
}

}  // namespace engine
