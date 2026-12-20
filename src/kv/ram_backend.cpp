#include "kv/ram_backend.h"

#include <cstring>
#include <new>
#include <stdexcept>

#if defined(ENGINE_HAS_CUDA) && ENGINE_HAS_CUDA
#include <cuda_runtime.h>
#endif

namespace engine {
namespace {

constexpr std::align_val_t kPoolAlignment{4096};

bool is_cuda_available() {
#if defined(ENGINE_HAS_CUDA) && ENGINE_HAS_CUDA
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  return devices > 0;
#else
  return false;
#endif
}

}  // namespace

struct RamBackend::CudaState {
#if defined(ENGINE_HAS_CUDA) && ENGINE_HAS_CUDA
  cudaStream_t stream = nullptr;
  GatherTransfer* staging = nullptr;
  GatherTransfer* staging_device = nullptr;
  std::size_t staging_capacity = 0;
  std::size_t staging_used = 0;
#endif
};

RamBackend::RamBackend(std::uint64_t pool_bytes, Pinning pinning) {
  if (pool_bytes == 0)
    throw std::invalid_argument("RamBackend: pool size must be > 0");
  capacity_blocks_ = static_cast<std::size_t>(pool_bytes / kFetchBlockBytes);
  if (capacity_blocks_ == 0)
    throw std::invalid_argument("RamBackend: pool smaller than one block");
  pool_bytes_ = static_cast<std::uint64_t>(capacity_blocks_) * kFetchBlockBytes;

  if (pinning == Pinning::Auto && is_cuda_available()) {
    init_pinned();
    if (pinned_) return;
  }

  pool_ = static_cast<std::uint8_t*>(
      ::operator new(static_cast<std::size_t>(pool_bytes_), kPoolAlignment));
  pool_device_ = pool_;
}

void RamBackend::init_pinned() {
#if defined(ENGINE_HAS_CUDA) && ENGINE_HAS_CUDA
  if (cudaHostAlloc(reinterpret_cast<void**>(&pool_), pool_bytes_,
                    cudaHostAllocMapped) != cudaSuccess) {
    cudaGetLastError();
    pool_ = nullptr;
    return;
  }
  if (cudaHostGetDevicePointer(reinterpret_cast<void**>(&pool_device_), pool_, 0) !=
      cudaSuccess) {
    cudaGetLastError();
    cudaFreeHost(pool_);
    pool_ = nullptr;
    return;
  }

  auto state = std::make_unique<CudaState>();
  if (cudaStreamCreate(&state->stream) != cudaSuccess) {
    cudaGetLastError();
    cudaFreeHost(pool_);
    pool_ = nullptr;
    return;
  }
  state->staging_capacity = capacity_blocks_;
  const std::size_t staging_bytes = state->staging_capacity * sizeof(GatherTransfer);
  if (cudaHostAlloc(reinterpret_cast<void**>(&state->staging), staging_bytes,
                    cudaHostAllocMapped) != cudaSuccess) {
    cudaGetLastError();
    cudaStreamDestroy(state->stream);
    cudaFreeHost(pool_);
    pool_ = nullptr;
    return;
  }
  if (cudaHostGetDevicePointer(reinterpret_cast<void**>(&state->staging_device),
                              state->staging, 0) != cudaSuccess) {
    cudaGetLastError();
    cudaFreeHost(state->staging);
    cudaStreamDestroy(state->stream);
    cudaFreeHost(pool_);
    pool_ = nullptr;
    return;
  }
  cuda_ = std::move(state);
  pinned_ = true;
#endif
}

RamBackend::~RamBackend() {
#if defined(ENGINE_HAS_CUDA) && ENGINE_HAS_CUDA
  if (pinned_) {
    if (cuda_) {
      if (cuda_->stream != nullptr) cudaStreamDestroy(cuda_->stream);
      if (cuda_->staging != nullptr) cudaFreeHost(cuda_->staging);
    }
    if (pool_ != nullptr) cudaFreeHost(pool_);
    return;
  }
#endif
  ::operator delete(pool_, kPoolAlignment);
}

std::uint8_t* RamBackend::slot(std::size_t index) const {
  return pool_ + index * kFetchBlockBytes;
}

std::uint8_t* RamBackend::host_block(BlockId block_id) {
  return block_id < capacity_blocks_ ? slot(block_id) : nullptr;
}

const std::uint8_t* RamBackend::host_block(BlockId block_id) const {
  return block_id < capacity_blocks_ ? slot(block_id) : nullptr;
}

std::uint8_t* RamBackend::mapped_block(BlockId block_id) {
  return block_id < capacity_blocks_ ? pool_device_ + block_id * kFetchBlockBytes
                                    : nullptr;
}

void RamBackend::accept(FetchRequest& request) const {
  request.status = FetchStatus::Invalid;
  if (request.block_id == kInvalidBlockId || request.block_id >= capacity_blocks_)
    return;
  if (request.gpu_addr == nullptr) return;
  if (request.host_addr == nullptr) request.host_addr = slot(request.block_id);
  if (!is_transfer_aligned(request.gpu_addr) ||
      !is_transfer_aligned(request.host_addr))
    return;
  request.status = FetchStatus::Pending;
}

void RamBackend::enqueue(std::span<FetchRequest> requests, bool to_gpu) {
  std::size_t accepted = 0;
  for (FetchRequest& request : requests) {
    accept(request);
    if (request.status == FetchStatus::Pending) ++accepted;
  }
  if (accepted == 0) return;

#if defined(ENGINE_HAS_CUDA) && ENGINE_HAS_CUDA
  if (pinned_) {
    CudaState& state = *cuda_;
    // The staging array is reused only after the stream drained, so a
    // transfer never reads memory a later launch is overwriting.
    if (state.staging_used + accepted > state.staging_capacity) {
      synchronize();
      state.staging_used = 0;
    }
    std::size_t at = state.staging_used;
    for (FetchRequest& request : requests) {
      if (request.status != FetchStatus::Pending) continue;
      state.staging[at++] = GatherTransfer{
          to_gpu ? request.host_addr : request.gpu_addr,
          to_gpu ? request.gpu_addr : request.host_addr};
    }
    launch_gather_kernel(state.staging_device + state.staging_used,
                         static_cast<int>(accepted), state.stream);
    state.staging_used = at;
    return;
  }
#endif

  if (to_gpu) return;  // fetches complete in finish()
  for (FetchRequest& request : requests) {
    if (request.status != FetchStatus::Pending) continue;
    std::memcpy(request.host_addr, request.gpu_addr, kFetchBlockBytes);
    request.status = FetchStatus::Done;
  }
}

void RamBackend::submit(std::span<FetchRequest> requests) { enqueue(requests, true); }

void RamBackend::finish(std::span<FetchRequest> requests) {
#if defined(ENGINE_HAS_CUDA) && ENGINE_HAS_CUDA
  if (pinned_) {
    const cudaError_t error = cudaStreamSynchronize(cuda_->stream);
    if (error != cudaSuccess) cudaGetLastError();
    const FetchStatus result =
        error == cudaSuccess ? FetchStatus::Done : FetchStatus::Failed;
    for (FetchRequest& request : requests) {
      if (request.status == FetchStatus::Pending) request.status = result;
    }
    return;
  }
#endif
  for (FetchRequest& request : requests) {
    if (request.status != FetchStatus::Pending) continue;
    std::memcpy(request.gpu_addr, request.host_addr, kFetchBlockBytes);
    request.status = FetchStatus::Done;
  }
}

void RamBackend::demote(std::span<FetchRequest> blocks) { enqueue(blocks, false); }

void RamBackend::synchronize() {
#if defined(ENGINE_HAS_CUDA) && ENGINE_HAS_CUDA
  if (pinned_) cudaStreamSynchronize(cuda_->stream);
#endif
}

}  // namespace engine
