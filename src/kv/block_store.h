#pragma once

#include <cstdint>
#include <span>
#include <string_view>

#include "core/block_table.h"

namespace engine {

// One transport unit between tiers: 4 KiB, the size of one indexer block of
// one QSA layer.
inline constexpr std::uint32_t kFetchBlockBytes = 4096;

// Vector width the staged gather kernel copies with, and therefore the
// alignment every transfer address must satisfy.
inline constexpr std::uint32_t kFetchTransferAlignment = 16;

inline bool is_transfer_aligned(const void* address) {
  return reinterpret_cast<std::uintptr_t>(address) % kFetchTransferAlignment == 0;
}

// Lifecycle of one block transfer:
//   Invalid -> Pending (accepted by submit/demote) -> Done | Failed
// Invalid means the request was rejected (bad block id, null or misaligned
// address) and no transfer was issued. Failed means an asynchronous backend
// error surfaced at finish().
enum class FetchStatus : std::uint8_t { Invalid, Pending, Done, Failed };

constexpr std::string_view to_string(FetchStatus status) {
  switch (status) {
    case FetchStatus::Invalid: return "invalid";
    case FetchStatus::Pending: return "pending";
    case FetchStatus::Done: return "done";
    case FetchStatus::Failed: return "failed";
  }
  return "unknown";
}

constexpr bool is_terminal(FetchStatus status) {
  return status == FetchStatus::Done || status == FetchStatus::Failed;
}

// One block transfer between the host tier and the GPU pool.
//
// Fetch (submit/finish): the block is copied from host_addr into gpu_addr.
// Demote: the block is written back from gpu_addr into host_addr.
//
// A null host_addr means "the store's own slot for block_id". Addresses must
// be non-null after that defaulting and aligned to kFetchTransferAlignment.
struct FetchRequest {
  BlockId block_id = kInvalidBlockId;
  std::uint8_t* gpu_addr = nullptr;
  std::uint8_t* host_addr = nullptr;
  FetchStatus status = FetchStatus::Invalid;
};

// Tiered block store, submit/finish shaped:
//   submit(requests) issues fetches and returns immediately; it never blocks.
//   finish(requests) drains outstanding work; results are valid afterwards
//   (implementations that use an internal stream synchronize it here).
//   demote(blocks) starts an asynchronous write-back GPU -> host tier.
// Requests stay owned by the caller and must remain valid until finish().
class IBlockStore {
 public:
  IBlockStore() = default;
  virtual ~IBlockStore() = default;
  IBlockStore(const IBlockStore&) = delete;
  IBlockStore& operator=(const IBlockStore&) = delete;

  virtual void submit(std::span<FetchRequest> requests) = 0;
  virtual void finish(std::span<FetchRequest> requests) = 0;
  virtual void demote(std::span<FetchRequest> blocks) = 0;
};

// One staged copy: `src` is read, `dst` is written, both kFetchBlockBytes.
// Direction is caller-defined (host -> GPU for a fetch, GPU -> host for a
// demote); the kernel only copies.
struct GatherTransfer {
  const std::uint8_t* src = nullptr;
  std::uint8_t* dst = nullptr;
};

// Gathers one block per transfer into the GPU pool on `stream` (a
// cudaStream_t as an opaque pointer so this interface stays CUDA-header
// free). `device_transfers` must point to device-accessible memory holding
// `count` transfers, and is only read until the stream work completes.
// Implemented in src/kernels/staged_fetch.cu.
void launch_gather_kernel(const GatherTransfer* device_transfers, int count,
                          void* stream);

}  // namespace engine
