#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

#include "kv/block_store.h"

namespace engine {

// Pinned-host tier of the block store: one contiguous pool of fixed-size
// blocks where block_id is the slot index. With Pinning::Auto on a CUDA
// build the pool is cudaHostAllocMapped memory, so the same bytes are
// readable from host code and from kernels through mapped_block(). On hosts
// without CUDA (or with Pinning::Disabled) it degrades to an ordinary
// aligned host allocation and transfers are plain host copies.
class RamBackend final : public IBlockStore {
 public:
  enum class Pinning { Auto, Disabled };

  // pool_bytes is the host-tier budget (EngineConfig::host_pool_bytes); the
  // usable size is rounded down to whole blocks. Throws std::invalid_argument
  // for zero, std::runtime_error when Pinning::Auto cannot map device memory.
  explicit RamBackend(std::uint64_t pool_bytes, Pinning pinning = Pinning::Auto);
  ~RamBackend() override;

  RamBackend(const RamBackend&) = delete;
  RamBackend& operator=(const RamBackend&) = delete;

  std::uint64_t pool_bytes() const { return pool_bytes_; }
  std::size_t capacity_blocks() const { return capacity_blocks_; }
  // True when the pool is pinned and device-mapped.
  bool pinned() const { return pinned_; }

  // Slot address on the host side; nullptr when block_id is out of range.
  std::uint8_t* host_block(BlockId block_id);
  const std::uint8_t* host_block(BlockId block_id) const;
  // Device-visible address of the same slot (equal to host_block() under
  // unified addressing or the host fallback); nullptr when out of range.
  std::uint8_t* mapped_block(BlockId block_id);

  void submit(std::span<FetchRequest> requests) override;
  void finish(std::span<FetchRequest> requests) override;
  void demote(std::span<FetchRequest> blocks) override;

  // Waits for all enqueued transfers on the internal stream.
  void synchronize();

 private:
  struct CudaState;

  void init_pinned();
  std::uint8_t* slot(std::size_t index) const;
  void accept(FetchRequest& request) const;
  void enqueue(std::span<FetchRequest> requests, bool to_gpu);

  std::uint8_t* pool_ = nullptr;
  std::uint8_t* pool_device_ = nullptr;
  std::uint64_t pool_bytes_ = 0;
  std::size_t capacity_blocks_ = 0;
  bool pinned_ = false;
  std::unique_ptr<CudaState> cuda_;
};

}  // namespace engine
