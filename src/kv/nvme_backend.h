#pragma once

#include <cstddef>
#include <filesystem>
#include <memory>
#include <span>

#include "kv/block_store.h"

namespace engine {

// NVMe tier over the shared IBlockStore contract. The hardware transport
// (submission/completion rings, doorbell mapping, device control) is gated on
// dedicated NVMe hardware and built separately; this interface implementation
// serves the tier from a staging file so the block manager, scheduler and
// tests can use `nvme` configurations before that transport exists.
// hardware_backed() reports which path is active.
class NvmeBackend final : public IBlockStore {
 public:
  struct Config {
    // Block device the hardware transport would drive. Empty (or absent)
    // selects the staging-file fallback; a present device is rejected until
    // the transport is built.
    std::filesystem::path device_path;
    std::filesystem::path staging_path;
    std::size_t capacity_blocks = 0;
  };

  // Throws std::invalid_argument for an empty staging path or zero capacity,
  // std::runtime_error when a device path is configured but the hardware
  // transport is not available, and on I/O failure.
  explicit NvmeBackend(Config config);
  ~NvmeBackend() override;

  NvmeBackend(const NvmeBackend&) = delete;
  NvmeBackend& operator=(const NvmeBackend&) = delete;

  void submit(std::span<FetchRequest> requests) override;
  void finish(std::span<FetchRequest> requests) override;
  void demote(std::span<FetchRequest> blocks) override;

  bool hardware_backed() const;
  std::size_t capacity_blocks() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace engine
