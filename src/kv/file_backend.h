#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>

#include "kv/block_store.h"

namespace engine {

// File-backed fallback tier for environments without pinnable memory. The
// tier is a flat file of kFetchBlockBytes blocks; each request's memory-side
// address (gpu_addr) is the in-memory buffer, and the file itself is the
// host tier (host_addr is ignored).
//
// I/O runs on a background worker so submit()/demote() return immediately;
// finish() waits for outstanding work. A request stays owned by the caller
// and must remain valid until finish() (the worker writes its final status).
// Not safe for concurrent submit/finish from multiple threads.
class FileBackend final : public IBlockStore {
 public:
  // Creates the file if needed and grows it to capacity_blocks blocks.
  // Throws std::runtime_error on I/O failure, std::invalid_argument for a
  // zero capacity.
  FileBackend(const std::filesystem::path& path, std::size_t capacity_blocks);
  ~FileBackend() override;

  FileBackend(const FileBackend&) = delete;
  FileBackend& operator=(const FileBackend&) = delete;

  std::size_t capacity_blocks() const;
  const std::filesystem::path& path() const;

  void submit(std::span<FetchRequest> requests) override;
  void finish(std::span<FetchRequest> requests) override;
  void demote(std::span<FetchRequest> blocks) override;

  // Waits for every enqueued transfer.
  void synchronize();

 private:
  struct Impl;
  void enqueue(std::span<FetchRequest> requests, bool write);

  std::unique_ptr<Impl> impl_;
};

}  // namespace engine
