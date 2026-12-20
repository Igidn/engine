#include "kv/nvme_backend.h"

#include <stdexcept>
#include <utility>

#include "kv/file_backend.h"

namespace engine {

struct NvmeBackend::Impl {
  std::filesystem::path device_path;
  std::unique_ptr<FileBackend> staging;
};

NvmeBackend::NvmeBackend(Config config) : impl_(std::make_unique<Impl>()) {
  if (config.staging_path.empty())
    throw std::invalid_argument("NvmeBackend: staging path is required");
  if (config.capacity_blocks == 0)
    throw std::invalid_argument("NvmeBackend: capacity must be > 0");
  if (!config.device_path.empty())
    throw std::runtime_error(
        "NvmeBackend: the NVMe hardware transport is not part of this build");

  impl_->device_path = std::move(config.device_path);
  impl_->staging =
      std::make_unique<FileBackend>(config.staging_path, config.capacity_blocks);
}

NvmeBackend::~NvmeBackend() = default;

void NvmeBackend::submit(std::span<FetchRequest> requests) {
  impl_->staging->submit(requests);
}

void NvmeBackend::finish(std::span<FetchRequest> requests) {
  impl_->staging->finish(requests);
}

void NvmeBackend::demote(std::span<FetchRequest> blocks) {
  impl_->staging->demote(blocks);
}

bool NvmeBackend::hardware_backed() const { return false; }

std::size_t NvmeBackend::capacity_blocks() const {
  return impl_->staging->capacity_blocks();
}

}  // namespace engine
