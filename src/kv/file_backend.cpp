#include "kv/file_backend.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>

namespace engine {
namespace {

bool read_block(int fd, std::uint8_t* destination, std::uint64_t offset) {
  std::size_t done = 0;
  while (done < kFetchBlockBytes) {
    const ssize_t got =
        ::pread(fd, destination + done, kFetchBlockBytes - done,
                static_cast<off_t>(offset + done));
    if (got < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (got == 0) {
      std::memset(destination + done, 0, kFetchBlockBytes - done);
      return true;
    }
    done += static_cast<std::size_t>(got);
  }
  return true;
}

bool write_block(int fd, const std::uint8_t* source, std::uint64_t offset) {
  std::size_t done = 0;
  while (done < kFetchBlockBytes) {
    const ssize_t put =
        ::pwrite(fd, source + done, kFetchBlockBytes - done,
                 static_cast<off_t>(offset + done));
    if (put < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    done += static_cast<std::size_t>(put);
  }
  return true;
}

}  // namespace

struct FileBackend::Impl {
  struct Task {
    BlockId block_id;
    std::uint8_t* memory;
    bool write;
    FetchStatus* status;
  };

  std::filesystem::path path;
  int fd = -1;
  std::size_t capacity_blocks = 0;

  std::mutex mutex;
  std::condition_variable work_ready;
  std::condition_variable idle;
  std::deque<Task> queue;
  std::size_t active = 0;
  bool stop = false;
  std::thread worker;

  void run() {
    for (;;) {
      Task task{};
      {
        std::unique_lock<std::mutex> lock(mutex);
        work_ready.wait(lock, [this] { return stop || !queue.empty(); });
        if (queue.empty()) {
          if (stop) return;
          continue;
        }
        task = queue.front();
        queue.pop_front();
        ++active;
      }
      const std::uint64_t offset = task.block_id * kFetchBlockBytes;
      const bool ok = task.write ? write_block(fd, task.memory, offset)
                                 : read_block(fd, task.memory, offset);
      {
        std::lock_guard<std::mutex> lock(mutex);
        *task.status = ok ? FetchStatus::Done : FetchStatus::Failed;
        --active;
        if (queue.empty() && active == 0) idle.notify_all();
      }
    }
  }

  ~Impl() {
    {
      std::lock_guard<std::mutex> lock(mutex);
      stop = true;
    }
    work_ready.notify_all();
    if (worker.joinable()) worker.join();
    if (fd >= 0) ::close(fd);
  }
};

FileBackend::FileBackend(const std::filesystem::path& path, std::size_t capacity_blocks)
    : impl_(std::make_unique<Impl>()) {
  if (capacity_blocks == 0)
    throw std::invalid_argument("FileBackend: capacity must be > 0");
  impl_->path = path;
  impl_->capacity_blocks = capacity_blocks;
  impl_->fd = ::open(path.c_str(), O_RDWR | O_CREAT, 0644);
  if (impl_->fd < 0)
    throw std::runtime_error("FileBackend: cannot open " + path.string());

  struct stat info {};
  if (::fstat(impl_->fd, &info) != 0)
    throw std::runtime_error("FileBackend: cannot stat " + path.string());
  const auto required = static_cast<off_t>(capacity_blocks * kFetchBlockBytes);
  if (info.st_size < required && ::ftruncate(impl_->fd, required) != 0)
    throw std::runtime_error("FileBackend: cannot size " + path.string());

  impl_->worker = std::thread([impl = impl_.get()] { impl->run(); });
}

FileBackend::~FileBackend() = default;

std::size_t FileBackend::capacity_blocks() const { return impl_->capacity_blocks; }
const std::filesystem::path& FileBackend::path() const { return impl_->path; }

void FileBackend::enqueue(std::span<FetchRequest> requests, bool write) {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  for (FetchRequest& request : requests) {
    request.status = FetchStatus::Invalid;
    if (request.block_id == kInvalidBlockId ||
        request.block_id >= impl_->capacity_blocks || request.gpu_addr == nullptr)
      continue;
    request.status = FetchStatus::Pending;
    impl_->queue.push_back(Impl::Task{request.block_id, request.gpu_addr, write,
                                     &request.status});
  }
  impl_->work_ready.notify_all();
}

void FileBackend::submit(std::span<FetchRequest> requests) { enqueue(requests, false); }
void FileBackend::demote(std::span<FetchRequest> blocks) { enqueue(blocks, true); }

void FileBackend::finish(std::span<FetchRequest> requests) {
  (void)requests;
  synchronize();
}

void FileBackend::synchronize() {
  std::unique_lock<std::mutex> lock(impl_->mutex);
  impl_->idle.wait(lock, [this] { return impl_->queue.empty() && impl_->active == 0; });
}

}  // namespace engine
