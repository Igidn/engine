#include "ngram/ngram_service.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

#include "gguf/gguf_reader.h"

namespace engine {
namespace {

std::uint64_t mix64(std::uint64_t value) {
  value += 0x9E3779B97F4A7C15ull;
  value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9ull;
  value = (value ^ (value >> 27)) * 0x94D049BB133111EBull;
  return value ^ (value >> 31);
}

struct BlockLayout {
  std::uint32_t elements;
  std::uint32_t bytes;
};

std::optional<BlockLayout> block_layout(GgufType type) {
  switch (type) {
    case GgufType::F32: return BlockLayout{1, 4};
    case GgufType::F16: return BlockLayout{1, 2};
    case GgufType::BF16: return BlockLayout{1, 2};
    case GgufType::I8: return BlockLayout{1, 1};
    case GgufType::I16: return BlockLayout{1, 2};
    case GgufType::I32: return BlockLayout{1, 4};
    case GgufType::I64: return BlockLayout{1, 8};
    case GgufType::F64: return BlockLayout{1, 8};
    case GgufType::Q4_0: return BlockLayout{32, 18};
    case GgufType::Q4_1: return BlockLayout{32, 20};
    case GgufType::Q5_0: return BlockLayout{32, 22};
    case GgufType::Q5_1: return BlockLayout{32, 24};
    case GgufType::Q8_0: return BlockLayout{32, 34};
    case GgufType::Q8_1: return BlockLayout{32, 36};
    case GgufType::IQ4_NL: return BlockLayout{32, 18};
    case GgufType::Q2_K: return BlockLayout{256, 84};
    case GgufType::Q3_K: return BlockLayout{256, 110};
    case GgufType::Q4_K: return BlockLayout{256, 144};
    case GgufType::Q5_K: return BlockLayout{256, 176};
    case GgufType::Q6_K: return BlockLayout{256, 210};
    default: return std::nullopt;
  }
}

std::uint64_t row_bytes_for(GgufType type, std::uint32_t dim) {
  const std::optional<BlockLayout> layout = block_layout(type);
  if (!layout)
    throw std::runtime_error("ngram: unsupported tensor type " + std::string(to_string(type)));
  if (dim == 0 || dim % layout->elements != 0)
    throw std::runtime_error("ngram: row dimension is not a multiple of the type block");
  return static_cast<std::uint64_t>(dim / layout->elements) * layout->bytes;
}

const GgufTensorInfo* find_table_tensor(const GgufReader& reader) {
  for (const GgufTensorInfo& tensor : reader.tensors()) {
    std::string name = tensor.name;
    std::transform(name.begin(), name.end(), name.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (name.find("ngram") != std::string::npos) return &tensor;
  }
  if (reader.tensors().size() == 1) return &reader.tensors().front();
  return nullptr;
}

}  // namespace

struct NgramService::Impl {
  Info info;
  std::uint64_t budget = 0;
  std::uint64_t hash_seed = 0x243F6A8885A308D3ull;
  const std::uint8_t* mapping = nullptr;
  std::size_t mapping_bytes = 0;
  const std::uint8_t* table = nullptr;
  std::thread pretouch;

  ~Impl() {
    if (pretouch.joinable()) pretouch.join();
    if (mapping != nullptr) ::munmap(const_cast<std::uint8_t*>(mapping), mapping_bytes);
  }

  void join_pretouch() {
    if (pretouch.joinable()) pretouch.join();
  }
};

NgramService::NgramService(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
NgramService::NgramService(NgramService&&) noexcept = default;
NgramService& NgramService::operator=(NgramService&&) noexcept = default;
NgramService::~NgramService() = default;

NgramService NgramService::open(const std::filesystem::path& ngram_path,
                                std::uint64_t budget_bytes) {
  const GgufReader reader = GgufReader::open(ngram_path);
  const GgufTensorInfo* tensor = find_table_tensor(reader);
  if (tensor == nullptr)
    throw std::runtime_error("ngram: cannot identify the embedding table tensor");
  if (tensor->shape.size() < 2)
    throw std::runtime_error("ngram: embedding table must be at least 2-D");

  auto impl = std::make_unique<Impl>();
  impl->budget = budget_bytes;
  impl->info.row_dim = static_cast<std::uint32_t>(tensor->shape[0]);
  impl->info.rows = static_cast<std::uint32_t>(tensor->shape[1]);
  impl->info.row_bytes = static_cast<std::uint32_t>(row_bytes_for(tensor->type, impl->info.row_dim));
  impl->info.table_bytes =
      static_cast<std::uint64_t>(impl->info.rows) * impl->info.row_bytes;
  if (impl->info.rows == 0 || impl->info.row_bytes == 0)
    throw std::runtime_error("ngram: empty embedding table");

  const int fd = ::open(ngram_path.c_str(), O_RDONLY);
  if (fd < 0) throw std::runtime_error("ngram: cannot open " + ngram_path.string());
  struct stat info {};
  if (::fstat(fd, &info) != 0) {
    ::close(fd);
    throw std::runtime_error("ngram: cannot stat " + ngram_path.string());
  }
  const std::size_t file_bytes = static_cast<std::size_t>(info.st_size);
  void* address = ::mmap(nullptr, file_bytes, PROT_READ, MAP_PRIVATE, fd, 0);
  ::close(fd);
  if (address == MAP_FAILED) throw std::runtime_error("ngram: cannot mmap " + ngram_path.string());

  impl->mapping = static_cast<const std::uint8_t*>(address);
  impl->mapping_bytes = file_bytes;
  const std::uint64_t table_offset = reader.data_offset() + tensor->offset;
  if (table_offset + impl->info.table_bytes > file_bytes) {
    ::munmap(address, file_bytes);
    throw std::runtime_error("ngram: embedding table runs past the end of the file");
  }
  impl->table = impl->mapping + table_offset;
  return NgramService(std::move(impl));
}

const NgramService::Info& NgramService::info() const { return impl_->info; }
std::uint64_t NgramService::budget_bytes() const { return impl_->budget; }

std::uint64_t NgramService::row_for_token(TokenId token) const {
  const std::uint64_t bits =
      static_cast<std::uint64_t>(static_cast<std::uint32_t>(token));
  return mix64(bits ^ impl_->hash_seed) % impl_->info.rows;
}

std::vector<NgramRowSpan> NgramService::lookup_hashes(
    std::span<const std::uint64_t> row_indices) const {
  std::vector<NgramRowSpan> spans;
  spans.reserve(row_indices.size());
  for (const std::uint64_t row : row_indices) {
    if (row >= impl_->info.rows) continue;
    spans.push_back(NgramRowSpan{impl_->table + row * impl_->info.row_bytes,
                                 impl_->info.row_bytes, row});
  }
  return spans;
}

std::vector<NgramRowSpan> NgramService::lookup_rows(
    std::span<const TokenId> token_ids) const {
  std::vector<std::uint64_t> rows;
  rows.reserve(token_ids.size());
  for (const TokenId token : token_ids) rows.push_back(row_for_token(token));
  return lookup_hashes(rows);
}

void NgramService::pretouch_async() {
  impl_->join_pretouch();
  Impl* impl = impl_.get();
  impl->pretouch = std::thread([impl] {
    const std::uint64_t length =
        impl->budget == 0 ? impl->info.table_bytes
                          : std::min<std::uint64_t>(impl->budget, impl->info.table_bytes);
    if (length == 0) return;
    ::madvise(const_cast<std::uint8_t*>(impl->table), static_cast<std::size_t>(length),
              MADV_WILLNEED);
  });
}

void NgramService::wait_pretouch() { impl_->join_pretouch(); }

std::uint64_t NgramService::resident_bytes() const {
  const long page = ::sysconf(_SC_PAGESIZE);
  if (page <= 0) return 0;
  const auto page_size = static_cast<std::uintptr_t>(page);
  const std::uintptr_t begin =
      reinterpret_cast<std::uintptr_t>(impl_->table) & ~(page_size - 1);
  const std::uintptr_t end =
      reinterpret_cast<std::uintptr_t>(impl_->table) + impl_->info.table_bytes;
  const std::size_t length = static_cast<std::size_t>(end - begin);
  const std::size_t pages = (length + page_size - 1) / page_size;
#if defined(__APPLE__)
  using MincoreVec = char;
#else
  using MincoreVec = unsigned char;
#endif
  std::vector<MincoreVec> residency(pages, 0);
  if (::mincore(reinterpret_cast<void*>(begin), length, residency.data()) != 0) return 0;

  std::uint64_t resident = 0;
  for (std::size_t i = 0; i < pages; ++i) {
    if ((residency[i] & 1) == 0) continue;
    const std::uint64_t page_bytes =
        std::min<std::uint64_t>(page_size, impl_->info.table_bytes - i * page_size);
    resident += page_bytes;
  }
  return resident;
}

std::uint64_t NgramService::evictable_bytes() const { return impl_->info.table_bytes; }

}  // namespace engine
