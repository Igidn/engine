#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <vector>

#include "core/block_table.h"

namespace engine {

// A quantized row read straight out of the mmap'ed n-gram table: no
// dequantized embedding is materialised.
struct NgramRowSpan {
  const std::uint8_t* data = nullptr;
  std::size_t bytes = 0;
  std::uint64_t row = 0;
};

// Sparse reader for the n-gram embedding table (the GGUF's second file).
// Backed by a read-only mmap: rows are returned as spans into the mapping,
// the page cache decides residency, and pretouch_async() advises readahead
// bounded by the configured budget.
class NgramService {
 public:
  struct Info {
    std::uint32_t rows = 0;
    std::uint32_t row_dim = 0;
    std::uint32_t row_bytes = 0;
    std::uint64_t table_bytes = 0;
  };

  // budget_bytes caps pretouch readahead (0 = the whole table).
  static NgramService open(const std::filesystem::path& ngram_path,
                           std::uint64_t budget_bytes);
  NgramService(NgramService&&) noexcept;
  NgramService& operator=(NgramService&&) noexcept;
  ~NgramService();
  NgramService(const NgramService&) = delete;
  NgramService& operator=(const NgramService&) = delete;

  const Info& info() const;
  std::uint64_t budget_bytes() const;

  // Stable hashed row for a token. Multiple tokens map independently and
  // duplicates are preserved.
  std::uint64_t row_for_token(TokenId token) const;
  std::vector<NgramRowSpan> lookup_rows(std::span<const TokenId> token_ids) const;
  // Row indices taken directly (callers that already hashed); out-of-range
  // indices are skipped.
  std::vector<NgramRowSpan> lookup_hashes(std::span<const std::uint64_t> row_indices) const;

  // Advises the kernel to read ahead the budgeted part of the table on a
  // background thread. wait_pretouch() joins it; the destructor does too.
  void pretouch_async();
  void wait_pretouch();

  // Resident bytes of the table region (mincore) and the file-backed bytes
  // that may be reclaimed under memory pressure.
  std::uint64_t resident_bytes() const;
  std::uint64_t evictable_bytes() const;

 private:
  struct Impl;
  explicit NgramService(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace engine
