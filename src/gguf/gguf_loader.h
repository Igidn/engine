#pragma once

#include <cstdint>
#include <filesystem>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "gguf/gguf_reader.h"
#include "model/model_desc.h"

namespace engine {

// Read-only mapping of one GGUF shard, owned by the LoadedModel that
// produced its TensorViews. Movable; the mapping address never changes.
class MappedFile {
 public:
  MappedFile() = default;
  ~MappedFile();
  MappedFile(MappedFile&& other) noexcept;
  MappedFile& operator=(MappedFile&& other) noexcept;
  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;

  static MappedFile map(const std::filesystem::path& path);

  const std::uint8_t* data() const { return data_; }
  std::size_t size() const { return size_; }
  bool valid() const { return data_ != nullptr; }

 private:
  MappedFile(const std::uint8_t* data, std::size_t size) : data_(data), size_(size) {}
  void reset();

  const std::uint8_t* data_ = nullptr;
  std::size_t size_ = 0;
};

// One weight tensor located in one of the model's GGUF shards. `data` points
// into the LoadedModel's mapping and stays valid as long as that model lives.
struct TensorView {
  std::string name;
  std::uint32_t file_id = 0;
  std::uint64_t offset = 0;  // absolute byte offset in that shard
  std::vector<std::uint64_t> shape;
  GgufType quant_type = GgufType::F32;
  const std::uint8_t* data = nullptr;

  std::uint64_t elements() const;
};

// Aggregate quant-type assignment of the weight set.
struct QuantInventory {
  std::map<GgufType, std::size_t> tensor_count;
  std::map<GgufType, std::uint64_t> element_count;
};

// Fully loaded model: architecture inventory, tensor map and the shard
// mappings backing it. Move-only; tensor data pointers stay valid across a
// move.
class LoadedModel {
 public:
  LoadedModel() = default;
  LoadedModel(LoadedModel&&) noexcept = default;
  LoadedModel& operator=(LoadedModel&&) noexcept = default;
  LoadedModel(const LoadedModel&) = delete;
  LoadedModel& operator=(const LoadedModel&) = delete;
  ~LoadedModel() = default;

  const ModelDesc& desc() const { return desc_; }
  ModelDesc& desc() { return desc_; }

  std::span<const TensorView> tensors() const { return tensors_; }
  const TensorView* find(std::string_view name) const;
  std::size_t size() const { return tensors_.size(); }

  const std::vector<std::filesystem::path>& shard_paths() const { return shard_paths_; }
  const std::filesystem::path& ngram_path() const { return ngram_path_; }

 private:
  friend LoadedModel load_model(const std::filesystem::path& split_dir);

  ModelDesc desc_;
  std::vector<TensorView> tensors_;
  std::map<std::string, std::size_t> tensor_index_;
  std::vector<std::filesystem::path> shard_paths_;
  std::filesystem::path ngram_path_;
  std::vector<MappedFile> mappings_;
};

// Loads every GGUF shard in `split_dir` (mmap, split-file + PLE convention),
// classifies the layer pattern and returns the model inventory. The n-gram
// embedding table, if present as its own GGUF, is exposed via ngram_path()
// and is not part of the weight tensor map. Throws std::runtime_error on
// unreadable or inconsistent files.
LoadedModel load_model(const std::filesystem::path& split_dir);

QuantInventory inventory(const LoadedModel& model);

// Per-tensor quant-type listing (sorted by tensor name) with a type summary.
std::string format_inventory(const LoadedModel& model);

}  // namespace engine
