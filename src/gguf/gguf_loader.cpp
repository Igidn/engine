#include "gguf/gguf_loader.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <charconv>
#include <cctype>
#include <cstdint>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

namespace engine {
namespace {

[[noreturn]] void fail(const std::string& message) {
  throw std::runtime_error("GGUF loader: " + message);
}

std::string lower(std::string_view text) {
  std::string result(text);
  std::transform(result.begin(), result.end(), result.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return result;
}

constexpr bool contains(std::string_view haystack, std::string_view needle) {
  return haystack.find(needle) != std::string_view::npos;
}

bool looks_like_ngram(const std::filesystem::path& path, const GgufReader& reader) {
  if (contains(lower(path.filename().string()), "ngram")) return true;
  if (const auto type = reader.get_string("general.type")) {
    if (lower(*type) == "ngram") return true;
  }
  for (const GgufTensorInfo& tensor : reader.tensors()) {
    if (contains(lower(tensor.name), "ngram")) return true;
  }
  return false;
}

std::optional<std::uint32_t> split_index(const GgufReader& reader) {
  const auto value = reader.get_u64("split.no");
  if (!value || *value > std::numeric_limits<std::uint32_t>::max()) return std::nullopt;
  return static_cast<std::uint32_t>(*value);
}

std::string arch_prefix(const GgufReader& reader) {
  const std::string arch = reader.get_string("general.architecture").value_or("");
  return arch.empty() ? std::string() : arch + ".";
}

std::optional<std::uint64_t> meta_u64(const GgufReader& reader,
                                     const std::string& prefix,
                                     std::string_view key) {
  return reader.get_u64(prefix + std::string(key));
}

enum class LayerKind { Unknown, Qsa, Gdn };

const char* layer_kind_name(LayerKind kind) {
  switch (kind) {
    case LayerKind::Qsa: return "qsa";
    case LayerKind::Gdn: return "gdn";
    case LayerKind::Unknown: break;
  }
  return "unknown";
}

LayerKind layer_kind_from_metadata(std::string_view text) {
  const std::string name = lower(text);
  if (name == "qsa" || name == "attention" || name == "full" || name == "full_attention")
    return LayerKind::Qsa;
  if (name == "gdn" || name == "linear" || name == "linear_attention" ||
      name == "mamba" || name == "recurrent")
    return LayerKind::Gdn;
  fail("unknown layer type '" + std::string(text) + "'");
}

std::optional<LayerId> layer_from_tensor_name(std::string_view name) {
  constexpr std::string_view kPrefix = "blk.";
  if (!name.starts_with(kPrefix)) return std::nullopt;
  name.remove_prefix(kPrefix.size());
  const std::size_t dot = name.find('.');
  if (dot == std::string_view::npos) return std::nullopt;
  std::uint32_t layer = 0;
  const auto result = std::from_chars(name.data(), name.data() + dot, layer);
  if (result.ec != std::errc{} || result.ptr != name.data() + dot) return std::nullopt;
  return layer;
}

LayerKind layer_kind_from_tensor_name(std::string_view name) {
  const std::string lower_name = lower(name);
  const bool gdn = contains(lower_name, "ssm") || contains(lower_name, "conv1d") ||
                   contains(lower_name, "recurrent") || contains(lower_name, "delta");
  const bool qsa = contains(lower_name, "attn_k") || contains(lower_name, "attn_v") ||
                   contains(lower_name, "indexer") || contains(lower_name, "qsa");
  if (gdn && qsa) fail("tensor '" + std::string(name) + "' carries both GDN and QSA markers");
  if (gdn) return LayerKind::Gdn;
  if (qsa) return LayerKind::Qsa;
  return LayerKind::Unknown;
}

ModelDesc read_model_desc(const GgufReader& reader) {
  ModelDesc desc;
  const std::string prefix = arch_prefix(reader);

  if (const auto value = meta_u64(reader, prefix, "block_count")) {
    if (*value == 0 || *value > 1024) fail("implausible block_count");
    desc.n_layers = static_cast<std::uint32_t>(*value);
  }
  if (const auto value = meta_u64(reader, prefix, "nextn_predict_layers")) {
    desc.mtp_layers = std::min(static_cast<std::uint32_t>(*value), desc.n_layers);
    desc.n_layers -= desc.mtp_layers;
  }
  if (const auto value = meta_u64(reader, prefix, "ssm.time_step_rank"))
    desc.ssm_value_heads = static_cast<std::uint32_t>(*value);
  if (const auto value = meta_u64(reader, prefix, "ssm.group_count"))
    desc.ssm_key_heads = static_cast<std::uint32_t>(*value);
  if (const auto value = meta_u64(reader, prefix, "ssm.state_size"))
    desc.ssm_state_size = static_cast<std::uint32_t>(*value);
  if (const auto value = meta_u64(reader, prefix, "ssm.conv_kernel"))
    desc.ssm_conv_kernel = static_cast<std::uint32_t>(*value);
  if (const auto value = meta_u64(reader, prefix, "ssm.inner_size"))
    desc.ssm_inner_size = static_cast<std::uint32_t>(*value);
  if (const auto value = meta_u64(reader, prefix, "hyper_connection.count"))
    desc.hc_count = static_cast<std::uint32_t>(*value);
  if (const auto value = meta_u64(reader, prefix, "hyper_connection.low_rank"))
    desc.hc_low_rank = static_cast<std::uint32_t>(*value);
  if (const auto value = meta_u64(reader, prefix, "attention.head_count"))
    desc.q_heads = static_cast<std::uint32_t>(*value);
  if (const auto value = meta_u64(reader, prefix, "attention.head_count_kv"))
    desc.kv_heads = static_cast<std::uint32_t>(*value);
  if (const auto value = meta_u64(reader, prefix, "attention.key_length"))
    desc.head_dim = static_cast<std::uint32_t>(*value);
  else if (const auto fallback = meta_u64(reader, prefix, "attention.value_length"))
    desc.head_dim = static_cast<std::uint32_t>(*fallback);
  if (const auto value = meta_u64(reader, prefix, "attention.indexer.head_count"))
    desc.indexer.q_heads = static_cast<std::uint32_t>(*value);
  else if (const auto fallback = meta_u64(reader, prefix, "indexer.head_count"))
    desc.indexer.q_heads = static_cast<std::uint32_t>(*fallback);
  if (const auto value = meta_u64(reader, prefix, "attention.indexer.head_count_kv"))
    desc.indexer.kv_heads = static_cast<std::uint32_t>(*value);
  else if (const auto fallback = meta_u64(reader, prefix, "indexer.head_count_kv"))
    desc.indexer.kv_heads = static_cast<std::uint32_t>(*fallback);
  if (const auto value = meta_u64(reader, prefix, "attention.indexer.key_length"))
    desc.indexer.dim = static_cast<std::uint32_t>(*value);
  else if (const auto fallback = meta_u64(reader, prefix, "indexer.key_length"))
    desc.indexer.dim = static_cast<std::uint32_t>(*fallback);
  if (const auto value = meta_u64(reader, prefix, "expert_count"))
    desc.n_experts = static_cast<std::uint32_t>(*value);
  if (const auto value = meta_u64(reader, prefix, "expert_used_count"))
    desc.top_k = static_cast<std::uint32_t>(*value);
  if (const auto value = meta_u64(reader, prefix, "expert_shared_count"))
    desc.shared_expert = static_cast<std::uint32_t>(*value);
  if (const auto value = meta_u64(reader, prefix, "embedding_length"))
    desc.hidden_dim = static_cast<std::uint32_t>(*value);
  if (const auto value = meta_u64(reader, prefix, "vocab_size"))
    desc.vocab_size = static_cast<std::uint32_t>(*value);

  if (const GgufValue* mtp = reader.find(prefix + "mtp")) {
    if (const auto flag = mtp->as_bool())
      desc.mtp_present = *flag;
    else if (const auto number = mtp->as_u64())
      desc.mtp_present = *number != 0;
  }
  for (const GgufTensorInfo& tensor : reader.tensors()) {
    if (contains(lower(tensor.name), "mtp")) desc.mtp_present = true;
  }
  return desc;
}

void classify_layers(ModelDesc& desc, const GgufReader& reader,
                     std::span<const TensorView> tensors) {
  const std::string prefix = arch_prefix(reader);
  std::vector<LayerKind> declared(desc.n_layers, LayerKind::Unknown);

  if (const GgufValue* types = reader.find(prefix + "layer_types")) {
    if (types->type != GgufValueType::Array ||
        types->element_type != GgufValueType::String)
      fail("layer_types must be an array of strings");
    if (types->array.size() != desc.n_layers)
      fail("layer_types length does not match block_count");
    for (std::size_t i = 0; i < types->array.size(); ++i) {
      declared[i] = layer_kind_from_metadata(types->array[i].string_value);
    }
  }

  std::vector<LayerKind> inferred(desc.n_layers, LayerKind::Unknown);
  for (const TensorView& tensor : tensors) {
    const auto layer = layer_from_tensor_name(tensor.name);
    if (!layer || *layer >= desc.n_layers) continue;
    const LayerKind kind = layer_kind_from_tensor_name(tensor.name);
    if (kind == LayerKind::Unknown) continue;
    if (inferred[*layer] != LayerKind::Unknown && inferred[*layer] != kind)
      fail("layer " + std::to_string(*layer) + " has both GDN and QSA tensors");
    inferred[*layer] = kind;
  }

  desc.qsa_layers.clear();
  desc.gdn_layers.clear();
  for (LayerId layer = 0; layer < desc.n_layers; ++layer) {
    LayerKind kind = declared[layer];
    if (kind != LayerKind::Unknown && inferred[layer] != LayerKind::Unknown &&
        kind != inferred[layer]) {
      fail("layer " + std::to_string(layer) + " is " + layer_kind_name(declared[layer]) +
           " in metadata but " + layer_kind_name(inferred[layer]) + " by tensors");
    }
    if (kind == LayerKind::Unknown) kind = inferred[layer];
    if (kind == LayerKind::Qsa) desc.qsa_layers.push_back(layer);
    if (kind == LayerKind::Gdn) desc.gdn_layers.push_back(layer);
  }
}

}  // namespace

void MappedFile::reset() {
  if (data_ == nullptr) return;
  ::munmap(const_cast<std::uint8_t*>(data_), size_);
  data_ = nullptr;
  size_ = 0;
}

MappedFile::~MappedFile() { reset(); }

MappedFile::MappedFile(MappedFile&& other) noexcept : data_(other.data_), size_(other.size_) {
  other.data_ = nullptr;
  other.size_ = 0;
}

MappedFile& MappedFile::operator=(MappedFile&& other) noexcept {
  if (this != &other) {
    reset();
    data_ = other.data_;
    size_ = other.size_;
    other.data_ = nullptr;
    other.size_ = 0;
  }
  return *this;
}

MappedFile MappedFile::map(const std::filesystem::path& path) {
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) fail("cannot open " + path.string());
  struct stat info {};
  if (::fstat(fd, &info) != 0) {
    ::close(fd);
    fail("cannot stat " + path.string());
  }
  const auto size = static_cast<std::size_t>(info.st_size);
  if (size == 0) {
    ::close(fd);
    fail("empty file " + path.string());
  }
  void* address = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
  ::close(fd);
  if (address == MAP_FAILED) fail("cannot mmap " + path.string());
  return MappedFile(static_cast<const std::uint8_t*>(address), size);
}

std::uint64_t TensorView::elements() const {
  std::uint64_t count = 1;
  for (const std::uint64_t dim : shape) {
    if (dim != 0 && count > std::numeric_limits<std::uint64_t>::max() / dim)
      throw std::overflow_error("tensor shape overflows: " + name);
    count *= dim;
  }
  return count;
}

const TensorView* LoadedModel::find(std::string_view name) const {
  const auto it = tensor_index_.find(std::string(name));
  return it == tensor_index_.end() ? nullptr : &tensors_[it->second];
}

LoadedModel load_model(const std::filesystem::path& split_dir) {
  if (!std::filesystem::is_directory(split_dir))
    fail("not a directory: " + split_dir.string());

  std::vector<std::filesystem::path> paths;
  for (const auto& entry : std::filesystem::directory_iterator(split_dir)) {
    if (!entry.is_regular_file()) continue;
    if (entry.path().extension() != ".gguf") continue;
    paths.push_back(entry.path());
  }
  std::sort(paths.begin(), paths.end());
  if (paths.empty()) fail("no .gguf files in " + split_dir.string());

  struct Shard {
    std::filesystem::path path;
    GgufReader reader;
    std::optional<std::uint32_t> split_no;
  };
  std::vector<Shard> shards;
  std::optional<std::filesystem::path> ngram_path;
  for (const auto& path : paths) {
    GgufReader reader = GgufReader::open(path);
    if (looks_like_ngram(path, reader)) {
      if (ngram_path) fail("more than one n-gram GGUF in " + split_dir.string());
      ngram_path = path;
      continue;
    }
    const std::optional<std::uint32_t> split_no = split_index(reader);
    shards.push_back(Shard{path, std::move(reader), split_no});
  }
  if (shards.empty()) fail("no weight GGUF in " + split_dir.string());

  const bool all_split =
      std::all_of(shards.begin(), shards.end(),
                  [](const Shard& shard) { return shard.split_no.has_value(); });
  if (all_split) {
    std::sort(shards.begin(), shards.end(), [](const Shard& a, const Shard& b) {
      return *a.split_no < *b.split_no;
    });
    for (std::size_t i = 0; i < shards.size(); ++i) {
      if (*shards[i].split_no != i) fail("split shards are not numbered 0..n-1");
    }
  }

  LoadedModel model;
  model.ngram_path_ = ngram_path.value_or(std::filesystem::path{});
  for (std::size_t file_id = 0; file_id < shards.size(); ++file_id) {
    const Shard& shard = shards[file_id];
    MappedFile mapping = MappedFile::map(shard.path);
    for (const GgufTensorInfo& info : shard.reader.tensors()) {
      TensorView view;
      view.name = info.name;
      view.file_id = static_cast<std::uint32_t>(file_id);
      view.offset = shard.reader.data_offset() + info.offset;
      view.shape = info.shape;
      view.quant_type = info.type;
      if (view.offset >= mapping.size())
        fail("tensor '" + view.name + "' lies outside " + shard.path.string());
      view.data = mapping.data() + view.offset;
      const std::size_t index = model.tensors_.size();
      if (!model.tensor_index_.emplace(view.name, index).second)
        fail("duplicate tensor '" + view.name + "'");
      model.tensors_.push_back(std::move(view));
    }
    model.shard_paths_.push_back(shard.path);
    model.mappings_.push_back(std::move(mapping));
  }

  model.desc_ = read_model_desc(shards.front().reader);
  classify_layers(model.desc_, shards.front().reader, model.tensors_);

  if (model.desc_.vocab_size == 0) {
    if (const TensorView* embedding = model.find("token_embd.weight");
        embedding && embedding->shape.size() > 1) {
      model.desc_.vocab_size = static_cast<std::uint32_t>(embedding->shape[1]);
    }
  }
  return model;
}

QuantInventory inventory(const LoadedModel& model) {
  QuantInventory result;
  for (const TensorView& tensor : model.tensors()) {
    ++result.tensor_count[tensor.quant_type];
    result.element_count[tensor.quant_type] += tensor.elements();
  }
  return result;
}

std::string format_inventory(const LoadedModel& model) {
  std::vector<const TensorView*> sorted;
  sorted.reserve(model.size());
  for (const TensorView& tensor : model.tensors()) sorted.push_back(&tensor);
  std::sort(sorted.begin(), sorted.end(),
            [](const TensorView* a, const TensorView* b) { return a->name < b->name; });

  std::ostringstream out;
  out << "# tensors: " << sorted.size() << "\n";
  const QuantInventory summary = inventory(model);
  for (const auto& [type, count] : summary.tensor_count) {
    out << "# type " << to_string(type) << ": " << count << " tensors, "
        << summary.element_count.at(type) << " elements\n";
  }
  for (const TensorView* tensor : sorted) {
    out << tensor->name << '\t' << to_string(tensor->quant_type) << '\t';
    out << '[';
    for (std::size_t i = 0; i < tensor->shape.size(); ++i) {
      if (i != 0) out << ", ";
      out << tensor->shape[i];
    }
    out << "]\n";
  }
  return out.str();
}

}  // namespace engine
