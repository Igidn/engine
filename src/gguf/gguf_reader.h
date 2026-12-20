#pragma once

#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace engine {

// ggml tensor element types as stored in GGUF tensor infos. Unrecognised ids
// are preserved in the enum's underlying value and reported as "unknown";
// the loader never needs to decode tensor payloads.
enum class GgufType : std::uint32_t {
  F32 = 0,
  F16 = 1,
  Q4_0 = 2,
  Q4_1 = 3,
  Q5_0 = 6,
  Q5_1 = 7,
  Q8_0 = 8,
  Q8_1 = 9,
  Q2_K = 10,
  Q3_K = 11,
  Q4_K = 12,
  Q5_K = 13,
  Q6_K = 14,
  Q8_K = 15,
  IQ2_XXS = 16,
  IQ2_XS = 17,
  IQ3_XXS = 18,
  IQ1_S = 19,
  IQ4_NL = 20,
  IQ3_S = 21,
  IQ2_S = 22,
  IQ4_XS = 23,
  I8 = 24,
  I16 = 25,
  I32 = 26,
  I64 = 27,
  F64 = 28,
  IQ1_M = 29,
  BF16 = 30,
};

std::string_view to_string(GgufType type);
// True for block-quantized types (everything except plain float/int types).
bool is_quantized(GgufType type);

// GGUF metadata value types.
enum class GgufValueType : std::uint32_t {
  Uint8 = 0,
  Int8 = 1,
  Uint16 = 2,
  Int16 = 3,
  Uint32 = 4,
  Int32 = 5,
  Float32 = 6,
  Bool = 7,
  String = 8,
  Array = 9,
  Uint64 = 10,
  Int64 = 11,
  Float64 = 12,
};

std::string_view to_string(GgufValueType type);

// One metadata value. Numeric values are stored widened in unsigned_value /
// signed_value / float_value according to their declared type; arrays keep
// their element type and elements.
struct GgufValue {
  GgufValueType type = GgufValueType::Uint32;
  std::uint64_t unsigned_value = 0;
  std::int64_t signed_value = 0;
  double float_value = 0.0;
  bool bool_value = false;
  std::string string_value;
  GgufValueType element_type = GgufValueType::Uint32;
  std::vector<GgufValue> array;

  std::optional<std::uint64_t> as_u64() const;
  std::optional<std::int64_t> as_i64() const;
  std::optional<double> as_f64() const;
  std::optional<bool> as_bool() const;
  const std::string* as_string() const;
};

// Tensor descriptor from the GGUF header. shape is in GGUF/ggml order
// (shape[0] = ne[0], the innermost dimension).
struct GgufTensorInfo {
  std::string name;
  std::vector<std::uint64_t> shape;
  GgufType type = GgufType::F32;
  std::uint64_t offset = 0;  // relative to the file's data section

  std::uint64_t elements() const;
};

// Header-level reader for one GGUF file: metadata and tensor infos, no
// tensor data. The data section starts at data_offset().
class GgufReader {
 public:
  // Parses the header of `path`. Throws std::runtime_error on a bad magic,
  // unsupported version, truncated file or malformed metadata.
  static GgufReader open(const std::filesystem::path& path);

  const std::filesystem::path& path() const { return path_; }
  std::uint32_t version() const { return version_; }
  std::uint32_t alignment() const { return alignment_; }
  std::uint64_t data_offset() const { return data_offset_; }

  const std::vector<GgufTensorInfo>& tensors() const { return tensors_; }
  const std::map<std::string, GgufValue>& metadata() const { return metadata_; }

  const GgufValue* find(std::string_view key) const;
  std::optional<std::uint64_t> get_u64(std::string_view key) const;
  std::optional<double> get_f64(std::string_view key) const;
  std::optional<std::string> get_string(std::string_view key) const;
  const GgufTensorInfo* find_tensor(std::string_view name) const;

 private:
  std::filesystem::path path_;
  std::uint32_t version_ = 0;
  std::uint32_t alignment_ = 32;
  std::uint64_t data_offset_ = 0;
  std::vector<GgufTensorInfo> tensors_;
  std::map<std::string, GgufValue> metadata_;
};

}  // namespace engine
