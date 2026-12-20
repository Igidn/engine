#include "gguf/gguf_reader.h"

#include <bit>
#include <cstddef>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace engine {
namespace {

constexpr std::uint32_t kGgufMagic = 0x46554747u;  // "GGUF"
constexpr std::uint64_t kMaxHeaderEntries = 1ULL << 24;
constexpr std::uint32_t kMaxTensorDims = 4;
constexpr int kMaxArrayDepth = 1;

[[noreturn]] void fail(const std::string& message) {
  throw std::runtime_error("GGUF: " + message);
}

class Cursor {
 public:
  Cursor(std::istream& in, std::uint64_t size) : in_(in), size_(size) {}

  std::uint64_t position() const { return position_; }
  std::uint64_t remaining() const { return size_ - position_; }

  void read_raw(void* out, std::size_t bytes) {
    if (bytes > remaining()) fail("truncated file");
    in_.read(static_cast<char*>(out), static_cast<std::streamsize>(bytes));
    if (!in_) fail("read error");
    position_ += bytes;
  }

  std::uint8_t u8() {
    std::uint8_t value = 0;
    read_raw(&value, sizeof(value));
    return value;
  }
  std::int8_t i8() { return static_cast<std::int8_t>(u8()); }
  std::uint16_t u16() { return static_cast<std::uint16_t>(read_le(2)); }
  std::int16_t i16() { return static_cast<std::int16_t>(u16()); }
  std::uint32_t u32() { return static_cast<std::uint32_t>(read_le(4)); }
  std::int32_t i32() { return static_cast<std::int32_t>(u32()); }
  std::uint64_t u64() { return read_le(8); }
  std::int64_t i64() { return static_cast<std::int64_t>(u64()); }
  float f32() { return std::bit_cast<float>(u32()); }
  double f64() { return std::bit_cast<double>(u64()); }

  std::string str() {
    const std::uint64_t length = u64();
    if (length > remaining()) fail("string length exceeds file size");
    std::string value(static_cast<std::size_t>(length), '\0');
    if (length != 0) read_raw(value.data(), static_cast<std::size_t>(length));
    return value;
  }

 private:
  std::uint64_t read_le(std::size_t bytes) {
    std::uint8_t buffer[8] = {};
    read_raw(buffer, bytes);
    std::uint64_t value = 0;
    for (std::size_t i = 0; i < bytes; ++i)
      value |= static_cast<std::uint64_t>(buffer[i]) << (8 * i);
    return value;
  }

  std::istream& in_;
  std::uint64_t size_ = 0;
  std::uint64_t position_ = 0;
};

GgufValue read_value(Cursor& cursor, GgufValueType type, int depth) {
  GgufValue value;
  value.type = type;
  switch (type) {
    case GgufValueType::Uint8: value.unsigned_value = cursor.u8(); break;
    case GgufValueType::Int8: value.signed_value = cursor.i8(); break;
    case GgufValueType::Uint16: value.unsigned_value = cursor.u16(); break;
    case GgufValueType::Int16: value.signed_value = cursor.i16(); break;
    case GgufValueType::Uint32: value.unsigned_value = cursor.u32(); break;
    case GgufValueType::Int32: value.signed_value = cursor.i32(); break;
    case GgufValueType::Float32: value.float_value = cursor.f32(); break;
    case GgufValueType::Bool: value.bool_value = cursor.u8() != 0; break;
    case GgufValueType::String: value.string_value = cursor.str(); break;
    case GgufValueType::Uint64: value.unsigned_value = cursor.u64(); break;
    case GgufValueType::Int64: value.signed_value = cursor.i64(); break;
    case GgufValueType::Float64: value.float_value = cursor.f64(); break;
    case GgufValueType::Array: {
      if (depth >= kMaxArrayDepth) fail("nested arrays are not supported");
      value.element_type = static_cast<GgufValueType>(cursor.u32());
      if (value.element_type == GgufValueType::Array) fail("array of arrays");
      const std::uint64_t count = cursor.u64();
      // Every element takes at least one byte, so this also bounds the
      // allocation against a corrupt count.
      if (count > cursor.remaining()) fail("array length exceeds file size");
      value.array.reserve(static_cast<std::size_t>(count));
      for (std::uint64_t i = 0; i < count; ++i)
        value.array.push_back(read_value(cursor, value.element_type, depth + 1));
      break;
    }
  }
  return value;
}

std::uint64_t checked_element_count(const std::vector<std::uint64_t>& shape) {
  std::uint64_t count = 1;
  for (const std::uint64_t dim : shape) {
    if (dim != 0 && count > std::numeric_limits<std::uint64_t>::max() / dim)
      fail("tensor shape overflows");
    count *= dim;
  }
  return count;
}

}  // namespace

std::uint64_t GgufTensorInfo::elements() const { return checked_element_count(shape); }

std::string_view to_string(GgufType type) {
  switch (type) {
    case GgufType::F32: return "f32";
    case GgufType::F16: return "f16";
    case GgufType::Q4_0: return "q4_0";
    case GgufType::Q4_1: return "q4_1";
    case GgufType::Q5_0: return "q5_0";
    case GgufType::Q5_1: return "q5_1";
    case GgufType::Q8_0: return "q8_0";
    case GgufType::Q8_1: return "q8_1";
    case GgufType::Q2_K: return "q2_k";
    case GgufType::Q3_K: return "q3_k";
    case GgufType::Q4_K: return "q4_k";
    case GgufType::Q5_K: return "q5_k";
    case GgufType::Q6_K: return "q6_k";
    case GgufType::Q8_K: return "q8_k";
    case GgufType::IQ2_XXS: return "iq2_xxs";
    case GgufType::IQ2_XS: return "iq2_xs";
    case GgufType::IQ3_XXS: return "iq3_xxs";
    case GgufType::IQ1_S: return "iq1_s";
    case GgufType::IQ4_NL: return "iq4_nl";
    case GgufType::IQ3_S: return "iq3_s";
    case GgufType::IQ2_S: return "iq2_s";
    case GgufType::IQ4_XS: return "iq4_xs";
    case GgufType::I8: return "i8";
    case GgufType::I16: return "i16";
    case GgufType::I32: return "i32";
    case GgufType::I64: return "i64";
    case GgufType::F64: return "f64";
    case GgufType::IQ1_M: return "iq1_m";
    case GgufType::BF16: return "bf16";
  }
  return "unknown";
}

bool is_quantized(GgufType type) {
  switch (type) {
    case GgufType::F32:
    case GgufType::F16:
    case GgufType::BF16:
    case GgufType::I8:
    case GgufType::I16:
    case GgufType::I32:
    case GgufType::I64:
    case GgufType::F64: return false;
    default: return true;
  }
}

std::string_view to_string(GgufValueType type) {
  switch (type) {
    case GgufValueType::Uint8: return "uint8";
    case GgufValueType::Int8: return "int8";
    case GgufValueType::Uint16: return "uint16";
    case GgufValueType::Int16: return "int16";
    case GgufValueType::Uint32: return "uint32";
    case GgufValueType::Int32: return "int32";
    case GgufValueType::Float32: return "float32";
    case GgufValueType::Bool: return "bool";
    case GgufValueType::String: return "string";
    case GgufValueType::Array: return "array";
    case GgufValueType::Uint64: return "uint64";
    case GgufValueType::Int64: return "int64";
    case GgufValueType::Float64: return "float64";
  }
  return "unknown";
}

std::optional<std::uint64_t> GgufValue::as_u64() const {
  switch (type) {
    case GgufValueType::Uint8:
    case GgufValueType::Uint16:
    case GgufValueType::Uint32:
    case GgufValueType::Uint64: return unsigned_value;
    case GgufValueType::Int8:
    case GgufValueType::Int16:
    case GgufValueType::Int32:
    case GgufValueType::Int64:
      if (signed_value < 0) return std::nullopt;
      return static_cast<std::uint64_t>(signed_value);
    case GgufValueType::Bool: return bool_value ? 1u : 0u;
    default: return std::nullopt;
  }
}

std::optional<std::int64_t> GgufValue::as_i64() const {
  switch (type) {
    case GgufValueType::Int8:
    case GgufValueType::Int16:
    case GgufValueType::Int32:
    case GgufValueType::Int64: return signed_value;
    case GgufValueType::Uint8:
    case GgufValueType::Uint16:
    case GgufValueType::Uint32:
    case GgufValueType::Uint64:
      if (unsigned_value > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()))
        return std::nullopt;
      return static_cast<std::int64_t>(unsigned_value);
    case GgufValueType::Bool: return bool_value ? 1 : 0;
    default: return std::nullopt;
  }
}

std::optional<double> GgufValue::as_f64() const {
  switch (type) {
    case GgufValueType::Float32:
    case GgufValueType::Float64: return float_value;
    default:
      if (const auto integer = as_i64()) return static_cast<double>(*integer);
      return std::nullopt;
  }
}

std::optional<bool> GgufValue::as_bool() const {
  if (type == GgufValueType::Bool) return bool_value;
  return std::nullopt;
}

const std::string* GgufValue::as_string() const {
  return type == GgufValueType::String ? &string_value : nullptr;
}

GgufReader GgufReader::open(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) fail("cannot open " + path.string());
  const std::uint64_t file_size = std::filesystem::file_size(path);
  Cursor cursor(in, file_size);

  GgufReader reader;
  reader.path_ = path;
  if (cursor.u32() != kGgufMagic) fail("bad magic in " + path.string());
  reader.version_ = cursor.u32();
  if (reader.version_ < 2 || reader.version_ > 3)
    fail("unsupported version " + std::to_string(reader.version_));

  const std::uint64_t tensor_count = cursor.u64();
  const std::uint64_t metadata_count = cursor.u64();
  if (tensor_count > kMaxHeaderEntries || metadata_count > kMaxHeaderEntries)
    fail("implausible header counts");

  for (std::uint64_t i = 0; i < metadata_count; ++i) {
    std::string key = cursor.str();
    const auto type = static_cast<GgufValueType>(cursor.u32());
    GgufValue value = read_value(cursor, type, 0);
    const auto [it, inserted] = reader.metadata_.emplace(std::move(key), std::move(value));
    if (!inserted) fail("duplicate metadata key '" + it->first + "'");
  }

  reader.tensors_.reserve(static_cast<std::size_t>(tensor_count));
  for (std::uint64_t i = 0; i < tensor_count; ++i) {
    GgufTensorInfo info;
    info.name = cursor.str();
    const std::uint32_t n_dims = cursor.u32();
    if (n_dims == 0 || n_dims > kMaxTensorDims) fail("bad tensor rank for '" + info.name + "'");
    info.shape.resize(n_dims);
    for (std::uint32_t dim = 0; dim < n_dims; ++dim) info.shape[dim] = cursor.u64();
    info.type = static_cast<GgufType>(cursor.u32());
    info.offset = cursor.u64();
    reader.tensors_.push_back(std::move(info));
  }

  if (const auto alignment = reader.get_u64("general.alignment")) {
    const std::uint64_t a = *alignment;
    if (a == 0 || a > (1ULL << 20) || (a & (a - 1)) != 0)
      fail("general.alignment must be a power of two");
    reader.alignment_ = static_cast<std::uint32_t>(a);
  }
  const std::uint64_t header_end = cursor.position();
  const std::uint64_t align = reader.alignment_;
  reader.data_offset_ = (header_end + align - 1) / align * align;
  if (reader.data_offset_ > file_size) fail("data section starts past end of file");
  return reader;
}

const GgufValue* GgufReader::find(std::string_view key) const {
  const auto it = metadata_.find(std::string(key));
  return it == metadata_.end() ? nullptr : &it->second;
}

std::optional<std::uint64_t> GgufReader::get_u64(std::string_view key) const {
  const GgufValue* value = find(key);
  return value == nullptr ? std::nullopt : value->as_u64();
}

std::optional<double> GgufReader::get_f64(std::string_view key) const {
  const GgufValue* value = find(key);
  return value == nullptr ? std::nullopt : value->as_f64();
}

std::optional<std::string> GgufReader::get_string(std::string_view key) const {
  const GgufValue* value = find(key);
  if (value == nullptr) return std::nullopt;
  const std::string* text = value->as_string();
  return text == nullptr ? std::nullopt : std::optional<std::string>(*text);
}

const GgufTensorInfo* GgufReader::find_tensor(std::string_view name) const {
  for (const GgufTensorInfo& tensor : tensors_) {
    if (tensor.name == name) return &tensor;
  }
  return nullptr;
}

}  // namespace engine
