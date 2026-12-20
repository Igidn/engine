#pragma once

// Synthetic GGUF writer shared by the loader-family tests. Header-only test
// support: builds a valid GGUF 3 file with metadata entries and tensors whose
// payload can be a caller-supplied byte pattern.

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "gguf/gguf_reader.h"

namespace test_support {

inline void write_bytes(std::ostream& out, std::uint64_t value, int bytes) {
  for (int i = 0; i < bytes; ++i) out.put(static_cast<char>((value >> (8 * i)) & 0xff));
}

inline void write_u32(std::ostream& out, std::uint32_t value) { write_bytes(out, value, 4); }
inline void write_u64(std::ostream& out, std::uint64_t value) { write_bytes(out, value, 8); }

inline void write_string(std::ostream& out, std::string_view text) {
  write_u64(out, text.size());
  out.write(text.data(), static_cast<std::streamsize>(text.size()));
}

struct MetaEntry {
  std::string key;
  engine::GgufValueType type = engine::GgufValueType::Uint32;
  std::uint64_t number = 0;
  std::string text;
  std::vector<std::string> strings;
  engine::GgufValueType element_type = engine::GgufValueType::String;
  std::vector<std::uint64_t> numbers;
};

struct TensorEntry {
  std::string name;
  std::vector<std::uint64_t> shape;
  engine::GgufType type = engine::GgufType::F32;
  std::vector<std::uint8_t> data;
};

class GgufBuilder {
 public:
  GgufBuilder& meta_u32(std::string key, std::uint32_t value) {
    meta_.push_back({std::move(key), engine::GgufValueType::Uint32, value, {}, {}});
    return *this;
  }
  GgufBuilder& meta_u64(std::string key, std::uint64_t value) {
    meta_.push_back({std::move(key), engine::GgufValueType::Uint64, value, {}, {}});
    return *this;
  }
  GgufBuilder& meta_bool(std::string key, bool value) {
    meta_.push_back({std::move(key), engine::GgufValueType::Bool, value ? 1u : 0u, {}, {}});
    return *this;
  }
  GgufBuilder& meta_string(std::string key, std::string value) {
    meta_.push_back({std::move(key), engine::GgufValueType::String, 0, std::move(value), {}});
    return *this;
  }
  GgufBuilder& meta_string_array(std::string key, std::vector<std::string> values) {
    meta_.push_back(
        {std::move(key), engine::GgufValueType::Array, 0, {}, std::move(values)});
    return *this;
  }
  GgufBuilder& meta_u32_array(std::string key, std::vector<std::uint64_t> values) {
    MetaEntry entry{std::move(key), engine::GgufValueType::Array};
    entry.element_type = engine::GgufValueType::Uint32;
    entry.numbers = std::move(values);
    meta_.push_back(std::move(entry));
    return *this;
  }
  GgufBuilder& tensor(std::string name, std::vector<std::uint64_t> shape,
                      engine::GgufType type, std::vector<std::uint8_t> data = {}) {
    tensors_.push_back({std::move(name), std::move(shape), type, std::move(data)});
    return *this;
  }

  void write(const std::filesystem::path& path) const {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot write " + path.string());
    write_u32(out, 0x46554747u);
    write_u32(out, 3);
    write_u64(out, tensors_.size());
    write_u64(out, meta_.size());
    for (const MetaEntry& entry : meta_) {
      write_string(out, entry.key);
      write_u32(out, static_cast<std::uint32_t>(entry.type));
      switch (entry.type) {
        case engine::GgufValueType::Uint32:
          write_u32(out, static_cast<std::uint32_t>(entry.number));
          break;
        case engine::GgufValueType::Uint64: write_u64(out, entry.number); break;
        case engine::GgufValueType::Bool: out.put(entry.number != 0 ? 1 : 0); break;
        case engine::GgufValueType::String: write_string(out, entry.text); break;
        case engine::GgufValueType::Array:
          write_u32(out, static_cast<std::uint32_t>(entry.element_type));
          if (entry.element_type == engine::GgufValueType::String) {
            write_u64(out, entry.strings.size());
            for (const std::string& value : entry.strings) write_string(out, value);
          } else {
            write_u64(out, entry.numbers.size());
            for (const std::uint64_t value : entry.numbers) write_u32(out, static_cast<std::uint32_t>(value));
          }
          break;
        default: throw std::runtime_error("unsupported test metadata type");
      }
    }
    std::uint64_t offset = 0;
    std::vector<std::uint64_t> payloads;
    for (const TensorEntry& tensor : tensors_) {
      const std::uint64_t payload =
          std::max<std::uint64_t>(4096, (tensor.data.size() + 31) / 32 * 32);
      payloads.push_back(payload);
      write_string(out, tensor.name);
      write_u32(out, static_cast<std::uint32_t>(tensor.shape.size()));
      for (const std::uint64_t dim : tensor.shape) write_u64(out, dim);
      write_u32(out, static_cast<std::uint32_t>(tensor.type));
      write_u64(out, offset);
      offset += payload;
    }
    std::uint64_t position = static_cast<std::uint64_t>(out.tellp());
    while (position % 32 != 0) {
      out.put(0);
      ++position;
    }
    for (std::size_t i = 0; i < tensors_.size(); ++i) {
      const TensorEntry& tensor = tensors_[i];
      out.write(reinterpret_cast<const char*>(tensor.data.data()),
                static_cast<std::streamsize>(tensor.data.size()));
      for (std::uint64_t written = tensor.data.size(); written < payloads[i]; ++written)
        out.put(0);
    }
  }

 private:
  std::vector<MetaEntry> meta_;
  std::vector<TensorEntry> tensors_;
};

struct TempDir {
  std::filesystem::path path;
  TempDir() {
    static int counter = 0;
    path = std::filesystem::temp_directory_path() /
           ("engine_gguf_test_" + std::to_string(++counter));
    std::filesystem::remove_all(path);
    std::filesystem::create_directories(path);
  }
  ~TempDir() {
    std::error_code error;
    std::filesystem::remove_all(path, error);
  }
};

}  // namespace test_support
