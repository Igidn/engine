// Prints a GGUF file's metadata and tensor table (name, type, shape,
// offset, element count). Header-only: no tensor data is read.

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <string>

#include "gguf/gguf_reader.h"

namespace {

std::string format_value(const engine::GgufValue& value) {
  switch (value.type) {
    case engine::GgufValueType::Uint8:
    case engine::GgufValueType::Uint16:
    case engine::GgufValueType::Uint32:
    case engine::GgufValueType::Uint64:
      return std::to_string(value.unsigned_value);
    case engine::GgufValueType::Int8:
    case engine::GgufValueType::Int16:
    case engine::GgufValueType::Int32:
    case engine::GgufValueType::Int64:
      return std::to_string(value.signed_value);
    case engine::GgufValueType::Float32:
    case engine::GgufValueType::Float64:
      return std::to_string(value.float_value);
    case engine::GgufValueType::Bool:
      return value.bool_value ? "true" : "false";
    case engine::GgufValueType::String:
      return "\"" + value.string_value + "\"";
    case engine::GgufValueType::Array: {
      std::string out = "[" + std::to_string(value.array.size()) + " x " +
                        std::string(engine::to_string(value.element_type)) + "]";
      const std::size_t shown = std::min<std::size_t>(value.array.size(), 8);
      for (std::size_t i = 0; i < shown; ++i) {
        out += (i == 0 ? " " : ", ") + format_value(value.array[i]);
      }
      if (value.array.size() > shown) out += ", ...";
      return out;
    }
  }
  return "?";
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: model_info <file.gguf> [more.gguf ...]\n";
    return 1;
  }
  for (int i = 1; i < argc; ++i) {
    try {
      const engine::GgufReader reader = engine::GgufReader::open(argv[i]);
      std::cout << "== " << argv[i] << " (v" << reader.version() << ", alignment "
                << reader.alignment() << ", data_offset " << reader.data_offset()
                << ", " << reader.tensors().size() << " tensors)\n";
      for (const auto& [key, value] : reader.metadata())
        std::cout << "meta " << key << " = " << format_value(value) << "\n";
      for (const engine::GgufTensorInfo& tensor : reader.tensors()) {
        std::cout << "tensor " << tensor.name << " type "
                  << engine::to_string(tensor.type) << " shape [";
        for (std::size_t d = 0; d < tensor.shape.size(); ++d) {
          if (d != 0) std::cout << ", ";
          std::cout << tensor.shape[d];
        }
        std::cout << "] offset " << tensor.offset << " elements " << tensor.elements()
                  << "\n";
      }
    } catch (const std::exception& error) {
      std::cerr << argv[i] << ": " << error.what() << "\n";
      return 1;
    }
  }
  return 0;
}
