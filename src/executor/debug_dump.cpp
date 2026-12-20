#include "executor/debug_dump.h"

#include <cstdio>
#include <cstdlib>
#include <cstdint>

namespace engine {

DebugDump& DebugDump::instance() {
  static DebugDump dump;
  return dump;
}

DebugDump::DebugDump() {
  const char* path = std::getenv("ENGINE_DEBUG_DUMP");
  if (path == nullptr || path[0] == '\0') return;
  path_ = path;
  file_ = std::fopen(path, "wb");
  if (file_ == nullptr) path_.clear();
}

DebugDump::~DebugDump() {
  if (file_ != nullptr) std::fclose(static_cast<std::FILE*>(file_));
}

void DebugDump::append(std::string_view name, const float* data, std::size_t count) {
  if (file_ == nullptr || data == nullptr) return;
  auto* file = static_cast<std::FILE*>(file_);
  const auto name_length = static_cast<std::uint32_t>(name.size());
  const auto element_count = static_cast<std::uint64_t>(count);
  std::fwrite(&name_length, sizeof(name_length), 1, file);
  std::fwrite(name.data(), 1, name.size(), file);
  std::fwrite(&element_count, sizeof(element_count), 1, file);
  std::fwrite(data, sizeof(float), count, file);
  std::fflush(file);
}

}  // namespace engine
