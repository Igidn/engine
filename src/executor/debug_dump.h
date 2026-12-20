#pragma once

#include <cstddef>
#include <string>
#include <string_view>

namespace engine {

// Binary activation dump used to diff against a reference implementation.
// Enabled by the ENGINE_DEBUG_DUMP environment variable (an output path).
// Each record is: u32 name length, name bytes, u64 element count, f32 data.
class DebugDump {
 public:
  static DebugDump& instance();

  bool enabled() const { return file_ != nullptr; }
  const std::string& path() const { return path_; }
  void append(std::string_view name, const float* data, std::size_t count);

 private:
  DebugDump();
  ~DebugDump();
  DebugDump(const DebugDump&) = delete;
  DebugDump& operator=(const DebugDump&) = delete;

  std::string path_;
  void* file_ = nullptr;
};

}  // namespace engine
