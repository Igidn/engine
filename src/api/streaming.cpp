#include "api/streaming.h"

namespace engine {

std::string sse_event(const JsonValue& payload) {
  return "data: " + to_json(payload) + "\n\n";
}

std::string sse_done() { return "data: [DONE]\n\n"; }

}  // namespace engine
