#pragma once

#include <string>

#include "api/json.h"

namespace engine {

// Server-sent-events framing for the OpenAI streaming protocol.
std::string sse_event(const JsonValue& payload);
std::string sse_done();

}  // namespace engine
