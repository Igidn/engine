#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "core/block_table.h"
#include "tokenizer/tokenizer.h"

namespace engine {

// Bridge between the HTTP layer and the engine loop. The engine loop drives
// the scheduler and publishes generated tokens through this interface; the
// API worker threads block in next() until an update (or completion) arrives.
class GenerationService {
 public:
  struct Request {
    std::vector<TokenId> prompt;
    std::uint32_t max_tokens = 0;
  };
  struct Update {
    std::vector<TokenId> tokens;
    bool finished = false;
  };
  struct Health {
    std::size_t waiting = 0;
    std::size_t running = 0;
    std::size_t swapped = 0;
  };

  virtual ~GenerationService() = default;
  virtual SeqId submit(Request request) = 0;
  // Blocks until the next update for `seq`; every sequence ends with a
  // finished update.
  virtual Update next(SeqId seq) = 0;
  virtual void cancel(SeqId seq) = 0;
  virtual Health health() const = 0;
};

// OpenAI-compatible HTTP front end: /v1/completions, /v1/chat/completions
// (SSE streaming), /v1/models and /health.
class ApiServer {
 public:
  ApiServer(std::string model_name, GenerationService& service,
            const Tokenizer& tokenizer);
  ~ApiServer();
  ApiServer(const ApiServer&) = delete;
  ApiServer& operator=(const ApiServer&) = delete;

  // Binds 127.0.0.1:port (0 picks a free port) and serves in the background.
  // False when binding fails.
  bool start(std::uint16_t port);
  void stop();
  std::uint16_t port() const;
  bool running() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace engine
