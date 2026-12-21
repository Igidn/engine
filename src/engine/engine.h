#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <vector>

#include "api/server.h"
#include "config/engine_config.h"
#include "core/contracts.h"
#include "scheduler/scheduler.h"

namespace engine {

class LayerOps;
class Tokenizer;

// GenerationService backed by the Scheduler: API threads submit requests and
// block in next(); the engine loop publishes sampled tokens after every step.
class SchedulerGenerationService final : public GenerationService {
 public:
  // scheduler_mutex serializes access to the single-threaded scheduler
  // between the API threads and the engine loop.
  SchedulerGenerationService(Scheduler& scheduler, std::mutex& scheduler_mutex);
  ~SchedulerGenerationService() override;

  SeqId submit(Request request) override;
  Update next(SeqId seq) override;
  void cancel(SeqId seq) override;
  Health health() const override;

  // Publishes newly sampled tokens and completions from the scheduler.
  void publish();
  // Wakes every waiter and marks its stream finished (engine shutdown).
  void stop();
  // Called whenever the scheduler may have new work (API submit/cancel).
  void set_wakeup(std::function<void()> wakeup);

 private:
  struct Stream {
    std::vector<TokenId> tokens;
    std::size_t delivered = 0;
    bool finished = false;
  };

  Scheduler& scheduler_;
  std::mutex& scheduler_mutex_;
  mutable std::mutex mutex_;
  std::condition_variable cv_;
  std::map<SeqId, Stream> streams_;
  std::function<void()> wakeup_;
  bool stopped_ = false;
};

// Tokens produced by one direct generation, with the logits row that produced
// each token (one row per token, in order).
struct GenerationTrace {
  std::vector<TokenId> tokens;
  std::vector<std::vector<float>> logits;
};

// Wires the engine: model, tokenizer, n-gram table, KV tier (block manager over
// the host store), GDN state pool, scheduler, prefetcher, executor and the
// OpenAI-compatible API. The compute backend is injected because the kernels
// are CUDA-only; without one run() fails with a clear error.
class Engine {
 public:
  explicit Engine(EngineConfig config);
  ~Engine();
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  // Installs the layer compute backend; builds the executor when the engine is
  // already initialized.
  void set_layer_ops(std::unique_ptr<LayerOps> ops);

  // Loads the model and builds the object graph. Throws std::runtime_error on
  // missing/invalid model files or an unsupported KV tier.
  void initialize();
  bool initialized() const;

  // Starts the API server on 127.0.0.1:api_port (0 = any free port).
  bool start_api();
  // One scheduler/executor step; false when there was no work.
  bool step_once();
  // Starts the API and drives steps until stop(); 0 on clean shutdown.
  int run();
  void stop();

  // Runs one prompt to completion through the scheduler/executor without the
  // HTTP layer, capturing per-token logits. Requires a compute backend and
  // max_tokens > 0. Throws std::runtime_error when generation stalls.
  GenerationTrace generate(std::span<const TokenId> prompt, std::uint32_t max_tokens);

  // Teacher forcing: prefills `prompt`, then feeds `continuation` token by
  // token instead of sampling, capturing the logits that predicted each one.
  // The returned trace's tokens are the forced ones.
  GenerationTrace generate_forced(std::span<const TokenId> prompt,
                                  std::span<const TokenId> continuation);

  const EngineConfig& config() const;
  const Tokenizer& tokenizer() const;
  Scheduler& scheduler();
  GenerationService& generation_service();
  std::uint16_t api_port() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;

  GenerationTrace generate_impl(std::span<const TokenId> prompt,
                                std::uint32_t max_tokens,
                                std::vector<TokenId> forced);
};

}  // namespace engine
