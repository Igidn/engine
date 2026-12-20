#include "engine/engine.h"

#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <stdexcept>
#include <utility>

#include "config/memory_budget.h"
#include "executor/executor.h"
#include "gguf/gguf_loader.h"
#include "gguf/gguf_reader.h"
#include "kv/block_manager.h"
#include "kv/file_backend.h"
#include "kv/paged_kv_accessor.h"
#include "kv/ram_backend.h"
#include "ngram/ngram_service.h"
#include "prefetcher/prefetcher.h"
#include "state/gdn_state_pool.h"
#include "tokenizer/tokenizer.h"

#if defined(ENGINE_HAS_CUDA) && ENGINE_HAS_CUDA
#include <cuda_runtime.h>
#endif

namespace engine {
namespace {

constexpr std::uint32_t kMaxSequences = 8;
constexpr std::uint32_t kStateAlignment = 256;

std::uint64_t kv_block_bytes_for(const EngineConfig& config, const ModelDesc& desc) {
  const std::uint64_t layers =
      desc.qsa_layers.empty() ? 10 : static_cast<std::uint64_t>(desc.qsa_layers.size());
  const std::uint64_t per_layer = bytes_per_token(config.kv_dtype) / layers;
  return static_cast<std::uint64_t>(kPhysicalBlockTokens) * per_layer;
}

}  // namespace

SchedulerGenerationService::SchedulerGenerationService(Scheduler& scheduler,
                                                       std::mutex& scheduler_mutex)
    : scheduler_(scheduler), scheduler_mutex_(scheduler_mutex) {}

SchedulerGenerationService::~SchedulerGenerationService() { stop(); }

SeqId SchedulerGenerationService::submit(Request request) {
  SeqId seq = kInvalidSeqId;
  {
    std::lock_guard<std::mutex> lock(scheduler_mutex_);
    seq = scheduler_.submit({std::move(request.prompt), request.max_tokens});
  }
  {
    std::lock_guard<std::mutex> lock(mutex_);
    streams_[seq] = Stream{};
  }
  std::function<void()> wakeup;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    wakeup = wakeup_;
  }
  if (wakeup) wakeup();
  return seq;
}

SchedulerGenerationService::Update SchedulerGenerationService::next(SeqId seq) {
  std::unique_lock<std::mutex> lock(mutex_);
  const auto it = streams_.find(seq);
  if (it == streams_.end()) throw std::invalid_argument("generation service: unknown sequence");
  Stream& stream = it->second;
  cv_.wait(lock, [&] {
    return stopped_ || stream.finished || stream.delivered < stream.tokens.size();
  });

  Update update;
  for (; stream.delivered < stream.tokens.size(); ++stream.delivered)
    update.tokens.push_back(stream.tokens[stream.delivered]);
  update.finished = stream.finished;
  return update;
}

void SchedulerGenerationService::cancel(SeqId seq) {
  {
    std::lock_guard<std::mutex> lock(scheduler_mutex_);
    scheduler_.cancel(seq);
  }
  std::function<void()> wakeup;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = streams_.find(seq);
    if (it != streams_.end()) it->second.finished = true;
    wakeup = wakeup_;
  }
  cv_.notify_all();
  if (wakeup) wakeup();
}

GenerationService::Health SchedulerGenerationService::health() const {
  std::lock_guard<std::mutex> lock(scheduler_mutex_);
  return Health{scheduler_.waiting_count(), scheduler_.running_count(),
                scheduler_.swapped_count()};
}

void SchedulerGenerationService::publish() {
  // Scheduler and stream state are locked separately, never nested, so the
  // API threads and the engine loop cannot deadlock.
  std::vector<SeqId> pending;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    for (const auto& [seq, stream] : streams_) {
      if (!stream.finished) pending.push_back(seq);
    }
  }
  if (pending.empty()) return;

  struct Update {
    SeqId seq;
    std::vector<TokenId> tokens;
    bool finished;
  };
  std::vector<Update> updates;
  {
    std::lock_guard<std::mutex> lock(scheduler_mutex_);
    for (const SeqId seq : pending) {
      updates.push_back(Update{seq, scheduler_.generated(seq), scheduler_.finished(seq)});
    }
  }
  {
    std::lock_guard<std::mutex> lock(mutex_);
    for (Update& update : updates) {
      Stream& stream = streams_[update.seq];
      if (stream.finished) continue;
      stream.tokens = std::move(update.tokens);
      if (update.finished) stream.finished = true;
    }
  }
  cv_.notify_all();
}

void SchedulerGenerationService::stop() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    stopped_ = true;
    for (auto& [seq, stream] : streams_) stream.finished = true;
  }
  cv_.notify_all();
}

void SchedulerGenerationService::set_wakeup(std::function<void()> wakeup) {
  std::lock_guard<std::mutex> lock(mutex_);
  wakeup_ = std::move(wakeup);
}

struct Engine::Impl {
  explicit Impl(EngineConfig cfg) : config(std::move(cfg)) {}

  ~Impl() {
    stop_requested = true;
    if (service) service->stop();
    if (api) api->stop();
#if defined(ENGINE_HAS_CUDA) && ENGINE_HAS_CUDA
    if (gpu_pool != nullptr) cudaFree(gpu_pool);
#endif
    if (!file_tier_path.empty()) {
      std::error_code error;
      std::filesystem::remove(file_tier_path, error);
    }
  }

  void initialize();
  void create_executor();
  bool step_once();
  void allocate_gpu_pool();

  EngineConfig config;
  std::unique_ptr<LoadedModel> model;
  std::unique_ptr<Tokenizer> tokenizer;
  std::unique_ptr<NgramService> ngram;

  std::unique_ptr<RamBackend> ram_store;
  std::unique_ptr<FileBackend> file_store;
  IBlockStore* host_store = nullptr;
  std::filesystem::path file_tier_path;

  std::vector<std::uint8_t> gpu_fallback;
  std::uint8_t* gpu_pool = nullptr;
  std::uint64_t gpu_pool_bytes = 0;
  std::uint64_t kv_block_bytes = 0;

  std::unique_ptr<BlockManager> blocks;
  std::vector<std::uint8_t> state_storage;
  std::unique_ptr<GdnStatePool> state_pool;

  std::mutex scheduler_mutex;
  std::unique_ptr<Scheduler> scheduler;
  std::unique_ptr<Prefetcher> prefetcher;
  std::unique_ptr<LayerOps> layer_ops;
  std::unique_ptr<Executor> executor;
  std::unique_ptr<PagedKvAccessor> accessor;
  std::unique_ptr<SchedulerGenerationService> service;
  std::unique_ptr<ApiServer> api;

  StepHooks hooks;
  std::map<SeqId, std::vector<IndexerSelection>> step_selections;
  std::uint64_t step_index = 0;

  std::atomic<bool> stop_requested{false};
  std::atomic<bool> pending_wake{false};
  std::mutex wake_mutex;
  std::condition_variable wake_cv;
  bool initialized = false;
};

void Engine::Impl::allocate_gpu_pool() {
#if defined(ENGINE_HAS_CUDA) && ENGINE_HAS_CUDA
  if (cudaMalloc(reinterpret_cast<void**>(&gpu_pool), gpu_pool_bytes) != cudaSuccess) {
    cudaGetLastError();
    throw std::runtime_error("engine: cannot allocate the GPU KV pool");
  }
#else
  gpu_fallback.assign(static_cast<std::size_t>(gpu_pool_bytes), 0);
  gpu_pool = gpu_fallback.data();
#endif
}

void Engine::Impl::initialize() {
  if (initialized) return;
  if (const auto errors = validate_config(config); !errors.empty()) {
    std::string message = "invalid engine config:";
    for (const auto& error : errors) message += "\n  - " + error;
    throw std::runtime_error(message);
  }
  if (config.model_path.empty())
    throw std::runtime_error("engine: model_path is required");

  model = std::make_unique<LoadedModel>(load_model(config.model_path));
  {
    const GgufReader reader = GgufReader::open(model->shard_paths().front());
    tokenizer = std::make_unique<Tokenizer>(Tokenizer::from_metadata(reader.metadata()));
  }

  if (!config.ngram_path.empty()) {
    ngram = std::make_unique<NgramService>(NgramService::open(config.ngram_path, 0));
    ngram->pretouch_async();
  }

  kv_block_bytes = kv_block_bytes_for(config, model->desc());
  if (kv_block_bytes == 0)
    throw std::runtime_error("engine: KV bytes per token are smaller than the QSA layer count");
  if (config.host_pool_bytes < kv_block_bytes)
    throw std::runtime_error("engine: host_pool_bytes must hold at least one KV block");

  const std::uint32_t gpu_blocks = std::max<std::uint32_t>(
      1, static_cast<std::uint32_t>(config.gpu_pool_tokens / kPhysicalBlockTokens));
  const std::uint32_t host_blocks = static_cast<std::uint32_t>(
      std::max<std::uint64_t>(1, config.host_pool_bytes / kv_block_bytes));
  gpu_pool_bytes = static_cast<std::uint64_t>(gpu_blocks) * kv_block_bytes;
  allocate_gpu_pool();

  switch (config.kv_tier) {
    case KvTier::Ram:
      ram_store = std::make_unique<RamBackend>(config.host_pool_bytes);
      host_store = ram_store.get();
      break;
    case KvTier::File:
      file_tier_path = std::filesystem::temp_directory_path() /
                       ("engine-kv-" + std::to_string(::getpid()) + ".bin");
      file_store = std::make_unique<FileBackend>(file_tier_path, host_blocks);
      host_store = file_store.get();
      break;
    case KvTier::Nvme:
      throw std::runtime_error("engine: the nvme KV tier needs dedicated NVMe hardware");
  }

  blocks = std::make_unique<BlockManager>(
      BlockManager::Config{gpu_blocks, host_blocks, kv_block_bytes, gpu_pool}, *host_store);

  const GdnStateLayout layout = compute_layout(model->desc());
  if (!layout.empty()) {
    const std::uint64_t stride = gdn_state_stride(layout);
    const std::size_t bytes = static_cast<std::size_t>(kMaxSequences * stride);
    state_storage.assign(bytes + kStateAlignment, 0);
    auto* aligned = state_storage.data();
    const std::uintptr_t misalignment =
        reinterpret_cast<std::uintptr_t>(aligned) % kStateAlignment;
    if (misalignment != 0) aligned += kStateAlignment - misalignment;
    state_pool = std::make_unique<GdnStatePool>(aligned, bytes, kMaxSequences, layout);
  }

  const MemoryBudget budget = compute_budget(config);
  SchedulerConfig scheduler_config;
  scheduler_config.chunked_prefill_tokens = config.chunked_prefill_tokens;
  scheduler_config.max_logical_tokens = budget.total_logical_tokens;
  scheduler = std::make_unique<Scheduler>(scheduler_config);
  prefetcher = std::make_unique<Prefetcher>(*blocks);

  PagedKvLayout kv_layout;
  kv_layout.gpu_pool = gpu_pool;
  kv_layout.gpu_block_bytes = kv_block_bytes;
  if (ram_store) {
    kv_layout.host_pool = ram_store->mapped_block(0);
    kv_layout.host_block_bytes = kv_block_bytes;
  }
  accessor = std::make_unique<PagedKvAccessor>(*blocks, kv_layout);

  service = std::make_unique<SchedulerGenerationService>(*scheduler, scheduler_mutex);
  service->set_wakeup([this] {
    pending_wake = true;
    wake_cv.notify_all();
  });
  api = std::make_unique<ApiServer>("qwen4-35b-a3b", *service, *tokenizer);

  hooks.on_indexer_selection = [this](SeqId seq, LayerId, const IndexerSelection& selection) {
    step_selections[seq].push_back(selection);
    prefetcher->on_early_indexer(seq, selection);
  };

  if (layer_ops) create_executor();
  initialized = true;
}

void Engine::Impl::create_executor() {
  if (!model) return;
  executor = std::make_unique<Executor>(model->desc(), *layer_ops);
}

bool Engine::Impl::step_once() {
  if (!initialized) throw std::runtime_error("engine: initialize() first");
  if (!executor) throw std::runtime_error("engine: no compute backend installed");

  EngineStepInput input;
  {
    std::lock_guard<std::mutex> lock(scheduler_mutex);
    input = scheduler->step();
  }
  if (input.empty()) return false;

  step_selections.clear();
  const EngineStepOutput output = executor->step(*accessor, input, &hooks);
  {
    std::lock_guard<std::mutex> lock(scheduler_mutex);
    scheduler->on_step_done(output);
  }
  service->publish();
  for (const auto& [seq, selections] : step_selections)
    prefetcher->on_step_boundary(step_index, seq, selections);
  prefetcher->flush();
  ++step_index;
  return true;
}

Engine::Engine(EngineConfig config) : impl_(std::make_unique<Impl>(std::move(config))) {}
Engine::~Engine() = default;

void Engine::set_layer_ops(std::unique_ptr<LayerOps> ops) {
  impl_->layer_ops = std::move(ops);
  if (impl_->initialized) impl_->create_executor();
}

void Engine::initialize() { impl_->initialize(); }
bool Engine::initialized() const { return impl_->initialized; }

bool Engine::start_api() {
  impl_->initialize();
  return impl_->api != nullptr && impl_->api->start(impl_->config.api_port);
}

bool Engine::step_once() { return impl_->step_once(); }

int Engine::run() {
  impl_->initialize();
  if (impl_->layer_ops == nullptr)
    throw std::runtime_error("engine: no compute backend installed (CUDA kernels are required)");
  if (!start_api()) return 1;

  while (!impl_->stop_requested) {
    if (impl_->step_once()) continue;
    std::unique_lock<std::mutex> lock(impl_->wake_mutex);
    impl_->wake_cv.wait_for(lock, std::chrono::milliseconds(10), [this] {
      return impl_->stop_requested.load() || impl_->pending_wake.load();
    });
    impl_->pending_wake = false;
  }
  impl_->service->stop();
  impl_->api->stop();
  return 0;
}

void Engine::stop() {
  impl_->stop_requested = true;
  impl_->wake_cv.notify_all();
}

const EngineConfig& Engine::config() const { return impl_->config; }
Scheduler& Engine::scheduler() { return *impl_->scheduler; }
GenerationService& Engine::generation_service() { return *impl_->service; }
std::uint16_t Engine::api_port() const { return impl_->api ? impl_->api->port() : 0; }

}  // namespace engine
