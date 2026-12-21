#include "scheduler/scheduler.h"

#include <algorithm>
#include <chrono>
#include <limits>
#include <stdexcept>
#include <utility>

namespace engine {

Scheduler::Scheduler(SchedulerConfig config) : config_(config) {
  if (config_.chunked_prefill_tokens == 0)
    throw std::invalid_argument("Scheduler: chunked prefill budget must be > 0");
  if (config_.max_running_seqs == 0)
    throw std::invalid_argument("Scheduler: max running sequences must be > 0");
}

bool Scheduler::contains(const std::deque<SeqId>& queue, SeqId seq) {
  return std::find(queue.begin(), queue.end(), seq) != queue.end();
}

void Scheduler::remove(std::deque<SeqId>& queue, SeqId seq) {
  queue.erase(std::remove(queue.begin(), queue.end(), seq), queue.end());
}

SeqId Scheduler::submit(SchedulerRequest request) {
  if (request.prompt.empty())
    throw std::invalid_argument("Scheduler::submit: empty prompt");
  const std::uint32_t max_tokens =
      request.forced.empty() ? request.max_tokens
                             : static_cast<std::uint32_t>(request.forced.size());
  const std::uint64_t reservation =
      request.prompt.size() + static_cast<std::uint64_t>(max_tokens);
  if (config_.max_logical_tokens != 0 && reservation > config_.max_logical_tokens)
    throw std::invalid_argument("Scheduler::submit: request exceeds the logical budget");

  const SeqId id = next_id_++;
  RequestState state;
  state.seq.id = id;
  state.seq.state = SeqState::Waiting;
  state.history = std::move(request.prompt);
  state.context_len = static_cast<std::uint32_t>(state.history.size());
  state.max_tokens = max_tokens;
  state.forced = std::move(request.forced);
  state.logical_reservation = reservation;
  requests_.emplace(id, std::move(state));
  waiting_.push_back(id);
  return id;
}

EngineStepInput Scheduler::step() {
  last_step_.clear();
  EngineStepInput input;

  while (running_.size() < config_.max_running_seqs && !swapped_.empty()) {
    const SeqId id = swapped_.front();
    swapped_.pop_front();
    requests_.at(id).seq.state = SeqState::Running;
    running_.push_back(id);
  }

  while (running_.size() < config_.max_running_seqs && !waiting_.empty()) {
    const SeqId id = waiting_.front();
    RequestState& state = requests_.at(id);
    if (config_.max_logical_tokens != 0 &&
        logical_used_ + state.logical_reservation > config_.max_logical_tokens)
      break;
    waiting_.pop_front();
    if (!state.admitted) {
      logical_used_ += state.logical_reservation;
      state.admitted = true;
    }
    state.seq.state = SeqState::Running;
    running_.push_back(id);
  }

  const auto add_item = [&](SeqId id, std::uint32_t count, bool decode) {
    RequestState& state = requests_.at(id);
    EngineStepInput::Item item;
    item.seq = &state.seq;
    item.tokens = std::span<const TokenId>(state.history.data() + state.prefilled, count);
    item.decode = decode;
    input.items.push_back(item);
    last_step_.push_back(StepRecord{id, count, decode});
  };

  if (config_.decode_first) {
    for (const SeqId id : running_) {
      const RequestState& state = requests_.at(id);
      if (state.finished || state.prefilled < state.context_len) continue;
      if (state.prefilled < state.history.size()) add_item(id, 1, true);
    }
  }

  std::uint32_t budget = config_.chunked_prefill_tokens;
  const std::size_t running_count = running_.size();
  for (std::size_t offset = 0; offset < running_count && budget > 0; ++offset) {
    const std::size_t index = (prefill_cursor_ + offset) % running_count;
    const SeqId id = running_[index];
    const RequestState& state = requests_.at(id);
    if (state.finished || state.prefilled >= state.context_len) continue;
    const std::uint32_t chunk =
        std::min(budget, state.context_len - state.prefilled);
    add_item(id, chunk, false);
    budget -= chunk;
  }
  if (running_count != 0) prefill_cursor_ = (prefill_cursor_ + 1) % running_count;

  if (!config_.decode_first) {
    for (const SeqId id : running_) {
      const RequestState& state = requests_.at(id);
      if (state.finished || state.prefilled < state.context_len) continue;
      if (state.prefilled < state.history.size()) add_item(id, 1, true);
    }
  }
  return input;
}

void Scheduler::on_step_done(const EngineStepOutput& output) {
  const auto now = std::chrono::steady_clock::now();
  for (const StepRecord& record : last_step_) {
    const auto it = requests_.find(record.seq);
    if (it == requests_.end()) continue;
    RequestState& state = it->second;
    if (state.finished) continue;

    state.prefilled += record.tokens;
    state.seq.num_tokens = state.prefilled;
    state.seq.last_activity = now;

    const SeqStepOutput* result = output.find(record.seq);
    if (result == nullptr) continue;
    const bool context_complete = record.decode || state.prefilled >= state.context_len;
    if (!context_complete || result->next_token_logits.empty()) continue;

    const bool forced_step = state.forced_next < state.forced.size();
    const TokenId next = forced_step ? state.forced[state.forced_next++]
                                     : argmax(result->next_token_logits);
    if (next == kInvalidTokenId) continue;
    state.history.push_back(next);
    state.generated.push_back(next);
    // The end-of-generation token is part of the stream (llama.cpp emits it
    // too, with empty text) and then finishes the sequence. A teacher-forced
    // stream ignores it: the continuation is fixed and runs to its end.
    if ((!forced_step && is_eog(next)) ||
        (state.max_tokens != 0 && state.generated.size() >= state.max_tokens))
      finish_request(state);
  }
  last_step_.clear();
}

bool Scheduler::is_eog(TokenId token) const {
  return std::find(config_.eog_tokens.begin(), config_.eog_tokens.end(), token) !=
         config_.eog_tokens.end();
}

void Scheduler::finish_request(RequestState& state) {
  state.finished = true;
  remove(running_, state.seq.id);
  released_.push_back(state.seq.id);
  if (state.admitted) {
    logical_used_ -= std::min(logical_used_, state.logical_reservation);
    state.admitted = false;
  }
}

void Scheduler::preempt(SeqId id, PreemptionMode mode) {
  const auto it = requests_.find(id);
  if (it == requests_.end() || it->second.finished) return;
  RequestState& state = it->second;

  const bool was_running = contains(running_, id);
  if (mode == PreemptionMode::Snapshot && !was_running) return;

  remove(running_, id);
  remove(waiting_, id);
  remove(swapped_, id);

  if (mode == PreemptionMode::Snapshot) {
    state.seq.state = SeqState::Swapped;
    swapped_.push_back(id);
    return;
  }

  state.prefilled = 0;
  state.context_len = static_cast<std::uint32_t>(state.history.size());
  state.seq.num_tokens = 0;
  state.seq.state = SeqState::Waiting;
  // The replay starts from scratch, so the old GDN state and KV blocks are
  // stale; retire them and let the next admission allocate fresh ones.
  released_.push_back(id);
  if (state.admitted) {
    logical_used_ -= std::min(logical_used_, state.logical_reservation);
    state.admitted = false;
  }
  waiting_.push_front(id);
}

void Scheduler::cancel(SeqId id) {
  const auto it = requests_.find(id);
  if (it == requests_.end() || it->second.finished) return;
  RequestState& state = it->second;
  remove(running_, id);
  remove(waiting_, id);
  remove(swapped_, id);
  if (state.admitted) {
    logical_used_ -= std::min(logical_used_, state.logical_reservation);
    state.admitted = false;
  }
  state.finished = true;
  released_.push_back(id);
}

std::vector<SeqId> Scheduler::take_released() {
  std::vector<SeqId> released(released_.begin(), released_.end());
  released_.clear();
  return released;
}

GdnStateHandle Scheduler::take_gdn_handle(SeqId id) {
  const auto it = requests_.find(id);
  if (it == requests_.end()) return GdnStateHandle::invalid();
  const GdnStateHandle handle = it->second.seq.gdn_handle;
  it->second.seq.gdn_handle = GdnStateHandle::invalid();
  return handle;
}

const Sequence* Scheduler::find(SeqId id) const {
  const auto it = requests_.find(id);
  return it == requests_.end() ? nullptr : &it->second.seq;
}

bool Scheduler::finished(SeqId id) const {
  const auto it = requests_.find(id);
  return it != requests_.end() && it->second.finished;
}

std::vector<TokenId> Scheduler::generated(SeqId id) const {
  const auto it = requests_.find(id);
  return it == requests_.end() ? std::vector<TokenId>{} : it->second.generated;
}

std::vector<TokenId> Scheduler::history(SeqId id) const {
  const auto it = requests_.find(id);
  return it == requests_.end() ? std::vector<TokenId>{} : it->second.history;
}

TokenId Scheduler::argmax(std::span<const float> logits) {
  TokenId best = kInvalidTokenId;
  float best_value = -std::numeric_limits<float>::infinity();
  for (std::size_t i = 0; i < logits.size(); ++i) {
    if (logits[i] > best_value) {
      best_value = logits[i];
      best = static_cast<TokenId>(i);
    }
  }
  return best;
}

}  // namespace engine
