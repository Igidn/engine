#pragma once

#include <cstdint>
#include <deque>
#include <map>
#include <span>
#include <vector>

#include "core/contracts.h"
#include "core/sequence.h"

namespace engine {

struct SchedulerConfig {
  // Total prefill tokens per step, shared by all running sequences.
  std::uint32_t chunked_prefill_tokens = 1024;
  std::uint32_t max_running_seqs = 8;
  // Admission cap over prompt + max_tokens of admitted sequences; 0 = no cap.
  std::uint64_t max_logical_tokens = 0;
  // Interleave running decodes before prefill chunks.
  bool decode_first = true;
  // End-of-generation tokens: sampling one emits it and finishes the
  // sequence. Empty disables the stop.
  std::vector<TokenId> eog_tokens;
};

struct SchedulerRequest {
  std::vector<TokenId> prompt;
  std::uint32_t max_tokens = 0;  // 0 = unlimited
  // Teacher forcing: when non-empty, these tokens are appended instead of the
  // sampled ones, the end-of-generation stop is disabled, and the sequence
  // finishes after the last forced token (max_tokens is ignored).
  std::vector<TokenId> forced;
};

enum class PreemptionMode { Recompute, Snapshot };

// Continuous-batching scheduler: waiting -> running -> swapped queues,
// iteration-level steps with chunked prefill, decode-first ordering,
// round-robin prefill slices, admission by logical tokens and preemption by
// recompute or snapshot. Single-threaded; the API server serializes access.
class Scheduler {
 public:
  explicit Scheduler(SchedulerConfig config = {});

  // Throws std::invalid_argument for an empty prompt or a request that can
  // never fit the logical budget.
  SeqId submit(SchedulerRequest request);

  // Builds one step's work. Token spans point into scheduler-owned storage
  // and stay valid until on_step_done().
  EngineStepInput step();

  // Accounts the step: advances prefill progress, samples the next token
  // (greedy argmax) from each returned logit vector, finishes sequences that
  // hit max_tokens.
  void on_step_done(const EngineStepOutput& output);

  void preempt(SeqId seq, PreemptionMode mode);
  // Drops a request from every queue and releases its reservation. Its
  // generated tokens stay readable until the scheduler is destroyed.
  void cancel(SeqId seq);

  // Sequence ids retired since the last call (finished, cancelled, or
  // preempted by recompute): their per-sequence resources (GDN state, KV
  // blocks) must be returned to their pools exactly once.
  std::vector<SeqId> take_released();
  // Returns and clears the GDN handle a retired sequence holds.
  GdnStateHandle take_gdn_handle(SeqId seq);

  std::size_t waiting_count() const { return waiting_.size(); }
  std::size_t running_count() const { return running_.size(); }
  std::size_t swapped_count() const { return swapped_.size(); }
  const Sequence* find(SeqId seq) const;
  bool finished(SeqId seq) const;
  std::vector<TokenId> generated(SeqId seq) const;
  std::vector<TokenId> history(SeqId seq) const;
  std::uint64_t logical_tokens_in_use() const { return logical_used_; }

  static TokenId argmax(std::span<const float> logits);

 private:
  struct RequestState {
    Sequence seq;
    std::vector<TokenId> history;  // prompt + generated tokens
    std::vector<TokenId> generated;
    // Tokens that must be prefilled before decoding resumes: the prompt
    // length, or the whole history after a recompute preemption.
    std::uint32_t context_len = 0;
    std::uint32_t prefilled = 0;
    std::uint32_t max_tokens = 0;
    // Remaining teacher-forced tokens (see SchedulerRequest::forced).
    std::vector<TokenId> forced;
    std::size_t forced_next = 0;
    std::uint64_t logical_reservation = 0;
    bool admitted = false;
    bool finished = false;
  };

  struct StepRecord {
    SeqId seq = kInvalidSeqId;
    std::uint32_t tokens = 0;
    bool decode = false;
  };

  void finish_request(RequestState& state);
  bool is_eog(TokenId token) const;
  static bool contains(const std::deque<SeqId>& queue, SeqId seq);
  static void remove(std::deque<SeqId>& queue, SeqId seq);

  SchedulerConfig config_;
  SeqId next_id_ = 1;
  std::map<SeqId, RequestState> requests_;
  std::deque<SeqId> waiting_;
  std::deque<SeqId> running_;
  std::deque<SeqId> swapped_;
  std::deque<SeqId> released_;
  std::vector<StepRecord> last_step_;
  std::uint64_t logical_used_ = 0;
  std::size_t prefill_cursor_ = 0;
};

}  // namespace engine
