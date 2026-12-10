#pragma once

// Task 2 (WORK_SPLIT): the sequence object the scheduler (Task 19) owns and
// the API server (Task 22) observes. State transitions are owned by the
// scheduler; this header only pins the shape.

#include <chrono>
#include <cstdint>
#include <string_view>
#include <vector>

#include "core/block_table.h"

namespace engine {

// Handle to a sequence's fixed-size GDN recurrent+conv state, allocated by
// the GDN state pool (Task 9). Inline sentinel avoids coupling Sequence to
// the pool's implementation; Task 9 fills/validates handles.
struct GdnStateHandle {
  std::uint64_t value = kInvalidSeqId;  // pool-local index, not a SeqId

  bool valid() const { return value != kInvalidSeqId; }
  explicit operator bool() const { return valid(); }
  static GdnStateHandle invalid() { return GdnStateHandle{}; }

  friend bool operator==(GdnStateHandle a, GdnStateHandle b) {
    return a.value == b.value;
  }
  friend bool operator!=(GdnStateHandle a, GdnStateHandle b) { return !(a == b); }
};

enum class SeqState : std::uint8_t { Waiting, Running, Swapped };

constexpr std::string_view to_string(SeqState state) {
  switch (state) {
    case SeqState::Waiting: return "waiting";
    case SeqState::Running: return "running";
    case SeqState::Swapped: return "swapped";
  }
  return "unknown";
}

struct Sequence {
  SeqId id = kInvalidSeqId;
  SeqState state = SeqState::Waiting;
  // One table per QSA layer that has materialised KV for this sequence, in
  // ascending layer order (BlockTable::layer says which). Owned here so a
  // preemption snapshot (Task 19) is just the tables plus the GDN handle;
  // BlockManager (Task 17) is the only writer of entries.
  std::vector<BlockTable> block_table;
  GdnStateHandle gdn_handle{};

  // Scheduler-maintained wall clock for the idle watchdog (Tasks 5/23) and
  // the API's /health endpoint. Default {} means "never active yet".
  std::chrono::steady_clock::time_point last_activity{};

  // Logical tokens consumed (materialised) so far. IExecutor advances this
  // by the tokens it processes; the scheduler (Task 19) derives chunked-
  // prefill progress from it and keeps prompt length / sampling params in
  // its own per-request record.
  std::uint32_t num_tokens = 0;

  const BlockTable* table_for_layer(LayerId layer) const {
    for (const BlockTable& table : block_table) {
      if (table.layer == layer) return &table;
    }
    return nullptr;
  }
  BlockTable* table_for_layer(LayerId layer) {
    for (BlockTable& table : block_table) {
      if (table.layer == layer) return &table;
    }
    return nullptr;
  }
};

}  // namespace engine
