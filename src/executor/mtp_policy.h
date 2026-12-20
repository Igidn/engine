#pragma once

#include <cstdint>

#include "config/engine_config.h"

namespace engine {

// Decides per step whether the MTP draft-verify path should run. MTP is
// enabled by config, only pays off at low concurrency, and is dropped when
// draft acceptance or the measured speedup degrades.
class MtpPolicy {
 public:
  struct Telemetry {
    double acceptance_rate = 0.0;  // accepted drafts / proposed drafts
    double mtp_tokens_per_s = 0.0;
    double baseline_tokens_per_s = 0.0;
  };

  explicit MtpPolicy(const EngineConfig& config);

  bool enabled(std::uint32_t n_running, const Telemetry& telemetry) const;

  bool configured() const { return configured_; }
  std::uint32_t max_running_seqs() const { return max_running_seqs_; }
  double min_acceptance() const { return min_acceptance_; }

 private:
  bool configured_ = false;
  std::uint32_t max_running_seqs_ = 1;
  double min_acceptance_ = 0.3;
};

}  // namespace engine
