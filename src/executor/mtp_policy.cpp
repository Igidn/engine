#include "executor/mtp_policy.h"

namespace engine {

MtpPolicy::MtpPolicy(const EngineConfig& config)
    : configured_(config.mtp_enabled),
      max_running_seqs_(config.mtp_max_running_seqs),
      min_acceptance_(config.mtp_min_acceptance) {}

bool MtpPolicy::enabled(std::uint32_t n_running, const Telemetry& telemetry) const {
  if (!configured_) return false;
  if (n_running == 0 || n_running > max_running_seqs_) return false;
  if (telemetry.acceptance_rate < min_acceptance_) return false;
  if (telemetry.baseline_tokens_per_s > 0.0 &&
      telemetry.mtp_tokens_per_s < telemetry.baseline_tokens_per_s)
    return false;
  return true;
}

}  // namespace engine
