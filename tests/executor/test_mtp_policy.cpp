#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "config/engine_config.h"
#include "executor/mtp_policy.h"

namespace {

int failures = 0;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << ": " #cond \
                      << "\n";                                                 \
            ++failures;                                                        \
        }                                                                      \
    } while (0)

engine::EngineConfig load(std::vector<const char*> args) {
    std::vector<const char*> argv{"engine"};
    argv.insert(argv.end(), args.begin(), args.end());
    return engine::load_config(static_cast<int>(argv.size()), argv.data());
}

engine::MtpPolicy::Telemetry good_telemetry() {
    engine::MtpPolicy::Telemetry telemetry;
    telemetry.acceptance_rate = 0.54;
    telemetry.mtp_tokens_per_s = 53.6;
    telemetry.baseline_tokens_per_s = 50.1;
    return telemetry;
}

void test_policy_decisions() {
    {  // Off by config.
        const engine::EngineConfig config;
        const engine::MtpPolicy policy(config);
        CHECK(!policy.configured());
        CHECK(!policy.enabled(1, good_telemetry()));
    }
    {  // Single stream, healthy acceptance.
        engine::EngineConfig config;
        config.mtp_enabled = true;
        const engine::MtpPolicy policy(config);
        CHECK(policy.configured());
        CHECK(policy.enabled(1, good_telemetry()));
        CHECK(!policy.enabled(2, good_telemetry()));  // above max running
        CHECK(!policy.enabled(0, good_telemetry()));
    }
    {  // Concurrency ceiling is configurable.
        engine::EngineConfig config;
        config.mtp_enabled = true;
        config.mtp_max_running_seqs = 4;
        const engine::MtpPolicy policy(config);
        CHECK(policy.max_running_seqs() == 4);
        CHECK(policy.enabled(3, good_telemetry()));
        CHECK(!policy.enabled(5, good_telemetry()));
    }
    {  // Poor acceptance disables.
        engine::EngineConfig config;
        config.mtp_enabled = true;
        const engine::MtpPolicy policy(config);
        auto telemetry = good_telemetry();
        telemetry.acceptance_rate = 0.1;
        CHECK(!policy.enabled(1, telemetry));
    }
    {  // Measured regression disables.
        engine::EngineConfig config;
        config.mtp_enabled = true;
        const engine::MtpPolicy policy(config);
        auto telemetry = good_telemetry();
        telemetry.mtp_tokens_per_s = 40.0;
        CHECK(!policy.enabled(1, telemetry));
        telemetry.baseline_tokens_per_s = 0.0;  // no baseline: acceptance decides
        CHECK(policy.enabled(1, telemetry));
    }
    {  // Custom acceptance threshold.
        engine::EngineConfig config;
        config.mtp_enabled = true;
        config.mtp_min_acceptance = 0.6f;
        const engine::MtpPolicy policy(config);
        CHECK(std::abs(policy.min_acceptance() - 0.6) < 1e-6);
        CHECK(!policy.enabled(1, good_telemetry()));
    }
}

void test_config_roundtrip() {
    const engine::EngineConfig config = load({"--mtp", "--mtp-max-running-seqs", "3",
                                              "--mtp-min-acceptance", "0.45"});
    CHECK(config.mtp_enabled);
    CHECK(config.mtp_max_running_seqs == 3);
    CHECK(std::abs(config.mtp_min_acceptance - 0.45f) < 1e-6f);
    CHECK(engine::validate_config(config).empty());

    engine::EngineConfig bad;
    bad.mtp_max_running_seqs = 0;
    CHECK(!engine::validate_config(bad).empty());
    bad.mtp_max_running_seqs = 1;
    bad.mtp_min_acceptance = 1.5f;
    CHECK(!engine::validate_config(bad).empty());

    bool threw = false;
    try {
        load({"--mtp-min-acceptance", "1.5"});
    } catch (const std::runtime_error&) {
        threw = true;
    }
    CHECK(threw);

    threw = false;
    try {
        load({"--mtp-max-running-seqs", "0"});
    } catch (const std::runtime_error&) {
        threw = true;
    }
    CHECK(threw);
}

}  // namespace

int main() {
    test_policy_decisions();
    test_config_roundtrip();
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "all MTP policy checks passed\n";
    return 0;
}
