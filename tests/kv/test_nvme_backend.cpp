#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

#include "../support/gguf_builder.h"
#include "kv/nvme_backend.h"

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

void fill(std::vector<std::uint8_t>& buffer, std::uint8_t seed) {
    for (std::size_t i = 0; i < buffer.size(); ++i)
        buffer[i] = static_cast<std::uint8_t>(seed + i);
}

void test_roundtrip_over_staging() {
    const test_support::TempDir dir;
    engine::NvmeBackend backend({.device_path = {},
                                 .staging_path = dir.path / "nvme-tier.bin",
                                 .capacity_blocks = 4});
    CHECK(!backend.hardware_backed());
    CHECK(backend.capacity_blocks() == 4);

    std::vector<std::uint8_t> source(engine::kFetchBlockBytes);
    fill(source, 0x11);
    engine::FetchRequest write{1, source.data(), nullptr, engine::FetchStatus::Invalid};
    backend.demote({&write, 1});
    backend.finish({&write, 1});
    CHECK(write.status == engine::FetchStatus::Done);

    std::vector<std::uint8_t> destination(engine::kFetchBlockBytes, 0);
    engine::FetchRequest read{1, destination.data(), nullptr, engine::FetchStatus::Invalid};
    backend.submit({&read, 1});
    backend.finish({&read, 1});
    CHECK(read.status == engine::FetchStatus::Done);
    CHECK(destination == source);

    engine::FetchRequest invalid{9, destination.data(), nullptr, engine::FetchStatus::Invalid};
    backend.submit({&invalid, 1});
    CHECK(invalid.status == engine::FetchStatus::Invalid);
}

void test_gated_hardware_path() {
    const test_support::TempDir dir;
    bool threw = false;
    try {
        engine::NvmeBackend backend({.device_path = "/dev/nvme0n1",
                                     .staging_path = dir.path / "tier.bin",
                                     .capacity_blocks = 1});
    } catch (const std::runtime_error&) {
        threw = true;
    }
    CHECK(threw);

    threw = false;
    try {
        engine::NvmeBackend backend({.device_path = {},
                                     .staging_path = {},
                                     .capacity_blocks = 1});
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);

    threw = false;
    try {
        engine::NvmeBackend backend({.device_path = {},
                                     .staging_path = dir.path / "tier.bin",
                                     .capacity_blocks = 0});
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);
}

}  // namespace

int main() {
    test_roundtrip_over_staging();
    test_gated_hardware_path();
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "all NVMe backend checks passed\n";
    return 0;
}
