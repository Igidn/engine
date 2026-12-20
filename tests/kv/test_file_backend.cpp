#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "../support/gguf_builder.h"
#include "kv/file_backend.h"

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

engine::FetchRequest request(engine::BlockId block, std::uint8_t* memory) {
    engine::FetchRequest fetch;
    fetch.block_id = block;
    fetch.gpu_addr = memory;
    return fetch;
}

void test_roundtrip() {
    const test_support::TempDir dir;
    const auto path = dir.path / "tier.bin";
    engine::FileBackend backend(path, 4);
    CHECK(backend.capacity_blocks() == 4);
    CHECK(backend.path() == path);

    std::vector<std::uint8_t> zeros(engine::kFetchBlockBytes, 0xff);
    engine::FetchRequest fetch = request(1, zeros.data());
    backend.submit({&fetch, 1});
    CHECK(fetch.status == engine::FetchStatus::Pending);
    backend.finish({&fetch, 1});
    CHECK(fetch.status == engine::FetchStatus::Done);
    CHECK(std::all_of(zeros.begin(), zeros.end(), [](std::uint8_t byte) { return byte == 0; }));

    std::vector<std::uint8_t> source(engine::kFetchBlockBytes);
    fill(source, 0x20);
    engine::FetchRequest write = request(2, source.data());
    backend.demote({&write, 1});
    backend.finish({&write, 1});
    CHECK(write.status == engine::FetchStatus::Done);

    std::vector<std::uint8_t> destination(engine::kFetchBlockBytes, 0);
    engine::FetchRequest read = request(2, destination.data());
    backend.submit({&read, 1});
    backend.finish({&read, 1});
    CHECK(read.status == engine::FetchStatus::Done);
    CHECK(destination == source);
}

void test_invalid_requests() {
    const test_support::TempDir dir;
    engine::FileBackend backend(dir.path / "tier.bin", 2);
    std::vector<std::uint8_t> memory(engine::kFetchBlockBytes);

    engine::FetchRequest out_of_range = request(2, memory.data());
    engine::FetchRequest null_memory = request(0, nullptr);
    engine::FetchRequest requests[] = {out_of_range, null_memory};
    backend.submit(requests);
    CHECK(requests[0].status == engine::FetchStatus::Invalid);
    CHECK(requests[1].status == engine::FetchStatus::Invalid);
}

void test_shared_file_across_backends() {
    const test_support::TempDir dir;
    const auto path = dir.path / "shared.bin";
    {
        engine::FileBackend writer(path, 2);
        for (engine::BlockId block = 0; block < 2; ++block) {
            std::vector<std::uint8_t> data(engine::kFetchBlockBytes);
            fill(data, static_cast<std::uint8_t>(0x40 + block));
            engine::FetchRequest write = request(block, data.data());
            writer.demote({&write, 1});
            writer.finish({&write, 1});
            CHECK(write.status == engine::FetchStatus::Done);
        }
    }
    engine::FileBackend reader(path, 2);
    for (engine::BlockId block = 0; block < 2; ++block) {
        std::vector<std::uint8_t> expected(engine::kFetchBlockBytes);
        fill(expected, static_cast<std::uint8_t>(0x40 + block));
        std::vector<std::uint8_t> actual(engine::kFetchBlockBytes, 0);
        engine::FetchRequest read = request(block, actual.data());
        reader.submit({&read, 1});
        reader.finish({&read, 1});
        CHECK(actual == expected);
    }
    CHECK(std::filesystem::file_size(path) == 2 * engine::kFetchBlockBytes);
}

void test_construction_errors() {
    const test_support::TempDir dir;
    bool threw = false;
    try {
        engine::FileBackend backend(dir.path / "tier.bin", 0);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);

    threw = false;
    try {
        engine::FileBackend backend(dir.path / "missing-dir" / "tier.bin", 1);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    CHECK(threw);
}

}  // namespace

int main() {
    test_roundtrip();
    test_invalid_requests();
    test_shared_file_across_backends();
    test_construction_errors();
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "all file backend checks passed\n";
    return 0;
}
