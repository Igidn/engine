#include <cstdint>
#include <cstring>
#include <iostream>
#include <new>
#include <stdexcept>

#include "kv/ram_backend.h"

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

template <typename Fn>
bool throws(Fn&& fn) {
    try {
        fn();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

class BlockBuffer {
public:
    explicit BlockBuffer(std::size_t bytes)
        : bytes_(bytes),
          data_(static_cast<std::uint8_t*>(::operator new(bytes, std::align_val_t(4096)))) {
        std::memset(data_, 0, bytes_);
    }
    ~BlockBuffer() { ::operator delete(data_, std::align_val_t(4096)); }
    BlockBuffer(const BlockBuffer&) = delete;
    BlockBuffer& operator=(const BlockBuffer&) = delete;

    std::uint8_t* data() { return data_; }
    std::size_t size() const { return bytes_; }

private:
    std::size_t bytes_;
    std::uint8_t* data_;
};

void fill(std::uint8_t* data, std::size_t bytes, std::uint8_t seed) {
    for (std::size_t i = 0; i < bytes; ++i)
        data[i] = static_cast<std::uint8_t>(seed + i);
}

void test_pool_geometry() {
    CHECK(throws([] { engine::RamBackend backend(0); }));
    CHECK(throws([] { engine::RamBackend backend(100); }));  // < one block

    engine::RamBackend backend(3 * engine::kFetchBlockBytes + 100,
                               engine::RamBackend::Pinning::Disabled);
    CHECK(backend.capacity_blocks() == 3);
    CHECK(backend.pool_bytes() == 3 * engine::kFetchBlockBytes);
    CHECK(!backend.pinned());
    CHECK(backend.host_block(0) != nullptr);
    CHECK(backend.host_block(2) != nullptr);
    CHECK(backend.host_block(3) == nullptr);
    CHECK(backend.mapped_block(1) == backend.host_block(1));
    CHECK(reinterpret_cast<std::uintptr_t>(backend.host_block(0)) % 4096 == 0);
}

void test_fetch_roundtrip() {
    engine::RamBackend backend(8 * engine::kFetchBlockBytes,
                               engine::RamBackend::Pinning::Disabled);
    fill(backend.host_block(3), engine::kFetchBlockBytes, 0x30);

    BlockBuffer gpu(engine::kFetchBlockBytes);
    engine::FetchRequest request;
    request.block_id = 3;
    request.gpu_addr = gpu.data();

    backend.submit({&request, 1});
    CHECK(request.status == engine::FetchStatus::Pending);
    CHECK(request.host_addr == backend.host_block(3));

    backend.finish({&request, 1});
    CHECK(request.status == engine::FetchStatus::Done);
    CHECK(std::memcmp(gpu.data(), backend.host_block(3), engine::kFetchBlockBytes) == 0);
}

void test_invalid_requests() {
    engine::RamBackend backend(4 * engine::kFetchBlockBytes,
                               engine::RamBackend::Pinning::Disabled);
    BlockBuffer gpu(engine::kFetchBlockBytes);

    engine::FetchRequest out_of_range;
    out_of_range.block_id = 4;
    out_of_range.gpu_addr = gpu.data();

    engine::FetchRequest null_gpu;
    null_gpu.block_id = 0;

    engine::FetchRequest misaligned;
    misaligned.block_id = 0;
    misaligned.gpu_addr = gpu.data() + 1;

    engine::FetchRequest requests[] = {out_of_range, null_gpu, misaligned};
    backend.submit(requests);
    for (const auto& request : requests) CHECK(request.status == engine::FetchStatus::Invalid);

    // finish() never revives a request that was not accepted.
    backend.finish(requests);
    for (const auto& request : requests) CHECK(request.status == engine::FetchStatus::Invalid);
}

void test_demote_roundtrip() {
    engine::RamBackend backend(4 * engine::kFetchBlockBytes,
                               engine::RamBackend::Pinning::Disabled);
    BlockBuffer gpu(engine::kFetchBlockBytes);
    fill(gpu.data(), gpu.size(), 0x77);

    engine::FetchRequest request;
    request.block_id = 2;
    request.gpu_addr = gpu.data();

    backend.demote({&request, 1});
    CHECK(request.status == engine::FetchStatus::Done);
    CHECK(std::memcmp(backend.host_block(2), gpu.data(), engine::kFetchBlockBytes) == 0);
}

void test_status_helpers() {
    CHECK(engine::to_string(engine::FetchStatus::Pending) == "pending");
    CHECK(engine::to_string(engine::FetchStatus::Done) == "done");
    CHECK(engine::to_string(engine::FetchStatus::Failed) == "failed");
    CHECK(engine::to_string(engine::FetchStatus::Invalid) == "invalid");
    CHECK(engine::is_terminal(engine::FetchStatus::Done));
    CHECK(engine::is_terminal(engine::FetchStatus::Failed));
    CHECK(!engine::is_terminal(engine::FetchStatus::Pending));
    CHECK(!engine::is_terminal(engine::FetchStatus::Invalid));
    CHECK(engine::is_transfer_aligned(nullptr));
    CHECK(!engine::is_transfer_aligned(reinterpret_cast<void*>(1)));
    CHECK(engine::is_transfer_aligned(reinterpret_cast<void*>(16)));
}

void test_two_waves_before_finish() {
    engine::RamBackend backend(4 * engine::kFetchBlockBytes,
                               engine::RamBackend::Pinning::Disabled);
    fill(backend.host_block(0), engine::kFetchBlockBytes, 0x01);
    fill(backend.host_block(1), engine::kFetchBlockBytes, 0x02);

    BlockBuffer first(engine::kFetchBlockBytes);
    BlockBuffer second(engine::kFetchBlockBytes);
    engine::FetchRequest a{0, first.data(), nullptr, engine::FetchStatus::Invalid};
    engine::FetchRequest b{1, second.data(), nullptr, engine::FetchStatus::Invalid};

    backend.submit({&a, 1});
    backend.submit({&b, 1});
    backend.finish({&a, 1});
    backend.finish({&b, 1});

    CHECK(a.status == engine::FetchStatus::Done);
    CHECK(b.status == engine::FetchStatus::Done);
    CHECK(std::memcmp(first.data(), backend.host_block(0), engine::kFetchBlockBytes) == 0);
    CHECK(std::memcmp(second.data(), backend.host_block(1), engine::kFetchBlockBytes) == 0);
}

}  // namespace

int main() {
    test_pool_geometry();
    test_fetch_roundtrip();
    test_invalid_requests();
    test_demote_roundtrip();
    test_status_helpers();
    test_two_waves_before_finish();
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "all ram_backend checks passed\n";
    return 0;
}
