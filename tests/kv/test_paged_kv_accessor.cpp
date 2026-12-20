#include <cstdint>
#include <cstring>
#include <iostream>
#include <new>
#include <stdexcept>
#include <vector>

#include "kv/block_manager.h"
#include "kv/paged_kv_accessor.h"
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

struct GpuPool {
    explicit GpuPool(std::size_t bytes)
        : bytes(bytes),
          data(static_cast<std::uint8_t*>(::operator new(bytes, std::align_val_t(4096)))) {
        std::memset(data, 0, bytes);
    }
    ~GpuPool() { ::operator delete(data, std::align_val_t(4096)); }
    std::size_t bytes;
    std::uint8_t* data;
};

void test_accessor_tiers() {
    constexpr std::uint64_t kBlock = engine::kFetchBlockBytes;
    GpuPool gpu(1 * kBlock);
    engine::RamBackend host(2 * kBlock, engine::RamBackend::Pinning::Disabled);
    engine::BlockManager manager({1, 2, kBlock, gpu.data}, host);

    engine::PagedKvLayout layout;
    layout.gpu_pool = gpu.data;
    layout.gpu_block_bytes = kBlock;
    layout.host_pool = host.mapped_block(0);
    layout.host_block_bytes = kBlock;
    engine::PagedKvAccessor accessor(manager, layout);

    engine::Sequence seq;
    seq.id = 11;
    CHECK(manager.alloc_block(seq.id, 0, 0) != nullptr);

    const auto entries = accessor.entries_for_layer(seq, 0);
    CHECK(entries.size() == 1);
    CHECK(accessor.entries_for_layer(seq, 5).empty());
    CHECK(accessor.block_data(0, entries[0]) == gpu.data + entries[0].physical_slot * kBlock);
    CHECK(accessor.is_resident_at_attention(entries[0]));

    CHECK(manager.evict_lru_to_host());
    const auto hosted = accessor.entries_for_layer(seq, 0);
    CHECK(hosted[0].tier == engine::BlockTier::Host);
    CHECK(accessor.block_data(0, hosted[0]) ==
          layout.host_pool + hosted[0].physical_slot * kBlock);
    CHECK(accessor.is_resident_at_attention(hosted[0]));

    // Without a mapped host tier, host blocks are not resident at attention.
    engine::PagedKvLayout no_host = layout;
    no_host.host_pool = nullptr;
    no_host.host_block_bytes = 0;
    engine::PagedKvAccessor strict(manager, no_host);
    const auto strict_entries = strict.entries_for_layer(seq, 0);
    CHECK(!strict.is_resident_at_attention(strict_entries[0]));
    CHECK(strict.block_data(0, strict_entries[0]) == nullptr);

    engine::BlockTableEntry unallocated;
    CHECK(accessor.block_data(0, unallocated) == nullptr);
    CHECK(!accessor.is_resident_at_attention(unallocated));
}

void test_accessor_validation() {
    constexpr std::uint64_t kBlock = engine::kFetchBlockBytes;
    GpuPool gpu(1 * kBlock);
    engine::RamBackend host(1 * kBlock, engine::RamBackend::Pinning::Disabled);
    engine::BlockManager manager({1, 1, kBlock, gpu.data}, host);

    int threw = 0;
    try {
        engine::PagedKvAccessor accessor(manager, {nullptr, kBlock, nullptr, 0});
    } catch (const std::invalid_argument&) {
        ++threw;
    }
    try {
        engine::PagedKvAccessor accessor(manager, {gpu.data, 0, nullptr, 0});
    } catch (const std::invalid_argument&) {
        ++threw;
    }
    try {
        engine::PagedKvAccessor accessor(manager, {gpu.data, kBlock, host.mapped_block(0), 0});
    } catch (const std::invalid_argument&) {
        ++threw;
    }
    CHECK(threw == 3);
}

}  // namespace

int main() {
    test_accessor_tiers();
    test_accessor_validation();
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "all paged kv accessor checks passed\n";
    return 0;
}
