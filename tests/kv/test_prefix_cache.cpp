#include <cstdint>
#include <cstring>
#include <iostream>
#include <new>
#include <vector>

#include "kv/block_manager.h"
#include "kv/prefix_cache.h"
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

void test_sharing() {
    constexpr std::uint64_t kBlock = engine::kFetchBlockBytes;
    GpuPool gpu(2 * kBlock);
    engine::RamBackend host(4 * kBlock, engine::RamBackend::Pinning::Disabled);
    engine::BlockManager manager({2, 4, kBlock, gpu.data}, host);
    engine::PrefixCache cache(manager, {.max_entries = 2});

    engine::Sequence a;
    a.id = 1;
    engine::Sequence b;
    b.id = 2;
    const std::vector<engine::TokenId> prefix{1, 2, 3, 4};

    engine::BlockTableEntry* a0 = cache.find_or_alloc(a, 0, 0, prefix);
    CHECK(a0 != nullptr);
    CHECK(cache.misses() == 1);
    CHECK(cache.hits() == 0);
    const engine::PhysicalSlot shared_slot = a0->physical_slot;

    engine::BlockTableEntry* b0 = cache.find_or_alloc(b, 0, 0, prefix);
    CHECK(b0 != nullptr);
    CHECK(cache.hits() == 1);
    CHECK(b0->physical_slot == shared_slot);
    CHECK(manager.live_blocks() == 1);
    CHECK(manager.gpu_used() == 1);
    CHECK(a0->refcount == 3);  // two sequence entries + the cache retain

    // Same prefix on another layer is a different physical block.
    engine::BlockTableEntry* b1 = cache.find_or_alloc(b, 1, 0, prefix);
    CHECK(b1 != nullptr);
    CHECK(b1->physical_slot != shared_slot);
    CHECK(cache.size() == 2);

    // A third distinct key evicts the least recently used cache entry.
    engine::Sequence c;
    c.id = 3;
    const std::vector<engine::TokenId> other{9, 8, 7};
    CHECK(cache.find_or_alloc(c, 0, 0, other) != nullptr);
    CHECK(cache.size() == 2);
    CHECK(cache.evictions() == 1);

    // The shared block was demoted (it was the LRU): every entry follows.
    const engine::BlockTableEntry* a_entry = manager.find(1, 0, 0);
    const engine::BlockTableEntry* b_entry = manager.find(2, 0, 0);
    CHECK(a_entry != nullptr);
    CHECK(b_entry != nullptr);
    if (a_entry != nullptr && b_entry != nullptr) {
        CHECK(a_entry->tier == engine::BlockTier::Host);
        CHECK(b_entry->tier == engine::BlockTier::Host);
        CHECK(a_entry->physical_slot == b_entry->physical_slot);
        CHECK(a_entry->refcount == b_entry->refcount);
    }

    // Repeated find_or_alloc for an existing entry changes nothing.
    const std::size_t size_before = cache.size();
    CHECK(cache.find_or_alloc(b, 1, 0, prefix) == b1);
    CHECK(cache.size() == size_before);

    manager.free_seq(1);
    manager.free_seq(2);
    manager.free_seq(3);
    CHECK(manager.live_blocks() == 2);  // the cache still holds its entries
    cache.clear();
    CHECK(manager.live_blocks() == 0);
    CHECK(cache.size() == 0);
}

void test_zero_capacity_cache() {
    constexpr std::uint64_t kBlock = engine::kFetchBlockBytes;
    GpuPool gpu(1 * kBlock);
    engine::RamBackend host(1 * kBlock, engine::RamBackend::Pinning::Disabled);
    engine::BlockManager manager({1, 1, kBlock, gpu.data}, host);
    engine::PrefixCache cache(manager, {.max_entries = 0});

    engine::Sequence seq;
    seq.id = 1;
    const std::vector<engine::TokenId> prefix{5, 6};
    CHECK(cache.find_or_alloc(seq, 0, 0, prefix) != nullptr);
    CHECK(cache.size() == 0);
    CHECK(manager.live_blocks() == 1);
    manager.free_seq(1);
    CHECK(manager.live_blocks() == 0);
}

}  // namespace

int main() {
    test_sharing();
    test_zero_capacity_cache();
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "all prefix cache checks passed\n";
    return 0;
}
