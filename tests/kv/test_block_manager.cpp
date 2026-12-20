#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <new>
#include <stdexcept>
#include <vector>

#include "kv/block_manager.h"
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

void fill(std::uint8_t* block, std::size_t bytes, std::uint32_t seed) {
    for (std::size_t i = 0; i < bytes; ++i) block[i] = static_cast<std::uint8_t>(seed + i);
}

bool matches(const std::uint8_t* block, std::size_t bytes, std::uint32_t seed) {
    for (std::size_t i = 0; i < bytes; ++i) {
        if (block[i] != static_cast<std::uint8_t>(seed + i)) return false;
    }
    return true;
}

engine::IndexerSelection selection_for(engine::LayerId layer, std::uint32_t indexer_block) {
    engine::IndexerSelection selection;
    selection.layer = layer;
    selection.block_ids = {indexer_block};
    return selection;
}

void test_alloc_evict_promote() {
    constexpr std::uint64_t kBlock = engine::kFetchBlockBytes;
    GpuPool gpu(2 * kBlock);
    engine::RamBackend host(4 * kBlock, engine::RamBackend::Pinning::Disabled);
    engine::BlockManager manager({2, 4, kBlock, gpu.data}, host);
    CHECK(manager.gpu_capacity() == 2);
    CHECK(manager.host_capacity() == 4);

    auto* a = manager.alloc_block(1, 0, 0);
    CHECK(a != nullptr);
    const engine::PhysicalSlot a_gpu = a->physical_slot;
    CHECK(a->tier == engine::BlockTier::Gpu);
    auto* b = manager.alloc_block(1, 0, 1);
    CHECK(b != nullptr);
    CHECK(b->tier == engine::BlockTier::Gpu);
    CHECK(manager.gpu_used() == 2);
    CHECK(manager.host_used() == 0);
    CHECK(manager.live_blocks() == 2);

    fill(gpu.data + a_gpu * kBlock, kBlock, 0x10);
    auto* c = manager.alloc_block(1, 0, 2);  // GPU full: evicts the LRU block (a)
    CHECK(c != nullptr);
    CHECK(manager.gpu_used() == 2);
    CHECK(manager.host_used() == 1);

    const auto* a_hosted = manager.find(1, 0, 0);
    CHECK(a_hosted != nullptr);
    if (a_hosted != nullptr) {
        CHECK(a_hosted->tier == engine::BlockTier::Host);
        CHECK(matches(host.host_block(a_hosted->physical_slot), kBlock, 0x10));
    }

    CHECK(manager.promote(1, 0, 0));  // evicts b, restores a's bytes
    const auto* a_promoted = manager.find(1, 0, 0);
    CHECK(a_promoted != nullptr);
    if (a_promoted != nullptr) {
        CHECK(a_promoted->tier == engine::BlockTier::Gpu);
        CHECK(matches(gpu.data + a_promoted->physical_slot * kBlock, kBlock, 0x10));
    }
    const auto* b_hosted = manager.find(1, 0, 1);
    CHECK(b_hosted != nullptr && b_hosted->tier == engine::BlockTier::Host);
    CHECK(manager.host_used() == 1);

    // Promote is a no-op for an already resident block.
    CHECK(manager.promote(1, 0, 0));
    // Re-allocating an existing entry must not consume another physical block.
    CHECK(manager.alloc_block(1, 0, 0) != nullptr);
    CHECK(manager.gpu_used() == 2);
    CHECK(manager.live_blocks() == 3);
}

void test_pinning_blocks_eviction() {
    constexpr std::uint64_t kBlock = engine::kFetchBlockBytes;
    GpuPool gpu(1 * kBlock);
    engine::RamBackend host(2 * kBlock, engine::RamBackend::Pinning::Disabled);
    engine::BlockManager manager({1, 2, kBlock, gpu.data}, host);

    CHECK(manager.alloc_block(7, 0, 0) != nullptr);
    CHECK(manager.pin_working_set(7, selection_for(0, 0)));
    CHECK(!manager.evict_lru_to_host());  // the only GPU block is pinned

    auto* b = manager.alloc_block(7, 0, 1);  // no GPU room: lands in host
    CHECK(b != nullptr);
    if (b != nullptr) CHECK(b->tier == engine::BlockTier::Host);
    CHECK(!manager.pin_working_set(7, selection_for(0, engine::kIndexerBlocksPerPhysicalBlock)));  // cannot promote past the pin

    manager.unpin_all(7);
    CHECK(manager.evict_lru_to_host());
    CHECK(manager.pin_working_set(7, selection_for(0, engine::kIndexerBlocksPerPhysicalBlock)));
    const auto* promoted = manager.find(7, 0, 1);
    CHECK(promoted != nullptr && promoted->tier == engine::BlockTier::Gpu);
}

void test_free_seq() {
    constexpr std::uint64_t kBlock = engine::kFetchBlockBytes;
    GpuPool gpu(2 * kBlock);
    engine::RamBackend host(2 * kBlock, engine::RamBackend::Pinning::Disabled);
    engine::BlockManager manager({2, 2, kBlock, gpu.data}, host);

    CHECK(manager.alloc_block(1, 0, 0) != nullptr);
    CHECK(manager.alloc_block(2, 0, 0) != nullptr);
    CHECK(manager.gpu_used() == 2);
    CHECK(manager.live_blocks() == 2);

    manager.free_seq(1);
    CHECK(manager.gpu_used() == 1);
    CHECK(manager.block_table(1, 0).empty());
    CHECK(manager.live_blocks() == 1);

    manager.free_seq(2);
    CHECK(manager.gpu_used() == 0);
    CHECK(manager.host_used() == 0);
    CHECK(manager.live_blocks() == 0);
    manager.free_seq(2);  // idempotent
}

void test_exhaustion() {
    constexpr std::uint64_t kBlock = engine::kFetchBlockBytes;
    GpuPool gpu(1 * kBlock);
    engine::RamBackend host(1 * kBlock, engine::RamBackend::Pinning::Disabled);
    engine::BlockManager manager({1, 1, kBlock, gpu.data}, host);

    CHECK(manager.alloc_block(1, 0, 0) != nullptr);
    CHECK(manager.alloc_block(1, 0, 1) != nullptr);
    CHECK(manager.alloc_block(1, 0, 2) == nullptr);
    CHECK(manager.alloc_block(engine::kInvalidSeqId, 0, 0) == nullptr);
    CHECK(manager.find(1, 0, 2) == nullptr);
    CHECK(manager.block_table(9, 0).empty());
}

void test_multi_transport_block() {
    constexpr std::uint64_t kBlock = 2 * engine::kFetchBlockBytes;
    GpuPool gpu(1 * kBlock);
    engine::RamBackend host(2 * kBlock, engine::RamBackend::Pinning::Disabled);
    engine::BlockManager manager({1, 2, kBlock, gpu.data}, host);

    auto* a = manager.alloc_block(1, 0, 0);
    CHECK(a != nullptr);
    const engine::PhysicalSlot gpu_slot = a->physical_slot;
    fill(gpu.data + gpu_slot * kBlock, kBlock, 0x40);

    CHECK(manager.evict_lru_to_host());
    const auto* hosted = manager.find(1, 0, 0);
    CHECK(hosted != nullptr);
    if (hosted != nullptr) {
        const engine::PhysicalSlot base = hosted->physical_slot * 2;
        CHECK(matches(host.host_block(base), engine::kFetchBlockBytes, 0x40));
        CHECK(matches(host.host_block(base + 1), engine::kFetchBlockBytes,
                      0x40 + engine::kFetchBlockBytes));
        CHECK(manager.promote(1, 0, 0));
        const auto* promoted = manager.find(1, 0, 0);
        CHECK(matches(gpu.data + promoted->physical_slot * kBlock, kBlock, 0x40));
    }
}

void test_dirty_flags_and_sync() {
    constexpr std::uint64_t kBlock = engine::kFetchBlockBytes;
    GpuPool gpu(1 * kBlock);
    engine::RamBackend host(2 * kBlock, engine::RamBackend::Pinning::Disabled);
    engine::BlockManager manager({1, 2, kBlock, gpu.data}, host);

    CHECK(manager.alloc_block(5, 3, 0) != nullptr);
    CHECK(manager.find(5, 3, 0)->dirty);
    CHECK(manager.evict_lru_to_host());
    CHECK(!manager.find(5, 3, 0)->dirty);
    CHECK(manager.promote(5, 3, 0));
    manager.mark_dirty(5, 3, 0);
    CHECK(manager.find(5, 3, 0)->dirty);

    engine::Sequence seq;
    seq.id = 5;
    manager.sync_to_sequence(seq);
    CHECK(seq.block_table.size() == 1);
    if (!seq.block_table.empty()) {
        CHECK(seq.block_table[0].layer == 3);
        CHECK(seq.block_table[0].entries.size() == 1);
        CHECK(seq.block_table[0].entries[0].allocated());
    }
}

void test_construction_errors() {
    constexpr std::uint64_t kBlock = engine::kFetchBlockBytes;
    GpuPool gpu(2 * kBlock);
    engine::RamBackend host(2 * kBlock, engine::RamBackend::Pinning::Disabled);

    bool threw = false;
    try {
        engine::BlockManager manager({0, 2, kBlock, gpu.data}, host);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);

    threw = false;
    try {
        engine::BlockManager manager({1, 1, kBlock, nullptr}, host);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);

    threw = false;
    try {
        engine::BlockManager manager({1, 1, 100, gpu.data}, host);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);
}

}  // namespace

int main() {
    test_alloc_evict_promote();
    test_pinning_blocks_eviction();
    test_free_seq();
    test_exhaustion();
    test_multi_transport_block();
    test_dirty_flags_and_sync();
    test_construction_errors();
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "all block manager checks passed\n";
    return 0;
}
