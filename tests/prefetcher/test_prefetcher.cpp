#include <cstdint>
#include <cstring>
#include <iostream>
#include <new>

#include "kv/block_manager.h"
#include "kv/ram_backend.h"
#include "prefetcher/prefetcher.h"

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

engine::IndexerSelection selection(engine::LayerId layer,
                                   std::vector<engine::IndexerBlockId> blocks) {
    engine::IndexerSelection result;
    result.layer = layer;
    result.block_ids = std::move(blocks);
    return result;
}

void test_promotes_host_blocks() {
    constexpr std::uint64_t kBlock = engine::kFetchBlockBytes;
    GpuPool gpu(1 * kBlock);
    engine::RamBackend host(4 * kBlock, engine::RamBackend::Pinning::Disabled);
    engine::BlockManager manager({1, 4, kBlock, gpu.data}, host);
    engine::Prefetcher prefetcher(manager, {.max_pending = 4});

    CHECK(manager.alloc_block(1, 0, 0) != nullptr);
    CHECK(manager.alloc_block(1, 0, 1) != nullptr);  // evicts block 0 to host
    CHECK(manager.find(1, 0, 0)->tier == engine::BlockTier::Host);
    CHECK(manager.find(1, 0, 1)->tier == engine::BlockTier::Gpu);

    const auto mixed = selection(0, {0, engine::kIndexerBlocksPerPhysicalBlock});
    prefetcher.on_early_indexer(1, mixed);
    CHECK(prefetcher.pending() == 1);  // block 0 queued, block 1 already resident
    CHECK(prefetcher.stats().resident == 1);
    CHECK(prefetcher.flush() == 1);
    CHECK(manager.find(1, 0, 0)->tier == engine::BlockTier::Gpu);
    CHECK(prefetcher.pending() == 0);

    // Deduplication within one wave.
    prefetcher.on_early_indexer(1, mixed);
    prefetcher.on_early_indexer(1, mixed);
    CHECK(prefetcher.pending() == 1);
    prefetcher.clear();
    CHECK(prefetcher.pending() == 0);
}

void test_cap_and_unknown_blocks() {
    constexpr std::uint64_t kBlock = engine::kFetchBlockBytes;
    GpuPool gpu(1 * kBlock);
    engine::RamBackend host(4 * kBlock, engine::RamBackend::Pinning::Disabled);
    engine::BlockManager manager({1, 4, kBlock, gpu.data}, host);
    engine::Prefetcher prefetcher(manager, {.max_pending = 1});

    CHECK(manager.alloc_block(1, 0, 0) != nullptr);
    CHECK(manager.alloc_block(1, 0, 1) != nullptr);
    CHECK(manager.alloc_block(1, 0, 2) != nullptr);
    CHECK(manager.find(1, 0, 0)->tier == engine::BlockTier::Host);
    CHECK(manager.find(1, 0, 1)->tier == engine::BlockTier::Host);
    CHECK(manager.find(1, 0, 2)->tier == engine::BlockTier::Gpu);

    prefetcher.on_early_indexer(1, selection(0, {0}));
    CHECK(prefetcher.pending() == 1);
    prefetcher.on_early_indexer(1, selection(0, {engine::kIndexerBlocksPerPhysicalBlock}));
    CHECK(prefetcher.pending() == 1);  // second host block over the cap
    CHECK(prefetcher.stats().dropped >= 1);

    // A selection for a logical block with no table entry is dropped.
    const std::uint64_t before = prefetcher.stats().dropped;
    prefetcher.on_early_indexer(1, selection(0, {3 * engine::kIndexerBlocksPerPhysicalBlock}));
    CHECK(prefetcher.stats().dropped == before + 1);
}

void test_step_boundary_and_warm_tail() {
    constexpr std::uint64_t kBlock = engine::kFetchBlockBytes;
    GpuPool gpu(2 * kBlock);
    engine::RamBackend host(4 * kBlock, engine::RamBackend::Pinning::Disabled);
    engine::BlockManager manager({2, 4, kBlock, gpu.data}, host);
    engine::Prefetcher prefetcher(manager, {.max_pending = 8});

    CHECK(manager.alloc_block(1, 0, 0) != nullptr);
    CHECK(manager.alloc_block(1, 1, 0) != nullptr);
    CHECK(manager.alloc_block(1, 0, 1) != nullptr);  // evicts layer 0, block 0
    CHECK(manager.find(1, 0, 0)->tier == engine::BlockTier::Host);

    const std::vector<engine::IndexerSelection> selections{selection(0, {0}),
                                                           selection(1, {0})};
    prefetcher.on_step_boundary(7, 1, selections);
    CHECK(prefetcher.last_step() == 7);
    CHECK(prefetcher.pending() == 1);  // layer 0 block queued; layer 1 resident
    prefetcher.clear();

    prefetcher.warm_prefill_tail(1, selections);
    CHECK(prefetcher.pending() == 1);
    prefetcher.flush();
    CHECK(manager.find(1, 0, 0)->tier == engine::BlockTier::Gpu);
}

}  // namespace

int main() {
    test_promotes_host_blocks();
    test_cap_and_unknown_blocks();
    test_step_boundary_and_warm_tail();
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "all prefetcher checks passed\n";
    return 0;
}
