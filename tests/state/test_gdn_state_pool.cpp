#include <cstdint>
#include <cstring>
#include <iostream>
#include <new>
#include <stdexcept>
#include <vector>

#include "state/gdn_state_pool.h"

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

engine::ModelDesc four_gdn_layers() {
    engine::ModelDesc desc;
    desc.n_layers = 8;
    desc.gdn_layers = {0, 1, 2, 4, 5, 6};
    desc.qsa_layers = {3, 7};
    desc.kv_heads = 2;
    desc.head_dim = 256;
    desc.hidden_dim = 2560;
    return desc;
}

engine::GdnModelDims small_dims() {
    engine::GdnModelDims dims;
    dims.num_heads = 8;
    dims.head_dim_k = 64;
    dims.head_dim_v = 64;
    dims.conv_channels = 128;
    dims.conv_kernel_taps = 4;
    dims.alignment_bytes = 256;
    return dims;
}

void test_compute_layout() {
    const engine::GdnStateLayout layout =
        engine::compute_layout(four_gdn_layers(), small_dims());
    CHECK(layout.layers.size() == 6);
    CHECK(layout.find_layer(3) == nullptr);
    const engine::GdnLayerLayout* layer = layout.find_layer(0);
    CHECK(layer != nullptr);
    if (layer != nullptr) {
        CHECK(layer->num_heads == 8);
        CHECK(layer->recurrent_state_bytes == 8ULL * 64 * 64 * 4);
        CHECK(layer->conv_state_bytes == 128ULL * 3 * 4);
        CHECK(layer->padded_bytes() == 131072 + 1536);
        CHECK(layer->filled());
    }
    CHECK(layout.state_bytes_per_seq() == 6ULL * (131072 + 1536));
    CHECK(layout.offset_of(0) == 0);
    CHECK(layout.offset_of(1) == 131072 + 1536);
    CHECK(!layout.offset_of(3).has_value());

    const engine::GdnStateLayout derived = engine::compute_layout(four_gdn_layers());
    CHECK(!derived.empty());
    CHECK(derived.find_layer(4) != nullptr);
    CHECK(derived.state_bytes_per_seq() > 0);

    const engine::ModelDesc no_gdn;
    CHECK(engine::compute_layout(no_gdn, small_dims()).empty());
}

void test_pool_lifecycle() {
    const engine::GdnStateLayout layout =
        engine::compute_layout(four_gdn_layers(), small_dims());
    const std::uint64_t stride = layout.state_bytes_per_seq();
    constexpr std::size_t kCapacity = 3;
    struct AlignedArena {
        explicit AlignedArena(std::size_t bytes)
            : bytes(bytes),
              data(static_cast<std::uint8_t*>(::operator new(bytes, std::align_val_t(256)))) {}
        ~AlignedArena() { ::operator delete(data, std::align_val_t(256)); }
        std::size_t bytes;
        std::uint8_t* data;
    };
    AlignedArena arena(kCapacity * stride + 256);
    auto* base = arena.data;

    engine::GdnStatePool pool(base, arena.bytes, kCapacity, layout);
    CHECK(pool.capacity() == kCapacity);
    CHECK(pool.in_use() == 0);
    CHECK(pool.state_bytes_per_seq() == stride);

    const engine::GdnStateHandle first = pool.alloc(10);
    const engine::GdnStateHandle second = pool.alloc(20);
    const engine::GdnStateHandle third = pool.alloc(30);
    CHECK(first.valid());
    CHECK(second.valid());
    CHECK(third.valid());
    CHECK(pool.in_use() == 3);
    CHECK(pool.alloc(40) == engine::GdnStateHandle::invalid());  // exhausted
    CHECK(pool.alloc(10) == engine::GdnStateHandle::invalid());  // duplicate seq
    CHECK(pool.owner(first) == 10);
    CHECK(pool.state_ptr(first) != nullptr);
    CHECK(reinterpret_cast<std::uintptr_t>(pool.state_ptr(first)) % 256 == 0);

    for (std::uint64_t i = 0; i < stride; ++i) pool.state_ptr(first)[i] = static_cast<std::uint8_t>(i);
    const auto snapshot = pool.snapshot_to_host(first);
    CHECK(snapshot.seq == 10);
    CHECK(snapshot.bytes.size() == stride);
    std::memset(pool.state_ptr(first), 0, stride);
    CHECK(pool.restore(first, snapshot));
    CHECK(std::memcmp(pool.state_ptr(first), snapshot.bytes.data(), stride) == 0);

    CHECK(!pool.restore(first, engine::GdnStatePool::HostSnapshot{}));
    CHECK(pool.free(first));
    CHECK(!pool.free(first));  // stale handle
    CHECK(pool.state_ptr(first) == nullptr);
    CHECK(pool.in_use() == 2);

    const engine::GdnStateHandle fourth = pool.alloc(40);  // reuses the slot
    CHECK(fourth.valid());
    CHECK(fourth != first);  // generation advanced
    CHECK(pool.state_ptr(first) == nullptr);
    CHECK(pool.state_ptr(fourth) != nullptr);
    CHECK(pool.owner(fourth) == 40);
}

struct CopyCounters {
    int to_host = 0;
    int from_host = 0;
};

void counted_to_host(void* dst, const void* src, std::size_t bytes, void* user) {
    ++static_cast<CopyCounters*>(user)->to_host;
    std::memcpy(dst, src, bytes);
}

void counted_from_host(void* dst, const void* src, std::size_t bytes, void* user) {
    ++static_cast<CopyCounters*>(user)->from_host;
    std::memcpy(dst, src, bytes);
}

void test_copy_ops() {
    const engine::GdnStateLayout layout =
        engine::compute_layout(four_gdn_layers(), small_dims());
    const std::uint64_t stride = layout.state_bytes_per_seq();
    std::vector<std::uint8_t> arena(stride);
    CopyCounters counters;
    engine::GdnStateCopyOps ops;
    ops.to_host = counted_to_host;
    ops.from_host = counted_from_host;
    ops.user = &counters;

    engine::GdnStatePool pool(arena.data(), arena.size(), 1, layout, ops);
    const auto handle = pool.alloc(1);
    CHECK(handle.valid());
    const auto snapshot = pool.snapshot_to_host(handle);
    CHECK(counters.to_host == 1);
    const int copies_before_restore = counters.from_host;
    CHECK(pool.restore(handle, snapshot));
    CHECK(counters.from_host == copies_before_restore + 1);
}

void test_reuse_lifecycle() {
    // A long-lived pool must serve many sequential sequences: every handle
    // returned to the pool makes its slot available again, so a capacity-2
    // pool runs 100 generations without exhausting.
    const engine::GdnStateLayout layout =
        engine::compute_layout(four_gdn_layers(), small_dims());
    const std::uint64_t stride = layout.state_bytes_per_seq();
    constexpr std::size_t kCapacity = 2;
    std::vector<std::uint8_t> arena(kCapacity * stride, 0);
    engine::GdnStatePool pool(arena.data(), arena.size(), kCapacity, layout);

    std::vector<engine::GdnStateHandle> live;
    for (int seq = 0; seq < 100; ++seq) {
        if (live.size() == kCapacity) {
            CHECK(pool.free(live.front()));
            CHECK(pool.state_ptr(live.front()) == nullptr);
            live.erase(live.begin());
        }
        const engine::GdnStateHandle handle = pool.alloc(static_cast<engine::SeqId>(seq + 1));
        CHECK(handle.valid());
        CHECK(pool.state_ptr(handle) != nullptr);
        live.push_back(handle);
    }
    for (const engine::GdnStateHandle handle : live) CHECK(pool.free(handle));
    CHECK(pool.in_use() == 0);
}

void test_invalid_construction() {
    const engine::GdnStateLayout layout =
        engine::compute_layout(four_gdn_layers(), small_dims());
    std::vector<std::uint8_t> arena(layout.state_bytes_per_seq());
    bool threw = false;
    try {
        engine::GdnStatePool pool(nullptr, arena.size(), 1, layout);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);

    threw = false;
    try {
        engine::GdnStatePool pool(arena.data(), arena.size(), 2, layout);  // too small
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);

    threw = false;
    try {
        engine::GdnStatePool pool(arena.data(), arena.size(), 0, layout);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);

    threw = false;
    try {
        engine::GdnStatePool pool(arena.data(), arena.size(), 1, engine::GdnStateLayout{});
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);
}

}  // namespace

int main() {
    test_compute_layout();
    test_pool_lifecycle();
    test_copy_ops();
    test_reuse_lifecycle();
    test_invalid_construction();
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "all gdn state pool checks passed\n";
    return 0;
}
