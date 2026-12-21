#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "kernels/sparse_attention.h"
#include "kernels/sparse_attention_paged.h"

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

constexpr std::uint32_t kKvHeads = 1;
constexpr std::uint32_t kHeadDim = 2;
constexpr std::uint32_t kQHeads = 1;

struct Fixture {
    std::uint32_t seq_len;
    std::uint64_t row_floats;
    std::uint64_t block_floats;
    std::uint64_t block_bytes;
    std::vector<float> pool;
    std::vector<float> k;
    std::vector<float> v;
    std::vector<engine::BlockTableEntry> table;

    explicit Fixture(std::uint32_t tokens, std::uint64_t trailing_floats = 0)
        : seq_len(tokens),
          row_floats(2 * kKvHeads * kHeadDim + trailing_floats),
          block_floats(engine::kPhysicalBlockTokens * row_floats),
          block_bytes(block_floats * sizeof(float)) {
        const std::uint64_t blocks =
            (tokens + engine::kPhysicalBlockTokens - 1) / engine::kPhysicalBlockTokens;
        pool.assign(block_floats * blocks, 0.0f);
        k.assign(static_cast<std::size_t>(tokens) * kKvHeads * kHeadDim, 0.0f);
        v.assign(k.size(), 0.0f);
        for (std::uint32_t token = 0; token < tokens; ++token) {
            const std::uint64_t logical = token / engine::kPhysicalBlockTokens;
            const std::uint64_t within = token % engine::kPhysicalBlockTokens;
            float* row = pool.data() + logical * block_floats + within * row_floats;
            for (std::uint32_t d = 0; d < kHeadDim; ++d) {
                const float key = 0.01f * static_cast<float>(token + 1) * static_cast<float>(d + 1);
                const float value = 0.02f * static_cast<float>(token + 1) - static_cast<float>(d);
                row[d] = key;
                row[kKvHeads * kHeadDim + d] = value;
                k[token * kKvHeads * kHeadDim + d] = key;
                v[token * kKvHeads * kHeadDim + d] = value;
            }
            for (std::uint64_t t = 2 * kKvHeads * kHeadDim; t < row_floats; ++t)
                row[t] = 1000.0f + static_cast<float>(t);
        }
        for (std::uint64_t block = 0; block < blocks; ++block) {
            engine::BlockTableEntry entry;
            entry.logical_block = static_cast<engine::LogicalBlockId>(block);
            entry.physical_slot = block;
            entry.tier = engine::BlockTier::Gpu;
            entry.refcount = 1;
            table.push_back(entry);
        }
    }
};

engine::IndexerSelection selection_for(std::uint32_t seq_len) {
    engine::IndexerSelection selection;
    selection.layer = 0;
    selection.partial_block = engine::indexer_block_for_token(seq_len - 1);
    if (selection.partial_block > 0) selection.block_ids = {0};
    if (selection.partial_block > 5) selection.block_ids.push_back(5);
    if (selection.partial_block > 16) selection.block_ids.push_back(16);
    return selection;
}

void test_matches_contiguous() {
    Fixture fixture(70);
    const std::vector<float> q{1.0f, 0.5f};
    const auto selection = selection_for(fixture.seq_len);

    const std::vector<float> paged = engine::paged_sparse_attn_reference(
        q.data(), fixture.table, selection, fixture.pool.data(), fixture.pool.data(),
        fixture.block_bytes, fixture.seq_len, kQHeads, kKvHeads, kHeadDim, fixture.row_floats);
    const std::vector<float> contiguous = engine::sparse_attn_contiguous_reference(
        q.data(), fixture.k.data(), fixture.v.data(), selection, fixture.seq_len,
        kQHeads, kKvHeads, kHeadDim);
    CHECK(paged.size() == contiguous.size());
    CHECK(paged == contiguous);
}

void test_wide_rows_keep_kv_in_place() {
    Fixture fixture(70, 5);
    const std::vector<float> q{1.0f, 0.5f};
    const auto selection = selection_for(fixture.seq_len);

    const std::vector<float> paged = engine::paged_sparse_attn_reference(
        q.data(), fixture.table, selection, fixture.pool.data(), nullptr,
        fixture.block_bytes, fixture.seq_len, kQHeads, kKvHeads, kHeadDim,
        fixture.row_floats);
    const std::vector<float> contiguous = engine::sparse_attn_contiguous_reference(
        q.data(), fixture.k.data(), fixture.v.data(), selection, fixture.seq_len,
        kQHeads, kKvHeads, kHeadDim);
    CHECK(paged == contiguous);
}

void test_host_tier_reads_the_same_bytes() {
    Fixture fixture(10);
    std::vector<float> host_pool = fixture.pool;
    const std::vector<float> q{0.25f, 1.0f};
    const auto selection = selection_for(fixture.seq_len);

    const std::vector<float> from_gpu = engine::paged_sparse_attn_reference(
        q.data(), fixture.table, selection, fixture.pool.data(), nullptr,
        fixture.block_bytes, fixture.seq_len, kQHeads, kKvHeads, kHeadDim, fixture.row_floats);

    fixture.table[0].tier = engine::BlockTier::Host;
    const std::vector<float> from_host = engine::paged_sparse_attn_reference(
        q.data(), fixture.table, selection, fixture.pool.data(), host_pool.data(),
        fixture.block_bytes, fixture.seq_len, kQHeads, kKvHeads, kHeadDim, fixture.row_floats);
    CHECK(from_gpu == from_host);
}

void test_errors() {
    Fixture fixture(10);
    const std::vector<float> q{1.0f, 0.0f};
    const auto selection = selection_for(fixture.seq_len);

    {  // Unallocated entry.
        auto table = fixture.table;
        table[0].physical_slot = engine::kInvalidPhysicalSlot;
        table[0].tier = engine::BlockTier::None;
        bool threw = false;
        try {
            engine::paged_sparse_attn_reference(q.data(), table, selection,
                                                fixture.pool.data(), nullptr,
                                                fixture.block_bytes, fixture.seq_len,
                                                kQHeads, kKvHeads, kHeadDim, fixture.row_floats);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        CHECK(threw);
    }
    {  // Table too short.
        const std::vector<engine::BlockTableEntry> empty;
        bool threw = false;
        try {
            engine::paged_sparse_attn_reference(q.data(), empty, selection,
                                                fixture.pool.data(), nullptr,
                                                fixture.block_bytes, fixture.seq_len,
                                                kQHeads, kKvHeads, kHeadDim, fixture.row_floats);
        } catch (const std::out_of_range&) {
            threw = true;
        }
        CHECK(threw);
    }
    {  // Misaligned block size.
        bool threw = false;
        try {
            engine::paged_sparse_attn_reference(q.data(), fixture.table, selection,
                                                fixture.pool.data(), nullptr, 3,
                                                fixture.seq_len, kQHeads, kKvHeads,
                                                kHeadDim, fixture.row_floats);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        CHECK(threw);
    }
    {  // Too small for one token row.
        bool threw = false;
        try {
            engine::paged_sparse_attn_reference(q.data(), fixture.table, selection,
                                                fixture.pool.data(), nullptr, 16,
                                                fixture.seq_len, kQHeads, kKvHeads,
                                                kHeadDim, fixture.row_floats);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        CHECK(threw);
    }
    {  // GPU tier without a GPU pool.
        bool threw = false;
        try {
            engine::paged_sparse_attn_reference(q.data(), fixture.table, selection,
                                                nullptr, fixture.pool.data(),
                                                fixture.block_bytes, fixture.seq_len,
                                                kQHeads, kKvHeads, kHeadDim, fixture.row_floats);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        CHECK(threw);
    }
}

}  // namespace

int main() {
    test_matches_contiguous();
    test_wide_rows_keep_kv_in_place();
    test_host_tier_reads_the_same_bytes();
    test_errors();
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "all paged sparse attention checks passed\n";
    return 0;
}
