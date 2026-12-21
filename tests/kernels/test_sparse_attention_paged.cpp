#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "kernels/kv_quant.h"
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
constexpr std::uint32_t kHeadDim = 32;
constexpr std::uint32_t kQHeads = 1;
constexpr std::uint32_t kIndexerDim = 32;

struct Fixture {
    engine::KvRowLayout rows;
    std::uint32_t seq_len;
    std::uint64_t block_bytes;
    std::vector<std::uint8_t> pool;
    std::vector<float> k;
    std::vector<float> v;
    std::vector<engine::BlockTableEntry> table;

    Fixture(engine::KvDtype dtype, std::uint32_t tokens)
        : rows{dtype, kKvHeads * kHeadDim, kIndexerDim},
          seq_len(tokens),
          block_bytes(rows.physical_block_bytes()) {
        rows.validate();
        const std::uint64_t blocks =
            (tokens + engine::kPhysicalBlockTokens - 1) / engine::kPhysicalBlockTokens;
        pool.assign(blocks * block_bytes, 0);
        k.assign(static_cast<std::size_t>(tokens) * kKvHeads * kHeadDim, 0.0f);
        v.assign(k.size(), 0.0f);
        std::vector<float> row_k(rows.kv_dim);
        std::vector<float> row_v(rows.kv_dim);
        std::vector<float> row_i(rows.indexer_dim);
        for (std::uint32_t token = 0; token < tokens; ++token) {
            const std::uint64_t logical = token / engine::kPhysicalBlockTokens;
            const std::uint64_t within = token % engine::kPhysicalBlockTokens;
            std::uint8_t* row = pool.data() + logical * block_bytes + within * rows.row_bytes();
            for (std::uint32_t d = 0; d < kHeadDim; ++d) {
                row_k[d] = 0.01f * static_cast<float>(token + 1) * static_cast<float>(d + 1);
                row_v[d] = 0.02f * static_cast<float>(token + 1) - static_cast<float>(d);
            }
            for (std::uint32_t d = 0; d < kIndexerDim; ++d)
                row_i[d] = 0.5f * static_cast<float>(token % 7) + static_cast<float>(d);
            engine::kv_store_row(row, rows, row_k.data(), row_v.data(), row_i.data());
            for (std::uint32_t d = 0; d < kKvHeads * kHeadDim; ++d) {
                k[static_cast<std::size_t>(token) * kKvHeads * kHeadDim + d] =
                    engine::kv_row_element(row, rows, d);
                v[static_cast<std::size_t>(token) * kKvHeads * kHeadDim + d] =
                    engine::kv_row_element(row, rows, rows.kv_dim + d);
            }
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
    for (const engine::KvDtype dtype : {engine::KvDtype::Q8_0, engine::KvDtype::Q4_0}) {
        Fixture fixture(dtype, 70);
        const std::vector<float> q{1.0f, 0.5f};
        const auto selection = selection_for(fixture.seq_len);

        const std::vector<float> paged = engine::paged_sparse_attn_reference(
            q.data(), fixture.table, selection, fixture.pool.data(), nullptr,
            fixture.block_bytes, fixture.seq_len, kQHeads, kKvHeads, kHeadDim,
            fixture.rows);
        const std::vector<float> contiguous = engine::sparse_attn_contiguous_reference(
            q.data(), fixture.k.data(), fixture.v.data(), selection, fixture.seq_len,
            kQHeads, kKvHeads, kHeadDim);
        CHECK(paged.size() == contiguous.size());
        CHECK(paged == contiguous);
    }
}

void test_host_tier_reads_the_same_bytes() {
    for (const engine::KvDtype dtype : {engine::KvDtype::Q8_0, engine::KvDtype::Q4_0}) {
        Fixture fixture(dtype, 10);
        std::vector<std::uint8_t> host_pool = fixture.pool;
        const std::vector<float> q{0.25f, 1.0f};
        const auto selection = selection_for(fixture.seq_len);

        const std::vector<float> from_gpu = engine::paged_sparse_attn_reference(
            q.data(), fixture.table, selection, fixture.pool.data(), nullptr,
            fixture.block_bytes, fixture.seq_len, kQHeads, kKvHeads, kHeadDim,
            fixture.rows);

        fixture.table[0].tier = engine::BlockTier::Host;
        const std::vector<float> from_host = engine::paged_sparse_attn_reference(
            q.data(), fixture.table, selection, fixture.pool.data(), host_pool.data(),
            fixture.block_bytes, fixture.seq_len, kQHeads, kKvHeads, kHeadDim,
            fixture.rows);
        CHECK(from_gpu == from_host);
    }
}

void test_errors() {
    Fixture fixture(engine::KvDtype::Q8_0, 10);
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
                                                kQHeads, kKvHeads, kHeadDim, fixture.rows);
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
                                                kQHeads, kKvHeads, kHeadDim, fixture.rows);
        } catch (const std::out_of_range&) {
            threw = true;
        }
        CHECK(threw);
    }
    {  // Block smaller than one token row.
        bool threw = false;
        try {
            engine::paged_sparse_attn_reference(q.data(), fixture.table, selection,
                                                fixture.pool.data(), nullptr, 16,
                                                fixture.seq_len, kQHeads, kKvHeads,
                                                kHeadDim, fixture.rows);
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
                                                kQHeads, kKvHeads, kHeadDim, fixture.rows);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        CHECK(threw);
    }
    {  // Row width not matching the kv geometry.
        engine::KvRowLayout wide = fixture.rows;
        wide.kv_dim += engine::kKvBlockElements;
        bool threw = false;
        try {
            engine::paged_sparse_attn_reference(q.data(), fixture.table, selection,
                                                fixture.pool.data(), nullptr,
                                                fixture.block_bytes, fixture.seq_len,
                                                kQHeads, kKvHeads, kHeadDim, wide);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        CHECK(threw);
    }
}

}  // namespace

int main() {
    test_matches_contiguous();
    test_host_tier_reads_the_same_bytes();
    test_errors();
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "all paged sparse attention checks passed\n";
    return 0;
}
