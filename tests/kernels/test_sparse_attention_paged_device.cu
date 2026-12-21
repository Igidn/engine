// Device paged sparse attention vs its host reference: build a KV pool with a
// block table, run paged_sparse_attn on the device and
// paged_sparse_attn_reference on the host, and require the outputs to agree.
// Covers the token-split geometries (few tokens, one group, many groups) and
// q_heads > kv_heads. Requires a CUDA device (CTest label "gpu").

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <vector>

#include "core/block_table.h"
#include "kernels/kv_quant.h"
#include "kernels/sparse_attention.h"
#include "kernels/sparse_attention_paged.h"
#include "kv/kv_row.h"

namespace {

int failures = 0;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__,       \
                         #cond);                                               \
            ++failures;                                                        \
        }                                                                      \
    } while (0)

#define CUDA_CHECK(expr)                                                     \
    do {                                                                     \
        const cudaError_t error = (expr);                                     \
        if (error != cudaSuccess) {                                           \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n",                  \
                         cudaGetErrorString(error), __FILE__, __LINE__);      \
            return;                                                          \
        }                                                                    \
    } while (0)

struct Geometry {
    std::uint32_t tokens;
    std::uint32_t q_heads;
    std::uint32_t kv_heads;
    std::uint32_t head_dim;
};

struct Fixture {
    engine::KvRowLayout rows;
    std::uint32_t seq_len;
    std::uint64_t block_bytes;
    std::vector<std::uint8_t> pool;
    std::vector<engine::BlockTableEntry> table;

    Fixture(engine::KvDtype dtype, const Geometry& geometry)
        : rows{dtype, geometry.kv_heads * geometry.head_dim, 32},
          seq_len(geometry.tokens),
          block_bytes(rows.physical_block_bytes()) {
        rows.validate();
        const std::uint64_t blocks =
            (seq_len + engine::kPhysicalBlockTokens - 1) / engine::kPhysicalBlockTokens;
        pool.assign(blocks * block_bytes, 0);
        std::vector<float> row_k(rows.kv_dim);
        std::vector<float> row_v(rows.kv_dim);
        std::vector<float> row_i(rows.indexer_dim);
        for (std::uint32_t token = 0; token < seq_len; ++token) {
            const std::uint64_t logical = token / engine::kPhysicalBlockTokens;
            const std::uint64_t within = token % engine::kPhysicalBlockTokens;
            std::uint8_t* row =
                pool.data() + logical * block_bytes + within * rows.row_bytes();
            for (std::uint32_t d = 0; d < rows.kv_dim; ++d) {
                row_k[d] = 0.05f * static_cast<float>((token + 3 * d) % 17) - 0.4f;
                row_v[d] = 0.03f * static_cast<float>((2 * token + d) % 11) - 0.15f;
            }
            for (std::uint32_t d = 0; d < rows.indexer_dim; ++d)
                row_i[d] = 0.01f * static_cast<float>((token + d) % 7);
            engine::kv_store_row(row, rows, row_k.data(), row_v.data(), row_i.data());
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

engine::IndexerSelection selection_for(std::uint32_t seq_len,
                                       std::uint32_t blocks) {
    engine::IndexerSelection selection;
    selection.layer = 0;
    if (seq_len % engine::kIndexerBlockTokens != 0)
        selection.partial_block = engine::indexer_block_for_token(seq_len - 1);
    const std::uint32_t available = seq_len / engine::kIndexerBlockTokens;
    const std::uint32_t keep = std::min<std::uint32_t>(blocks, available);
    selection.block_ids.resize(keep);
    std::iota(selection.block_ids.begin(), selection.block_ids.end(),
              engine::IndexerBlockId{0});
    return selection;
}

// Production-shaped selection: 512 of the 2048 blocks, scattered, no partial
// block (8192 is a multiple of the indexer block size).
engine::IndexerSelection scattered_selection(std::uint32_t seq_len) {
    engine::IndexerSelection selection;
    selection.layer = 0;
    const std::uint32_t available = seq_len / engine::kIndexerBlockTokens;
    for (engine::IndexerBlockId block = 0;
         block < available && selection.block_ids.size() < engine::kTopIndexerBlocks;
         block += 4)
        selection.block_ids.push_back(block);
    return selection;
}

void run_case(engine::KvDtype dtype, const Geometry& geometry,
              const engine::IndexerSelection& selection) {
    Fixture fixture(dtype, geometry);

    std::vector<float> q(static_cast<std::size_t>(geometry.q_heads) * geometry.head_dim);
    for (std::size_t i = 0; i < q.size(); ++i)
        q[i] = 0.05f * static_cast<float>(static_cast<int>(i % 9) - 4);

    const std::vector<float> reference = engine::paged_sparse_attn_reference(
        q.data(), fixture.table, selection, fixture.pool.data(), nullptr,
        fixture.block_bytes, fixture.seq_len, geometry.q_heads, geometry.kv_heads,
        geometry.head_dim, fixture.rows);

    float* device_q = nullptr;
    float* device_out = nullptr;
    float* device_scratch = nullptr;
    std::uint8_t* device_pool = nullptr;
    engine::BlockTableEntry* device_table = nullptr;
    const std::uint64_t scratch_floats = engine::paged_sparse_attn_scratch_floats(
        geometry.q_heads, geometry.kv_heads, geometry.head_dim);
    CUDA_CHECK(cudaMalloc(&device_q, q.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&device_out, q.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&device_scratch, scratch_floats * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&device_pool, fixture.pool.size()));
    CUDA_CHECK(cudaMalloc(&device_table,
                          fixture.table.size() * sizeof(engine::BlockTableEntry)));
    CUDA_CHECK(cudaMemcpy(device_q, q.data(), q.size() * sizeof(float),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(device_pool, fixture.pool.data(), fixture.pool.size(),
                          cudaMemcpyHostToDevice));

    engine::paged_sparse_attn(
        device_q, fixture.table.data(), device_table,
        static_cast<std::uint32_t>(fixture.table.size()), selection,
        device_pool, nullptr, fixture.block_bytes, fixture.seq_len,
        geometry.q_heads, geometry.kv_heads, geometry.head_dim, fixture.rows,
        device_scratch, device_out, nullptr);
    std::vector<float> device_result(q.size());
    CUDA_CHECK(cudaMemcpy(device_result.data(), device_out,
                          device_result.size() * sizeof(float),
                          cudaMemcpyDeviceToHost));

    float worst = 0.0f;
    for (std::size_t i = 0; i < reference.size(); ++i)
        worst = std::max(worst, std::fabs(reference[i] - device_result[i]));
    std::printf(
        "%-4s tokens %4u q_heads %u kv_heads %u head_dim %2u selected %3u: "
        "max |device - reference| = %.3e\n",
        dtype == engine::KvDtype::Q8_0 ? "q8_0" : "q4_0", geometry.tokens,
        geometry.q_heads, geometry.kv_heads, geometry.head_dim,
        static_cast<std::uint32_t>(selection.block_ids.size()), worst);
    CHECK(worst < 1e-4f);

    cudaFree(device_q);
    cudaFree(device_out);
    cudaFree(device_scratch);
    cudaFree(device_pool);
    cudaFree(device_table);
}

}  // namespace

int main() {
    for (const engine::KvDtype dtype :
         {engine::KvDtype::Q8_0, engine::KvDtype::Q4_0}) {
        // Few tokens: one token group, empty sub-groups inside the block.
        run_case(dtype, {70, 4, 1, 32}, selection_for(70, 17));
        // A handful of groups with an uneven split.
        run_case(dtype, {600, 4, 1, 32}, selection_for(600, 150));
        // Full split, two KV heads, partial last block.
        run_case(dtype, {1201, 8, 2, 32}, selection_for(1201, 400));
        // Full split at the production head width.
        run_case(dtype, {2049, 16, 2, 128}, selection_for(2049, 512));
        // Production shape: 8K sequence, 512 scattered blocks, no partial.
        run_case(dtype, {8192, 16, 2, 128}, scattered_selection(8192));
    }
    if (failures != 0) {
        std::fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("all device paged attention checks passed\n");
    return 0;
}
