#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <set>
#include <stdexcept>
#include <vector>

#include "kernels/sparse_attention.h"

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

constexpr std::uint32_t kDim = 128;
constexpr std::uint32_t kQHeads = 4;
constexpr std::uint32_t kRopeDims = 64;
constexpr float kTheta = 10000000.0f;
constexpr float kEpsilon = 1e-6f;

float block_score(const std::vector<float>& q_raw, const std::vector<float>& q_norm,
                  const std::vector<float>& k_norm, const std::vector<float>& kv,
                  std::uint32_t block, std::uint32_t seq_len) {
    std::vector<float> q(q_raw);
    for (std::uint32_t head = 0; head < kQHeads; ++head) {
        float* head_q = q.data() + head * kDim;
        engine::rms_norm_in_place(head_q, q_norm.data(), kDim, kEpsilon);
        engine::rope_in_place(head_q, kRopeDims, seq_len - 1, kTheta);
    }
    std::vector<float> pooled(kDim);
    engine::indexer_pool_key_reference(kv.data() + block * engine::kIndexerBlockTokens * kDim,
                                       k_norm.data(), kDim, block * engine::kIndexerBlockTokens,
                                       kRopeDims, kTheta, kEpsilon, pooled.data());
    return engine::indexer_score_reference(q.data(), pooled.data(), kQHeads, kDim);
}

void test_indexer_selection() {
    const std::vector<float> q_norm(kDim, 1.0f);
    {
        const auto selection = engine::indexer_select_reference(
            2, nullptr, nullptr, nullptr, 0, kQHeads, kDim, nullptr, kRopeDims, kTheta,
            kEpsilon);
        CHECK(selection.layer == 2);
        CHECK(selection.block_ids.empty());
        CHECK(selection.partial_block == engine::kInvalidIndexerBlock);
    }
    {  // Fewer tokens than one block: only the in-progress block is attended.
        std::vector<float> q(kQHeads * kDim, 1.0f);
        std::vector<float> kv(3 * kDim, 1.0f);
        const auto selection = engine::indexer_select_reference(
            0, q.data(), q_norm.data(), kv.data(), 3, kQHeads, kDim, q_norm.data(),
            kRopeDims, kTheta, kEpsilon);
        CHECK(selection.partial_block == 0);
        CHECK(selection.block_ids.empty());
    }
    {  // A complete last block is scored, not treated as a partial block.
        std::vector<float> q(kQHeads * kDim, 1.0f);
        std::vector<float> kv(4 * kDim, 1.0f);
        const auto selection = engine::indexer_select_reference(
            0, q.data(), q_norm.data(), kv.data(), 4, kQHeads, kDim, q_norm.data(),
            kRopeDims, kTheta, kEpsilon);
        CHECK(selection.partial_block == engine::kInvalidIndexerBlock);
        CHECK(selection.block_ids.size() == 1);
        if (!selection.block_ids.empty()) CHECK(selection.block_ids[0] == 0);
    }
    {  // Zero keys rectify to zero: every block ties and ids stay ascending.
        std::vector<float> q(kQHeads * kDim, 1.0f);
        std::vector<float> kv(10 * kDim, 0.0f);
        const auto selection = engine::indexer_select_reference(
            0, q.data(), q_norm.data(), kv.data(), 10, kQHeads, kDim, q_norm.data(),
            kRopeDims, kTheta, kEpsilon);
        CHECK(selection.partial_block == 2);
        CHECK((selection.block_ids ==
               std::vector<std::uint32_t>{0, 1}));
    }
    {  // The block with the larger keys ranks first; the partial block is excluded.
        std::vector<float> q(kQHeads * kDim, 1.0f);
        std::vector<float> kv(10 * kDim, 0.0f);
        for (std::uint32_t t = 4; t < 8; ++t)
            for (std::uint32_t d = 0; d < kDim; ++d) kv[t * kDim + d] = 1.0f;
        const auto selection = engine::indexer_select_reference(
            0, q.data(), q_norm.data(), kv.data(), 10, kQHeads, kDim, q_norm.data(),
            kRopeDims, kTheta, kEpsilon);
        CHECK(selection.partial_block == 2);
        CHECK(selection.block_ids.size() == 2);
        if (selection.block_ids.size() == 2) {
            CHECK(selection.block_ids[0] == 1);
            CHECK(selection.block_ids[1] == 0);
        }
    }
    {  // Top-512 cap, dedup, descending-score order, partial block excluded.
        const std::uint32_t seq_len = 600 * engine::kIndexerBlockTokens + 1;
        std::vector<float> q(kQHeads * kDim, 1.0f);
        std::vector<float> kv(seq_len * kDim);
        for (std::size_t i = 0; i < kv.size(); ++i)
            kv[i] = 0.001f * static_cast<float>(i % 17);
        const auto selection = engine::indexer_select_reference(
            0, q.data(), q_norm.data(), kv.data(), seq_len, kQHeads, kDim, q_norm.data(),
            kRopeDims, kTheta, kEpsilon);
        CHECK(selection.partial_block == 600);
        CHECK(selection.block_ids.size() == engine::kTopIndexerBlocks);
        const std::set<std::uint32_t> unique(selection.block_ids.begin(),
                                             selection.block_ids.end());
        CHECK(unique.size() == engine::kTopIndexerBlocks);
        CHECK(unique.count(600) == 0);
        bool ordered = true;
        for (std::size_t i = 0; i + 1 < selection.block_ids.size(); ++i) {
            if (block_score(q, q_norm, q_norm, kv, selection.block_ids[i], seq_len) <
                block_score(q, q_norm, q_norm, kv, selection.block_ids[i + 1], seq_len))
                ordered = false;
        }
        CHECK(ordered);
    }
}

void test_attended_tokens() {
    engine::IndexerSelection selection;
    selection.block_ids = {1};
    selection.partial_block = 1;
    CHECK((engine::attended_tokens(selection, 6) ==
           std::vector<std::uint32_t>{4, 5}));
    selection.block_ids = {0, 1};
    CHECK(engine::attended_tokens(selection, 6).size() == 6);
    selection.block_ids = {0};
    selection.partial_block = 2;
    CHECK((engine::attended_tokens(selection, 10) ==
           std::vector<std::uint32_t>{0, 1, 2, 3, 8, 9}));
}

void test_attention() {
    {  // Symmetric scores => mean of the values.
        const std::vector<float> q{1.0f, 0.0f};
        const std::vector<float> k{0.0f, 0.0f, 0.0f, 0.0f};
        const std::vector<float> v{10.0f, 20.0f, 30.0f, 40.0f};
        engine::IndexerSelection selection;
        selection.partial_block = 0;
        const auto out = engine::sparse_attn_contiguous_reference(
            q.data(), k.data(), v.data(), selection, 2, 1, 1, 2);
        CHECK(out.size() == 2);
        CHECK(std::abs(out[0] - 20.0f) < 1e-5f);
        CHECK(std::abs(out[1] - 30.0f) < 1e-5f);
    }
    {  // A single attended token returns its value.
        const std::vector<float> q{1.0f, 1.0f};
        const std::vector<float> k{1.0f, 1.0f};
        const std::vector<float> v{5.0f, 7.0f};
        engine::IndexerSelection selection;
        selection.partial_block = 0;
        const auto out = engine::sparse_attn_contiguous_reference(
            q.data(), k.data(), v.data(), selection, 1, 1, 1, 2);
        CHECK(out.size() == 2);
        CHECK(out[0] == 5.0f);
        CHECK(out[1] == 7.0f);
    }
    {  // GQA: both query heads read the same KV head.
        const std::vector<float> q{1.0f, 1.0f};
        const std::vector<float> k{1.0f, 2.0f};
        const std::vector<float> v{10.0f, 20.0f};
        engine::IndexerSelection selection;
        selection.partial_block = 0;
        const auto out = engine::sparse_attn_contiguous_reference(
            q.data(), k.data(), v.data(), selection, 2, 2, 1, 1);
        CHECK(out.size() == 2);
        CHECK(out[0] == out[1]);
        CHECK(out[0] > 10.0f && out[0] < 20.0f);
    }
    {  // Empty context yields zeros.
        engine::IndexerSelection selection;
        const auto out = engine::sparse_attn_contiguous_reference(
            nullptr, nullptr, nullptr, selection, 0, 2, 1, 4);
        CHECK(out.size() == 8);
        CHECK(std::all_of(out.begin(), out.end(), [](float value) { return value == 0.0f; }));
    }
    {  // Head-count validation.
        engine::IndexerSelection selection;
        bool threw = false;
        try {
            engine::sparse_attn_contiguous_reference(nullptr, nullptr, nullptr, selection,
                                                     4, 3, 2, 4);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        CHECK(threw);
    }
}

}  // namespace

int main() {
    test_indexer_selection();
    test_attended_tokens();
    test_attention();
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "all sparse attention checks passed\n";
    return 0;
}
