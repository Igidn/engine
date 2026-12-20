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

float block_score(const std::vector<float>& q, const std::vector<float>& kv,
                  std::uint32_t block, std::uint32_t seq_len) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(kDim));
    float best = -1e30f;
    for (std::uint32_t t = block * engine::kIndexerBlockTokens;
         t < std::min(seq_len, (block + 1) * engine::kIndexerBlockTokens); ++t) {
        float dot = 0.0f;
        for (std::uint32_t h = 0; h < kQHeads; ++h)
            for (std::uint32_t d = 0; d < kDim; ++d)
                dot += q[h * kDim + d] * kv[t * kDim + d];
        best = std::max(best, dot * scale);
    }
    return best;
}

void test_indexer_selection() {
    {
        const auto selection =
            engine::indexer_select_reference(2, nullptr, nullptr, 0, kQHeads, kDim);
        CHECK(selection.layer == 2);
        CHECK(selection.block_ids.empty());
        CHECK(selection.partial_block == engine::kInvalidIndexerBlock);
    }
    {
        std::vector<float> q(kQHeads * kDim, 1.0f);
        std::vector<float> kv(3 * kDim, 1.0f);
        const auto selection =
            engine::indexer_select_reference(0, q.data(), kv.data(), 3, kQHeads, kDim);
        CHECK(selection.partial_block == 0);
        CHECK(selection.block_ids.empty());
    }
    {  // The partial block is excluded and block 1 outscores block 0.
        std::vector<float> q(kQHeads * kDim, 1.0f);
        std::vector<float> kv(10 * kDim, 0.0f);
        for (std::uint32_t t = 4; t < 8; ++t)
            for (std::uint32_t d = 0; d < kDim; ++d) kv[t * kDim + d] = 1.0f;
        for (std::uint32_t t = 8; t < 10; ++t)
            for (std::uint32_t d = 0; d < kDim; ++d) kv[t * kDim + d] = 100.0f;
        const auto selection =
            engine::indexer_select_reference(0, q.data(), kv.data(), 10, kQHeads, kDim);
        CHECK(selection.partial_block == 2);
        CHECK(selection.block_ids.size() == 2);
        if (selection.block_ids.size() == 2) {
            CHECK(selection.block_ids[0] == 1);
            CHECK(selection.block_ids[1] == 0);
        }
    }
    {  // Top-512 cap, dedup, ordering, and the partial block excluded.
        const std::uint32_t seq_len = 600 * engine::kIndexerBlockTokens + 1;
        std::vector<float> q(kQHeads * kDim, 1.0f);
        std::vector<float> kv(seq_len * kDim);
        for (std::size_t i = 0; i < kv.size(); ++i)
            kv[i] = 0.001f * static_cast<float>(i % 17);
        const auto selection =
            engine::indexer_select_reference(0, q.data(), kv.data(), seq_len, kQHeads, kDim);
        CHECK(selection.partial_block == 600);
        CHECK(selection.block_ids.size() == engine::kTopIndexerBlocks);
        const std::set<std::uint32_t> unique(selection.block_ids.begin(),
                                            selection.block_ids.end());
        CHECK(unique.size() == engine::kTopIndexerBlocks);
        CHECK(unique.count(600) == 0);
        bool ordered = true;
        for (std::size_t i = 0; i + 1 < selection.block_ids.size(); ++i) {
            if (block_score(q, kv, selection.block_ids[i], seq_len) <
                block_score(q, kv, selection.block_ids[i + 1], seq_len))
                ordered = false;
        }
        CHECK(ordered);
        std::uint32_t best_block = 0;
        float best = -1e30f;
        for (std::uint32_t block = 0; block < 600; ++block) {
            const float score = block_score(q, kv, block, seq_len);
            if (score > best) {
                best = score;
                best_block = block;
            }
        }
        CHECK(unique.count(best_block) == 1);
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
