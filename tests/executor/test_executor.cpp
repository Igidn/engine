#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "executor/executor.h"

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

engine::ModelDesc four_layer_desc() {
    engine::ModelDesc desc;
    desc.n_layers = 4;
    desc.gdn_layers = {0, 1, 2};
    desc.qsa_layers = {3};
    return desc;
}

class RecordingOps : public engine::LayerOps {
public:
    std::vector<std::string> calls;
    std::uint32_t vocab = 8;

    void gdn_layer(engine::LayerContext& ctx) override {
        calls.push_back("gdn" + std::to_string(ctx.layer));
    }
    std::vector<engine::IndexerSelection> qsa_layer(engine::LayerContext& ctx) override {
        calls.push_back("qsa" + std::to_string(ctx.layer));
        std::vector<engine::IndexerSelection> selections;
        for (std::size_t token = 0; token < ctx.tokens.size(); ++token) {
            engine::IndexerSelection selection;
            selection.layer = ctx.layer;
            selection.partial_block = static_cast<engine::IndexerBlockId>(token);
            selections.push_back(selection);
        }
        return selections;
    }
    void moe(engine::LayerContext& ctx) override {
        calls.push_back("moe" + std::to_string(ctx.layer));
    }
    void lm_head(engine::Sequence& seq, engine::TokenId last,
                 std::vector<float>& logits) override {
        (void)seq;
        logits.assign(vocab, 0.0f);
        logits[static_cast<std::size_t>(last) % vocab] = 1.0f;
    }
    void ngram_epilogue(engine::LayerContext& ctx) override {
        calls.push_back("ngram" + std::to_string(ctx.layer));
    }
};

void test_dispatch_order_and_hooks() {
    engine::ModelDesc desc = four_layer_desc();
    RecordingOps ops;
    engine::Executor executor(desc, ops, {.ngram_layer = 2});
    CHECK(executor.layer_count() == 4);
    CHECK(executor.kind_of(0) == engine::LayerKind::Gdn);
    CHECK(executor.kind_of(2) == engine::LayerKind::Gdn);
    CHECK(executor.kind_of(3) == engine::LayerKind::Qsa);

    std::vector<engine::LayerId> fired_layers;
    std::vector<engine::IndexerBlockId> fired_partials;
    engine::StepHooks hooks;
    hooks.on_indexer_selection = [&](engine::SeqId, engine::LayerId layer,
                                     const engine::IndexerSelection& selection) {
        fired_layers.push_back(layer);
        fired_partials.push_back(selection.partial_block);
    };

    std::vector<std::uint8_t> arena(4 * 4096, 0);
    engine::ContiguousKvAccessor accessor(
        {{3, arena.data(), 4096, 4}});
    engine::Sequence seq;
    seq.id = 9;
    engine::BlockTable table;
    table.layer = 3;
    table.entries.push_back({0, 1, engine::BlockTier::Gpu, 1, false});
    seq.block_table.push_back(table);

    const std::vector<engine::TokenId> prompt{1, 2, 3};
    const engine::SeqStepOutput output =
        executor.prefill_chunk(accessor, seq, prompt, &hooks);

    const std::vector<std::string> expected{
        "gdn0", "moe0", "gdn1", "moe1", "ngram2", "gdn2", "moe2",
        "qsa3", "moe3"};
    CHECK(ops.calls == expected);
    CHECK((fired_layers == std::vector<engine::LayerId>{3, 3, 3}));
    CHECK((fired_partials == std::vector<engine::IndexerBlockId>{0, 1, 2}));
    CHECK(seq.num_tokens == 3);
    CHECK(output.seq_id == 9);
    CHECK(output.next_token_logits.size() == 8);
    if (output.next_token_logits.size() == 8) CHECK(output.next_token_logits[3] == 1.0f);

    ops.calls.clear();
    fired_layers.clear();
    const engine::SeqStepOutput decoded = executor.decode_step(accessor, seq, 5, &hooks);
    CHECK(seq.num_tokens == 4);
    CHECK(fired_layers.size() == 1);
    CHECK(ops.calls == expected);
    CHECK(decoded.next_token_logits.size() == 8);
    if (decoded.next_token_logits.size() == 8) CHECK(decoded.next_token_logits[5] == 1.0f);

    // Null hooks are accepted.
    const engine::SeqStepOutput no_hooks = executor.decode_step(accessor, seq, 6, nullptr);
    CHECK(no_hooks.seq_id == 9);
}

void test_executor_validation() {
    RecordingOps ops;
    {
        engine::ModelDesc desc = four_layer_desc();
        desc.qsa_layers.push_back(2);  // also a GDN layer
        bool threw = false;
        try {
            engine::Executor executor(desc, ops);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        CHECK(threw);
    }
    {
        engine::ModelDesc desc = four_layer_desc();
        desc.qsa_layers.clear();  // layer 3 unclassified
        bool threw = false;
        try {
            engine::Executor executor(desc, ops);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        CHECK(threw);
    }
    {
        engine::ModelDesc desc;
        bool threw = false;
        try {
            engine::Executor executor(desc, ops);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        CHECK(threw);
    }
    {
        engine::ModelDesc desc = four_layer_desc();
        RecordingOps local;
        engine::Executor executor(desc, local);
        std::vector<std::uint8_t> arena(4096, 0);
        engine::ContiguousKvAccessor accessor({{3, arena.data(), 4096, 1}});
        engine::Sequence seq;
        seq.id = 1;
        bool threw = false;
        try {
            executor.prefill_chunk(accessor, seq, {});
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        CHECK(threw);

        threw = false;
        try {
            executor.kind_of(4);
        } catch (const std::out_of_range&) {
            threw = true;
        }
        CHECK(threw);
    }
}

void test_contiguous_accessor() {
    std::vector<std::uint8_t> arena(4 * 4096, 0);
    engine::ContiguousKvAccessor accessor({{3, arena.data(), 4096, 4}});

    engine::Sequence seq;
    seq.id = 1;
    engine::BlockTable table;
    table.layer = 3;
    table.entries.push_back({0, 2, engine::BlockTier::Gpu, 1, false});
    table.entries.push_back({1, engine::kInvalidPhysicalSlot, engine::BlockTier::None, 0, false});
    seq.block_table.push_back(table);

    const auto entries = accessor.entries_for_layer(seq, 3);
    CHECK(entries.size() == 2);
    CHECK(accessor.entries_for_layer(seq, 2).empty());

    const std::uint8_t* data = accessor.block_data(3, entries[0]);
    CHECK(data == arena.data() + 2 * 4096);
    CHECK(accessor.is_resident_at_attention(entries[0]));
    CHECK(accessor.block_data(3, entries[1]) == nullptr);
    CHECK(!accessor.is_resident_at_attention(entries[1]));
    CHECK(accessor.block_data(2, entries[0]) == nullptr);

    engine::BlockTableEntry out_of_range{0, 4, engine::BlockTier::Gpu, 1, false};
    CHECK(accessor.block_data(3, out_of_range) == nullptr);

    CHECK(accessor.layout_for(3) != nullptr);
    CHECK(accessor.layout_for(1) == nullptr);
}

void test_accessor_validation() {
    std::vector<std::uint8_t> arena(4096, 0);
    int threw = 0;
    try {
        engine::ContiguousKvAccessor accessor({{3, nullptr, 4096, 1}});
    } catch (const std::invalid_argument&) {
        ++threw;
    }
    try {
        engine::ContiguousKvAccessor accessor({{3, arena.data(), 4096, 1},
                                               {3, arena.data(), 4096, 1}});
    } catch (const std::invalid_argument&) {
        ++threw;
    }
    try {
        engine::ContiguousKvAccessor accessor({{3, arena.data(), 0, 1}});
    } catch (const std::invalid_argument&) {
        ++threw;
    }
    CHECK(threw == 3);
}

}  // namespace

int main() {
    test_dispatch_order_and_hooks();
    test_executor_validation();
    test_contiguous_accessor();
    test_accessor_validation();
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "all executor checks passed\n";
    return 0;
}
