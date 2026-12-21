#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "scheduler/scheduler.h"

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

std::vector<float> logits_for(engine::TokenId token, std::size_t vocab = 8) {
    std::vector<float> logits(vocab, 0.0f);
    logits[static_cast<std::size_t>(token)] = 1.0f;
    return logits;
}

engine::EngineStepOutput output_for(engine::SeqId seq, engine::TokenId token,
                                    std::size_t vocab = 8) {
    engine::EngineStepOutput output;
    output.results.push_back({seq, logits_for(token, vocab)});
    return output;
}

void test_basic_lifecycle() {
    engine::Scheduler scheduler({.chunked_prefill_tokens = 8, .max_running_seqs = 4});
    const engine::SeqId id = scheduler.submit({{1, 2, 3}, 2});
    CHECK(scheduler.waiting_count() == 1);

    engine::EngineStepInput input = scheduler.step();
    CHECK(scheduler.running_count() == 1);
    CHECK(input.items.size() == 1);
    CHECK(!input.items[0].decode);
    CHECK(input.items[0].tokens.size() == 3);
    CHECK(input.items[0].seq->id == id);

    scheduler.on_step_done(output_for(id, 5));
    CHECK((scheduler.generated(id) == std::vector<engine::TokenId>{5}));
    CHECK(scheduler.find(id)->num_tokens == 3);

    input = scheduler.step();
    CHECK(input.items.size() == 1);
    CHECK(input.items[0].decode);
    CHECK(input.items[0].tokens.size() == 1);
    CHECK(input.items[0].tokens[0] == 5);

    scheduler.on_step_done(output_for(id, 7));
    CHECK((scheduler.generated(id) == std::vector<engine::TokenId>{5, 7}));
    CHECK(scheduler.finished(id));
    CHECK(scheduler.running_count() == 0);
    CHECK(scheduler.step().items.empty());
}

void test_teacher_forcing() {
    engine::Scheduler scheduler(
        {.chunked_prefill_tokens = 8, .max_running_seqs = 4, .eog_tokens = {5}});
    const engine::SeqId id = scheduler.submit({{1, 2, 3}, 0, {5, 7}});

    engine::EngineStepInput input = scheduler.step();
    CHECK(!input.items[0].decode);
    scheduler.on_step_done(output_for(id, 4));  // argmax 4, forced 5
    CHECK((scheduler.generated(id) == std::vector<engine::TokenId>{5}));
    CHECK(!scheduler.finished(id));  // 5 is an EOG token, but it was forced

    input = scheduler.step();
    CHECK(input.items.size() == 1);
    CHECK(input.items[0].decode);
    CHECK(input.items[0].tokens[0] == 5);
    scheduler.on_step_done(output_for(id, 6));  // argmax 6, forced 7
    CHECK((scheduler.generated(id) == std::vector<engine::TokenId>{5, 7}));
    CHECK(scheduler.finished(id));
    CHECK(scheduler.step().items.empty());
}

void test_chunked_prefill() {
    engine::Scheduler scheduler({.chunked_prefill_tokens = 4, .max_running_seqs = 1});
    const engine::SeqId id =
        scheduler.submit({{0, 1, 2, 3, 4, 5, 6, 7, 8, 9}, 1});

    std::vector<std::size_t> chunks;
    for (int step = 0; step < 3; ++step) {
        const engine::EngineStepInput input = scheduler.step();
        CHECK(input.items.size() == 1);
        chunks.push_back(input.items[0].tokens.size());
        scheduler.on_step_done(output_for(id, 6));
    }
    CHECK((chunks == std::vector<std::size_t>{4, 4, 2}));
    CHECK((scheduler.generated(id) == std::vector<engine::TokenId>{6}));
}

void test_decode_first() {
    engine::Scheduler scheduler({.chunked_prefill_tokens = 4, .max_running_seqs = 2});
    const engine::SeqId decode = scheduler.submit({{10}, 5});
    scheduler.step();
    scheduler.on_step_done(output_for(decode, 2));

    const engine::SeqId prefill =
        scheduler.submit({{0, 1, 2, 3, 4, 5}, 1});
    const engine::EngineStepInput input = scheduler.step();
    CHECK(input.items.size() == 2);
    CHECK(input.items[0].seq->id == decode);
    CHECK(input.items[0].decode);
    CHECK(input.items[1].seq->id == prefill);
    CHECK(!input.items[1].decode);
    CHECK(input.items[1].tokens.size() == 4);
}

void test_admission_limits() {
    engine::Scheduler one_at_a_time({.chunked_prefill_tokens = 4, .max_running_seqs = 1});
    const engine::SeqId a = one_at_a_time.submit({{1}, 1});
    const engine::SeqId b = one_at_a_time.submit({{2}, 1});
    CHECK(one_at_a_time.step().items.size() == 1);
    CHECK(one_at_a_time.running_count() == 1);
    CHECK(one_at_a_time.waiting_count() == 1);
    one_at_a_time.preempt(a, engine::PreemptionMode::Recompute);
    const engine::EngineStepInput retry = one_at_a_time.step();
    CHECK(retry.items.size() == 1);
    CHECK(retry.items[0].seq->id == a);  // preempted work has priority
    one_at_a_time.on_step_done(output_for(a, 0));  // samples, reaches max_tokens
    CHECK(one_at_a_time.finished(a));
    const engine::EngineStepInput next = one_at_a_time.step();
    CHECK(next.items.size() == 1);
    CHECK(next.items[0].seq->id == b);

    engine::Scheduler budgeted({.chunked_prefill_tokens = 4,
                                .max_running_seqs = 4,
                                .max_logical_tokens = 10});
    budgeted.submit({{0, 1, 2, 3, 4, 5}, 2});  // reservation 8
    budgeted.submit({{0, 1, 2, 3, 4, 5}, 2});  // 8 + 8 > 10: waits
    CHECK(budgeted.step().items.size() == 1);
    CHECK(budgeted.logical_tokens_in_use() == 8);

    bool threw = false;
    try {
        budgeted.submit({{0}, 11});  // reservation 12 > 10
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);
    threw = false;
    try {
        budgeted.submit({{}, 1});
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);
}

void test_recompute_preemption() {
    engine::Scheduler scheduler({.chunked_prefill_tokens = 16, .max_running_seqs = 1});
    const engine::SeqId id = scheduler.submit({{1, 2}, 3});
    scheduler.step();
    scheduler.on_step_done(output_for(id, 4));
    scheduler.step();
    scheduler.on_step_done(output_for(id, 5));
    CHECK((scheduler.generated(id) == std::vector<engine::TokenId>{4, 5}));
    CHECK((scheduler.history(id) == std::vector<engine::TokenId>{1, 2, 4, 5}));

    scheduler.preempt(id, engine::PreemptionMode::Recompute);
    CHECK(scheduler.waiting_count() == 1);
    CHECK(scheduler.logical_tokens_in_use() == 0);
    CHECK(scheduler.find(id)->num_tokens == 0);

    const engine::EngineStepInput input = scheduler.step();
    CHECK(input.items.size() == 1);
    CHECK(!input.items[0].decode);
    CHECK(input.items[0].tokens.size() == 4);  // the whole history is re-prefilled
    CHECK(scheduler.logical_tokens_in_use() == 2 + 3);

    scheduler.on_step_done(output_for(id, 6));
    CHECK((scheduler.generated(id) == std::vector<engine::TokenId>{4, 5, 6}));
    CHECK(scheduler.finished(id));  // max_tokens 3 reached
}

void test_snapshot_preemption() {
    engine::Scheduler scheduler({.chunked_prefill_tokens = 16, .max_running_seqs = 1});
    const engine::SeqId a = scheduler.submit({{1, 2}, 5});
    const engine::SeqId b = scheduler.submit({{3}, 5});
    scheduler.step();
    scheduler.on_step_done(output_for(a, 9, 16));

    scheduler.preempt(a, engine::PreemptionMode::Snapshot);
    CHECK(scheduler.swapped_count() == 1);
    CHECK(scheduler.running_count() == 0);
    CHECK(scheduler.logical_tokens_in_use() == 2 + 5);

    const engine::EngineStepInput input = scheduler.step();
    CHECK(input.items.size() == 1);
    CHECK(input.items[0].seq->id == a);  // swap-in before admitting b
    CHECK(input.items[0].decode);
    CHECK(scheduler.swapped_count() == 0);
    CHECK(scheduler.waiting_count() == 1);
    (void)b;
}

void test_cancel() {
    engine::Scheduler scheduler({.chunked_prefill_tokens = 8, .max_running_seqs = 2});
    const engine::SeqId id = scheduler.submit({{1, 2, 3}, 5});
    CHECK(scheduler.step().items.size() == 1);
    CHECK(scheduler.logical_tokens_in_use() == 3 + 5);
    scheduler.cancel(id);
    CHECK(scheduler.finished(id));
    CHECK(scheduler.running_count() == 0);
    CHECK(scheduler.logical_tokens_in_use() == 0);
    CHECK(scheduler.step().items.empty());
    scheduler.cancel(id);  // idempotent
    scheduler.cancel(999);  // unknown
}

void test_missing_output_and_argmax() {
    engine::Scheduler scheduler({.chunked_prefill_tokens = 8, .max_running_seqs = 2});
    const engine::SeqId id = scheduler.submit({{1, 2}, 0});
    scheduler.step();
    scheduler.on_step_done(engine::EngineStepOutput{});  // no result for the seq
    CHECK(scheduler.generated(id).empty());
    CHECK(scheduler.find(id)->num_tokens == 2);

    CHECK(engine::Scheduler::argmax({}) == engine::kInvalidTokenId);
    const std::vector<float> logits{0.5f, 2.0f, 2.0f, -1.0f};
    CHECK(engine::Scheduler::argmax(logits) == 1);  // ties go to the lowest index
}

void test_eog_stop() {
    engine::Scheduler scheduler({.chunked_prefill_tokens = 8,
                                 .max_running_seqs = 1,
                                 .eog_tokens = {2, 6}});
    const engine::SeqId id = scheduler.submit({{1, 3, 4}, 10});
    scheduler.step();
    scheduler.on_step_done(output_for(id, 5));
    CHECK((scheduler.generated(id) == std::vector<engine::TokenId>{5}));
    CHECK(!scheduler.finished(id));

    scheduler.step();
    scheduler.on_step_done(output_for(id, 2));  // EOG: emitted, then finishes
    CHECK(scheduler.finished(id));
    CHECK((scheduler.generated(id) == std::vector<engine::TokenId>{5, 2}));
    CHECK((scheduler.history(id) == std::vector<engine::TokenId>{1, 3, 4, 5, 2}));
    CHECK(scheduler.running_count() == 0);

    // Any configured EOG id stops the same way, even as the first sample.
    engine::Scheduler immediate({.chunked_prefill_tokens = 8,
                                 .max_running_seqs = 1,
                                 .eog_tokens = {2, 6}});
    const engine::SeqId first = immediate.submit({{7, 8}, 4});
    immediate.step();
    immediate.on_step_done(output_for(first, 6));
    CHECK(immediate.finished(first));
    CHECK((immediate.generated(first) == std::vector<engine::TokenId>{6}));

    // Without a configured EOG the same token is ordinary output.
    engine::Scheduler plain({.chunked_prefill_tokens = 8, .max_running_seqs = 1});
    const engine::SeqId other = plain.submit({{7, 8}, 4});
    plain.step();
    plain.on_step_done(output_for(other, 2));
    CHECK(!plain.finished(other));
    CHECK((plain.generated(other) == std::vector<engine::TokenId>{2}));
}

void test_release_tracking() {
    engine::Scheduler scheduler({.chunked_prefill_tokens = 8, .max_running_seqs = 2});
    const engine::SeqId id = scheduler.submit({{1, 2}, 1});

    engine::EngineStepInput input = scheduler.step();
    CHECK(input.items.size() == 1);
    input.items[0].seq->gdn_handle = engine::GdnStateHandle{123};
    scheduler.on_step_done(output_for(id, 3));
    CHECK(scheduler.finished(id));

    CHECK((scheduler.take_released() == std::vector<engine::SeqId>{id}));
    CHECK(scheduler.take_released().empty());
    CHECK(scheduler.take_gdn_handle(id) == engine::GdnStateHandle{123});
    CHECK(scheduler.take_gdn_handle(id) == engine::GdnStateHandle::invalid());

    // Cancelling a running sequence retires it too.
    const engine::SeqId cancelled = scheduler.submit({{4}, 5});
    scheduler.step();
    scheduler.cancel(cancelled);
    CHECK((scheduler.take_released() == std::vector<engine::SeqId>{cancelled}));

    // Snapshot preemption keeps the GDN state; recompute preemption retires it.
    const engine::SeqId preempted = scheduler.submit({{5}, 5});
    scheduler.step();
    scheduler.preempt(preempted, engine::PreemptionMode::Snapshot);
    CHECK(scheduler.take_released().empty());
    scheduler.preempt(preempted, engine::PreemptionMode::Recompute);
    CHECK((scheduler.take_released() == std::vector<engine::SeqId>{preempted}));
}

}  // namespace

int main() {
    test_basic_lifecycle();
    test_teacher_forcing();
    test_chunked_prefill();
    test_decode_first();
    test_admission_limits();
    test_recompute_preemption();
    test_snapshot_preemption();
    test_cancel();
    test_missing_output_and_argmax();
    test_eog_stop();
    test_release_tracking();
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "all scheduler checks passed\n";
    return 0;
}
