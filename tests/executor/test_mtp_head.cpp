#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "executor/mtp_head.h"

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

#define CHECK_THROWS(expr)                                                     \
    do {                                                                       \
        bool threw = false;                                                    \
        try {                                                                  \
            expr;                                                              \
        } catch (const std::invalid_argument&) {                                \
            threw = true;                                                      \
        }                                                                      \
        if (!threw) {                                                          \
            std::cerr << "FAIL " << __FILE__ << ":" << __LINE__                \
                      << ": expected throw: " #expr "\n";                      \
            ++failures;                                                        \
        }                                                                      \
    } while (0)

std::vector<float> logits(engine::TokenId token, std::size_t vocab = 16) {
    std::vector<float> row(vocab, 0.0f);
    row[static_cast<std::size_t>(token)] = 1.0f;
    return row;
}

void test_propose_from_logits() {
    using engine::MtpHead;
    const std::vector<std::vector<float>> rows{logits(4), logits(1)};
    CHECK((MtpHead::propose_from_logits(rows) ==
           std::vector<engine::TokenId>{4, 1}));

    const std::vector<std::vector<float>> tied{{0.0f, 2.0f, 2.0f}};
    CHECK((MtpHead::propose_from_logits(tied) == std::vector<engine::TokenId>{1}));

    const std::vector<std::vector<float>> empty{{}};
    CHECK_THROWS(MtpHead::propose_from_logits(empty));
}

void test_verify_and_accept() {
    using engine::MtpHead;
    using Verification = MtpHead::Verification;

    {  // First mismatch stops the run and yields the target token there.
        const std::vector<engine::TokenId> drafts{5, 6, 7};
        const std::vector<std::vector<float>> target{logits(5), logits(6), logits(9)};
        const Verification result = MtpHead::verify_and_accept(drafts, target);
        CHECK(result.accepted == 2);
        CHECK(result.next_token == 9);
    }
    {  // All drafts accepted, bonus token from the extra row.
        const std::vector<engine::TokenId> drafts{5, 6};
        const std::vector<std::vector<float>> target{logits(5), logits(6), logits(11)};
        const Verification result = MtpHead::verify_and_accept(drafts, target);
        CHECK(result.accepted == 2);
        CHECK(result.next_token == 11);
    }
    {  // All drafts accepted, no bonus row.
        const std::vector<engine::TokenId> drafts{5, 6};
        const std::vector<std::vector<float>> target{logits(5), logits(6)};
        const Verification result = MtpHead::verify_and_accept(drafts, target);
        CHECK(result.accepted == 2);
        CHECK(result.next_token == engine::kInvalidTokenId);
    }
    {  // Empty drafts: verifies the first target row as the next token.
        const std::vector<engine::TokenId> drafts;
        const std::vector<std::vector<float>> target{logits(3)};
        const Verification result = MtpHead::verify_and_accept(drafts, target);
        CHECK(result.accepted == 0);
        CHECK(result.next_token == 3);
    }
    {  // Empty drafts and no logits.
        const std::vector<engine::TokenId> drafts;
        const std::vector<std::vector<float>> target;
        const Verification result = MtpHead::verify_and_accept(drafts, target);
        CHECK(result.accepted == 0);
        CHECK(result.next_token == engine::kInvalidTokenId);
    }
    {  // Fewer target rows than drafts.
        const std::vector<engine::TokenId> drafts{5, 6};
        const std::vector<std::vector<float>> target{logits(5)};
        CHECK_THROWS(MtpHead::verify_and_accept(drafts, target));
    }
    {  // Empty target row.
        const std::vector<engine::TokenId> drafts{5};
        const std::vector<std::vector<float>> target{{}};
        CHECK_THROWS(MtpHead::verify_and_accept(drafts, target));
    }
}

}  // namespace

int main() {
    test_propose_from_logits();
    test_verify_and_accept();
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "all MTP head checks passed\n";
    return 0;
}
