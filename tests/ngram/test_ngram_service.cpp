#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "../support/gguf_builder.h"
#include "ngram/ngram_service.h"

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
        } catch (const std::exception&) {                                       \
            threw = true;                                                      \
        }                                                                      \
        if (!threw) {                                                          \
            std::cerr << "FAIL " << __FILE__ << ":" << __LINE__                \
                      << ": expected throw: " #expr "\n";                      \
            ++failures;                                                        \
        }                                                                      \
    } while (0)

constexpr std::uint32_t kRows = 4;
constexpr std::uint32_t kDim = 32;          // one IQ4_NL block
constexpr std::uint32_t kRowBytes = 18;     // IQ4_NL: 18 B per 32 elements

std::vector<std::uint8_t> table_data() {
    std::vector<std::uint8_t> data(kRows * kRowBytes);
    for (std::uint32_t row = 0; row < kRows; ++row) {
        for (std::uint32_t i = 0; i < kRowBytes; ++i) {
            data[row * kRowBytes + i] = static_cast<std::uint8_t>(row * 37 + i);
        }
    }
    return data;
}

engine::NgramService open_service(const test_support::TempDir& dir,
                                  std::uint64_t budget = 0) {
    test_support::GgufBuilder builder;
    builder.tensor("ngram_table.weight", {kDim, kRows}, engine::GgufType::IQ4_NL, table_data());
    builder.write(dir.path / "ngram.gguf");
    return engine::NgramService::open(dir.path / "ngram.gguf", budget);
}

void test_open_and_info() {
    const test_support::TempDir dir;
    const auto service = open_service(dir, (std::uint64_t{1} << 30));
    CHECK(service.info().rows == kRows);
    CHECK(service.info().row_dim == kDim);
    CHECK(service.info().row_bytes == kRowBytes);
    CHECK(service.info().table_bytes == kRows * kRowBytes);
    CHECK(service.budget_bytes() == (std::uint64_t{1} << 30));
    CHECK(service.evictable_bytes() == kRows * kRowBytes);
}

void test_lookup() {
    const test_support::TempDir dir;
    const auto service = open_service(dir);
    const std::vector<std::uint8_t> expected = table_data();

    const std::vector<std::uint64_t> indices{0, 3, 99};
    const auto spans = service.lookup_hashes(indices);
    CHECK(spans.size() == 2);
    if (spans.size() == 2) {
        CHECK(spans[0].row == 0);
        CHECK(spans[0].bytes == kRowBytes);
        CHECK(std::memcmp(spans[0].data, expected.data(), kRowBytes) == 0);
        CHECK(spans[1].row == 3);
        CHECK(std::memcmp(spans[1].data, expected.data() + 3 * kRowBytes, kRowBytes) == 0);
    }

    const std::vector<engine::TokenId> tokens{5, 5, 7};
    const auto token_spans = service.lookup_rows(tokens);
    CHECK(token_spans.size() == 3);
    if (token_spans.size() == 3) {
        CHECK(token_spans[0].row == service.row_for_token(5));
        CHECK(token_spans[0].row == token_spans[1].row);
        CHECK(token_spans[2].row == service.row_for_token(7));
        for (const auto& span : token_spans) CHECK(span.row < kRows);
        CHECK(std::memcmp(token_spans[0].data,
                          expected.data() + token_spans[0].row * kRowBytes,
                          kRowBytes) == 0);
    }
}

void test_pretouch_and_residency() {
    const test_support::TempDir dir;
    auto service = open_service(dir, kRows * kRowBytes);
    service.pretouch_async();
    service.wait_pretouch();

    const std::vector<std::uint64_t> all{0, 1, 2, 3};
    for (const auto& span : service.lookup_hashes(all)) {
        volatile std::uint8_t byte = span.data[0];
        (void)byte;
    }
    CHECK(service.resident_bytes() > 0);
    CHECK(service.resident_bytes() <= service.info().table_bytes);
}

void test_errors() {
    const test_support::TempDir dir;
    CHECK_THROWS(engine::NgramService::open(dir.path / "missing.gguf", 0));

    test_support::GgufBuilder unknown;
    unknown.tensor("ngram_table.weight", {kDim, kRows}, engine::GgufType::IQ2_XXS,
                   std::vector<std::uint8_t>(kRows * kRowBytes));
    unknown.write(dir.path / "unknown.gguf");
    CHECK_THROWS(engine::NgramService::open(dir.path / "unknown.gguf", 0));

    test_support::GgufBuilder one_dimensional;
    one_dimensional.tensor("ngram_table.weight", {kDim}, engine::GgufType::IQ4_NL,
                           std::vector<std::uint8_t>(kRowBytes));
    one_dimensional.write(dir.path / "one.gguf");
    CHECK_THROWS(engine::NgramService::open(dir.path / "one.gguf", 0));

    test_support::GgufBuilder misnamed;
    misnamed.tensor("weight.0", {kDim, kRows}, engine::GgufType::IQ4_NL,
                    table_data())
        .tensor("weight.1", {kDim, kRows}, engine::GgufType::IQ4_NL, table_data());
    misnamed.write(dir.path / "two.gguf");
    CHECK_THROWS(engine::NgramService::open(dir.path / "two.gguf", 0));
}

}  // namespace

int main() {
    test_open_and_info();
    test_lookup();
    test_pretouch_and_residency();
    test_errors();
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "all ngram service checks passed\n";
    return 0;
}
