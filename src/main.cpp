#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "api/json.h"
#include "config/engine_config.h"
#include "engine/engine.h"
#include "tokenizer/tokenizer.h"

namespace {

struct CliOptions {
    bool has_prompt = false;
    std::string prompt;
    std::vector<engine::TokenId> token_ids;
    std::uint32_t max_new_tokens = 64;
    std::filesystem::path golden;
    std::vector<std::string> suites;
    std::string golden_entry;
    std::filesystem::path output;
    std::uint32_t top_k = 20;
    bool teacher_forced = false;
    bool help = false;
};

constexpr std::string_view kUsage = R"(usage: engine [engine options] [run mode]

Run modes:
  (none)                       serve the OpenAI-compatible API
  --prompt TEXT                tokenize TEXT, generate, print the completion
  --tokens 1,2,3               same with explicit token ids
  --golden DIR                 replay the golden dataset in DIR and emit
                               engine output JSONL for compare_golden
  --golden-suite NAME          restrict --golden to a suite (repeatable)
  --golden-entry ID            replay only one golden entry
  --teacher-forced             replay each golden entry's recorded tokens as a
                               fixed continuation, comparing per-position
                               distributions instead of the greedy stream
  --output FILE                write the JSONL report to FILE (default stdout)
  --max-new-tokens N           generation cap (default 64; golden entries use
                               their recorded n_predict_requested)
  --top-k-logprobs N           top-k log-probabilities per token (default 20)

Engine options (--model, --ngram, --kv-tier, --host-pool-bytes, ...) are
documented in src/config/engine_config.h; --help lists this summary.
)";

std::string take_value(int argc, char** argv, int& index, std::string_view name) {
    const std::string argument = argv[index];
    const std::string prefix = "--" + std::string(name) + "=";
    if (argument.starts_with(prefix)) return argument.substr(prefix.size());
    if (index + 1 >= argc)
        throw std::runtime_error("missing value for --" + std::string(name));
    return argv[++index];
}

bool matches(std::string_view argument, std::string_view name) {
    return argument == "--" + std::string(name) ||
           argument.starts_with("--" + std::string(name) + "=");
}

std::vector<engine::TokenId> parse_token_ids(std::string_view text) {
    std::vector<engine::TokenId> tokens;
    std::size_t start = 0;
    while (start <= text.size()) {
        const std::size_t comma = text.find(',', start);
        const std::string_view piece =
            text.substr(start, comma == std::string_view::npos ? std::string_view::npos
                                                               : comma - start);
        if (!piece.empty()) tokens.push_back(static_cast<engine::TokenId>(std::stol(std::string(piece))));
        if (comma == std::string_view::npos) break;
        start = comma + 1;
    }
    return tokens;
}

CliOptions parse_cli(int argc, char** argv, std::vector<std::string>& passthrough) {
    CliOptions options;
    for (int i = 1; i < argc; ++i) {
        const std::string_view argument = argv[i];
        if (matches(argument, "prompt")) {
            options.prompt = take_value(argc, argv, i, "prompt");
            options.has_prompt = true;
        } else if (matches(argument, "tokens")) {
            options.token_ids = parse_token_ids(take_value(argc, argv, i, "tokens"));
            options.has_prompt = true;
        } else if (matches(argument, "max-new-tokens")) {
            options.max_new_tokens = static_cast<std::uint32_t>(
                std::stoul(take_value(argc, argv, i, "max-new-tokens")));
        } else if (matches(argument, "golden")) {
            options.golden = take_value(argc, argv, i, "golden");
        } else if (matches(argument, "golden-suite")) {
            options.suites.push_back(take_value(argc, argv, i, "golden-suite"));
        } else if (matches(argument, "golden-entry")) {
            options.golden_entry = take_value(argc, argv, i, "golden-entry");
        } else if (argument == "--teacher-forced") {
            options.teacher_forced = true;
        } else if (matches(argument, "output")) {
            options.output = take_value(argc, argv, i, "output");
        } else if (matches(argument, "top-k-logprobs")) {
            options.top_k = static_cast<std::uint32_t>(
                std::stoul(take_value(argc, argv, i, "top-k-logprobs")));
        } else if (argument == "--help" || argument == "-h") {
            options.help = true;
        } else {
            passthrough.emplace_back(argument);
        }
    }
    return options;
}

std::string read_text_file(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path.string());
    std::ostringstream contents;
    contents << in.rdbuf();
    return contents.str();
}

std::vector<std::pair<engine::TokenId, float>> log_softmax(
    const std::vector<float>& logits) {
    std::vector<std::pair<engine::TokenId, float>> distribution;
    if (logits.empty()) return distribution;
    const float peak = *std::max_element(logits.begin(), logits.end());
    double total = 0.0;
    for (const float value : logits) total += std::exp(static_cast<double>(value - peak));
    const auto logsumexp = static_cast<float>(peak + std::log(total));
    distribution.reserve(logits.size());
    for (std::size_t i = 0; i < logits.size(); ++i)
        distribution.emplace_back(static_cast<engine::TokenId>(i), logits[i] - logsumexp);
    return distribution;
}

engine::TokenId argmax(const std::vector<float>& logits) {
    engine::TokenId best = -1;
    float best_value = -std::numeric_limits<float>::infinity();
    for (std::size_t i = 0; i < logits.size(); ++i) {
        if (logits[i] > best_value) {
            best_value = logits[i];
            best = static_cast<engine::TokenId>(i);
        }
    }
    return best;
}

engine::JsonValue token_record(const std::vector<float>& logits,
                               engine::TokenId token,
                               std::uint32_t top_k) {
    std::map<std::string, engine::JsonValue> record;
    record["token_id"] = engine::JsonValue::number(token);
    if (logits.empty()) return engine::JsonValue::object(std::move(record));

    const auto distribution = log_softmax(logits);
    auto ranked = distribution;
    std::partial_sort(ranked.begin(),
                      ranked.begin() + static_cast<long>(std::min<std::size_t>(
                          top_k, ranked.size())),
                      ranked.end(),
                      [](const auto& a, const auto& b) { return a.second > b.second; });
    ranked.resize(std::min<std::size_t>(top_k, ranked.size()));
    std::vector<engine::JsonValue> top;
    top.reserve(ranked.size());
    for (const auto& [candidate, logprob] : ranked) {
        top.push_back(engine::JsonValue::object({
            {"token_id", engine::JsonValue::number(candidate)},
            {"logprob", engine::JsonValue::number(logprob)},
        }));
    }
    if (token >= 0 && static_cast<std::size_t>(token) < distribution.size())
        record["logprob"] = engine::JsonValue::number(distribution[token].second);
    record["top_logprobs"] = engine::JsonValue::array(std::move(top));
    return engine::JsonValue::object(std::move(record));
}

engine::JsonValue engine_output_record(const std::string& id,
                                       const engine::GenerationTrace& trace,
                                       std::uint32_t top_k) {
    std::vector<engine::JsonValue> tokens;
    tokens.reserve(trace.tokens.size());
    for (std::size_t i = 0; i < trace.tokens.size(); ++i) {
        const std::vector<float> empty;
        tokens.push_back(token_record(i < trace.logits.size() ? trace.logits[i] : empty,
                                      trace.tokens[i], top_k));
    }
    return engine::JsonValue::object({
        {"id", engine::JsonValue::string(id)},
        {"generated_tokens", engine::JsonValue::array(std::move(tokens))},
    });
}

// One record per position that predicted a forced token: token_id is the
// model's own greedy choice given the golden prefix, so top-1 still measures
// prediction accuracy while the stream can never leave the golden context.
engine::JsonValue teacher_forced_output_record(const std::string& id,
                                               const engine::GenerationTrace& trace,
                                               std::uint32_t top_k) {
    std::vector<engine::JsonValue> tokens;
    tokens.reserve(trace.tokens.size());
    for (std::size_t i = 0; i < trace.tokens.size(); ++i) {
        const std::vector<float> empty;
        const std::vector<float>& logits = i < trace.logits.size() ? trace.logits[i] : empty;
        const engine::TokenId token = logits.empty() ? trace.tokens[i] : argmax(logits);
        tokens.push_back(token_record(logits, token, top_k));
    }
    return engine::JsonValue::object({
        {"id", engine::JsonValue::string(id)},
        {"teacher_forced", engine::JsonValue::boolean(true)},
        {"generated_tokens", engine::JsonValue::array(std::move(tokens))},
    });
}

int run_prompt(engine::Engine& engine, const CliOptions& options) {
    engine.initialize();
    std::vector<engine::TokenId> prompt = options.token_ids;
    if (prompt.empty()) prompt = engine.tokenizer().encode(options.prompt);
    if (prompt.empty()) throw std::runtime_error("prompt tokenized to nothing");
    const engine::GenerationTrace trace = engine.generate(prompt, options.max_new_tokens);
    std::cout << engine.tokenizer().decode(trace.tokens) << "\n";
    return 0;
}

int run_golden(engine::Engine& engine, const CliOptions& options) {
    engine.initialize();
    const engine::JsonValue manifest =
        engine::parse_json(read_text_file(options.golden / "manifest.json"));
    const engine::JsonValue* version = manifest.find("format_version");
    if (version == nullptr || version->as_number() != 1)
        throw std::runtime_error("unsupported golden format version");

    std::ofstream file;
    std::ostream* out = &std::cout;
    if (!options.output.empty()) {
        file.open(options.output);
        if (!file) throw std::runtime_error("cannot write " + options.output.string());
        out = &file;
    }

    for (const auto& [suite, info] : manifest.at("suites").as_object()) {
        if (!options.suites.empty() &&
            std::find(options.suites.begin(), options.suites.end(), suite) ==
                options.suites.end())
            continue;
        std::istringstream lines(
            read_text_file(options.golden / info.at("file").as_string()));
        std::string line;
        while (std::getline(lines, line)) {
            if (line.empty()) continue;
            const engine::JsonValue record = engine::parse_json(line);
            if (!options.golden_entry.empty() &&
                record.at("id").as_string() != options.golden_entry)
                continue;
            std::vector<engine::TokenId> prompt;
            for (const engine::JsonValue& id : record.at("prompt_token_ids").as_array())
                prompt.push_back(static_cast<engine::TokenId>(id.as_number()));

            if (options.teacher_forced) {
                std::vector<engine::TokenId> continuation;
                if (const engine::JsonValue* recorded = record.find("generated_tokens");
                    recorded != nullptr && !recorded->is_null()) {
                    for (const engine::JsonValue& token : recorded->as_array())
                        continuation.push_back(static_cast<engine::TokenId>(
                            token.at("token_id").as_number()));
                }
                if (continuation.empty())
                    throw std::runtime_error("golden entry " +
                                             record.at("id").as_string() +
                                             " has no recorded continuation");
                const engine::GenerationTrace trace =
                    engine.generate_forced(prompt, continuation);
                *out << engine::to_json(teacher_forced_output_record(
                             record.at("id").as_string(), trace, options.top_k))
                     << "\n";
                out->flush();
                continue;
            }

            std::uint32_t max_tokens = options.max_new_tokens;
            if (const engine::JsonValue* recorded = record.find("n_predict_requested");
                recorded != nullptr && !recorded->is_null() && recorded->as_number() > 0)
                max_tokens = static_cast<std::uint32_t>(recorded->as_number());

            const engine::GenerationTrace trace = engine.generate(prompt, max_tokens);
            *out << engine::to_json(engine_output_record(record.at("id").as_string(),
                                                         trace, options.top_k))
                 << "\n";
            out->flush();
        }
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::vector<std::string> passthrough;
        const CliOptions options = parse_cli(argc, argv, passthrough);
        if (options.help) {
            std::cout << kUsage;
            return 0;
        }

        std::vector<const char*> config_argv{argv[0]};
        for (const std::string& argument : passthrough) config_argv.push_back(argument.c_str());
        engine::EngineConfig config =
            engine::load_config(static_cast<int>(config_argv.size()), config_argv.data());

        engine::Engine instance(std::move(config));
        if (!options.golden.empty()) return run_golden(instance, options);
        if (options.has_prompt) return run_prompt(instance, options);
        return instance.run();
    } catch (const std::exception& error) {
        std::cerr << "engine: " << error.what() << "\n";
        return 1;
    }
}
