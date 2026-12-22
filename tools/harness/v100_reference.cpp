// V100 reference stream for a golden entry, in the engine's output format.
//
// Runs llama.cpp on the same prompt and the golden continuation and records,
// for every continuation step, the top-k log-softmax distribution. The
// result is a hardware-matched oracle: the golden dataset was captured on a
// T4, so comparing an engine V100 build against it mixes kernel differences
// with cross-GPU differences. Feeding this file to tools/harness/compare.py
// (as an engine output) measures the T4-vs-V100 spread of llama.cpp itself,
// which is the noise floor any V100 kernel change should be judged against.
//
// Build (against an existing llama.cpp build tree):
//   c++ -O3 -std=c++17 tools/harness/v100_reference.cpp \
//       -I <llama.cpp>/include -I <llama.cpp>/ggml/include \
//       <llama-build>/src/libllama.a <llama-build>/ggml/src/libggml.a \
//       <llama-build>/ggml/src/libggml-cpu.a \
//       <llama-build>/ggml/src/ggml-cuda/libggml-cuda.a \
//       <llama-build>/ggml/src/libggml-base.a \
//       -L <cuda>/lib64 -lcudart -lcublas -lcublasLt -lgomp -lpthread -ldl -lm -lrt
//
// Usage:
//   v100_reference <model.gguf> <prompt.txt> <continuation.ids> <entry-id>
//                  <out.jsonl> [ctx] [top-k]

#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::string read_text(const char* path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    std::fprintf(stderr, "cannot open %s\n", path);
    std::exit(1);
  }
  std::ostringstream out;
  out << in.rdbuf();
  return out.str();
}

std::vector<llama_token> read_ids(const char* path) {
  std::ifstream in(path);
  std::vector<llama_token> ids;
  long long value = 0;
  while (in >> value) ids.push_back(static_cast<llama_token>(value));
  return ids;
}

void append_json_string(std::string& out, const std::string& value) {
  out += '"';
  for (const char c : value) {
    if (c == '"' || c == '\\') out += '\\';
    out += c;
  }
  out += '"';
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 6) {
    std::fprintf(stderr,
                 "usage: %s model.gguf prompt.txt continuation.ids entry-id "
                 "out.jsonl [ctx] [top-k]\n",
                 argv[0]);
    return 1;
  }
  const char* model_path = argv[1];
  const std::string prompt_arg = argv[2];
  const std::vector<llama_token> continuation = read_ids(argv[3]);
  const std::string entry_id = argv[4];
  const char* out_path = argv[5];
  const int ctx_size = argc > 6 ? std::atoi(argv[6]) : 0;
  const int top_k = argc > 7 ? std::atoi(argv[7]) : 20;
  if (continuation.empty()) {
    std::fprintf(stderr, "empty continuation\n");
    return 1;
  }

  llama_backend_init();
  llama_model_params mparams = llama_model_default_params();
  mparams.n_gpu_layers = 99;
  llama_model* model = llama_model_load_from_file(model_path, mparams);
  if (model == nullptr) {
    std::fprintf(stderr, "model load failed\n");
    return 1;
  }
  const llama_vocab* vocab = llama_model_get_vocab(model);

  // A `.ids` prompt is a whitespace-separated token id file (the golden's own
  // prompt_token_ids, which removes tokenizer differences); anything else is
  // tokenized as text with the model's BOS rule.
  std::vector<llama_token> prompt_ids;
  if (prompt_arg.size() > 4 && prompt_arg.compare(prompt_arg.size() - 4, 4, ".ids") == 0) {
    prompt_ids = read_ids(prompt_arg.c_str());
  } else {
    const std::string prompt = read_text(prompt_arg.c_str());
    prompt_ids.resize(prompt.size() + 2);
    const bool add_bos = llama_vocab_get_add_bos(vocab);
    const int32_t n_prompt = llama_tokenize(
        vocab, prompt.data(), static_cast<int32_t>(prompt.size()), prompt_ids.data(),
        static_cast<int32_t>(prompt_ids.size()), add_bos, true);
    if (n_prompt < 0) {
      std::fprintf(stderr, "tokenize failed: %d\n", n_prompt);
      return 1;
    }
    prompt_ids.resize(static_cast<std::size_t>(n_prompt));
  }
  if (prompt_ids.empty()) {
    std::fprintf(stderr, "empty prompt\n");
    return 1;
  }

  std::vector<llama_token> all = prompt_ids;
  all.insert(all.end(), continuation.begin(), continuation.end());
  const int n_tokens = static_cast<int>(all.size());

  llama_context_params cparams = llama_context_default_params();
  cparams.n_ctx = ctx_size > 0 ? static_cast<uint32_t>(ctx_size)
                              : static_cast<uint32_t>(n_tokens);
  cparams.n_batch = static_cast<uint32_t>(n_tokens);
  cparams.n_ubatch = static_cast<uint32_t>(std::min<int>(n_tokens, 512));
  cparams.type_k = GGML_TYPE_Q8_0;
  cparams.type_v = GGML_TYPE_Q8_0;
  cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
  cparams.no_perf = true;
  llama_context* ctx = llama_init_from_model(model, cparams);
  if (ctx == nullptr) {
    std::fprintf(stderr, "context creation failed\n");
    return 1;
  }

  std::vector<llama_pos> pos(all.size());
  std::iota(pos.begin(), pos.end(), 0);
  std::vector<int32_t> n_seq_id(all.size(), 1);
  llama_seq_id seq_zero = 0;
  std::vector<llama_seq_id*> seq_ids(all.size(), &seq_zero);
  std::vector<int8_t> logits(all.size(), 0);
  // Logits at position i predict token i+1: the last prompt token predicts
  // the first continuation token, and each continuation token predicts the
  // next one (the final token's prediction is not needed).
  for (std::size_t i = prompt_ids.size() - 1; i + 1 < all.size(); ++i) logits[i] = 1;

  llama_batch batch{};
  batch.n_tokens = n_tokens;
  batch.token = all.data();
  batch.pos = pos.data();
  batch.n_seq_id = n_seq_id.data();
  batch.seq_id = seq_ids.data();
  batch.logits = logits.data();
  if (llama_decode(ctx, batch) != 0) {
    std::fprintf(stderr, "decode failed\n");
    return 1;
  }

  const int n_vocab = llama_vocab_n_tokens(vocab);
  std::string out = "{\"id\": ";
  append_json_string(out, entry_id);
  // The reference replays the golden prompt and continuation, so its stream is
  // comparable position by position: mark it teacher-forced like the engine.
  out += ", \"teacher_forced\": true, \"generated_tokens\": [";
  bool first = true;
  for (std::size_t i = prompt_ids.size() - 1; i + 1 < all.size(); ++i) {
    const float* row = llama_get_logits_ith(ctx, static_cast<int32_t>(i));
    if (row == nullptr) continue;
    std::vector<int32_t> order(n_vocab);
    std::iota(order.begin(), order.end(), 0);
    const int k = std::min(top_k, n_vocab);
    std::partial_sort(order.begin(), order.begin() + k, order.end(),
                      [row](int32_t a, int32_t b) {
                        if (row[a] != row[b]) return row[a] > row[b];
                        return a < b;
                      });
    double peak = row[order[0]];
    double sum = 0.0;
    for (int t = 0; t < n_vocab; ++t) sum += std::exp(static_cast<double>(row[t]) - peak);
    const double logsumexp = peak + std::log(sum);

    if (!first) out += ", ";
    first = false;
    out += "{\"token_id\": ";
    out += std::to_string(order[0]);
    out += ", \"top_logprobs\": [";
    for (int j = 0; j < k; ++j) {
      if (j) out += ", ";
      out += "{\"token_id\": ";
      out += std::to_string(order[j]);
      out += ", \"logprob\": ";
      char buffer[64];
      std::snprintf(buffer, sizeof(buffer), "%.9g",
                    static_cast<double>(row[order[j]]) - logsumexp);
      out += buffer;
      out += "}";
    }
    out += "]}";
  }
  out += "]}\n";

  std::ofstream file(out_path, std::ios::binary);
  file << out;

  llama_free(ctx);
  llama_model_free(model);
  llama_backend_free();
  return 0;
}
