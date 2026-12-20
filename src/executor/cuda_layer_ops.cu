// CUDA implementation of the executor's LayerOps: embedding, GDN and QSA
// layers, MoE FFN and the LM head. Every weight comes from the GGUF inventory
// resolved by build_cuda_model_plan(); activations live in one scratch block
// per backend instance. Phase-1 semantics: one token at a time through the
// projections, stream-synchronized between layers.

#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "executor/cuda_layer_ops.h"
#include "kernels/gdn_ops.h"
#include "kernels/quant_types.h"
#include "kernels/sparse_attention_paged.h"
#include "kv/block_manager.h"
#include "state/gdn_state_pool.h"

namespace engine {
namespace {

constexpr int kThreads = 256;

#define CUDA_CHECK(expr)                                                       \
  do {                                                                         \
    const cudaError_t error_ = (expr);                                          \
    if (error_ != cudaSuccess) {                                                \
      throw std::runtime_error(std::string("cuda backend: ") +                  \
                               cudaGetErrorString(error_) + " at " + __FILE__ + \
                               ":" + std::to_string(__LINE__));                 \
    }                                                                          \
  } while (0)

__global__ void rmsnorm_kernel(float* out, const float* x, const float* weight,
                              int n, float epsilon) {
  __shared__ float reduction[kThreads];
  float sum = 0.0f;
  for (int i = threadIdx.x; i < n; i += blockDim.x) sum += x[i] * x[i];
  reduction[threadIdx.x] = sum;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride) reduction[threadIdx.x] += reduction[threadIdx.x + stride];
    __syncthreads();
  }
  const float scale = rsqrtf(reduction[0] / static_cast<float>(n) + epsilon);
  for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = x[i] * scale * weight[i];
}

__global__ void add_kernel(float* x, const float* y, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
    x[i] += y[i];
}

__global__ void add_scaled_kernel(float* x, const float* y, float scale, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
    x[i] += scale * y[i];
}

__global__ void silu_mul_kernel(float* gate, const float* up, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
    const float value = gate[i];
    gate[i] = value / (1.0f + expf(-value)) * up[i];
  }
}

template <typename Block>
__global__ void dequantize_row_kernel(const Block* blocks, float* out, int elements) {
  constexpr int kElements = static_cast<int>(BlockTraits<Block>::kElements);
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < elements;
       i += blockDim.x * gridDim.x)
    out[i] = block_element(blocks[i / kElements], i % kElements);
}

void launch_dequantize_row(GgufType type, const std::uint8_t* source, float* out,
                           int elements, cudaStream_t stream) {
  const int blocks = (elements + 255) / 256;
  switch (type) {
    case GgufType::Q4_0:
      dequantize_row_kernel<BlockQ4_0><<<blocks, 256, 0, stream>>>(
          reinterpret_cast<const BlockQ4_0*>(source), out, elements);
      return;
    case GgufType::Q4_1:
      dequantize_row_kernel<BlockQ4_1><<<blocks, 256, 0, stream>>>(
          reinterpret_cast<const BlockQ4_1*>(source), out, elements);
      return;
    case GgufType::Q5_0:
      dequantize_row_kernel<BlockQ5_0><<<blocks, 256, 0, stream>>>(
          reinterpret_cast<const BlockQ5_0*>(source), out, elements);
      return;
    case GgufType::Q5_1:
      dequantize_row_kernel<BlockQ5_1><<<blocks, 256, 0, stream>>>(
          reinterpret_cast<const BlockQ5_1*>(source), out, elements);
      return;
    case GgufType::Q8_0:
      dequantize_row_kernel<BlockQ8_0><<<blocks, 256, 0, stream>>>(
          reinterpret_cast<const BlockQ8_0*>(source), out, elements);
      return;
    case GgufType::IQ4_NL:
      dequantize_row_kernel<BlockIQ4Nl><<<blocks, 256, 0, stream>>>(
          reinterpret_cast<const BlockIQ4Nl*>(source), out, elements);
      return;
    default:
      throw std::invalid_argument("cuda backend: unsupported embedding type " +
                                  std::string(to_string(type)));
  }
}

// Rotary embedding over half-split head pairs (GPT-NeoX style).
__global__ void rope_kernel(float* data, int heads, int head_dim, int position,
                            float theta) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int pairs_per_head = head_dim / 2;
  if (index >= heads * pairs_per_head) return;
  const int head = index / pairs_per_head;
  const int pair = index % pairs_per_head;
  const float frequency =
      powf(theta, -2.0f * static_cast<float>(pair) / static_cast<float>(head_dim));
  const float angle = static_cast<float>(position) * frequency;
  const float cosine = cosf(angle);
  const float sine = sinf(angle);
  float* base = data + static_cast<std::int64_t>(head) * head_dim;
  const float x0 = base[pair];
  const float x1 = base[pair + pairs_per_head];
  base[pair] = x0 * cosine - x1 * sine;
  base[pair + pairs_per_head] = x0 * sine + x1 * cosine;
}

__global__ void router_topk_kernel(const float* logits, int n_experts, int top_k,
                                   std::uint32_t* ids, float* scales) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  extern __shared__ float scratch[];
  float peak = -CUDART_INF_F;
  for (int i = 0; i < n_experts; ++i) {
    scratch[i] = logits[i];
    peak = fmaxf(peak, logits[i]);
  }
  float total = 0.0f;
  for (int i = 0; i < n_experts; ++i) total += expf(logits[i] - peak);
  for (int slot = 0; slot < top_k; ++slot) {
    int best = 0;
    float best_value = -CUDART_INF_F;
    for (int i = 0; i < n_experts; ++i) {
      if (scratch[i] <= best_value) continue;
      best_value = scratch[i];
      best = i;
    }
    ids[slot] = static_cast<std::uint32_t>(best);
    scales[slot] = expf(best_value - peak) / total;
    scratch[best] = -CUDART_INF_F;
  }
}

__global__ void gdn_gates_kernel(const float* a, const float* beta_raw,
                                 float* beta, float* decay, int heads) {
  const int head = blockIdx.x * blockDim.x + threadIdx.x;
  if (head >= heads) return;
  const float a_value = a[head];
  decay[head] = expf(-log1pf(expf(a_value)));  // exp(-softplus(a))
  beta[head] = 1.0f / (1.0f + expf(-beta_raw[head]));
}

__global__ void gdn_output_kernel(const float* state, const float* q, float* out,
                                  int heads, int dk, int dv) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= heads * dv) return;
  const int head = index / dv;
  const int column = index % dv;
  const float* matrix = state + static_cast<std::int64_t>(head) * dk * dv;
  float sum = 0.0f;
  for (int i = 0; i < dk; ++i) sum += q[head * dk + i] * matrix[i * dv + column];
  out[index] = sum;
}

__global__ void kv_append_kernel(std::uint8_t* block, int token_in_block,
                                 const float* k, const float* v, int kv_dim) {
  float* row = reinterpret_cast<float*>(block) +
               static_cast<std::int64_t>(token_in_block) * 2 * kv_dim;
  for (int i = threadIdx.x; i < kv_dim; i += blockDim.x) {
    row[i] = k[i];
    row[kv_dim + i] = v[i];
  }
}

__global__ void indexer_scores_paged_kernel(
    const float* indexer_q, const BlockTableEntry* table, const float* gpu_pool,
    const float* host_pool, std::uint64_t block_floats, int n_blocks, int q_heads,
    int dim, int kv_row_floats, float scale, float* scores) {
  const int block = blockIdx.x;
  if (block >= n_blocks) return;

  __shared__ float reduction[kThreads];
  float best = -CUDART_INF_F;
  for (int t = 0; t < static_cast<int>(kIndexerBlockTokens); ++t) {
    const int token = block * static_cast<int>(kIndexerBlockTokens) + t;
    const BlockTableEntry entry = table[token / static_cast<int>(kPhysicalBlockTokens)];
    const float* base = entry.tier == BlockTier::Gpu ? gpu_pool : host_pool;
    const float* row = base + entry.physical_slot * block_floats +
                       static_cast<std::int64_t>(token % kPhysicalBlockTokens) *
                           kv_row_floats;
    float dot = 0.0f;
    for (int head = 0; head < q_heads; ++head) {
      float head_dot = 0.0f;
      for (int d = threadIdx.x; d < dim; d += blockDim.x)
        head_dot += indexer_q[head * dim + d] * row[d];
      reduction[threadIdx.x] = head_dot;
      __syncthreads();
      for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) reduction[threadIdx.x] += reduction[threadIdx.x + stride];
        __syncthreads();
      }
      dot += reduction[0];
      __syncthreads();
    }
    best = fmaxf(best, dot * scale);
  }
  if (threadIdx.x == 0) scores[block] = best;
}

}  // namespace

class CudaLayerOps final : public LayerOps {
 public:
  CudaLayerOps(CudaModelPlan plan, GdnStatePool& state_pool, BlockManager& blocks,
               PagedKvLayout layout)
      : plan_(std::move(plan)),
        state_pool_(state_pool),
        blocks_(blocks),
        layout_(layout) {
    CUDA_CHECK(cudaStreamCreate(&stream_));
    allocate_scratch();
  }

  ~CudaLayerOps() override {
    if (stream_ != nullptr) cudaStreamDestroy(stream_);
    if (scratch_ != nullptr) cudaFree(scratch_);
    if (x_ != nullptr) cudaFree(x_);
    if (scores_ != nullptr) cudaFree(scores_);
  }

  CudaLayerOps(const CudaLayerOps&) = delete;
  CudaLayerOps& operator=(const CudaLayerOps&) = delete;

  void gdn_layer(LayerContext& ctx) override;
  std::vector<IndexerSelection> qsa_layer(LayerContext& ctx) override;
  void moe(LayerContext& ctx) override;
  void lm_head(Sequence& seq, TokenId last_token, std::vector<float>& logits) override;

 private:
  void allocate_scratch();
  void ensure_x(std::uint32_t tokens);
  void ensure_scores(std::uint32_t blocks);

  void rmsnorm(float* out, const float* x, const WeightBinding& weight);
  void matvec(const WeightBinding& weight, const float* x, float* y);
  void embed(TokenId token, float* out);
  void seed_residual(std::span<const TokenId> tokens);
  void append_kv(LayerId layer, Sequence& seq, const float* k, const float* v,
                 std::uint32_t position);
  IndexerSelection select_blocks(LayerId layer, std::uint32_t seq_len, Sequence& seq);
  void run_moe(const CudaMoePlan& moe, const float* x);

  CudaModelPlan plan_;
  GdnStatePool& state_pool_;
  BlockManager& blocks_;
  PagedKvLayout layout_;
  cudaStream_t stream_ = nullptr;

  float* scratch_ = nullptr;

  float* h_ = nullptr;
  float* projected_ = nullptr;
  float* q_ = nullptr;
  float* k_ = nullptr;
  float* v_ = nullptr;
  float* indexer_q_ = nullptr;
  float* attn_out_ = nullptr;
  float* gdn_input_ = nullptr;
  float* gdn_out_ = nullptr;
  float* router_ = nullptr;
  std::uint32_t* expert_ids_ = nullptr;
  float* expert_scales_ = nullptr;
  float* moe_out_ = nullptr;
  float* shared_gate_ = nullptr;
  float* shared_up_ = nullptr;
  float* shared_out_ = nullptr;
  float* expert_gate_ = nullptr;
  float* expert_up_ = nullptr;
  float* expert_down_ = nullptr;
  float* logits_ = nullptr;
  float* beta_ = nullptr;
  float* decay_ = nullptr;

  float* x_ = nullptr;
  std::uint32_t x_capacity_ = 0;
  float* scores_ = nullptr;
  std::uint32_t scores_capacity_ = 0;
  std::uint32_t tokens_in_step_ = 1;
  std::vector<std::uint32_t> host_ids_;
  std::vector<float> host_scales_;
  std::vector<float> host_scores_;
};

void CudaLayerOps::allocate_scratch() {
  const std::uint32_t hidden = plan_.hidden_dim;
  const std::uint32_t q_dim = plan_.q_dim();
  const std::uint32_t kv_dim = plan_.kv_dim();
  const std::uint32_t gdn_v = plan_.gdn_v_dim();
  const std::uint32_t indexer = plan_.indexer_heads * plan_.indexer_dim;
  const std::uint32_t experts = plan_.n_experts;
  const std::uint32_t top_k = plan_.top_k;
  const std::uint32_t expert_ff = plan_.expert_ff;
  const std::uint32_t shared_ff = plan_.shared_ff;
  const std::uint32_t vocab = plan_.vocab_size;
  const std::uint32_t heads = plan_.gdn_heads;

  const std::uint64_t counts[] = {
      hidden,                                         // h
      hidden,                                         // projected
      q_dim,                                          // q
      kv_dim,                                         // k
      kv_dim,                                         // v
      static_cast<std::uint64_t>(indexer),             // indexer q
      q_dim,                                          // attention out
      static_cast<std::uint64_t>(heads) *
          (plan_.gdn_dim_k + plan_.gdn_dim_v + 2),     // gdn input
      gdn_v,                                          // gdn out
      experts,                                        // router
      top_k,                                          // expert ids
      top_k,                                          // expert scales
      hidden,                                         // moe out
      shared_ff,                                      // shared gate
      shared_ff,                                      // shared up
      hidden,                                         // shared out
      expert_ff,                                      // expert gate
      expert_ff,                                      // expert up
      hidden,                                         // expert down
      vocab,                                          // logits
      heads,                                          // beta
      heads,                                          // decay
  };
  std::uint64_t total = 0;
  for (const std::uint64_t count : counts) total += count;

  CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&scratch_), total * sizeof(float)));
  float* cursor = scratch_;
  const auto carve = [&cursor](std::uint64_t count) {
    float* result = cursor;
    cursor += count;
    return result;
  };
  h_ = carve(hidden);
  projected_ = carve(hidden);
  q_ = carve(q_dim);
  k_ = carve(kv_dim);
  v_ = carve(kv_dim);
  indexer_q_ = carve(indexer);
  attn_out_ = carve(q_dim);
  gdn_input_ = carve(heads * (plan_.gdn_dim_k + plan_.gdn_dim_v + 2));
  gdn_out_ = carve(gdn_v);
  router_ = carve(experts);
  expert_ids_ = reinterpret_cast<std::uint32_t*>(carve(top_k));
  expert_scales_ = carve(top_k);
  moe_out_ = carve(hidden);
  shared_gate_ = carve(shared_ff);
  shared_up_ = carve(shared_ff);
  shared_out_ = carve(hidden);
  expert_gate_ = carve(expert_ff);
  expert_up_ = carve(expert_ff);
  expert_down_ = carve(hidden);
  logits_ = carve(vocab);
  beta_ = carve(heads);
  decay_ = carve(heads);

  host_ids_.resize(top_k);
  host_scales_.resize(top_k);
  ensure_x(1);
}

void CudaLayerOps::ensure_x(std::uint32_t tokens) {
  if (tokens <= x_capacity_) return;
  if (x_ != nullptr) cudaFree(x_);
  x_capacity_ = tokens;
  CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&x_),
                        static_cast<std::size_t>(tokens) * plan_.hidden_dim *
                            sizeof(float)));
}

void CudaLayerOps::ensure_scores(std::uint32_t blocks) {
  if (blocks <= scores_capacity_) return;
  if (scores_ != nullptr) cudaFree(scores_);
  scores_capacity_ = blocks;
  CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&scores_), blocks * sizeof(float)));
}

void CudaLayerOps::rmsnorm(float* out, const float* x, const WeightBinding& weight) {
  const auto* scale = reinterpret_cast<const float*>(weight.tensor->data);
  rmsnorm_kernel<<<1, kThreads, 0, stream_>>>(out, x, scale,
                                             static_cast<int>(plan_.hidden_dim),
                                             plan_.rms_epsilon);
}

void CudaLayerOps::matvec(const WeightBinding& weight, const float* x, float* y) {
  launch_matvec(*weight.tensor, x, y, stream_);
}

void CudaLayerOps::embed(TokenId token, float* out) {
  if (token < 0 || static_cast<std::uint64_t>(token) >= plan_.token_embd.rows)
    throw std::out_of_range("cuda backend: token id out of range");
  const std::uint64_t row_bytes =
      quantized_row_bytes(plan_.token_embd.tensor->quant_type, plan_.token_embd.cols);
  const std::uint8_t* row =
      plan_.token_embd.tensor->data + static_cast<std::uint64_t>(token) * row_bytes;
  launch_dequantize_row(plan_.token_embd.tensor->quant_type, row, out,
                        static_cast<int>(plan_.hidden_dim), stream_);
}

void CudaLayerOps::seed_residual(std::span<const TokenId> tokens) {
  ensure_x(static_cast<std::uint32_t>(tokens.size()));
  for (std::size_t i = 0; i < tokens.size(); ++i)
    embed(tokens[i], x_ + i * plan_.hidden_dim);
}

void CudaLayerOps::append_kv(LayerId layer, Sequence& seq, const float* k,
                             const float* v, std::uint32_t position) {
  const LogicalBlockId logical = logical_block_for_token(position);
  BlockTableEntry* entry = blocks_.alloc_block(seq.id, layer, logical);
  if (entry == nullptr) throw std::runtime_error("cuda backend: KV pool exhausted");

  std::uint8_t* block = nullptr;
  if (entry->tier == BlockTier::Gpu) {
    block = layout_.gpu_pool + entry->physical_slot * layout_.gpu_block_bytes;
  } else if (entry->tier == BlockTier::Host && layout_.host_pool != nullptr) {
    block = layout_.host_pool + entry->physical_slot * layout_.host_block_bytes;
  }
  if (block == nullptr)
    throw std::runtime_error("cuda backend: KV block is not addressable");
  kv_append_kernel<<<1, 128, 0, stream_>>>(
      block, static_cast<int>(position % kPhysicalBlockTokens), k, v,
      static_cast<int>(plan_.kv_dim()));
}

IndexerSelection CudaLayerOps::select_blocks(LayerId layer, std::uint32_t seq_len,
                                             Sequence& seq) {
  IndexerSelection selection;
  selection.layer = layer;
  if (seq_len == 0) return selection;
  const IndexerBlockId partial = indexer_block_for_token(seq_len - 1);
  selection.partial_block = partial;
  const std::uint32_t n_blocks = partial;
  if (n_blocks == 0) return selection;

  ensure_scores(n_blocks);
  const std::span<BlockTableEntry> table = blocks_.block_table(seq.id, layer);
  const float scale = 1.0f / std::sqrt(static_cast<float>(plan_.indexer_dim));
  indexer_scores_paged_kernel<<<n_blocks, 128, 0, stream_>>>(
      indexer_q_, table.data(), reinterpret_cast<const float*>(layout_.gpu_pool),
      reinterpret_cast<const float*>(layout_.host_pool),
      layout_.gpu_block_bytes / sizeof(float), static_cast<int>(n_blocks),
      static_cast<int>(plan_.indexer_heads), static_cast<int>(plan_.indexer_dim),
      static_cast<int>(2 * plan_.kv_dim()), scale, scores_);

  host_scores_.assign(n_blocks, 0.0f);
  CUDA_CHECK(cudaMemcpyAsync(host_scores_.data(), scores_, n_blocks * sizeof(float),
                             cudaMemcpyDeviceToHost, stream_));
  CUDA_CHECK(cudaStreamSynchronize(stream_));

  std::vector<std::uint32_t> order(n_blocks);
  for (std::uint32_t i = 0; i < n_blocks; ++i) order[i] = i;
  std::sort(order.begin(), order.end(), [this](std::uint32_t a, std::uint32_t b) {
    if (host_scores_[a] != host_scores_[b]) return host_scores_[a] > host_scores_[b];
    return a < b;
  });
  const std::size_t keep = std::min<std::size_t>(kTopIndexerBlocks, order.size());
  selection.block_ids.reserve(keep);
  for (std::size_t i = 0; i < keep; ++i)
    selection.block_ids.push_back(static_cast<IndexerBlockId>(order[i]));
  return selection;
}

void CudaLayerOps::gdn_layer(LayerContext& ctx) {
  const CudaLayerPlan& layer = plan_.layer(ctx.layer);
  tokens_in_step_ = static_cast<std::uint32_t>(ctx.tokens.size());
  if (ctx.layer == 0) seed_residual(ctx.tokens);

  GdnStateHandle handle = ctx.seq.gdn_handle;
  if (!handle.valid()) {
    handle = state_pool_.alloc(ctx.seq.id);
    if (!handle.valid()) throw std::runtime_error("cuda backend: GDN state pool exhausted");
    ctx.seq.gdn_handle = handle;
  }
  std::uint8_t* state = state_pool_.state_ptr(handle);
  const std::uint64_t offset = state_pool_.layout().offset_of(ctx.layer).value_or(0);
  const GdnLayerLayout* layer_layout = state_pool_.layout().find_layer(ctx.layer);
  if (layer_layout == nullptr) throw std::runtime_error("cuda backend: missing GDN layout");

  for (std::size_t t = 0; t < ctx.tokens.size(); ++t) {
    float* x = x_ + t * plan_.hidden_dim;
    rmsnorm(h_, x, layer.attn_norm);
    matvec(layer.gdn.wq, h_, q_);
    matvec(layer.gdn.wk, h_, k_);
    matvec(layer.gdn.wv, h_, v_);
    matvec(layer.gdn.beta, h_, beta_);

    const std::uint32_t heads = plan_.gdn_heads;
    const std::uint32_t dk = plan_.gdn_dim_k;
    const std::uint32_t dv = plan_.gdn_dim_v;
    gdn_gates_kernel<<<(heads + 31) / 32, 32, 0, stream_>>>(
        reinterpret_cast<const float*>(layer.gdn.a.tensor->data), beta_, beta_,
        decay_, static_cast<int>(heads));

    CUDA_CHECK(cudaMemcpyAsync(gdn_input_, k_, heads * dk * sizeof(float),
                               cudaMemcpyDeviceToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(gdn_input_ + heads * dk, v_, heads * dv * sizeof(float),
                               cudaMemcpyDeviceToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(gdn_input_ + heads * (dk + dv), beta_, heads * sizeof(float),
                               cudaMemcpyDeviceToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(gdn_input_ + heads * (dk + dv) + heads, decay_,
                               heads * sizeof(float), cudaMemcpyDeviceToDevice, stream_));

    gdn_layer_step(*layer_layout, offset, state, gdn_input_, stream_);
    gdn_output_kernel<<<(heads * dv + 127) / 128, 128, 0, stream_>>>(
        reinterpret_cast<const float*>(state) + offset / sizeof(float), q_, gdn_out_,
        static_cast<int>(heads), static_cast<int>(dk), static_cast<int>(dv));
    matvec(layer.gdn.wout, gdn_out_, projected_);
    add_kernel<<<1, kThreads, 0, stream_>>>(x, projected_,
                                           static_cast<int>(plan_.hidden_dim));
  }
  CUDA_CHECK(cudaStreamSynchronize(stream_));
}

std::vector<IndexerSelection> CudaLayerOps::qsa_layer(LayerContext& ctx) {
  const CudaLayerPlan& layer = plan_.layer(ctx.layer);
  tokens_in_step_ = static_cast<std::uint32_t>(ctx.tokens.size());
  if (ctx.layer == 0) seed_residual(ctx.tokens);

  std::vector<IndexerSelection> selections;
  selections.reserve(ctx.tokens.size());
  for (std::size_t t = 0; t < ctx.tokens.size(); ++t) {
    const std::uint32_t position = ctx.seq.num_tokens + static_cast<std::uint32_t>(t);
    float* x = x_ + t * plan_.hidden_dim;
    rmsnorm(h_, x, layer.attn_norm);
    matvec(layer.attention.wq, h_, q_);
    matvec(layer.attention.wk, h_, k_);
    matvec(layer.attention.wv, h_, v_);
    matvec(layer.attention.indexer_q, h_, indexer_q_);

    const int rope_blocks_q = static_cast<int>(
        (plan_.q_heads * (plan_.head_dim / 2) + 127) / 128);
    const int rope_blocks_k = static_cast<int>(
        (plan_.kv_heads * (plan_.head_dim / 2) + 127) / 128);
    rope_kernel<<<rope_blocks_q, 128, 0, stream_>>>(q_, static_cast<int>(plan_.q_heads),
                                                   static_cast<int>(plan_.head_dim),
                                                   static_cast<int>(position),
                                                   plan_.rope_theta);
    rope_kernel<<<rope_blocks_k, 128, 0, stream_>>>(k_, static_cast<int>(plan_.kv_heads),
                                                   static_cast<int>(plan_.head_dim),
                                                   static_cast<int>(position),
                                                   plan_.rope_theta);

    append_kv(ctx.layer, ctx.seq, k_, v_, position);
    const std::uint32_t seq_len = position + 1;
    IndexerSelection selection = select_blocks(ctx.layer, seq_len, ctx.seq);

    const std::span<BlockTableEntry> table = blocks_.block_table(ctx.seq.id, ctx.layer);
    paged_sparse_attn(q_, table.data(), static_cast<std::uint32_t>(table.size()),
                      selection, reinterpret_cast<const float*>(layout_.gpu_pool),
                      reinterpret_cast<const float*>(layout_.host_pool),
                      layout_.gpu_block_bytes, seq_len, plan_.q_heads, plan_.kv_heads,
                      plan_.head_dim, attn_out_, stream_);
    matvec(layer.attention.wo, attn_out_, projected_);
    add_kernel<<<1, kThreads, 0, stream_>>>(x, projected_,
                                           static_cast<int>(plan_.hidden_dim));
    selections.push_back(std::move(selection));
  }
  CUDA_CHECK(cudaStreamSynchronize(stream_));
  return selections;
}

void CudaLayerOps::run_moe(const CudaMoePlan& moe, const float* x) {
  matvec(moe.router, x, router_);
  router_topk_kernel<<<1, 1, plan_.n_experts * sizeof(float), stream_>>>(
      router_, static_cast<int>(plan_.n_experts), static_cast<int>(plan_.top_k),
      expert_ids_, expert_scales_);
  CUDA_CHECK(cudaMemcpyAsync(host_ids_.data(), expert_ids_,
                             plan_.top_k * sizeof(std::uint32_t),
                             cudaMemcpyDeviceToHost, stream_));
  CUDA_CHECK(cudaMemcpyAsync(host_scales_.data(), expert_scales_,
                             plan_.top_k * sizeof(float), cudaMemcpyDeviceToHost,
                             stream_));
  CUDA_CHECK(cudaStreamSynchronize(stream_));

  CUDA_CHECK(cudaMemsetAsync(moe_out_, 0, plan_.hidden_dim * sizeof(float), stream_));
  for (std::uint32_t slot = 0; slot < plan_.top_k; ++slot) {
    const std::uint32_t expert = host_ids_[slot];
    const auto gate_offset =
        static_cast<std::uint64_t>(expert) *
        quantized_row_bytes(moe.gate_exps.tensor->quant_type, moe.gate_exps.cols) *
        moe.gate_exps.rows;
    const auto up_offset =
        static_cast<std::uint64_t>(expert) *
        quantized_row_bytes(moe.up_exps.tensor->quant_type, moe.up_exps.cols) *
        moe.up_exps.rows;
    const auto down_offset =
        static_cast<std::uint64_t>(expert) *
        quantized_row_bytes(moe.down_exps.tensor->quant_type, moe.down_exps.cols) *
        moe.down_exps.rows;

    launch_matvec(moe.gate_exps.tensor->quant_type,
                  moe.gate_exps.tensor->data + gate_offset, x, expert_gate_,
                  moe.gate_exps.rows, moe.gate_exps.cols, stream_);
    launch_matvec(moe.up_exps.tensor->quant_type,
                  moe.up_exps.tensor->data + up_offset, x, expert_up_,
                  moe.up_exps.rows, moe.up_exps.cols, stream_);
    silu_mul_kernel<<<1, kThreads, 0, stream_>>>(expert_gate_, expert_up_,
                                                static_cast<int>(plan_.expert_ff));
    launch_matvec(moe.down_exps.tensor->quant_type,
                  moe.down_exps.tensor->data + down_offset, expert_gate_,
                  expert_down_, moe.down_exps.rows, moe.down_exps.cols, stream_);
    add_scaled_kernel<<<1, kThreads, 0, stream_>>>(moe_out_, expert_down_,
                                                  host_scales_[slot],
                                                  static_cast<int>(plan_.hidden_dim));
  }

  matvec(moe.gate_shared, x, shared_gate_);
  matvec(moe.up_shared, x, shared_up_);
  silu_mul_kernel<<<1, kThreads, 0, stream_>>>(shared_gate_, shared_up_,
                                              static_cast<int>(plan_.shared_ff));
  matvec(moe.down_shared, shared_gate_, shared_out_);
}

void CudaLayerOps::moe(LayerContext& ctx) {
  const CudaLayerPlan& layer = plan_.layer(ctx.layer);
  for (std::size_t t = 0; t < ctx.tokens.size(); ++t) {
    float* x = x_ + t * plan_.hidden_dim;
    rmsnorm(h_, x, layer.ffn_norm);
    run_moe(layer.moe, h_);
    add_kernel<<<1, kThreads, 0, stream_>>>(x, moe_out_,
                                           static_cast<int>(plan_.hidden_dim));
    add_kernel<<<1, kThreads, 0, stream_>>>(x, shared_out_,
                                           static_cast<int>(plan_.hidden_dim));
  }
  CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void CudaLayerOps::lm_head(Sequence& seq, TokenId last_token,
                           std::vector<float>& logits) {
  (void)seq;
  (void)last_token;
  const std::uint32_t index = tokens_in_step_ == 0 ? 0 : tokens_in_step_ - 1;
  rmsnorm(h_, x_ + index * plan_.hidden_dim, plan_.output_norm);
  matvec(plan_.output, h_, logits_);
  logits.resize(plan_.vocab_size);
  CUDA_CHECK(cudaMemcpy(logits.data(), logits_, plan_.vocab_size * sizeof(float),
                        cudaMemcpyDeviceToHost));
}

std::unique_ptr<LayerOps> make_cuda_layer_ops(const LoadedModel& model,
                                             GdnStatePool& state_pool,
                                             BlockManager& blocks,
                                             const PagedKvLayout& layout) {
  return std::make_unique<CudaLayerOps>(build_cuda_model_plan(model), state_pool, blocks,
                                       layout);
}

}  // namespace engine
