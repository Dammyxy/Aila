#include "Qwen35HybridBackend.hpp"
#include "HybridDecodeBatchExecutor.hpp"
#include "HybridLayerExecutor.hpp"
#include "core/AurexBridge.hpp"
#include "memory/AllocationBudget.hpp"
#include "memory/SessionMemory.hpp"
#include "ops/GatedDeltaNetOps.hpp"
#include <aurex/ops_hc_moe.hpp>
#if defined(AILA_HAS_LEVEL_ZERO)
#include <level_zero/ze_api.h>
#endif
#include "profile/Profiling.hpp"
#include "utils/DxgiMemory.hpp"
#include "utils/EnvUtils.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <future>
#include <initializer_list>
#include <limits>
#include <stdexcept>

using bf16 = sycl::ext::oneapi::bfloat16;
using aila::models::ProfileStage;
using aila::models::StageProfileTotals;
using aila::models::StageProfiler;

namespace {

int round_up_seq(int v, int granularity) {
    return ((v + granularity - 1) / granularity) * granularity;
}

constexpr int kDecodeFfnHidden = 1024;
constexpr int kDecodeFfnIntermediate = 3584;
constexpr int kDecodeFfnSubgroup = 8;

using ops::DeltaNetGeometry;
using ops::DeltaNetState;
using ops::DeltaNetWeights;
using ops::GateActivation;
using ops::linear_delta_gqa_group_size;
using ops::supports_default_grouped_linear_delta_fastpath;
using ops::supports_linear_delta_gqa_fastpath;

// Coalesce contiguous runs of multimodal embedding overrides into batched H2D copies
// instead of submitting one tiny queue memcpy per visual/audio token.
void ApplyContiguousEmbeddingOverrides(Context& ctx,
                                       const std::vector<int>& positions,
                                       const std::vector<bf16>& values,
                                       int start_pos,
                                       int seq_len,
                                       int hidden_size,
                                       bf16* hidden_ptr) {
    if (positions.empty() || hidden_size <= 0 || seq_len <= 0 || !hidden_ptr) {
        return;
    }
    const size_t row_elems = static_cast<size_t>(hidden_size);
    if (positions.size() > values.size() / row_elems) {
        return;
    }
    const size_t row_bytes = row_elems * sizeof(bf16);
    const int end_pos = start_pos + seq_len;
    size_t i = 0;
    while (i < positions.size()) {
        const int pos = positions[i];
        if (pos < start_pos || pos >= end_pos) {
            ++i;
            continue;
        }
        size_t run_end = i + 1;
        while (run_end < positions.size() &&
               positions[run_end] == positions[run_end - 1] + 1 &&
               positions[run_end] < end_pos) {
            ++run_end;
        }
        const int local_row = pos - start_pos;
        const size_t run_rows = run_end - i;
        const bf16* src = values.data() + i * row_elems;
        bf16* dst = hidden_ptr + static_cast<size_t>(local_row) * row_elems;
        ctx.memcpy_h2d(dst, src, run_rows * row_bytes);
        i = run_end;
    }
}

} // namespace

struct Qwen35HybridBackend::ProfileState {
    StageProfileTotals decode;
    StageProfileTotals prefill;
};

float Qwen35HybridBackend::softplus(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return std::exp(x);
    return std::log1p(std::exp(x));
}

float Qwen35HybridBackend::silu(float x) {
    return x / (1.0f + std::exp(-x));
}

void Qwen35HybridBackend::head_l2_norm_inplace(std::vector<float>& x,
                                               int seq_len, int num_heads,
                                               int head_dim, float eps) {
    for (int s = 0; s < seq_len; ++s) {
        float* row = x.data() + static_cast<size_t>(s) * num_heads * head_dim;
        for (int h = 0; h < num_heads; ++h) {
            float* v = row + static_cast<size_t>(h) * head_dim;
            float sum_sq = 0.0f;
            for (int d = 0; d < head_dim; ++d) sum_sq += v[d] * v[d];
            float inv = 1.0f / std::sqrt(sum_sq + eps);
            for (int d = 0; d < head_dim; ++d) v[d] *= inv;
        }
    }
}

void Qwen35HybridBackend::head_rms_norm_and_silu_gate(std::vector<float>& x,
                                                      const std::vector<float>& norm_weight,
                                                      const std::vector<float>& z,
                                                      int seq_len, int num_heads,
                                                      int head_dim, float eps) {
    for (int s = 0; s < seq_len; ++s) {
        float* row = x.data() + static_cast<size_t>(s) * num_heads * head_dim;
        const float* z_row = z.data() + static_cast<size_t>(s) * num_heads * head_dim;
        for (int h = 0; h < num_heads; ++h) {
            float* v = row + static_cast<size_t>(h) * head_dim;
            const float* zg = z_row + static_cast<size_t>(h) * head_dim;
            float sum_sq = 0.0f;
            for (int d = 0; d < head_dim; ++d) sum_sq += v[d] * v[d];
            float inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<float>(head_dim) + eps);
            for (int d = 0; d < head_dim; ++d) {
                float n = v[d] * inv_rms * norm_weight[d];
                v[d] = n * silu(zg[d]);
            }
        }
    }
}

void Qwen35HybridBackend::ensure_runtime_buffers(Context& ctx, int seq_len) {
    if (seq_len <= runtime_seq_capacity_) return;

    // Replacing a shared execution buffer must not free USM still referenced
    // by the preceding Session's submitted work.
    if (buf_.hidden.valid()) ctx.synchronize();
    int new_cap = std::max(seq_len, std::min(max_seq_len_, round_up_seq(seq_len, 64)));
    buf_.hidden = Tensor::allocate(ctx, {(int64_t)new_cap, (int64_t)hidden_size_});
    buf_.normed = Tensor::allocate(ctx, {(int64_t)new_cap, (int64_t)hidden_size_});
    buf_.qkv = Tensor::allocate(ctx, {(int64_t)new_cap, (int64_t)max_qkv_dim_});
    buf_.linear_all = Tensor::allocate(ctx, {(int64_t)new_cap, (int64_t)linear_all_dim_});
    buf_.q = Tensor::allocate(ctx, {(int64_t)new_cap, (int64_t)max_attn_dim_});
    buf_.k = Tensor::allocate(ctx, {(int64_t)new_cap, (int64_t)max_attn_dim_});
    buf_.v = Tensor::allocate(ctx, {(int64_t)new_cap, (int64_t)max_attn_dim_});
    buf_.z = Tensor::allocate(ctx, {(int64_t)new_cap, (int64_t)max_attn_dim_});
    buf_.a = Tensor::allocate(ctx, {(int64_t)new_cap, (int64_t)linear_kv_heads_});
    buf_.b = Tensor::allocate(ctx, {(int64_t)new_cap, (int64_t)linear_kv_heads_});
    buf_.attn_out = Tensor::allocate(ctx, {(int64_t)new_cap, (int64_t)max_attn_dim_});
    buf_.full_qkv = Tensor::allocate(ctx, {(int64_t)new_cap, (int64_t)full_fused_qkv_dim_});
    buf_.gate_up = Tensor::allocate(ctx, {(int64_t)new_cap, (int64_t)(2 * ff_dim_)});
    // Attention/down output uses hidden width; FFN activation uses ff_dim_.
    // Keep physical capacity sufficient for either logical row layout.
    const int projection_capacity = std::max(ff_dim_, hidden_size_);
    buf_.gate = Tensor::allocate(ctx, {(int64_t)new_cap, (int64_t)projection_capacity});
    buf_.up = Tensor::allocate(ctx, {(int64_t)new_cap, (int64_t)projection_capacity});

    runtime_seq_capacity_ = new_cap;
    AILA_LOG_INFO("[Qwen3.5] Runtime buffers resized: seq_cap=%d", runtime_seq_capacity_);
}

void Qwen35HybridBackend::ensure_prefill_scores(Context& ctx, int seq_len) {
    if (seq_len <= prefill_scores_capacity_) return;

    if (buf_.scores.valid()) ctx.synchronize();
    int new_cap = std::min(max_seq_len_, round_up_seq(seq_len, 64));
    buf_.scores = Tensor::allocate(
        ctx,
        {(int64_t)max_attn_heads_, (int64_t)new_cap, (int64_t)new_cap},
        aila::DType::f32);
    prefill_scores_capacity_ = new_cap;
    AILA_LOG_INFO("[Qwen3.5] Prefill score buffer resized: seq_cap=%d", prefill_scores_capacity_);
}

void Qwen35HybridBackend::ensure_incr_prefill_scores(Context& ctx, int seq_len, int total_len) {
    if (seq_len <= incr_prefill_seq_cap_ && total_len <= incr_prefill_total_cap_) return;

    if (buf_.incr_scores.valid()) ctx.synchronize();
    int new_seq_cap = std::max(seq_len, incr_prefill_seq_cap_);
    int new_total_cap = std::max(total_len, incr_prefill_total_cap_);
    new_seq_cap = round_up_seq(new_seq_cap, 16);
    new_total_cap = round_up_seq(new_total_cap, 64);

    buf_.incr_scores = Tensor::allocate(
        ctx,
        {(int64_t)max_attn_heads_, (int64_t)new_seq_cap, (int64_t)new_total_cap},
        aila::DType::f32);

    incr_prefill_seq_cap_ = new_seq_cap;
    incr_prefill_total_cap_ = new_total_cap;
    AILA_LOG_INFO("[Qwen3.5] Incremental prefill score buffer resized: seq_cap=%d total_cap=%d",
                  incr_prefill_seq_cap_, incr_prefill_total_cap_);
}

void Qwen35HybridBackend::ensure_gdn_chunk_scratch(Context& ctx, int seq_len) {
    if (seq_len < 16 || !use_delta_linear_) return;
    if (linear_head_dim_ != 128 || cfg_.linear_value_head_dim != 128 ||
        linear_conv_kernel_dim_ != 4 || linear_q_heads_ <= 0 ||
        linear_kv_heads_ <= 0 || (linear_kv_heads_ % linear_q_heads_) != 0) {
        return;
    }
    if (linear_kv_heads_ > linear_q_heads_ && policy_.q35_force_host_grouped_linear) return;
    const int new_cap = std::max(seq_len, std::min(max_seq_len_, round_up_seq(seq_len, 64)));
    gdn_chunk_scratch_.Reserve(ctx, new_cap, linear_kv_heads_);
}

bool Qwen35HybridBackend::use_decode_ffn_custom_path(int seq_len) const {
    return use_decode_jm_custom_path(seq_len);
}

bool Qwen35HybridBackend::use_decode_jm_custom_path(int seq_len) const {
    return !is_nf4_ && decode_ffn_custom_enabled_ && policy_.bf16_gemv && seq_len == 1;
}

void Qwen35HybridBackend::run_decode_ffn_gate_up_swiglu_custom(
    Context& ctx, const Layer& layer, Tensor& input, Tensor& output) {
    run_decode_ffn_gate_up_swiglu_rows(ctx, layer, input, output, 1);
}

void Qwen35HybridBackend::run_decode_ffn_down_custom(
    Context& ctx, const Layer& layer, Tensor& input, Tensor& output) {
    run_decode_jm_matvec_custom(ctx, input, *layer.down_weight_jm,
                                kDecodeFfnIntermediate, kDecodeFfnHidden, output);
}

void Qwen35HybridBackend::run_decode_jm_matvec_custom(
    Context& ctx, Tensor& input, const Tensor& weight_jm,
    int in_dim, int out_dim, Tensor& output) {
    const auto w_view = aurex::TensorView::make_2d(
        const_cast<void*>(weight_jm.data()), out_dim, in_dim,
        aurex::DType::BF16, aurex::BLayout::ColMajorNT);
    const auto x_view = aurex::TensorView::make_1d(
        input.data(), in_dim, aurex::DType::BF16);
    const auto y_view = aurex::TensorView::make_1d(
        output.data(), out_dim, aurex::DType::BF16);
    aurex::gemv_bf16(ctx.aurex(), w_view, x_view, y_view);
}

void Qwen35HybridBackend::run_decode_jm_matvec_rows(
    Context& ctx, Tensor& input, const Tensor& weight_jm,
    int in_dim, int out_dim, Tensor& output, int rows) {
    if (rows < 1 || rows > 4) {
        throw std::invalid_argument("run_decode_jm_matvec_rows: rows must be in [1, 4]");
    }
    const auto w_view = aurex::TensorView::make_2d(
        const_cast<void*>(weight_jm.data()), out_dim, in_dim,
        aurex::DType::BF16, aurex::BLayout::ColMajorNT);
    const auto x_view = (rows == 1)
        ? aurex::TensorView::make_1d(input.data(), in_dim, aurex::DType::BF16)
        : aurex::TensorView::make_2d(input.data(), rows, in_dim, aurex::DType::BF16);
    const auto y_view = (rows == 1)
        ? aurex::TensorView::make_1d(output.data(), out_dim, aurex::DType::BF16)
        : aurex::TensorView::make_2d(output.data(), rows, out_dim, aurex::DType::BF16);
    aurex::gemv_bf16(ctx.aurex(), w_view, x_view, y_view);
}

void Qwen35HybridBackend::run_decode_ffn_gate_up_swiglu_rows(
    Context& ctx, const Layer& layer, Tensor& input, Tensor& output, int rows) {
    if (rows < 1 || rows > 4) {
        throw std::invalid_argument("run_decode_ffn_gate_up_swiglu_rows: rows must be in [1, 4]");
    }
    const auto w_view = aurex::TensorView::make_2d(
        const_cast<void*>(layer.gate_up_weight_jm->data()),
        2 * kDecodeFfnIntermediate, kDecodeFfnHidden,
        aurex::DType::BF16, aurex::BLayout::ColMajorNT);
    const auto x_view = (rows == 1)
        ? aurex::TensorView::make_1d(input.data(), kDecodeFfnHidden, aurex::DType::BF16)
        : aurex::TensorView::make_2d(input.data(), rows, kDecodeFfnHidden, aurex::DType::BF16);
    const auto y_view = (rows == 1)
        ? aurex::TensorView::make_1d(output.data(), kDecodeFfnIntermediate, aurex::DType::BF16)
        : aurex::TensorView::make_2d(output.data(), rows, kDecodeFfnIntermediate, aurex::DType::BF16);
    aurex::gemv_bf16_gate_up_swiglu(ctx.aurex(), w_view, x_view, y_view);
}

void Qwen35HybridBackend::EnsureEmbedHostScratch(Context& ctx, int count) {
    if (count <= embed_host_cap_) return;
    if (embed_h2d_event_ != sycl::event{}) {
        embed_h2d_event_.wait_and_throw();
        embed_h2d_event_ = sycl::event{};
    }
    if (embed_host_ids_) {
        ctx.free_host(embed_host_ids_);
        embed_host_ids_ = nullptr;
    }
    if (embed_host_rows_) {
        ctx.free_host(embed_host_rows_);
        embed_host_rows_ = nullptr;
    }
    const int new_cap = std::max(count, std::min(max_seq_len_, round_up_seq(count, 64)));
    const size_t row_bytes = static_cast<size_t>(hidden_size_) * sizeof(bf16);
    embed_host_ids_ = static_cast<int*>(ctx.alloc_host(static_cast<size_t>(new_cap) * sizeof(int)));
    embed_host_rows_ = static_cast<uint8_t*>(ctx.alloc_host(static_cast<size_t>(new_cap) * row_bytes));
    embed_host_cap_ = new_cap;
}

void Qwen35HybridBackend::ReleaseHostResources() noexcept {
    if (kv_copy_queue_) {
        try { kv_copy_queue_->wait_and_throw(); } catch (...) {}
    }
    if (embed_h2d_event_ != sycl::event{}) {
        try { embed_h2d_event_.wait_and_throw(); } catch (...) {}
        embed_h2d_event_ = sycl::event{};
    }
    if (context_) {
        if (embed_host_ids_) {
            try { context_->free_host(embed_host_ids_); } catch (...) {}
            embed_host_ids_ = nullptr;
        }
        if (embed_host_rows_) {
            try { context_->free_host(embed_host_rows_); } catch (...) {}
            embed_host_rows_ = nullptr;
        }
    }
    embed_host_cap_ = 0;
    embed_host_ = HostTensorView{};
    for (int s = 0; s < 2; ++s) {
        kv_stage_[s] = KvStageSlot{};
    }
    kv_copy_queue_.reset();
    kv_offload_enabled_ = false;
    full_layer_indices_.clear();
    lm_head_q8_weight_ = Tensor{};
    lm_head_q8_scale_ = Tensor{};
    lm_head_q8_enabled_ = false;
    lm_head_nf4_weight_ = Tensor{};
    lm_head_nf4_absmax_ = Tensor{};
    lm_head_nf4_enabled_ = false;
    draft_lm_head_nf4_enabled_ = false;
}

void Qwen35HybridBackend::EmbedTokens(
    Context& ctx, const int* token_ids_device, int count, Tensor& dst,
    const int* host_token_ids) {
    if (!embed_host_.valid()) {
        ops::embedding_lookup(ctx, *embed_weight_, token_ids_device, count, dst, hidden_size_);
        return;
    }
    EnsureEmbedHostScratch(ctx, count);
    const int* ids_src = embed_host_ids_;
    int cached_id = 0;
    if (host_token_ids != nullptr) {
        if (embed_h2d_event_ != sycl::event{}) {
            embed_h2d_event_.wait_and_throw();
            embed_h2d_event_ = sycl::event{};
        }
        ids_src = host_token_ids;
    } else if (count == 1 && ctx.consume_cached_device_token(token_ids_device, &cached_id)) {
        if (embed_h2d_event_ != sycl::event{}) {
            embed_h2d_event_.wait_and_throw();
            embed_h2d_event_ = sycl::event{};
        }
        embed_host_ids_[0] = cached_id;
    } else {
        // Blocking D2H drains the compute queue (and any previous async H2D on it),
        // making embed_host_rows_ safe to overwrite.
        ctx.memcpy_d2h(embed_host_ids_, token_ids_device, static_cast<size_t>(count) * sizeof(int));
        embed_h2d_event_ = sycl::event{};
    }
    const size_t row_bytes = static_cast<size_t>(hidden_size_) * sizeof(bf16);
    const int64_t vocab_rows = embed_host_.shape[0];
    for (int t = 0; t < count; ++t) {
        const int id = ids_src[t];
        if (id < 0 || id >= vocab_rows) {
            throw std::runtime_error("Qwen35HybridBackend: token id " + std::to_string(id) +
                                     " outside host embedding table");
        }
        std::memcpy(embed_host_rows_ + static_cast<size_t>(t) * row_bytes,
                    embed_host_.ptr + static_cast<size_t>(id) * row_bytes,
                    row_bytes);
    }
    embed_h2d_event_ = ctx.memcpy_h2d_async(dst.data(), embed_host_rows_,
                                            static_cast<size_t>(count) * row_bytes);
}

void Qwen35HybridBackend::ForwardNf4LmHead(
    Context& ctx, Tensor& input, Tensor& output, int rows) {
    const auto w_v = aurex::TensorView::make_2d(
        lm_head_nf4_weight_.data(), cfg_.vocab_size, hidden_size_ / 2, aurex::DType::U8);
    const auto s_v = aurex::TensorView::make_2d(
        lm_head_nf4_absmax_.data(), cfg_.vocab_size, hidden_size_ / 64, aurex::DType::BF16);
    const auto x_v = aurex::TensorView::make_2d(
        input.data(), rows, hidden_size_, aurex::DType::BF16);
    const auto y_v = aurex::TensorView::make_2d(
        output.data(), rows, cfg_.vocab_size, aurex::DType::BF16);
    if (rows <= 4 || rows == 8) {
        aurex::gemv_nf4_bf16(ctx.aurex(), w_v, s_v, x_v, y_v, 64, nullptr);
    } else if (rows <= 16) {
        for (int off = 0; off < rows; off += 4) {
            const int chunk = std::min(4, rows - off);
            const auto xc = aurex::TensorView::make_2d(
                input.data_as<bf16>() + static_cast<size_t>(off) * hidden_size_,
                chunk, hidden_size_, aurex::DType::BF16);
            const auto yc = aurex::TensorView::make_2d(
                output.data_as<bf16>() + static_cast<size_t>(off) * cfg_.vocab_size,
                chunk, cfg_.vocab_size, aurex::DType::BF16);
            aurex::gemv_nf4_bf16(ctx.aurex(), w_v, s_v, xc, yc, 64, nullptr);
        }
    } else {
        aurex::gemm_nf4_bf16(ctx.aurex(), x_v, w_v, s_v, y_v, 64, nullptr);
    }
}

void Qwen35HybridBackend::ForwardDraftLmHead(
    Context& ctx, Tensor& input, Tensor& output, int rows) {
    if (draft_lm_head_nf4_enabled_ || lm_head_nf4_enabled_) {
        ForwardNf4LmHead(ctx, input, output, rows);
        return;
    }
    ForwardLmHead(ctx, input, output, rows);
}

void Qwen35HybridBackend::ForwardLmHead(
    Context& ctx, Tensor& input, Tensor& output, int rows) {
    if (lm_head_nf4_enabled_) {
        ForwardNf4LmHead(ctx, input, output, rows);
        return;
    }
    if (lm_head_q8_enabled_) {
        const auto w_v = aurex::TensorView::make_2d(
            lm_head_q8_weight_.data(), cfg_.vocab_size, hidden_size_, aurex::DType::I8);
        const auto s_v = aurex::TensorView::make_2d(
            lm_head_q8_scale_.data(), cfg_.vocab_size, hidden_size_ / 64, aurex::DType::F32);
        const auto x_v = aurex::TensorView::make_2d(
            input.data(), rows, hidden_size_, aurex::DType::BF16);
        const auto y_v = aurex::TensorView::make_2d(
            output.data(), rows, cfg_.vocab_size, aurex::DType::BF16);
#ifdef AUREX_HAS_Q8_VERIFY_GEMV
        if (dflash2_capture_.linear_inputs_dev && rows > 1 &&
            aurex::try_q8_verify_gemv(ctx.aurex(), w_v, s_v, x_v, y_v)) return;
#endif
        if (rows <= 4 || (q8_paired_rows_ && (rows == 7 || rows == 8))) {
            aurex::gemv_w8a16_bf16(ctx.aurex(), w_v, s_v, x_v, y_v, 64);
        } else if (rows <= 16) {
            for (int off = 0; off < rows; off += 4) {
                const int chunk = std::min(4, rows - off);
                const auto xc = aurex::TensorView::make_2d(
                    input.data_as<bf16>() + static_cast<size_t>(off) * hidden_size_,
                    chunk, hidden_size_, aurex::DType::BF16);
                const auto yc = aurex::TensorView::make_2d(
                    output.data_as<bf16>() + static_cast<size_t>(off) * cfg_.vocab_size,
                    chunk, cfg_.vocab_size, aurex::DType::BF16);
                aurex::gemv_w8a16_bf16(ctx.aurex(), w_v, s_v, xc, yc, 64);
            }
        } else {
            aurex::gemm_w8a16_bf16(ctx.aurex(), x_v, w_v, s_v, y_v, 64);
        }
        return;
    }
    if (rows > 1 && rows <= 4) {
        lm_head_.ForwardDecodeRows(ctx, input, output, rows);
    } else {
        lm_head_.forward(ctx, input, output, rows);
    }
}

void Qwen35HybridBackend::PrefetchFullKvSlot(
    const LayerCache& cache, int slot_idx, int capacity, int length) {
    if (!kv_copy_queue_ || !cache.kv_on_host || length <= 0) return;
    auto& slot = kv_stage_[slot_idx];
    std::vector<sycl::event> deps;
    if (slot.compute_done != sycl::event{}) deps.push_back(slot.compute_done);
    if (slot.writeback_done != sycl::event{}) deps.push_back(slot.writeback_done);
    if (!deps.empty()) {
        kv_copy_queue_->ext_oneapi_submit_barrier(deps);
    }
    const size_t head_stride = static_cast<size_t>(capacity) * static_cast<size_t>(full_head_dim_) * sizeof(bf16);
    const size_t slice_bytes = static_cast<size_t>(length) * static_cast<size_t>(full_head_dim_) * sizeof(bf16);
    auto* dst_k = static_cast<uint8_t*>(slot.k.data());
    auto* dst_v = static_cast<uint8_t*>(slot.v.data());
    const auto* src_k = static_cast<const uint8_t*>(cache.host_k_pinned);
    const auto* src_v = static_cast<const uint8_t*>(cache.host_v_pinned);
    sycl::event last_ev{};
    for (int h = 0; h < full_kv_heads_; ++h) {
        const size_t off = static_cast<size_t>(h) * head_stride;
        kv_copy_queue_->memcpy(dst_k + off, src_k + off, slice_bytes);
        last_ev = kv_copy_queue_->memcpy(dst_v + off, src_v + off, slice_bytes);
    }
    slot.prefetch_done = last_ev;
}

void Qwen35HybridBackend::WritebackFullKvSlot(
    const LayerCache& cache, int slot_idx, int capacity, int start_pos, int count) {
    if (!kv_copy_queue_ || !cache.kv_on_host || count <= 0) return;
    auto& slot = kv_stage_[slot_idx];
    if (slot.compute_done != sycl::event{}) {
        kv_copy_queue_->ext_oneapi_submit_barrier(std::vector<sycl::event>{slot.compute_done});
    }
    const size_t head_stride = static_cast<size_t>(capacity) * static_cast<size_t>(full_head_dim_) * sizeof(bf16);
    const size_t pos_offset = static_cast<size_t>(start_pos) * static_cast<size_t>(full_head_dim_) * sizeof(bf16);
    const size_t slice_bytes = static_cast<size_t>(count) * static_cast<size_t>(full_head_dim_) * sizeof(bf16);
    const auto* src_k = static_cast<const uint8_t*>(slot.k.data());
    const auto* src_v = static_cast<const uint8_t*>(slot.v.data());
    auto* dst_k = static_cast<uint8_t*>(cache.host_k_pinned);
    auto* dst_v = static_cast<uint8_t*>(cache.host_v_pinned);
    sycl::event last_ev{};
    for (int h = 0; h < full_kv_heads_; ++h) {
        const size_t off = static_cast<size_t>(h) * head_stride + pos_offset;
        kv_copy_queue_->memcpy(dst_k + off, src_k + off, slice_bytes);
        last_ev = kv_copy_queue_->memcpy(dst_v + off, src_v + off, slice_bytes);
    }
    slot.writeback_done = last_ev;
}

void Qwen35HybridBackend::WaitKvWritebacks() {
    if (!kv_copy_queue_) return;
    for (int s = 0; s < 2; ++s) {
        if (kv_stage_[s].writeback_done != sycl::event{}) {
            kv_stage_[s].writeback_done.wait_and_throw();
            kv_stage_[s].writeback_done = sycl::event{};
        }
        kv_stage_[s].prefetch_done = sycl::event{};
        kv_stage_[s].compute_done = sycl::event{};
    }
}

Qwen35HybridBackend::Qwen35HybridBackend()
    : profile_(std::make_unique<ProfileState>()) {}

Qwen35HybridBackend::~Qwen35HybridBackend() {
    // The runtime also drains its execution slot. Keep direct legacy users safe
    // before shared scratch, bindings and the default cache are released.
    if (context_) {
        try { context_->synchronize(); } catch (...) {}
    }
    if (kv_copy_queue_) {
        try { kv_copy_queue_->wait_and_throw(); } catch (...) {}
    }
    for (auto& bg : batchDecodeGraphs_) bg.reset();
    defaultSession_.reset();
    buf_.decode_graph_workspace.reset();
    pp_transport_.reset();
    pp_peers_.clear();
    ReleaseHostResources();
}

Qwen35HybridBackend::Session::Session(
    Context& ctx, int capacity, std::shared_ptr<const SessionOwner> owner,
    bool boundedSnapshots, std::size_t maxSnapshots)
    : context_(&ctx), owner_(std::move(owner)), capacity_(capacity),
      boundedSnapshots_(boundedSnapshots), maxSnapshots_(maxSnapshots) {}

void Qwen35HybridBackend::Session::InvalidateDecodeGraph() {
    if (graphAurexCtx_) {
        try { graphAurexCtx_->sync_all(); } catch (...) {}
    }
    if (decodeGraph_ && context_) {
        try { context_->synchronize(); } catch (...) {}
    }
#if defined(AILA_HAS_LEVEL_ZERO)
    if (graphCtrlCmdList_) {
        (void)zeCommandListDestroy(graphCtrlCmdList_);
        graphCtrlCmdList_ = nullptr;
    }
    if (graphKvAllWritebackDone_) {
        (void)zeEventDestroy(graphKvAllWritebackDone_);
        graphKvAllWritebackDone_ = nullptr;
    }
    for (auto ev : graphKvPrefetchDone_) {
        if (ev) (void)zeEventDestroy(ev);
    }
    graphKvPrefetchDone_.clear();
    for (auto ev : graphKvWritten_) {
        if (ev) (void)zeEventDestroy(ev);
    }
    graphKvWritten_.clear();
    if (graphKvEventPool_) {
        (void)zeEventPoolDestroy(graphKvEventPool_);
        graphKvEventPool_ = nullptr;
    }
    graphUsesKvOffload_ = false;
#endif
    decodeGraph_.reset();
    decodeGraphWorkspace_.reset();
    graphAurexCtx_.reset();
    graphTokenIdDev_ = nullptr;
    graphHiddenDev_ = nullptr;
    graphHostBlock_ = nullptr;
    graphHostHidden_ = nullptr;
    graphHasArgmax_ = false;
    graphNeedsSyclSync_ = true;
    graphLogitsPtr_ = nullptr;
}

Qwen35HybridBackend::Session::~Session() {
    // Release follower stage sessions first so peer queues drain before head teardown.
    peer_sessions_.clear();
    // Covers asynchronous forward/reset as well as partially allocated sessions.
    // Context must outlive the Session, including when construction fails.
    InvalidateDecodeGraph();
    if (kvCopyQueue_) {
        try { kvCopyQueue_->wait_and_throw(); } catch (...) {}
    }
    if (context_) {
        try { context_->synchronize(); } catch (...) {}
        for (auto& cache : layerCaches_) {
            if (cache.host_k_pinned) {
                try { context_->free_host(cache.host_k_pinned); } catch (...) {}
                cache.host_k_pinned = nullptr;
            }
            if (cache.host_v_pinned) {
                try { context_->free_host(cache.host_v_pinned); } catch (...) {}
                cache.host_v_pinned = nullptr;
            }
            cache.host_kv_bytes = 0;
            cache.kv_on_host = false;
        }
    }
}

std::unique_ptr<Qwen35HybridBackend::Session>
Qwen35HybridBackend::CreateSessionImpl(
    Context& ctx, bool quantizedKv, bool boundedSnapshots, std::size_t maxSnapshots) {
    if (!sessionOwner_ || !decoderPlan_) {
        throw std::logic_error("Qwen35HybridBackend::CreateSession: model is not loaded");
    }
    if (&ctx != context_) {
        throw std::invalid_argument(
            "Qwen35HybridBackend::CreateSession: context does not match the loaded model");
    }

    const bool useHostKv = kv_offload_enabled_ && !quantizedKv;
    const auto reservation = aila::memory::qwen35_session_memory(
        cfg_, max_seq_len_, boundedSnapshots ? maxSnapshots : 0, useHostKv);
    // The shared helper checked these dimensions and products before any
    // allocation; use the same reservation as model-level admission.
    const size_t recurrentElements = static_cast<size_t>(linear_kv_heads_) *
        static_cast<size_t>(linear_head_dim_) * static_cast<size_t>(cfg_.linear_value_head_dim);
    const size_t convElements = static_cast<size_t>(std::max(0, linear_conv_kernel_dim_ - 1)) *
        static_cast<size_t>(linear_conv_channels_);
    size_t actualCacheBytes = 0;

    // Own the Session before allocating any tensors: its destructor drains
    // queued initialization writes if a later allocation fails.
    auto session = std::unique_ptr<Session>(
        new Session(ctx, max_seq_len_, sessionOwner_, boundedSnapshots, maxSnapshots));
    session->sessionInstanceId_ = nextSessionInstanceId_++;
    session->kvCopyQueue_ = kv_copy_queue_;
    session->layerCaches_.resize(layers_.size());
    const auto kvType = quantizedKv
        ? aila::DType::f8_e4m3 : aila::DType::bf16;
    for (const auto& plan : decoderPlan_->layers) {
        auto& cache = session->layerCaches_[static_cast<size_t>(plan.cacheIndex)];
        if (plan.kind == LayerKind::DeltaNet) {
            cache.linear_state = Tensor::allocate(
                ctx, {static_cast<int64_t>(linear_kv_heads_),
                      static_cast<int64_t>(linear_head_dim_),
                      static_cast<int64_t>(cfg_.linear_value_head_dim)},
                aila::DType::f32);
            if (convElements != 0) {
                cache.linear_conv_state = Tensor::allocate(
                    ctx, {static_cast<int64_t>(linear_conv_kernel_dim_ - 1),
                          static_cast<int64_t>(linear_conv_channels_)},
                    aila::DType::f32);
            }
            cache.host_linear_state.assign(recurrentElements, 0.0f);
            cache.host_linear_conv_state.assign(convElements, 0.0f);
            ctx.queue().memset(cache.linear_state.data(), 0, cache.linear_state.size_bytes());
            if (cache.linear_conv_state.valid()) {
                ctx.queue().memset(cache.linear_conv_state.data(), 0,
                                   cache.linear_conv_state.size_bytes());
            }
        } else {
            const bool legacyLinear = plan.kind == LayerKind::LegacyLinearAttention;
            const int keyHeads = legacyLinear ? linear_q_heads_ : full_kv_heads_;
            const int valueHeads = legacyLinear ? linear_kv_heads_ : full_kv_heads_;
            const int keyDim = legacyLinear ? linear_head_dim_ : full_head_dim_;
            const int valueDim = legacyLinear ? cfg_.linear_value_head_dim : full_head_dim_;
            if (!legacyLinear && useHostKv) {
                const size_t kvBytes = static_cast<size_t>(keyHeads) *
                    static_cast<size_t>(max_seq_len_) * static_cast<size_t>(keyDim) * sizeof(bf16);
                cache.host_k_pinned = ctx.alloc_host(kvBytes);
                cache.host_v_pinned = ctx.alloc_host(kvBytes);
                cache.host_kv_bytes = kvBytes;
                cache.kv_on_host = true;
                std::memset(cache.host_k_pinned, 0, kvBytes);
                std::memset(cache.host_v_pinned, 0, kvBytes);
            } else {
                cache.k = Tensor::allocate(
                    ctx, {static_cast<int64_t>(keyHeads), static_cast<int64_t>(max_seq_len_),
                          static_cast<int64_t>(keyDim)}, kvType);
                cache.v = Tensor::allocate(
                    ctx, {static_cast<int64_t>(valueHeads), static_cast<int64_t>(max_seq_len_),
                          static_cast<int64_t>(valueDim)}, kvType);
            }
        }
        for (const auto* tensor : {&cache.k, &cache.v, &cache.linear_state, &cache.linear_conv_state}) {
            actualCacheBytes = aila::memory::checked_memory_sum(actualCacheBytes, tensor->size_bytes());
        }
    }
    session->cacheBytes_ = actualCacheBytes;
    session->hostReservationBytes_ =
        (decoderPlan_->hasRecurrentLayers || useHostKv) ? reservation.hostBytes : 0;
    if (is_pipeline_head()) {
        session->peer_sessions_.reserve(pp_peers_.size());
        for (auto& peer : pp_peers_) {
            session->peer_sessions_.push_back(
                peer.backend->CreateSessionImpl(*peer.ctx, quantizedKv, boundedSnapshots, maxSnapshots));
        }
    }
    return session;
}

size_t Qwen35HybridBackend::EstimateStageSessionDeviceBytes(int maxSeqLen) const {
    if (!decoderPlan_ || maxSeqLen <= 0) return 0;
    size_t total = 0;
    const size_t recBytes = static_cast<size_t>(linear_kv_heads_) *
        static_cast<size_t>(linear_head_dim_) *
        static_cast<size_t>(cfg_.linear_value_head_dim) * sizeof(float);
    const size_t convBytes = static_cast<size_t>(std::max(0, linear_conv_kernel_dim_ - 1)) *
        static_cast<size_t>(linear_conv_channels_) * sizeof(float);
    for (const auto& plan : decoderPlan_->layers) {
        if (plan.kind == LayerKind::DeltaNet) {
            total = aila::memory::checked_memory_sum(total, recBytes);
            total = aila::memory::checked_memory_sum(total, convBytes);
        } else {
            const bool legacyLinear = plan.kind == LayerKind::LegacyLinearAttention;
            if (!legacyLinear && kv_offload_enabled_ && !legacyQuantizedKv_) continue;
            const int keyHeads = legacyLinear ? linear_q_heads_ : full_kv_heads_;
            const int valueHeads = legacyLinear ? linear_kv_heads_ : full_kv_heads_;
            const int keyDim = legacyLinear ? linear_head_dim_ : full_head_dim_;
            const int valueDim = legacyLinear ? cfg_.linear_value_head_dim : full_head_dim_;
            const size_t elemBytes = legacyQuantizedKv_ ? 1u : sizeof(bf16);
            const size_t kBytes = static_cast<size_t>(keyHeads) * static_cast<size_t>(maxSeqLen) * static_cast<size_t>(keyDim) * elemBytes;
            const size_t vBytes = static_cast<size_t>(valueHeads) * static_cast<size_t>(maxSeqLen) * static_cast<size_t>(valueDim) * elemBytes;
            total = aila::memory::checked_memory_sum(total, kBytes);
            total = aila::memory::checked_memory_sum(total, vBytes);
        }
    }
    return total;
}

std::unique_ptr<Qwen35HybridBackend::Session>
Qwen35HybridBackend::CreateSession(Context& ctx, std::size_t maxSnapshots) {
    if (!use_delta_linear_) {
        throw std::invalid_argument(
            "Qwen3.5 shared sessions require the DeltaNet path; set AILA_Q35_LINEAR_DELTA=1");
    }
    const bool kv_quant = policy_.kv_quant ||
        (!has_explicit_policy_ && aila::env::read_scoped_kv_quant("AILA_VLM_KV_QUANT"));
    if (kv_quant) {
        throw std::invalid_argument(
            "Qwen3.5 shared sessions require BF16 KV; set AILA_VLM_KV_QUANT=0 "
            "(or AILA_KV_QUANT=0 when no scoped override is set)");
    }
    auto session = CreateSessionImpl(ctx, false, true, maxSnapshots);
    explicitSessionsCreated_ = true;
    return session;
}

Qwen35HybridBackend::Session&
Qwen35HybridBackend::DefaultSession(Context& ctx) {
    if (&ctx != context_ || !sessionOwner_) {
        throw std::invalid_argument(
            "Qwen35HybridBackend: default session requires the loaded model's context");
    }
    if (!defaultSession_) {
        defaultSession_ = CreateSessionImpl(ctx, legacyQuantizedKv_, false, 0);
    }
    return *defaultSession_;
}

void Qwen35HybridBackend::ValidateSession(const Session& session) const {
    if (!sessionOwner_ || !decoderPlan_) {
        throw std::logic_error("Qwen35HybridBackend: model is not loaded");
    }
    if (session.owner_ != sessionOwner_ || session.context_ != context_) {
        throw std::invalid_argument(
            "Qwen35HybridBackend: session does not belong to this loaded model");
    }
}

bool Qwen35HybridBackend::apply_lora(
    Context& ctx,
    const aila::lora::LoraAdapter& adapter,
    std::string* error_message) {
    if (explicitSessionsCreated_) {
        if (error_message) {
            *error_message = "Qwen35HybridBackend: cannot change LoRA after explicit sessions have been created";
        }
        return false;
    }
    if (!sessionOwner_ || &ctx != context_) {
        if (error_message) {
            *error_message = "Qwen35HybridBackend: LoRA requires a loaded model and its original context";
        }
        return false;
    }
    if (!is_nf4_) {
        if (error_message) {
            *error_message = "Qwen35HybridBackend: runtime apply_lora is only supported for NF4 checkpoints";
        }
        return false;
    }
    if (layers_.empty()) {
        if (error_message) {
            *error_message = "Qwen3.5 Hybrid backend is not loaded";
        }
        return false;
    }

    auto upload_f32_to_bf16 = [&](const std::vector<float>& f32_data,
                                  int rows,
                                  int cols) -> Tensor {
        const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(cols);
        std::vector<bf16> bf16_data(n);
        for (size_t i = 0; i < n; ++i) {
            bf16_data[i] = bf16(f32_data[i]);
        }
        Tensor tensor = Tensor::allocate(
            ctx,
            {static_cast<int64_t>(rows), static_cast<int64_t>(cols)},
            aila::DType::bf16);
        ctx.memcpy_h2d(tensor.data(), bf16_data.data(), n * sizeof(bf16));
        return tensor;
    };

    const int num_layers = static_cast<int>(layers_.size());
    std::vector<std::vector<LoraAttachment>> qkv_attachments(num_layers);
    int applied = 0;
    int skipped = 0;

    for (const auto& pair : adapter.pairs) {
        const std::string prefix = "model.layers.";
        if (pair.weight_name.rfind(prefix, 0) != 0) {
            ++skipped;
            continue;
        }

        const size_t num_start = prefix.size();
        const size_t num_end = pair.weight_name.find('.', num_start);
        if (num_end == std::string::npos) {
            ++skipped;
            continue;
        }

        int layer_idx = -1;
        try {
            layer_idx = std::stoi(pair.weight_name.substr(num_start, num_end - num_start));
        } catch (...) {
            ++skipped;
            continue;
        }
        if (layer_idx < 0 || layer_idx >= num_layers || !owns_layer(layer_idx) || layers_[layer_idx].is_linear) {
            ++skipped;
            continue;
        }

        const size_t last_dot = pair.weight_name.rfind('.');
        const size_t prev_dot = pair.weight_name.rfind('.', last_dot - 1);
        if (last_dot == std::string::npos || prev_dot == std::string::npos) {
            ++skipped;
            continue;
        }
        const std::string target =
            pair.weight_name.substr(prev_dot + 1, last_dot - prev_dot - 1);

        int output_offset = 0;
        int output_rows = 0;
        int input_features = hidden_size_;
        Projection* direct_proj = nullptr;
        if (target == "q_proj") {
            output_offset = 0;
            output_rows = full_q_proj_dim_;
        } else if (target == "k_proj") {
            output_offset = full_q_proj_dim_;
            output_rows = full_kv_dim_;
        } else if (target == "v_proj") {
            output_offset = full_q_proj_dim_ + full_kv_dim_;
            output_rows = full_kv_dim_;
        } else if (target == "o_proj") {
            output_rows = hidden_size_;
            input_features = full_q_dim_;
            direct_proj = &layers_[layer_idx].o_proj;
        } else {
            ++skipped;
            continue;
        }

        if (pair.out_features != output_rows || pair.in_features != input_features) {
            if (error_message) {
                *error_message = "LoRA shape mismatch for " + pair.weight_name;
            }
            return false;
        }

        LoraAttachment attachment;
        attachment.lora_a = upload_f32_to_bf16(pair.lora_a, pair.r, pair.in_features);
        attachment.lora_b = upload_f32_to_bf16(pair.lora_b, pair.out_features, pair.r);
        attachment.scaling = adapter.config.scaling;
        attachment.output_offset = output_offset;
        attachment.output_rows = output_rows;

        if (direct_proj) {
            std::vector<LoraAttachment> attachments;
            attachments.push_back(std::move(attachment));
            direct_proj->SetLora(std::move(attachments));
        } else {
            qkv_attachments[layer_idx].push_back(std::move(attachment));
        }
        ++applied;
    }

    for (int i = stage_layer_begin(); i < stage_layer_end(); ++i) {
        if (!qkv_attachments[i].empty()) {
            layers_[i].qkv_proj.SetLora(std::move(qkv_attachments[i]));
        }
    }

    int total_applied = applied;
    if (is_pipeline_head()) {
        for (auto& peer : pp_peers_) {
            std::string peer_err;
            if (peer.backend->apply_lora(*peer.ctx, adapter, &peer_err)) {
                ++total_applied;
            } else if (!peer_err.empty() &&
                       peer_err.find("had no applicable full-attention adapters") == std::string::npos) {
                if (error_message) *error_message = peer_err;
                return false;
            }
        }
    }

    if (total_applied <= 0) {
        if (error_message) {
            *error_message = "Qwen3.5 Hybrid LoRA had no applicable full-attention adapters";
        }
        return false;
    }

    ctx.synchronize();
    AILA_LOG_INFO("[Qwen3.5 BnB4] LoRA adapter applied: r=%d alpha=%d scaling=%.2f applied=%d skipped=%d",
                  adapter.config.r, adapter.config.lora_alpha,
                  adapter.config.scaling, applied, skipped);
    if (error_message) {
        error_message->clear();
    }
    if (defaultSession_) {
        defaultSession_->InvalidateDecodeGraph();
    }
    return true;
}

bool Qwen35HybridBackend::load(Context& ctx,
                               ModelWeights& weights,
                               const ModelSpec& spec,
                               int max_seq_len,
                               std::string* error_message) {
    if (explicitSessionsCreated_) {
        if (error_message) {
            *error_message = "Qwen35HybridBackend: cannot reload after explicit sessions have been created";
        }
        return false;
    }
    if (spec.family != ModelFamily::Qwen35Hybrid) {
        if (error_message) *error_message = "Qwen35HybridBackend: invalid model family";
        return false;
    }
    const bool nf4 = spec.is_bitsandbytes_4bit();
    if (nf4 && !is_supported_qwen35_hybrid_text_spec(spec.qwen35_text)) {
        if (error_message) *error_message = "Qwen35HybridBackend: only the supported Qwen3.5 hybrid specs are enabled for NF4";
        return false;
    }
    if (max_seq_len <= 0 || spec.qwen35_text.num_hidden_layers <= 0 ||
        spec.qwen35_text.hidden_size <= 0 || spec.qwen35_text.intermediate_size <= 0) {
        if (error_message) *error_message = "Qwen35HybridBackend: context capacity and layer count must be positive";
        return false;
    }
    try {
        // Validate dimensions and layer types before replacing a loaded model.
        (void)aila::memory::qwen35_session_memory(spec.qwen35_text, max_seq_len, 0);
    } catch (const aila::memory::AllocationLimitExceeded&) {
        throw;
    } catch (const std::exception& ex) {
        if (error_message) *error_message = ex.what();
        return false;
    }

    if (!has_explicit_policy_) {
        policy_ = aila::ExecutionPolicy::Resolve({}, "AILA_VLM_KV_QUANT");
    }
    const bool requested_delta_linear = policy_.q35_linear_delta;
    if (nf4 && !requested_delta_linear) {
        if (error_message) *error_message = "Qwen35HybridBackend: AILA_Q35_LINEAR_DELTA=1 is required";
        return false;
    }

    if (context_) context_->synchronize();
    for (auto& bg : batchDecodeGraphs_) bg.reset();
    defaultSession_.reset();
    buf_.decode_graph_workspace.reset();
    if (!pp_peers_.empty()) {
        stage_cfg_ = PipelineStageConfig{};
    }
    pp_transport_.reset();
    pp_peers_.clear();
    ReleaseHostResources();
    decoderPlan_.reset();
    sessionOwner_.reset();
    buf_ = Buffers();
    linear_scratch_ = ProjectionScratch();
    lm_head_ = Linear();
    embed_weight_ = nullptr;
    context_ = &ctx;
    profile_->decode.reset();
    profile_->prefill.reset();

    is_nf4_ = nf4;
    spec_ = spec;
    cfg_ = spec.qwen35_text;
    legacyQuantizedKv_ = policy_.kv_quant;

    // Pipeline Parallelism (PP) discovery on the head stage (stage_id == 0, default config).
    std::vector<int> pp_device_indices;
    std::vector<int> pp_layer_splits;
    if (!stage_cfg_.is_pipeline()) {
        const std::string pp_devs_raw = aila::env::read_string("AILA_PP_DEVICES", "");
        if (!pp_devs_raw.empty()) {
            size_t pos = 0;
            while (pos < pp_devs_raw.size()) {
                size_t comma = pp_devs_raw.find(',', pos);
                std::string tok = pp_devs_raw.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
                while (!tok.empty() && (tok.front() == ' ' || tok.front() == '\t')) tok.erase(tok.begin());
                while (!tok.empty() && (tok.back() == ' ' || tok.back() == '\t')) tok.pop_back();
                if (!tok.empty()) {
                    try {
                        pp_device_indices.push_back(std::stoi(tok));
                    } catch (const std::exception&) {
                        if (error_message) *error_message = "Invalid GPU index in AILA_PP_DEVICES: " + tok;
                        return false;
                    }
                }
                if (comma == std::string::npos) break;
                pos = comma + 1;
            }
            if (pp_device_indices.size() >= 2) {
                const auto all_gpus = Context::enumerate_gpu_devices(/*discrete_only=*/false);
                const auto all_profiles = Context::to_profiles(all_gpus);
                const auto topo = aila::multigpu::ValidatePpTopology(
                    pp_device_indices,
                    all_profiles,
                    aila::env::read_flag("AILA_ALLOW_UNSUPPORTED_GPU", false),
                    aila::env::read_flag("AILA_ALLOW_IGPU", false),
                    aila::env::read_flag("AILA_ALLOW_VIRTUAL_PP", false));
                if (!topo.ok) {
                    if (error_message) *error_message = topo.error;
                    return false;
                }
                for (const auto& w : topo.warnings) {
                    AILA_LOG_WARN("[Qwen3.5 PP] %s", w.c_str());
                }
                const int stages = static_cast<int>(pp_device_indices.size());
                const std::string pp_split_raw = aila::env::read_string("AILA_PP_SPLIT", "");
                if (!pp_split_raw.empty()) {
                    size_t spos = 0;
                    while (spos < pp_split_raw.size()) {
                        size_t comma = pp_split_raw.find(',', spos);
                        std::string tok = pp_split_raw.substr(spos, comma == std::string::npos ? std::string::npos : comma - spos);
                        while (!tok.empty() && (tok.front() == ' ' || tok.front() == '\t')) tok.erase(tok.begin());
                        while (!tok.empty() && (tok.back() == ' ' || tok.back() == '\t')) tok.pop_back();
                        if (!tok.empty()) {
                            try {
                                pp_layer_splits.push_back(std::stoi(tok));
                            } catch (const std::exception&) {
                                if (error_message) *error_message = "Invalid layer count in AILA_PP_SPLIT: " + tok;
                                return false;
                            }
                        }
                        if (comma == std::string::npos) break;
                        spos = comma + 1;
                    }
                }
                if (static_cast<int>(pp_layer_splits.size()) != stages) {
                    std::vector<uint64_t> stage_vram(static_cast<size_t>(stages), 0);
                    for (int s = 0; s < stages; ++s) {
                        const int d = pp_device_indices[static_cast<size_t>(s)];
                        if (d >= 0 && static_cast<size_t>(d) < all_profiles.size()) {
                            stage_vram[static_cast<size_t>(s)] = all_profiles[static_cast<size_t>(d)].vram_bytes;
                        }
                    }
                    const bool auto_dflash2 = !aila::env::read_string("AILA_DFLASH2_MODEL", "").empty();
                    pp_layer_splits = aila::multigpu::ComputeVramWeightedPpSplit(
                        cfg_.num_hidden_layers, stage_vram, auto_dflash2);
                    std::string split_str;
                    for (size_t s = 0; s < pp_layer_splits.size(); ++s) {
                        if (s > 0) split_str += ", ";
                        split_str += std::to_string(pp_layer_splits[s]);
                    }
                    AILA_LOG_INFO("[Qwen3.5 PP] Auto layer split (spec_tail=%s): [%s]",
                                  auto_dflash2 ? "DFlash2" : "none", split_str.c_str());
                }
                int sum_layers = 0;
                for (int n : pp_layer_splits) {
                    if (n <= 0) {
                        if (error_message) *error_message = "AILA_PP_SPLIT entries must be positive";
                        return false;
                    }
                    sum_layers += n;
                }
                if (sum_layers != cfg_.num_hidden_layers) {
                    if (error_message) {
                        *error_message = "AILA_PP_SPLIT sum (" + std::to_string(sum_layers) +
                                         ") does not match num_hidden_layers (" +
                                         std::to_string(cfg_.num_hidden_layers) + ")";
                    }
                    return false;
                }
                int share_count_0 = 0;
                for (int d : pp_device_indices) {
                    if (d == pp_device_indices[0]) ++share_count_0;
                }
                stage_cfg_.stage_id = 0;
                stage_cfg_.stage_count = stages;
                stage_cfg_.layer_begin = 0;
                stage_cfg_.layer_end = pp_layer_splits[0];
                stage_cfg_.vram_share_divisor = std::max(1, share_count_0);
                AILA_LOG_INFO("[Qwen3.5 PP] Head Stage 0/%d configured: layers=[%d,%d) dev=%d vram_divisor=%d",
                              stages, stage_cfg_.layer_begin, stage_cfg_.layer_end,
                              pp_device_indices[0], stage_cfg_.vram_share_divisor);
            }
        }
    }
    const int stage_l_begin = stage_layer_begin();
    const int stage_l_end = stage_layer_end();

    hidden_size_ = cfg_.hidden_size;
    ff_dim_ = cfg_.intermediate_size;
    max_seq_len_ = max_seq_len;

    full_q_heads_ = cfg_.num_attention_heads;
    full_kv_heads_ = cfg_.num_key_value_heads;
    full_head_dim_ = cfg_.head_dim;
    full_q_dim_ = full_q_heads_ * full_head_dim_;
    full_kv_dim_ = full_kv_heads_ * full_head_dim_;
    full_q_proj_dim_ = cfg_.attn_output_gate ? (2 * full_q_dim_) : full_q_dim_;
    full_fused_qkv_dim_ = full_q_proj_dim_ + 2 * full_kv_dim_;

    linear_q_heads_ = cfg_.linear_num_key_heads;
    linear_kv_heads_ = cfg_.linear_num_value_heads;
    linear_head_dim_ = cfg_.linear_key_head_dim;
    linear_q_dim_ = linear_q_heads_ * linear_head_dim_;
    linear_kv_dim_ = linear_kv_heads_ * cfg_.linear_value_head_dim;
    linear_qkv_dim_ = linear_q_dim_ + linear_q_dim_ + linear_kv_dim_;
    linear_z_dim_ = linear_kv_dim_;
    linear_all_dim_ = linear_qkv_dim_ + linear_z_dim_ + 2 * linear_kv_heads_;
    linear_conv_kernel_dim_ = std::max(1, cfg_.linear_conv_kernel_dim);
    linear_conv_channels_ = linear_qkv_dim_;
    use_delta_linear_ = requested_delta_linear;

    bool force_direct_tied_lm_head = policy_.q35_direct_tied_lm_head;
    bool allow_unsupported_legacy_linear = policy_.q35_allow_unsupported_legacy_linear;
    bool experimental_gqa_fastpath = policy_.q35_experimental_gqa_fastpath;
    bool experimental_grouped_linear_gpu = policy_.q35_experimental_grouped_linear_gpu;
    bool force_host_grouped_linear = policy_.q35_force_host_grouped_linear;
    decode_ffn_custom_enabled_ = (!is_nf4_ &&
                                  hidden_size_ == kDecodeFfnHidden &&
                                  ff_dim_ == kDecodeFfnIntermediate);
    bool is_exact_q35_0p8b_spec = is_exact_qwen35_hybrid_0p8b_spec(cfg_);
    if (!is_nf4_ && !use_delta_linear_ && linear_kv_heads_ > linear_q_heads_ && !allow_unsupported_legacy_linear) {
        AILA_LOG_WARN("[Qwen3.5] Legacy linear-attn fallback is unsupported when value heads exceed key heads (q_heads=%d kv_heads=%d), forcing delta path. Set AILA_Q35_ALLOW_UNSUPPORTED_LEGACY_LINEAR=1 to override.",
                      linear_q_heads_, linear_kv_heads_);
        use_delta_linear_ = true;
    }

    int linear_conv_rows = std::max(0, linear_conv_kernel_dim_ - 1);
    bool default_grouped_linear_fastpath = supports_default_grouped_linear_delta_fastpath(
        linear_q_heads_,
        linear_kv_heads_,
        linear_head_dim_,
        cfg_.linear_value_head_dim,
        linear_conv_kernel_dim_,
        linear_conv_rows);
    bool linear_fastpath_eligible = supports_linear_delta_gqa_fastpath(
        linear_q_heads_,
        linear_kv_heads_,
        linear_head_dim_,
        cfg_.linear_value_head_dim,
        linear_conv_kernel_dim_,
        linear_conv_rows,
        experimental_gqa_fastpath || default_grouped_linear_fastpath);
    bool use_grouped_linear_gpu_default = !force_host_grouped_linear && default_grouped_linear_fastpath;
    bool use_grouped_linear_gpu_experimental =
        !use_grouped_linear_gpu_default && !force_host_grouped_linear && experimental_grouped_linear_gpu;
    int linear_gqa_group_size = linear_delta_gqa_group_size(linear_q_heads_, linear_kv_heads_);

    max_attn_heads_ = std::max(full_q_heads_, linear_q_heads_);
    max_qkv_dim_ = std::max(full_q_proj_dim_, linear_qkv_dim_);
    max_attn_dim_ = std::max(full_q_dim_, linear_kv_dim_);

    Tensor upload_staging;
    constexpr size_t slot_bytes = 8u << 20;
#ifdef _WIN32
    const bool stage_uploads = stage_cfg_.is_pipeline() &&
        aila::env::read_flag("AILA_Q35_PP_PINNED_LOAD", true);
#else
    constexpr bool stage_uploads = false;
#endif
    if (stage_uploads) upload_staging = Tensor::allocate_host(ctx, {2, slot_bytes}, aila::DType::u8);
    auto ensure_weight = [&](const std::string& name) -> Tensor& {
        if (!weights.has(name) && weights.has_host(name)) {
            if (stage_uploads) {
                const auto host = weights.host_view(name);
                if (host.bytes && host.bytes < (1u << 20)) {
                    Tensor device = Tensor::allocate(ctx, host.shape, to_aila_dtype(host.dtype));
                    if (device.size_bytes() != host.bytes) throw std::runtime_error("Qwen3.5 upload size mismatch: " + name);
                    std::memcpy(upload_staging.data(), host.ptr, host.bytes);
                    ctx.memcpy_h2d(device.data(), upload_staging.data(), host.bytes);
                    weights.put(name, std::move(device));
                    return weights.get(name);
                }
            }
            return weights.upload(name, ctx);
        }
        return weights.get(name);
    };
    auto transpose_weight = [&](const std::string& name) -> Tensor* {
        Tensor& src = ensure_weight(name);
        int64_t out_f = src.shape(0);
        int64_t in_f = src.shape(1);
        Tensor dst = Tensor::allocate(ctx, {in_f, out_f}, src.dtype());
        ops::transpose(ctx, src, dst);
        ctx.synchronize();
        weights.replace(name, std::move(dst));
        return &weights.get(name);
    };
    auto plus_one_norm_weight = [&](const std::string& name) -> Tensor* {
        if (stage_uploads && !weights.has(name) && weights.has_host(name)) {
            const auto host = weights.host_view(name);
            if (host.dtype == DT_BF16 && host.bytes <= upload_staging.size_bytes()) {
                Tensor dst = Tensor::allocate(ctx, host.shape, aila::DType::bf16);
                if (dst.size_bytes() != host.bytes) throw std::runtime_error("Qwen3.5 norm size mismatch: " + name);
                const auto* values = reinterpret_cast<const bf16*>(host.ptr);
                auto* out = upload_staging.data_as<bf16>();
                for (size_t i = 0; i < host.bytes / sizeof(bf16); ++i) out[i] = bf16(float(values[i]) + 1.0f);
                ctx.memcpy_h2d(dst.data(), out, host.bytes);
                weights.put(name, std::move(dst));
                return &weights.get(name);
            }
        }
        Tensor& src = ensure_weight(name);
        if (src.dtype() != aila::DType::bf16) {
            return &src;
        }
        size_t n = (size_t)src.numel();
        std::vector<bf16> host(n);
        ctx.memcpy_d2h(host.data(), src.data(), n * sizeof(bf16));
        for (size_t i = 0; i < n; ++i) {
            host[i] = bf16(static_cast<float>(host[i]) + 1.0f);
        }
        Tensor dst = Tensor::allocate(ctx, src.shape(), src.dtype());
        ctx.memcpy_h2d(dst.data(), host.data(), n * sizeof(bf16));
        weights.replace(name, std::move(dst));
        return &weights.get(name);
    };
    auto ensure_f32_weight = [&](const std::string& name) -> Tensor* {
        Tensor& src = ensure_weight(name);
        if (src.dtype() == aila::DType::f32) {
            return &src;
        }
        if (src.dtype() != aila::DType::bf16) {
            if (error_message) {
                *error_message = "Qwen35HybridBackend: expected bf16/f32 tensor for " + name;
            }
            return nullptr;
        }
        size_t n = (size_t)src.numel();
        std::vector<bf16> host_bf16(n);
        std::vector<float> host_f32(n);
        ctx.memcpy_d2h(host_bf16.data(), src.data(), n * sizeof(bf16));
        for (size_t i = 0; i < n; ++i) {
            host_f32[i] = static_cast<float>(host_bf16[i]);
        }
        Tensor dst = Tensor::allocate(ctx, src.shape(), aila::DType::f32);
        ctx.memcpy_h2d(dst.data(), host_f32.data(), n * sizeof(float));
        weights.replace(name, std::move(dst));
        return &weights.get(name);
    };
    auto erase_language_weight = [&](const std::string& name) {
        if (name.rfind("model.language_model.", 0) == 0 && weights.has(name)) {
            weights.erase(name);
        }
    };
    auto erase_bnb_aux_only = [&](const std::string& name) {
        erase_language_weight(name + ".quant_state.bitsandbytes__nf4");
        erase_language_weight(name + ".absmax");
        erase_language_weight(name + ".nested_absmax");
        erase_language_weight(name + ".nested_quant_map");
        erase_language_weight(name + ".absmax.bitsandbytes__nf4");
        erase_language_weight(name + ".nested_absmax.bitsandbytes__nf4");
        erase_language_weight(name + ".nested_quant_map.bitsandbytes__nf4");
    };
    auto erase_bnb_weight = [&](const std::string& name) {
        erase_language_weight(name);
        erase_bnb_aux_only(name);
        // NOTE: quant_map is NOT erased — fused linears still reference it.
    };
    // On Windows the driver would otherwise have to pin a new, potentially
    // non-resident mmap range for each projection. Reuse two bounded USM
    // slots, overlapping the CPU read with the previous H2D transfer.
    auto upload_tensor = [&](const std::string& name) {
        const auto start = std::chrono::steady_clock::now();
        if (stage_uploads) {
            const auto host = weights.host_view(name);
            if (host.bytes >= (1u << 20)) {
                Tensor device = Tensor::allocate(ctx, host.shape, to_aila_dtype(host.dtype));
                if (device.size_bytes() != host.bytes) {
                    throw std::runtime_error("Qwen3.5 upload size mismatch: " + name);
                }
                const auto allocated = std::chrono::steady_clock::now();
                std::chrono::steady_clock::duration read_time{};
                std::array<sycl::event, 2> pending;
                size_t slot = 0;
                try {
                    for (size_t off = 0; off < host.bytes; off += slot_bytes, slot ^= 1) {
                        const size_t len = std::min(slot_bytes, host.bytes - off);
                        auto* tmp = upload_staging.data_as<uint8_t>() + slot * slot_bytes;
                        if (off >= 2 * slot_bytes) pending[slot].wait_and_throw();
                        const auto read_begin = std::chrono::steady_clock::now();
                        std::memcpy(tmp, host.ptr + off, len);
                        read_time += std::chrono::steady_clock::now() - read_begin;
                        pending[slot] = ctx.memcpy_h2d_async(device.data_as<uint8_t>() + off, tmp, len);
                    }
                    pending[slot ^ 1].wait_and_throw(); // in-order queue, both slots reusable
                } catch (...) {
                    for (auto& ev : pending) ev.wait();
                    throw;
                }
                const auto done = std::chrono::steady_clock::now();
                if (done - start > std::chrono::seconds(1)) {
                    using Ms = std::chrono::duration<double, std::milli>;
                    AILA_LOG_INFO("[Qwen3.5 load] slow %s alloc=%.1fms read=%.1fms upload_wait=%.1fms",
                                  name.c_str(), Ms(allocated - start).count(), Ms(read_time).count(),
                                  Ms(done - allocated - read_time).count());
                }
                weights.put(name, std::move(device));
                return;
            }
        }
        ensure_weight(name);
        const auto elapsed = std::chrono::steady_clock::now() - start;
        if (elapsed > std::chrono::seconds(1)) {
            AILA_LOG_INFO("[Qwen3.5 load] slow direct upload %s: %.1fms", name.c_str(),
                          std::chrono::duration<double, std::milli>(elapsed).count());
        }
    };
    auto upload_bnb_weight = [&](const std::string& name) {
        const std::string suffixes[] = {
            "",
            ".absmax",
            ".quant_map",
            ".nested_absmax",
            ".nested_quant_map",
            ".quant_state.bitsandbytes__nf4",
        };
        for (const auto& suffix : suffixes) {
            const std::string full = name + suffix;
            if (!weights.has(full) && weights.has_host(full)) {
                upload_tensor(full);
            }
        }
    };
    auto init_nf4_proj = [&](const std::string& name, Projection& proj) -> bool {
        std::string local_error;
        if (stage_uploads && !weights.has(name) && weights.has_host(name)) {
            const auto begin = std::chrono::steady_clock::now();
            Bnb4BitHostWeightRef host;
            if (!LoadBnb4BitHostRef(weights, name, host, &local_error)) {
                if (error_message) *error_message = local_error;
                return false;
            }
            if (static_cast<size_t>(host.absmax.numel()) <= upload_staging.size_bytes() / sizeof(float)) {
                const auto indexed = std::chrono::steady_clock::now();
                upload_tensor(name);
                const auto uploaded = std::chrono::steady_clock::now();
                Tensor& codebook = ensure_weight(name + ".quant_map");
                const auto mapped = std::chrono::steady_clock::now();
                // upload_tensor waits for both slots before returning. Reuse them
                // for the final FP32 scales instead of bouncing metadata via VRAM.
                proj.InitNf4FromHost(ctx, host, weights.get(name), codebook, upload_staging);
                const auto end = std::chrono::steady_clock::now();
                if (end - begin > std::chrono::seconds(1)) {
                    using Ms = std::chrono::duration<double, std::milli>;
                    AILA_LOG_INFO("[Qwen3.5 load] slow NF4 %s index=%.1fms packed=%.1fms codebook=%.1fms scales=%.1fms",
                                  name.c_str(), Ms(indexed - begin).count(), Ms(uploaded - indexed).count(),
                                  Ms(mapped - uploaded).count(), Ms(end - mapped).count());
                }
                return true;
            }
        }
        upload_bnb_weight(name);
        Bnb4BitWeightRef ref;
        if (!LoadBnb4BitWeightRef(ctx, weights, name, ref, &local_error)) {
            if (error_message) *error_message = local_error;
            return false;
        }
        if (!proj.InitNf4(ctx, ref, &local_error)) {
            if (error_message) *error_message = local_error;
            return false;
        }
        return true;
    };

    auto fuse_cols = [&](std::initializer_list<Tensor*> parts_list) {
        std::vector<aurex::TensorView> views;
        views.reserve(parts_list.size());
        int64_t rows = 0;
        int64_t total_cols = 0;
        aila::DType dtype = aila::DType::bf16;
        for (Tensor* t : parts_list) {
            if (views.empty()) {
                rows = t->shape(0);
                dtype = t->dtype();
            }
            views.push_back(aurex::TensorView::make_2d(
                t->data(), rows, t->shape(1), aurex::DType::BF16));
            total_cols += t->shape(1);
        }

        Tensor out = Tensor::allocate(ctx, {rows, total_cols}, dtype);
        const auto ov = aurex::TensorView::make_2d(
            out.data(), rows, total_cols, aurex::DType::BF16);
        aurex::concat(ctx.aurex(), views, ov, 1);
        return out;
    };

    auto populate_host_linear_params = [&](Layer& layer, const std::string& prefix) -> bool {
        layer.linear_norm_weight = ensure_f32_weight(prefix + "linear_attn.norm.weight");
        layer.linear_A_log = ensure_f32_weight(prefix + "linear_attn.A_log");
        layer.linear_dt_bias = &ensure_weight(prefix + "linear_attn.dt_bias");
        layer.linear_conv1d_weight = &ensure_weight(prefix + "linear_attn.conv1d.weight");
        if (!layer.linear_norm_weight || !layer.linear_A_log) {
            return false;
        }

        layer.host_linear_A_negexp.resize((size_t)linear_kv_heads_);
        layer.host_linear_dt_bias.resize((size_t)linear_kv_heads_);
        layer.host_linear_norm.resize((size_t)cfg_.linear_value_head_dim);
        layer.host_linear_conv.resize((size_t)linear_conv_channels_ * linear_conv_kernel_dim_);

        std::vector<float> host_a((size_t)linear_kv_heads_);
        ctx.memcpy_d2h(host_a.data(), layer.linear_A_log->data(),
                       host_a.size() * sizeof(float));
        for (int h = 0; h < linear_kv_heads_; ++h) {
            layer.host_linear_A_negexp[(size_t)h] = -std::exp(host_a[(size_t)h]);
        }

        {
            std::vector<bf16> host_dt((size_t)linear_kv_heads_);
            ctx.memcpy_d2h(host_dt.data(), layer.linear_dt_bias->data(),
                           host_dt.size() * sizeof(bf16));
            for (int h = 0; h < linear_kv_heads_; ++h) {
                layer.host_linear_dt_bias[(size_t)h] = static_cast<float>(host_dt[(size_t)h]);
            }
        }

        {
            std::vector<float> host_norm((size_t)cfg_.linear_value_head_dim);
            ctx.memcpy_d2h(host_norm.data(), layer.linear_norm_weight->data(),
                           host_norm.size() * sizeof(float));
            layer.host_linear_norm = std::move(host_norm);
        }

        {
            size_t n_conv = (size_t)linear_conv_channels_ * (size_t)linear_conv_kernel_dim_;
            std::vector<bf16> conv_raw(n_conv);
            ctx.memcpy_d2h(conv_raw.data(), layer.linear_conv1d_weight->data(),
                           n_conv * sizeof(bf16));
            for (size_t idx = 0; idx < n_conv; ++idx) {
                layer.host_linear_conv[idx] = static_cast<float>(conv_raw[idx]);
            }
        }
        return true;
    };

    // Build the independent contexts and copy the read-only host index before
    // either loader changes its own device tensor table. The future is declared
    // last so even an early return joins it before the peer storage is released.
    std::vector<Context::GpuDeviceInfo> gpus;
    std::vector<PeerStage> loading_peers;
    std::string peer_error;
    std::future<bool> peer_load;
    const bool dual_device = pp_device_indices.size() == 2 && pp_device_indices[0] != pp_device_indices[1];
    const bool parallel_load = dual_device && aila::env::read_flag("AILA_Q35_PP_PARALLEL_LOAD", true);
    if (stage_cfg_.stage_id == 0 && pp_device_indices.size() >= 2) {
        gpus = Context::enumerate_gpu_devices(/*discrete_only=*/false);
        if (gpus.empty()) {
            if (error_message) *error_message = "Qwen3.5 PP: no Level Zero GPU devices found";
            return false;
        }
        std::vector<sycl::device> stage_devs;
        stage_devs.reserve(pp_device_indices.size());
        for (int dev_idx : pp_device_indices) {
            if (dev_idx < 0 || dev_idx >= static_cast<int>(gpus.size())) {
                if (error_message) {
                    *error_message = "Qwen3.5 PP: requested device index " + std::to_string(dev_idx) +
                                     " out of range (detected " + std::to_string(gpus.size()) + " GPU(s))";
                }
                return false;
            }
            stage_devs.push_back(gpus[static_cast<size_t>(dev_idx)].device);
        }

        const sycl::context stage0_sycl_ctx = ctx.queue().get_context();
        const auto stage0_ctx_devs = stage0_sycl_ctx.get_devices();
        std::vector<sycl::device> peer_devs(stage_devs.begin() + 1, stage_devs.end());
        auto peer_sycl_ctxs = Context::build_stage_sycl_contexts(peer_devs);

        loading_peers.reserve(pp_device_indices.size() - 1);
        int cursor = pp_layer_splits[0];
        for (size_t s = 1; s < pp_device_indices.size(); ++s) {
            PeerStage peer;
            peer.device_index = pp_device_indices[s];
            const sycl::device& target_dev = stage_devs[s];
#ifdef _WIN32
            constexpr bool kDefaultSharedCtx = false;
#else
            constexpr bool kDefaultSharedCtx = true;
#endif
            const bool allow_shared_ctx = aila::env::read_flag("AILA_PP_SHARED_CTX", kDefaultSharedCtx);
            const bool in_stage0_ctx = allow_shared_ctx &&
                std::find(stage0_ctx_devs.begin(), stage0_ctx_devs.end(), target_dev) != stage0_ctx_devs.end();
            const sycl::context& target_sycl_ctx =
                in_stage0_ctx ? stage0_sycl_ctx : peer_sycl_ctxs[s - 1];
            peer.ctx = std::make_unique<Context>(target_sycl_ctx, target_dev);
            peer.weights.borrow_host_index_from(weights, peer.ctx.get());
            peer.backend = std::make_unique<Qwen35HybridBackend>();
            peer.worker = std::make_unique<StageWorker>();

            if (has_explicit_policy_) {
                peer.backend->policy_ = policy_;
                peer.backend->has_explicit_policy_ = true;
            }
            int share_div = 0;
            for (size_t k = 0; k < pp_device_indices.size(); ++k) {
                if (pp_device_indices[k] == pp_device_indices[s]) ++share_div;
            }
            PipelineStageConfig pcfg{};
            pcfg.stage_id = static_cast<int>(s);
            pcfg.stage_count = static_cast<int>(pp_device_indices.size());
            pcfg.layer_begin = cursor;
            pcfg.layer_end = cursor + pp_layer_splits[s];
            pcfg.vram_share_divisor = std::max(1, share_div);
            cursor += pp_layer_splits[s];
            peer.backend->SetPipelineStageConfig(pcfg);

            AILA_LOG_INFO("[Qwen3.5 PP] Loading follower Stage %d/%d: layers=[%d,%d) dev=%d (%s) vram_divisor=%d",
                          pcfg.stage_id, pcfg.stage_count, pcfg.layer_begin, pcfg.layer_end,
                          peer.device_index, gpus[static_cast<size_t>(peer.device_index)].name.c_str(),
                          pcfg.vram_share_divisor);
            loading_peers.push_back(std::move(peer));
        }
        peer_load = std::async(parallel_load ? std::launch::async : std::launch::deferred, [&] {
            for (auto& peer : loading_peers) {
                if (!peer.backend->load(*peer.ctx, peer.weights, spec, max_seq_len, &peer_error)) return false;
            }
            return true;
        });
    }
    const auto layers_begin = std::chrono::steady_clock::now();

    const std::string embed_name = "model.language_model.embed_tokens.weight";
    const bool large_hybrid_model = (hidden_size_ >= 4096 || cfg_.num_hidden_layers >= 48);
    if (stage_cfg_.is_first_stage()) {
        bool want_host_embed = large_hybrid_model;
        aila::env::read_flag_if_present("AILA_Q35_HOST_EMBED", &want_host_embed);
        if (want_host_embed && weights.has_host(embed_name)) {
            const HostTensorView host_view = weights.host_view(embed_name);
            if (host_view.valid() && host_view.dtype == DT_BF16 &&
                host_view.shape.size() == 2 && host_view.shape[1] == hidden_size_) {
                embed_host_ = host_view;
                embed_weight_ = nullptr;
                if (weights.has(embed_name)) {
                    weights.erase(embed_name);
                }
                AILA_LOG_INFO("[Qwen3.5] embed_tokens kept on host mmap (%.1f MB VRAM saved)",
                              static_cast<double>(host_view.bytes) / (1024.0 * 1024.0));
            }
        }
        if (!embed_host_.valid()) {
            embed_weight_ = &ensure_weight(embed_name);
        }
    }

    layers_.clear();
    fused_weights_.clear();
    layers_.resize(cfg_.num_hidden_layers);
    fused_weights_.reserve(static_cast<size_t>(std::max(1, stage_l_end - stage_l_begin)) * 6 + 1);

    const bool q35_prefill_xmx = is_nf4_
        ? policy_.q35_prefill_xmx.value_or(false)
        : false;
    const bool compact_nf4_absmax = is_nf4_ && large_hybrid_model && !q35_prefill_xmx;
    size_t compact_absmax_saved_bytes = 0;
    const bool bf16_prepare_gemv = !decode_ffn_custom_enabled_;
    const bool profile_load = aila::env::read_flag("AILA_PP_PROFILE", false);

    for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
        auto& layer = layers_[i];
        bool is_linear = true;
        if (i < static_cast<int>(cfg_.layer_types.size())) {
            is_linear = (cfg_.layer_types[(size_t)i] == "linear_attention");
        } else {
            is_linear = ((i + 1) % 4 != 0);
        }
        layer.is_linear = is_linear;
        if (i < stage_l_begin || i >= stage_l_end) {
            continue;
        }
        const auto layer_start = std::chrono::steady_clock::now();
        std::string prefix = "model.language_model.layers." + std::to_string(i) + ".";
        std::vector<std::string> weights_to_erase;
        std::vector<std::string> bnb_aux_to_erase;

        // Qwen3.5 RMSNorm uses (1 + weight) instead of direct weight multiply.
        layer.input_ln_weight = plus_one_norm_weight(prefix + "input_layernorm.weight");
        layer.post_attn_ln_weight = plus_one_norm_weight(prefix + "post_attention_layernorm.weight");
        const auto norms_done = std::chrono::steady_clock::now();
        auto attention_done = norms_done, projections_done = norms_done, fusion_done = norms_done;

        if (is_nf4_) {
            if (is_linear) {
                if (!init_nf4_proj(prefix + "linear_attn.out_proj.weight", layer.linear_o_proj)) {
                    return false;
                }
                bnb_aux_to_erase.push_back(prefix + "linear_attn.out_proj.weight");
                Projection linear_qkv_proj;
                Projection linear_z_proj;
                Projection linear_a_proj;
                Projection linear_b_proj;
                if (!init_nf4_proj(prefix + "linear_attn.in_proj_qkv.weight", linear_qkv_proj) ||
                    !init_nf4_proj(prefix + "linear_attn.in_proj_z.weight", linear_z_proj) ||
                    !init_nf4_proj(prefix + "linear_attn.in_proj_a.weight", linear_a_proj) ||
                    !init_nf4_proj(prefix + "linear_attn.in_proj_b.weight", linear_b_proj)) {
                    return false;
                }
                std::string fused_error;
                if (!layer.linear_all_proj.InitNf4FusedRows(ctx,
                                                            linear_qkv_proj,
                                                            linear_z_proj,
                                                            linear_a_proj,
                                                            linear_b_proj,
                                                            &fused_error)) {
                    if (error_message) *error_message = fused_error;
                    return false;
                }
                weights_to_erase.push_back(prefix + "linear_attn.in_proj_qkv.weight");
                weights_to_erase.push_back(prefix + "linear_attn.in_proj_z.weight");
                weights_to_erase.push_back(prefix + "linear_attn.in_proj_a.weight");
                weights_to_erase.push_back(prefix + "linear_attn.in_proj_b.weight");

                if (!populate_host_linear_params(layer, prefix)) {
                    return false;
                }
            } else {
                if (!init_nf4_proj(prefix + "self_attn.o_proj.weight", layer.o_proj)) {
                    return false;
                }
                bnb_aux_to_erase.push_back(prefix + "self_attn.o_proj.weight");
                Projection q_proj;
                Projection k_proj;
                Projection v_proj;
                if (!init_nf4_proj(prefix + "self_attn.q_proj.weight", q_proj) ||
                    !init_nf4_proj(prefix + "self_attn.k_proj.weight", k_proj) ||
                    !init_nf4_proj(prefix + "self_attn.v_proj.weight", v_proj)) {
                    return false;
                }
                std::string fused_error;
                if (!layer.qkv_proj.InitNf4FusedRows(ctx, q_proj, k_proj, v_proj, &fused_error)) {
                    if (error_message) *error_message = fused_error;
                    return false;
                }
                weights_to_erase.push_back(prefix + "self_attn.q_proj.weight");
                weights_to_erase.push_back(prefix + "self_attn.k_proj.weight");
                weights_to_erase.push_back(prefix + "self_attn.v_proj.weight");
                layer.q_norm_weight = plus_one_norm_weight(prefix + "self_attn.q_norm.weight");
                layer.k_norm_weight = plus_one_norm_weight(prefix + "self_attn.k_norm.weight");
            }

            attention_done = std::chrono::steady_clock::now();
            Projection gate_proj;
            Projection up_proj;
            if (!init_nf4_proj(prefix + "mlp.gate_proj.weight", gate_proj) ||
                !init_nf4_proj(prefix + "mlp.up_proj.weight", up_proj) ||
                !init_nf4_proj(prefix + "mlp.down_proj.weight", layer.down_proj)) {
                return false;
            }
            projections_done = std::chrono::steady_clock::now();
            std::string fused_gate_up_error;
            if (!layer.gate_up_proj.InitNf4FusedRows(ctx, gate_proj, up_proj, &fused_gate_up_error)) {
                if (error_message) *error_message = fused_gate_up_error;
                return false;
            }
            fusion_done = std::chrono::steady_clock::now();
            auto configure_nf4_prefill = [&](Projection& p) {
                p.SetAllowAsyncDequant(true);
                p.SetDirectPrefillIo(true);
                if (q35_prefill_xmx) {
                    p.SetAllowDenseXmx(true);
                    if (embed_host_.valid() || cfg_.hidden_size >= 4096) {
                        p.SetForceDenseXmx(true);
                    }
                }
                if (compact_nf4_absmax && p.IsNf4()) {
                    const size_t before_bytes = p.AsNf4()->absmax_f32_tensor().valid()
                        ? p.AsNf4()->absmax_f32_tensor().size_bytes() : 0;
                    if (p.CompactAbsmaxToBf16(ctx) && before_bytes > 0) {
                        compact_absmax_saved_bytes += before_bytes / 2;
                    }
                }
            };
            configure_nf4_prefill(layer.linear_o_proj);
            configure_nf4_prefill(layer.linear_all_proj);
            configure_nf4_prefill(layer.linear_qkv_proj);
            configure_nf4_prefill(layer.linear_z_proj);
            configure_nf4_prefill(layer.o_proj);
            configure_nf4_prefill(layer.qkv_proj);
            configure_nf4_prefill(layer.gate_up_proj);
            configure_nf4_prefill(layer.down_proj);
            weights_to_erase.push_back(prefix + "mlp.gate_proj.weight");
            weights_to_erase.push_back(prefix + "mlp.up_proj.weight");
            bnb_aux_to_erase.push_back(prefix + "mlp.down_proj.weight");
        } else {
            if (is_linear) {
                Tensor* o_w = transpose_weight(prefix + "linear_attn.out_proj.weight");
                layer.linear_o_proj.InitBf16(ctx, *o_w, linear_kv_dim_, hidden_size_, true, bf16_prepare_gemv);

                if (use_delta_linear_) {
                    Tensor* qkv_w = transpose_weight(prefix + "linear_attn.in_proj_qkv.weight");
                    Tensor* z_w = transpose_weight(prefix + "linear_attn.in_proj_z.weight");
                    Tensor* a_w = transpose_weight(prefix + "linear_attn.in_proj_a.weight");
                    Tensor* b_w = transpose_weight(prefix + "linear_attn.in_proj_b.weight");
                    fused_weights_.push_back(fuse_cols({qkv_w, z_w, a_w, b_w}));
                    layer.linear_all_proj.InitBf16(ctx, fused_weights_.back(), hidden_size_, linear_all_dim_,
                                                   true, bf16_prepare_gemv);
                    weights_to_erase.push_back(prefix + "linear_attn.in_proj_qkv.weight");
                    weights_to_erase.push_back(prefix + "linear_attn.in_proj_z.weight");
                    weights_to_erase.push_back(prefix + "linear_attn.in_proj_a.weight");
                    weights_to_erase.push_back(prefix + "linear_attn.in_proj_b.weight");

                    if (decode_ffn_custom_enabled_) {
                        Tensor linear_all_jm = Tensor::allocate(ctx,
                                                                {(int64_t)linear_all_dim_, (int64_t)hidden_size_},
                                                                fused_weights_.back().dtype());
                        ops::transpose(ctx, fused_weights_.back(), linear_all_jm);
                        fused_weights_.push_back(std::move(linear_all_jm));
                        layer.linear_all_weight_jm = &fused_weights_.back();
                    }

                    if (!populate_host_linear_params(layer, prefix)) {
                        return false;
                    }
                } else {
                    Tensor* qkv_w = transpose_weight(prefix + "linear_attn.in_proj_qkv.weight");
                    Tensor* z_w = transpose_weight(prefix + "linear_attn.in_proj_z.weight");
                    layer.linear_qkv_proj.InitBf16(ctx, *qkv_w, hidden_size_, linear_qkv_dim_, true, bf16_prepare_gemv);
                    layer.linear_z_proj.InitBf16(ctx, *z_w, hidden_size_, linear_z_dim_, true, bf16_prepare_gemv);
                    weights_to_erase.push_back(prefix + "linear_attn.in_proj_a.weight");
                    weights_to_erase.push_back(prefix + "linear_attn.in_proj_b.weight");
                    layer.linear_norm_weight = nullptr;
                    layer.linear_A_log = nullptr;
                    layer.linear_dt_bias = nullptr;
                    layer.linear_conv1d_weight = nullptr;
                    layer.host_linear_A_negexp.clear();
                    layer.host_linear_dt_bias.clear();
                    layer.host_linear_norm.clear();
                    layer.host_linear_conv.clear();
                }

                if (decode_ffn_custom_enabled_) {
                    Tensor linear_o_jm = Tensor::allocate(ctx,
                                                          {(int64_t)hidden_size_, (int64_t)linear_kv_dim_},
                                                          o_w->dtype());
                    ops::transpose(ctx, *o_w, linear_o_jm);
                    fused_weights_.push_back(std::move(linear_o_jm));
                    layer.linear_o_weight_jm = &fused_weights_.back();
                }
            } else {
                Tensor* q_w = transpose_weight(prefix + "self_attn.q_proj.weight");
                Tensor* k_w = transpose_weight(prefix + "self_attn.k_proj.weight");
                Tensor* v_w = transpose_weight(prefix + "self_attn.v_proj.weight");
                Tensor* o_w = transpose_weight(prefix + "self_attn.o_proj.weight");
                fused_weights_.push_back(fuse_cols({q_w, k_w, v_w}));
                layer.qkv_proj.InitBf16(ctx, fused_weights_.back(), hidden_size_, full_fused_qkv_dim_,
                                        true, bf16_prepare_gemv);
                layer.o_proj.InitBf16(ctx, *o_w, full_q_dim_, hidden_size_, true, bf16_prepare_gemv);
                weights_to_erase.push_back(prefix + "self_attn.q_proj.weight");
                weights_to_erase.push_back(prefix + "self_attn.k_proj.weight");
                weights_to_erase.push_back(prefix + "self_attn.v_proj.weight");
                if (decode_ffn_custom_enabled_) {
                    Tensor qkv_jm = Tensor::allocate(ctx,
                                                     {(int64_t)full_fused_qkv_dim_, (int64_t)hidden_size_},
                                                     fused_weights_.back().dtype());
                    ops::transpose(ctx, fused_weights_.back(), qkv_jm);
                    fused_weights_.push_back(std::move(qkv_jm));
                    layer.qkv_weight_jm = &fused_weights_.back();

                    Tensor o_jm = Tensor::allocate(ctx,
                                                   {(int64_t)hidden_size_, (int64_t)full_q_dim_},
                                                   o_w->dtype());
                    ops::transpose(ctx, *o_w, o_jm);
                    fused_weights_.push_back(std::move(o_jm));
                    layer.o_weight_jm = &fused_weights_.back();
                }
                layer.q_norm_weight = plus_one_norm_weight(prefix + "self_attn.q_norm.weight");
                layer.k_norm_weight = plus_one_norm_weight(prefix + "self_attn.k_norm.weight");
            }

            Tensor* gate_w = transpose_weight(prefix + "mlp.gate_proj.weight");
            Tensor* up_w = transpose_weight(prefix + "mlp.up_proj.weight");
            Tensor* down_w = transpose_weight(prefix + "mlp.down_proj.weight");
            fused_weights_.push_back(fuse_cols({gate_w, up_w}));
            Tensor* gate_up_w = &fused_weights_.back();
            layer.gate_up_proj.InitBf16(ctx, *gate_up_w, hidden_size_, 2 * ff_dim_, true, bf16_prepare_gemv);
            layer.down_proj.InitBf16(ctx, *down_w, ff_dim_, hidden_size_, true, bf16_prepare_gemv);
            weights_to_erase.push_back(prefix + "mlp.gate_proj.weight");
            weights_to_erase.push_back(prefix + "mlp.up_proj.weight");

            if (decode_ffn_custom_enabled_) {
                Tensor gate_up_jm = Tensor::allocate(ctx,
                                                     {(int64_t)(2 * ff_dim_), (int64_t)hidden_size_},
                                                     gate_up_w->dtype());
                ops::transpose(ctx, *gate_up_w, gate_up_jm);
                fused_weights_.push_back(std::move(gate_up_jm));
                layer.gate_up_weight_jm = &fused_weights_.back();

                Tensor down_jm = Tensor::allocate(ctx,
                                                  {(int64_t)hidden_size_, (int64_t)ff_dim_},
                                                  down_w->dtype());
                ops::transpose(ctx, *down_w, down_jm);
                fused_weights_.push_back(std::move(down_jm));
                layer.down_weight_jm = &fused_weights_.back();
            }
        }

        const auto configure_done = std::chrono::steady_clock::now();
        auto sync_done = configure_done;
        if (!weights_to_erase.empty() || !bnb_aux_to_erase.empty()) {
            ctx.synchronize();
            sync_done = std::chrono::steady_clock::now();
            for (const auto& name : weights_to_erase) {
                if (is_nf4_) erase_bnb_weight(name);
                else erase_language_weight(name);
            }
            for (const auto& name : bnb_aux_to_erase) {
                erase_bnb_aux_only(name);
            }
        }
        const double layer_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - layer_start).count();
        if (profile_load || layer_ms > 1000.0) {
            AILA_LOG_INFO("[Qwen3.5 load] stage=%d layer=%d elapsed=%.1fms", stage_cfg_.stage_id, i, layer_ms);
            if (is_nf4_) {
                using Ms = std::chrono::duration<double, std::milli>;
                AILA_LOG_INFO("[Qwen3.5 NF4] stage=%d layer=%d norm=%.1f attention=%.1f mlp=%.1f fusion=%.1f compact=%.1f sync=%.1f release=%.1f ms",
                              stage_cfg_.stage_id, i, Ms(norms_done - layer_start).count(),
                              Ms(attention_done - norms_done).count(), Ms(projections_done - attention_done).count(),
                              Ms(fusion_done - projections_done).count(), Ms(configure_done - fusion_done).count(),
                              Ms(sync_done - configure_done).count(), layer_ms - Ms(sync_done - layer_start).count());
            }
        }
    }

    if (compact_absmax_saved_bytes > 0) {
        AILA_LOG_INFO("[Qwen3.5] Compacted NF4 absmax scales to BF16 (%.1f MB VRAM saved)",
                      static_cast<double>(compact_absmax_saved_bytes) / (1024.0 * 1024.0));
    }

    const auto layers_done = std::chrono::steady_clock::now();

    if (stage_cfg_.is_last_stage()) {
    final_norm_weight_ = plus_one_norm_weight("model.language_model.norm.weight");

    bool lm_head_loaded = false;
    const bool has_standalone_lm_head =
        weights.has("lm_head.weight") || weights.has_host("lm_head.weight");
    const bool lm_head_is_nf4 =
        weights.has("lm_head.weight.quant_state.bitsandbytes__nf4") ||
        weights.has_host("lm_head.weight.quant_state.bitsandbytes__nf4") ||
        (weights.has("lm_head.weight") && weights.get("lm_head.weight").dtype() == aila::DType::u8) ||
        (weights.has_host("lm_head.weight") && weights.host_view("lm_head.weight").dtype == DT_U8);
    if (has_standalone_lm_head && (!is_nf4_ || !lm_head_is_nf4)) {
        bool want_nf4_head = false;
        aila::env::read_flag_if_present("AILA_Q35_LM_HEAD_NF4", &want_nf4_head);
        bool want_draft_nf4_head = is_pipeline_stage() && large_hybrid_model;
        aila::env::read_flag_if_present("AILA_Q35_DRAFT_LM_HEAD_NF4", &want_draft_nf4_head);
        const bool can_nf4_head = ((hidden_size_ & 255) == 0) && cfg_.vocab_size > 0;
        bool want_q8_head = large_hybrid_model;
        aila::env::read_flag_if_present("AILA_Q35_LM_HEAD_Q8", &want_q8_head);
        const bool can_q8_head =
            want_q8_head && ops::bf16_q8_head_supported(ctx, hidden_size_, cfg_.vocab_size);
        const HostTensorView lm_host =
            weights.has_host("lm_head.weight") ? weights.host_view("lm_head.weight") : HostTensorView{};
        const bool lm_bf16_valid =
            (lm_host.valid() && lm_host.dtype == DT_BF16 && lm_host.shape.size() == 2 &&
             lm_host.shape[0] == cfg_.vocab_size && lm_host.shape[1] == hidden_size_) ||
            (weights.has("lm_head.weight") &&
             weights.get("lm_head.weight").dtype() == aila::DType::bf16 &&
             weights.get("lm_head.weight").ndim() == 2 &&
             weights.get("lm_head.weight").shape(0) == cfg_.vocab_size &&
             weights.get("lm_head.weight").shape(1) == hidden_size_);
        if (want_nf4_head && can_nf4_head && lm_bf16_valid) {
            lm_head_nf4_weight_ = Tensor::allocate(ctx, {cfg_.vocab_size, hidden_size_ / 2}, aila::DType::u8);
            lm_head_nf4_absmax_ = Tensor::allocate(ctx, {cfg_.vocab_size, hidden_size_ / 64}, aila::DType::bf16);
            if (!weights.has("lm_head.weight") && lm_host.valid()) {
                constexpr int kChunkRows = 4096;
                const int stage_rows = std::min(kChunkRows, cfg_.vocab_size);
                Tensor stage_bf16 = Tensor::allocate(ctx, {stage_rows, hidden_size_}, aila::DType::bf16);
                const size_t row_bytes = static_cast<size_t>(hidden_size_) * sizeof(bf16);
                const int scales_per_row = hidden_size_ / 64;
                for (int row0 = 0; row0 < cfg_.vocab_size; row0 += stage_rows) {
                    const int rows = std::min(stage_rows, cfg_.vocab_size - row0);
                    ctx.memcpy_h2d(stage_bf16.data(),
                                   lm_host.ptr + static_cast<size_t>(row0) * row_bytes,
                                   static_cast<size_t>(rows) * row_bytes);
                    aurex::quantize_bf16_to_nf4_64(
                        ctx.aurex(), stage_bf16.data_as<bf16>(),
                        lm_head_nf4_weight_.data_as<uint8_t>() + static_cast<size_t>(row0) * static_cast<size_t>(hidden_size_ / 2),
                        lm_head_nf4_absmax_.data_as<bf16>() + static_cast<size_t>(row0) * static_cast<size_t>(scales_per_row),
                        aurex::DType::BF16, rows, hidden_size_);
                    ctx.synchronize();
                }
            } else {
                Tensor& raw_lm = weights.get("lm_head.weight");
                aurex::quantize_bf16_to_nf4_64(
                    ctx.aurex(), raw_lm.data_as<bf16>(),
                    lm_head_nf4_weight_.data_as<uint8_t>(), lm_head_nf4_absmax_.data(),
                    aurex::DType::BF16, cfg_.vocab_size, hidden_size_);
                ctx.synchronize();
                weights.erase("lm_head.weight");
            }
            lm_head_nf4_enabled_ = true;
            draft_lm_head_nf4_enabled_ = true;
            lm_head_loaded = true;
            const double raw_mb = static_cast<double>(size_t(cfg_.vocab_size) * size_t(hidden_size_) * sizeof(bf16)) / (1024.0 * 1024.0);
            const double nf4_mb = static_cast<double>(lm_head_nf4_weight_.size_bytes() + lm_head_nf4_absmax_.size_bytes()) / (1024.0 * 1024.0);
            AILA_LOG_INFO("[Qwen3.5] lm_head loaded (standalone NF4 block64: %.1f MB vs %.1f MB BF16)", nf4_mb, raw_mb);
        } else if (can_q8_head && lm_bf16_valid) {
            const bool build_draft_nf4 = want_draft_nf4_head && can_nf4_head;
            lm_head_q8_weight_ = Tensor::allocate(ctx, {cfg_.vocab_size, hidden_size_}, aila::DType::s8);
            lm_head_q8_scale_ = Tensor::allocate(ctx, {cfg_.vocab_size, hidden_size_ / 64}, aila::DType::f32);
            if (build_draft_nf4) {
                lm_head_nf4_weight_ = Tensor::allocate(ctx, {cfg_.vocab_size, hidden_size_ / 2}, aila::DType::u8);
                lm_head_nf4_absmax_ = Tensor::allocate(ctx, {cfg_.vocab_size, hidden_size_ / 64}, aila::DType::bf16);
            }
            if (!weights.has("lm_head.weight") && lm_host.valid()) {
                // Stream-quantize in 4096-row chunks (~40 MB staging) to avoid a 2.4 GB BF16 peak.
                constexpr int kChunkRows = 4096;
                const int stage_rows = std::min(kChunkRows, cfg_.vocab_size);
                Tensor stage_bf16 = Tensor::allocate(ctx, {stage_rows, hidden_size_}, aila::DType::bf16);
                const size_t row_bytes = static_cast<size_t>(hidden_size_) * sizeof(bf16);
                const int scales_per_row = hidden_size_ / 64;
                for (int row0 = 0; row0 < cfg_.vocab_size; row0 += stage_rows) {
                    const int rows = std::min(stage_rows, cfg_.vocab_size - row0);
                    ctx.memcpy_h2d(stage_bf16.data(),
                                   lm_host.ptr + static_cast<size_t>(row0) * row_bytes,
                                   static_cast<size_t>(rows) * row_bytes);
                    Tensor raw_slice = Tensor::view(ctx, stage_bf16.data(), {rows, hidden_size_}, aila::DType::bf16);
                    Tensor q8_slice = Tensor::view(
                        ctx,
                        lm_head_q8_weight_.data_as<int8_t>() + static_cast<size_t>(row0) * static_cast<size_t>(hidden_size_),
                        {rows, hidden_size_}, aila::DType::s8);
                    Tensor sc_slice = Tensor::view(
                        ctx,
                        lm_head_q8_scale_.data_as<float>() + static_cast<size_t>(row0) * static_cast<size_t>(scales_per_row),
                        {rows, scales_per_row}, aila::DType::f32);
                    ops::quantize_bf16_weights_q8_64(ctx, raw_slice, q8_slice, sc_slice);
                    if (build_draft_nf4) {
                        aurex::quantize_bf16_to_nf4_64(
                            ctx.aurex(), stage_bf16.data_as<bf16>(),
                            lm_head_nf4_weight_.data_as<uint8_t>() + static_cast<size_t>(row0) * static_cast<size_t>(hidden_size_ / 2),
                            lm_head_nf4_absmax_.data_as<bf16>() + static_cast<size_t>(row0) * static_cast<size_t>(scales_per_row),
                            aurex::DType::BF16, rows, hidden_size_);
                    }
                    ctx.synchronize();
                }
            } else {
                Tensor& raw_lm = weights.get("lm_head.weight");
                ops::quantize_bf16_weights_q8_64(ctx, raw_lm, lm_head_q8_weight_, lm_head_q8_scale_);
                if (build_draft_nf4) {
                    aurex::quantize_bf16_to_nf4_64(
                        ctx.aurex(), raw_lm.data_as<bf16>(),
                        lm_head_nf4_weight_.data_as<uint8_t>(), lm_head_nf4_absmax_.data(),
                        aurex::DType::BF16, cfg_.vocab_size, hidden_size_);
                }
                ctx.synchronize();
                weights.erase("lm_head.weight");
            }
            lm_head_q8_enabled_ = true;
            draft_lm_head_nf4_enabled_ = build_draft_nf4;
#ifdef AUREX_HAS_PAIRED_Q8_GEMV
            q8_paired_rows_ = (hidden_size_ & 255) == 0 && cfg_.vocab_size >= 512 &&
                              aila::env::read_flag("AILA_Q35_Q8_PAIRED_ROWS", true);
#endif
            lm_head_loaded = true;
            const double raw_mb = static_cast<double>(size_t(cfg_.vocab_size) * size_t(hidden_size_) * sizeof(bf16)) / (1024.0 * 1024.0);
            const double q8_mb = static_cast<double>(lm_head_q8_weight_.size_bytes() + lm_head_q8_scale_.size_bytes()) / (1024.0 * 1024.0);
            const double draft_nf4_mb = build_draft_nf4
                ? static_cast<double>(lm_head_nf4_weight_.size_bytes() + lm_head_nf4_absmax_.size_bytes()) / (1024.0 * 1024.0)
                : 0.0;
            AILA_LOG_INFO("[Qwen3.5] lm_head loaded (standalone Q8 block64: %.1f MB vs %.1f MB BF16, paired_rows=%d, draft_nf4=%.1f MB)",
                          q8_mb, raw_mb, q8_paired_rows_ ? 1 : 0, draft_nf4_mb);
        } else {
            // Keep raw [vocab, hidden] row-major layout directly (preprocessed=false) so Linear uses
            // Aurex gemv_bf16 / gemm_bf16_nt without allocating a duplicate 2.4 GB transpose copy.
            Tensor& raw_lm = ensure_weight("lm_head.weight");
            lm_head_.init(ctx, raw_lm, hidden_size_, cfg_.vocab_size, /*preprocessed=*/false, /*prepare_gemv=*/false);
            lm_head_loaded = true;
            AILA_LOG_INFO("[Qwen3.5] lm_head loaded (standalone%s direct row-major)", is_nf4_ ? " dense" : "");
        }
    } else if (!is_nf4_ || cfg_.tie_word_embeddings) {
        if (!embed_weight_) {
            embed_weight_ = &ensure_weight(embed_name);
        }
        bool tied_lm_head_ready = false;
        bool prefer_preprocessed_tied_lm_head = is_exact_q35_0p8b_spec && !force_direct_tied_lm_head;
        if (prefer_preprocessed_tied_lm_head) {
            try {
                Tensor& src = *embed_weight_;
                Tensor dst = Tensor::allocate(ctx, {src.shape(1), src.shape(0)}, src.dtype());
                ops::transpose(ctx, src, dst);
                ctx.synchronize();
                weights.put("model.language_model.lm_head.weight_preprocessed", std::move(dst));
                lm_head_.init(ctx, weights.get("model.language_model.lm_head.weight_preprocessed"),
                              hidden_size_, cfg_.vocab_size, true);
                tied_lm_head_ready = true;
                lm_head_loaded = true;
                AILA_LOG_INFO("[Qwen3.5] lm_head (tied, preprocessed copy)");
            } catch (const aila::memory::AllocationLimitExceeded&) {
                throw;
            } catch (const sycl::exception&) {
                throw;
            } catch (const std::exception& e) {
                AILA_LOG_WARN("[Qwen3.5] Failed to preprocess tied lm_head, falling back to direct embed weight: %s",
                              e.what());
            }
        }
        if (!tied_lm_head_ready) {
            lm_head_.init(ctx, *embed_weight_, hidden_size_, cfg_.vocab_size, false);
            lm_head_loaded = true;
            if (force_direct_tied_lm_head) {
                AILA_LOG_INFO("[Qwen3.5] lm_head (tied, direct embed weight forced via AILA_Q35_DIRECT_TIED_LM_HEAD=1)");
            } else if (prefer_preprocessed_tied_lm_head) {
                AILA_LOG_INFO("[Qwen3.5] lm_head (tied, direct embed weight fallback)");
            } else {
                AILA_LOG_INFO("[Qwen3.5] lm_head (tied, direct embed weight for hybrid spec)");
            }
        }
    }
    if (!lm_head_loaded) {
        // tie_word_embeddings=false with quantized lm_head — dequantize on GPU
        upload_bnb_weight("lm_head.weight");
        Bnb4BitWeightRef lm_ref;
        if (!LoadBnb4BitWeightRef(ctx, weights, "lm_head.weight", lm_ref, nullptr)) {
            throw std::runtime_error("Qwen3.5 BNB: tie_word_embeddings=false but failed to load lm_head.weight ref");
        }
        int64_t lm_in = lm_ref.logical_in_features();
        int64_t lm_out = lm_ref.logical_out_features();
        int lm_blocksize = lm_ref.quant_state.blocksize;

        Tensor lm_bf16 = Tensor::allocate(ctx, {lm_in, lm_out}, aila::DType::bf16);
        aurex::dequant_nf4_bf16(
            ctx.aurex(),
            static_cast<const uint8_t*>(lm_ref.packed_weight->data()),
            lm_ref.absmax->data(),
            aurex::DType::F32,
            static_cast<bf16*>(lm_bf16.data()),
            /*row_offset=*/0,
            static_cast<int>(lm_out),
            static_cast<int>(lm_in),
            lm_blocksize,
            /*transpose_out=*/true,
            static_cast<const float*>(lm_ref.quant_map->data()));
        ctx.synchronize();

        weights.put("model.language_model.lm_head.weight_dequantized", std::move(lm_bf16));
        lm_head_.init(ctx, weights.get("model.language_model.lm_head.weight_dequantized"),
                      hidden_size_, cfg_.vocab_size, true);
        AILA_LOG_INFO("[Qwen3.5] lm_head loaded (standalone, dequantized from NF4)");
    }
    } else {
        final_norm_weight_ = nullptr;
    }

    ctx.synchronize();
    const auto weights_done = std::chrono::steady_clock::now();

    runtime_seq_capacity_ = 0;
    prefill_scores_capacity_ = 0;
    incr_prefill_seq_cap_ = 0;
    incr_prefill_total_cap_ = 0;
    clear_embedding_overrides();
    ensure_runtime_buffers(ctx, 1);
    if (stage_cfg_.is_last_stage() || stage_cfg_.is_first_stage()) {
        buf_.logits = Tensor::allocate(ctx, {1, (int64_t)cfg_.vocab_size});
    }
    buf_.decode_scores = Tensor::allocate(
        ctx, {(int64_t)max_attn_heads_, (int64_t)max_seq_len_},
        aila::DType::f32);
    if (full_head_dim_ == 256) {
        constexpr int kDecodeExactTile = 128;
        constexpr int kDecodeExactPartialStride = 272;
        const int max_tiles = (max_seq_len_ + kDecodeExactTile - 1) / kDecodeExactTile;
        // Per-sequence block so the multi-row exact merge can run one launch for
        // up to four independent decode rows.
        buf_.decode_attn_partials = Tensor::allocate(
            ctx,
            {4, (int64_t)max_attn_heads_, (int64_t)max_tiles,
             (int64_t)kDecodeExactPartialStride},
            aila::DType::f32);
    }

    const char* tag = is_nf4_ ? "[Qwen3.5 BnB4]" : "[Qwen3.5]";
    AILA_LOG_INFO("%s Hybrid backend loaded: storage=%s layers=%d hidden=%d vocab=%d",
                  tag, is_nf4_ ? "nf4" : "bf16",
                  cfg_.num_hidden_layers, hidden_size_, cfg_.vocab_size);
    AILA_LOG_INFO("%s Full attention: q_heads=%d kv_heads=%d head_dim=%d",
                  tag, full_q_heads_, full_kv_heads_, full_head_dim_);
    AILA_LOG_INFO("%s Linear attention: q_heads=%d kv_heads=%d key_dim=%d value_dim=%d conv_kernel=%d exact_0p8b=%d",
                  tag, linear_q_heads_, linear_kv_heads_, linear_head_dim_, cfg_.linear_value_head_dim,
                  linear_conv_kernel_dim_, is_exact_q35_0p8b_spec ? 1 : 0);
    AILA_LOG_INFO("%s Linear fast path: eligible=%d gqa_group=%d head_dims_match=%d key_dim=%d value_dim=%d kernel=%d conv_rows=%d experimental_gqa=%d default_grouped=%d force_host=%d",
                  tag,
                  linear_fastpath_eligible ? 1 : 0,
                  linear_gqa_group_size,
                  (linear_head_dim_ == cfg_.linear_value_head_dim) ? 1 : 0,
                  linear_head_dim_,
                  cfg_.linear_value_head_dim,
                  linear_conv_kernel_dim_,
                  linear_conv_rows,
                  experimental_gqa_fastpath ? 1 : 0,
                  default_grouped_linear_fastpath ? 1 : 0,
                  force_host_grouped_linear ? 1 : 0);
    if (linear_kv_heads_ > linear_q_heads_) {
        const char* grouped_backend = "host-reference";
        if (use_grouped_linear_gpu_default) {
            grouped_backend = "gpu-fastpath-default";
        } else if (use_grouped_linear_gpu_experimental) {
            grouped_backend = "gpu-experimental";
        }
        AILA_LOG_INFO("%s Grouped linear delta backend: %s", tag, grouped_backend);
        if (force_host_grouped_linear) {
            AILA_LOG_INFO("%s Grouped linear host fallback forced by AILA_Q35_FORCE_HOST_GROUPED_LINEAR=1", tag);
        } else if (!default_grouped_linear_fastpath) {
            AILA_LOG_INFO("%s Set AILA_Q35_EXPERIMENTAL_GROUPED_LINEAR_GPU=1 to try the generic grouped GPU path", tag);
        }
    }
    if (!is_nf4_) {
        AILA_LOG_INFO("[Qwen3.5] Decode FFN custom path: enabled=%d (hidden=%d ff=%d)",
                      decode_ffn_custom_enabled_ ? 1 : 0,
                      hidden_size_,
                      ff_dim_);
        const char* linear_mode = use_delta_linear_
            ? "delta-prefill-gpu-iter/decode-gpu-ring"
            : "legacy-attn";
        AILA_LOG_INFO("[Qwen3.5] Linear mode: %s", linear_mode);
        if (linear_kv_heads_ > linear_q_heads_) {
            AILA_LOG_INFO("[Qwen3.5] Legacy linear-attn fallback is unsupported for grouped linear heads unless AILA_Q35_ALLOW_UNSUPPORTED_LEGACY_LINEAR=1 is set");
        } else {
            AILA_LOG_INFO("[Qwen3.5] Set AILA_Q35_LINEAR_DELTA=0 to force legacy-attn fallback");
        }
    }
    AILA_LOG_INFO("%s KV Cache config: quantized=%s", tag, legacyQuantizedKv_ ? "true" : "false");
    BuildDecoderPlan();
    full_layer_indices_.clear();
    for (int idx = 0; idx < static_cast<int>(decoderPlan_->layers.size()); ++idx) {
        if (decoderPlan_->layers[static_cast<size_t>(idx)].kind == LayerKind::FullAttention) {
            full_layer_indices_.push_back(idx);
        }
    }

    // Decide whether to offload full-attention KV caches to pinned host memory
    // with 2-slot double-buffered async prefetch over a dedicated copy queue.
    kv_offload_enabled_ = false;
    if (!legacyQuantizedKv_ && full_layer_indices_.size() > 2) {
        bool explicit_kv_offload = false;
        if (aila::env::read_flag_if_present("AILA_Q35_KV_OFFLOAD", &explicit_kv_offload)) {
            kv_offload_enabled_ = explicit_kv_offload;
        } else {
            size_t gpu_session_bytes = 0;
            size_t full_kv_bytes = 0;
            if (stage_cfg_.is_pipeline()) {
                gpu_session_bytes = EstimateStageSessionDeviceBytes(max_seq_len_);
                full_kv_bytes = full_layer_indices_.size() * size_t(2) *
                    static_cast<size_t>(full_kv_heads_) *
                    static_cast<size_t>(max_seq_len_) *
                    static_cast<size_t>(full_head_dim_) * sizeof(bf16);
            } else {
                const auto gpu_res = aila::memory::qwen35_session_memory(cfg_, max_seq_len_, 0, false);
                const auto offload_res = aila::memory::qwen35_session_memory(cfg_, max_seq_len_, 0, true);
                gpu_session_bytes = gpu_res.deviceBytes;
                full_kv_bytes = gpu_res.deviceBytes > offload_res.deviceBytes
                    ? (gpu_res.deviceBytes - offload_res.deviceBytes) : 0;
            }
            const size_t stage_bytes = size_t(2) * size_t(2) * static_cast<size_t>(full_kv_heads_) *
                static_cast<size_t>(max_seq_len_) * static_cast<size_t>(full_head_dim_) * sizeof(bf16);
            size_t avail_vram = 0;
            if (!stage_cfg_.is_pipeline()) {
                const auto dxgi = aila::QueryDxgiLocalVram();
                if (dxgi.valid) {
                    avail_vram = static_cast<size_t>(dxgi.availableBytes);
                }
            }
            size_t sycl_total = ctx.queue().get_device().get_info<sycl::info::device::global_mem_size>();
            if (stage_cfg_.vram_share_divisor > 1) {
                sycl_total /= static_cast<size_t>(stage_cfg_.vram_share_divisor);
            }
            if (ctx.device_allocation_limit() > 0) {
                sycl_total = std::min(sycl_total, ctx.device_allocation_limit());
            }
            const size_t sycl_used = ctx.current_allocated_bytes();
            const size_t sycl_avail = sycl_total > sycl_used ? (sycl_total - sycl_used) : 0;
            if (avail_vram == 0 || (sycl_avail > 0 && sycl_avail < avail_vram)) {
                avail_vram = sycl_avail;
            }
            size_t reserve_mb = static_cast<size_t>(
                std::max(0, aila::env::read_int("AILA_Q35_VRAM_RESERVE_MB", 1400)));
            if (stage_cfg_.is_pipeline() && stage_cfg_.is_last_stage() &&
                !aila::env::read_string("AILA_DFLASH2_MODEL", "").empty()) {
                // Leave headroom on the tail stage for the DFlash2 draft model & KV ring.
                reserve_mb += (hidden_size_ >= 4096) ? 1600u : 600u;
            }
            const size_t runtime_scratch_est = large_hybrid_model ? (320ULL << 20) : (128ULL << 20);
            const size_t needed_for_gpu_kv =
                gpu_session_bytes + runtime_scratch_est + (reserve_mb << 20);
            if (full_kv_bytes > stage_bytes && needed_for_gpu_kv > avail_vram) {
                kv_offload_enabled_ = true;
            }
        }
        if (kv_offload_enabled_) {
            kv_copy_queue_ = std::make_shared<sycl::queue>(
                ctx.queue().get_context(),
                ctx.queue().get_device(),
                sycl::property_list{sycl::property::queue::in_order()});
            for (int s = 0; s < 2; ++s) {
                kv_stage_[s].k = Tensor::allocate(
                    ctx, {static_cast<int64_t>(full_kv_heads_),
                          static_cast<int64_t>(max_seq_len_),
                          static_cast<int64_t>(full_head_dim_)},
                    aila::DType::bf16);
                kv_stage_[s].v = Tensor::allocate(
                    ctx, {static_cast<int64_t>(full_kv_heads_),
                          static_cast<int64_t>(max_seq_len_),
                          static_cast<int64_t>(full_head_dim_)},
                    aila::DType::bf16);
                kv_stage_[s].prefetch_done = sycl::event{};
                kv_stage_[s].compute_done = sycl::event{};
                kv_stage_[s].writeback_done = sycl::event{};
            }
            const double stage_mb = static_cast<double>(
                kv_stage_[0].k.size_bytes() * 4) / (1024.0 * 1024.0);
            const double full_mb = static_cast<double>(
                full_layer_indices_.size() * kv_stage_[0].k.size_bytes() * 2) / (1024.0 * 1024.0);
            AILA_LOG_INFO("%s Host KV Offload: enabled=1 full_layers=%zu max_seq=%d stage_vram_mb=%.1f host_kv_per_session_mb=%.1f",
                          tag, full_layer_indices_.size(), max_seq_len_, stage_mb, full_mb);
        }
    }
    for (auto& layer : layers_) {
        layer.qkv_proj.ApplyPolicy(policy_);
        layer.o_proj.ApplyPolicy(policy_);
        layer.linear_qkv_proj.ApplyPolicy(policy_);
        layer.linear_z_proj.ApplyPolicy(policy_);
        layer.linear_o_proj.ApplyPolicy(policy_);
        layer.linear_all_proj.ApplyPolicy(policy_);
        layer.gate_up_proj.ApplyPolicy(policy_);
        layer.down_proj.ApplyPolicy(policy_);
    }
    lm_head_.set_enable_bf16_gemv(policy_.bf16_gemv);
    sessionOwner_ = std::make_shared<const SessionOwner>();

    const auto stage_done = std::chrono::steady_clock::now();
    if (stage_cfg_.is_pipeline()) {
        const auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        AILA_LOG_INFO("[Qwen3.5 PP] Load stage=%d layers=%.1fms head=%.1fms runtime=%.1fms",
                      stage_cfg_.stage_id, ms(layers_begin, layers_done), ms(layers_done, weights_done),
                      ms(weights_done, stage_done));
    }
    if (peer_load.valid()) {
        if (!peer_load.get()) {
            if (error_message) *error_message = std::move(peer_error);
            stage_cfg_ = PipelineStageConfig{};
            return false;
        }
        pp_peers_ = std::move(loading_peers);
        AILA_LOG_INFO("[Qwen3.5 PP] Stages loaded: parallel=%d wall=%.1fms", parallel_load ? 1 : 0,
                      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - layers_begin).count());
        if (!pp_peers_.empty() && embed_host_.valid()) {
            // Share Stage 0's locked host embedding table read-only with the tail stage
            // so tail-mounted DFlash2 drafter reuses it at zero extra RAM/VRAM.
            pp_peers_.back().backend->SetSharedEmbedHost(embed_host_);
        }

        std::vector<Context*> all_ctxs;
        all_ctxs.reserve(1 + pp_peers_.size());
        all_ctxs.push_back(&ctx);
        for (auto& p : pp_peers_) all_ctxs.push_back(p.ctx.get());
        pp_transport_ = aila::multigpu::CreateHostPinnedTransport(all_ctxs, 256ull * 1024ull);
        AILA_LOG_INFO("[Qwen3.5 PP] Pipeline ready: stages=%zu transport=%s boundary0_shared_ctx=%d",
                      1 + pp_peers_.size(), pp_transport_->Name(),
                      pp_transport_->UsesSharedContext(0) ? 1 : 0);
        bool distinct_pp_devs = true;
        for (size_t i = 0; i < pp_device_indices.size(); ++i) {
            for (size_t j = i + 1; j < pp_device_indices.size(); ++j) {
                if (pp_device_indices[i] == pp_device_indices[j]) distinct_pp_devs = false;
            }
        }
        if (distinct_pp_devs && !aila::env::read_flag("AILA_SKIP_PCIE_PROBE", false)) {
            std::vector<aila::multigpu::PcieBandwidthSample> samples;
            samples.reserve(1 + pp_peers_.size());
            auto record_stage = [&](int dev_idx, Context& stage_ctx) {
                const auto& g = gpus[static_cast<size_t>(dev_idx)];
                const auto bw = stage_ctx.measure_host_bandwidth_gbps();
                AILA_LOG_INFO("[Qwen3.5 PP] PCIe probe GPU[%d] '%s' %s (%s) VRAM=%s H2D=%.2f GB/s D2H=%.2f GB/s",
                              dev_idx, g.name.c_str(),
                              aila::multigpu::FormatPciId(g.vendor_id, g.device_id).c_str(),
                              aila::multigpu::GpuArchName(g.arch),
                              aila::multigpu::FormatGiB(g.global_mem_bytes).c_str(),
                              bw.first, bw.second);
                samples.push_back({dev_idx, g.name, bw.first, bw.second});
            };
            record_stage(pp_device_indices[0], ctx);
            for (auto& peer : pp_peers_) {
                record_stage(peer.device_index, *peer.ctx);
            }
            for (const auto& w : aila::multigpu::EvaluatePcieAsymmetry(samples, "pp")) {
                AILA_LOG_WARN("[Qwen3.5 PP] %s", w.c_str());
            }
        }
    }
    return true;
}

void Qwen35HybridBackend::SetExecutionPolicy(const aila::ExecutionPolicy& policy) {
    // Guard P1-3: flipping q35_force_host_grouped_linear after live sessions have
    // started accumulating DeltaNet conv ring state would mix host/GPU ring layouts.
    if (policy_.q35_force_host_grouped_linear != policy.q35_force_host_grouped_linear &&
        (explicitSessionsCreated_ || (defaultSession_ && defaultSession_->CurrentLength() > 0))) {
        AILA_LOG_WARN("[Qwen3.5] Ignoring runtime change to q35_force_host_grouped_linear while sessions are active");
    }
    const bool preserve_force_host =
        (explicitSessionsCreated_ || (defaultSession_ && defaultSession_->CurrentLength() > 0));
    const bool prev_force_host = policy_.q35_force_host_grouped_linear;
    policy_ = policy;
    if (preserve_force_host) {
        policy_.q35_force_host_grouped_linear = prev_force_host;
    }
    has_explicit_policy_ = true;
    legacyQuantizedKv_ = policy_.kv_quant;
    for (auto& layer : layers_) {
        layer.qkv_proj.ApplyPolicy(policy_);
        layer.o_proj.ApplyPolicy(policy_);
        layer.linear_qkv_proj.ApplyPolicy(policy_);
        layer.linear_z_proj.ApplyPolicy(policy_);
        layer.linear_o_proj.ApplyPolicy(policy_);
        layer.linear_all_proj.ApplyPolicy(policy_);
        layer.gate_up_proj.ApplyPolicy(policy_);
        layer.down_proj.ApplyPolicy(policy_);
    }
    lm_head_.set_enable_bf16_gemv(policy_.bf16_gemv);
    if (defaultSession_) {
        defaultSession_->InvalidateDecodeGraph();
    }
    if (is_pipeline_head()) {
        for (auto& peer : pp_peers_) {
            peer.backend->SetExecutionPolicy(policy);
        }
    }
}

bool Qwen35HybridBackend::CanUseDecodeGraph(const Session& session) const {
    if (is_pipeline_stage()) {
        return false;
    }
    if (!policy_.q35_decode_graph || policy_.q35_profile_decode ||
        policy_.q35_debug_layer_stats || policy_.q35_debug_layer_detail >= 0 ||
        policy_.q35_debug_linear_compare || policy_.q35_force_host_grouped_linear) {
        return false;
    }
    if (aila::env::read_int("AILA_ATTN_DECODE_WINDOW", 0) > 0) {
        return false;
    }
    if (!decoderPlan_ || !use_delta_linear_ || !cfg_.attn_output_gate || legacyQuantizedKv_) {
        return false;
    }
    if (kv_offload_enabled_) {
#if defined(AILA_HAS_LEVEL_ZERO)
        if (full_layer_indices_.empty() ||
            !kv_stage_[0].k.valid() || !kv_stage_[0].v.valid() ||
            !kv_stage_[1].k.valid() || !kv_stage_[1].v.valid()) {
            return false;
        }
#else
        return false;
#endif
    }
    const bool has_embed = embed_host_.valid() ||
        (embed_weight_ && embed_weight_->valid() && embed_weight_->dtype() == aila::DType::bf16);
    if (!has_embed || !final_norm_weight_ || !final_norm_weight_->valid() || layers_.empty()) {
        return false;
    }
    if (!session.embeddingOverridePositions_.empty() ||
        session.mropePosT_.valid() || session.mropePosH_.valid() || session.mropePosW_.valid() ||
        session.mropeTextPositionDelta_ != 0) {
        return false;
    }
    if (linear_head_dim_ != 128 || cfg_.linear_value_head_dim != 128 ||
        linear_conv_kernel_dim_ != 4 || linear_q_heads_ <= 0 || linear_kv_heads_ <= 0 ||
        (linear_kv_heads_ % linear_q_heads_) != 0) {
        return false;
    }
    if (full_head_dim_ <= 0 || (full_head_dim_ % 2) != 0 ||
        full_q_heads_ <= 0 || full_kv_heads_ <= 0 || (full_q_heads_ % full_kv_heads_) != 0) {
        return false;
    }
    // LM head must have either standalone Q8 block64 weights or a valid
    // [vocab_size, hidden_size] ColMajorNT BF16 GEMV weight.
    const bool lm_has_gemv = lm_head_q8_enabled_
        ? (lm_head_q8_weight_.valid() && lm_head_q8_scale_.valid() && (hidden_size_ % 64 == 0))
        : (lm_head_.enable_bf16_gemv() && (hidden_size_ % 8 == 0) &&
           (lm_head_.gemv_weight().valid() ||
            (!lm_head_.preprocessed() && lm_head_.weight() && lm_head_.weight()->valid() &&
             lm_head_.weight()->dtype() == aila::DType::bf16 &&
             lm_head_.weight()->shape(0) == cfg_.vocab_size &&
             lm_head_.weight()->shape(1) == hidden_size_)));
    if (!lm_has_gemv) return false;

    const bool use_jm = use_decode_jm_custom_path(1);
    auto proj_ok = [&](const Projection& proj, const Tensor* jm_weight) -> bool {
        if (!proj.Valid() || proj.HasLora()) return false;
        if (proj.IsBf16()) {
            if (use_jm && jm_weight && jm_weight->valid()) return true;
            const Linear* lin = proj.AsBf16();
            if (!lin || !lin->enable_bf16_gemv()) return false;
            return lin->gemv_weight().valid() ||
                   (!lin->preprocessed() && lin->weight() && lin->weight()->valid());
        }
        if (proj.IsNf4()) {
            const Bnb4BitLinear* nf4 = proj.AsNf4();
            return nf4 && nf4->supports_decode_graph() &&
                   nf4->packed_weight_tensor() && nf4->packed_weight_tensor()->valid() &&
                   nf4->has_valid_absmax() &&
                   nf4->quant_map_tensor() && nf4->quant_map_tensor()->valid() &&
                   nf4->blocksize() > 0;
        }
        return false;
    };

    for (const auto& plan : decoderPlan_->layers) {
        if (plan.kind == LayerKind::LegacyLinearAttention) return false;
        const auto& layer = *plan.layer;
        const auto& cache = session.layerCaches_[static_cast<size_t>(plan.cacheIndex)];
        if (!layer.input_ln_weight || !layer.post_attn_ln_weight) return false;
        if (!proj_ok(layer.gate_up_proj, layer.gate_up_weight_jm) ||
            !proj_ok(layer.down_proj, layer.down_weight_jm)) {
            return false;
        }
        if (plan.kind == LayerKind::DeltaNet) {
            if (!cache.linear_state.valid() || !cache.linear_conv_state.valid() ||
                !layer.linear_conv1d_weight || !layer.linear_norm_weight ||
                !layer.linear_A_log || !layer.linear_dt_bias ||
                !proj_ok(layer.linear_all_proj, layer.linear_all_weight_jm) ||
                !proj_ok(layer.linear_o_proj, layer.linear_o_weight_jm)) {
                return false;
            }
        } else {
            const bool kv_ok = (kv_offload_enabled_ && cache.kv_on_host)
                ? (cache.host_k_pinned != nullptr && cache.host_v_pinned != nullptr)
                : (cache.k.valid() && cache.v.valid() &&
                   cache.k.dtype() == aila::DType::bf16 && cache.v.dtype() == aila::DType::bf16);
            if (!kv_ok ||
                !layer.q_norm_weight || !layer.k_norm_weight ||
                !proj_ok(layer.qkv_proj, layer.qkv_weight_jm) ||
                !proj_ok(layer.o_proj, layer.o_weight_jm)) {
                return false;
            }
        }
    }
    return true;
}

bool Qwen35HybridBackend::PrepareDecodeGraph(Context& ctx, Session& session) {
    return CanUseDecodeGraph(session) && EnsureDecodeGraph(ctx, session);
}

bool Qwen35HybridBackend::EnsureDecodeGraph(Context& ctx, Session& session) {
    if (!buf_.decode_logits.valid()) {
        buf_.decode_logits = Tensor::allocate(ctx, {1, (int64_t)cfg_.vocab_size});
    }
    auto aurex_ctx = ctx.aurex_shared();
    if (session.decodeGraph_ &&
        session.graphAurexCtx_.get() == aurex_ctx.get() &&
        session.graphLogitsPtr_ == buf_.decode_logits.data()) {
        return true;
    }
    if (session.decodeGraph_) {
        session.InvalidateDecodeGraph();
    }

#if defined(AILA_HAS_LEVEL_ZERO)
    const bool use_kv_offload = kv_offload_enabled_;
    if (use_kv_offload &&
        (!aurex_ctx->device_info().has_dedicated_copy_engine ||
         aurex_ctx->ze_copy_imm_list() == nullptr ||
         full_layer_indices_.empty())) {
        return false;
    }
#else
    if (kv_offload_enabled_) return false;
#endif

    try {
        const size_t max_inter = static_cast<size_t>(
            std::max({2 * ff_dim_, full_fused_qkv_dim_, linear_all_dim_, hidden_size_, max_attn_dim_}));
        const int H = hidden_size_;
        const size_t est_bytes = std::max<size_t>(
            512 * 1024,
            static_cast<size_t>(10) * (max_inter * sizeof(bf16) + 256) +
            static_cast<size_t>(H) * sizeof(bf16) + 4096);
        const size_t header_bytes = (sizeof(Session::DecodeGraphHostBlock) + 63u) & ~size_t(63u);
        const size_t row_bytes = static_cast<size_t>(H) * sizeof(bf16);
        const size_t host_bytes = header_bytes + (embed_host_.valid() ? row_bytes : 0u);
        auto ws = aila::aurex_bridge::DecodeGraphWorkspace::Acquire(
            ctx, buf_.decode_graph_workspace, aurex_ctx, est_bytes, host_bytes);
        auto* arena = ws->arena.get();
        auto* token_id_dev = embed_host_.valid()
            ? nullptr
            : static_cast<int32_t*>(arena->allocate(sizeof(int32_t), 64));
        auto* hidden_dev = embed_host_.valid()
            ? static_cast<bf16*>(arena->allocate(static_cast<size_t>(H) * sizeof(bf16), 64))
            : nullptr;

        aurex::GraphBuilder gb(*aurex_ctx, *arena);
        const int cap = session.Capacity();
        const bool use_jm = use_decode_jm_custom_path(1);

        int full_rotary_dim = std::max(2, (int)std::floor(full_head_dim_ * cfg_.rope.partial_rotary_factor));
        full_rotary_dim = std::min(full_head_dim_, full_rotary_dim);
        if (full_rotary_dim & 1) --full_rotary_dim;
        if (full_rotary_dim <= 0) full_rotary_dim = std::min(2, full_head_dim_);

        auto tInitNorm = gb.bind_external(
            aurex::TensorView::make_1d(decoderPlan_->initialNormWeight->data(), H, aurex::DType::BF16));

        auto bf16_gemv_weight_ptr = [&](const Projection& proj, const Tensor* jm_weight) -> void* {
            if (use_jm && jm_weight && jm_weight->valid()) {
                return const_cast<void*>(jm_weight->data());
            }
            const Linear* lin = proj.AsBf16();
            if (lin->gemv_weight().valid()) {
                return const_cast<void*>(lin->gemv_weight().data());
            }
            return const_cast<void*>(lin->weight()->data());
        };

        auto record_proj = [&](const Projection& proj, const Tensor* jm_weight, aurex::TensorId x) -> aurex::TensorId {
            if (proj.IsBf16()) {
                auto tW = gb.bind_external(aurex::TensorView::make_2d(
                    bf16_gemv_weight_ptr(proj, jm_weight),
                    proj.OutFeatures(), proj.InFeatures(), aurex::DType::BF16, aurex::BLayout::ColMajorNT));
                return gb.gemv_bf16(tW, x);
            }
            const Bnb4BitLinear* nf4 = proj.AsNf4();
            const int bs = nf4->blocksize();
            auto tWp = gb.bind_external(aurex::TensorView::make_2d(
                const_cast<void*>(nf4->packed_weight_tensor()->data()),
                proj.OutFeatures(), proj.InFeatures() / 2, aurex::DType::U8));
            auto tAbs = gb.bind_external(aurex::TensorView::make_2d(
                const_cast<void*>(nf4->active_absmax_data()),
                proj.OutFeatures(), proj.InFeatures() / bs,
                nf4->has_bf16_absmax() ? aurex::DType::BF16 : aurex::DType::F32));
            aurex::TensorId tQmap{};
            if (!nf4->is_standard_nf4_qmap()) {
                tQmap = gb.bind_external(aurex::TensorView::make_1d(
                    const_cast<void*>(nf4->quant_map_tensor()->data()), 16, aurex::DType::F32));
            }
            return gb.gemv_nf4_bf16(tWp, tAbs, x, bs, tQmap);
        };

        auto* host_block = ws->host_block->as<Session::DecodeGraphHostBlock>();
        bf16* host_hidden = nullptr;
        new (host_block) Session::DecodeGraphHostBlock{};
        if (embed_host_.valid()) {
            host_hidden = reinterpret_cast<bf16*>(
                reinterpret_cast<uint8_t*>(host_block) + header_bytes);
        }

        aurex::TensorId tHidden;
        if (embed_host_.valid()) {
            tHidden = gb.bind_external(
                aurex::TensorView::make_2d(hidden_dev, 1, H, aurex::DType::BF16));
        } else {
            auto tTokenId = gb.bind_external(
                aurex::TensorView::make_1d(token_id_dev, 1, aurex::DType::I32));
            auto tEmbed = gb.bind_external(
                aurex::TensorView::make_2d(embed_weight_->data(), cfg_.vocab_size, H, aurex::DType::BF16));
            tHidden = gb.embedding_lookup_bf16(tEmbed, tTokenId);
        }
        auto tNormed = gb.rmsnorm_bf16(tHidden, tInitNorm, cfg_.rms_norm_eps);

#if defined(AILA_HAS_LEVEL_ZERO)
        ze_event_pool_handle_t kv_event_pool = nullptr;
        std::vector<ze_event_handle_t> kv_pref_done;
        std::vector<ze_event_handle_t> kv_written;
        ze_event_handle_t kv_all_wb_done = nullptr;
        struct KvEventsGuard {
            ze_event_pool_handle_t& pool;
            std::vector<ze_event_handle_t>& pref;
            std::vector<ze_event_handle_t>& written;
            ze_event_handle_t& all_wb;
            bool active = true;
            ~KvEventsGuard() {
                if (!active) return;
                if (all_wb) { (void)zeEventDestroy(all_wb); all_wb = nullptr; }
                for (auto e : pref) { if (e) (void)zeEventDestroy(e); }
                pref.clear();
                for (auto e : written) { if (e) (void)zeEventDestroy(e); }
                written.clear();
                if (pool) { (void)zeEventPoolDestroy(pool); pool = nullptr; }
            }
        } kv_events_guard{kv_event_pool, kv_pref_done, kv_written, kv_all_wb_done, true};

        if (use_kv_offload) {
            const size_t n_full = full_layer_indices_.size();
            ze_device_handle_t ze_dev = aurex_ctx->ze_device();
            ze_event_pool_desc_t ep_desc{
                ZE_STRUCTURE_TYPE_EVENT_POOL_DESC, nullptr,
                ZE_EVENT_POOL_FLAG_HOST_VISIBLE,
                static_cast<uint32_t>(n_full * 2 + 1)};
            if (zeEventPoolCreate(aurex_ctx->ze_context(), &ep_desc, 1, &ze_dev, &kv_event_pool) != ZE_RESULT_SUCCESS) {
                throw std::runtime_error("EnsureDecodeGraph: zeEventPoolCreate(kv_offload) failed");
            }
            auto make_ev = [&](uint32_t idx) -> ze_event_handle_t {
                ze_event_desc_t ed{
                    ZE_STRUCTURE_TYPE_EVENT_DESC, nullptr, idx,
                    ZE_EVENT_SCOPE_FLAG_DEVICE | ZE_EVENT_SCOPE_FLAG_HOST,
                    ZE_EVENT_SCOPE_FLAG_DEVICE | ZE_EVENT_SCOPE_FLAG_HOST};
                ze_event_handle_t ev = nullptr;
                if (zeEventCreate(kv_event_pool, &ed, &ev) != ZE_RESULT_SUCCESS) {
                    throw std::runtime_error("EnsureDecodeGraph: zeEventCreate(kv_offload) failed");
                }
                return ev;
            };
            kv_pref_done.reserve(n_full);
            kv_written.reserve(n_full);
            for (size_t i = 0; i < n_full; ++i) {
                kv_pref_done.push_back(make_ev(static_cast<uint32_t>(i)));
                kv_written.push_back(make_ev(static_cast<uint32_t>(n_full + i)));
            }
            kv_all_wb_done = make_ev(static_cast<uint32_t>(n_full * 2));
        }
#endif

        size_t full_ordinal = 0;
        for (const auto& plan : decoderPlan_->layers) {
            auto& layer = *plan.layer;
            auto& cache = session.layerCaches_[static_cast<size_t>(plan.cacheIndex)];

            auto tPostAttnNorm = gb.bind_external(aurex::TensorView::make_1d(
                layer.post_attn_ln_weight->data(), H, aurex::DType::BF16));
            auto tPostMlpNorm = gb.bind_external(aurex::TensorView::make_1d(
                plan.postMlpNormWeight->data(), H, aurex::DType::BF16));

            aurex::TensorId tMixerOut;
            if (plan.kind == LayerKind::DeltaNet) {
                auto tLinAll = record_proj(layer.linear_all_proj, layer.linear_all_weight_jm, tNormed);
                auto tConvW = gb.bind_external(aurex::TensorView::make_2d(
                    layer.linear_conv1d_weight->data(), linear_qkv_dim_, linear_conv_kernel_dim_, aurex::DType::BF16));
                auto tNormW = gb.bind_external(aurex::TensorView::make_1d(
                    layer.linear_norm_weight->data(), linear_head_dim_, aurex::DType::F32));
                auto tALog = gb.bind_external(aurex::TensorView::make_1d(
                    layer.linear_A_log->data(), linear_kv_heads_, aurex::DType::F32));
                auto tDtBias = gb.bind_external(aurex::TensorView::make_1d(
                    layer.linear_dt_bias->data(), linear_kv_heads_, aurex::DType::BF16));
                auto tState = gb.bind_external(aurex::TensorView::make_3d(
                    cache.linear_state.data(), linear_kv_heads_, linear_head_dim_,
                    cfg_.linear_value_head_dim, aurex::DType::F32));
                auto tConvS = gb.bind_external(aurex::TensorView::make_2d(
                    cache.linear_conv_state.data(), linear_conv_kernel_dim_ - 1,
                    linear_conv_channels_, aurex::DType::F32));
                auto tLinOut = gb.gdn_decode_bf16_ctrl(
                    tLinAll, tConvW, tNormW, tALog, tDtBias, tState, tConvS,
                    linear_q_heads_, linear_kv_heads_, cfg_.rms_norm_eps);
                tMixerOut = record_proj(layer.linear_o_proj, layer.linear_o_weight_jm, tLinOut);
            } else {
                const bool staged_kv = kv_offload_enabled_ && cache.kv_on_host;
                const int slot = static_cast<int>(full_ordinal & 1u);
                void* k_ptr = staged_kv ? kv_stage_[slot].k.data() : cache.k.data();
                void* v_ptr = staged_kv ? kv_stage_[slot].v.data() : cache.v.data();
                auto tKCache = gb.bind_external(aurex::TensorView::make_3d(
                    k_ptr, full_kv_heads_, cap, full_head_dim_, aurex::DType::BF16));
                auto tVCache = gb.bind_external(aurex::TensorView::make_3d(
                    v_ptr, full_kv_heads_, cap, full_head_dim_, aurex::DType::BF16));
                auto tQNorm = gb.bind_external(aurex::TensorView::make_1d(
                    layer.q_norm_weight->data(), full_head_dim_, aurex::DType::BF16));
                auto tKNorm = gb.bind_external(aurex::TensorView::make_1d(
                    layer.k_norm_weight->data(), full_head_dim_, aurex::DType::BF16));

                auto tFullQkv = record_proj(layer.qkv_proj, layer.qkv_weight_jm, tNormed);
#if defined(AILA_HAS_LEVEL_ZERO)
                if (staged_kv) {
                    ze_event_handle_t wait_ev = kv_pref_done[full_ordinal];
                    gb.custom_l0_node(
                        {tFullQkv}, {tKCache, tVCache},
                        [wait_ev](ze_command_list_handle_t cmd_list,
                                  const std::vector<void*>&,
                                  const std::vector<void*>&) {
                            ze_event_handle_t ev = wait_ev;
                            if (zeCommandListAppendWaitOnEvents(cmd_list, 1, &ev) != ZE_RESULT_SUCCESS) {
                                throw std::runtime_error("EnsureDecodeGraph: WaitOnEvents(kv_prefetch) failed");
                            }
                        },
                        "kv_offload_wait_prefetch");
                }
#endif
                auto tGate = gb.alloc_virtual_2d(1, full_q_dim_, aurex::DType::BF16);
                auto tQ = gb.decode_prepare_qgkv_partial_bf16_ctrl(
                    tFullQkv, tQNorm, tKNorm, tKCache, tVCache, tGate,
                    full_q_heads_, full_kv_heads_, full_head_dim_, full_rotary_dim,
                    cfg_.rope.rope_theta, cfg_.rms_norm_eps);
                auto tAttn = gb.sdpa_decode_bf16_ctrl(
                    tQ, tKCache, tVCache, full_q_heads_, full_kv_heads_, cap, 0.0f);
#if defined(AILA_HAS_LEVEL_ZERO)
                if (staged_kv) {
                    ze_event_handle_t sig_ev = kv_written[full_ordinal];
                    gb.custom_l0_node(
                        {tAttn}, {tKCache, tVCache},
                        [sig_ev](ze_command_list_handle_t cmd_list,
                                 const std::vector<void*>&,
                                 const std::vector<void*>&) {
                            if (zeCommandListAppendSignalEvent(cmd_list, sig_ev) != ZE_RESULT_SUCCESS) {
                                throw std::runtime_error("EnsureDecodeGraph: SignalEvent(kv_written) failed");
                            }
                        },
                        "kv_offload_signal_written");
                }
#endif
                auto tGated = gb.sigmoid_mul_bf16(tAttn, tGate, tAttn);
                tMixerOut = record_proj(layer.o_proj, layer.o_weight_jm, tGated);
                ++full_ordinal;
            }

            tNormed = gb.fused_add_rmsnorm_bf16(
                tHidden, tMixerOut, tPostAttnNorm, cfg_.rms_norm_eps, tHidden);

            aurex::TensorId tAct;
            if (layer.gate_up_proj.IsNf4()) {
                const Bnb4BitLinear* nf4 = layer.gate_up_proj.AsNf4();
                const int bs = nf4->blocksize();
                auto tWp = gb.bind_external(aurex::TensorView::make_2d(
                    const_cast<void*>(nf4->packed_weight_tensor()->data()),
                    layer.gate_up_proj.OutFeatures(), layer.gate_up_proj.InFeatures() / 2,
                    aurex::DType::U8));
                auto tAbs = gb.bind_external(aurex::TensorView::make_2d(
                    const_cast<void*>(nf4->active_absmax_data()),
                    layer.gate_up_proj.OutFeatures(), layer.gate_up_proj.InFeatures() / bs,
                    nf4->has_bf16_absmax() ? aurex::DType::BF16 : aurex::DType::F32));
                aurex::TensorId tQmap{};
                if (!nf4->is_standard_nf4_qmap()) {
                    tQmap = gb.bind_external(aurex::TensorView::make_1d(
                        const_cast<void*>(nf4->quant_map_tensor()->data()), 16, aurex::DType::F32));
                }
                tAct = gb.gemv_nf4_gate_up_swiglu_bf16(tWp, tAbs, tNormed, bs, tQmap);
            } else {
                auto tWgu = gb.bind_external(aurex::TensorView::make_2d(
                    bf16_gemv_weight_ptr(layer.gate_up_proj, layer.gate_up_weight_jm),
                    2 * ff_dim_, H, aurex::DType::BF16, aurex::BLayout::ColMajorNT));
                tAct = gb.gemv_bf16_gate_up_swiglu(tWgu, tNormed);
            }
            auto tDown = record_proj(layer.down_proj, layer.down_weight_jm, tAct);
            tNormed = gb.fused_add_rmsnorm_bf16(
                tHidden, tDown, tPostMlpNorm, cfg_.rms_norm_eps, tHidden);
        }

        auto tLogits = gb.bind_external(aurex::TensorView::make_2d(
            buf_.decode_logits.data(), 1, cfg_.vocab_size, aurex::DType::BF16));
        if (lm_head_q8_enabled_) {
            auto tLmQ8 = gb.bind_external(aurex::TensorView::make_2d(
                lm_head_q8_weight_.data(), cfg_.vocab_size, H, aurex::DType::I8));
            auto tLmScales = gb.bind_external(aurex::TensorView::make_2d(
                lm_head_q8_scale_.data(), cfg_.vocab_size, H / 64, aurex::DType::F32));
            gb.gemv_w8a16_bf16(tLmQ8, tLmScales, tNormed, 64, {}, {}, tLogits);
        } else {
            void* lm_w_ptr = lm_head_.gemv_weight().valid()
                ? const_cast<void*>(lm_head_.gemv_weight().data())
                : const_cast<void*>(lm_head_.weight()->data());
            auto tLmW = gb.bind_external(aurex::TensorView::make_2d(
                lm_w_ptr, cfg_.vocab_size, H, aurex::DType::BF16, aurex::BLayout::ColMajorNT));
            gb.gemv_bf16(tLmW, tNormed, tLogits);
        }

        gb.argmax_bf16(tLogits, {}, &host_block->argmax_out);
        const bool has_argmax = true;

        auto exec = gb.compile(/*enable_fusion=*/true, /*enable_tier3_jit=*/false);

#if defined(AILA_HAS_LEVEL_ZERO)
        ze_command_list_handle_t ctrl_cl = nullptr;
        struct CtrlClGuard {
            ze_command_list_handle_t& cl;
            bool active = true;
            ~CtrlClGuard() {
                if (active && cl) {
                    (void)zeCommandListDestroy(cl);
                    cl = nullptr;
                }
            }
        } ctrl_cl_guard{ctrl_cl, true};

        if (exec.device_control_ptr() != nullptr) {
            ze_command_list_desc_t cl_desc{
                ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr, aurex_ctx->compute_ordinal(), 0};
            if (zeCommandListCreate(aurex_ctx->ze_context(), aurex_ctx->ze_device(),
                                    &cl_desc, &ctrl_cl) != ZE_RESULT_SUCCESS) {
                throw std::runtime_error("EnsureDecodeGraph: zeCommandListCreate(ctrl) failed");
            }
            if (zeCommandListAppendMemoryCopy(ctrl_cl, exec.device_control_ptr(), &host_block->ctrl,
                                              sizeof(aurex::GraphControl), nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) {
                throw std::runtime_error("EnsureDecodeGraph: ctrl H2D append failed");
            }
            if (embed_host_.valid()) {
                if (zeCommandListAppendMemoryCopy(ctrl_cl, hidden_dev, host_hidden,
                                                  row_bytes, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) {
                    throw std::runtime_error("EnsureDecodeGraph: host_embed H2D append failed");
                }
            } else if (token_id_dev != nullptr) {
                if (zeCommandListAppendMemoryCopy(ctrl_cl, token_id_dev, &host_block->token_id,
                                                  sizeof(int32_t), nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) {
                    throw std::runtime_error("EnsureDecodeGraph: token_id H2D append failed");
                }
            }
            if (zeCommandListAppendBarrier(ctrl_cl, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) {
                throw std::runtime_error("EnsureDecodeGraph: ctrl barrier append failed");
            }
            if (zeCommandListClose(ctrl_cl) != ZE_RESULT_SUCCESS) {
                throw std::runtime_error("EnsureDecodeGraph: zeCommandListClose(ctrl) failed");
            }
        }
#endif

        const auto& st = exec.stats();
        AILA_LOG_INFO("[Qwen3.5] Compiled Aurex decode graph (%s%s%s%s): ops=%zu kernels=%zu arena=%.1fKB compile=%.2fms",
                      is_nf4_ ? "nf4" : "bf16",
                      lm_head_q8_enabled_ ? "+q8head" : "",
                      kv_offload_enabled_ ? "+kvoffload" : "",
                      has_argmax ? "+argmax" : "",
                      st.recorded_ops, st.lowered_kernels,
                      st.arena_bytes_used / 1024.0, st.compile_us / 1000.0);

        session.graphAurexCtx_ = std::move(aurex_ctx);
        session.decodeGraphWorkspace_ = std::move(ws);
        session.graphTokenIdDev_ = token_id_dev;
        session.graphHiddenDev_ = hidden_dev;
        session.graphHostBlock_ = host_block;
        session.graphHostHidden_ = host_hidden;
        session.graphHasArgmax_ = has_argmax;
        session.graphNeedsSyclSync_ = true;
        session.graphLogitsPtr_ = buf_.decode_logits.data();
        session.decodeGraph_ = std::make_unique<aurex::ExecutableGraph>(std::move(exec));
#if defined(AILA_HAS_LEVEL_ZERO)
        session.graphCtrlCmdList_ = ctrl_cl;
        ctrl_cl_guard.active = false;
        session.graphUsesKvOffload_ = use_kv_offload;
        session.graphKvEventPool_ = kv_event_pool;
        session.graphKvPrefetchDone_ = std::move(kv_pref_done);
        session.graphKvWritten_ = std::move(kv_written);
        session.graphKvAllWritebackDone_ = kv_all_wb_done;
        kv_events_guard.active = false;
#endif
        return true;
    } catch (const std::exception& e) {
        AILA_LOG_WARN("[Qwen3.5] Aurex decode graph compilation failed; falling back to eager: %s", e.what());
        session.InvalidateDecodeGraph();
        return false;
    }
}

void Qwen35HybridBackend::BuildDecoderPlan() {
    auto plan = std::make_unique<DecoderPlan>();
    const int begin = stage_layer_begin();
    const int end = stage_layer_end();
    plan->initialNormWeight = (begin < end) ? layers_[static_cast<size_t>(begin)].input_ln_weight : nullptr;
    plan->layers.reserve(static_cast<size_t>(std::max(0, end - begin)));
    for (int i = begin; i < end; ++i) {
        const auto kind = !layers_[static_cast<size_t>(i)].is_linear ? LayerKind::FullAttention
            : use_delta_linear_ ? LayerKind::DeltaNet : LayerKind::LegacyLinearAttention;
        plan->hasRecurrentLayers |= kind == LayerKind::DeltaNet;
        Tensor* postMlpNorm = (i + 1 < end)
            ? layers_[static_cast<size_t>(i + 1)].input_ln_weight
            : (stage_cfg_.is_last_stage() ? final_norm_weight_ : nullptr);
        // Projection addresses remain stable after loading; bind the existing
        // cross-layer residual + norm fusion rather than splitting its kernels.
        // Keep plan.cacheIndex as the global layer index so DFlash2 tap matching stays exact.
        plan->layers.push_back({&layers_[static_cast<size_t>(i)], postMlpNorm, i, kind});
    }
    decoderPlan_ = std::move(plan);
}

void Qwen35HybridBackend::SetEmbeddingOverrides(
    Session& session,
    const std::vector<int>& positions,
    const std::vector<sycl::ext::oneapi::bfloat16>& embeddings,
    int hidden_size) {
    ValidateSession(session);
    if (positions.empty() || embeddings.empty() || hidden_size <= 0 ||
        positions.size() > std::numeric_limits<size_t>::max() / static_cast<size_t>(hidden_size) ||
        embeddings.size() != positions.size() * static_cast<size_t>(hidden_size)) {
        ClearEmbeddingOverrides(session);
        return;
    }
    auto newPositions = positions;
    auto newValues = embeddings;
    // Forward borrows the host vectors for asynchronous copies.
    session.context_->synchronize();
    session.InvalidateDecodeGraph();
    session.embeddingOverridePositions_.swap(newPositions);
    session.embeddingOverrideValues_.swap(newValues);
    session.embeddingOverrideHiddenSize_ = hidden_size;
}

void Qwen35HybridBackend::ClearEmbeddingOverrides(Session& session) {
    ValidateSession(session);
    if (!session.embeddingOverrideValues_.empty()) session.context_->synchronize();
    session.embeddingOverridePositions_.clear();
    session.embeddingOverrideValues_.clear();
    session.embeddingOverrideHiddenSize_ = 0;
}

void Qwen35HybridBackend::SetMropePositions(Context& ctx,
                                            Session& session,
                                            const std::vector<int>& pos_t,
                                            const std::vector<int>& pos_h,
                                            const std::vector<int>& pos_w,
                                            int text_pos_delta) {
    ValidateSession(session);
    if (pos_t.empty() || pos_h.empty() || pos_w.empty() ||
        pos_t.size() != pos_h.size() || pos_t.size() != pos_w.size()) {
        ClearMropePositions(session);
        return;
    }
    if (pos_t.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("Qwen35HybridBackend: too many MRoPE positions");
    }
    const size_t bytes = aila::memory::checked_memory_product(pos_t.size(), sizeof(int));
    const auto shape = std::vector<int64_t>{static_cast<int64_t>(pos_t.size())};
    auto newT = Tensor::allocate(ctx, shape, aila::DType::s32);
    auto newH = Tensor::allocate(ctx, shape, aila::DType::s32);
    auto newW = Tensor::allocate(ctx, shape, aila::DType::s32);
    ctx.memcpy_h2d(newT.data(), pos_t.data(), bytes);
    ctx.memcpy_h2d(newH.data(), pos_h.data(), bytes);
    ctx.memcpy_h2d(newW.data(), pos_w.data(), bytes);
    // These blocking copies also retire earlier work borrowing the old tensors.
    session.InvalidateDecodeGraph();
    session.mropePosT_ = std::move(newT);
    session.mropePosH_ = std::move(newH);
    session.mropePosW_ = std::move(newW);
    session.mropePromptLength_ = static_cast<int>(pos_t.size());
    session.mropeTextPositionDelta_ = text_pos_delta;
    if (is_pipeline_head()) {
        for (size_t p = 0; p < pp_peers_.size() && p < session.peer_sessions_.size(); ++p) {
            if (session.peer_sessions_[p]) {
                pp_peers_[p].backend->SetMropePositions(
                    *pp_peers_[p].ctx, *session.peer_sessions_[p], pos_t, pos_h, pos_w, text_pos_delta);
            }
        }
    }
}

void Qwen35HybridBackend::ClearMropePositions(Session& session) {
    ValidateSession(session);
    if (session.mropePosT_.valid() || session.mropePosH_.valid() || session.mropePosW_.valid()) {
        session.context_->synchronize();
    }
    session.mropePosT_ = Tensor();
    session.mropePosH_ = Tensor();
    session.mropePosW_ = Tensor();
    session.mropePromptLength_ = 0;
    session.mropeTextPositionDelta_ = 0;
    session.graphNeedsSyclSync_ = true;
    if (is_pipeline_head()) {
        for (size_t p = 0; p < pp_peers_.size() && p < session.peer_sessions_.size(); ++p) {
            if (session.peer_sessions_[p]) {
                pp_peers_[p].backend->ClearMropePositions(*session.peer_sessions_[p]);
            }
        }
    }
}

void Qwen35HybridBackend::TrimVisionStateToLength(
    Session& session, int newLength, int newTextPosDelta) {
    ValidateSession(session);
    if (newLength <= 0) {
        ClearEmbeddingOverrides(session);
        ClearMropePositions(session);
        return;
    }
    if (!session.embeddingOverridePositions_.empty() ||
        session.mropePosT_.valid() || session.mropePosH_.valid() || session.mropePosW_.valid()) {
        session.context_->synchronize();
    }
    if (!session.embeddingOverridePositions_.empty() && session.embeddingOverrideHiddenSize_ > 0) {
        const size_t stride = static_cast<size_t>(session.embeddingOverrideHiddenSize_);
        std::vector<int> keptPositions;
        std::vector<sycl::ext::oneapi::bfloat16> keptValues;
        keptPositions.reserve(session.embeddingOverridePositions_.size());
        keptValues.reserve(session.embeddingOverrideValues_.size());
        for (size_t i = 0; i < session.embeddingOverridePositions_.size(); ++i) {
            if (session.embeddingOverridePositions_[i] < newLength) {
                keptPositions.push_back(session.embeddingOverridePositions_[i]);
                const auto* src = session.embeddingOverrideValues_.data() + i * stride;
                keptValues.insert(keptValues.end(), src, src + stride);
            }
        }
        session.embeddingOverridePositions_ = std::move(keptPositions);
        session.embeddingOverrideValues_ = std::move(keptValues);
        if (session.embeddingOverridePositions_.empty()) {
            session.embeddingOverrideHiddenSize_ = 0;
        }
    }
    if (session.mropePromptLength_ > newLength) {
        session.mropePromptLength_ = newLength;
    }
    session.mropeTextPositionDelta_ = newTextPosDelta;
    if (is_pipeline_head()) {
        for (size_t p = 0; p < pp_peers_.size() && p < session.peer_sessions_.size(); ++p) {
            if (session.peer_sessions_[p]) {
                pp_peers_[p].backend->TrimVisionStateToLength(
                    *session.peer_sessions_[p], newLength, newTextPosDelta);
            }
        }
    }
}

void Qwen35HybridBackend::set_embedding_overrides(
    const std::vector<int>& positions,
    const std::vector<sycl::ext::oneapi::bfloat16>& embeddings,
    int hidden_size) {
    if (positions.empty() || embeddings.empty() || hidden_size <= 0 ||
        positions.size() > std::numeric_limits<size_t>::max() / static_cast<size_t>(hidden_size) ||
        embeddings.size() != positions.size() * static_cast<size_t>(hidden_size)) {
        clear_embedding_overrides();
        return;
    }
    if (!context_ || !sessionOwner_) {
        throw std::logic_error("Qwen35HybridBackend: embedding overrides require a loaded model");
    }
    SetEmbeddingOverrides(DefaultSession(*context_), positions, embeddings, hidden_size);
}

void Qwen35HybridBackend::clear_embedding_overrides() {
    if (!defaultSession_) return;
    ClearEmbeddingOverrides(*defaultSession_);
}

void Qwen35HybridBackend::set_mrope_positions(Context& ctx,
                                              const std::vector<int>& pos_t,
                                              const std::vector<int>& pos_h,
                                              const std::vector<int>& pos_w,
                                              int text_pos_delta) {
    if (pos_t.empty() || pos_h.empty() || pos_w.empty() ||
        pos_t.size() != pos_h.size() || pos_t.size() != pos_w.size()) {
        clear_mrope_positions();
        return;
    }
    SetMropePositions(ctx, DefaultSession(ctx), pos_t, pos_h, pos_w, text_pos_delta);
}

void Qwen35HybridBackend::clear_mrope_positions() {
    if (!defaultSession_) return;
    ClearMropePositions(*defaultSession_);
}

void Qwen35HybridBackend::run_linear_delta_decode_gpu(Context& ctx, Layer& layer, LayerCache& cache,
                                                      Tensor& qkv_src, Tensor& z_src,
                                                      Tensor& a_src, Tensor& b_src) {
    run_linear_delta_decode_gpu(ctx, layer, cache, qkv_src, z_src, a_src, b_src, buf_.attn_out);
}

void Qwen35HybridBackend::run_linear_delta_decode_gpu(Context& ctx, Layer& layer, LayerCache& cache,
                                                      Tensor& qkv_src, Tensor& z_src,
                                                      Tensor& a_src, Tensor& b_src,
                                                      Tensor& out_dst) {
    DeltaNetGeometry geom = DeltaNetGeometry::create(
        linear_q_heads_, linear_kv_heads_, linear_head_dim_, cfg_.linear_value_head_dim,
        linear_conv_kernel_dim_, cfg_.rms_norm_eps, GateActivation::Silu);
    DeltaNetWeights weights;
    weights.conv_weight = static_cast<const bf16*>(layer.linear_conv1d_weight->data());
    weights.norm_weight = static_cast<const float*>(layer.linear_norm_weight->data());
    weights.a_log = static_cast<const float*>(layer.linear_A_log->data());
    weights.dt_bias = static_cast<const bf16*>(layer.linear_dt_bias->data());

    DeltaNetState state;
    state.state = static_cast<float*>(cache.linear_state.data());
    state.conv_state = cache.linear_conv_state.valid()
        ? static_cast<float*>(cache.linear_conv_state.data())
        : nullptr;
    state.conv_head = cache.linear_conv_head;
    state.device_state_dirty = cache.device_state_dirty;

    ops::run_linear_delta_decode_gpu(
        ctx, geom, weights, state,
        static_cast<const bf16*>(qkv_src.data()),
        static_cast<const bf16*>(z_src.data()),
        static_cast<const bf16*>(a_src.data()),
        static_cast<const bf16*>(b_src.data()),
        static_cast<bf16*>(out_dst.data()));

    cache.linear_conv_head = state.conv_head;
    cache.device_state_dirty = state.device_state_dirty;
}

void Qwen35HybridBackend::run_linear_delta_decode_rows_gpu(
    Context& ctx, Layer& layer, LayerCache* const* caches, int count,
    Tensor& linear_all_src, Tensor& out_dst) {
    DeltaNetGeometry geom = DeltaNetGeometry::create(
        linear_q_heads_, linear_kv_heads_, linear_head_dim_, cfg_.linear_value_head_dim,
        linear_conv_kernel_dim_, cfg_.rms_norm_eps, GateActivation::Silu);
    DeltaNetWeights weights;
    weights.conv_weight = static_cast<const bf16*>(layer.linear_conv1d_weight->data());
    weights.norm_weight = static_cast<const float*>(layer.linear_norm_weight->data());
    weights.a_log = static_cast<const float*>(layer.linear_A_log->data());
    weights.dt_bias = static_cast<const bf16*>(layer.linear_dt_bias->data());

    DeltaNetState states[4];
    DeltaNetState* statePtrs[4] = {};
    for (int r = 0; r < count; ++r) {
        states[r].state = static_cast<float*>(caches[r]->linear_state.data());
        states[r].conv_state = caches[r]->linear_conv_state.valid()
            ? static_cast<float*>(caches[r]->linear_conv_state.data())
            : nullptr;
        states[r].conv_head = caches[r]->linear_conv_head;
        states[r].device_state_dirty = caches[r]->device_state_dirty;
        statePtrs[r] = &states[r];
    }

    ops::run_linear_delta_decode_rows_gpu(
        ctx, geom, weights, statePtrs, count,
        static_cast<const bf16*>(linear_all_src.data()),
        static_cast<bf16*>(out_dst.data()));

    for (int r = 0; r < count; ++r) {
        caches[r]->linear_conv_head = states[r].conv_head;
        caches[r]->device_state_dirty = states[r].device_state_dirty;
    }
}

void Qwen35HybridBackend::run_linear_delta_prefill_gpu_batched(
    Context& ctx, Layer& layer, LayerCache& cache,
    Tensor& fused_all, Tensor& out_dst, int seq_len, bool decode_order) {
    DeltaNetGeometry geom = DeltaNetGeometry::create(
        linear_q_heads_, linear_kv_heads_, linear_head_dim_, cfg_.linear_value_head_dim,
        linear_conv_kernel_dim_, cfg_.rms_norm_eps, GateActivation::Silu);
    DeltaNetWeights weights;
    weights.conv_weight = static_cast<const bf16*>(layer.linear_conv1d_weight->data());
    weights.norm_weight = static_cast<const float*>(layer.linear_norm_weight->data());
    weights.a_log = static_cast<const float*>(layer.linear_A_log->data());
    weights.dt_bias = static_cast<const bf16*>(layer.linear_dt_bias->data());

    DeltaNetState state;
    state.state = static_cast<float*>(cache.linear_state.data());
    state.conv_state = cache.linear_conv_state.valid()
        ? static_cast<float*>(cache.linear_conv_state.data())
        : nullptr;
    state.conv_head = cache.linear_conv_head;
    state.device_state_dirty = cache.device_state_dirty;

    const bf16* fused_ptr = static_cast<const bf16*>(fused_all.data());
    bf16* out_ptr = static_cast<bf16*>(out_dst.data());
    if (seq_len >= 16 &&
        ops::try_linear_delta_prefill_chunked(
            ctx, geom, weights, state, gdn_chunk_scratch_,
            fused_ptr, out_ptr, seq_len, false)) {
        cache.linear_conv_head = state.conv_head;
        cache.device_state_dirty = state.device_state_dirty;
        return;
    }

    ops::run_linear_delta_prefill_gpu_batched(
        ctx, geom, weights, state, fused_ptr, out_ptr, seq_len, decode_order);

    cache.linear_conv_head = state.conv_head;
    cache.device_state_dirty = state.device_state_dirty;
}

void Qwen35HybridBackend::debug_compare_linear_delta_decode(Context& ctx, int layer_idx,
                                                            Layer& layer, LayerCache& cache,
                                                            Tensor& qkv_src, Tensor& z_src,
                                                            Tensor& a_src, Tensor& b_src) {
    std::vector<float> orig_state(cache.host_linear_state.size(), 0.0f);
    std::vector<float> orig_conv(cache.host_linear_conv_state.size(), 0.0f);
    if (cache.linear_state.valid() && !orig_state.empty()) {
        ctx.memcpy_d2h(orig_state.data(), cache.linear_state.data(),
                       orig_state.size() * sizeof(float));
    }
    if (cache.linear_conv_state.valid() && !orig_conv.empty()) {
        ctx.memcpy_d2h(orig_conv.data(), cache.linear_conv_state.data(),
                       orig_conv.size() * sizeof(float));
    }

    run_linear_delta_decode_gpu(ctx, layer, cache, qkv_src, z_src, a_src, b_src);

    std::vector<bf16> gpu_out((size_t)linear_kv_dim_);
    std::vector<float> gpu_state(orig_state.size(), 0.0f);
    std::vector<float> gpu_conv(orig_conv.size(), 0.0f);
    ctx.memcpy_d2h(gpu_out.data(), buf_.attn_out.data(), gpu_out.size() * sizeof(bf16));
    if (cache.linear_state.valid() && !gpu_state.empty()) {
        ctx.memcpy_d2h(gpu_state.data(), cache.linear_state.data(),
                       gpu_state.size() * sizeof(float));
    }
    if (cache.linear_conv_state.valid() && !gpu_conv.empty()) {
        ctx.memcpy_d2h(gpu_conv.data(), cache.linear_conv_state.data(),
                       gpu_conv.size() * sizeof(float));
    }

    if (cache.linear_state.valid() && !orig_state.empty()) {
        ctx.memcpy_h2d(cache.linear_state.data(), orig_state.data(),
                       orig_state.size() * sizeof(float));
    }
    if (cache.linear_conv_state.valid() && !orig_conv.empty()) {
        ctx.memcpy_h2d(cache.linear_conv_state.data(), orig_conv.data(),
                       orig_conv.size() * sizeof(float));
    }
    cache.host_linear_state = orig_state;
    cache.host_linear_conv_state = orig_conv;
    cache.device_state_dirty = false;

    run_linear_delta_host(ctx, layer, cache, qkv_src, z_src, a_src, b_src, 1);

    std::vector<bf16> host_out((size_t)linear_kv_dim_);
    ctx.memcpy_d2h(host_out.data(), buf_.attn_out.data(), host_out.size() * sizeof(bf16));

    auto max_abs_bf16 = [](const std::vector<bf16>& a, const std::vector<bf16>& b,
                           size_t* idx_out, float* a_val_out, float* b_val_out) {
        float best = 0.0f;
        size_t best_idx = 0;
        float best_a = 0.0f;
        float best_b = 0.0f;
        for (size_t i = 0; i < a.size(); ++i) {
            float av = static_cast<float>(a[i]);
            float bv = static_cast<float>(b[i]);
            float diff = std::abs(av - bv);
            if (diff > best) {
                best = diff;
                best_idx = i;
                best_a = av;
                best_b = bv;
            }
        }
        if (idx_out) *idx_out = best_idx;
        if (a_val_out) *a_val_out = best_a;
        if (b_val_out) *b_val_out = best_b;
        return best;
    };
    auto max_abs_f32 = [](const std::vector<float>& a, const std::vector<float>& b,
                          size_t* idx_out, float* a_val_out, float* b_val_out) {
        float best = 0.0f;
        size_t best_idx = 0;
        float best_a = 0.0f;
        float best_b = 0.0f;
        for (size_t i = 0; i < a.size(); ++i) {
            float diff = std::abs(a[i] - b[i]);
            if (diff > best) {
                best = diff;
                best_idx = i;
                best_a = a[i];
                best_b = b[i];
            }
        }
        if (idx_out) *idx_out = best_idx;
        if (a_val_out) *a_val_out = best_a;
        if (b_val_out) *b_val_out = best_b;
        return best;
    };

    size_t out_idx = 0, state_idx = 0, conv_idx = 0;
    float gpu_out_val = 0.0f, host_out_val = 0.0f;
    float gpu_state_val = 0.0f, host_state_val = 0.0f;
    float gpu_conv_val = 0.0f, host_conv_val = 0.0f;
    float out_diff = max_abs_bf16(gpu_out, host_out, &out_idx, &gpu_out_val, &host_out_val);
    float state_diff = gpu_state.empty() ? 0.0f
        : max_abs_f32(gpu_state, cache.host_linear_state,
                      &state_idx, &gpu_state_val, &host_state_val);
    float conv_diff = gpu_conv.empty() ? 0.0f
        : max_abs_f32(gpu_conv, cache.host_linear_conv_state,
                      &conv_idx, &gpu_conv_val, &host_conv_val);

    AILA_LOG_INFO(
        "[Q35LinearCompare] layer=%d out_max=%.6g idx=%zu gpu=%.6g host=%.6g "
        "state_max=%.6g idx=%zu gpu=%.6g host=%.6g conv_max=%.6g idx=%zu gpu=%.6g host=%.6g",
        layer_idx, out_diff, out_idx, gpu_out_val, host_out_val,
        state_diff, state_idx, gpu_state_val, host_state_val,
        conv_diff, conv_idx, gpu_conv_val, host_conv_val);
}

void Qwen35HybridBackend::run_linear_delta_host(Context& ctx, Layer& layer, LayerCache& cache,
                                                Tensor& qkv_src, Tensor& z_src,
                                                Tensor& a_src, Tensor& b_src,
                                                int seq_len) {
    run_linear_delta_host(ctx, layer, cache, qkv_src, z_src, a_src, b_src, seq_len, buf_.attn_out);
}

void Qwen35HybridBackend::run_linear_delta_host(Context& ctx, Layer& layer, LayerCache& cache,
                                                Tensor& qkv_src, Tensor& z_src,
                                                Tensor& a_src, Tensor& b_src,
                                                int seq_len, Tensor& out_dst) {
    const int qkv_dim = linear_qkv_dim_;
    const int z_dim = linear_z_dim_;
    const int num_heads = linear_kv_heads_;
    const int head_k_dim = linear_head_dim_;
    const int head_v_dim = cfg_.linear_value_head_dim;
    const int kernel = linear_conv_kernel_dim_;

    if (cache.device_state_dirty) {
        if (!cache.host_linear_state.empty() && cache.linear_state.valid()) {
            ctx.memcpy_d2h(cache.host_linear_state.data(), cache.linear_state.data(),
                           cache.host_linear_state.size() * sizeof(float));
        }
        if (!cache.host_linear_conv_state.empty() && cache.linear_conv_state.valid()) {
            ctx.memcpy_d2h(cache.host_linear_conv_state.data(), cache.linear_conv_state.data(),
                           cache.host_linear_conv_state.size() * sizeof(float));
        }
        cache.device_state_dirty = false;
    }

    auto& scratch = linear_delta_scratch_;
    scratch.h_qkv.resize((size_t)seq_len * qkv_dim);
    scratch.h_z.resize((size_t)seq_len * z_dim);
    scratch.h_a.resize((size_t)seq_len * num_heads);
    scratch.h_b.resize((size_t)seq_len * num_heads);
    ctx.memcpy_d2h(scratch.h_qkv.data(), qkv_src.data(), scratch.h_qkv.size() * sizeof(bf16));
    ctx.memcpy_d2h(scratch.h_z.data(), z_src.data(), scratch.h_z.size() * sizeof(bf16));
    ctx.memcpy_d2h(scratch.h_a.data(), a_src.data(), scratch.h_a.size() * sizeof(bf16));
    ctx.memcpy_d2h(scratch.h_b.data(), b_src.data(), scratch.h_b.size() * sizeof(bf16));

    std::vector<float>& h_conv_state = cache.host_linear_conv_state;
    if (h_conv_state.size() != (size_t)std::max(0, kernel - 1) * (size_t)linear_conv_channels_) {
        h_conv_state.assign((size_t)std::max(0, kernel - 1) * (size_t)linear_conv_channels_, 0.0f);
    }

    std::vector<float>& state = cache.host_linear_state;
    if (state.size() != (size_t)num_heads * (size_t)head_k_dim * (size_t)head_v_dim) {
        state.assign((size_t)num_heads * (size_t)head_k_dim * (size_t)head_v_dim, 0.0f);
    }

    scratch.conv_in.resize((size_t)seq_len * qkv_dim);
    scratch.z.resize((size_t)seq_len * z_dim);
    scratch.a.resize((size_t)seq_len * num_heads);
    scratch.b.resize((size_t)seq_len * num_heads);
    for (size_t i = 0; i < scratch.conv_in.size(); ++i) scratch.conv_in[i] = static_cast<float>(scratch.h_qkv[i]);
    for (size_t i = 0; i < scratch.z.size(); ++i) scratch.z[i] = static_cast<float>(scratch.h_z[i]);
    for (size_t i = 0; i < scratch.a.size(); ++i) scratch.a[i] = static_cast<float>(scratch.h_a[i]);
    for (size_t i = 0; i < scratch.b.size(); ++i) scratch.b[i] = static_cast<float>(scratch.h_b[i]);

    scratch.conv_out.assign((size_t)seq_len * qkv_dim, 0.0f);
    for (int t = 0; t < seq_len; ++t) {
        const float* x_t = scratch.conv_in.data() + (size_t)t * qkv_dim;
        float* y_t = scratch.conv_out.data() + (size_t)t * qkv_dim;
        for (int c = 0; c < qkv_dim; ++c) {
            const float* w = layer.host_linear_conv.data() + (size_t)c * kernel;
            float v = 0.0f;
            for (int j = 0; j < kernel - 1; ++j) {
                if (kernel > 1) {
                    v += h_conv_state[(size_t)j * qkv_dim + c] * w[j];
                }
            }
            v += x_t[c] * w[kernel - 1];
            y_t[c] = silu(v);
        }
        if (kernel > 1) {
            if (kernel - 2 > 0) {
                std::memmove(h_conv_state.data(),
                             h_conv_state.data() + qkv_dim,
                             (size_t)(kernel - 2) * qkv_dim * sizeof(float));
            }
            std::memcpy(h_conv_state.data() + (size_t)(kernel - 2) * qkv_dim,
                        x_t, (size_t)qkv_dim * sizeof(float));
        }
    }

    scratch.q.resize((size_t)seq_len * linear_q_dim_);
    scratch.k.resize((size_t)seq_len * linear_q_dim_);
    scratch.v.resize((size_t)seq_len * linear_kv_dim_);
    for (int t = 0; t < seq_len; ++t) {
        const float* src = scratch.conv_out.data() + (size_t)t * qkv_dim;
        std::memcpy(scratch.q.data() + (size_t)t * linear_q_dim_, src, (size_t)linear_q_dim_ * sizeof(float));
        std::memcpy(scratch.k.data() + (size_t)t * linear_q_dim_, src + linear_q_dim_, (size_t)linear_q_dim_ * sizeof(float));
        std::memcpy(scratch.v.data() + (size_t)t * linear_kv_dim_, src + linear_q_dim_ + linear_q_dim_,
                    (size_t)linear_kv_dim_ * sizeof(float));
    }

    head_l2_norm_inplace(scratch.q, seq_len, linear_q_heads_, head_k_dim, cfg_.rms_norm_eps);
    head_l2_norm_inplace(scratch.k, seq_len, linear_q_heads_, head_k_dim, cfg_.rms_norm_eps);

    const float scale = 1.0f / std::sqrt(static_cast<float>(head_k_dim));
    scratch.out.assign((size_t)seq_len * linear_kv_dim_, 0.0f);
    scratch.sk.resize((size_t)head_v_dim);
    scratch.d.resize((size_t)head_v_dim);

    for (int t = 0; t < seq_len; ++t) {
        for (int hv = 0; hv < num_heads; ++hv) {
            int hk = ops::linear_delta_key_head_for_value_head(hv, linear_q_heads_, num_heads);
            const float* q_h = scratch.q.data() + (size_t)t * linear_q_dim_ + (size_t)hk * head_k_dim;
            const float* k_h = scratch.k.data() + (size_t)t * linear_q_dim_ + (size_t)hk * head_k_dim;
            const float* v_h = scratch.v.data() + (size_t)t * linear_kv_dim_ + (size_t)hv * head_v_dim;

            float beta = 1.0f / (1.0f + std::exp(-scratch.b[(size_t)t * num_heads + hv]));
            float alpha = scratch.a[(size_t)t * num_heads + hv];
            float g_pre = softplus(alpha + layer.host_linear_dt_bias[(size_t)hv]) *
                          layer.host_linear_A_negexp[(size_t)hv];
            float decay = std::exp(g_pre);

            // S: [key_dim, value_dim] per head (row-major)
            float* S = state.data() + ((size_t)hv * head_k_dim * head_v_dim);
            for (int idx = 0; idx < head_k_dim * head_v_dim; ++idx) S[idx] *= decay;

            for (int dv = 0; dv < head_v_dim; ++dv) {
                float acc = 0.0f;
                for (int j = 0; j < head_k_dim; ++j) {
                    acc += S[(size_t)j * head_v_dim + dv] * k_h[j];
                }
                scratch.sk[(size_t)dv] = acc;
                scratch.d[(size_t)dv] = (v_h[dv] - acc) * beta;
            }

            for (int j = 0; j < head_k_dim; ++j) {
                float kj = k_h[j];
                float* row = S + (size_t)j * head_v_dim;
                for (int dv = 0; dv < head_v_dim; ++dv) {
                    row[dv] += kj * scratch.d[(size_t)dv];
                }
            }

            float* o_h = scratch.out.data() + (size_t)t * linear_kv_dim_ + (size_t)hv * head_v_dim;
            for (int dv = 0; dv < head_v_dim; ++dv) {
                float acc = 0.0f;
                for (int j = 0; j < head_k_dim; ++j) {
                    acc += S[(size_t)j * head_v_dim + dv] * q_h[j];
                }
                o_h[dv] = acc * scale;
            }
        }
    }

    head_rms_norm_and_silu_gate(scratch.out, layer.host_linear_norm, scratch.z, seq_len, num_heads,
                                head_v_dim, cfg_.rms_norm_eps);

    scratch.out_bf16.resize(scratch.out.size());
    for (size_t i = 0; i < scratch.out.size(); ++i) scratch.out_bf16[i] = bf16(scratch.out[i]);
    ctx.memcpy_h2d(out_dst.data(), scratch.out_bf16.data(), scratch.out_bf16.size() * sizeof(bf16));

    if (cache.linear_state.valid() && !cache.host_linear_state.empty()) {
        ctx.memcpy_h2d(cache.linear_state.data(), cache.host_linear_state.data(),
                       cache.host_linear_state.size() * sizeof(float));
    }
    if (cache.linear_conv_state.valid() && !cache.host_linear_conv_state.empty()) {
        ctx.memcpy_h2d(cache.linear_conv_state.data(), cache.host_linear_conv_state.data(),
                       cache.host_linear_conv_state.size() * sizeof(float));
    }
    cache.device_state_dirty = false;
}

struct Qwen35HybridBackend::ProjectionPolicy {
    Qwen35HybridBackend& model;
    ProjectionScratch& scratch;

    template <aila::models::HybridProjectionSlot Slot>
    void Forward(Context& ctx, Layer& layer, Tensor& input, Tensor& output, int count) const {
        using SlotKind = aila::models::HybridProjectionSlot;
        if (!model.is_nf4_) {
            if constexpr (Slot == SlotKind::FfnDown) {
                if (model.use_decode_ffn_custom_path(count)) {
                    model.run_decode_ffn_down_custom(ctx, layer, input, output);
                    return;
                }
            }
            Tensor* jmWeight = nullptr;
            int inputWidth = 0, outputWidth = 0;
            if constexpr (Slot == SlotKind::LinearAll) {
                jmWeight = layer.linear_all_weight_jm;
                inputWidth = model.hidden_size_;
                outputWidth = model.linear_all_dim_;
            } else if constexpr (Slot == SlotKind::LinearOutput) {
                jmWeight = layer.linear_o_weight_jm;
                inputWidth = model.linear_kv_dim_;
                outputWidth = model.hidden_size_;
            } else if constexpr (Slot == SlotKind::FullQkv) {
                jmWeight = layer.qkv_weight_jm;
                inputWidth = model.hidden_size_;
                outputWidth = model.full_fused_qkv_dim_;
            } else if constexpr (Slot == SlotKind::FullOutput) {
                jmWeight = layer.o_weight_jm;
                inputWidth = model.full_q_dim_;
                outputWidth = model.hidden_size_;
            }
            if (jmWeight && model.use_decode_jm_custom_path(count)) {
                model.run_decode_jm_matvec_custom(ctx, input, *jmWeight, inputWidth, outputWidth, output);
                return;
            }
        }
#ifdef AUREX_HAS_NF4_VERIFY_CONTRACTION
        if constexpr (Slot == SlotKind::FfnDown) {
            if (count > 1 && model.dflash2_capture_.linear_inputs_dev) {
                auto* bnb = layer.down_proj.AsNf4();
                if (bnb && bnb->has_bf16_absmax() && bnb->is_standard_nf4_qmap() &&
                    bnb->blocksize() == 64 && !bnb->has_lora()) {
                    const int k = bnb->in_features(), n = bnb->out_features();
                    if (aurex::try_nf4_verify_contraction(ctx.aurex(),
                        aurex::TensorView::make_2d(const_cast<void*>(bnb->packed_weight_tensor()->data()), n, k/2, aurex::DType::U8),
                        aurex::TensorView::make_2d(const_cast<void*>(bnb->active_absmax_data()), n, k/64, aurex::DType::BF16),
                        aurex::TensorView::make_2d(input.data(), count, k, aurex::DType::BF16),
                        aurex::TensorView::make_2d(output.data(), count, n, aurex::DType::BF16))) return;
                }
            }
        }
#endif
        aila::models::ProjectionFor<Slot>(layer).Forward(ctx, scratch, input, output, count);
    }

    template <aila::models::HybridProjectionSlot Slot>
    void ForwardDecodeRows(Context& ctx, Layer& layer, Tensor& input, Tensor& output, int count) const {
        using SlotKind = aila::models::HybridProjectionSlot;
        if (!model.is_nf4_ && model.use_decode_jm_custom_path(1)) {
            if (count == 1) {
                Forward<Slot>(ctx, layer, input, output, 1);
                return;
            }
            int inputWidth = model.hidden_size_, outputWidth = model.hidden_size_;
            Tensor* jmWeight = nullptr;
            if constexpr (Slot == SlotKind::LinearAll) {
                jmWeight = layer.linear_all_weight_jm;
                outputWidth = model.linear_all_dim_;
            } else if constexpr (Slot == SlotKind::LinearOutput) {
                jmWeight = layer.linear_o_weight_jm;
                inputWidth = model.linear_kv_dim_;
            } else if constexpr (Slot == SlotKind::FullQkv) {
                jmWeight = layer.qkv_weight_jm;
                outputWidth = model.full_fused_qkv_dim_;
            } else if constexpr (Slot == SlotKind::FullOutput) {
                jmWeight = layer.o_weight_jm;
                inputWidth = model.full_q_dim_;
            } else {
                static_assert(Slot == SlotKind::FfnDown, "Unsupported batched decode projection slot");
                jmWeight = layer.down_weight_jm;
                inputWidth = model.ff_dim_;
            }
            if (jmWeight) {
                model.run_decode_jm_matvec_rows(ctx, input, *jmWeight, inputWidth, outputWidth, output, count);
                return;
            }
        }
        aila::models::ProjectionFor<Slot>(layer).ForwardDecodeRows(ctx, scratch, input, output, count);
    }

    bool TryFusedGateUp(Context& ctx, Layer& layer, Tensor& input, Tensor& output, int width) const {
        if (model.use_decode_ffn_custom_path(1)) {
            model.run_decode_ffn_gate_up_swiglu_custom(ctx, layer, input, output);
            return true;
        }
        if (layer.gate_up_proj.IsNf4()) {
            const Bnb4BitLinear* nf4 = layer.gate_up_proj.AsNf4();
            if (nf4 && nf4->is_standard_nf4_qmap() && nf4->blocksize() == 64 &&
                width >= 4096 && (layer.gate_up_proj.InFeatures() & 511) == 0) {
                return false;
            }
        }
        return layer.gate_up_proj.TryForwardSwiGLU(ctx, input, output, width, 1);
    }

    bool TryFusedGateUpRows(Context& ctx, Layer& layer, Tensor& input, Tensor& output, int rows) const {
        if (rows < 2 || model.ff_dim_ <= 0) return false;
        if (model.use_decode_ffn_custom_path(1) && layer.gate_up_weight_jm) {
            model.run_decode_ffn_gate_up_swiglu_rows(ctx, layer, input, output, rows);
            return true;
        }
        return layer.gate_up_proj.TryForwardSwiGLU(ctx, input, output, model.ff_dim_, rows);
    }

    bool TryFusedGateUpPrefill(Context& ctx, Layer& layer, Buffers& buf, int seq_len) const {
        // Match TryFusedGateUp's standard NF4 rounding point: gate and up
        // must round to BF16 before SiLU even when the verifier has <=4 rows.
        const auto* nf4 = layer.gate_up_proj.AsNf4();
        if (model.dflash2_capture_.linear_inputs_dev && nf4 && nf4->is_standard_nf4_qmap() &&
            nf4->blocksize() == 64 && model.ff_dim_ >= 4096 && (nf4->in_features() & 511) == 0) {
            layer.gate_up_proj.Forward(ctx, scratch, buf.normed, buf.gate_up, seq_len);
            aurex::fused_gate_up_swiglu_bf16(ctx.aurex(),
                aurex::TensorView::make_2d(buf.gate_up.data(), seq_len, 2 * model.ff_dim_, aurex::DType::BF16),
                aurex::TensorView::make_2d(buf.gate.data(), seq_len, model.ff_dim_, aurex::DType::BF16));
            return true;
        }
        return layer.gate_up_proj.TryForwardSwiGLU(ctx, buf.normed, buf.gate, model.ff_dim_, seq_len);
    }
};

void Qwen35HybridBackend::ExecuteLayer(
    const LayerPlan& plan, const LayerExecution& execution) {
    aila::models::HybridLayerExecutor::Execute(
        *this, plan, execution, ProjectionPolicy{*this, execution.projection.scratch});
}

bool Qwen35HybridBackend::SupportsDecodeBatch() const noexcept {
    if (is_pipeline_stage()) return false;
    return aila::models::HybridDecodeBatchExecutor::Supported(*this);
}

struct Qwen35HybridBackend::BatchDecodeGraph {
    struct alignas(64) HostBlock {
        aurex::GraphControl ctrl[4]{};
        alignas(64) int32_t conv_heads[4]{};
        alignas(64) aurex::ArgmaxMarginResult argmax_out[4]{};
    };

    int rows = 0;
    uint64_t lru_tick = 0;
    const void* logits_ptr = nullptr;
    std::array<uint64_t, 4> session_ids{};
    std::array<const void*, 4> k_ptr0{};
    std::array<const void*, 4> lin_ptr0{};
    std::shared_ptr<aurex::Context> aurex_ctx;
    std::shared_ptr<aila::aurex_bridge::DecodeGraphWorkspace> workspace;
    std::unique_ptr<aurex::ExecutableGraph> graph;
#if defined(AILA_HAS_LEVEL_ZERO)
    ze_command_list_handle_t ctrl_cl = nullptr;
#endif
    aurex::GraphControl* d_ctrl = nullptr;
    int32_t* d_conv_heads = nullptr;
    bf16* d_hidden = nullptr;
    HostBlock* host_block = nullptr;
    bf16* host_hidden = nullptr;

    ~BatchDecodeGraph() noexcept {
        if (aurex_ctx) {
            try { aurex_ctx->sync_compute(); } catch (...) {}
        }
#if defined(AILA_HAS_LEVEL_ZERO)
        if (ctrl_cl) {
            (void)zeCommandListDestroy(ctrl_cl);
            ctrl_cl = nullptr;
        }
#endif
        graph.reset();
        workspace.reset();
        aurex_ctx.reset();
    }
};

bool Qwen35HybridBackend::ConsumeLastBatchGraphArgmax(int expectedRows, int32_t* outTokens) {
    if (lastBatchGraphArgmaxRows_ == expectedRows && expectedRows >= 1 && expectedRows <= 4) {
        for (int r = 0; r < expectedRows; ++r) {
            if (outTokens) outTokens[r] = lastBatchGraphArgmax_[static_cast<size_t>(r)];
        }
        lastBatchGraphArgmaxRows_ = 0;
        return true;
    }
    return false;
}

bool Qwen35HybridBackend::TryForwardBatchDecodeGraph(
    Context& ctx, const std::vector<Session*>& sessions,
    const int* tokenIdsDevice, const int* hostTokenIds) {
#if !defined(AILA_HAS_LEVEL_ZERO)
    (void)ctx; (void)sessions; (void)tokenIdsDevice; (void)hostTokenIds;
    return false;
#else
    const int count = static_cast<int>(sessions.size());
    if (count < 2 || count > 4) return false;
    static const bool s_q35_batch_graph = aila::env::read_flag("AILA_Q35_BATCH_DECODE_GRAPH", true);
    if (!s_q35_batch_graph || kv_offload_enabled_ || !embed_host_.valid() || !decoderPlan_) return false;
    if (linear_head_dim_ != 128 || cfg_.linear_value_head_dim != 128 || linear_conv_kernel_dim_ != 4) return false;

    for (int r = 0; r < count; ++r) {
        const auto* s = sessions[static_cast<size_t>(r)];
        if (!s || !CanUseDecodeGraph(*s)) return false;
        if (s->embeddingOverrideHiddenSize_ == hidden_size_ && !s->embeddingOverridePositions_.empty()) {
            for (int pos : s->embeddingOverridePositions_) {
                if (pos == s->currentLength_) return false;
            }
        }
        if (s->currentLength_ >= s->Capacity()) return false;
    }

    auto aurex_ctx = ctx.aurex_shared();
    if (!aurex_ctx || !aurex_ctx->ze_compute_queue() || !aurex_ctx->ze_context() || !aurex_ctx->ze_device()) {
        return false;
    }

    if (!batchLogits_.valid()) {
        batchLogits_ = Tensor::allocate(ctx, {4, static_cast<int64_t>(cfg_.vocab_size)});
    }

    int first_lin_cache = -1;
    int first_full_cache = -1;
    for (const auto& plan : decoderPlan_->layers) {
        if (plan.kind == LayerKind::DeltaNet && first_lin_cache < 0) first_lin_cache = plan.cacheIndex;
        if (plan.kind == LayerKind::FullAttention && first_full_cache < 0) first_full_cache = plan.cacheIndex;
    }

    size_t matched_idx = kMaxBatchDecodeGraphs;
    size_t evict_idx = 0;
    uint64_t oldest_tick = UINT64_MAX;
    for (size_t i = 0; i < kMaxBatchDecodeGraphs; ++i) {
        const auto& g = batchDecodeGraphs_[i];
        if (!g) {
            if (oldest_tick != 0) {
                oldest_tick = 0;
                evict_idx = i;
            }
            continue;
        }
        if (g->lru_tick < oldest_tick) {
            oldest_tick = g->lru_tick;
            evict_idx = i;
        }
        if (g->rows != count || g->aurex_ctx.get() != aurex_ctx.get() ||
            g->logits_ptr != batchLogits_.data() || !g->graph || !g->ctrl_cl) {
            continue;
        }
        bool match = true;
        for (int r = 0; r < count; ++r) {
            const auto& s = *sessions[static_cast<size_t>(r)];
            if (g->session_ids[static_cast<size_t>(r)] != s.session_instance_id()) {
                match = false;
                break;
            }
            if (first_lin_cache >= 0 &&
                g->lin_ptr0[static_cast<size_t>(r)] != s.layerCaches_[static_cast<size_t>(first_lin_cache)].linear_state.data()) {
                match = false;
                break;
            }
            if (first_full_cache >= 0 &&
                g->k_ptr0[static_cast<size_t>(r)] != s.layerCaches_[static_cast<size_t>(first_full_cache)].k.data()) {
                match = false;
                break;
            }
        }
        if (match) {
            matched_idx = i;
            break;
        }
    }

    if (matched_idx == kMaxBatchDecodeGraphs) {
        try {
            batchDecodeGraphs_[evict_idx].reset();
            auto bg = std::make_unique<BatchDecodeGraph>();
            bg->rows = count;
            bg->aurex_ctx = aurex_ctx;
            bg->logits_ptr = batchLogits_.data();
            for (int r = 0; r < count; ++r) {
                const auto& s = *sessions[static_cast<size_t>(r)];
                bg->session_ids[static_cast<size_t>(r)] = s.session_instance_id();
                if (first_lin_cache >= 0) {
                    bg->lin_ptr0[static_cast<size_t>(r)] = s.layerCaches_[static_cast<size_t>(first_lin_cache)].linear_state.data();
                }
                if (first_full_cache >= 0) {
                    bg->k_ptr0[static_cast<size_t>(r)] = s.layerCaches_[static_cast<size_t>(first_full_cache)].k.data();
                }
            }

            const int H = hidden_size_;
            const size_t max_dim = static_cast<size_t>(std::max({
                H, linear_all_dim_, full_fused_qkv_dim_, full_q_dim_, 2 * ff_dim_}));
            const size_t est_bytes = std::max<size_t>(
                size_t(8) << 20,
                static_cast<size_t>(count) * max_dim * sizeof(bf16) * 24u + (size_t(2) << 20));
            const size_t header_bytes = (sizeof(BatchDecodeGraph::HostBlock) + 63u) & ~size_t(63u);
            const size_t hidden_bytes = static_cast<size_t>(count) * static_cast<size_t>(H) * sizeof(bf16);
            const size_t host_bytes = header_bytes + hidden_bytes;

            std::shared_ptr<aila::aurex_bridge::DecodeGraphWorkspace> ws_slot;
            auto ws = aila::aurex_bridge::DecodeGraphWorkspace::Acquire(
                ctx, ws_slot, aurex_ctx, est_bytes, host_bytes);
            auto* arena = ws->arena.get();

            auto* d_ctrl = static_cast<aurex::GraphControl*>(
                arena->allocate(static_cast<size_t>(count) * sizeof(aurex::GraphControl), 64));
            auto* d_conv_heads = static_cast<int32_t*>(
                arena->allocate(static_cast<size_t>(count) * sizeof(int32_t), 64));
            auto* d_hidden = static_cast<bf16*>(arena->allocate(hidden_bytes, 64));
            auto* d_argmax_scratch = static_cast<int32_t*>(
                arena->allocate(static_cast<size_t>(count) * 320u * sizeof(int32_t), 64));
            auto* d_argmax_out = static_cast<aurex::ArgmaxMarginResult*>(
                arena->allocate(static_cast<size_t>(count) * sizeof(aurex::ArgmaxMarginResult), 64));

            auto* host_block = ws->host_block->as<BatchDecodeGraph::HostBlock>();
            new (host_block) BatchDecodeGraph::HostBlock{};
            auto* host_hidden = reinterpret_cast<bf16*>(
                reinterpret_cast<uint8_t*>(host_block) + header_bytes);

            aurex::GraphBuilder gb(*aurex_ctx, *arena);
            const bool use_jm = use_decode_jm_custom_path(1);
            int full_rotary_dim = std::max(2, (int)std::floor(full_head_dim_ * cfg_.rope.partial_rotary_factor));
            full_rotary_dim = std::min(full_head_dim_, full_rotary_dim);
            if (full_rotary_dim & 1) --full_rotary_dim;
            if (full_rotary_dim <= 0) full_rotary_dim = std::min(2, full_head_dim_);

            auto bf16_gemv_weight_ptr = [&](const Projection& proj, const Tensor* jm_weight) -> void* {
                if (use_jm && jm_weight && jm_weight->valid()) {
                    return const_cast<void*>(jm_weight->data());
                }
                const Linear* lin = proj.AsBf16();
                if (lin->gemv_weight().valid()) {
                    return const_cast<void*>(lin->gemv_weight().data());
                }
                return const_cast<void*>(lin->weight()->data());
            };

            auto record_proj = [&](const Projection& proj, const Tensor* jm_weight, aurex::TensorId x) -> aurex::TensorId {
                if (proj.IsBf16()) {
                    auto tW = gb.bind_external(aurex::TensorView::make_2d(
                        bf16_gemv_weight_ptr(proj, jm_weight),
                        proj.OutFeatures(), proj.InFeatures(), aurex::DType::BF16, aurex::BLayout::ColMajorNT));
                    return gb.gemv_bf16(tW, x);
                }
                const Bnb4BitLinear* nf4 = proj.AsNf4();
                const int bs = nf4->blocksize();
                auto tWp = gb.bind_external(aurex::TensorView::make_2d(
                    const_cast<void*>(nf4->packed_weight_tensor()->data()),
                    proj.OutFeatures(), proj.InFeatures() / 2, aurex::DType::U8));
                auto tAbs = gb.bind_external(aurex::TensorView::make_2d(
                    const_cast<void*>(nf4->active_absmax_data()),
                    proj.OutFeatures(), proj.InFeatures() / bs,
                    nf4->has_bf16_absmax() ? aurex::DType::BF16 : aurex::DType::F32));
                aurex::TensorId tQmap{};
                if (!nf4->is_standard_nf4_qmap()) {
                    tQmap = gb.bind_external(aurex::TensorView::make_1d(
                        const_cast<void*>(nf4->quant_map_tensor()->data()), 16, aurex::DType::F32));
                }
                return gb.gemv_nf4_bf16(tWp, tAbs, x, bs, tQmap);
            };

            auto tInitNorm = gb.bind_external(
                aurex::TensorView::make_1d(decoderPlan_->initialNormWeight->data(), H, aurex::DType::BF16));
            auto tHidden = gb.bind_external(
                aurex::TensorView::make_2d(d_hidden, count, H, aurex::DType::BF16));
            auto tNormed = gb.rmsnorm_bf16(tHidden, tInitNorm, cfg_.rms_norm_eps);

            const float gdn_scale = 1.0f / std::sqrt(static_cast<float>(linear_head_dim_));
            const float sdpa_scale = 1.0f / std::sqrt(static_cast<float>(full_head_dim_));
            aurex::Context* actx_raw = aurex_ctx.get();

            for (const auto& plan : decoderPlan_->layers) {
                auto& layer = *plan.layer;
                auto tPostAttnNorm = gb.bind_external(aurex::TensorView::make_1d(
                    layer.post_attn_ln_weight->data(), H, aurex::DType::BF16));
                auto tPostMlpNorm = gb.bind_external(aurex::TensorView::make_1d(
                    plan.postMlpNormWeight->data(), H, aurex::DType::BF16));

                aurex::TensorId tMixerOut;
                if (plan.kind == LayerKind::DeltaNet) {
                    auto tLinAll = record_proj(layer.linear_all_proj, layer.linear_all_weight_jm, tNormed);
                    auto tLinOut = gb.alloc_virtual_2d(count, linear_kv_dim_, aurex::DType::BF16);

                    std::array<float*, 4> r_state{};
                    std::array<float*, 4> r_conv{};
                    for (int r = 0; r < count; ++r) {
                        auto& rc = sessions[static_cast<size_t>(r)]->layerCaches_[static_cast<size_t>(plan.cacheIndex)];
                        r_state[static_cast<size_t>(r)] = rc.linear_state.data_as<float>();
                        r_conv[static_cast<size_t>(r)] = rc.linear_conv_state.data_as<float>();
                    }
                    const bf16* conv_w_ptr = layer.linear_conv1d_weight->data_as<bf16>();
                    const float* norm_w_ptr = layer.linear_norm_weight->data_as<float>();
                    const float* a_log_ptr = layer.linear_A_log->data_as<float>();
                    const bf16* dt_bias_ptr = layer.linear_dt_bias->data_as<bf16>();
                    const int l_all_dim = linear_all_dim_;
                    const int l_kv_dim = linear_kv_dim_;
                    const int l_qh = linear_q_heads_;
                    const int l_vh = linear_kv_heads_;
                    const float eps = cfg_.rms_norm_eps;

                    gb.custom_l0_node(
                        {tLinAll}, {tLinOut},
                        [actx_raw, count, l_all_dim, l_kv_dim, l_qh, l_vh, eps, gdn_scale,
                         conv_w_ptr, norm_w_ptr, a_log_ptr, dt_bias_ptr, r_state, r_conv, d_conv_heads](
                            ze_command_list_handle_t cl,
                            const std::vector<void*>& ins,
                            const std::vector<void*>& outs) {
                            const auto* lin_all_base = static_cast<const bf16*>(ins[0]);
                            auto* lin_out_base = static_cast<bf16*>(outs[0]);
                            for (int r = 0; r < count; ++r) {
                                aurex::detail::append_gdn_decode_esimd_bf16_l0(
                                    *actx_raw, cl,
                                    lin_all_base + static_cast<size_t>(r) * l_all_dim,
                                    conv_w_ptr, norm_w_ptr, a_log_ptr, dt_bias_ptr,
                                    r_state[static_cast<size_t>(r)],
                                    r_conv[static_cast<size_t>(r)],
                                    lin_out_base + static_cast<size_t>(r) * l_kv_dim,
                                    0, &d_conv_heads[r],
                                    l_qh, l_vh, eps, gdn_scale,
                                    /*sigmoid_gate=*/false, /*commit_history=*/false);
                            }
                            if (zeCommandListAppendBarrier(cl, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) {
                                throw std::runtime_error("Q35 BatchDecodeGraph: GDN barrier failed");
                            }
                            for (int r = 0; r < count; ++r) {
                                aurex::detail::append_gdn_commit_conv_history_esimd_l0(
                                    *actx_raw, cl,
                                    lin_all_base + static_cast<size_t>(r) * l_all_dim,
                                    r_conv[static_cast<size_t>(r)],
                                    0, &d_conv_heads[r],
                                    l_qh, l_vh, /*steps=*/1);
                            }
                        },
                        "q35_batch_gdn");
                    tMixerOut = record_proj(layer.linear_o_proj, layer.linear_o_weight_jm, tLinOut);
                } else {
                    auto tFullQkv = record_proj(layer.qkv_proj, layer.qkv_weight_jm, tNormed);
                    auto tQ = gb.alloc_virtual_2d(count, full_q_dim_, aurex::DType::BF16);
                    auto tGate = gb.alloc_virtual_2d(count, full_q_dim_, aurex::DType::BF16);
                    auto tAttn = gb.alloc_virtual_2d(count, full_q_dim_, aurex::DType::BF16);

                    std::array<void*, 4> r_k{}, r_v{};
                    std::array<int, 4> r_cap{};
                    for (int r = 0; r < count; ++r) {
                        auto& s = *sessions[static_cast<size_t>(r)];
                        auto& rc = s.layerCaches_[static_cast<size_t>(plan.cacheIndex)];
                        r_k[static_cast<size_t>(r)] = rc.k.data();
                        r_v[static_cast<size_t>(r)] = rc.v.data();
                        r_cap[static_cast<size_t>(r)] = s.Capacity();
                    }
                    const auto q_norm_v = aurex::TensorView::make_1d(
                        layer.q_norm_weight->data(), full_head_dim_, aurex::DType::BF16);
                    const auto k_norm_v = aurex::TensorView::make_1d(
                        layer.k_norm_weight->data(), full_head_dim_, aurex::DType::BF16);
                    const int fqkv_dim = full_fused_qkv_dim_;
                    const int fq_dim = full_q_dim_;
                    const int fq_heads = full_q_heads_;
                    const int fkv_heads = full_kv_heads_;
                    const int fhead_dim = full_head_dim_;
                    const float rope_theta = cfg_.rope.rope_theta;
                    const float eps = cfg_.rms_norm_eps;

                    gb.custom_l0_node(
                        {tFullQkv}, {tQ, tGate, tAttn},
                        [actx_raw, count, fqkv_dim, fq_dim, fq_heads, fkv_heads, fhead_dim,
                         full_rotary_dim, rope_theta, eps, sdpa_scale,
                         q_norm_v, k_norm_v, r_k, r_v, r_cap, d_ctrl](
                            ze_command_list_handle_t cl,
                            const std::vector<void*>& ins,
                            const std::vector<void*>& outs) {
                            const auto* fqkv_base = static_cast<const bf16*>(ins[0]);
                            auto* q_base = static_cast<bf16*>(outs[0]);
                            auto* gate_base = static_cast<bf16*>(outs[1]);
                            auto* attn_base = static_cast<bf16*>(outs[2]);
                            for (int r = 0; r < count; ++r) {
                                const auto fqkv_v = aurex::TensorView::make_2d(
                                    const_cast<bf16*>(fqkv_base + static_cast<size_t>(r) * fqkv_dim),
                                    1, fqkv_dim, aurex::DType::BF16);
                                const auto kc_v = aurex::TensorView::make_3d(
                                    r_k[static_cast<size_t>(r)], fkv_heads, r_cap[static_cast<size_t>(r)],
                                    fhead_dim, aurex::DType::BF16);
                                const auto vc_v = aurex::TensorView::make_3d(
                                    r_v[static_cast<size_t>(r)], fkv_heads, r_cap[static_cast<size_t>(r)],
                                    fhead_dim, aurex::DType::BF16);
                                const auto q_v = aurex::TensorView::make_2d(
                                    q_base + static_cast<size_t>(r) * fq_dim, 1, fq_dim, aurex::DType::BF16);
                                const auto g_v = aurex::TensorView::make_2d(
                                    gate_base + static_cast<size_t>(r) * fq_dim, 1, fq_dim, aurex::DType::BF16);
                                aurex::detail::append_decode_prepare_qgkv_partial_bf16_ctrl_l0(
                                    *actx_raw, cl, fqkv_v, q_norm_v, k_norm_v, kc_v, vc_v, q_v, g_v,
                                    &d_ctrl[r], fq_heads, fkv_heads, fhead_dim, full_rotary_dim, rope_theta, eps);
                            }
                            if (zeCommandListAppendBarrier(cl, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) {
                                throw std::runtime_error("Q35 BatchDecodeGraph: QGKV barrier failed");
                            }
                            for (int r = 0; r < count; ++r) {
                                const auto kc_v = aurex::TensorView::make_3d(
                                    r_k[static_cast<size_t>(r)], fkv_heads, r_cap[static_cast<size_t>(r)],
                                    fhead_dim, aurex::DType::BF16);
                                const auto vc_v = aurex::TensorView::make_3d(
                                    r_v[static_cast<size_t>(r)], fkv_heads, r_cap[static_cast<size_t>(r)],
                                    fhead_dim, aurex::DType::BF16);
                                const auto q_v = aurex::TensorView::make_2d(
                                    q_base + static_cast<size_t>(r) * fq_dim, 1, fq_dim, aurex::DType::BF16);
                                const auto a_v = aurex::TensorView::make_2d(
                                    attn_base + static_cast<size_t>(r) * fq_dim, 1, fq_dim, aurex::DType::BF16);
                                aurex::detail::append_sdpa_decode_bf16_ctrl_l0(
                                    *actx_raw, cl, q_v, kc_v, vc_v, a_v,
                                    &d_ctrl[r], fq_heads, fkv_heads, r_cap[static_cast<size_t>(r)], sdpa_scale);
                            }
                        },
                        "q35_batch_full_attn");
                    auto tGated = gb.sigmoid_mul_bf16(tAttn, tGate, tAttn);
                    tMixerOut = record_proj(layer.o_proj, layer.o_weight_jm, tGated);
                }

                tNormed = gb.fused_add_rmsnorm_bf16(
                    tHidden, tMixerOut, tPostAttnNorm, cfg_.rms_norm_eps, tHidden);

                aurex::TensorId tAct;
                if (layer.gate_up_proj.IsNf4()) {
                    const Bnb4BitLinear* nf4 = layer.gate_up_proj.AsNf4();
                    const int bs = nf4->blocksize();
                    auto tWp = gb.bind_external(aurex::TensorView::make_2d(
                        const_cast<void*>(nf4->packed_weight_tensor()->data()),
                        layer.gate_up_proj.OutFeatures(), layer.gate_up_proj.InFeatures() / 2,
                        aurex::DType::U8));
                    auto tAbs = gb.bind_external(aurex::TensorView::make_2d(
                        const_cast<void*>(nf4->active_absmax_data()),
                        layer.gate_up_proj.OutFeatures(), layer.gate_up_proj.InFeatures() / bs,
                        nf4->has_bf16_absmax() ? aurex::DType::BF16 : aurex::DType::F32));
                    aurex::TensorId tQmap{};
                    if (!nf4->is_standard_nf4_qmap()) {
                        tQmap = gb.bind_external(aurex::TensorView::make_1d(
                            const_cast<void*>(nf4->quant_map_tensor()->data()), 16, aurex::DType::F32));
                    }
                    tAct = gb.gemv_nf4_gate_up_swiglu_bf16(tWp, tAbs, tNormed, bs, tQmap);
                } else {
                    auto tGu = record_proj(layer.gate_up_proj, layer.gate_up_weight_jm, tNormed);
                    tAct = gb.fused_gate_up_swiglu_bf16(tGu);
                }
                auto tMlpOut = record_proj(layer.down_proj, layer.down_weight_jm, tAct);
                tNormed = gb.fused_add_rmsnorm_bf16(
                    tHidden, tMlpOut, tPostMlpNorm, cfg_.rms_norm_eps, tHidden);
            }

            auto tLogits = gb.bind_external(aurex::TensorView::make_2d(
                batchLogits_.data(), count, cfg_.vocab_size, aurex::DType::BF16));
            if (lm_head_q8_enabled_) {
                auto tLmQ8 = gb.bind_external(aurex::TensorView::make_2d(
                    lm_head_q8_weight_.data(), cfg_.vocab_size, H, aurex::DType::I8));
                auto tLmScales = gb.bind_external(aurex::TensorView::make_2d(
                    lm_head_q8_scale_.data(), cfg_.vocab_size, H / 64, aurex::DType::F32));
                gb.gemv_w8a16_bf16(tLmQ8, tLmScales, tNormed, 64, {}, {}, tLogits);
            } else {
                void* lm_w_ptr = lm_head_.gemv_weight().valid()
                    ? const_cast<void*>(lm_head_.gemv_weight().data())
                    : const_cast<void*>(lm_head_.weight()->data());
                auto tLmW = gb.bind_external(aurex::TensorView::make_2d(
                    lm_w_ptr, cfg_.vocab_size, H, aurex::DType::BF16, aurex::BLayout::ColMajorNT));
                gb.gemv_bf16(tLmW, tNormed, tLogits);
            }

            const int vocab_sz = cfg_.vocab_size;
            auto* h_argmax_out = host_block->argmax_out;
            gb.custom_l0_node(
                {tLogits}, {},
                [actx_raw, count, vocab_sz, d_argmax_scratch, d_argmax_out, h_argmax_out](
                    ze_command_list_handle_t cl,
                    const std::vector<void*>& ins,
                    const std::vector<void*>&) {
                    aurex::detail::append_argmax_margin_rows_bf16_l0(
                        *actx_raw, cl,
                        static_cast<const bf16*>(ins[0]),
                        d_argmax_scratch, d_argmax_out, h_argmax_out,
                        count, vocab_sz);
                },
                "q35_batch_argmax");

            auto exec = gb.compile(/*enable_fusion=*/true, /*enable_tier3_jit=*/false);

            ze_command_list_desc_t cl_desc{
                ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr, aurex_ctx->compute_ordinal(), 0};
            if (zeCommandListCreate(aurex_ctx->ze_context(), aurex_ctx->ze_device(),
                                    &cl_desc, &bg->ctrl_cl) != ZE_RESULT_SUCCESS) {
                throw std::runtime_error("Q35 BatchDecodeGraph: zeCommandListCreate(ctrl) failed");
            }
            if (zeCommandListAppendMemoryCopy(bg->ctrl_cl, d_ctrl, host_block->ctrl,
                                              static_cast<size_t>(count) * sizeof(aurex::GraphControl),
                                              nullptr, 0, nullptr) != ZE_RESULT_SUCCESS ||
                zeCommandListAppendMemoryCopy(bg->ctrl_cl, d_conv_heads, host_block->conv_heads,
                                              static_cast<size_t>(count) * sizeof(int32_t),
                                              nullptr, 0, nullptr) != ZE_RESULT_SUCCESS ||
                zeCommandListAppendMemoryCopy(bg->ctrl_cl, d_hidden, host_hidden,
                                              hidden_bytes, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS ||
                zeCommandListAppendBarrier(bg->ctrl_cl, nullptr, 0, nullptr) != ZE_RESULT_SUCCESS ||
                zeCommandListClose(bg->ctrl_cl) != ZE_RESULT_SUCCESS) {
                throw std::runtime_error("Q35 BatchDecodeGraph: ctrl_cl record failed");
            }

            const auto& st = exec.stats();
            AILA_LOG_INFO("[Qwen3.5] Compiled cross-session L0 decode batch graph rows=%d (%s%s): ops=%zu kernels=%zu arena=%.1fKB compile=%.2fms",
                          count, is_nf4_ ? "nf4" : "bf16", lm_head_q8_enabled_ ? "+q8head" : "",
                          st.recorded_ops, st.lowered_kernels,
                          st.arena_bytes_used / 1024.0, st.compile_us / 1000.0);

            bg->workspace = std::move(ws);
            bg->graph = std::make_unique<aurex::ExecutableGraph>(std::move(exec));
            bg->d_ctrl = d_ctrl;
            bg->d_conv_heads = d_conv_heads;
            bg->d_hidden = d_hidden;
            bg->host_block = host_block;
            bg->host_hidden = host_hidden;
            bg->lru_tick = ++batchDecodeGraphTick_;
            batchDecodeGraphs_[evict_idx] = std::move(bg);
            matched_idx = evict_idx;
        } catch (const std::exception& e) {
            AILA_LOG_WARN("[Qwen3.5] Cross-session L0 decode batch graph build failed (falling back to SYCL): %s", e.what());
            return false;
        }
    }

    auto& bg = *batchDecodeGraphs_[matched_idx];
    bg.lru_tick = ++batchDecodeGraphTick_;

    std::array<int, 4> tokenIds{};
    bool drained_sycl = false;
    if (hostTokenIds != nullptr) {
        for (int r = 0; r < count; ++r) tokenIds[static_cast<size_t>(r)] = hostTokenIds[r];
    } else {
        ctx.memcpy_d2h(tokenIds.data(), tokenIdsDevice, static_cast<size_t>(count) * sizeof(int));
        drained_sycl = true;
    }

    bool anyNeedsSync = false;
    for (int r = 0; r < count; ++r) {
        if (sessions[static_cast<size_t>(r)]->graphNeedsSyclSync_) anyNeedsSync = true;
    }
    if (anyNeedsSync && !drained_sycl) {
        ctx.synchronize();
    }

    const int64_t vocab_rows = embed_host_.shape[0];
    const size_t row_bytes = static_cast<size_t>(hidden_size_) * sizeof(bf16);
    for (int r = 0; r < count; ++r) {
        const int tid = tokenIds[static_cast<size_t>(r)];
        if (tid < 0 || tid >= vocab_rows) {
            throw std::runtime_error("Qwen35HybridBackend: batch token id outside host embedding table");
        }
        std::memcpy(bg.host_hidden + static_cast<size_t>(r) * hidden_size_,
                    embed_host_.ptr + static_cast<size_t>(tid) * row_bytes, row_bytes);
        auto& s = *sessions[static_cast<size_t>(r)];
        bg.host_block->ctrl[r] = aurex::GraphControl{};
        bg.host_block->ctrl[r].step = s.currentLength_;
        bg.host_block->ctrl[r].seq_len = s.currentLength_ + 1;
        int conv_head = 0;
        if (first_lin_cache >= 0) {
            conv_head = s.layerCaches_[static_cast<size_t>(first_lin_cache)].linear_conv_head;
        }
        bg.host_block->ctrl[r].slots[0] = conv_head;
        bg.host_block->conv_heads[r] = conv_head;
    }

    ze_command_list_handle_t cls[2] = { bg.ctrl_cl, bg.graph->native_command_list() };
    if (zeCommandQueueExecuteCommandLists(bg.aurex_ctx->ze_compute_queue(), 2, cls, nullptr) != ZE_RESULT_SUCCESS) {
        throw std::runtime_error("Qwen35HybridBackend: L0 batch decode execute failed");
    }
    bg.aurex_ctx->sync_compute();

    bool argmax_ok = true;
    for (int r = 0; r < count; ++r) {
        const auto& ar = bg.host_block->argmax_out[r];
        if (ar.nonfinite || ar.index < 0 || ar.index >= cfg_.vocab_size) {
            argmax_ok = false;
            break;
        }
        lastBatchGraphArgmax_[static_cast<size_t>(r)] = ar.index;
    }
    lastBatchGraphArgmaxRows_ = argmax_ok ? count : 0;

    ctx.clear_precomputed_argmax();
    ctx.clear_cached_device_token();
    for (int r = 0; r < count; ++r) {
        auto& s = *sessions[static_cast<size_t>(r)];
        for (const auto& plan : decoderPlan_->layers) {
            if (plan.kind == LayerKind::DeltaNet) {
                auto& cache = s.layerCaches_[static_cast<size_t>(plan.cacheIndex)];
                cache.linear_conv_head = (cache.linear_conv_head + 1) % (linear_conv_kernel_dim_ - 1);
                cache.device_state_dirty = true;
            }
        }
        s.graphNeedsSyclSync_ = false;
        CaptureSnapshot(ctx, s, s.currentLength_ + 1, 1);
        ++s.currentLength_;
    }

    batchLogitsView_ = Tensor::view(ctx, batchLogits_.data(),
                                    {count, static_cast<int64_t>(cfg_.vocab_size)},
                                    batchLogits_.dtype());
    return true;
#endif
}

Tensor& Qwen35HybridBackend::ForwardDecodeBatch(
    Context& ctx, const std::vector<Session*>& sessions,
    const int* tokenIdsDevice, const int* hostTokenIds) {
    lastBatchGraphArgmaxRows_ = 0;
    if (sessions.size() >= 2 && TryForwardBatchDecodeGraph(ctx, sessions, tokenIdsDevice, hostTokenIds)) {
        return batchLogitsView_;
    }
    const bool grouped = linear_kv_heads_ > linear_q_heads_;
    const bool defaultFastpath = supports_default_grouped_linear_delta_fastpath(
        linear_q_heads_, linear_kv_heads_, linear_head_dim_, cfg_.linear_value_head_dim,
        linear_conv_kernel_dim_, std::max(0, linear_conv_kernel_dim_ - 1));
    const bool experimental = policy_.q35_experimental_grouped_linear_gpu;
    const bool forceHost = policy_.q35_force_host_grouped_linear;
    const bool useHost = grouped && (forceHost || (!defaultFastpath && !experimental));
    return aila::models::HybridDecodeBatchExecutor::Execute(
        *this, ctx, sessions, tokenIdsDevice, ProjectionPolicy{*this, linear_scratch_}, useHost);
}

void Qwen35HybridBackend::EnsureStageHiddenCapacity(Context& ctx, int count) {
    ensure_runtime_buffers(ctx, std::max(1, count));
}

void Qwen35HybridBackend::EnsureStagePrefillScores(Context& ctx, int seq_len, int total_len) {
    if (seq_len > 1) {
        ensure_prefill_scores(ctx, seq_len);
        if (total_len > seq_len) {
            ensure_incr_prefill_scores(ctx, seq_len, total_len);
        }
    }
}

Tensor& Qwen35HybridBackend::ForwardFollowerStage(
    Context& ctx, Session& session, int count, bool lastTokenOnly,
    const ForwardOptions& options) {
    return ForwardImpl(ctx, session, nullptr, count, lastTokenOnly, options, /*run_pp_relay=*/false);
}

int Qwen35HybridBackend::DefaultPrefillChunk() const {
    const int single = hidden_size_ >= 4096 ? 256 : 512;
    if (!is_pipeline_head()) return single;
    // Keep both stages busy across several micro-batches, without increasing
    // layer scratch or overriding an explicitly disabled pipeline.
    const int micro = aila::env::read_int_raw("AILA_PP_PREFILL_MICRO_CHUNK", -1);
    return micro < 0 ? 2048 : (micro == 0 ? single : 512);
}

Tensor& Qwen35HybridBackend::ForwardPrefillPipelined(
    Context& ctx, Session& session,
    const int* tokenIdsDevice, int count,
    const ForwardOptions& options, int micro_chunk) {
    if (session.peer_sessions_.size() != pp_peers_.size()) {
        throw std::runtime_error("Qwen3.5 PP: peer session count mismatch");
    }
    const int num_chunks = (count + micro_chunk - 1) / micro_chunk;
    const int base_start_pos = session.currentLength_;
    ensure_runtime_buffers(ctx, micro_chunk);
    EnsureStagePrefillScores(ctx, micro_chunk, base_start_pos + count);
    for (size_t p = 0; p < pp_peers_.size(); ++p) {
        pp_peers_[p].backend->EnsureStageHiddenCapacity(*pp_peers_[p].ctx, micro_chunk);
        pp_peers_[p].backend->EnsureStagePrefillScores(*pp_peers_[p].ctx, micro_chunk, base_start_pos + count);
    }

    pp_transport_->ResetAbort();
    const bool pp_prof = aila::env::read_flag("AILA_PP_PROFILE", false);
    const auto pp_t0 = std::chrono::steady_clock::now();
    auto pp_ms = [&]() -> double {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pp_t0).count();
    };

    auto make_chunk_opts = [&](int chunk_idx, int offset, int chunk_len, bool is_head) {
        ForwardOptions co = options;
        const bool is_final_chunk = (chunk_idx == num_chunks - 1);
        const int tail_after_chunk = count - (offset + chunk_len);
        co.host_token_ids = (is_head && options.host_token_ids) ? (options.host_token_ids + offset) : nullptr;
        co.next_prefill_tokens = (is_head && is_final_chunk) ? options.next_prefill_tokens : nullptr;
        co.next_prefill_count = (is_head && is_final_chunk) ? options.next_prefill_count : 0;
        co.need_logits = is_final_chunk && options.need_logits;
        co.prefill_remaining = (options.prefill_remaining >= 0)
            ? (options.prefill_remaining + tail_after_chunk)
            : (is_final_chunk ? options.prefill_remaining : tail_after_chunk);
        co.defer_decode_trim = is_final_chunk ? options.defer_decode_trim : true;
        co.snapshot_policy = is_final_chunk ? options.snapshot_policy : SnapshotPolicy::None;
        co.checkpoint_after = 0;
        co.capture_snapshot = is_final_chunk
            ? (options.capture_snapshot ||
               (options.snapshot_policy == SnapshotPolicy::ReusablePrefix && count > 1))
            : false;
        return co;
    };

    auto slice_dflash2_capture = [&](const DFlash2CaptureHook& base, int offset, int chunk_len) -> DFlash2CaptureHook {
        DFlash2CaptureHook out{};
        if (!base.aux_hidden_concat_dev || !base.capture_layer_indices || base.capture_layer_indices->empty()) {
            return out;
        }
        const int total_cap_off = std::max(0, base.aux_row_offset);
        const int cap_abs_begin = std::max(offset, total_cap_off);
        const int chunk_end = offset + chunk_len;
        if (cap_abs_begin >= chunk_end) {
            return out;
        }
        const int dst_row_base = cap_abs_begin - total_cap_off;
        if (dst_row_base >= base.aux_max_rows) {
            return out;
        }
        const size_t row_stride = base.capture_layer_indices->size() * static_cast<size_t>(hidden_size_);
        out.capture_layer_indices = base.capture_layer_indices;
        out.aux_hidden_concat_dev = base.aux_hidden_concat_dev + static_cast<size_t>(dst_row_base) * row_stride;
        out.aux_max_rows = base.aux_max_rows - dst_row_base;
        out.aux_row_offset = cap_abs_begin - offset;
        out.linear_inputs_dev = nullptr;
        out.linear_inputs_stride = 0;
        out.linear_layer_offset = base.linear_layer_offset;
        return out;
    };

    const DFlash2CaptureHook head_saved_df2 = dflash2_capture_;
    std::vector<DFlash2CaptureHook> peer_saved_df2(pp_peers_.size());
    for (size_t p = 0; p < pp_peers_.size(); ++p) {
        peer_saved_df2[p] = pp_peers_[p].backend->dflash2_capture_;
    }
    struct RestoreDf2Guard {
        Qwen35HybridBackend* head;
        DFlash2CaptureHook head_cap;
        std::vector<DFlash2CaptureHook>* peer_caps;
        ~RestoreDf2Guard() {
            head->dflash2_capture_ = head_cap;
            for (size_t p = 0; p < head->pp_peers_.size() && p < peer_caps->size(); ++p) {
                head->pp_peers_[p].backend->dflash2_capture_ = (*peer_caps)[p];
            }
        }
    } restore_df2_guard{this, head_saved_df2, &peer_saved_df2};

    for (size_t p = 0; p < pp_peers_.size(); ++p) {
        auto& peer = pp_peers_[p];
        auto* peer_sess = session.peer_sessions_[p].get();
        const DFlash2CaptureHook saved_p_df2 = peer_saved_df2[p];
        peer.worker->Submit([&, p, peer_sess, saved_p_df2]() {
            auto& st = pp_peers_[p];
            try {
                for (int c = 0; c < num_chunks; ++c) {
                    const int offset = c * micro_chunk;
                    const int chunk_len = std::min(micro_chunk, count - offset);
                    const uint32_t slot = static_cast<uint32_t>(c & 1);
                    const size_t h_bytes = StageHiddenBytes(chunk_len);
                    const double tr0 = pp_prof ? pp_ms() : 0.0;
                    const auto meta = pp_transport_->Recv(
                        static_cast<int>(p), slot, *st.ctx,
                        st.backend->StageHiddenData(), h_bytes, nullptr, 0);
                    const double tf0 = pp_prof ? pp_ms() : 0.0;
                    ForwardOptions popts = make_chunk_opts(c, offset, chunk_len, false);
                    st.backend->dflash2_capture_ = slice_dflash2_capture(saved_p_df2, offset, chunk_len);
                    (void)st.backend->ForwardFollowerStage(*st.ctx, *peer_sess, chunk_len, true, popts);
                    if (pp_prof) {
                        st.ctx->synchronize();
                        const double tf1 = pp_ms();
                        AILA_LOG_INFO("[Q35 PP-Prof] Stage%zu chunk=%d/%d len=%d recv=[%.1f->%.1f]ms fwd=[%.1f->%.1f]ms (dur=%.1fms)",
                                      p + 1, c, num_chunks, chunk_len, tr0, tf0, tf0, tf1, tf1 - tf0);
                    }
                    if (p + 1 < pp_peers_.size()) {
                        pp_transport_->Send(
                            static_cast<int>(p + 1), slot, *st.ctx,
                            st.backend->StageHiddenData(), h_bytes, nullptr, 0, meta);
                    }
                }
            } catch (...) {
                pp_transport_->Abort("Qwen35 ForwardPrefillPipelined error");
                throw;
            }
        });
    }

    std::exception_ptr first_error;
    try {
        for (int c = 0; c < num_chunks; ++c) {
            const int offset = c * micro_chunk;
            const int chunk_len = std::min(micro_chunk, count - offset);
            const uint32_t slot = static_cast<uint32_t>(c & 1);
            const size_t h_bytes = StageHiddenBytes(chunk_len);
            const double ts0 = pp_prof ? pp_ms() : 0.0;
            ForwardOptions c0_opts = make_chunk_opts(c, offset, chunk_len, true);
            const int* dev_ids_c = tokenIdsDevice ? (tokenIdsDevice + offset) : nullptr;
            dflash2_capture_ = slice_dflash2_capture(head_saved_df2, offset, chunk_len);
            (void)ForwardImpl(ctx, session, dev_ids_c, chunk_len, true, c0_opts, /*run_pp_relay=*/false);
            const double tsend0 = pp_prof ? pp_ms() : 0.0;

            aila::multigpu::TransferMeta meta{};
            meta.rows = chunk_len;
            meta.start_pos = base_start_pos + offset;
            meta.hidden_bytes = h_bytes;
            meta.sequence_id = static_cast<uint64_t>(base_start_pos + offset);
            pp_transport_->Send(0, slot, ctx, buf_.hidden.data(), h_bytes, nullptr, 0, meta);
            if (pp_prof) {
                const double tsend1 = pp_ms();
                AILA_LOG_INFO("[Q35 PP-Prof] Stage0 chunk=%d/%d len=%d fwd_submit=[%.1f->%.1f]ms send_sync=[%.1f->%.1f]ms (total=%.1fms)",
                              c, num_chunks, chunk_len, ts0, tsend0, tsend0, tsend1, tsend1 - ts0);
            }
        }
    } catch (...) {
        first_error = std::current_exception();
        pp_transport_->Abort("Qwen35 ForwardPrefillPipelined error");
    }

    for (auto& peer : pp_peers_) {
        std::exception_ptr perr = peer.worker->Wait();
        if (!first_error && perr) first_error = perr;
    }
    if (first_error) {
        pp_transport_->ResetAbort();
        std::rethrow_exception(first_error);
    }

    if (options.need_logits) {
        auto& tail = pp_peers_.back();
        if (options.keep_logits_on_tail_stage) {
            lastTokenLogits_ = Tensor::view(
                *tail.ctx, tail.backend->lastTokenLogits_.data(),
                {1, static_cast<int64_t>(cfg_.vocab_size)},
                tail.backend->lastTokenLogits_.dtype());
        } else {
            if (!buf_.logits.valid() || buf_.logits.shape(0) < 1) {
                buf_.logits = Tensor::allocate(ctx, {1, static_cast<int64_t>(cfg_.vocab_size)}, aila::DType::bf16);
            }
            const size_t logit_bytes = static_cast<size_t>(cfg_.vocab_size) * sizeof(bf16);
            pp_transport_->CopyDeviceToDevice(
                *tail.ctx, tail.backend->lastTokenLogits_.data(),
                ctx, buf_.logits.data(), logit_bytes);
            lastTokenLogits_ = Tensor::view(
                ctx, buf_.logits.data(),
                {1, static_cast<int64_t>(cfg_.vocab_size)}, buf_.logits.dtype());
        }
        return lastTokenLogits_;
    }
    return unusedLogits_;
}

Tensor& Qwen35HybridBackend::forward(Context& ctx, const int* token_ids_device, int seq_len) {
    ForwardOptions opts;
    return ForwardImpl(ctx, DefaultSession(ctx), token_ids_device, seq_len, false, opts);
}

Tensor& Qwen35HybridBackend::forward(Context& ctx, const int* token_ids_device, int seq_len,
                                    const ForwardOptions& options) {
    // Generation consumes one next-token distribution; the three-argument
    // legacy ABI intentionally exposes multiple rows on short continuations.
    return Forward(ctx, DefaultSession(ctx), token_ids_device, seq_len, options);
}

Tensor& Qwen35HybridBackend::Forward(
    Context& ctx, Session& session, const int* token_ids_device, int seq_len,
    const int* host_token_ids) {
    ForwardOptions opts;
    opts.host_token_ids = host_token_ids;
    opts.snapshot_policy = SnapshotPolicy::ReusablePrefix;
    opts.capture_snapshot = false;
    return ForwardImpl(ctx, session, token_ids_device, seq_len, true, opts);
}

Tensor& Qwen35HybridBackend::Forward(
    Context& ctx, Session& session, const int* token_ids_device, int seq_len,
    const ForwardOptions& options) {
    return ForwardImpl(ctx, session, token_ids_device, seq_len, true, options);
}

Tensor& Qwen35HybridBackend::ForwardLegacyLogits(
    Context& ctx, Session& session, const int* token_ids_device, int seq_len) {
    ForwardOptions opts;
    opts.snapshot_policy = SnapshotPolicy::ReusablePrefix;
    opts.need_logits = true;
    opts.capture_snapshot = false;
    return ForwardImpl(ctx, session, token_ids_device, seq_len, false, opts);
}

Tensor& Qwen35HybridBackend::ForwardImpl(
    Context& ctx, Session& session, const int* token_ids_device, int seq_len, bool lastTokenOnly,
    const ForwardOptions& options, bool run_pp_relay) {
    const int* host_token_ids = options.host_token_ids;
    const SnapshotPolicy snapshotPolicy = options.snapshot_policy;
    const bool forceSnapshot = options.capture_snapshot;
    ctx.clear_precomputed_argmax();
    ValidateSession(session);
    if (&ctx != context_) {
        throw std::invalid_argument(
            "Qwen35HybridBackend::Forward: context does not match the loaded model");
    }
    if (seq_len <= 0 || (stage_cfg_.is_first_stage() && !token_ids_device)) {
        throw std::invalid_argument(
            "Qwen35HybridBackend::Forward: token IDs must be non-null and count positive");
    }
    const int start_pos = session.currentLength_;
    if (seq_len > session.Capacity() - start_pos) {
        throw std::invalid_argument("Qwen35HybridBackend::Forward: context window exceeded");
    }
    const int cached_len = start_pos + seq_len;

    // PP double-buffered micro-chunk prefill pipelining on the head stage.
    if (run_pp_relay && is_pipeline_head() && lastTokenOnly) {
        int micro_chunk = aila::env::read_int_raw("AILA_PP_PREFILL_MICRO_CHUNK", -1);
        if (micro_chunk < 0) {
            micro_chunk = 512;
        }
        if (micro_chunk > 0 && seq_len > micro_chunk) {
            return ForwardPrefillPipelined(ctx, session, token_ids_device, seq_len, options, micro_chunk);
        }
    }

    // On single-GPU 27B-class models (host-offloaded embed or host KV offload), cap
    // ForwardImpl prefill slices at 256 tokens (unless overridden via AILA_Q35_PREFILL_CHUNK)
    // so runtime + score + GDN scratch stays within 16 GB physical VRAM.
    if (!is_pipeline_stage() && (kv_offload_enabled_ || embed_host_.valid()) && seq_len > 256 &&
        (lastTokenOnly || seq_len > 16)) {
        const int max_slice = std::max(16, aila::env::read_int("AILA_Q35_PREFILL_CHUNK", 256));
        if (seq_len > max_slice) {
            const DFlash2CaptureHook saved_df2 = dflash2_capture_;
            struct Df2RestoreGuard {
                DFlash2CaptureHook& dst;
                DFlash2CaptureHook saved;
                ~Df2RestoreGuard() { dst = saved; }
            } df2_guard{dflash2_capture_, saved_df2};
            Tensor* result = nullptr;
            for (int off = 0; off < seq_len; off += max_slice) {
                const int step = std::min(max_slice, seq_len - off);
                const bool is_last_slice = (off + step == seq_len);
                if (saved_df2.aux_hidden_concat_dev && saved_df2.capture_layer_indices &&
                    !saved_df2.capture_layer_indices->empty()) {
                    const int total_cap_off = std::max(0, saved_df2.aux_row_offset);
                    const int cap_abs_begin = std::max(off, total_cap_off);
                    const int chunk_end = off + step;
                    if (cap_abs_begin >= chunk_end) {
                        dflash2_capture_.aux_hidden_concat_dev = nullptr;
                    } else {
                        const int dst_row_base = cap_abs_begin - total_cap_off;
                        if (dst_row_base >= saved_df2.aux_max_rows) {
                            dflash2_capture_.aux_hidden_concat_dev = nullptr;
                        } else {
                            const size_t row_stride = saved_df2.capture_layer_indices->size() * static_cast<size_t>(hidden_size_);
                            dflash2_capture_.aux_hidden_concat_dev = saved_df2.aux_hidden_concat_dev + static_cast<size_t>(dst_row_base) * row_stride;
                            dflash2_capture_.aux_max_rows = saved_df2.aux_max_rows - dst_row_base;
                            dflash2_capture_.aux_row_offset = cap_abs_begin - off;
                        }
                    }
                }
                ForwardOptions slice_opts = options;
                slice_opts.host_token_ids = host_token_ids ? (host_token_ids + off) : nullptr;
                slice_opts.need_logits = is_last_slice ? options.need_logits : false;
                slice_opts.snapshot_policy = is_last_slice ? snapshotPolicy : SnapshotPolicy::ReusablePrefix;
                slice_opts.capture_snapshot = is_last_slice ? forceSnapshot : false;
                result = &ForwardImpl(ctx, session, token_ids_device + off, step, lastTokenOnly, slice_opts, run_pp_relay);
            }
            return *result;
        }
    }

    // Zero-rebuild native Level Zero single-token decode graph fast path (Aurex).
    if (seq_len == 1 && !dflash2_capture_.aux_hidden_concat_dev && CanUseDecodeGraph(session) && EnsureDecodeGraph(ctx, session)) {
        int conv_head = 0;
        for (const auto& plan : decoderPlan_->layers) {
            if (plan.kind == LayerKind::DeltaNet) {
                conv_head = session.layerCaches_[static_cast<size_t>(plan.cacheIndex)].linear_conv_head;
                break;
            }
        }
        aurex::GraphControl ctrl{};
        ctrl.step = start_pos;
        ctrl.seq_len = cached_len;
        ctrl.slots[0] = conv_head;
#if defined(AILA_HAS_LEVEL_ZERO)
        if (session.graphCtrlCmdList_ != nullptr && session.graphHostBlock_ != nullptr) {
            int token_id = 0;
            bool drained_sycl = false;
            if (host_token_ids != nullptr) {
                token_id = host_token_ids[0];
                ctx.clear_cached_device_token();
            } else if (!ctx.consume_cached_device_token(token_ids_device, &token_id)) {
                ctx.memcpy_d2h(&token_id, token_ids_device, sizeof(int));
                drained_sycl = true;
            }
            if (session.graphNeedsSyclSync_) {
                if (!drained_sycl) {
                    ctx.synchronize();
                }
                if (kv_offload_enabled_) {
                    WaitKvWritebacks();
                }
            }
            if (embed_host_.valid()) {
                const int64_t vocab_rows = embed_host_.shape[0];
                if (token_id < 0 || token_id >= vocab_rows) {
                    throw std::runtime_error("Qwen35HybridBackend: token id " + std::to_string(token_id) +
                                             " outside host embedding table");
                }
                const size_t row_bytes = static_cast<size_t>(hidden_size_) * sizeof(bf16);
                std::memcpy(session.graphHostHidden_,
                            embed_host_.ptr + static_cast<size_t>(token_id) * row_bytes,
                            row_bytes);
            } else {
                if (token_id < 0 || token_id >= cfg_.vocab_size) {
                    throw std::runtime_error("Qwen35HybridBackend: token id " + std::to_string(token_id) +
                                             " outside vocabulary");
                }
                session.graphHostBlock_->token_id = token_id;
            }
            session.graphHostBlock_->ctrl = ctrl;

            ze_command_list_handle_t cls[2] = {
                session.graphCtrlCmdList_,
                session.decodeGraph_->native_command_list()
            };
            if (session.graphUsesKvOffload_) {
                const size_t n_full = full_layer_indices_.size();
                ze_command_list_handle_t copy_cl = session.graphAurexCtx_->ze_copy_imm_list();
                auto ze_ok = [](ze_result_t r, const char* what) {
                    if (r != ZE_RESULT_SUCCESS) {
                        throw std::runtime_error(std::string("Qwen35HybridBackend: L0 kv_offload ") + what + " failed");
                    }
                };
                for (size_t i = 0; i < n_full; ++i) {
                    ze_ok(zeEventHostReset(session.graphKvPrefetchDone_[i]), "reset pref");
                    ze_ok(zeEventHostReset(session.graphKvWritten_[i]), "reset written");
                }
                ze_ok(zeEventHostReset(session.graphKvAllWritebackDone_), "reset all_wb");

                const size_t head_stride =
                    static_cast<size_t>(session.Capacity()) * static_cast<size_t>(full_head_dim_) * sizeof(bf16);
                const size_t pref_bytes =
                    static_cast<size_t>(start_pos) * static_cast<size_t>(full_head_dim_) * sizeof(bf16);
                const size_t wb_off = pref_bytes;
                const size_t wb_bytes = static_cast<size_t>(full_head_dim_) * sizeof(bf16);

                auto enqueue_prefetch = [&](size_t fi) {
                    const int slot = static_cast<int>(fi & 1u);
                    const auto& plan = decoderPlan_->layers[static_cast<size_t>(full_layer_indices_[fi])];
                    const auto& cache = session.layerCaches_[static_cast<size_t>(plan.cacheIndex)];
                    if (pref_bytes > 0) {
                        auto* dst_k = static_cast<uint8_t*>(kv_stage_[slot].k.data());
                        auto* dst_v = static_cast<uint8_t*>(kv_stage_[slot].v.data());
                        const auto* src_k = static_cast<const uint8_t*>(cache.host_k_pinned);
                        const auto* src_v = static_cast<const uint8_t*>(cache.host_v_pinned);
                        for (int h = 0; h < full_kv_heads_; ++h) {
                            const size_t off = static_cast<size_t>(h) * head_stride;
                            ze_ok(zeCommandListAppendMemoryCopy(
                                      copy_cl, dst_k + off, src_k + off, pref_bytes, nullptr, 0, nullptr),
                                  "prefetch K");
                            ze_ok(zeCommandListAppendMemoryCopy(
                                      copy_cl, dst_v + off, src_v + off, pref_bytes, nullptr, 0, nullptr),
                                  "prefetch V");
                        }
                    }
                    ze_ok(zeCommandListAppendBarrier(
                              copy_cl, session.graphKvPrefetchDone_[fi], 0, nullptr),
                          "prefetch signal");
                };

                // Prime both ping-pong KV slots on Main Copy Engine before kicking Compute Engine.
                enqueue_prefetch(0);
                if (n_full > 1) {
                    enqueue_prefetch(1);
                }

                ze_ok(zeCommandQueueExecuteCommandLists(
                          session.graphAurexCtx_->ze_compute_queue(), 2, cls, nullptr),
                      "compute execute");

                // Pipeline writeback of slot (fi&1) + prefetch of layer (fi+2) on Main Copy Engine.
                for (size_t fi = 0; fi < n_full; ++fi) {
                    const int slot = static_cast<int>(fi & 1u);
                    const auto& plan = decoderPlan_->layers[static_cast<size_t>(full_layer_indices_[fi])];
                    const auto& cache = session.layerCaches_[static_cast<size_t>(plan.cacheIndex)];
                    ze_event_handle_t wait_written = session.graphKvWritten_[fi];
                    ze_ok(zeCommandListAppendBarrier(copy_cl, nullptr, 1, &wait_written), "wait written");
                    const auto* src_k = static_cast<const uint8_t*>(kv_stage_[slot].k.data());
                    const auto* src_v = static_cast<const uint8_t*>(kv_stage_[slot].v.data());
                    auto* dst_k = static_cast<uint8_t*>(cache.host_k_pinned);
                    auto* dst_v = static_cast<uint8_t*>(cache.host_v_pinned);
                    for (int h = 0; h < full_kv_heads_; ++h) {
                        const size_t off = static_cast<size_t>(h) * head_stride + wb_off;
                        ze_ok(zeCommandListAppendMemoryCopy(
                                  copy_cl, dst_k + off, src_k + off, wb_bytes, nullptr, 0, nullptr),
                              "writeback K");
                        ze_ok(zeCommandListAppendMemoryCopy(
                                  copy_cl, dst_v + off, src_v + off, wb_bytes, nullptr, 0, nullptr),
                              "writeback V");
                    }
                    if (fi + 2 < n_full) {
                        ze_ok(zeCommandListAppendBarrier(copy_cl, nullptr, 0, nullptr), "wb->pref barrier");
                        enqueue_prefetch(fi + 2);
                    }
                    if (fi + 1 == n_full) {
                        ze_ok(zeCommandListAppendBarrier(
                                  copy_cl, session.graphKvAllWritebackDone_, 0, nullptr),
                              "all_wb signal");
                    }
                }

                ze_ok(zeCommandQueueSynchronize(session.graphAurexCtx_->ze_compute_queue(), UINT64_MAX),
                      "compute sync");
                ze_ok(zeEventHostSynchronize(session.graphKvAllWritebackDone_, UINT64_MAX),
                      "all_wb sync");
            } else {
                const ze_result_t r_exec = zeCommandQueueExecuteCommandLists(
                    session.graphAurexCtx_->ze_compute_queue(), 2, cls, nullptr);
                if (r_exec != ZE_RESULT_SUCCESS) {
                    throw std::runtime_error("Qwen35HybridBackend: L0 decode graph execute failed");
                }
                const ze_result_t r_sync = zeCommandQueueSynchronize(
                    session.graphAurexCtx_->ze_compute_queue(), UINT64_MAX);
                if (r_sync != ZE_RESULT_SUCCESS) {
                    throw std::runtime_error("Qwen35HybridBackend: L0 decode graph sync failed");
                }
            }
            session.graphNeedsSyclSync_ = false;
            if (session.graphHasArgmax_) {
                ctx.set_precomputed_argmax(
                    buf_.decode_logits.data(), cfg_.vocab_size, session.graphHostBlock_->argmax_out);
            }
        } else
#endif
        {
            if (embed_host_.valid()) {
                Tensor graphHiddenView = Tensor::view(
                    ctx, session.graphHiddenDev_, {1, static_cast<int64_t>(hidden_size_)}, aila::DType::bf16);
                EmbedTokens(ctx, token_ids_device, 1, graphHiddenView, host_token_ids);
            } else {
                ctx.queue().memcpy(session.graphTokenIdDev_, token_ids_device, sizeof(int32_t));
            }
            ctx.synchronize();
            session.decodeGraph_->update_control(ctrl);
            session.decodeGraph_->replay(/*sync=*/true);
            session.graphNeedsSyclSync_ = false;
            if (session.graphHasArgmax_ && session.graphHostBlock_ != nullptr) {
                ctx.set_precomputed_argmax(
                    buf_.decode_logits.data(), cfg_.vocab_size, session.graphHostBlock_->argmax_out);
            }
        }

        const int next_conv_head = (conv_head + 1) % (linear_conv_kernel_dim_ - 1);
        for (const auto& plan : decoderPlan_->layers) {
            if (plan.kind == LayerKind::DeltaNet) {
                auto& cache = session.layerCaches_[static_cast<size_t>(plan.cacheIndex)];
                cache.device_state_dirty = true;
                cache.linear_conv_head = next_conv_head;
            }
        }

        if (snapshotPolicy == SnapshotPolicy::ReusablePrefix) {
            CaptureSnapshot(ctx, session, cached_len, 1, forceSnapshot);
        }
        session.currentLength_ = cached_len;
        if (lastTokenOnly) {
            lastTokenLogits_ = Tensor::view(
                ctx, buf_.decode_logits.data(), {1, static_cast<int64_t>(cfg_.vocab_size)}, buf_.decode_logits.dtype());
            return lastTokenLogits_;
        }
        return buf_.decode_logits;
    }

    session.graphNeedsSyclSync_ = true;
    if (seq_len != 1) {
        ctx.clear_cached_device_token();
    }

    const bool s_profile_decode = policy_.q35_profile_decode;
    const bool s_profile_prefill = policy_.q35_profile_prefill;
    const int s_decode_every = std::max(1, policy_.q35_profile_decode_every);
    const int s_prefill_every = std::max(1, policy_.q35_profile_prefill_every);
    const bool s_profile_host_only = policy_.q35_profile_host_only;
    bool profile_decode = (seq_len == 1) && s_profile_decode;
    bool profile_prefill = (seq_len > 1) && s_profile_prefill;
    int profile_every = profile_decode ? s_decode_every : s_prefill_every;
    bool profile_enabled = profile_decode || profile_prefill;
    std::array<double, static_cast<size_t>(ProfileStage::Count)> stage_ms{};
    bool profile_host_only = profile_enabled && s_profile_host_only;
    const StageProfiler time_stage{ctx, stage_ms, profile_enabled, profile_host_only};

    ensure_runtime_buffers(ctx, seq_len);
    if (seq_len > 1) {
        if (start_pos == 0) {
            ensure_prefill_scores(ctx, seq_len);
        } else {
            ensure_incr_prefill_scores(ctx, seq_len, cached_len);
        }
        ensure_gdn_chunk_scratch(ctx, seq_len);
    }

    time_stage(ProfileStage::EmbedNorm, [&] {
        if (stage_cfg_.is_first_stage()) {
            EmbedTokens(ctx, token_ids_device, seq_len, buf_.hidden, host_token_ids);
            if (!session.embeddingOverridePositions_.empty() && session.embeddingOverrideHiddenSize_ == hidden_size_) {
                ApplyContiguousEmbeddingOverrides(
                    ctx, session.embeddingOverridePositions_, session.embeddingOverrideValues_,
                    start_pos, seq_len, hidden_size_, static_cast<bf16*>(buf_.hidden.data()));
            }
        }
        ops::rms_norm(ctx, buf_.hidden, *decoderPlan_->initialNormWeight, cfg_.rms_norm_eps,
                      buf_.normed, seq_len, hidden_size_);
    });

    int full_rotary_dim = std::max(2, (int)std::floor(full_head_dim_ * cfg_.rope.partial_rotary_factor));
    full_rotary_dim = std::min(full_head_dim_, full_rotary_dim);
    if (full_rotary_dim & 1) --full_rotary_dim;
    if (full_rotary_dim <= 0) full_rotary_dim = std::min(2, full_head_dim_);
    bool debug_layer_stats = policy_.q35_debug_layer_stats;
    int debug_layer_detail_idx = policy_.q35_debug_layer_detail;
    bool debug_linear_compare = policy_.q35_debug_linear_compare;
    int debug_linear_compare_layer = policy_.q35_debug_linear_compare_layer;
    bool grouped_linear_heads = linear_kv_heads_ > linear_q_heads_;
    int linear_conv_rows = std::max(0, linear_conv_kernel_dim_ - 1);
    bool default_grouped_linear_fastpath = supports_default_grouped_linear_delta_fastpath(
        linear_q_heads_, linear_kv_heads_, linear_head_dim_, cfg_.linear_value_head_dim,
        linear_conv_kernel_dim_, linear_conv_rows);
    bool experimental_grouped_linear_gpu = policy_.q35_experimental_grouped_linear_gpu;
    bool force_host_grouped_linear = policy_.q35_force_host_grouped_linear;
    bool use_grouped_linear_gpu = grouped_linear_heads && !force_host_grouped_linear &&
                                  (default_grouped_linear_fastpath || experimental_grouped_linear_gpu);
    bool use_host_grouped_linear = grouped_linear_heads && !use_grouped_linear_gpu;

    // A one-token prompt still uses the existing decode kernel fast path.
    const auto phase = seq_len == 1 ? ExecutionPhase::Decode : ExecutionPhase::Prefill;
    if (kv_offload_enabled_ && start_pos > 0 && !full_layer_indices_.empty()) {
        const auto& first_plan = decoderPlan_->layers[static_cast<size_t>(full_layer_indices_[0])];
        PrefetchFullKvSlot(session.layerCaches_[static_cast<size_t>(first_plan.cacheIndex)],
                           /*slot_idx=*/0, session.Capacity(), start_pos);
    }
    size_t full_ordinal = 0;
    for (const auto& plan : decoderPlan_->layers) {
        auto& layer_cache = session.layerCaches_[static_cast<size_t>(plan.cacheIndex)];
        const bool staged_full_kv =
            kv_offload_enabled_ && plan.kind == LayerKind::FullAttention && layer_cache.kv_on_host;
        int slot_idx = 0;
        if (staged_full_kv) {
            slot_idx = static_cast<int>(full_ordinal & 1u);
            if (start_pos > 0 && kv_stage_[slot_idx].prefetch_done != sycl::event{}) {
                ctx.queue().ext_oneapi_submit_barrier(
                    std::vector<sycl::event>{kv_stage_[slot_idx].prefetch_done});
            } else if (kv_stage_[slot_idx].writeback_done != sycl::event{}) {
                // On initial prefill (start_pos == 0) no prefetch is issued, so
                // wait for any prior async writeback from this slot before the
                // compute queue overwrites it for a later full-attention layer.
                ctx.queue().ext_oneapi_submit_barrier(
                    std::vector<sycl::event>{kv_stage_[slot_idx].writeback_done});
            }
            if (start_pos > 0 && full_ordinal + 1 < full_layer_indices_.size()) {
                const auto& next_plan =
                    decoderPlan_->layers[static_cast<size_t>(full_layer_indices_[full_ordinal + 1])];
                PrefetchFullKvSlot(session.layerCaches_[static_cast<size_t>(next_plan.cacheIndex)],
                                   static_cast<int>((full_ordinal + 1) & 1u),
                                   session.Capacity(), start_pos);
            }
            layer_cache.k = Tensor::view(ctx, kv_stage_[slot_idx].k.data(),
                                         kv_stage_[slot_idx].k.shape(), kv_stage_[slot_idx].k.dtype());
            layer_cache.v = Tensor::view(ctx, kv_stage_[slot_idx].v.data(),
                                         kv_stage_[slot_idx].v.shape(), kv_stage_[slot_idx].v.dtype());
        }
        struct StageViewGuard {
            LayerCache& cache;
            bool active;
            ~StageViewGuard() {
                if (active) {
                    cache.k = Tensor{};
                    cache.v = Tensor{};
                }
            }
        } stage_guard{layer_cache, staged_full_kv};

        const LayerExecution execution{
            ctx, buf_, layer_cache,
            phase, start_pos, seq_len, cached_len, session.Capacity(), full_rotary_dim,
            static_cast<const int*>(session.mropePosT_.data()),
            static_cast<const int*>(session.mropePosH_.data()),
            static_cast<const int*>(session.mropePosW_.data()),
            session.mropePromptLength_, session.mropeTextPositionDelta_,
            debug_layer_stats, debug_layer_detail_idx,
            debug_linear_compare, debug_linear_compare_layer, use_host_grouped_linear, time_stage,
            {linear_scratch_}
        };
        ExecuteLayer(plan, execution);

        if (staged_full_kv) {
            kv_stage_[slot_idx].compute_done = ctx.queue().ext_oneapi_submit_barrier();
            WritebackFullKvSlot(layer_cache, slot_idx, session.Capacity(), start_pos, seq_len);
            ++full_ordinal;
        }
    }

    int output_rows = 1;
    if (options.need_logits && stage_cfg_.is_last_stage()) {
        last_output_rows_ = output_rows;
        time_stage(ProfileStage::LmHead, [&] {
            if (seq_len > 1) {
                if (start_pos > 0 && (seq_len <= 16 || dflash2_capture_.linear_inputs_dev != nullptr)) {
                    output_rows = seq_len;
                    last_output_rows_ = output_rows;
                    if (!buf_.logits.valid() || buf_.logits.shape(0) < seq_len) {
                        if (buf_.logits.valid()) ctx.synchronize();
                        buf_.logits = Tensor::allocate(ctx, {seq_len, (int64_t)cfg_.vocab_size});
                    }
                    ForwardLmHead(ctx, buf_.normed, buf_.logits, seq_len);
                } else {
                    bf16* last_token_ptr = static_cast<bf16*>(buf_.normed.data()) + static_cast<size_t>(seq_len - 1) * static_cast<size_t>(hidden_size_);
                    Tensor last_hidden = Tensor::view(ctx, last_token_ptr, {1, (int64_t)hidden_size_});
                    ForwardLmHead(ctx, last_hidden, buf_.logits, 1);
                }
            } else {
                if (!buf_.logits.valid() || buf_.logits.shape(0) < 1) {
                    buf_.logits = Tensor::allocate(ctx, {1, (int64_t)cfg_.vocab_size});
                }
                ForwardLmHead(ctx, buf_.normed, buf_.logits, 1);
            }
        });
    }
    // Wait for the final layer's KV writeback after queuing lm_head so the
    // copy overlaps with lm_head execution instead of introducing a GPU bubble.
    if (kv_offload_enabled_) {
        WaitKvWritebacks();
    }

    if (profile_enabled) {
        StageProfileTotals& totals = profile_decode ? profile_->decode : profile_->prefill;
        for (size_t i = 0; i < stage_ms.size(); ++i) {
            totals.stage_ms[i] += stage_ms[i];
        }
        totals.calls += 1;
        totals.tokens += profile_decode ? 1 : seq_len;

        if (totals.calls >= profile_every) {
            auto avg = [&](ProfileStage stage) {
                return totals.stage_ms[static_cast<size_t>(stage)] /
                       static_cast<double>(std::max(1, totals.calls));
            };
            auto per_token = [&](ProfileStage stage) {
                return totals.stage_ms[static_cast<size_t>(stage)] /
                       static_cast<double>(std::max(1, totals.tokens));
            };
            double total_ms = 0.0;
            for (double v : totals.stage_ms) total_ms += v;
            if (profile_decode) {
                AILA_LOG_INFO(
                    "[Q35DecodeProfile] tokens=%d total=%.3f embed=%.3f linear_proj=%.3f linear_delta=%.3f linear_o=%.3f "
                    "full_qkv=%.3f full_split=%.3f qk_rope=%.3f kv_copy=%.3f attn=%.3f attn_gate=%.3f full_o=%.3f "
                    "post_attn=%.3f ffn_proj=%.3f ffn_act=%.3f down=%.3f post_mlp=%.3f lm_head=%.3f",
                    totals.tokens,
                    total_ms / static_cast<double>(std::max(1, totals.tokens)),
                    avg(ProfileStage::EmbedNorm),
                    avg(ProfileStage::LinearProj),
                    avg(ProfileStage::LinearDelta),
                    avg(ProfileStage::LinearOProj),
                    avg(ProfileStage::FullQkvProj),
                    avg(ProfileStage::FullSplit),
                    avg(ProfileStage::QkNormRope),
                    avg(ProfileStage::KvCache),
                    avg(ProfileStage::Attention),
                    avg(ProfileStage::AttnGate),
                    avg(ProfileStage::FullOProj),
                    avg(ProfileStage::PostAttnNorm),
                    avg(ProfileStage::FfnProj),
                    avg(ProfileStage::FfnAct),
                    avg(ProfileStage::DownProj),
                    avg(ProfileStage::PostMlpNorm),
                    avg(ProfileStage::LmHead));
            } else {
                AILA_LOG_INFO(
                    "[Q35PrefillProfile] calls=%d tokens=%d total=%.3f total_tok=%.6f "
                    "embed=%.6f linear_proj=%.6f linear_delta=%.6f linear_o=%.6f "
                    "full_qkv=%.6f full_split=%.6f qk_rope=%.6f kv_copy=%.6f attn=%.6f attn_gate=%.6f full_o=%.6f "
                    "post_attn=%.6f ffn_proj=%.6f ffn_act=%.6f down=%.6f post_mlp=%.6f lm_head=%.6f",
                    totals.calls,
                    totals.tokens,
                    total_ms / static_cast<double>(std::max(1, totals.calls)),
                    total_ms / static_cast<double>(std::max(1, totals.tokens)),
                    per_token(ProfileStage::EmbedNorm),
                    per_token(ProfileStage::LinearProj),
                    per_token(ProfileStage::LinearDelta),
                    per_token(ProfileStage::LinearOProj),
                    per_token(ProfileStage::FullQkvProj),
                    per_token(ProfileStage::FullSplit),
                    per_token(ProfileStage::QkNormRope),
                    per_token(ProfileStage::KvCache),
                    per_token(ProfileStage::Attention),
                    per_token(ProfileStage::AttnGate),
                    per_token(ProfileStage::FullOProj),
                    per_token(ProfileStage::PostAttnNorm),
                    per_token(ProfileStage::FfnProj),
                    per_token(ProfileStage::FfnAct),
                    per_token(ProfileStage::DownProj),
                    per_token(ProfileStage::PostMlpNorm),
                    per_token(ProfileStage::LmHead));
            }
            totals.reset();
        }
    }

    if (snapshotPolicy == SnapshotPolicy::ReusablePrefix) {
        CaptureSnapshot(ctx, session, cached_len, seq_len, forceSnapshot);
    }
    session.currentLength_ = cached_len;

    // Pipeline Parallelism Head relay: transfer hidden [seq_len, H] across follower stages.
    if (run_pp_relay && is_pipeline_head()) {
        if (session.peer_sessions_.size() != pp_peers_.size()) {
            throw std::runtime_error("Qwen3.5 PP: peer session count mismatch");
        }
        Context* cur_ctx = &ctx;
        void* cur_hidden = buf_.hidden.data();
        const size_t h_bytes = StageHiddenBytes(seq_len);

        for (size_t p = 0; p < pp_peers_.size(); ++p) {
            auto& peer = pp_peers_[p];
            auto& peer_sess = *session.peer_sessions_[p];
            peer.backend->EnsureStageHiddenCapacity(*peer.ctx, seq_len);

            aila::multigpu::TransferMeta meta{};
            meta.rows = seq_len;
            meta.start_pos = start_pos;
            meta.hidden_bytes = h_bytes;
            meta.sequence_id = static_cast<uint64_t>(start_pos);

            pp_transport_->Send(static_cast<int>(p), 0u, *cur_ctx,
                                cur_hidden, h_bytes, nullptr, 0, meta);
            (void)pp_transport_->Recv(static_cast<int>(p), 0u, *peer.ctx,
                                      peer.backend->StageHiddenData(), h_bytes, nullptr, 0);

            ForwardOptions peer_opts = options;
            peer_opts.host_token_ids = nullptr;
            peer_opts.next_prefill_tokens = nullptr;
            peer_opts.next_prefill_count = 0;
            peer_opts.need_logits = options.need_logits && peer.backend->pipeline_stage_config().is_last_stage();

            (void)peer.backend->ForwardFollowerStage(*peer.ctx, peer_sess, seq_len, lastTokenOnly, peer_opts);
            cur_ctx = peer.ctx.get();
            cur_hidden = peer.backend->StageHiddenData();
        }

        if (options.need_logits) {
            auto& tail = pp_peers_.back();
            const int logit_rows = lastTokenOnly ? 1 : std::min(seq_len, tail.backend->last_output_rows_);
            const void* tail_src = lastTokenOnly
                ? tail.backend->lastTokenLogits_.data()
                : tail.backend->buf_.logits.data();
            const auto tail_dt = lastTokenOnly
                ? tail.backend->lastTokenLogits_.dtype()
                : tail.backend->buf_.logits.dtype();
            if (options.keep_logits_on_tail_stage) {
                lastTokenLogits_ = Tensor::view(
                    *tail.ctx, const_cast<void*>(tail_src),
                    {logit_rows, static_cast<int64_t>(cfg_.vocab_size)}, tail_dt);
            } else {
                if (!buf_.logits.valid() || buf_.logits.shape(0) < logit_rows) {
                    if (buf_.logits.valid()) ctx.synchronize();
                    buf_.logits = Tensor::allocate(ctx, {logit_rows, static_cast<int64_t>(cfg_.vocab_size)}, aila::DType::bf16);
                }
                const size_t logit_bytes = static_cast<size_t>(logit_rows) * static_cast<size_t>(cfg_.vocab_size) * sizeof(bf16);
                pp_transport_->CopyDeviceToDevice(
                    *tail.ctx, tail_src, ctx, buf_.logits.data(), logit_bytes);
                lastTokenLogits_ = Tensor::view(
                    ctx, buf_.logits.data(),
                    {logit_rows, static_cast<int64_t>(cfg_.vocab_size)}, buf_.logits.dtype());
            }
            return lastTokenLogits_;
        }
        return unusedLogits_;
    }

    if (options.need_logits && stage_cfg_.is_last_stage()) {
        if (lastTokenOnly) {
            auto* last = static_cast<bf16*>(buf_.logits.data()) +
                static_cast<size_t>(output_rows - 1) * static_cast<size_t>(cfg_.vocab_size);
            lastTokenLogits_ = Tensor::view(
                ctx, last, {1, static_cast<int64_t>(cfg_.vocab_size)}, buf_.logits.dtype());
            return lastTokenLogits_;
        }
        return buf_.logits;
    }
    return unusedLogits_;
}

void Qwen35HybridBackend::CaptureSnapshot(
    Context& ctx, Session& session, int nextLength, int tokenCount, bool force) {
    if (!decoderPlan_->hasRecurrentLayers ||
        (session.boundedSnapshots_ && session.maxSnapshots_ == 0)) {
        return;
    }
    int step = policy_.q35_prefill_step;
    if (!has_explicit_policy_) {
        const int env_step = aila::env::read_int("AILA_Q35_PREFILL_STEP", 0);
        if (env_step > 0) {
            step = env_step;
        } else if (aila::env::g_q35_prefill_step_override > 0) {
            step = aila::env::g_q35_prefill_step_override;
        }
    }
    if (step <= 0) step = 64;
    if (!force && tokenCount <= 1 && nextLength % step != 0) return;

    // Preserve the existing checkpoint boundary. No per-layer synchronization
    // is introduced into normal execution.
    ctx.synchronize();
    auto& snapshots = session.snapshots_;
    StateSnapshot recycled{};
    bool has_recycled = false;
    if (session.boundedSnapshots_ && snapshots.find(nextLength) == snapshots.end() &&
        snapshots.size() >= session.maxSnapshots_) {
        const auto oldest = std::min_element(
            snapshots.begin(), snapshots.end(),
            [](const auto& left, const auto& right) { return left.first < right.first; });
        recycled = std::move(oldest->second);
        has_recycled = true;
        snapshots.erase(oldest);
    }
    // Evict before copying so snapshot payload never briefly exceeds its quota.
    auto& snapshot = snapshots[nextLength];
    if (has_recycled) {
        snapshot = std::move(recycled);
    }
    try {
        snapshot.layers.resize(session.layerCaches_.size());
        bool any_d2h = false;
        for (const auto& plan : decoderPlan_->layers) {
            if (plan.kind != LayerKind::DeltaNet) continue;
            const auto index = static_cast<size_t>(plan.cacheIndex);
            auto& cache = session.layerCaches_[index];
            if (cache.device_state_dirty) {
                if (!cache.host_linear_state.empty() && cache.linear_state.valid()) {
                    ctx.memcpy_d2h_async(cache.host_linear_state.data(), cache.linear_state.data(),
                                         cache.host_linear_state.size() * sizeof(float));
                    any_d2h = true;
                }
                if (!cache.host_linear_conv_state.empty() && cache.linear_conv_state.valid()) {
                    ctx.memcpy_d2h_async(cache.host_linear_conv_state.data(), cache.linear_conv_state.data(),
                                         cache.host_linear_conv_state.size() * sizeof(float));
                    any_d2h = true;
                }
            }
        }
        if (any_d2h) {
            ctx.synchronize();
        }
        for (const auto& plan : decoderPlan_->layers) {
            if (plan.kind != LayerKind::DeltaNet) continue;
            const auto index = static_cast<size_t>(plan.cacheIndex);
            auto& cache = session.layerCaches_[index];
            cache.device_state_dirty = false;
            auto& dst_state = snapshot.layers[index].linear_state_host;
            dst_state.resize(cache.host_linear_state.size());
            if (!cache.host_linear_state.empty()) {
                std::memcpy(dst_state.data(), cache.host_linear_state.data(),
                            cache.host_linear_state.size() * sizeof(float));
            }
            auto& dst_conv = snapshot.layers[index].linear_conv_state_host;
            dst_conv.resize(cache.host_linear_conv_state.size());
            if (!cache.host_linear_conv_state.empty()) {
                std::memcpy(dst_conv.data(), cache.host_linear_conv_state.data(),
                            cache.host_linear_conv_state.size() * sizeof(float));
            }
            snapshot.layers[index].linear_conv_head = cache.linear_conv_head;
        }
    } catch (...) {
        // Ensure any in-flight D2H into Session host mirrors has drained before unwinding.
        try { ctx.synchronize(); } catch (...) {}
        // A partial snapshot must never become a valid rollback checkpoint.
        snapshots.erase(nextLength);
        throw;
    }
}

void Qwen35HybridBackend::reset() {
    if (defaultSession_) Reset(*defaultSession_);
}

bool Qwen35HybridBackend::truncate_kv_cache(int new_len) {
    // Preserve the legacy bool API: a larger requested length is a no-op;
    // resetting/failing to find a recurrent checkpoint reports false.
    if (new_len >= get_current_context_len()) return true;
    if (new_len <= 0) {
        reset();
        return false;
    }
    return Truncate(*defaultSession_, new_len) > 0;
}

void Qwen35HybridBackend::Reset(Session& session) {
    ValidateSession(session);
    WaitKvWritebacks();
    session.context_->synchronize();
    session.InvalidateDecodeGraph();
    session.embeddingOverridePositions_.clear();
    session.embeddingOverrideValues_.clear();
    session.embeddingOverrideHiddenSize_ = 0;
    session.mropePosT_ = Tensor();
    session.mropePosH_ = Tensor();
    session.mropePosW_ = Tensor();
    session.mropePromptLength_ = 0;
    session.mropeTextPositionDelta_ = 0;
    session.snapshots_.clear();
    for (auto& cache : session.layerCaches_) {
        if (cache.linear_state.valid()) {
            session.context_->queue().memset(
                cache.linear_state.data(), 0, cache.linear_state.size_bytes());
        }
        if (cache.linear_conv_state.valid()) {
            session.context_->queue().memset(
                cache.linear_conv_state.data(), 0, cache.linear_conv_state.size_bytes());
        }
        std::fill(cache.host_linear_state.begin(), cache.host_linear_state.end(), 0.0f);
        std::fill(cache.host_linear_conv_state.begin(), cache.host_linear_conv_state.end(), 0.0f);
        cache.device_state_dirty = false;
        cache.linear_conv_head = 0;
    }
    session.graphNeedsSyclSync_ = true;
    session.currentLength_ = 0;
    if (is_pipeline_head()) {
        for (size_t p = 0; p < pp_peers_.size() && p < session.peer_sessions_.size(); ++p) {
            if (session.peer_sessions_[p]) {
                pp_peers_[p].backend->Reset(*session.peer_sessions_[p]);
            }
        }
    }
}

int Qwen35HybridBackend::Truncate(Session& session, int newLength) {
    ValidateSession(session);
    if (newLength < 0 || newLength > session.CurrentLength()) {
        throw std::invalid_argument(
            "Qwen35HybridBackend::Truncate: length must be between zero and the current length");
    }
    if (newLength == session.CurrentLength()) return newLength;
    if (newLength == 0) {
        Reset(session);
        return 0;
    }
    auto sync_peers_to = [&](int target) -> int {
        if (!is_pipeline_head()) return target;
        int minLen = target;
        for (size_t p = 0; p < pp_peers_.size() && p < session.peer_sessions_.size(); ++p) {
            if (session.peer_sessions_[p]) {
                const int pr = pp_peers_[p].backend->Truncate(*session.peer_sessions_[p], target);
                minLen = std::min(minLen, pr);
            }
        }
        return minLen;
    };
    if (!decoderPlan_->hasRecurrentLayers) {
        session.currentLength_ = newLength;
        const int synced = sync_peers_to(newLength);
        if (synced < newLength) {
            session.currentLength_ = synced;
            if (synced == 0) {
                Reset(session);
            }
        }
        return synced;
    }

    int bestCheckpoint = -1;
    for (const auto& [length, snapshot] : session.snapshots_) {
        if (length <= newLength && length > bestCheckpoint) bestCheckpoint = length;
    }
    if (bestCheckpoint < 0) {
        AILA_LOG_WARN(
            "[Qwen35HybridBackend] No suitable checkpoint found for truncate to %d, falling back to full reset",
            newLength);
        Reset(session);
        return 0;
    }

    // Host mirrors may be borrowed by earlier asynchronous operations.
    WaitKvWritebacks();
    session.context_->synchronize();
    const auto& snapshot = session.snapshots_.at(bestCheckpoint);
    for (const auto& plan : decoderPlan_->layers) {
        if (plan.kind != LayerKind::DeltaNet) continue;
        const auto index = static_cast<size_t>(plan.cacheIndex);
        auto& cache = session.layerCaches_[index];
        const auto& saved = snapshot.layers[index];
        std::copy(saved.linear_state_host.begin(), saved.linear_state_host.end(),
                  cache.host_linear_state.begin());
        std::copy(saved.linear_conv_state_host.begin(), saved.linear_conv_state_host.end(),
                  cache.host_linear_conv_state.begin());
        cache.linear_conv_head = saved.linear_conv_head;
        if (cache.linear_state.valid() && !cache.host_linear_state.empty()) {
            session.context_->queue().memcpy(
                cache.linear_state.data(), cache.host_linear_state.data(),
                cache.host_linear_state.size() * sizeof(float));
        }
        if (cache.linear_conv_state.valid() && !cache.host_linear_conv_state.empty()) {
            session.context_->queue().memcpy(
                cache.linear_conv_state.data(), cache.host_linear_conv_state.data(),
                cache.host_linear_conv_state.size() * sizeof(float));
        }
        cache.device_state_dirty = false;
    }
    // Drain once after all uploads, even if layer zero is a full-attention layer.
    // Returning only after the host borrows end makes immediate reset/destruction safe.
    session.context_->synchronize();
    session.currentLength_ = bestCheckpoint;
    for (auto it = session.snapshots_.begin(); it != session.snapshots_.end();) {
        if (it->first > bestCheckpoint) it = session.snapshots_.erase(it);
        else ++it;
    }
    if (is_pipeline_head()) {
        int minLen = bestCheckpoint;
        for (size_t p = 0; p < pp_peers_.size() && p < session.peer_sessions_.size(); ++p) {
            if (session.peer_sessions_[p]) {
                const int pr = pp_peers_[p].backend->Truncate(*session.peer_sessions_[p], bestCheckpoint);
                minLen = std::min(minLen, pr);
            }
        }
        if (minLen < bestCheckpoint) {
            if (minLen == 0) {
                Reset(session);
                return 0;
            }
            return Truncate(session, minLen);
        }
    }
    AILA_LOG_INFO(
        "[Qwen35HybridBackend] Restored Mamba recurrent state from checkpoint %d (requested truncate to %d)",
        bestCheckpoint, newLength);
    return bestCheckpoint;
}
