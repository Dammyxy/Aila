#pragma once

#include "DFlash2DraftModel.hpp"
#include "ops/Bnb4BitLinear.hpp"
#include "profile/Profiling.hpp"
#include "utils/EnvUtils.hpp"
#include <aurex/ops.hpp>
#include <aurex/ops_hc_moe.hpp>
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

namespace aila {

// Dense Qwen3.5/3.8 single MTP block. Weights and scratch live on the
// output-head device; KV and the preceding target hidden are per sequence.
class Q35Mtp {
    using State = DFlash2DraftModel::State;
    static constexpr int chunk = 128;

    enum class QuantMode { Bf16, Q8, Nf4 };

    struct MtpLinear {
        QuantMode mode = QuantMode::Bf16;
        int in = 0;
        int out = 0;
        Linear bf16_op;
        Tensor w_q;
        Tensor w_s;

        void init_bf16(Context& ctx, Tensor& w, int in_dim, int out_dim) {
            mode = QuantMode::Bf16;
            in = in_dim;
            out = out_dim;
            bf16_op.init(ctx, w, in_dim, out_dim, false, false);
        }

        void init_q8(Context& ctx, Tensor& raw, int in_dim, int out_dim) {
            mode = QuantMode::Q8;
            in = in_dim;
            out = out_dim;
            w_q = Tensor::allocate(ctx, {out_dim, in_dim}, DType::s8);
            w_s = Tensor::allocate(ctx, {out_dim, in_dim / 64}, DType::f32);
            ::ops::quantize_bf16_weights_q8_64(ctx, raw, w_q, w_s);
            ctx.synchronize();
        }

        void init_nf4(Context& ctx, Tensor& raw, int in_dim, int out_dim) {
            mode = QuantMode::Nf4;
            in = in_dim;
            out = out_dim;
            w_q = Tensor::allocate(ctx, {out_dim, in_dim / 2}, DType::u8);
            w_s = Tensor::allocate(ctx, {out_dim, in_dim / 64}, DType::bf16);
            aurex::quantize_bf16_to_nf4_64(
                ctx.aurex(), raw.data_as<bf16>(),
                w_q.data_as<uint8_t>(), w_s.data(), aurex::DType::BF16,
                out_dim, in_dim);
            ctx.synchronize();
        }

        void forward(Context& ctx, Tensor& input, Tensor& output, int n) {
            if (mode == QuantMode::Bf16) {
                bf16_op.forward(ctx, input, output, n);
                return;
            }
            const auto x_v = aurex::TensorView::make_2d(input.data(), n, in, aurex::DType::BF16);
            const auto y_v = aurex::TensorView::make_2d(output.data(), n, out, aurex::DType::BF16);
            if (mode == QuantMode::Q8) {
                const auto w_v = aurex::TensorView::make_2d(w_q.data(), out, in, aurex::DType::I8);
                const auto s_v = aurex::TensorView::make_2d(w_s.data(), out, in / 64, aurex::DType::F32);
                if (n <= 4) {
                    aurex::gemv_w8a16_bf16(ctx.aurex(), w_v, s_v, x_v, y_v, 64);
                } else {
                    aurex::gemm_w8a16_bf16(ctx.aurex(), x_v, w_v, s_v, y_v, 64);
                }
                return;
            }
            const auto w_v = aurex::TensorView::make_2d(w_q.data(), out, in / 2, aurex::DType::U8);
            const auto s_v = aurex::TensorView::make_2d(w_s.data(), out, in / 64, aurex::DType::BF16);
            if (n <= 4) {
                aurex::gemv_nf4_bf16(ctx.aurex(), w_v, s_v, x_v, y_v, 64, nullptr);
            } else {
                const bool aligned = ((reinterpret_cast<uintptr_t>(input.data()) & 63u) == 0) &&
                                     ((reinterpret_cast<uintptr_t>(w_q.data()) & 31u) == 0);
                if (aligned) {
                    aurex::gemm_nf4_bf16(ctx.aurex(), x_v, w_v, s_v, y_v, 64, nullptr);
                } else {
                    for (int off = 0; off < n; off += 4) {
                        const int step = std::min(4, n - off);
                        auto xc = aurex::TensorView::make_2d(
                            input.data_as<bf16>() + static_cast<size_t>(off) * in, step, in, aurex::DType::BF16);
                        auto yc = aurex::TensorView::make_2d(
                            output.data_as<bf16>() + static_cast<size_t>(off) * out, step, out, aurex::DType::BF16);
                        aurex::gemv_nf4_bf16(ctx.aurex(), w_v, s_v, xc, yc, 64, nullptr);
                    }
                }
            }
        }

        size_t weight_bytes() const noexcept {
            if (mode == QuantMode::Bf16) return static_cast<size_t>(in) * out * sizeof(bf16);
            return w_q.size_bytes() + w_s.size_bytes();
        }
    };

    Context& ctx;
    ModelWeights weights;
    const HostTensorView embedding;
    Tensor& target_norm;
    int h, heads, kv_heads, dim, qdim, kdim, ff, rotary;
    float eps, theta;
    QuantMode quant_mode = QuantMode::Bf16;
    bool fused_gate_up_nf4 = false;
    MtpLinear fc, q, k, v, o, gate, up, down;
    Tensor gate_up_nf4_w, gate_up_nf4_s;
    Tensor embed, previous, concat, x, normed, keys, values, query_gate, query, z;
    Tensor attn, residual, gate_out, up_out, next, staging, staging_predict;
    Tensor *en, *hn, *input_norm, *post_norm, *qn, *kn, *output_norm;

    static QuantMode parse_quant_mode(int h, int qdim, int ff) {
        std::string raw = aila::env::read_string("AILA_Q35_MTP_QUANT", "nf4");
        for (char& ch : raw) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        const bool nf4_ok = ((h & 255) == 0) && ((qdim & 255) == 0) && ((ff & 255) == 0);
        const bool q8_ok = ((h & 63) == 0) && ((qdim & 63) == 0) && ((ff & 63) == 0);
        if (raw == "bf16" || raw == "none" || raw == "off" || raw == "0") return QuantMode::Bf16;
        if (raw == "q8" && q8_ok) return QuantMode::Q8;
        if ((raw == "nf4" || raw == "auto" || raw == "1") && nf4_ok) return QuantMode::Nf4;
        if (q8_ok) return QuantMode::Q8;
        return QuantMode::Bf16;
    }

    Tensor& norm(const char* name, int size) {
        Tensor& t = weights.get(name);
        if (t.dtype() != DType::bf16 || t.ndim() != 1 || t.shape(0) != size)
            throw std::runtime_error(std::string("Invalid MTP RMSNorm: ") + name);
        auto* p = t.data_as<bf16>();
        ctx.queue().parallel_for(sycl::range<1>(size), [=](sycl::id<1> idx) {
            p[idx[0]] = bf16(1.f + static_cast<float>(p[idx[0]]));
        });
        return t;
    }

    void projection(MtpLinear& op, const char* name, int in, int out) {
        Tensor& w = weights.get(name);
        if (w.dtype() != DType::bf16 || w.ndim() != 2 || w.shape(0) != out || w.shape(1) != in)
            throw std::runtime_error(std::string("Invalid MTP projection: ") + name);
        if (quant_mode == QuantMode::Nf4) {
            op.init_nf4(ctx, w, in, out);
            weights.erase(name);
        } else if (quant_mode == QuantMode::Q8) {
            op.init_q8(ctx, w, in, out);
            weights.erase(name);
        } else {
            op.init_bf16(ctx, w, in, out);
        }
    }

    void init_fused_gate_up_nf4(const char* gate_name, const char* up_name) {
        Tensor& wg = weights.get(gate_name);
        Tensor& wu = weights.get(up_name);
        if (wg.dtype() != DType::bf16 || wg.ndim() != 2 || wg.shape(0) != ff || wg.shape(1) != h ||
            wu.dtype() != DType::bf16 || wu.ndim() != 2 || wu.shape(0) != ff || wu.shape(1) != h)
            throw std::runtime_error("Invalid MTP gate/up projection");
        gate_up_nf4_w = Tensor::allocate(ctx, {2 * ff, h / 2}, DType::u8);
        gate_up_nf4_s = Tensor::allocate(ctx, {2 * ff, h / 64}, DType::bf16);
        const size_t half_w_bytes = static_cast<size_t>(ff) * (h / 2);
        const size_t half_s_elems = static_cast<size_t>(ff) * (h / 64);
        aurex::quantize_bf16_to_nf4_64(
            ctx.aurex(), wg.data_as<bf16>(),
            gate_up_nf4_w.data_as<uint8_t>(), gate_up_nf4_s.data(), aurex::DType::BF16, ff, h);
        aurex::quantize_bf16_to_nf4_64(
            ctx.aurex(), wu.data_as<bf16>(),
            gate_up_nf4_w.data_as<uint8_t>() + half_w_bytes,
            gate_up_nf4_s.data_as<bf16>() + half_s_elems,
            aurex::DType::BF16, ff, h);
        ctx.synchronize();
        weights.erase(gate_name);
        weights.erase(up_name);
        fused_gate_up_nf4 = true;
    }

    void rows(State& state, const int32_t* ids, int pos, int n, const bf16* prev, bool predict, int predict_slot = 0) {
        if (pos < 0 || n <= 0 || n > chunk || pos + n > state.kv_capacity)
            throw std::invalid_argument("MTP context overflow");
        const size_t bytes = static_cast<size_t>(h) * sizeof(bf16);
        if (predict && n == 1) {
            if (ids[0] < 0 || ids[0] >= embedding.shape[0]) throw std::invalid_argument("MTP token out of range");
            const int slot = predict_slot & 3;
            bf16* slot_ptr = staging_predict.data_as<bf16>() + static_cast<size_t>(slot) * h;
            std::memcpy(slot_ptr, embedding.ptr + static_cast<size_t>(ids[0]) * bytes, bytes);
            // Async H2D on the in-order queue avoids blocking the host every draft step.
            ctx.queue().memcpy(embed.data(), slot_ptr, bytes);
        } else {
            for (int r = 0; r < n; ++r) {
                if (ids[r] < 0 || ids[r] >= embedding.shape[0]) throw std::invalid_argument("MTP token out of range");
                std::memcpy(staging.data_as<bf16>() + static_cast<size_t>(r) * h,
                            embedding.ptr + static_cast<size_t>(ids[r]) * bytes, bytes);
            }
            ctx.memcpy_h2d(embed.data(), staging.data(), static_cast<size_t>(n) * bytes);
        }
        Tensor pv = Tensor::view(ctx, const_cast<bf16*>(prev), {n, h});
        ::ops::rms_norm(ctx, embed, *en, eps, embed, n, h);
        ::ops::rms_norm(ctx, pv, *hn, eps, normed, n, h);
        auto* dst = concat.data_as<bf16>();
        const auto* e = embed.data_as<bf16>();
        const auto* u = normed.data_as<bf16>();
        const int width = h;
        ctx.queue().parallel_for(sycl::range<1>(static_cast<size_t>(n) * h), [=](sycl::id<1> i) {
            const size_t idx = i[0];
            const size_t j = (idx / width) * width + idx;
            dst[j] = e[idx];
            dst[j + width] = u[idx];
        });
        fc.forward(ctx, concat, x, n);
        ::ops::rms_norm(ctx, x, *input_norm, eps, normed, n, h);
        k.forward(ctx, normed, keys, n);
        v.forward(ctx, normed, values, n);
        ::ops::head_rms_norm(ctx, keys, *kn, eps, n, kv_heads, dim);
        if (predict) {
            q.forward(ctx, normed, query_gate, 1);
            ::ops::split_q_gate(ctx, query_gate, query, z, 1, heads, dim);
            ::ops::head_rms_norm(ctx, query, *qn, eps, 1, heads, dim);
        }
        // For prefix rows the query is discarded; rotate K alone by using
        // an independent scratch query (the RoPE op updates both inputs).
        ::ops::apply_rope_partial(ctx, query, keys, n, pos, heads, kv_heads, dim, rotary, theta);
        auto& cache = state.layers.front();
        ::ops::copy_to_cache(ctx, keys, cache.k, n, pos, kv_heads, dim, state.kv_capacity);
        ::ops::copy_to_cache(ctx, values, cache.v, n, pos, kv_heads, dim, state.kv_capacity);
        if (!predict) return;
        Tensor scores;
        ::ops::attention_decode(ctx, query, cache.k, cache.v, attn, scores,
                                heads, kv_heads, dim, pos + 1, nullptr, &z);
        o.forward(ctx, attn, residual, 1);
        ::ops::fused_add_rms_norm(ctx, x, residual, *post_norm, eps, normed, 1, h);
        if (fused_gate_up_nf4) {
            const auto w_v = aurex::TensorView::make_2d(gate_up_nf4_w.data(), 2 * ff, h / 2, aurex::DType::U8);
            const auto s_v = aurex::TensorView::make_2d(gate_up_nf4_s.data(), 2 * ff, h / 64, aurex::DType::BF16);
            const auto x_v = aurex::TensorView::make_2d(normed.data(), 1, h, aurex::DType::BF16);
            const auto y_v = aurex::TensorView::make_2d(gate_out.data(), 1, ff, aurex::DType::BF16);
            aurex::gemv_nf4_gate_up_swiglu_bf16(ctx.aurex(), w_v, s_v, x_v, y_v, 64, nullptr);
        } else {
            gate.forward(ctx, normed, gate_out, 1);
            up.forward(ctx, normed, up_out, 1);
            ::ops::swiglu(ctx, gate_out, up_out, gate_out, ff);
        }
        down.forward(ctx, gate_out, residual, 1);
        ::ops::fused_add_rms_norm(ctx, x, residual, *output_norm, eps, next, 1, h);
    }

public:
    Q35Mtp(Context& c, const std::string& file, const HostTensorView& host_embed, Tensor& final_norm,
           int hidden, int qheads, int kheads, int d, int ffn, int rotary_dim, float epsilon, float rope_theta)
        : ctx(c), weights(LoadSafetensors(file, c)), embedding(host_embed), target_norm(final_norm),
          h(hidden), heads(qheads), kv_heads(kheads), dim(d), qdim(heads*d), kdim(kv_heads*d), ff(ffn),
          rotary(rotary_dim), eps(epsilon), theta(rope_theta),
          quant_mode(parse_quant_mode(hidden, heads * d, ffn)) {
        if (!embedding.valid() || embedding.dtype != DT_BF16 || embedding.shape.size() != 2 || embedding.shape[1] != h)
            throw std::runtime_error("Q35 MTP requires BF16 host embeddings (AILA_Q35_HOST_EMBED=1)");
        projection(fc, "mtp.fc.weight", 2*h, h);
        projection(q, "mtp.layers.0.self_attn.q_proj.weight", h, 2*qdim);
        projection(k, "mtp.layers.0.self_attn.k_proj.weight", h, kdim);
        projection(v, "mtp.layers.0.self_attn.v_proj.weight", h, kdim);
        projection(o, "mtp.layers.0.self_attn.o_proj.weight", qdim, h);
        if (quant_mode == QuantMode::Nf4) {
            init_fused_gate_up_nf4("mtp.layers.0.mlp.gate_proj.weight", "mtp.layers.0.mlp.up_proj.weight");
        } else {
            projection(gate, "mtp.layers.0.mlp.gate_proj.weight", h, ff);
            projection(up, "mtp.layers.0.mlp.up_proj.weight", h, ff);
        }
        projection(down, "mtp.layers.0.mlp.down_proj.weight", ff, h);
        en = &norm("mtp.pre_fc_norm_embedding.weight", h);
        hn = &norm("mtp.pre_fc_norm_hidden.weight", h);
        input_norm = &norm("mtp.layers.0.input_layernorm.weight", h);
        post_norm = &norm("mtp.layers.0.post_attention_layernorm.weight", h);
        qn = &norm("mtp.layers.0.self_attn.q_norm.weight", dim);
        kn = &norm("mtp.layers.0.self_attn.k_norm.weight", dim);
        output_norm = &norm("mtp.norm.weight", h);
        staging = Tensor::allocate_host(ctx, {chunk, h});
        staging_predict = Tensor::allocate_host(ctx, {4, h});
        embed = Tensor::allocate(ctx, {chunk, h});
        previous = Tensor::allocate(ctx, {chunk+1, h});
        concat = Tensor::allocate(ctx, {chunk, 2*h});
        x = Tensor::allocate(ctx, {chunk, h});
        normed = Tensor::allocate(ctx, {chunk, h});
        keys = Tensor::allocate(ctx, {chunk, kdim});
        values = Tensor::allocate(ctx, {chunk, kdim});
        query_gate = Tensor::allocate(ctx, {1, 2*qdim});
        query = Tensor::allocate(ctx, {chunk, qdim});
        ctx.queue().memset(query.data(), 0, query.size_bytes());
        z = Tensor::allocate(ctx, {1, qdim});
        attn = Tensor::allocate(ctx, {1, qdim});
        residual = Tensor::allocate(ctx, {1, h});
        gate_out = Tensor::allocate(ctx, {1, ff});
        if (!fused_gate_up_nf4) {
            up_out = Tensor::allocate(ctx, {1, ff});
        }
        next = Tensor::allocate(ctx, {1, h});
        ctx.synchronize();

        const size_t total_w = fc.weight_bytes() + q.weight_bytes() + k.weight_bytes() + v.weight_bytes() +
                               o.weight_bytes() + down.weight_bytes() +
                               (fused_gate_up_nf4
                                    ? (gate_up_nf4_w.size_bytes() + gate_up_nf4_s.size_bytes())
                                    : (gate.weight_bytes() + up.weight_bytes()));
        const char* qname = quant_mode == QuantMode::Nf4 ? "nf4"
                          : (quant_mode == QuantMode::Q8 ? "q8" : "bf16");
        AILA_LOG_INFO("[Q35 MTP] weights quant=%s size=%.1f MB fused_gate_up=%d",
                      qname, total_w / (1024.0 * 1024.0), fused_gate_up_nf4 ? 1 : 0);
    }

    std::unique_ptr<State> create(int cap) {
        auto state = std::make_unique<State>();
        state->kv_capacity = cap;
        state->layers.resize(1);
        auto& kv = state->layers.front();
        kv.k = Tensor::allocate(ctx, {kv_heads, cap, dim});
        kv.v = Tensor::allocate(ctx, {kv_heads, cap, dim});
        state->mtp_hidden = Tensor::allocate(ctx, {1, h});
        state->device_bytes = kv.k.size_bytes() + kv.v.size_bytes() + state->mtp_hidden.size_bytes();
        return state;
    }

    // Pair token t with target-normalized hidden[t-1]. Recompute all accepted
    // positions except a correctly drafted anchor, overwriting speculative KV.
    void commit(State& state, const int32_t* ids, bf16* taps, int pos, int count, bool anchor_cached) {
        if (pos != state.prefix_len) throw std::logic_error("MTP context discontinuity");
        const size_t bytes = static_cast<size_t>(h) * sizeof(bf16);
        for (int off = 0; off < count; off += chunk) {
            const int n = std::min(chunk, count - off);
            const int skip = anchor_cached && off == 0 ? 1 : 0;
            if (!skip) {
                if (pos + off) ctx.queue().memcpy(previous.data(), state.mtp_hidden.data(), bytes);
                else ctx.queue().memset(previous.data(), 0, bytes);
            }
            auto src = Tensor::view(ctx, taps + static_cast<size_t>(off) * h, {n, h});
            auto normalized = Tensor::view(ctx, previous.data_as<bf16>() + h, {n, h});
            ::ops::rms_norm(ctx, src, target_norm, eps, normalized, n, h);
            if (n > skip) rows(state, ids + off + skip, pos + off + skip, n - skip,
                               previous.data_as<bf16>() + static_cast<size_t>(skip) * h, false);
            ctx.queue().memcpy(state.mtp_hidden.data(), previous.data_as<bf16>() + static_cast<size_t>(n) * h, bytes);
        }
        state.prefix_len = pos + count;
    }

    Tensor& predict(State& state, int32_t token, int offset) {
        rows(state, &token, state.prefix_len + offset, 1,
             (offset ? next : state.mtp_hidden).data_as<bf16>(), true, offset);
        return next;
    }
};

} // namespace aila
