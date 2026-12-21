#pragma once

#include "DFlash2DraftModel.hpp"
#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace aila {

// Dense Qwen3.5/3.8 single MTP block. Weights and scratch live on the
// output-head device; KV and the preceding target hidden are per sequence.
class Q35Mtp {
    using State = DFlash2DraftModel::State;
    static constexpr int chunk = 128;
    Context& ctx;
    ModelWeights weights;
    const HostTensorView embedding;
    Tensor& target_norm;
    int h, heads, kv_heads, dim, qdim, kdim, ff, rotary;
    float eps, theta;
    Linear fc, q, k, v, o, gate, up, down;
    Tensor embed, previous, concat, x, normed, keys, values, query_gate, query, z;
    Tensor attn, residual, gate_out, up_out, next, staging;
    Tensor *en, *hn, *input_norm, *post_norm, *qn, *kn, *output_norm;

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
    void projection(Linear& op, const char* name, int in, int out) {
        Tensor& w = weights.get(name);
        if (w.dtype() != DType::bf16 || w.ndim() != 2 || w.shape(0) != out || w.shape(1) != in)
            throw std::runtime_error(std::string("Invalid MTP projection: ") + name);
        op.init(ctx, w, in, out, false, false);
    }
    void rows(State& state, const int32_t* ids, int pos, int n, const bf16* prev, bool predict) {
        if (pos < 0 || n <= 0 || n > chunk || pos + n > state.kv_capacity)
            throw std::invalid_argument("MTP context overflow");
        // The pinned upload has completed before staging is reused. The
        // remaining projection kernels are ordered on the same queue.
        const size_t bytes = h * sizeof(bf16);
        for (int r = 0; r < n; ++r) {
            if (ids[r] < 0 || ids[r] >= embedding.shape[0]) throw std::invalid_argument("MTP token out of range");
            std::memcpy(staging.data_as<bf16>() + r * h, embedding.ptr + ids[r] * bytes, bytes);
        }
        ctx.memcpy_h2d(embed.data(), staging.data(), n * bytes);
        Tensor pv = Tensor::view(ctx, const_cast<bf16*>(prev), {n, h});
        ::ops::rms_norm(ctx, embed, *en, eps, embed, n, h);
        ::ops::rms_norm(ctx, pv, *hn, eps, normed, n, h);
        auto* dst = concat.data_as<bf16>();
        const auto* e = embed.data_as<bf16>();
        const auto* u = normed.data_as<bf16>();
        const int width = h;
        ctx.queue().parallel_for(sycl::range<1>(n * h), [=](sycl::id<1> i) {
            const int j = (i[0] / width) * width + i[0];
            dst[j] = e[i[0]];
            dst[j + width] = u[i[0]];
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
        ::ops::attention_prefill_cached(ctx, query, cache.k, cache.v, attn, scores,
                                        1, pos, heads, kv_heads, dim, state.kv_capacity, &z);
        o.forward(ctx, attn, residual, 1);
        ::ops::fused_add_rms_norm(ctx, x, residual, *post_norm, eps, normed, 1, h);
        gate.forward(ctx, normed, gate_out, 1);
        up.forward(ctx, normed, up_out, 1);
        ::ops::swiglu(ctx, gate_out, up_out, gate_out, ff);
        down.forward(ctx, gate_out, residual, 1);
        ::ops::fused_add_rms_norm(ctx, x, residual, *output_norm, eps, next, 1, h);
    }
public:
    Q35Mtp(Context& c, const std::string& file, const HostTensorView& host_embed, Tensor& final_norm,
           int hidden, int qheads, int kheads, int d, int ffn, int rotary_dim, float epsilon, float rope_theta)
        : ctx(c), weights(LoadSafetensors(file, c)), embedding(host_embed), target_norm(final_norm),
          h(hidden), heads(qheads), kv_heads(kheads), dim(d), qdim(heads*d), kdim(kv_heads*d), ff(ffn),
          rotary(rotary_dim), eps(epsilon), theta(rope_theta) {
        if (!embedding.valid() || embedding.dtype != DT_BF16 || embedding.shape.size() != 2 || embedding.shape[1] != h)
            throw std::runtime_error("Q35 MTP requires BF16 host embeddings (AILA_Q35_HOST_EMBED=1)");
        projection(fc, "mtp.fc.weight", 2*h, h);
        projection(q, "mtp.layers.0.self_attn.q_proj.weight", h, 2*qdim);
        projection(k, "mtp.layers.0.self_attn.k_proj.weight", h, kdim);
        projection(v, "mtp.layers.0.self_attn.v_proj.weight", h, kdim);
        projection(o, "mtp.layers.0.self_attn.o_proj.weight", qdim, h);
        projection(gate, "mtp.layers.0.mlp.gate_proj.weight", h, ff);
        projection(up, "mtp.layers.0.mlp.up_proj.weight", h, ff);
        projection(down, "mtp.layers.0.mlp.down_proj.weight", ff, h);
        en = &norm("mtp.pre_fc_norm_embedding.weight", h);
        hn = &norm("mtp.pre_fc_norm_hidden.weight", h);
        input_norm = &norm("mtp.layers.0.input_layernorm.weight", h);
        post_norm = &norm("mtp.layers.0.post_attention_layernorm.weight", h);
        qn = &norm("mtp.layers.0.self_attn.q_norm.weight", dim);
        kn = &norm("mtp.layers.0.self_attn.k_norm.weight", dim);
        output_norm = &norm("mtp.norm.weight", h);
        staging = Tensor::allocate_host(ctx, {chunk, h});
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
        up_out = Tensor::allocate(ctx, {1, ff});
        next = Tensor::allocate(ctx, {1, h});
        ctx.synchronize();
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
        const size_t bytes = h * sizeof(bf16);
        for (int off = 0; off < count; off += chunk) {
            const int n = std::min(chunk, count - off);
            const int skip = anchor_cached && off == 0 ? 1 : 0;
            if (!skip) {
                if (pos + off) ctx.queue().memcpy(previous.data(), state.mtp_hidden.data(), bytes);
                else ctx.queue().memset(previous.data(), 0, bytes);
            }
            auto src = Tensor::view(ctx, taps + off*h, {n, h});
            auto normalized = Tensor::view(ctx, previous.data_as<bf16>() + h, {n, h});
            ::ops::rms_norm(ctx, src, target_norm, eps, normalized, n, h);
            if (n > skip) rows(state, ids + off + skip, pos + off + skip, n - skip,
                               previous.data_as<bf16>() + skip*h, false);
            ctx.queue().memcpy(state.mtp_hidden.data(), previous.data_as<bf16>() + n*h, bytes);
        }
        state.prefix_len = pos + count;
    }
    Tensor& predict(State& state, int32_t token, int offset) {
        rows(state, &token, state.prefix_len + offset, 1,
             (offset ? next : state.mtp_hidden).data_as<bf16>(), true);
        return next;
    }
};

} // namespace aila
