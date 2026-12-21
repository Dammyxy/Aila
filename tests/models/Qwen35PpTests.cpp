#include "core/Context.hpp"
#include "models/DFlash2Runtime.hpp"
#include "models/Qwen35HybridBackend.hpp"
#include "utils/ModelSpec.hpp"
#include "utils/SafeTensors.hpp"
#include "utils/Tokenizer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using bf16 = sycl::ext::oneapi::bfloat16;

void require(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("Q35 PP PARITY FAIL: " + msg);
}

int argmax_logits(const std::vector<float>& logits) {
    int best = 0;
    float best_val = logits.empty() ? 0.0f : logits[0];
    for (size_t i = 1; i < logits.size(); ++i) {
        if (logits[i] > best_val) {
            best_val = logits[i];
            best = static_cast<int>(i);
        }
    }
    return best;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    require(a.size() == b.size(), "Logits vector size mismatch");
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (d > m) m = d;
    }
    return m;
}

std::vector<float> read_logits_f32(Context& ctx, const Tensor& logits, int vocab_size) {
    require(logits.valid(), "Expected valid logits tensor");
    require(logits.dtype() == aila::DType::bf16, "Expected bf16 logits tensor");
    std::vector<bf16> host_bf16(static_cast<size_t>(vocab_size));
    ctx.memcpy_d2h(host_bf16.data(), logits.data(), host_bf16.size() * sizeof(bf16));
    std::vector<float> out(static_cast<size_t>(vocab_size));
    for (size_t i = 0; i < out.size(); ++i) {
        out[i] = static_cast<float>(host_bf16[i]);
    }
    return out;
}

std::vector<float> forward_logits(Context& ctx,
                                  Qwen35HybridBackend& backend,
                                  Qwen35HybridBackend::Session& session,
                                  Tensor& ids_dev,
                                  const std::vector<int>& tokens) {
    require(!tokens.empty(), "forward_logits requires non-empty token list");
    ctx.memcpy_h2d(ids_dev.data(), tokens.data(), tokens.size() * sizeof(int));
    ForwardOptions opts;
    opts.need_logits = true;
    opts.host_token_ids = tokens.data();
    opts.keep_logits_on_tail_stage = false;
    Tensor& logits = backend.Forward(ctx, session, ids_dev.data_as<int>(),
                                     static_cast<int>(tokens.size()), opts);
    return read_logits_f32(ctx, logits, backend.vocab_size());
}

struct GoldenRecord {
    std::vector<float> prefill_logits;
    std::vector<float> decode1_logits;
    std::vector<float> decode2_logits;
    std::vector<int> single_decode_tokens;
    std::vector<int> truncate_tokens;
    std::vector<float> replay_logits;
    std::vector<float> long_prefill_logits;
    std::vector<int> long_prefill_tokens;
};

void write_vec_f(std::ofstream& out, const std::vector<float>& v) {
    const uint64_t n = v.size();
    out.write(reinterpret_cast<const char*>(&n), sizeof(n));
    if (n) out.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(n * sizeof(float)));
}
void read_vec_f(std::ifstream& in, std::vector<float>& v) {
    uint64_t n = 0;
    in.read(reinterpret_cast<char*>(&n), sizeof(n));
    v.resize(static_cast<size_t>(n));
    if (n) in.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n * sizeof(float)));
}
void write_vec_i(std::ofstream& out, const std::vector<int>& v) {
    const uint64_t n = v.size();
    out.write(reinterpret_cast<const char*>(&n), sizeof(n));
    if (n) out.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(n * sizeof(int)));
}
void read_vec_i(std::ifstream& in, std::vector<int>& v) {
    uint64_t n = 0;
    in.read(reinterpret_cast<char*>(&n), sizeof(n));
    v.resize(static_cast<size_t>(n));
    if (n) in.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n * sizeof(int)));
}

void save_golden(const std::string& path, const GoldenRecord& g) {
    std::ofstream out(path, std::ios::binary);
    require(static_cast<bool>(out), "Failed to open golden output file: " + path);
    write_vec_f(out, g.prefill_logits);
    write_vec_f(out, g.decode1_logits);
    write_vec_f(out, g.decode2_logits);
    write_vec_i(out, g.single_decode_tokens);
    write_vec_i(out, g.truncate_tokens);
    write_vec_f(out, g.replay_logits);
    write_vec_f(out, g.long_prefill_logits);
    write_vec_i(out, g.long_prefill_tokens);
}

GoldenRecord load_golden(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    require(static_cast<bool>(in), "Failed to open golden input file: " + path);
    GoldenRecord g;
    read_vec_f(in, g.prefill_logits);
    read_vec_f(in, g.decode1_logits);
    read_vec_f(in, g.decode2_logits);
    read_vec_i(in, g.single_decode_tokens);
    read_vec_i(in, g.truncate_tokens);
    read_vec_f(in, g.replay_logits);
    read_vec_f(in, g.long_prefill_logits);
    read_vec_i(in, g.long_prefill_tokens);
    return g;
}

GoldenRecord run_workload(Context& ctx,
                          Qwen35HybridBackend& backend,
                          const Tokenizer& tokenizer,
                          const std::string& dflash2_dir) {
    const auto prompt_a = tokenizer.encode(
        "You are an expert systems engineer. Explain in three concise points how pipeline parallelism works across two GPUs:");
    const auto prompt_b = tokenizer.encode(
        "Write a short C++ function that reverses a singly linked list in place:");
    const auto suffix = tokenizer.encode(" Also include one sentence about latency.");
    require(!prompt_a.empty() && !prompt_b.empty() && !suffix.empty(), "Tokenization produced empty prompt");

    auto session = backend.CreateSession(ctx, 4);
    Tensor ids_dev = Tensor::allocate(ctx, {1024}, aila::DType::s32);

    GoldenRecord rec;

    // 1. Prefill + Single Decode (24 greedy tokens)
    std::cout << "[Q35PPTest] 1. Prefill + Single Decode (24 tokens)...\n";
    rec.prefill_logits = forward_logits(ctx, backend, *session, ids_dev, prompt_a);
    int tok = argmax_logits(rec.prefill_logits);
    rec.single_decode_tokens.push_back(tok);
    for (int step = 1; step < 24; ++step) {
        auto logits = forward_logits(ctx, backend, *session, ids_dev, {tok});
        if (step == 1) rec.decode1_logits = logits;
        if (step == 2) rec.decode2_logits = logits;
        tok = argmax_logits(logits);
        rec.single_decode_tokens.push_back(tok);
    }

    // 2. Truncate + Suffix Continuation (12 greedy tokens)
    std::cout << "[Q35PPTest] 2. Truncate + suffix continuation (12 tokens)...\n";
    const int truncated_to = backend.Truncate(*session, static_cast<int>(prompt_a.size()));
    std::cout << "  Truncate(" << prompt_a.size() << ") -> " << truncated_to << "\n";
    require(truncated_to > 0, "Expected non-zero snapshot restore on Truncate");
    std::vector<int> feed;
    if (truncated_to < static_cast<int>(prompt_a.size())) {
        feed.insert(feed.end(), prompt_a.begin() + truncated_to, prompt_a.end());
    }
    feed.insert(feed.end(), suffix.begin(), suffix.end());
    auto trunc_logits = forward_logits(ctx, backend, *session, ids_dev, feed);
    tok = argmax_logits(trunc_logits);
    rec.truncate_tokens.push_back(tok);
    for (int step = 1; step < 12; ++step) {
        auto logits = forward_logits(ctx, backend, *session, ids_dev, {tok});
        tok = argmax_logits(logits);
        rec.truncate_tokens.push_back(tok);
    }

    // 3. Reset + Replay
    std::cout << "[Q35PPTest] 3. Reset + replay verification...\n";
    backend.Reset(*session);
    rec.replay_logits = forward_logits(ctx, backend, *session, ids_dev, prompt_a);

    // 4. Long Prefill (640 tokens -> triggers PP micro-chunk pipelining)
    std::cout << "[Q35PPTest] 4. Long Prefill micro-chunk pipelining (640 tokens + 8 decode)...\n";
    backend.Reset(*session);
    std::vector<int> long_prompt;
    long_prompt.reserve(640);
    while (long_prompt.size() < 640) {
        for (int id : prompt_a) {
            long_prompt.push_back(id);
            if (long_prompt.size() == 640) break;
        }
        for (int id : prompt_b) {
            if (long_prompt.size() == 640) break;
            long_prompt.push_back(id);
        }
    }
    rec.long_prefill_logits = forward_logits(ctx, backend, *session, ids_dev, long_prompt);
    int lt = argmax_logits(rec.long_prefill_logits);
    rec.long_prefill_tokens.push_back(lt);
    for (int step = 1; step < 8; ++step) {
        auto logits = forward_logits(ctx, backend, *session, ids_dev, {lt});
        lt = argmax_logits(logits);
        rec.long_prefill_tokens.push_back(lt);
    }

    // 5. Optional DFlash2 parity check (24 greedy tokens vs non-speculative greedy output)
    if (!dflash2_dir.empty()) {
        std::cout << "[Q35PPTest] 5. DFlash2 parity check (24 tokens)...\n";
        backend.Reset(*session);
        aila::DFlash2Runtime rt;
        aila::DFlash2LoadOptions opts;
        opts.quant_mode = aila::DFlash2QuantMode::BF16;
        opts.codebooks_on_host = true;
        std::string err;
        require(rt.InitQwen35(ctx, backend, dflash2_dir, opts, &err),
                "DFlash2Runtime::InitQwen35 failed: " + err);
        auto df_state = rt.CreateState(ctx, 2048);
        std::vector<int32_t> prompt_i32(prompt_a.begin(), prompt_a.end());
        int32_t anchor = rt.PrefillQwen35(ctx, backend, *session, *df_state, prompt_i32);
        std::vector<int> df_tokens;
        df_tokens.reserve(24);
        df_tokens.push_back(anchor);
        auto never_eos = [](int32_t) { return false; };
        while (static_cast<int>(df_tokens.size()) < 24) {
            const int rem = 24 - static_cast<int>(df_tokens.size());
            auto step = rt.StepGreedyQwen35(ctx, backend, *session, *df_state, anchor, rem, never_eos);
            for (int32_t t : step.emitted_tokens) {
                df_tokens.push_back(t);
            }
            anchor = step.next_anchor;
            if (step.stopped_eos || step.stopped_budget) break;
        }
        require(df_tokens.size() == rec.single_decode_tokens.size(),
                "DFlash2 emitted token count mismatch");
        for (size_t i = 0; i < df_tokens.size(); ++i) {
            require(df_tokens[i] == rec.single_decode_tokens[i],
                    "DFlash2 greedy token mismatch at step " + std::to_string(i) +
                    ": got=" + std::to_string(df_tokens[i]) +
                    " expected=" + std::to_string(rec.single_decode_tokens[i]));
        }
        std::cout << "  DFlash2 parity: 24/24 exact token matches (" << rt.Stats().FormatSummary() << ")\n";
    }

    return rec;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cout << "Usage: " << argv[0] << " <model_dir> <--record|--verify> <golden_path> [--dflash2-model <draft_dir>]\n";
        return 77;
    }
    try {
        const std::string model_dir = argv[1];
        const std::string mode = argv[2];
        const std::string golden_path = argv[3];
        std::string dflash2_dir;
        for (int i = 4; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--dflash2-model" && i + 1 < argc) {
                dflash2_dir = argv[++i];
            } else {
                std::cerr << "Unknown argument: " << a << "\n";
                return 2;
            }
        }

        Context ctx;
        ModelSpec spec;
        std::string err;
        require(aila::modelspec::load_from_dir(model_dir, spec, &err), "load_from_dir failed: " + err);
        Tokenizer tokenizer;
        require(tokenizer.load(model_dir), "Failed to load tokenizer");

        std::cout << "[Q35PPTest] Loading Qwen3.5 Hybrid model from " << model_dir << "...\n";
        ModelWeights weights = LoadModelWeightsLazy(model_dir, &ctx, /*include_visual=*/false);
        Qwen35HybridBackend backend;
        require(backend.load(ctx, weights, spec, /*max_seq_len=*/2048, &err),
                "Qwen35HybridBackend::load failed: " + err);

        auto cur = run_workload(ctx, backend, tokenizer, dflash2_dir);
        if (mode == "--record") {
            save_golden(golden_path, cur);
            std::cout << "[Q35PPTest] Recorded golden baseline to " << golden_path << "\n";
            return 0;
        }
        if (mode == "--verify") {
            auto ref = load_golden(golden_path);
            const float prefill_diff = max_abs_diff(cur.prefill_logits, ref.prefill_logits);
            const float decode1_diff = max_abs_diff(cur.decode1_logits, ref.decode1_logits);
            const float decode2_diff = max_abs_diff(cur.decode2_logits, ref.decode2_logits);
            const float replay_diff = max_abs_diff(cur.replay_logits, ref.replay_logits);
            const float long_prefill_diff = max_abs_diff(cur.long_prefill_logits, ref.long_prefill_logits);
            std::cout << std::fixed << std::setprecision(6);
            std::cout << "[Q35PPTest] Parity Summary:\n"
                      << "  Prefill logits max_abs_diff : " << prefill_diff << "\n"
                      << "  Decode1 logits max_abs_diff : " << decode1_diff << "\n"
                      << "  Decode2 logits max_abs_diff : " << decode2_diff << "\n"
                      << "  Replay  logits max_abs_diff : " << replay_diff << "\n"
                      << "  LongPF  logits max_abs_diff : " << long_prefill_diff << "\n";

            bool all_ok = true;
            auto check_tokens = [&](const char* name, const std::vector<int>& got, const std::vector<int>& exp) {
                require(got.size() == exp.size(), std::string(name) + " length mismatch");
                size_t matches = 0;
                for (size_t i = 0; i < got.size(); ++i) {
                    if (got[i] == exp[i]) ++matches;
                    else {
                        std::cerr << "  MISMATCH in " << name << " at step " << i
                                  << ": got=" << got[i] << " expected=" << exp[i] << "\n";
                        all_ok = false;
                        break;
                    }
                }
                std::cout << "  " << name << ": " << matches << "/" << exp.size() << " exact token matches\n";
            };

            require(prefill_diff <= 0.05f, "Prefill logits diverged beyond BF16 tolerance");
            require(decode1_diff <= 0.05f, "Decode1 logits diverged beyond BF16 tolerance");
            require(replay_diff <= 0.05f, "Replay logits diverged beyond BF16 tolerance");
            check_tokens("Single Decode (24 tok)", cur.single_decode_tokens, ref.single_decode_tokens);
            check_tokens("Truncate + Suffix (12 tok)", cur.truncate_tokens, ref.truncate_tokens);
            check_tokens("LongPF Micro-Chunk Decode (8 tok)", cur.long_prefill_tokens, ref.long_prefill_tokens);
            require(long_prefill_diff <= 0.25f, "Long Prefill micro-chunk logits diverged beyond BF16 tolerance");
            require(all_ok, "One or more token parity checks mismatched");
            std::cout << "\nALL Qwen35PpTests PARITY CHECKS PASSED!\n";
            return 0;
        }
        std::cerr << "Unknown mode: " << mode << "\n";
        return 2;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
}
