// src/core/mtp_fixture_parity.cpp - the qwen4exp MTP block against tools/mtp_fixture.py's golden.
//
//     mtp_fixture_parity --gguf SHARD [--gguf SHARD ...] --golden DIR [--tol R]
//
// The fixture transcribes blk.40 in numpy / float64.  This test drives the ENGINE's transcription of the
// same graph - MtpDrafter::load_gguf (what --mtp auto loads), then record_front + record_rest per step
// (record_forward(1, row) is the FULL layer; the two halves are called apart so the front's stages are
// caught before the rest overwrites mixed_/xn_/R_ with the FFN's) - from the golden's own input rows
// (input_h.f64 / input_tokens.i32: replaying numpy's RandomState in C++ would be a second transcription
// of the same seed, and the point is to compare the FORWARD, not the RNG), and compares every stage the
// fixture stores against its .f64 blob.
//
// Without --gguf / --golden the test prints a skip note and passes: the golden needs a model, the suite
// runs everywhere.
//
// WHY THE TOLERANCES ARE NOT ZERO.  The engine's numbers are not the fixture's: the file's quantization
// runs through the native kernels (Q4_K MMVQ on q8_1-quantized inputs), the hyper-connection weights and
// the router gate dequantize to bf16 at load, and step 1 reads step 0's K/V from the fp16 pool.  Each is
// a small relative error; --tol defaults to a value measured on the RX 9070 XT with margin.  The table on
// stderr prints every stage's observed relative difference, so a tolerance change is a decision made
// against numbers.  moe_ids is held to its expert SET exactly; the order may flip only between
// experts whose golden logits are a near-tie (the reference run's step1 swaps two 0.0089-apart
// experts inside the bf16 router's noise).  attn_scores / attn_p / moe_p are not materialized by the
// engine (the attention kernel keeps them in scratch) and are not compared - attn_ctx, their product
// with the gate, is.

#include "strata/artifact/gguf_reader.hpp"
#include "strata/artifact/gguf_split.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/mtp.hpp"
#include "strata/core/native_head.hpp"
#include "strata/core/weights.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace strata::core {

class MtpFixtureParity {
public:
    static int run(int argc, char** argv) {
        MtpFixtureParity t;
        return t.run_(argc, argv);
    }

private:
    std::string golden_dir_;
    std::vector<std::string> shards_;
    // the reference run's largest observed relative difference is 3.394e-02 (step1 attn_mixed,
    // RX 9070 XT); the default leaves it roughly 2x of headroom for run-to-run noise
    double tol_ = 0.07;

    // the golden's inputs and stage table
    std::vector<int32_t> tokens_;
    int64_t pos0_ = 7;
    struct Stage {
        std::string step, name;
        size_t n = 0;
    };
    std::vector<Stage> stages_;
    bool debug_ = false;
    std::string dump_dir_;   ///< --dump: every engine stage buffer of both steps, for CPU-side analysis

    static std::string base_name(const std::string& p) {
        const size_t s = p.find_last_of("/\\");
        return s == std::string::npos ? p : p.substr(s + 1);
    }

    static std::vector<std::string> split_ws(const std::string& s) {
        std::vector<std::string> out;
        size_t i = 0;
        while (i < s.size()) {
            while (i < s.size() && isspace((unsigned char) s[i])) ++i;
            const size_t b = i;
            while (i < s.size() && !isspace((unsigned char) s[i])) ++i;
            if (i > b) out.push_back(s.substr(b, i - b));
        }
        return out;
    }

    static std::vector<double> load_f64(const std::string& path, size_t want) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return {};
        std::vector<double> v(want);
        f.read(reinterpret_cast<char*>(v.data()), (std::streamsize)(want * sizeof(double)));
        if ((size_t) f.gcount() != want * sizeof(double)) return {};
        return v;
    }

    static std::vector<int32_t> load_i32(const std::string& path, size_t want) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return {};
        std::vector<int32_t> v(want);
        f.read(reinterpret_cast<char*>(v.data()), (std::streamsize)(want * sizeof(int32_t)));
        if ((size_t) f.gcount() != want * sizeof(int32_t)) return {};
        return v;
    }

    /// The manifest's meta line: the golden must come from the same file the test is given.
    void check_meta(const std::string& line) {
        const size_t g = line.find("\"gguf\": \"");
        if (g == std::string::npos) return;
        const size_t s = g + 9, e = line.find('"', s);
        if (e == std::string::npos || shards_.empty()) return;
        const std::string want = line.substr(s, e - s);
        std::error_code ec;
        const uintmax_t got_bytes = std::filesystem::file_size(shards_[0], ec);
        if (want != base_name(shards_[0])) {
            std::fprintf(stderr, "mtp_fixture_parity: the golden was made from %s, but --gguf is %s\n", want.c_str(),
                         base_name(shards_[0]).c_str());
            std::exit(1);
        }
        const size_t b = line.find("\"gguf_bytes\": ");
        if (b != std::string::npos && !ec) {
            const long long wb = std::atoll(line.c_str() + b + 14);   // past "\"gguf_bytes\": "
            if (wb > 0 && (long long) got_bytes != wb) {
                std::fprintf(stderr, "mtp_fixture_parity: the golden records %s at %lld bytes, the file is %llu\n",
                             want.c_str(), wb, (unsigned long long) got_bytes);
                std::exit(1);
            }
        }
    }

    bool load_manifest() {
        std::ifstream f(golden_dir_ + "/manifest.txt");
        if (!f) {
            std::fprintf(stderr, "mtp_fixture_parity: no manifest.txt in %s\n", golden_dir_.c_str());
            return false;
        }
        std::string line;
        while (std::getline(f, line)) {
            if (line.empty()) continue;
            if (line[0] == '#') {
                check_meta(line);
                continue;
            }
            const std::vector<std::string> tk = split_ws(line);
            if (tk.size() >= 4 && tk[0] == "input" && tk[1] == "tokens") {
                tokens_.push_back((int32_t) std::atoi(tk[2].c_str()));
                tokens_.push_back((int32_t) std::atoi(tk[3].c_str()));
            } else if (tk.size() >= 3 && tk[0] == "input" && tk[1] == "pos0") {
                pos0_ = std::atoll(tk[2].c_str());
            } else if (tk.size() >= 4 && (tk[0] == "step0" || tk[0] == "step1")) {
                stages_.push_back({tk[0], tk[1], (size_t) std::atoll(tk[2].c_str())});
            }
        }
        return tokens_.size() == 2 && !stages_.empty();
    }

    /// max|a - b| over max(|a|, |b|): the fixture's rival metric, golden float64 against the engine's float32.
    static double rel_diff(const std::vector<double>& a, const std::vector<float>& b) {
        if (a.size() != b.size()) return -1.0;
        double maxd = 0.0, scale = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            const double x = a[i], y = (double) b[i];
            maxd = std::max(maxd, std::fabs(x - y));
            scale = std::max(scale, std::max(std::fabs(x), std::fabs(y)));
        }
        return scale > 1e-12 ? maxd / scale : maxd;
    }

    /// The same for a stage the test computes on the host in float64 (the routed sum).
    static double rel_diff(const std::vector<double>& a, const std::vector<double>& b) {
        if (a.size() != b.size()) return -1.0;
        double maxd = 0.0, scale = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            maxd = std::max(maxd, std::fabs(a[i] - b[i]));
            scale = std::max(scale, std::max(std::fabs(a[i]), std::fabs(b[i])));
        }
        return scale > 1e-12 ? maxd / scale : maxd;
    }

    int run_(int argc, char** argv) {
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            auto next = [&]() -> const char* {
                if (i + 1 >= argc) {
                    std::fprintf(stderr, "mtp_fixture_parity: %s needs a value\n", a.c_str());
                    std::exit(2);
                }
                return argv[++i];
            };
            if (a == "--gguf") shards_.push_back(next());
            else if (a == "--golden") golden_dir_ = next();
            else if (a == "--tol") tol_ = std::atof(next());
            else if (a == "--debug") debug_ = true;
            else if (a == "--dump") dump_dir_ = next();
            else {
                std::fprintf(stderr, "mtp_fixture_parity: usage: %s --gguf SHARD [--gguf SHARD ...] --golden DIR [--tol R]\n",
                             argv[0]);
                return 2;
            }
        }
        if (shards_.empty() || golden_dir_.empty()) {
            std::fprintf(stderr, "mtp_fixture_parity: skip (needs --gguf <a shard of the model> and --golden <the fixture's dir>)\n");
            return 0;
        }
        // one --gguf is enough: the model's shards expand from it (the engine passes the expanded set too)
        shards_ = strata::gguf_split_paths(shards_[0]);

        // ---- the golden: its manifest, its inputs
        if (!load_manifest()) {
            std::fprintf(stderr, "mtp_fixture_parity: %s/manifest.txt is missing its input rows or stages\n",
                         golden_dir_.c_str());
            return 1;
        }
        const ModelGeometry g = kCompiledGeometry;
        const int64_t N = g.n_embd, HC = g.hc, NH = g.n_head, HD = g.head_dim, NKV = g.n_head_kv;
        const int64_t HCN = HC * N, K = g.n_expert_used, NE = g.n_expert;
        std::vector<double> h_in = load_f64(golden_dir_ + "/input_h.f64", (size_t) HCN);
        if (h_in.size() != (size_t) HCN) {
            std::fprintf(stderr, "mtp_fixture_parity: input_h.f64 is missing or short\n");
            return 1;
        }
        std::vector<int32_t> toks = load_i32(golden_dir_ + "/input_tokens.i32", 2);
        if (toks.size() != 2) {
            std::fprintf(stderr, "mtp_fixture_parity: input_tokens.i32 is missing or short\n");
            return 1;
        }
        if (toks[0] != tokens_[0] || toks[1] != tokens_[1]) {
            std::fprintf(stderr, "mtp_fixture_parity: input_tokens.i32 and the manifest disagree\n");
            return 1;
        }

        // ---- the head's and the embedding's real vocabulary (the engine reads it from the file, not the geometry)
        int64_t n_vocab = 0;
        {
            try {
                strata::GgufModel model(shards_);
                size_t at = 0;
                const strata::TensorInfo* wo = model.find("output.weight", &at);
                if (wo == nullptr || wo->shape.size() != 2) {
                    std::fprintf(stderr, "mtp_fixture_parity: no output.weight in the shards\n");
                    return 1;
                }
                n_vocab = (int64_t) wo->shape[1];
            } catch (const std::exception& e) {
                std::fprintf(stderr, "mtp_fixture_parity: cannot read the shards: %s\n", e.what());
                return 1;
            }
        }

        std::fprintf(stderr, "mtp_fixture_parity: %s vs %s (tokens %d %d, pos0 %lld, tol %.3g)\n",
                     base_name(shards_[0]).c_str(), golden_dir_.c_str(), (int) toks[0], (int) toks[1],
                     (long long) pos0_, tol_);

        // ---- the production objects: the embedding table and the head from the file, the block through load_gguf
        strata::core::NativeEmbed embed;
        std::string err;
        if (!embed.load(shards_, g.n_embd, n_vocab, err)) {
            std::fprintf(stderr, "mtp_fixture_parity: native embed: %s\n", err.c_str());
            return 1;
        }
        set_native_embed(&embed);
        strata::core::NativeHead head;
        if (!head.load(shards_, g.n_embd, n_vocab, err)) {
            std::fprintf(stderr, "mtp_fixture_parity: native head: %s\n", err.c_str());
            return 1;
        }

        // the session the drafter's state borrows its rope table from: one QSA state, small, its own rope
        SessionState ss{};
        ss.k = (int) K;
        const int64_t kCells = 64;
        QsaState* qsa = new QsaState[1]();
        void* qarena = nullptr;
        if (cudaMalloc(&qarena, qsa_state_bytes(g, kCells, true, 0)) != cudaSuccess ||
            qsa_state_init(g, kCells, qarena, qsa[0], nullptr, 0) == 0) {
            std::fprintf(stderr, "mtp_fixture_parity: the session's QSA state does not fit\n");
            return 1;
        }
        ss.qsa_states = qsa;
        ss.qsa_ord0 = 0;

        // the two rows the drafter looks up by name; their values come from NativeEmbed / NativeHead
        WeightTable wt;
        WeightRef we;
        we.ne0 = g.n_embd;
        we.ne1 = n_vocab;
        wt.table_["token_embd.weight"] = we;
        WeightRef wo;
        wo.ne0 = g.n_embd;
        wo.ne1 = n_vocab;
        wt.table_["output.weight"] = wo;

        MtpDrafter mtp;
        constexpr int kMaxT = 4;
        if (!mtp.load_gguf(shards_, 40, g, ss, kMaxT, err, 0)) {
            std::fprintf(stderr, "mtp_fixture_parity: load_gguf: %s\n", err.c_str());
            return 1;
        }
        if (!mtp.bind(wt, &head, nullptr, err)) {
            std::fprintf(stderr, "mtp_fixture_parity: bind: %s\n", err.c_str());
            return 1;
        }
        cudaStream_t cs = mtp.cs_;

        // ---- the two steps, each: the fixture's inputs in, record_front + record_rest, every stage out
        int failures = 0, compared = 0;
        for (int step = 0; step < 2; ++step) {
            // the golden's stage names carry the step prefix (step0h_norm.f64); key them bare
            const std::string pfx = "step" + std::to_string(step);
            std::map<std::string, std::vector<double>> bl;
            for (const Stage& s : stages_)
                if (s.step == pfx) {
                    std::string n = s.name;
                    if (n.size() > pfx.size() && n.compare(0, pfx.size(), pfx) == 0) n = n.substr(pfx.size());
                    bl[n] = load_f64(golden_dir_ + "/" + s.name + ".f64", s.n);
                }

            // the inputs: step 0 from the golden's h, step 1 from step 0's residual (mtp_select's copy)
            if (step == 0) {
                std::vector<float> h32((size_t) HCN);
                for (size_t j = 0; j < h_in.size(); ++j) h32[j] = (float) h_in[j];
                (void) cudaMemcpyAsync(mtp.Rin_, h32.data(), (size_t) HCN * 4, cudaMemcpyHostToDevice, cs);
            } else {
                (void) cudaMemcpyAsync(mtp.Rin_, mtp.R_, (size_t) HCN * 4, cudaMemcpyDeviceToDevice, cs);
            }
            const int32_t tok = toks[(size_t) step];
            (void) cudaMemcpyAsync(mtp.tok_, &tok, 4, cudaMemcpyHostToDevice, cs);
            // the prefill's record shape: {cell, n_kv, page, width}, the position per head
            const int32_t rec[4] = {(int32_t) step, (int32_t) (step + 1), (int32_t) ((step + 1) / 4),
                                    (int32_t) (step + 1)};
            (void) cudaMemcpyAsync(mtp.step_, rec, sizeof(rec), cudaMemcpyHostToDevice, cs);
            std::vector<int32_t> pos((size_t) NH, (int32_t) (pos0_ + step));
            (void) cudaMemcpyAsync(mtp.pos_, pos.data(), (size_t) NH * 4, cudaMemcpyHostToDevice, cs);

            auto dv = [&](const void* p, int64_t n) {
                std::vector<float> v((size_t) n);
                (void) cudaMemcpy(v.data(), p, (size_t) n * 4, cudaMemcpyDeviceToHost);
                return v;
            };
            auto di = [&](const void* p, int64_t n) {
                std::vector<int32_t> v((size_t) n);
                (void) cudaMemcpy(v.data(), p, (size_t) n * 4, cudaMemcpyDeviceToHost);
                return v;
            };

            // front first, then rest - record_forward(1, 0) is the FULL layer (front + rest in one
            // call, mtp.cpp's step_row0 >= 0 branch), and the rest overwrites mixed_/xn_/R_ with the
            // FFN's, so the two halves are called apart to catch the front's stages
            if (!mtp.record_front(1, 0, cs, err)) {
                std::fprintf(stderr, "mtp_fixture_parity: step %d record_front: %s\n", step, err.c_str());
                return 1;
            }
            (void) cudaStreamSynchronize(cs);
            const std::vector<float> hn = dv(mtp.hn_, HCN), en = dv(mtp.en_, N), rf = dv(mtp.R_, HCN),
                                    xf = dv(mtp.xn_, HCN), mf = dv(mtp.mixed_, N), ij = dv(mtp.inj_, HC),
                                    kc = dv(mtp.kcur_, NKV * HD), vc = dv(mtp.vcur_, NKV * HD);

            if (!mtp.record_rest(0, cs, err)) {
                std::fprintf(stderr, "mtp_fixture_parity: step %d record_rest: %s\n", step, err.c_str());
                return 1;
            }
            (void) cudaStreamSynchronize(cs);
            const std::vector<float> qf = dv(mtp.qfull_, NH * 2 * HD), qc = dv(mtp.qcur_, NH * HD),
                                    a32 = dv(mtp.attn32_, NH * HD), bo = dv(mtp.bo_, N), xn = dv(mtp.xn_, HCN),
                                    mm = dv(mtp.mixed_, N), i2 = dv(mtp.inj2_, HC), lg = dv(mtp.logits_, NE),
                                    pt = dv(mtp.parts_, K * N), sh = dv(mtp.shared_, N), sg = dv(mtp.she_g_, 1),
                                    yy = dv(mtp.y_, N), rn = dv(mtp.R_, HCN), sm = dv(mtp.sample_, N),
                                    w = dv(mtp.w_, K);
            const std::vector<int32_t> ids = di(mtp.ids_, K);

            if (!dump_dir_.empty()) {   // every engine stage as raw float32, for CPU-side analysis
                std::filesystem::create_directories(dump_dir_);
                auto dump_f32 = [&](const std::string& name, const std::vector<float>& v) {
                    std::ofstream f(dump_dir_ + "/" + name, std::ios::binary);
                    f.write(reinterpret_cast<const char*>(v.data()), (std::streamsize)(v.size() * 4));
                };
                const std::string p = "step" + std::to_string(step);
                dump_f32(p + "h_norm.f32", hn);            dump_f32(p + "e_norm.f32", en);
                dump_f32(p + "eh_proj.f32", rf);           dump_f32(p + "attn_xn.f32", xf);
                dump_f32(p + "attn_mixed.f32", mf);        dump_f32(p + "attn_inject.f32", ij);
                dump_f32(p + "attn_k.f32", kc);            dump_f32(p + "attn_v.f32", vc);
                dump_f32(p + "attn_q_full.f32", qf);       dump_f32(p + "attn_q.f32", qc);
                dump_f32(p + "attn_ctx.f32", a32);         dump_f32(p + "attn_block_out.f32", bo);
                dump_f32(p + "ffn_xn.f32", xn);            dump_f32(p + "ffn_mixed.f32", mm);
                dump_f32(p + "ffn_inject.f32", i2);        dump_f32(p + "moe_logits.f32", lg);
                {
                    std::ofstream f(dump_dir_ + "/" + p + "moe_ids.i32", std::ios::binary);
                    f.write(reinterpret_cast<const char*>(ids.data()), (std::streamsize)(ids.size() * 4));
                }
                dump_f32(p + "moe_weights.f32", w);        dump_f32(p + "moe_parts.f32", pt);
                dump_f32(p + "moe_shared.f32", sh);        dump_f32(p + "moe_shared_gate.f32", sg);
                dump_f32(p + "ffn_block_out.f32", yy);     dump_f32(p + "h_next.f32", rn);
                dump_f32(p + "head_mixed.f32", sm);
            }

            // the two derived stages: the gate out of the q|gate rows, and the routed sum out of the parts
            std::vector<float> gate((size_t) NH * HD);
            for (int64_t h = 0; h < NH; ++h)
                for (int64_t d = 0; d < HD; ++d) gate[(size_t) (h * HD + d)] = qf[(size_t) (h * 2 * HD + HD + d)];
            std::vector<double> routed((size_t) N, 0.0);
            for (int64_t k = 0; k < K; ++k)
                for (int64_t d = 0; d < N; ++d)
                    routed[(size_t) d] += (double) w[(size_t) k] * (double) pt[(size_t) (k * N + d)];
            // the inject convention: the engine's inject_out holds the RAW projection (fused_gr.hpp:
            // "inject[c] = w_inject[c] . xn"), and every consumer divides - apply reads
            // 2*sigmoid(inj/hc), gr_write the same.  The fixture's hc_mix divides before it stores.
            // Same number, one division apart: compare the engine's over HC.
            std::vector<float> ij_s((size_t) HC), i2_s((size_t) HC);
            for (int64_t c = 0; c < HC; ++c) {
                ij_s[(size_t) c] = ij[(size_t) c] / (float) HC;
                i2_s[(size_t) c] = i2[(size_t) c] / (float) HC;
            }

            struct Row {
                std::string name;
                const std::vector<float>* e;
                const std::vector<double>* d;   // when the stage is computed on the host
                bool exact;
            };
            const std::vector<Row> rows = {
                {"h_norm", &hn, nullptr, false},          {"e_norm", &en, nullptr, false},
                {"eh_proj", &rf, nullptr, false},         {"attn_xn", &xf, nullptr, false},
                {"attn_q_full", &qf, nullptr, false},     {"attn_q", &qc, nullptr, false},
                {"attn_gate", &gate, nullptr, false},     {"attn_k", &kc, nullptr, false},
                {"attn_v", &vc, nullptr, false},          {"attn_ctx", &a32, nullptr, false},
                {"attn_mixed", &mf, nullptr, false},      {"attn_inject", &ij_s, nullptr, false},
                {"attn_block_out", &bo, nullptr, false},  {"ffn_xn", &xn, nullptr, false},
                {"ffn_mixed", &mm, nullptr, false},       {"ffn_inject", &i2_s, nullptr, false},
                {"ffn_block_out", &yy, nullptr, false},   {"moe_logits", &lg, nullptr, false},
                {"moe_ids", nullptr, nullptr, true},      {"moe_weights", &w, nullptr, false},
                {"moe_routed", nullptr, &routed, false},  {"moe_shared_gate", &sg, nullptr, false},
                {"moe_shared", &sh, nullptr, false},      {"h_next", &rn, nullptr, false},
                {"head_mixed", &sm, nullptr, false},
            };
            for (const Row& r : rows) {
                auto it = bl.find(r.name);
                if (it == bl.end()) {
                    std::fprintf(stderr, "step%d: %s: the golden has no such stage\n", step, r.name.c_str());
                    ++failures;
                    continue;
                }
                const std::vector<double> golden = it->second;
                double rel;
                if (r.exact) {   // the router's ids: the expert SET must be exact - that is the gate.
                    // The ORDER matters only down to a near-tie: two experts whose golden logits are
                    // within the measured numerical divergence may come out swapped (the reference
                    // run's step1: experts 142/227, 0.0089 apart in golden logits while the bf16
                    // router's logit noise reached 0.052 over a 2.43-wide range - a tie, not a bug;
                    // step0's ids match exactly).  A gap above 0.05 is not explainable by noise.
                    std::vector<int64_t> gs(golden.begin(), golden.end()), es(ids.begin(), ids.end());
                    std::sort(gs.begin(), gs.end());
                    std::sort(es.begin(), es.end());
                    rel = gs == es ? 0.0 : 1.0;
                    if (rel != 0.0) {
                        std::fprintf(stderr, "step%d: moe_ids: the expert SET differs\n  engine:", step);
                        for (int64_t v : es) std::fprintf(stderr, " %d", (int) v);
                        std::fprintf(stderr, "\n  golden:");
                        for (int64_t v : gs) std::fprintf(stderr, " %d", (int) v);
                        std::fprintf(stderr, "\n");
                    } else {
                        auto lit = bl.find("moe_logits");
                        const std::vector<double>& gl = lit != bl.end() ? lit->second : std::vector<double>{};
                        const bool have_gl = gl.size() == (size_t) NE;   // the logits blob, one per expert
                        for (size_t j = 0; j < ids.size() && j < golden.size(); ++j) {
                            const int64_t e = ids[j], gg = (int64_t) golden[j];
                            if (e == gg) continue;
                            const double gap = have_gl ? std::fabs(gl[(size_t) gg] - gl[(size_t) e]) : 0.0;
                            const bool tie = have_gl && gap <= 0.05;
                            std::fprintf(stderr,
                                         "step%d: moe_ids: position %zu: engine %d, golden %d - golden "
                                         "logit gap %.4f %s\n",
                                         step, j, (int) e, (int) gg, gap,
                                         tie ? "(near-tie, ok)" : "(TOO FAR - not a tie flip)");
                            if (!tie) rel = 1.0;
                        }
                    }
                } else if (r.d != nullptr) {
                    rel = rel_diff(golden, *r.d);
                } else {
                    rel = rel_diff(golden, *r.e);
                }
                if (rel < 0) {
                    std::fprintf(stderr, "step%d: %s: size mismatch\n", step, r.name.c_str());
                    ++failures;
                    continue;
                }
                const bool ok = rel <= tol_;
                std::fprintf(stderr, "step%d  %-18s n=%-6zu rel %.3e  %s\n", step, r.name.c_str(), golden.size(), rel,
                             ok ? "ok" : "FAIL");
                if (debug_) {   // the first four values of each side: zero, scaled, shifted or garbage reads differently
                    std::vector<double> ge;
                    const std::vector<double>* got = nullptr;
                    if (r.exact) {
                        ge.assign(ids.begin(), ids.end());
                        got = &ge;
                    } else if (r.d != nullptr) {
                        got = r.d;
                    }
                    std::fprintf(stderr, "        golden:");
                    for (size_t j = 0; j < 4 && j < golden.size(); ++j) std::fprintf(stderr, " %+.6e", golden[j]);
                    std::fprintf(stderr, "\n        engine:");
                    for (size_t j = 0; j < 4 && j < golden.size(); ++j)
                        std::fprintf(stderr, " %+.6e", got != nullptr ? (*got)[j] : (double)(*r.e)[j]);
                    std::fprintf(stderr, "\n");
                }
                ++compared;
                if (!ok) ++failures;
            }
            // the stages the engine does not materialize
            for (const char* s : {"attn_scores", "attn_p", "moe_p"})
                if (bl.count(s))
                    std::fprintf(stderr, "step%d  %-18s (not materialized by the engine - skipped)\n", step, s);
        }

        std::fprintf(stderr, "mtp_fixture_parity: %d stages compared, %d failures (tol %.3g)\n", compared, failures,
                     tol_);
        cudaFree(qarena);
        delete[] qsa;
        return failures == 0 ? 0 : 1;
    }
};

}  // namespace strata::core

int main(int argc, char** argv) { return strata::core::MtpFixtureParity::run(argc, argv); }