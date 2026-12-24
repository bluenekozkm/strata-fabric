// tests/gemma4/attn_tc_test.cpp - step 3 (prefill rebuild): the TENSOR-CORE attention kernel
// (attn_fwd_tc - warp-per-row, online softmax) against the pair path's attn_fwd_f32, and the
// hybrid (k8v4: int8 K + rotated q4 V) cache through all three read paths (f32 / tc / wmma).
//
// NOT a bitwise test: the two kernels reassociate the softmax differently (the pair path's
// two-pass form vs the TC path's online rescale) and the pair path's block_dot accumulates its
// products in DOUBLE while the TC path's warp dot stays f32.  The contract this test pins is the
// SHAPE and the ACCURACY: same layout contract (q/k/v/out indexing, per-row lo/hi, window/ring
// semantics, zero rows), and the deviation bounded well under what the FP16 steps already allow -
// a relative error below 1e-4 on every row (measured: ~1e-6, the reassociation's noise).
//
// Synthetic only: no model, no GGUF.  Needs a HIP device: without one the test exits 77.
//
//   build: cmake --build build-hip --target gemma4_attn_tc_test
//   run:   ./build-hip/gemma4_attn_tc_test

#include "gemma4_kernels.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace gk = gemma4k;

namespace {

void ck_dev(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "FAIL: %s (%s)\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

/// One case: random q/k/v, both kernels, bounded-deviation compare.  The cache layout is
/// k[(phys * n_head_kv + kvh) * head_dim + d]; kv_start 0 (the chunk's own cache, as in
/// block_forward_batch); rows whose range is empty must come out zero from BOTH kernels.
void run_case(const char* name, int n_tok, int n_head, int n_head_kv, int head_dim, int window,
              bool ring_on, std::mt19937& rng, bool& ok) {
    std::normal_distribution<float> nx(0.0f, 1.0f);
    const int64_t n_q = (int64_t) n_tok * n_head;
    const int64_t n_kv = n_tok;                       // one cache row per token (kv_start 0)
    std::vector<float> q((size_t) n_q * head_dim), k((size_t) n_kv * n_head_kv * head_dim),
        v(k.size());
    for (float& x : q) x = nx(rng);
    for (float& x : k) x = nx(rng);
    for (float& x : v) x = nx(rng);
    std::vector<int32_t> pos((size_t) n_tok);
    for (int t = 0; t < n_tok; ++t) pos[t] = t;       // positions 0..n_tok-1 (SWA windows bite)
    const int ring = ring_on ? 64 : 0;                // a ring SMALLER than the chunk: the modulo bites

    // the cache stores bf16: both kernels read the SAME rounded rows, so the comparison stays
    // kernel-vs-kernel (g4_f2b's rounding on the host)
    std::vector<uint16_t> kb(k.size()), vb(v.size());
    for (size_t i = 0; i < kb.size(); ++i) {
        uint32_t u;
        std::memcpy(&u, &k[i], 4);
        kb[i] = (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
    }
    for (size_t i = 0; i < vb.size(); ++i) {
        uint32_t u;
        std::memcpy(&u, &v[i], 4);
        vb[i] = (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
    }

    float *dq = nullptr;
    uint16_t *dk = nullptr, *dv = nullptr;
    int32_t* dpos = nullptr;
    float *dout_a = nullptr, *dout_b = nullptr, *dout_c = nullptr;
    ck_dev(cudaMalloc(&dq, q.size() * 4), "malloc q");
    ck_dev(cudaMalloc(&dk, kb.size() * 2), "malloc k");
    ck_dev(cudaMalloc(&dv, vb.size() * 2), "malloc v");
    ck_dev(cudaMalloc(&dpos, (size_t) n_tok * 4), "malloc pos");
    ck_dev(cudaMalloc(&dout_a, q.size() * 4), "malloc out a");
    ck_dev(cudaMalloc(&dout_b, q.size() * 4), "malloc out b");
    ck_dev(cudaMalloc(&dout_c, q.size() * 4), "malloc out c");
    ck_dev(cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice), "upload q");
    ck_dev(cudaMemcpy(dk, kb.data(), kb.size() * 2, cudaMemcpyHostToDevice), "upload k");
    ck_dev(cudaMemcpy(dv, vb.data(), vb.size() * 2, cudaMemcpyHostToDevice), "upload v");
    ck_dev(cudaMemcpy(dpos, pos.data(), (size_t) n_tok * 4, cudaMemcpyHostToDevice), "upload pos");

    gk::attn_fwd_f32(dq, dk, dv, dout_a, dpos, (int) n_q, (int) n_kv, n_head, n_head_kv, head_dim,
                     window, 0, ring, nullptr);
    gk::attn_fwd_tc(dq, dk, dv, dout_b, dpos, (int) n_q, (int) n_kv, n_head, n_head_kv, head_dim,
                    window, 0, ring, nullptr);
    gk::attn_fwd_wmma(dq, dk, dv, dout_c, dpos, (int) n_q, (int) n_kv, n_head, n_head_kv, head_dim,
                      window, 0, ring, nullptr);
    ck_dev(cudaDeviceSynchronize(), "launches");
    std::vector<float> a((size_t) n_q * head_dim), b(a.size()), c(a.size());
    ck_dev(cudaMemcpy(a.data(), dout_a, a.size() * 4, cudaMemcpyDeviceToHost), "download a");
    ck_dev(cudaMemcpy(b.data(), dout_b, b.size() * 4, cudaMemcpyDeviceToHost), "download b");
    ck_dev(cudaMemcpy(c.data(), dout_c, a.size() * 4, cudaMemcpyDeviceToHost), "download c");

    // the deviation: relative to each row's own scale, over every element of every row.  The
    // WMMA path additionally rounds its operands (Q, K, V, P) to bf16 for the matrix cores - on
    // the SAME cache the pair path reads, so what is left is that rounding's deviation, not a
    // different input.  It is LARGE by design: the Q rounding shifts the scores, and at this
    // test's scale-1.0 softmax (scores ~ N(0, head_dim), near-argmax weights) a shift of ~0.03
    // reweights the tail rows' mixtures enough to reach ~1e-1 on the worst of 4096 rows (a host
    // sim of the exact pipeline reproduces it; keeping P f32 shows the shift, not the P rounding,
    // is the source).  The gate is STRUCTURAL: a broken staging or layout deviates by ~1.
    double worst_rel = 0.0, worst_wmma = 0.0;
    for (int64_t r = 0; r < n_q; ++r) {
        const int p = pos[r / n_head];
        const int lo = window > 0 ? std::max(0, p - window + 1) : 0;
        const bool empty = p < lo || p > (int) n_kv - 1;
        double scale = 0.0;
        for (int d = 0; d < head_dim; ++d) scale = std::max(scale, (double) std::fabs(a[(size_t) r * head_dim + d]));
        for (int d = 0; d < head_dim; ++d) {
            const double x = a[(size_t) r * head_dim + d], y = b[(size_t) r * head_dim + d];
            const double z = c[(size_t) r * head_dim + d];
            if (empty) {
                if (x != 0.0f || y != 0.0f || z != 0.0f) {
                    std::fprintf(stderr, "FAIL: %s - non-zero row %lld (empty range)\n", name,
                                 (long long) r);
                    ok = false;
                }
                continue;
            }
            const double den = std::max(scale, 1e-6);
            worst_rel = std::max(worst_rel, std::fabs(x - y) / den);
            worst_wmma = std::max(worst_wmma, std::fabs(x - z) / den);
        }
    }
    if (worst_rel > 1e-4 || worst_wmma > 0.25) {
        std::fprintf(stderr, "FAIL: %s - tc dev %.3e > 1e-4, wmma dev %.3e > 0.25\n", name,
                     worst_rel, worst_wmma);
        ok = false;
    } else {
        std::printf("ok: attn_fwd_tc %.2e / attn_fwd_wmma %.2e vs attn_fwd_f32 (%s)\n", worst_rel,
                    worst_wmma, name);
    }
    (void) cudaFree(dq); (void) cudaFree(dk); (void) cudaFree(dv); (void) cudaFree(dpos);
    (void) cudaFree(dout_a); (void) cudaFree(dout_b); (void) cudaFree(dout_c);
}

/// The hybrid (k8v4) case: the production cache shape (int8 K + rotated q4 V) filled by the
/// engine's own kv_write append, then the three read paths on the SAME view - attn_fwd_f32
/// (dequantises the pool on its read, un-rotates in-kernel), attn_fwd_tc (the q4 V branch + the
/// post-pass un-rotate) and attn_fwd_wmma (q4 staging + the post-pass un-rotate).  All three
/// consume the same dequantised values - the WMMA path rounds them to bf16 on the store (the
/// documented deviation of its FP16 operands) - so they must agree within the reassociation
/// tolerance; a missing dequant or a missing un-rotate shows up as a rotated row, orders of
/// magnitude outside it.  The engine's batch contract: kv_start 0, n_kv up to the chunk's last
/// position, the per-row lo/hi reading each row's window.
void run_hybrid_case(const char* name, int n_tok, int n_head, int n_head_kv, int head_dim,
                     int window, std::mt19937& rng, bool& ok) {
    std::normal_distribution<float> nx(0.0f, 1.0f);
    const int64_t n_q = (int64_t) n_tok * n_head;
    const size_t row = (size_t) n_head_kv * head_dim;   // one position's K (and V) row

    strata::gemma4::Gemma4Geometry g;
    g.n_layers = 1;
    g.n_head = n_head;
    g.n_head_kv = {n_head_kv};
    g.head_dim = {head_dim};
    g.n_rot = {head_dim};
    g.is_swa = {window > 0};
    g.rope_base = {1e4};
    g.sliding_window = window;
    g.rms_eps = 1e-5;
    g.n_expert = 128;
    g.n_expert_used = 8;
    g.final_logit_softcap = 0;
    g.n_vocab = 256;
    g.n_ctx = n_tok;
    gk::Gemma4KvCache kv;
    if (!kv.open(g, n_tok, 0, gk::KvFormat::Hybrid)) {
        std::fprintf(stderr, "FAIL: %s - cache open failed\n", name);
        ok = false;
        return;
    }

    std::vector<float> k_all((size_t) n_tok * row), v_all(k_all.size());
    for (float& x : k_all) x = nx(rng);
    for (float& x : v_all) x = nx(rng);

    // the fill: the engine's append, chunked at the ring size (two positions of one launch
    // sharing a ring slot would race; the last chunk's write is the one that settles)
    float* dk = nullptr;
    float* dv = nullptr;
    int32_t* dpos = nullptr;
    ck_dev(cudaMalloc(&dk, k_all.size() * sizeof(float)), "malloc K scratch");
    ck_dev(cudaMalloc(&dv, v_all.size() * sizeof(float)), "malloc V scratch");
    ck_dev(cudaMalloc(&dpos, (size_t) n_tok * sizeof(int32_t)), "malloc pos");
    ck_dev(cudaMemcpy(dk, k_all.data(), k_all.size() * sizeof(float), cudaMemcpyHostToDevice),
           "H2D K");
    ck_dev(cudaMemcpy(dv, v_all.data(), v_all.size() * sizeof(float), cudaMemcpyHostToDevice),
           "H2D V");
    std::vector<int32_t> pos((size_t) n_tok);
    for (int t = 0; t < n_tok; ++t) pos[t] = t;
    ck_dev(cudaMemcpy(dpos, pos.data(), (size_t) n_tok * sizeof(int32_t), cudaMemcpyHostToDevice),
           "H2D pos");
    const int ring = (int) kv.dev_ring[0];
    const int64_t chunk = ring > 0 ? ring : n_tok;
    for (int64_t c0 = 0; c0 < n_tok; c0 += chunk) {
        const int64_t n_c = std::min<int64_t>(chunk, n_tok - c0);
        gk::kv_write(dk + (size_t) c0 * row, dv + (size_t) c0 * row, kv.write_view(0), dpos + c0,
                     (int) row, (int) row, (int) n_c, nullptr);
        ck_dev(cudaDeviceSynchronize(), "cache writes settled");
    }

    std::vector<float> q((size_t) n_q * head_dim);
    for (float& x : q) x = nx(rng);
    float* dq = nullptr;
    float *dout_a = nullptr, *dout_b = nullptr, *dout_c = nullptr;
    ck_dev(cudaMalloc(&dq, q.size() * 4), "malloc q");
    ck_dev(cudaMalloc(&dout_a, q.size() * 4), "malloc out a");
    ck_dev(cudaMalloc(&dout_b, q.size() * 4), "malloc out b");
    ck_dev(cudaMalloc(&dout_c, q.size() * 4), "malloc out c");
    ck_dev(cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice), "upload q");

    const gk::KvView kvv = kv.view(0, n_tok - 1);
    gk::attn_fwd_f32(dq, kvv, dout_a, dpos, (int) n_q, n_tok, n_head, n_head_kv, head_dim, window,
                     0, ring, nullptr);
    gk::attn_fwd_tc(dq, kvv, dout_b, dpos, (int) n_q, n_tok, n_head, n_head_kv, head_dim, window,
                    0, ring, nullptr);
    gk::attn_fwd_wmma(dq, kvv, dout_c, dpos, (int) n_q, n_tok, n_head, n_head_kv, head_dim, window,
                      0, ring, nullptr);
    ck_dev(cudaDeviceSynchronize(), "hybrid launches");

    std::vector<float> a((size_t) n_q * head_dim), b(a.size()), c(a.size());
    ck_dev(cudaMemcpy(a.data(), dout_a, a.size() * 4, cudaMemcpyDeviceToHost), "download a");
    ck_dev(cudaMemcpy(b.data(), dout_b, a.size() * 4, cudaMemcpyDeviceToHost), "download b");
    ck_dev(cudaMemcpy(c.data(), dout_c, a.size() * 4, cudaMemcpyDeviceToHost), "download c");

    // the deviation against the pair path: relative to each row's own scale, every element
    double worst_tc = 0.0, worst_wmma = 0.0;
    for (int64_t r = 0; r < n_q; ++r) {
        double scale = 0.0;
        for (int d = 0; d < head_dim; ++d)
            scale = std::max(scale, (double) std::fabs(a[(size_t) r * head_dim + d]));
        for (int d = 0; d < head_dim; ++d) {
            const double x = a[(size_t) r * head_dim + d];
            worst_tc = std::max(worst_tc, std::fabs(x - b[(size_t) r * head_dim + d]) /
                                              std::max(scale, 1e-6));
            worst_wmma = std::max(worst_wmma, std::fabs(x - c[(size_t) r * head_dim + d]) /
                                                  std::max(scale, 1e-6));
        }
    }
    // the pair path and the warp-per-row kernel read the SAME f32-dequantised values: only the
    // softmax reassociation differs.  The WMMA path additionally rounds its operands (Q, K, the
    // dequantised V) to bf16 for the matrix cores - the same deviation class the bf16 cases
    // above measure (the Q rounding's score shift dominates; see their comment).  Both gates are
    // structural: a missing dequant or a missing un-rotate shows up as a rotated / wrong-scale
    // row, an order of magnitude outside them.
    if (worst_tc > 1e-4 || worst_wmma > 0.25) {
        std::fprintf(stderr, "FAIL: %s - tc dev %.3e > 1e-4, wmma dev %.3e > 0.25\n", name,
                     worst_tc, worst_wmma);
        ok = false;
    } else {
        std::printf("ok: hybrid (%s, tc dev %.2e, wmma dev %.2e)\n", name, worst_tc, worst_wmma);
    }
    kv.close();
    (void) cudaFree(dk); (void) cudaFree(dv); (void) cudaFree(dpos); (void) cudaFree(dq);
    (void) cudaFree(dout_a); (void) cudaFree(dout_b); (void) cudaFree(dout_c);
}

/// The split-KV (flash-decoding) case: DECODE's shape - ONE query token (n_q = n_head rows) -
/// through the hybrid (k8v4) cache.  The workspace call runs k_attn_split_tc + k_attn_merge_tc
/// instead of the 2-block unsplit launch.  Gates: split vs the pair path within 1e-4 (the TC
/// path's own gate - the chunk-then-merge reassociation is the same class), and split vs the
/// unsplit TC kernel within 1e-4 (the same values in a different summation order).
/// pos_mode: 0 the query sits at the last position (the long-range case); 1 the query sits past
/// the cache - no kernel treats that as empty (the contract clamps hi to the cache's last cell),
/// so all three still compute a mixture and the deviation gates apply; 2 an EMPTY range the
/// split path really walks - an SWA window plus a far position puts lo past hi (the kernels'
/// empty rule), every chunk comes back empty and all three must write zeros (the merge's
/// all-empty branch, reachable only through the split path).
void run_split_case(const char* name, int n_tok, int n_head, int n_head_kv, int head_dim,
                    int window, int pos_mode, std::mt19937& rng, bool& ok) {
    std::normal_distribution<float> nx(0.0f, 1.0f);
    const int64_t n_q = n_head;                         // one decode token
    const size_t row = (size_t) n_head_kv * head_dim;

    strata::gemma4::Gemma4Geometry g;
    g.n_layers = 1;
    g.n_head = n_head;
    g.n_head_kv = {n_head_kv};
    g.head_dim = {head_dim};
    g.n_rot = {head_dim};
    g.is_swa = {window > 0};
    g.rope_base = {1e4};
    g.sliding_window = window;
    g.rms_eps = 1e-5;
    g.n_expert = 128;
    g.n_expert_used = 8;
    g.final_logit_softcap = 0;
    g.n_vocab = 256;
    g.n_ctx = n_tok;
    gk::Gemma4KvCache kv;
    if (!kv.open(g, n_tok, 0, gk::KvFormat::Hybrid)) {
        std::fprintf(stderr, "FAIL: %s - cache open failed\n", name);
        ok = false;
        return;
    }

    std::vector<float> k_all((size_t) n_tok * row), v_all(k_all.size());
    for (float& x : k_all) x = nx(rng);
    for (float& x : v_all) x = nx(rng);
    float* dk = nullptr;
    float* dv = nullptr;
    ck_dev(cudaMalloc(&dk, k_all.size() * sizeof(float)), "malloc K scratch");
    ck_dev(cudaMalloc(&dv, v_all.size() * sizeof(float)), "malloc V scratch");
    std::vector<int32_t> pos((size_t) n_tok);
    for (int t = 0; t < n_tok; ++t) pos[t] = t;
    int32_t* dpos = nullptr;
    ck_dev(cudaMalloc(&dpos, (size_t) n_tok * sizeof(int32_t)), "malloc pos");
    ck_dev(cudaMemcpy(dk, k_all.data(), k_all.size() * sizeof(float), cudaMemcpyHostToDevice),
           "H2D K");
    ck_dev(cudaMemcpy(dv, v_all.data(), v_all.size() * sizeof(float), cudaMemcpyHostToDevice),
           "H2D V");
    ck_dev(cudaMemcpy(dpos, pos.data(), (size_t) n_tok * sizeof(int32_t), cudaMemcpyHostToDevice),
           "H2D pos");
    const int ring = (int) kv.dev_ring[0];
    const int64_t chunk = ring > 0 ? ring : n_tok;
    for (int64_t c0 = 0; c0 < n_tok; c0 += chunk) {
        const int64_t n_c = std::min<int64_t>(chunk, n_tok - c0);
        gk::kv_write(dk + (size_t) c0 * row, dv + (size_t) c0 * row, kv.write_view(0), dpos + c0,
                     (int) row, (int) row, (int) n_c, nullptr);
        ck_dev(cudaDeviceSynchronize(), "cache writes settled");
    }

    std::vector<float> q((size_t) n_q * head_dim);
    for (float& x : q) x = nx(rng);
    // mode 2's position puts the row's window start past the cache's last cell (the empty rule)
    const int32_t qpos = pos_mode == 0   ? (int32_t) (n_tok - 1)
                        : pos_mode == 1 ? (int32_t) (n_tok + 7)
                                        : (int32_t) (n_tok + 872);
    // the query's own position lives in a 1-element device array (the cache's dpos above holds
    // the fill positions 0..n_tok-1, a different thing)
    int32_t* dqp = nullptr;
    ck_dev(cudaMalloc(&dqp, sizeof(int32_t)), "malloc q pos");
    ck_dev(cudaMemcpy(dqp, &qpos, sizeof(int32_t), cudaMemcpyHostToDevice), "H2D q pos");
    float* dq = nullptr;
    ck_dev(cudaMalloc(&dq, q.size() * 4), "malloc q");
    ck_dev(cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice), "upload q");
    float *dout_a = nullptr, *dout_b = nullptr, *dout_c = nullptr, *dpart = nullptr;
    ck_dev(cudaMalloc(&dout_a, q.size() * 4), "malloc out a");
    ck_dev(cudaMalloc(&dout_b, q.size() * 4), "malloc out b");
    ck_dev(cudaMalloc(&dout_c, q.size() * 4), "malloc out c");
    const int ws_pairs = (int) n_q * gk::kSplitMaxChunks;
    ck_dev(cudaMalloc((void**) &dpart, (size_t) ws_pairs * (head_dim + 4) * 4), "malloc split ws");

    const gk::KvView kvv = kv.view(0, n_tok - 1);
    gk::attn_fwd_f32(dq, kvv, dout_a, dqp, (int) n_q, n_tok, n_head, n_head_kv, head_dim, window,
                     0, ring, nullptr);
    gk::attn_fwd_tc(dq, kvv, dout_b, dqp, (int) n_q, n_tok, n_head, n_head_kv, head_dim, window,
                    0, ring, nullptr);
    gk::attn_fwd_tc(dq, kvv, dout_c, dqp, (int) n_q, n_tok, n_head, n_head_kv, head_dim, window,
                    0, ring, nullptr, dpart, head_dim + 4, ws_pairs);
    ck_dev(cudaDeviceSynchronize(), "split launches");

    std::vector<float> a((size_t) n_q * head_dim), b(a.size()), c(a.size());
    ck_dev(cudaMemcpy(a.data(), dout_a, a.size() * 4, cudaMemcpyDeviceToHost), "download a");
    ck_dev(cudaMemcpy(b.data(), dout_b, a.size() * 4, cudaMemcpyDeviceToHost), "download b");
    ck_dev(cudaMemcpy(c.data(), dout_c, a.size() * 4, cudaMemcpyDeviceToHost), "download c");

    double worst_pair = 0.0, worst_unsplit = 0.0;
    for (int64_t r = 0; r < n_q; ++r) {
        double scale = 0.0;
        for (int d = 0; d < head_dim; ++d)
            scale = std::max(scale, (double) std::fabs(a[(size_t) r * head_dim + d]));
        for (int d = 0; d < head_dim; ++d) {
            const double x = a[(size_t) r * head_dim + d];
            const double y = c[(size_t) r * head_dim + d];
            const double z = b[(size_t) r * head_dim + d];
            if (pos_mode == 2) {
                if (x != 0.0 || y != 0.0 || z != 0.0) {
                    std::fprintf(stderr, "FAIL: %s - non-zero row %lld (empty range)\n", name,
                                 (long long) r);
                    ok = false;
                }
                continue;
            }
            const double den = std::max(scale, 1e-6);
            worst_pair = std::max(worst_pair, std::fabs(x - y) / den);
            worst_unsplit = std::max(worst_unsplit, std::fabs(y - z) / den);
        }
    }
    if (worst_pair > 1e-4 || worst_unsplit > 1e-4) {
        std::fprintf(stderr, "FAIL: %s - split-vs-pair %.3e, split-vs-unsplit %.3e (gate 1e-4)\n",
                     name, worst_pair, worst_unsplit);
        ok = false;
    } else {
        std::printf("ok: split-KV %.2e vs attn_fwd_f32 / %.2e vs unsplit tc (%s)\n", worst_pair,
                    worst_unsplit, name);
    }
    kv.close();
    (void) cudaFree(dk); (void) cudaFree(dv); (void) cudaFree(dpos); (void) cudaFree(dqp);
    (void) cudaFree(dq); (void) cudaFree(dout_a); (void) cudaFree(dout_b); (void) cudaFree(dout_c);
    (void) cudaFree(dpart);
}

}  // namespace

int main() {
    int dev = 0;
    if (cudaGetDeviceCount(&dev) != cudaSuccess || dev == 0) {
        std::printf("no HIP device: SKIP\n");
        return 77;
    }
    std::mt19937 rng(20261223);
    bool ok = true;
    // the production shapes (GEO: head_dim_full 512 / kv_heads_full 2; head_dim_swa 256 /
    // kv_heads_swa 8; window 1024) plus a ring-cache variant of each
    run_case("full 512, 16:2, linear", 256, 16, 2, 512, 0, false, rng, ok);
    run_case("full 512, 16:2, ring", 256, 16, 2, 512, 0, true, rng, ok);
    run_case("swa 256, 16:8, window 1024, linear", 256, 16, 8, 256, 1024, false, rng, ok);
    run_case("swa 256, 16:8, window 1024, ring", 256, 16, 8, 256, 1024, true, rng, ok);
    // a long full-history range (the three-pass cap's territory) and a tiny chunk
    run_case("full 512, 16:2, 4096 tokens", 4096, 16, 2, 512, 0, true, rng, ok);
    run_case("swa 256, 16:8, 3 tokens", 3, 16, 8, 256, 1024, false, rng, ok);
    // the hybrid (k8v4) cache - int8 K + rotated q4 V - through all three read paths, on the
    // production shapes (WMMA takes 512:16:2 and 256:16:8) plus a tiny chunk
    run_hybrid_case("hybrid full 512, 16:2", 128, 16, 2, 512, 0, rng, ok);
    run_hybrid_case("hybrid swa 256, 16:8, window 64", 128, 16, 8, 256, 64, rng, ok);
    run_hybrid_case("hybrid full 512, 16:2, 3 tokens", 3, 16, 2, 512, 0, rng, ok);
    // split-KV (flash-decoding): decode's shape - one query token - over long ranges (the
    // unsplit kernel's 2-block territory), an out-of-cache position (the contract clamps hi to
    // the cache's last cell), and an empty range walked by the split path (zeros)
    run_split_case("split decode full 512, 16:2, 2048 ctx", 2048, 16, 2, 512, 0, 0, rng, ok);
    run_split_case("split decode swa 256, 16:8, window 64, 512 ctx", 512, 16, 8, 256, 64, 0, rng,
                   ok);
    run_split_case("split decode swa 256, 16:8, window 1024, 2048 ctx", 2048, 16, 8, 256, 1024, 0,
                   rng, ok);
    run_split_case("split decode full 512, 16:2, out-of-cache position (clamped)", 128, 16, 2, 512,
                   0, 1, rng, ok);
    run_split_case("split decode swa 256, 16:8, empty range -> zeros", 128, 16, 8, 256, 64, 2, rng,
                   ok);
    if (!ok) return 1;
    std::printf("attn_tc_test: the TC attention matches the pair path within 1e-4 relative\n");
    return 0;
}
