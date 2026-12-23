// tests/gemma4/attn_tc_test.cpp - step 3 (prefill rebuild): the TENSOR-CORE attention kernel
// (attn_fwd_tc - warp-per-row, online softmax) against the pair path's attn_fwd_f32.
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

#include <cmath>
#include <cstdint>
#include <cstdio>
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

    float *dq = nullptr, *dk = nullptr, *dv = nullptr;
    int32_t* dpos = nullptr;
    float *dout_a = nullptr, *dout_b = nullptr;
    ck_dev(cudaMalloc(&dq, q.size() * 4), "malloc q");
    ck_dev(cudaMalloc(&dk, k.size() * 4), "malloc k");
    ck_dev(cudaMalloc(&dv, v.size() * 4), "malloc v");
    ck_dev(cudaMalloc(&dpos, (size_t) n_tok * 4), "malloc pos");
    ck_dev(cudaMalloc(&dout_a, q.size() * 4), "malloc out a");
    ck_dev(cudaMalloc(&dout_b, q.size() * 4), "malloc out b");
    ck_dev(cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice), "upload q");
    ck_dev(cudaMemcpy(dk, k.data(), k.size() * 4, cudaMemcpyHostToDevice), "upload k");
    ck_dev(cudaMemcpy(dv, v.data(), v.size() * 4, cudaMemcpyHostToDevice), "upload v");
    ck_dev(cudaMemcpy(dpos, pos.data(), (size_t) n_tok * 4, cudaMemcpyHostToDevice), "upload pos");

    gk::attn_fwd_f32(dq, dk, dv, dout_a, dpos, (int) n_q, (int) n_kv, n_head, n_head_kv, head_dim,
                     window, 0, ring, nullptr);
    gk::attn_fwd_tc(dq, dk, dv, dout_b, dpos, (int) n_q, (int) n_kv, n_head, n_head_kv, head_dim,
                    window, 0, ring, nullptr);
    ck_dev(cudaDeviceSynchronize(), "launches");
    std::vector<float> a((size_t) n_q * head_dim), b(a.size());
    ck_dev(cudaMemcpy(a.data(), dout_a, a.size() * 4, cudaMemcpyDeviceToHost), "download a");
    ck_dev(cudaMemcpy(b.data(), dout_b, b.size() * 4, cudaMemcpyDeviceToHost), "download b");

    // the deviation: relative to each row's own scale, over every element of every row
    double worst_rel = 0.0;
    for (int64_t r = 0; r < n_q; ++r) {
        const int p = pos[r / n_head];
        const int lo = window > 0 ? std::max(0, p - window + 1) : 0;
        const bool empty = p < lo || p > (int) n_kv - 1;
        double scale = 0.0;
        for (int d = 0; d < head_dim; ++d) scale = std::max(scale, (double) std::fabs(a[(size_t) r * head_dim + d]));
        for (int d = 0; d < head_dim; ++d) {
            const double x = a[(size_t) r * head_dim + d], y = b[(size_t) r * head_dim + d];
            if (empty) {
                if (x != 0.0f || y != 0.0f) {
                    std::fprintf(stderr, "FAIL: %s - non-zero row %lld (empty range)\n", name,
                                 (long long) r);
                    ok = false;
                }
                continue;
            }
            const double rel = std::fabs(x - y) / std::max(scale, 1e-6);
            if (rel > worst_rel) worst_rel = rel;
        }
    }
    if (worst_rel > 1e-4) {
        std::fprintf(stderr, "FAIL: %s - relative deviation %.3e > 1e-4\n", name, worst_rel);
        ok = false;
    } else {
        std::printf("ok: attn_fwd_tc vs attn_fwd_f32 (%s, worst rel %.2e)\n", name, worst_rel);
    }
    (void) cudaFree(dq); (void) cudaFree(dk); (void) cudaFree(dv); (void) cudaFree(dpos);
    (void) cudaFree(dout_a); (void) cudaFree(dout_b);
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
    if (!ok) return 1;
    std::printf("attn_tc_test: the TC attention matches the pair path within 1e-4 relative\n");
    return 0;
}
