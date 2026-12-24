// tests/gemma4/attention_test.cpp - the Gemma 4 attention kernel (task 008:
// src/gemma4/gemma4_kernels.cuh's attn_fwd_f32) against a HOST-side attention reference.  The
// oracle's attention is INLINE in strata::gemma4::ref::block_forward (host_reference.hpp:357-382 -
// there is no standalone oracle attention function; recorded deviation), so ref_attention below
// mirrors that block LINE BY LINE - written FROM the oracle, never from the kernel - parameterized
// for the kernel's shapes: per-row position pos[t], the cache window [kv_start, kv_start + n_kv - 1],
// n_q rows.  Synthetic only: no model, no GGUF, bounded allocations; the biggest buffers are the
// window-eviction cases' K/V (n_kv 2048: ~8-17 MB each).
//
//   * random decode + prefill, BOTH layer classes at the real shapes (SWA: 16 q heads, 8 kv heads,
//     head_dim 256, window 1024; full: 16 q heads, 2 kv heads, head_dim 512, window 0) - kernel vs
//     ref_attention, gate 1e-5 relative OR 1e-6 absolute (the floor for the cancellation-zeros of a
//     spread-out weighted sum, like task 007).  Q/K are scaled to N(0, 0.0625): the oracle's own
//     f32 sequential dot (host_reference.hpp:370) then differs from the kernel's double-accumulated
//     one by ~1e-7 worst, inside the gate with margin.  At N(0, 0.25) (score std ~3) the oracle's
//     dot error alone is ~2e-6 - measured on the prefill-full cases, they failed the gate before
//     the scale was chosen - and at N(0, 1) (production-like score magnitudes) ~3e-5: the oracle's
//     f32 dot is the accuracy floor and NO kernel can match it closer (task 014's parity tolerance
//     has to live with that; noted in the report).
//   * window eviction: a K/V cache longer than the window (n_kv 2048, kv_start 100 > window start
//     477... the cache extends BEFORE the window) with a large-magnitude K/V at evicted positions:
//     the oracle mirror evicts them, a match proves zero weight (a leaked 1e6 V would dominate the
//     output); plus a hand-checkable exact case (Q = 0 -> uniform softmax, V[j] = j markers, the
//     window formula's off-by-ones move the mean by 0.5+).
//   * scale regression guard: a hand case at head_dim 512 where 1/sqrt(512) vs 1.0 flips a peaked
//     softmax into a 72/28 mix - the kernel must match the scale-1.0 reference AND visibly differ
//     from a 1/sqrt(512)-scaled one (guards the gemma4.cpp:11 f_attention_scale = 1.0 regression).
//   * GQA guard: K/V constant per kv head -> out[h] reads u_{h / (n_head/n_head_kv)} directly; the
//     DIVISION mapping (llama.cpp ggml-cpu/ops.cpp:8662,8725 rk2 = neq2/nek2, ik2 = iq2/rk2 -
//     consecutive q heads share a kv head) is asserted head by head; a MODULO kernel (the task-008
//     spec's wrong claim) gives out[h] = u_{h % n_head_kv} and fails the group assertions.
//   * degenerate: pos outside the cache -> zeros (the kernel's documented case); a one-entry cache
//     -> the single V row bitwise (p = 1).
//
// Needs a HIP device: without one the test exits 77 (ctest SKIP_RETURN_CODE 77, the repo's GPU-test
// pattern); a CPU-only configure does not register it at all (cmake/strata_gpu_engine.cmake).
//
//   build: cmake --build build-hip --target gemma4_attention_test
//   run:   ./build-hip/gemma4_attention_test

#include "gemma4_kernels.cuh"

#include "strata/gemma4/host_reference.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace ref = strata::gemma4::ref;
namespace gk = gemma4k;

namespace {

constexpr uint32_t kSeed = 20261222u;   // fixed seed: every vector below is reproducible
// Q/K ~ N(0, 0.0625): the score std lands ~0.8 (hd 512), where the ORACLE's own f32 sequential
// dot (host_reference.hpp:370) differs from the kernel's double-accumulated one by ~1e-7 worst -
// inside the gate with margin.  At N(0, 0.25) (score std ~3) the oracle's dot error alone is
// ~2e-6 and NO kernel can match it closer (measured: the prefill-full cases failed at 1.4-2.1e-6
// before this scale was chosen); at N(0, 1) - production-like score magnitudes - it is ~3e-5.
// The oracle's f32 dot is the accuracy floor; task 014's parity tolerance has to live with it
// (noted in the report).  V stays N(0, 1).
constexpr float kQkScale = 0.0625f;

int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-96s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

/// After a launch: the launch error itself (bad args, shared-memory size) and the kernel's run.
void lck(const char* what) {
    ck(cudaGetLastError(), what);
    ck(cudaDeviceSynchronize(), what);
}

/// The gate: 1e-5 relative OR 1e-6 absolute (the header note explains the floor).
bool close(double a, double b) {
    return std::fabs(a - b) <= 1e-5 * std::fabs(b) || std::fabs(a - b) <= 1e-6;
}

double max_rel(const float* a, const float* b, size_t n) {
    double w = 0;
    for (size_t i = 0; i < n; ++i)
        w = std::max(w, std::fabs((double) a[i] - (double) b[i]) /
                            std::max((double) std::fabs(b[i]), 1e-6));
    return w;
}

double max_abs(const float* a, const float* b, size_t n) {
    double w = 0;
    for (size_t i = 0; i < n; ++i) w = std::max(w, std::fabs((double) a[i] - (double) b[i]));
    return w;
}

bool all_close(const float* a, const float* b, size_t n) {
    for (size_t i = 0; i < n; ++i)
        if (!close(a[i], b[i])) return false;
    return true;
}

template <typename T>
T* dup(const std::vector<T>& h) {
    T* d = nullptr;
    ck(cudaMalloc(&d, h.size() * sizeof(T)), "cudaMalloc");
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "cudaMemcpy H2D");
    return d;
}

/// bf16 round-trip (the cache's storage since the WMMA commit): g4_f2b's rounding on the host,
/// back to f32.  The attention kernels read bf16 rows, so every reference below computes on the
/// SAME rounded values - the comparison stays the kernel's math, not the storage's rounding.
float b16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    u = (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
    u <<= 16;
    std::memcpy(&x, &u, 4);
    return x;
}

/// f32 rows -> the cache's bf16 bits on the device (g4_f2b's rounding, the upload shape).
uint16_t* dup_b16(const std::vector<float>& h) {
    std::vector<uint16_t> b(h.size());
    for (size_t i = 0; i < h.size(); ++i) {
        uint32_t u;
        std::memcpy(&u, &h[i], 4);
        b[i] = (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
    }
    return dup(b);
}

float* dzero(size_t n) {
    float* d = nullptr;
    ck(cudaMalloc(&d, n * sizeof(float)), "cudaMalloc");
    ck(cudaMemset(d, 0, n * sizeof(float)), "cudaMemset");
    return d;
}

std::vector<float> ddown(const float* d, size_t n) {
    std::vector<float> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost), "cudaMemcpy D2H");
    return h;
}

// --------------------------------------------------------------------------------------------
// the host-side attention reference: a line-by-line mirror of host_reference.hpp's block_forward
// attention block (:357-382), parameterized for the kernel's shapes
// --------------------------------------------------------------------------------------------

/// Mirrors block_forward:357-382 EXACTLY - same gqa division (:359, :363), same window formula
/// (:364, the oracle's `swa` flag <-> window > 0), same causal bound (j <= t <-> j <= p), same f32
/// sequential dot (:370), the oracle's OWN ref::softmax (:373 - max, f32 exp, double sum, f32 inv),
/// the same zero + j-ascending f32 weighted sum (:375-379).  The two parameterizations the kernel
/// adds (documented, not oracle changes): positions come from pos[t] instead of the token index
/// (the oracle's block always starts at position 0), and the attended range is clipped to the
/// cache [kv_start, kv_start + n_kv - 1] (the oracle's "cache" holds every position 0..t).
/// score_scale exists ONLY for the scale-regression guard below (a 1/sqrt(head_dim) reference the
/// guard asserts the kernel does NOT match); the oracle's scale is 1.0 and every other call uses
/// the default.  An empty range (hi < lo - the kernel's degenerate case, pos outside the cache)
/// writes zeros like the kernel; the oracle never hits it.
void ref_attention(const float* q, const float* k, const float* v, float* out, const int32_t* pos,
                   int n_q, int n_head, int n_head_kv, int head_dim, int window, int kv_start,
                   int n_kv, float score_scale = 1.0f) {
    const int64_t gqa = n_head / n_head_kv;   // :359 DIVISION (see the kernel header's citations)
    std::vector<float> scores((size_t) std::max(n_kv, 1) + 1);
    for (int row = 0; row < n_q; ++row) {
        const int t = row / n_head;
        const int h = row - t * n_head;
        const int64_t kv = h / gqa;                                          // :363
        const int64_t p = pos[t];
        const int64_t j0 = window > 0 ? std::max<int64_t>(0, p - (window - 1)) : 0;   // :364
        const int64_t lo = std::max(j0, (int64_t) kv_start);                 // the cache clip
        const int64_t hi = std::min(p, (int64_t) kv_start + n_kv - 1);
        float* ar = out + (size_t) row * head_dim;
        if (hi < lo) {   // the kernel's documented degenerate case; the oracle never hits it
            for (int d = 0; d < head_dim; ++d) ar[d] = 0.0f;
            continue;
        }
        const int64_t ns = hi - lo + 1;
        for (int64_t j = lo; j <= hi; ++j) {                                  // :366-372
            float acc = 0.0f;
            const float* qr = q + (size_t) row * head_dim;                    // :368
            const float* kr = k + ((size_t) (j - kv_start) * n_head_kv + kv) * head_dim;   // :369
            for (int64_t d = 0; d < head_dim; ++d) acc += qr[d] * kr[d];      // :370
            scores[(size_t) (j - lo)] = acc * score_scale;
        }
        ref::softmax(scores.data(), scores.data(), ns);                       // :373
        for (int d = 0; d < head_dim; ++d) ar[d] = 0.0f;                      // :375
        for (int64_t j = lo; j <= hi; ++j) {                                  // :376-380
            const float pj = scores[(size_t) (j - lo)];                       // :377
            const float* vr = v + ((size_t) (j - kv_start) * n_head_kv + kv) * head_dim;   // :378
            for (int d = 0; d < head_dim; ++d) ar[d] += pj * vr[d];           // :379
        }
    }
}

// --------------------------------------------------------------------------------------------
// random decode + prefill, both layer classes, vs ref_attention
// --------------------------------------------------------------------------------------------

/// One kernel-vs-reference case: n_q_tokens tokens (n_q = n_q_tokens * n_head rows) at the given
/// positions against a cache of n_kv slots starting at absolute position kv_start.
void run_random(const char* what, int n_head, int n_head_kv, int head_dim, int window, int n_kv,
                int kv_start, const std::vector<int32_t>& pos, int n_q_tokens, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd;
    const int n_q = n_q_tokens * n_head;
    std::vector<float> q((size_t) n_q * head_dim), k((size_t) n_kv * n_head_kv * head_dim);
    std::vector<float> v(k.size());
    for (auto& x : q) x = nd(rng) * kQkScale;
    for (auto& x : k) x = nd(rng) * kQkScale;
    for (auto& x : v) x = nd(rng);
    for (auto& x : k) x = b16(x);   // the cache stores bf16: the reference sees the rounded rows
    for (auto& x : v) x = b16(x);

    std::vector<float> want((size_t) n_q * head_dim);
    ref_attention(q.data(), k.data(), v.data(), want.data(), pos.data(), n_q, n_head, n_head_kv,
                  head_dim, window, kv_start, n_kv);

    float* dq = dup(q);
    uint16_t* dk = dup_b16(k);
    uint16_t* dv = dup_b16(v);
    int32_t* dpos = dup(pos);
    float* dout = dzero(q.size());
    gk::attn_fwd_f32(dq, dk, dv, dout, dpos, n_q, n_kv, n_head, n_head_kv, head_dim, window,
                     kv_start, 0, nullptr);
    lck(what);
    const std::vector<float> got = ddown(dout, q.size());
    check(all_close(got.data(), want.data(), q.size()), what);
    std::printf("    measured max rel %.3e (floored denom), max abs %.3e (gate 1e-5 / 1e-6)\n",
                max_rel(got.data(), want.data(), q.size()),
                max_abs(got.data(), want.data(), q.size()));
    ck(cudaFree(dq), "free");
    ck(cudaFree(dk), "free");
    ck(cudaFree(dv), "free");
    ck(cudaFree(dpos), "free");
    ck(cudaFree(dout), "free");
}

void test_random() {
    std::printf("random decode + prefill, both layer classes (vs the block_forward:357-382 mirror)\n");
    // the SWA class: 16 q heads, 8 kv heads, head_dim 256, window 1024 (task 003's geometry)
    run_random("decode SWA: 16/8/256 window 1024, cache [100, 2147], pos 1500 (attends [477, 1500])",
               16, 8, 256, 1024, 2048, 100, {1500}, 1, kSeed + 10);
    run_random("prefill SWA: 5 tokens pos {1500..1504}, same cache (window + cache-start clip)",
               16, 8, 256, 1024, 2048, 100, {1500, 1501, 1502, 1503, 1504}, 5, kSeed + 11);
    // the full-attention class: 16 q heads, 2 kv heads, head_dim 512, window 0 (full history)
    run_random("decode full: 16/2/512 window 0, cache [0, 2047], pos 1500 (attends [0, 1500])",
               16, 2, 512, 0, 2048, 0, {1500}, 1, kSeed + 12);
    run_random("prefill full: 4 tokens pos {100..103}, cache [0, 2047]",
               16, 2, 512, 0, 2048, 0, {100, 101, 102, 103}, 4, kSeed + 13);
    run_random("prefill full with kv_start 400: 3 tokens pos {500..502}, cache [400, 911]",
               16, 2, 512, 0, 512, 400, {500, 501, 502}, 3, kSeed + 14);
}

// --------------------------------------------------------------------------------------------
// window eviction: a cache LONGER than the window, kv_start before the window start
// --------------------------------------------------------------------------------------------

void test_window_eviction() {
    std::printf("window eviction (cache longer than the window; evicted positions get ZERO weight)\n");
    {   // The random case: SWA class, n_kv 2048, kv_start 100 (absolute [100, 2147]), pos 1500,
        // window 1024 -> the window starts at absolute 477 > kv_start, so cache indices [0, 376]
        // (absolute [100, 476]) are WINDOW-EVICTED.  A large-magnitude K (1e3) and V (1e6, +-
        // alternating so a leak is sign-visible) at two evicted indices: the oracle mirror evicts
        // them, so a kernel-vs-reference match proves zero weight - a leaked weight w moves the
        // output by ~w * 1e6, and the gate (1e-5) caps any leak at w < 1e-11.  A kernel that
        // ignored the window would put p ~ 1 on the evicted K (score ~1e3 against the ~1 scores
        // of the window) and output ~1e6.
        std::mt19937 rng(kSeed + 20);
        std::normal_distribution<float> nd;
        const int n_head = 16, n_head_kv = 8, head_dim = 256, window = 1024, n_kv = 2048, kv_start = 100;
        std::vector<int32_t> pos = {1500};
        std::vector<float> q((size_t) n_head * head_dim), k((size_t) n_kv * n_head_kv * head_dim);
        std::vector<float> v(k.size());
        for (auto& x : q) x = nd(rng) * kQkScale;
        for (auto& x : k) x = nd(rng) * kQkScale;
        for (auto& x : v) x = nd(rng);
        for (int j : {0, 188}) {   // both < 377 (the evicted region)
            for (int g = 0; g < n_head_kv; ++g)
                for (int d = 0; d < head_dim; ++d) {
                    k[((size_t) j * n_head_kv + g) * head_dim + d] = 1000.0f;
                    v[((size_t) j * n_head_kv + g) * head_dim + d] = ((d + g) & 1) ? -1e6f : 1e6f;
                }
        }
        for (auto& x : k) x = b16(x);   // the cache stores bf16 (the 1e3 / +-1e6 markers are exact)
        for (auto& x : v) x = b16(x);
        std::vector<float> want((size_t) n_head * head_dim);
        ref_attention(q.data(), k.data(), v.data(), want.data(), pos.data(), n_head, n_head,
                      n_head_kv, head_dim, window, kv_start, n_kv);
        float* dq = dup(q);
        uint16_t* dk = dup_b16(k);
        uint16_t* dv = dup_b16(v);
        int32_t* dpos = dup(pos);
        float* dout = dzero(q.size());
        gk::attn_fwd_f32(dq, dk, dv, dout, dpos, n_head, n_kv, n_head, n_head_kv, head_dim, window,
                         kv_start, 0, nullptr);
        lck("eviction random");
        const std::vector<float> got = ddown(dout, q.size());
        check(all_close(got.data(), want.data(), q.size()),
              "eviction: kernel == reference (evicted [100, 476] excluded, 1e6 V cannot leak)");
        double out_max = 0;
        for (float x : got) out_max = std::max(out_max, (double) std::fabs(x));
        check(out_max < 100.0, "eviction: max |out| < 100 (a leak of weight w shows as w * 1e6)");
        std::printf("    measured max rel %.3e, max abs %.3e, max |out| %.3e\n",
                    max_rel(got.data(), want.data(), q.size()),
                    max_abs(got.data(), want.data(), q.size()), out_max);
        ck(cudaFree(dq), "free");
        ck(cudaFree(dk), "free");
        ck(cudaFree(dv), "free");
        ck(cudaFree(dpos), "free");
        ck(cudaFree(dout), "free");
    }
    {   // The hand-checkable exact case: window 4, n_kv 8, kv_start 0, Q = 0 (every score 0 ->
        // uniform softmax), V[j][g][d] = j markers.  out[h] = mean(j0..pos), j0 = pos - window + 1:
        // pos 3 -> [0..3] -> 1.5; pos 4 -> [1..4] -> 2.5; pos 5 -> [2..5] -> 3.5; pos 7 -> [4..7]
        // -> 5.5.  All exact f32 (ns = 4 -> inv = 0.25, sums of quarter-integers).  A window
        // off-by-one (j0 = pos - window) moves every mean by -0.5; a causal slip (j <= pos + 1 or
        // j < pos) moves them too.
        const int n_head = 2, n_head_kv = 2, head_dim = 4, window = 4, n_kv = 8, kv_start = 0;
        const std::vector<int32_t> pos = {3, 4, 5, 7};
        std::vector<float> q((size_t) pos.size() * n_head * head_dim, 0.0f);
        std::vector<float> k((size_t) n_kv * n_head_kv * head_dim, 0.0f);
        std::vector<float> v((size_t) n_kv * n_head_kv * head_dim);
        for (int j = 0; j < n_kv; ++j)
            for (size_t i = 0; i < v.size() / n_kv; ++i)
                v[(size_t) j * (v.size() / n_kv) + i] = (float) j;
        const double want[4] = {1.5, 2.5, 3.5, 5.5};
        float* dq = dup(q);
        uint16_t* dk = dup_b16(k);
        uint16_t* dv = dup_b16(v);
        int32_t* dpos = dup(pos);
        float* dout = dzero(q.size());
        gk::attn_fwd_f32(dq, dk, dv, dout, dpos, (int) (pos.size() * n_head), n_kv, n_head,
                         n_head_kv, head_dim, window, kv_start, 0, nullptr);
        lck("eviction hand window");
        const std::vector<float> got = ddown(dout, q.size());
        bool ok = true;
        for (int t = 0; t < 4; ++t)
            for (int h = 0; h < n_head; ++h)
                for (int d = 0; d < head_dim; ++d)
                    ok &= (got[(size_t) t * n_head * head_dim + (size_t) h * head_dim + d] == (float) want[t]);
        check(ok, "hand: Q=0 uniform, V[j]=j: means 1.5 / 2.5 / 3.5 / 5.5 for pos 3/4/5/7, window 4 (bitwise)");
        ck(cudaFree(dq), "free");
        ck(cudaFree(dk), "free");
        ck(cudaFree(dv), "free");
        ck(cudaFree(dpos), "free");
        ck(cudaFree(dout), "free");
    }
}

// --------------------------------------------------------------------------------------------
// the GQA guard: the DIVISION mapping, read out directly
// --------------------------------------------------------------------------------------------

void test_gqa_guard() {
    std::printf("GQA guard (the DIVISION mapping h / (n_head/n_head_kv), read out directly)\n");
    for (int variant = 0; variant < 2; ++variant) {
        // Both real class shapes.  K/V CONSTANT over the cache per kv head (K[j][g] = c_g, V[j][g]
        // = u_g for every j): every attended score is the same, the softmax is uniform and the
        // weights sum to 1, so out[h] = u_{h / gqa} exactly (up to f32 rounding) - the mapping is
        // readable head by head.  pos 7 -> ns = 8 -> inv = 0.125 exact.
        const int n_head = 16;
        const int n_head_kv = variant ? 2 : 8;
        const int head_dim = variant ? 512 : 256;
        const int window = variant ? 0 : 1024;
        const int n_kv = 64, kv_start = 0;
        const std::vector<int32_t> pos = {7};
        const char* what = variant ? "GQA full class: 16 q / 2 kv (gqa 8)" : "GQA SWA class: 16 q / 8 kv (gqa 2)";

        std::mt19937 rng(kSeed + 30 + variant);
        std::normal_distribution<float> nd;
        std::vector<float> q((size_t) n_head * head_dim);
        for (auto& x : q) x = nd(rng) * kQkScale;
        std::vector<float> c((size_t) n_head_kv * head_dim), u((size_t) n_head_kv * head_dim);
        for (auto& x : c) x = nd(rng);
        for (auto& x : u) x = nd(rng);
        for (auto& x : c) x = b16(x);   // the cache stores bf16: the mapping check's u is the
        for (auto& x : u) x = b16(x);   // rounded one (k / v are built from these)
        std::vector<float> k((size_t) n_kv * n_head_kv * head_dim), v(k.size());
        for (int j = 0; j < n_kv; ++j)
            for (int g = 0; g < n_head_kv; ++g)
                for (int d = 0; d < head_dim; ++d) {
                    k[((size_t) j * n_head_kv + g) * head_dim + d] = c[(size_t) g * head_dim + d];
                    v[((size_t) j * n_head_kv + g) * head_dim + d] = u[(size_t) g * head_dim + d];
                }

        float* dq = dup(q);
        uint16_t* dk = dup_b16(k);
        uint16_t* dv = dup_b16(v);
        int32_t* dpos = dup(pos);
        float* dout = dzero(q.size());
        gk::attn_fwd_f32(dq, dk, dv, dout, dpos, n_head, n_kv, n_head, n_head_kv, head_dim, window,
                         kv_start, 0, nullptr);
        lck(what);
        const std::vector<float> got = ddown(dout, q.size());

        // (1) the mapping itself: out[h] == u_{h / gqa} for every h (the DIVISION target)
        bool mapping = true;
        for (int h = 0; h < n_head; ++h) {
            const int kv = h / (n_head / n_head_kv);   // DIVISION
            for (int d = 0; d < head_dim; ++d)
                mapping &= close(got[(size_t) h * head_dim + d], u[(size_t) kv * head_dim + d]);
        }
        check(mapping, std::string(what) + ": out[h] == u_{h/gqa} for all 16 heads");
        // (2) the group structure that separates DIVISION from MODULO: consecutive heads share a
        // kv head (out[h] == out[h+1] for even h), and a group boundary changes the kv head.  A
        // MODULO kernel gives out[h] = u_{h % n_head_kv}: for 16/8 that is u_0..u_7 (out[0] !=
        // out[1]); for 16/2 it alternates u_0, u_1 (heads 0..7 would NOT all read u_0).
        const int gqa = n_head / n_head_kv;
        bool groups = true;
        double pair_max = 0, boundary_max = 0;
        for (int h = 0; h + 1 < n_head; h += 2) {
            for (int d = 0; d < head_dim; ++d)
                pair_max = std::max(pair_max, (double) std::fabs(got[(size_t) h * head_dim + d] -
                                                                 got[(size_t) (h + 1) * head_dim + d]));
        }
        groups &= pair_max <= 1e-6;
        for (int g = 0; g + 1 < n_head / gqa; ++g) {   // across a group boundary
            const int h1 = (g + 1) * gqa - 1;         // the last head of group g ...
            for (int d = 0; d < head_dim; ++d)
                boundary_max = std::max(boundary_max, (double) std::fabs(got[(size_t) h1 * head_dim + d] -
                                                                         got[(size_t) (h1 + 1) * head_dim + d]));
        }
        groups &= boundary_max > 0.5;   // distinct random u_g: the boundary jump is O(1)
        check(groups, std::string(what) + ": pairs (h, h+1) equal, group boundaries differ (modulo fails here)");
        std::printf("    measured: pair max diff %.3e (<= 1e-6), boundary max diff %.3e (> 0.5)\n",
                    pair_max, boundary_max);
        ck(cudaFree(dq), "free");
        ck(cudaFree(dk), "free");
        ck(cudaFree(dv), "free");
        ck(cudaFree(dpos), "free");
        ck(cudaFree(dout), "free");
    }
}

// --------------------------------------------------------------------------------------------
// the scale regression guard: 1/sqrt(512) vs 1.0, hand case at head_dim 512
// --------------------------------------------------------------------------------------------

void test_scale_guard() {
    std::printf("scale guard (score scale 1.0, gemma4.cpp:11 - NOT 1/sqrt(head_dim))\n");
    // head_dim 512, one head, n_kv 2, kv_start 0, pos 1, window 0.  q = ones (score 512 against
    // k0 = ones, 512 * c against k1 = c * ones with c = 489.4/512): the score gap is 22.6.  At the
    // oracle's scale 1.0 the softmax is peaked (p0 = 1 - 1.5e-10 -> f32 1.0): out ~ v0 = 10.  At
    // 1/sqrt(512) the scores are [22.6, 21.7] and p0 = 0.72: out ~ 4.4 - a VISIBLY different mix.
    // v0 = 10 * ones, v1 = -10 * ones.  A kernel that applied 1/sqrt(512) matches the scaled
    // reference and fails BOTH checks below.
    const int head_dim = 512, n_kv = 2;
    std::vector<float> q(head_dim, 1.0f);
    std::vector<float> k((size_t) n_kv * head_dim);
    const float c = 489.4f / 512.0f;
    std::fill(k.begin(), k.begin() + head_dim, 1.0f);
    std::fill(k.begin() + head_dim, k.end(), c);
    std::vector<float> v((size_t) n_kv * head_dim);
    std::fill(v.begin(), v.begin() + head_dim, 10.0f);
    std::fill(v.begin() + head_dim, v.end(), -10.0f);
    for (auto& x : k) x = b16(x);   // the cache stores bf16: c's rounding is in both references
    const std::vector<int32_t> pos = {1};

    std::vector<float> ref1((size_t) head_dim), refs((size_t) head_dim);
    ref_attention(q.data(), k.data(), v.data(), ref1.data(), pos.data(), 1, 1, 1, head_dim, 0, 0, n_kv);
    ref_attention(q.data(), k.data(), v.data(), refs.data(), pos.data(), 1, 1, 1, head_dim, 0, 0, n_kv,
                  1.0f / std::sqrt((float) head_dim));

    float* dq = dup(q);
    uint16_t* dk = dup_b16(k);
    uint16_t* dv = dup_b16(v);
    int32_t* dpos = dup(pos);
    float* dout = dzero(q.size());
    gk::attn_fwd_f32(dq, dk, dv, dout, dpos, 1, n_kv, 1, 1, head_dim, 0, 0, 0, nullptr);
    lck("scale guard");
    const std::vector<float> got = ddown(dout, q.size());
    check(all_close(got.data(), ref1.data(), q.size()),
          "kernel == the scale-1.0 reference (out ~ 10: the peaked softmax)");
    const double gap = max_abs(got.data(), refs.data(), q.size());
    check(gap > 1.0, "kernel visibly != the 1/sqrt(512)-scaled reference (out ~ 4.4 there)");
    std::printf("    kernel[0] = %.6f, scale-1.0 ref[0] = %.6f, 1/sqrt(512) ref[0] = %.6f (gap %.3f > 1.0)\n",
                got[0], ref1[0], refs[0], gap);
    ck(cudaFree(dq), "free");
    ck(cudaFree(dk), "free");
    ck(cudaFree(dv), "free");
    ck(cudaFree(dpos), "free");
    ck(cudaFree(dout), "free");
}

// --------------------------------------------------------------------------------------------
// degenerate shapes: pos outside the cache, a one-entry cache
// --------------------------------------------------------------------------------------------

void test_degenerate() {
    std::printf("degenerate shapes (the kernel's documented cases)\n");
    {   // pos outside the cache -> zeros: pos 50 < kv_start 100 (before the cache) and pos 5000
        // with window 1024 (the window starts at 3977, past the cache end 2147).
        const int n_head = 4, n_head_kv = 2, head_dim = 8, n_kv = 64, kv_start = 100;
        const std::vector<int32_t> pos = {50, 5000};
        std::mt19937 rng(kSeed + 40);
        std::normal_distribution<float> nd;
        std::vector<float> q((size_t) pos.size() * n_head * head_dim), k((size_t) n_kv * n_head_kv * head_dim);
        std::vector<float> v(k.size());
        for (auto& x : q) x = nd(rng);
        for (auto& x : k) x = nd(rng);
        for (auto& x : v) x = nd(rng);
        for (auto& x : k) x = b16(x);   // the cache stores bf16
        for (auto& x : v) x = b16(x);
        float* dq = dup(q);
        uint16_t* dk = dup_b16(k);
        uint16_t* dv = dup_b16(v);
        int32_t* dpos = dup(pos);
        float* dout = dzero(q.size());
        gk::attn_fwd_f32(dq, dk, dv, dout, dpos, (int) (pos.size() * n_head), n_kv, n_head,
                         n_head_kv, head_dim, 1024, kv_start, 0, nullptr);
        lck("degenerate outside-cache");
        const std::vector<float> got = ddown(dout, q.size());
        bool zeros = true;
        for (float x : got) zeros &= (x == 0.0f);
        check(zeros, "pos 50 < kv_start 100 and pos 5000 past the cache: zeros, no read of k/v");
        ck(cudaFree(dq), "free");
        ck(cudaFree(dk), "free");
        ck(cudaFree(dv), "free");
        ck(cudaFree(dpos), "free");
        ck(cudaFree(dout), "free");
    }
    {   // a one-entry cache: n_kv 1, kv_start 9, pos 9 -> the single key, p = 1 exactly, out = V[0]
        // bitwise.  The causal edge: a kernel attending one key too many (or scaling the single
        // weight) fails here.
        const int n_head = 2, n_head_kv = 2, head_dim = 8;
        const std::vector<int32_t> pos = {9};
        std::mt19937 rng(kSeed + 41);
        std::normal_distribution<float> nd;
        std::vector<float> q((size_t) n_head * head_dim), k((size_t) head_dim * n_head_kv), v(k.size());
        for (auto& x : q) x = nd(rng);
        for (auto& x : k) x = nd(rng);
        for (auto& x : v) x = nd(rng);
        for (auto& x : k) x = b16(x);   // the cache stores bf16
        for (auto& x : v) x = b16(x);
        float* dq = dup(q);
        uint16_t* dk = dup_b16(k);
        uint16_t* dv = dup_b16(v);
        int32_t* dpos = dup(pos);
        float* dout = dzero(q.size());
        gk::attn_fwd_f32(dq, dk, dv, dout, dpos, n_head, 1, n_head, n_head_kv, head_dim, 0, 9, 0, nullptr);
        lck("degenerate single key");
        const std::vector<float> got = ddown(dout, q.size());
        bool same = true;
        for (int h = 0; h < n_head; ++h)
            for (int d = 0; d < head_dim; ++d)
                same &= (got[(size_t) h * head_dim + d] == v[(size_t) h * head_dim + d]);
        check(same, "one-entry cache at pos == kv_start: out == V[0] bitwise (p = 1)");
        ck(cudaFree(dq), "free");
        ck(cudaFree(dk), "free");
        ck(cudaFree(dv), "free");
        ck(cudaFree(dpos), "free");
        ck(cudaFree(dout), "free");
    }
}

}  // namespace

int main() {
    int ndev = 0;
    const cudaError_t e = cudaGetDeviceCount(&ndev);
    if (e != cudaSuccess || ndev <= 0) {
        std::printf("gemma4_attention_test: SKIPPED - no HIP device (%s)\n",
                    e == cudaSuccess ? "device count 0" : cudaGetErrorString(e));
        return 77;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess)
        std::printf("gemma4 attention vs the block_forward:357-382 mirror (device: %s)\n", prop.name);
    test_random();
    test_window_eviction();
    test_gqa_guard();
    test_scale_guard();
    test_degenerate();
    std::printf(g_fail ? "FAILED (%d)\n" : "ALL PASSED\n", g_fail);
    return g_fail ? 1 : 0;
}
