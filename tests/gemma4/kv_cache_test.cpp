// tests/gemma4/kv_cache_test.cpp - the Gemma 4 KV cache (task 013: src/gemma4/kv_cache.hpp) with
// the attention kernel's additive `ring` parameter (gemma4_kernels.cuh).  The ring is the crux: a
// wrong physical slot ((kv_start + j) % ring) silently reads stale KV and the model still produces
// plausible tokens, so this test pins the mapping against the SAME host reference as
// gemma4_attention_test - ref_attention below is a copy of that file's mirror of
// host_reference.hpp's block_forward:357-382 attention block (written FROM the oracle, never from
// the kernel).  Synthetic only: no model, no GGUF, bounded allocations (the biggest buffers are the
// real-shape test's: ~1100 positions x 8 kv heads x 256 floats ~ 9 MB).
//
//   * ring eviction (window 8, NOT 1024 - the same code path, fast): 20 positions written into a
//     ring cache via Gemma4KvCache::write, then attn_fwd_f32 at position 19 with ring = 8 - the
//     attended set must be positions 12..19 (the last 8).  A large marker (K 1e3, V +-1e6
//     alternating) at the evicted position 5 must contribute ZERO weight: kernel == reference
//     (gate 1e-5 / 1e-6) AND max |out| < 100 (a leaked 1e6 shows as w * 1e6).  A control run with
//     window 0 over a LINEAR cache proves the marker's magnitude is real: there it dominates
//     (max |out| ~ 1e6).  NOTE: with ring == n_kv every physical row holds an attended position
//     (the ring's last writer for a slot is always inside the window), so the marker's zero weight
//     is enforced by the attended range + the reference gate + the |out| guard, not by a stale row.
//   * hand-checkable exact case: Q = 0, K = 0 (uniform softmax), V[q] = q markers - pos 19 -> the
//     mean of 12..19 = 15.5 (bitwise: n_kv 8, inv = 0.125 exact); pos 7 -> mean(0..7) = 3.5
//     (bitwise); pos 4 -> mean(0..4) = 2.0 (gate; n_kv 5 < ring 8 - a kernel reading unwritten
//     rows gets 1.25 instead).  A window off-by-one moves every mean by 0.5+.
//   * full history: a full layer (ring = 0) with ctx rows, 20 positions written, attend at 19 -
//     all 20 present (kernel == reference, plus the exact mean 9.5).
//   * the pipeline at every position: for each pos 0..19 of the small ring, write position p
//     (the engine's order - write, then attend), then attn_args -> kernel -> reference must match
//     (the boundaries pos = window - 1 and pos = window included).
//   * kernel + cache together at the REAL shapes, both classes: SWA (16 q / 8 kv / head_dim 256 /
//     window 1024) and full (16 q / 2 kv / head_dim 512 / window 0), a decode (n_q = n_head) after
//     the ring wrapped (1100 positions written, attend at 1099 -> [76, 1099]) and a prefill chunk
//     (n_q = n_tokens x n_head) before the wrap; plus a read-back of a wrapped row (row 5 holds
//     position 1029) pinning write()'s slot mapping.
//   * slot() mapping + bytes(): SWA wraps (pos % rows), full is linear; the byte count is exact.
//
// Needs a HIP device: without one the test exits 77 (ctest SKIP_RETURN_CODE 77, the repo's GPU-test
// pattern).
//
//   build: cmake --build build-hip --target gemma4_kv_cache_test
//   run:   ./build-hip/gemma4_kv_cache_test

#include "gemma4_kernels.cuh"
#include "kv_cache.hpp"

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

constexpr uint32_t kSeed = 20261223u;   // fixed seed: every vector below is reproducible
// Q/K ~ N(0, 0.0625): attention_test.cpp's measured scale - the oracle's f32 sequential dot then
// differs from the kernel's double-accumulated one by ~1e-7 worst, inside the 1e-5 / 1e-6 gate.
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

/// The gate: 1e-5 relative OR 1e-6 absolute (attention_test.cpp's, the oracle's f32 dot is the
/// accuracy floor).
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

/// g4_f2b's rounding on the host: the cache stores bf16 rows, so every reference below computes
/// on the SAME rounded values - the comparison stays the kernel's math, not the storage's.
uint16_t f2b_host(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

/// Round a host K/V array to bf16 in place (the cache's storage rounding).
void round_b16(std::vector<float>& h) {
    for (float& x : h) {
        uint32_t u;
        std::memcpy(&u, &x, 4);
        u = (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
        u <<= 16;
        std::memcpy(&x, &u, 4);
    }
}

// --------------------------------------------------------------------------------------------
// the host-side attention reference: attention_test.cpp's copy of the block_forward:357-382
// mirror (written FROM the oracle, never from the kernel) - kept line-for-line so the two tests
// gate the kernel against the same semantics
// --------------------------------------------------------------------------------------------

/// Mirrors block_forward:357-382 EXACTLY - same gqa division (:359, :363), same window formula
/// (:364), same causal bound (j <= p), same f32 sequential dot (:370), the oracle's OWN
/// ref::softmax (:373), the same zero + j-ascending f32 weighted sum (:375-379).  The attended
/// range is clipped to the cache [kv_start, kv_start + n_kv - 1] (the oracle's cache holds every
/// position 0..t); an empty range (hi < lo) writes zeros like the kernel.
void ref_attention(const float* q, const float* k, const float* v, float* out, const int32_t* pos,
                   int n_q, int n_head, int n_head_kv, int head_dim, int window, int kv_start,
                   int n_kv) {
    const int64_t gqa = n_head / n_head_kv;   // :359 DIVISION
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
        if (hi < lo) {
            for (int d = 0; d < head_dim; ++d) ar[d] = 0.0f;
            continue;
        }
        const int64_t ns = hi - lo + 1;
        for (int64_t j = lo; j <= hi; ++j) {                                  // :366-372
            float acc = 0.0f;
            const float* qr = q + (size_t) row * head_dim;                    // :368
            const float* kr = k + ((size_t) (j - kv_start) * n_head_kv + kv) * head_dim;   // :369
            for (int64_t d = 0; d < head_dim; ++d) acc += qr[d] * kr[d];      // :370
            scores[(size_t) (j - lo)] = acc;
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
// synthetic geometries + cache filling
// --------------------------------------------------------------------------------------------

/// The small test geometry: layer 0 SWA (2 kv heads, head_dim 8, the test's window), layer 1
/// full (same widths).  gqa = 2.
strata::gemma4::Gemma4Geometry small_geom(int64_t window, int64_t ctx) {
    strata::gemma4::Gemma4Geometry g;
    g.n_layers = 2;
    g.n_head = 4;
    g.n_head_kv = {2, 2};
    g.head_dim = {8, 8};
    g.n_rot = {8, 8};
    g.is_swa = {true, false};
    g.rope_base = {1e4, 1e6};
    g.sliding_window = window;
    g.rms_eps = 1e-5;
    g.n_expert = 128;
    g.n_expert_used = 8;
    g.final_logit_softcap = 0;
    g.n_vocab = 256;
    g.n_ctx = ctx;
    return g;
}

/// The real shapes (task 003's geometry): layer 0 SWA (16 q / 8 kv / head_dim 256, window 1024),
/// layer 1 full (16 q / 2 kv / head_dim 512).
strata::gemma4::Gemma4Geometry real_geom(int64_t ctx) {
    strata::gemma4::Gemma4Geometry g;
    g.n_layers = 2;
    g.n_head = 16;
    g.n_head_kv = {8, 2};
    g.head_dim = {256, 512};
    g.n_rot = {256, 512};
    g.is_swa = {true, false};
    g.rope_base = {1e4, 1e6};
    g.sliding_window = 1024;
    g.rms_eps = 1e-5;
    g.n_expert = 128;
    g.n_expert_used = 8;
    g.final_logit_softcap = 0;
    g.n_vocab = 262144;
    g.n_ctx = ctx;
    return g;
}

/// Write positions q_lo..q_hi (absolute; the [q][nkv*hd] host arrays are indexed by q) into the
/// cache's layer l - one kv.write per position, then a device sync so the rows are settled before
/// any read.  The engine's order: position q is written before it is attended, so a test attends
/// position p only after writing 0..p (attending a position whose ring rows were overwritten by
/// later writes is not a scenario the engine ever creates).
void fill_cache(gk::Gemma4KvCache& kv, int64_t l, int64_t q_lo, int64_t q_hi, const float* k_all,
                const float* v_all, int64_t nkv, int64_t hd) {
    const size_t row = (size_t) nkv * hd;
    const int64_t n_pos = q_hi - q_lo + 1;
    float* dk = nullptr;
    float* dv = nullptr;
    int32_t* dpos = nullptr;
    ck(cudaMalloc(&dk, (size_t) n_pos * row * sizeof(float)), "cudaMalloc K scratch");
    ck(cudaMalloc(&dv, (size_t) n_pos * row * sizeof(float)), "cudaMalloc V scratch");
    ck(cudaMalloc(&dpos, (size_t) n_pos * sizeof(int32_t)), "cudaMalloc pos");
    ck(cudaMemcpy(dk, k_all + (size_t) q_lo * row, (size_t) n_pos * row * sizeof(float),
                  cudaMemcpyHostToDevice), "H2D K");
    ck(cudaMemcpy(dv, v_all + (size_t) q_lo * row, (size_t) n_pos * row * sizeof(float),
                  cudaMemcpyHostToDevice), "H2D V");
    std::vector<int32_t> pos((size_t) n_pos);
    for (int64_t i = 0; i < n_pos; ++i) pos[(size_t) i] = (int32_t) (q_lo + i);
    ck(cudaMemcpy(dpos, pos.data(), (size_t) n_pos * sizeof(int32_t), cudaMemcpyHostToDevice),
       "H2D pos");
    // the engine's write: the cache's own view (the device ring + the host cold copy when the
    // layer streams), the f32 rows landing as the cache's storage format.  ONE launch per chunk
    // of at most `ring` positions: two positions of one launch sharing a ring slot would race
    // (the blocks run concurrently, no order between them - the engine's chunks never do, a
    // chunk is at most the ring), so the fill chunks at the ring size and syncs between chunks -
    // the last chunk's write to a shared slot is the one that settles, as the engine's order does.
    const int64_t ring = kv.dev_ring[(size_t) l];
    const int64_t chunk = ring > 0 ? ring : n_pos;
    for (int64_t c0 = 0; c0 < n_pos; c0 += chunk) {
        const int64_t n_c = std::min<int64_t>(chunk, n_pos - c0);
        gk::kv_write(dk + (size_t) c0 * row, dv + (size_t) c0 * row, kv.write_view(l),
                     dpos + c0, (int) row, (int) row, (int) n_c, nullptr);
        ck(cudaDeviceSynchronize(), "cache writes settled");
    }
    ck(cudaFree(dk), "free K scratch");
    ck(cudaFree(dv), "free V scratch");
    ck(cudaFree(dpos), "free pos scratch");
}

/// The host K/V for a cache index range [q_lo, q_hi] gathered LINEARLY (the reference's layout):
/// slot j <-> absolute position q_lo + j.
void gather(const std::vector<float>& src, std::vector<float>& dst, int64_t q_lo, int64_t q_hi,
            size_t row) {
    dst.resize((size_t) (q_hi - q_lo + 1) * row);
    for (int64_t q = q_lo; q <= q_hi; ++q)
        for (size_t i = 0; i < row; ++i)
            dst[(size_t) (q - q_lo) * row + i] = src[(size_t) q * row + i];
}

// --------------------------------------------------------------------------------------------
// slot() mapping, rows, bytes, attn_args edges
// --------------------------------------------------------------------------------------------

void test_slot_mapping() {
    std::printf("slot() mapping + rows + bytes (small geometry: SWA ring 8, full 20 rows)\n");
    const strata::gemma4::Gemma4Geometry g = small_geom(8, 20);
    gk::Gemma4KvCache kv;
    check(kv.open(g, 20), "open");
    check(kv.rows[0] == 8 && kv.rows[1] == 20, "rows: SWA = window 8, full = ctx 20");
    // SWA wraps; full is linear
    const int64_t pos[] = {0, 1, 7, 8, 9, 15, 16, 19, 25};
    bool wrap = true, linear = true;
    for (int64_t p : pos) {
        wrap &= kv.slot(0, p) == p % 8;
        linear &= kv.slot(1, p) == p;
    }
    check(wrap, "slot(0, p) == p % 8 (p = 0..25: 0,1,7,0,1,7,0,3,1)");
    check(linear, "slot(1, p) == p (linear)");
    // bytes: bf16 rows - layer 0 = 8 rows * 16 * 2 B * 2 (K+V) = 512; layer 1 = 20 * 16 * 2 * 2 = 1280
    check(kv.bytes() == 512 + 1280, "bytes() == 1792 (bf16 rows, exact)");
    // attn_args edges: the derivation in kv_cache.hpp - (kv_start, n_kv, ring)
    struct Edge { int64_t p; int kv_start, n_kv, ring; };
    const Edge edges[] = {
        {0, 0, 1, 8}, {6, 0, 7, 8}, {7, 0, 8, 8},   // before / first fill of the ring
        {8, 1, 8, 8}, {15, 8, 8, 8}, {19, 12, 8, 8},  // wrapped: position p - 8 .. p
    };
    bool swa_ok = true;
    for (const Edge& e : edges) {
        int ks = -1, nk = -1, rg = -1;
        kv.attn_args(0, e.p, &ks, &nk, &rg);
        swa_ok &= ks == e.kv_start && nk == e.n_kv && rg == e.ring;
    }
    check(swa_ok, "attn_args SWA edges: pos 0/6/7/8/15/19 -> (0,1,8)/(0,7,8)/(0,8,8)/(1,8,8)/(8,8,8)/(12,8,8)");
    bool full_ok = true;
    for (int64_t p : {0, 19, 25}) {
        int ks = -1, nk = -1, rg = -1;
        kv.attn_args(1, p, &ks, &nk, &rg);
        full_ok &= ks == 0 && nk == p + 1 && rg == 0;
    }
    check(full_ok, "attn_args full: (0, pos+1, 0)");
    kv.close();
    check(kv.k.empty() && kv.v.empty(), "close() releases the buffers");
}

// --------------------------------------------------------------------------------------------
// the ring crux: eviction at window 8, 20 positions written
// --------------------------------------------------------------------------------------------

void test_ring_eviction() {
    std::printf("ring eviction (window 8, 20 positions written; the attended set at pos 19 is 12..19)\n");
    const int n_head = 4, n_head_kv = 2, head_dim = 8, window = 8;
    const int64_t n_pos = 20;
    const size_t row = (size_t) n_head_kv * head_dim;

    std::mt19937 rng(kSeed);
    std::normal_distribution<float> nd;
    std::vector<float> k_all((size_t) n_pos * row), v_all(k_all.size());
    for (auto& x : k_all) x = nd(rng) * kQkScale;
    for (auto& x : v_all) x = nd(rng);
    round_b16(k_all);   // the cache stores bf16: the reference sees the rounded rows
    round_b16(v_all);
    // the marker at the EVICTED position 5: K 1e3 (a huge score), V +-1e6 alternating (a leak is
    // sign-visible) - attention_test's eviction guard's magnitudes.
    for (int g = 0; g < n_head_kv; ++g)
        for (int d = 0; d < head_dim; ++d) {
            k_all[(size_t) 5 * row + (size_t) g * head_dim + d] = 1000.0f;
            v_all[(size_t) 5 * row + (size_t) g * head_dim + d] = ((d + g) & 1) ? -1e6f : 1e6f;
        }

    const strata::gemma4::Gemma4Geometry g = small_geom(window, 20);
    gk::Gemma4KvCache kv;
    check(kv.open(g, 20), "open (SWA ring 8, full 20)");
    fill_cache(kv, 0, 0, n_pos - 1, k_all.data(), v_all.data(), n_head_kv, head_dim);

    std::vector<float> q((size_t) n_head * head_dim);
    for (auto& x : q) x = nd(rng) * kQkScale;
    const std::vector<int32_t> pos = {19};

    // the reference: the LINEAR cache of the attended positions 12..19 (the true data - the
    // marker's row was overwritten by position 13's write, the ring's own eviction)
    std::vector<float> ek, ev;
    gather(k_all, ek, 12, 19, row);
    gather(v_all, ev, 12, 19, row);
    std::vector<float> want((size_t) n_head * head_dim);
    ref_attention(q.data(), ek.data(), ev.data(), want.data(), pos.data(), n_head, n_head,
                  n_head_kv, head_dim, window, 12, 8);

    int kv_start = -1, n_kv = -1, ring = -1;
    kv.attn_args(0, 19, &kv_start, &n_kv, &ring);
    check(kv_start == 12 && n_kv == 8 && ring == 8, "attn_args(0, 19) = (12, 8, 8)");

    float* dq = dup(q);
    int32_t* dpos = dup(pos);
    float* dout = dzero(q.size());
    gk::attn_fwd_f32(dq, (const uint16_t*) kv.k[0], (const uint16_t*) kv.v[0], dout, dpos, n_head, n_kv, n_head, n_head_kv, head_dim,
                     window, kv_start, ring, nullptr);
    lck("ring eviction");
    const std::vector<float> got = ddown(dout, q.size());
    check(all_close(got.data(), want.data(), q.size()),
          "kernel == reference: the attended set is 12..19 (the ring's last 8)");
    double out_max = 0;
    for (float x : got) out_max = std::max(out_max, (double) std::fabs(x));
    check(out_max < 100.0, "the evicted marker contributes zero weight (max |out| < 100)");
    std::printf("    measured max rel %.3e, max abs %.3e, max |out| %.3e\n",
                max_rel(got.data(), want.data(), q.size()), max_abs(got.data(), want.data(), q.size()),
                out_max);
    ck(cudaFree(dout), "free");

    // the control: the same marker over a LINEAR cache with window 0 (no eviction) - there it
    // MUST dominate (a leaked marker is not a hypothetical): max |out| ~ 1e6.  (dq/dpos stay
    // alive here: the control reuses them.)
    {
        // the control's cache is bf16 too (k_all / v_all already hold the rounded values)
        std::vector<uint16_t> kcb(k_all.size()), vcb(v_all.size());
        for (size_t i = 0; i < k_all.size(); ++i) kcb[i] = f2b_host(k_all[i]);
        for (size_t i = 0; i < v_all.size(); ++i) vcb[i] = f2b_host(v_all[i]);
        uint16_t* dk = nullptr;
        uint16_t* dv = nullptr;
        ck(cudaMalloc(&dk, kcb.size() * 2), "cudaMalloc control K");
        ck(cudaMalloc(&dv, vcb.size() * 2), "cudaMalloc control V");
        ck(cudaMemcpy(dk, kcb.data(), kcb.size() * 2, cudaMemcpyHostToDevice), "H2D");
        ck(cudaMemcpy(dv, vcb.data(), vcb.size() * 2, cudaMemcpyHostToDevice), "H2D");
        float* dout2 = dzero(q.size());
        gk::attn_fwd_f32(dq, dk, dv, dout2, dpos, n_head, (int) n_pos, n_head, n_head_kv, head_dim,
                         0, 0, 0, nullptr);   // window 0: full history, linear, ring 0
        lck("ring eviction control");
        const std::vector<float> got2 = ddown(dout2, q.size());
        double c_max = 0;
        for (float x : got2) c_max = std::max(c_max, (double) std::fabs(x));
        check(c_max > 1e5, "control: window 0 over the linear cache, the marker DOMINATES (max |out| > 1e5)");
        std::printf("    control max |out| = %.3e (the marker's 1e6 - the ring test's quietness is eviction, not a missing marker)\n", c_max);
        ck(cudaFree(dk), "free");
        ck(cudaFree(dv), "free");
        ck(cudaFree(dout2), "free");
    }
    ck(cudaFree(dq), "free");
    ck(cudaFree(dpos), "free");
    kv.close();
}

/// The hand-checkable exact case: Q = 0, K = 0 (every score 0 -> uniform softmax over the attended
/// set), V[q][g][d] = q markers.  Each case writes positions 0..p first (the engine's order - a
/// position is attended right after it is written), then attends at p: pos 19 -> the ring holds
/// 12..19 -> mean 15.5 BITWISE (n_kv 8, inv = 0.125 exact, sums of eighth-integers); pos 7 -> the
/// ring holds 0..7 (first fill) -> mean(0..7) = 3.5 bitwise; pos 4 -> mean(0..4) = 2.0 (gate;
/// n_kv 5 < ring 8 - a kernel reading the unwritten rows gets 1.25).  A window off-by-one moves
/// every mean by 0.5+ (kv_start 11 -> mean 14.5 at pos 19).
void test_ring_exact() {
    std::printf("ring exact (Q=0 uniform, V[q]=q: means 15.5 / 3.5 / 2.0 for pos 19 / 7 / 4)\n");
    const int n_head = 4, n_head_kv = 2, head_dim = 8, window = 8;
    const size_t row = (size_t) n_head_kv * head_dim;

    std::vector<float> k_all((size_t) 20 * row, 0.0f);
    std::vector<float> v_all((size_t) 20 * row);
    for (int64_t q = 0; q < 20; ++q)
        for (size_t i = 0; i < row; ++i) v_all[(size_t) q * row + i] = (float) q;

    const strata::gemma4::Gemma4Geometry g = small_geom(window, 20);
    const std::vector<int32_t> pos_cases = {19, 7, 4};
    const std::vector<float> want_mean = {15.5f, 3.5f, 2.0f};
    std::vector<float> q((size_t) n_head * head_dim, 0.0f);
    float* dq = dup(q);
    for (size_t c = 0; c < pos_cases.size(); ++c) {
        const int64_t p = pos_cases[c];
        gk::Gemma4KvCache kv;
        check(kv.open(g, 20), "open");
        fill_cache(kv, 0, 0, p, k_all.data(), v_all.data(), n_head_kv, head_dim);
        const std::vector<int32_t> pos = {pos_cases[c]};
        int32_t* dpos = dup(pos);
        float* dout = dzero(q.size());
        int kv_start = -1, n_kv = -1, ring = -1;
        kv.attn_args(0, p, &kv_start, &n_kv, &ring);
        gk::attn_fwd_f32(dq, (const uint16_t*) kv.k[0], (const uint16_t*) kv.v[0], dout, dpos, n_head, n_kv, n_head, n_head_kv, head_dim,
                         window, kv_start, ring, nullptr);
        lck("ring exact");
        const std::vector<float> got = ddown(dout, q.size());
        const float w = want_mean[c];
        if (c == 0 || c == 1) {   // n_kv 8: inv = 0.125 exact - the means are bitwise
            bool bitwise = true;
            for (float x : got) bitwise &= (x == w);
            check(bitwise, "pos " + std::to_string((long long) p) + ": out == " + std::to_string((double) w) + " bitwise");
        } else {
            bool ok = true;
            for (float x : got) ok &= close(x, w);
            check(ok, "pos 4: out == 2.0 (n_kv 5 < ring 8: the unwritten rows are NOT read)");
        }
        std::printf("    pos %lld: out[0] = %.6f (want %.6f), attn_args = (%d, %d, %d)\n",
                    (long long) p, got[0], w, kv_start, n_kv, ring);
        ck(cudaFree(dpos), "free");
        ck(cudaFree(dout), "free");
        kv.close();
    }
    ck(cudaFree(dq), "free");
}

// --------------------------------------------------------------------------------------------
// full history: a full layer (ring = 0) over ctx rows
// --------------------------------------------------------------------------------------------

void test_full_history() {
    std::printf("full history (full layer, ring 0, ctx rows: 20 positions written, all 20 attended at pos 19)\n");
    const int n_head = 4, n_head_kv = 2, head_dim = 8;
    const int64_t n_pos = 20;
    const size_t row = (size_t) n_head_kv * head_dim;

    std::mt19937 rng(kSeed + 60);
    std::normal_distribution<float> nd;
    std::vector<float> k_all((size_t) n_pos * row), v_all(k_all.size());
    for (auto& x : k_all) x = nd(rng) * kQkScale;
    for (auto& x : v_all) x = nd(rng);
    round_b16(k_all);   // the cache stores bf16: the reference sees the rounded rows
    round_b16(v_all);

    const strata::gemma4::Gemma4Geometry g = small_geom(8, 20);
    gk::Gemma4KvCache kv;
    check(kv.open(g, 20), "open");
    fill_cache(kv, 1, 0, n_pos - 1, k_all.data(), v_all.data(), n_head_kv, head_dim);

    std::vector<float> q((size_t) n_head * head_dim);
    for (auto& x : q) x = nd(rng) * kQkScale;
    const std::vector<int32_t> pos = {19};

    // the reference reads the linear cache directly: kv_start 0, n_kv 20, window 0
    std::vector<float> want((size_t) n_head * head_dim);
    ref_attention(q.data(), k_all.data(), v_all.data(), want.data(), pos.data(), n_head, n_head,
                  n_head_kv, head_dim, 0, 0, (int) n_pos);

    int kv_start = -1, n_kv = -1, ring = -1;
    kv.attn_args(1, 19, &kv_start, &n_kv, &ring);
    check(kv_start == 0 && n_kv == 20 && ring == 0, "attn_args(1, 19) = (0, 20, 0)");

    float* dq = dup(q);
    int32_t* dpos = dup(pos);
    float* dout = dzero(q.size());
    gk::attn_fwd_f32(dq, (const uint16_t*) kv.k[1], (const uint16_t*) kv.v[1], dout, dpos, n_head, n_kv, n_head, n_head_kv, head_dim,
                     0, kv_start, ring, nullptr);
    lck("full history");
    const std::vector<float> got = ddown(dout, q.size());
    check(all_close(got.data(), want.data(), q.size()),
          "kernel == reference: all 20 positions present (a full layer keeps the whole history)");
    std::printf("    measured max rel %.3e, max abs %.3e\n",
                max_rel(got.data(), want.data(), q.size()), max_abs(got.data(), want.data(), q.size()));

    // the exact case: Q = 0, K = 0, V[q] = q -> the mean of 0..19 = 9.5 (gate: n_kv 20, inv = 0.05f
    // is not exact in binary)
    {
        std::vector<float> k0((size_t) n_pos * row, 0.0f), q0((size_t) n_head * head_dim, 0.0f);
        std::vector<float> vm((size_t) n_pos * row);
        for (int64_t q = 0; q < n_pos; ++q)
            for (size_t i = 0; i < row; ++i) vm[(size_t) q * row + i] = (float) q;
        // bf16 rows: K stays zero; V's integer markers are exact in bf16
        std::vector<uint16_t> vmb(vm.size());
        for (size_t i = 0; i < vm.size(); ++i) vmb[i] = f2b_host(vm[i]);
        uint16_t* dk = nullptr;
        uint16_t* dv = nullptr;
        ck(cudaMalloc(&dk, (size_t) n_pos * row * 2), "cudaMalloc exact K");
        ck(cudaMalloc(&dv, vmb.size() * 2), "cudaMalloc exact V");
        ck(cudaMemset(dk, 0, (size_t) n_pos * row * 2), "memset K");
        ck(cudaMemcpy(dv, vmb.data(), vmb.size() * 2, cudaMemcpyHostToDevice), "H2D V");
        float* dq0 = dup(q0);
        float* dout0 = dzero(q0.size());
        gk::attn_fwd_f32(dq0, dk, dv, dout0, dpos, n_head, 20, n_head, n_head_kv, head_dim, 0, 0, 0,
                         nullptr);
        lck("full history exact");
        const std::vector<float> got0 = ddown(dout0, q0.size());
        bool ok = true;
        for (float x : got0) ok &= close(x, 9.5);
        check(ok, "exact: Q=0 uniform over 0..19, V[q]=q -> mean 9.5");
        ck(cudaFree(dk), "free");
        ck(cudaFree(dv), "free");
        ck(cudaFree(dq0), "free");
        ck(cudaFree(dout0), "free");
    }
    ck(cudaFree(dq), "free");
    ck(cudaFree(dpos), "free");
    ck(cudaFree(dout), "free");
    kv.close();
}

// --------------------------------------------------------------------------------------------
// the pipeline at every position 0..19 of the small ring (the boundaries included)
// --------------------------------------------------------------------------------------------

void test_sweep_positions() {
    std::printf("sweep: every position 0..19 of the ring, write-then-attend (the engine's order)\n");
    const int n_head = 4, n_head_kv = 2, head_dim = 8, window = 8;
    const int64_t n_pos = 20;
    const size_t row = (size_t) n_head_kv * head_dim;

    std::mt19937 rng(kSeed + 80);
    std::normal_distribution<float> nd;
    std::vector<float> k_all((size_t) n_pos * row), v_all(k_all.size());
    for (auto& x : k_all) x = nd(rng) * kQkScale;
    for (auto& x : v_all) x = nd(rng);
    round_b16(k_all);   // the cache stores bf16: the reference sees the rounded rows
    round_b16(v_all);

    const strata::gemma4::Gemma4Geometry g = small_geom(window, 20);
    gk::Gemma4KvCache kv;
    check(kv.open(g, 20), "open");

    std::mt19937 qrng(kSeed + 81);
    std::normal_distribution<float> qnd;
    std::vector<float> q((size_t) n_head * head_dim);
    bool ok = true;
    double worst_rel = 0, worst_abs = 0;
    for (int64_t p = 0; p < n_pos; ++p) {
        // the engine's order: position p is written, THEN attended - the ring holds exactly
        // [max(0, p - 7), p] at this point (for p < 8: no wrap yet)
        fill_cache(kv, 0, p, p, k_all.data(), v_all.data(), n_head_kv, head_dim);
        for (auto& x : q) x = qnd(qrng) * kQkScale;
        const std::vector<int32_t> pos = {(int32_t) p};
        int kv_start = -1, n_kv = -1, ring = -1;
        kv.attn_args(0, p, &kv_start, &n_kv, &ring);
        std::vector<float> ek, ev;
        gather(k_all, ek, kv_start, kv_start + n_kv - 1, row);
        gather(v_all, ev, kv_start, kv_start + n_kv - 1, row);
        std::vector<float> want((size_t) n_head * head_dim);
        ref_attention(q.data(), ek.data(), ev.data(), want.data(), pos.data(), n_head, n_head,
                      n_head_kv, head_dim, window, kv_start, n_kv);
        float* dq = dup(q);
        int32_t* dpos = dup(pos);
        float* dout = dzero(q.size());
        gk::attn_fwd_f32(dq, (const uint16_t*) kv.k[0], (const uint16_t*) kv.v[0], dout, dpos, n_head, n_kv, n_head, n_head_kv, head_dim,
                         window, kv_start, ring, nullptr);
        lck("sweep");
        const std::vector<float> got = ddown(dout, q.size());
        ok &= all_close(got.data(), want.data(), q.size());
        worst_rel = std::max(worst_rel, max_rel(got.data(), want.data(), q.size()));
        worst_abs = std::max(worst_abs, max_abs(got.data(), want.data(), q.size()));
        ck(cudaFree(dq), "free");
        ck(cudaFree(dpos), "free");
        ck(cudaFree(dout), "free");
    }
    check(ok, "all 20 positions match the reference (pos 0..7 pre-wrap, 8..19 wrapped)");
    std::printf("    worst over the sweep: max rel %.3e, max abs %.3e\n", worst_rel, worst_abs);
    kv.close();
}

// --------------------------------------------------------------------------------------------
// kernel + cache together at the REAL shapes, both classes, decode after the wrap + prefill
// --------------------------------------------------------------------------------------------

void test_real_shapes() {
    std::printf("real shapes (SWA 16/8/256 window 1024, full 16/2/512; ctx 2048, 1100 positions written)\n");
    const int n_head = 16;
    const int64_t n_pos = 1100;
    const int64_t ctx = 2048;
    const size_t row_swa = (size_t) 8 * 256;    // the SWA layer's row width
    const size_t row_full = (size_t) 2 * 512;   // the full layer's row width

    std::mt19937 rng(kSeed + 100);
    std::normal_distribution<float> nd;
    std::vector<float> k_swa((size_t) n_pos * row_swa), v_swa(k_swa.size());
    std::vector<float> k_full((size_t) n_pos * row_full), v_full(k_full.size());
    for (auto& x : k_swa) x = nd(rng) * kQkScale;
    for (auto& x : v_swa) x = nd(rng);
    for (auto& x : k_full) x = nd(rng) * kQkScale;
    for (auto& x : v_full) x = nd(rng);
    round_b16(k_swa);   // the cache stores bf16: every reference below sees the rounded rows
    round_b16(v_swa);
    round_b16(k_full);
    round_b16(v_full);

    const strata::gemma4::Gemma4Geometry g = real_geom(ctx);
    gk::Gemma4KvCache kv;
    check(kv.open(g, ctx), "open (SWA ring 1024, full 2048 rows)");
    check(kv.rows[0] == 1024 && kv.rows[1] == 2048, "rows: SWA = 1024, full = ctx 2048");

    // ---- phase 1: the prefill chunk BEFORE the wrap (24 positions written) ----
    fill_cache(kv, 0, 0, 23, k_swa.data(), v_swa.data(), 8, 256);
    fill_cache(kv, 1, 0, 23, k_full.data(), v_full.data(), 2, 512);
    {   // a 4-token chunk at positions 20..23: n_q = 4 * 16 rows, one launch per layer
        const std::vector<int32_t> pos = {20, 21, 22, 23};
        const int n_q = (int) (pos.size() * n_head);
        std::vector<float> q((size_t) n_q * 256);
        for (auto& x : q) x = nd(rng) * kQkScale;
        float* dq = dup(q);
        int32_t* dpos = dup(pos);
        float* dout = dzero(q.size());
        int kv_start = -1, n_kv = -1, ring = -1;
        kv.attn_args(0, 23, &kv_start, &n_kv, &ring);
        check(kv_start == 0 && n_kv == 24 && ring == 1024, "SWA prefill args at pos 23: (0, 24, 1024)");
        gk::attn_fwd_f32(dq, (const uint16_t*) kv.k[0], (const uint16_t*) kv.v[0], dout, dpos, n_q, n_kv, n_head, 8, 256, 1024, kv_start,
                         ring, nullptr);
        lck("real prefill SWA");
        std::vector<float> want((size_t) n_q * 256);
        ref_attention(q.data(), k_swa.data(), v_swa.data(), want.data(), pos.data(), n_q, n_head, 8,
                      256, 1024, 0, 24);
        const std::vector<float> got = ddown(dout, q.size());
        check(all_close(got.data(), want.data(), q.size()),
              "SWA prefill chunk (4 tokens, n_q 64) == reference, positions 20..23");
        std::printf("    measured max rel %.3e, max abs %.3e\n",
                    max_rel(got.data(), want.data(), q.size()), max_abs(got.data(), want.data(), q.size()));
        ck(cudaFree(dq), "free");
        ck(cudaFree(dpos), "free");
        ck(cudaFree(dout), "free");

        std::vector<float> qf((size_t) n_q * 512);
        for (auto& x : qf) x = nd(rng) * kQkScale;
        float* dqf = dup(qf);
        int32_t* dposf = dup(pos);
        float* doutf = dzero(qf.size());
        kv.attn_args(1, 23, &kv_start, &n_kv, &ring);
        check(kv_start == 0 && n_kv == 24 && ring == 0, "full prefill args at pos 23: (0, 24, 0)");
        gk::attn_fwd_f32(dqf, (const uint16_t*) kv.k[1], (const uint16_t*) kv.v[1], doutf, dposf,
                         n_q, n_kv, n_head, 2, 512, 0, kv_start, ring, nullptr);
        lck("real prefill full");
        std::vector<float> wantf((size_t) n_q * 512);
        ref_attention(qf.data(), k_full.data(), v_full.data(), wantf.data(), pos.data(), n_q, n_head,
                      2, 512, 0, 0, 24);
        const std::vector<float> gotf = ddown(doutf, qf.size());
        check(all_close(gotf.data(), wantf.data(), qf.size()),
              "full prefill chunk (4 tokens, n_q 64) == reference, positions 20..23");
        std::printf("    measured max rel %.3e, max abs %.3e\n",
                    max_rel(gotf.data(), wantf.data(), qf.size()), max_abs(gotf.data(), wantf.data(), qf.size()));
        ck(cudaFree(dqf), "free");
        ck(cudaFree(dposf), "free");
        ck(cudaFree(doutf), "free");
    }

    // ---- phase 2: write up to 1099, decode at 1099 (the ring wrapped) ----
    // the markers at evicted positions 10 and 50 (the ring's rows for them hold positions 1034 and
    // 1050 after the writes - the ring overwrites every slot; the zero-weight claim is enforced by
    // the attended range [76, 1099] + the reference gate + the max |out| guard below).  Set AFTER
    // phase 1: the prefill chunk (positions 20..23) attends position 10, and the marker must not
    // contaminate that clean comparison.
    for (int64_t m : {10, 50})
        for (int g = 0; g < 8; ++g)
            for (int d = 0; d < 256; ++d) {
                k_swa[(size_t) m * row_swa + (size_t) g * 256 + d] = 1000.0f;
                v_swa[(size_t) m * row_swa + (size_t) g * 256 + d] = ((d + g) & 1) ? -1e6f : 1e6f;
            }
    fill_cache(kv, 0, 0, n_pos - 1, k_swa.data(), v_swa.data(), 8, 256);
    fill_cache(kv, 1, 0, n_pos - 1, k_full.data(), v_full.data(), 2, 512);
    {   // read-back: the ring's row 5 holds position 1029 (1029 % 1024 = 5), row 3 -> 1027
        const size_t rb = row_swa * sizeof(uint16_t);
        std::vector<uint16_t> row5(row_swa), row3(row_swa);
        ck(cudaMemcpy(row5.data(), (const uint8_t*) kv.k[0] + 5 * rb, rb, cudaMemcpyDeviceToHost),
           "read-back row 5");
        ck(cudaMemcpy(row3.data(), (const uint8_t*) kv.k[0] + 3 * rb, rb, cudaMemcpyDeviceToHost),
           "read-back row 3");
        bool ok5 = true, ok3 = true;
        for (size_t i = 0; i < row5.size(); ++i) {
            ok5 &= row5[i] == f2b_host(k_swa[(size_t) 1029 * row_swa + i]);
            ok3 &= row3[i] == f2b_host(k_swa[(size_t) 1027 * row_swa + i]);
        }
        check(ok5 && ok3, "write slot mapping: row 5 = position 1029, row 3 = position 1027 (bf16 bitwise)");
    }
    {   // SWA decode at 1099: the attended set is [76, 1099] (kv_start 76, n_kv 1024, ring 1024)
        const std::vector<int32_t> pos = {1099};
        std::vector<float> q((size_t) n_head * 256);
        for (auto& x : q) x = nd(rng) * kQkScale;
        std::vector<float> ek, ev;
        gather(k_swa, ek, 76, 1099, row_swa);
        gather(v_swa, ev, 76, 1099, row_swa);
        std::vector<float> want((size_t) n_head * 256);
        ref_attention(q.data(), ek.data(), ev.data(), want.data(), pos.data(), n_head, n_head, 8,
                      256, 1024, 76, 1024);
        float* dq = dup(q);
        int32_t* dpos = dup(pos);
        float* dout = dzero(q.size());
        int kv_start = -1, n_kv = -1, ring = -1;
        kv.attn_args(0, 1099, &kv_start, &n_kv, &ring);
        check(kv_start == 76 && n_kv == 1024 && ring == 1024, "SWA decode args at pos 1099: (76, 1024, 1024)");
        gk::attn_fwd_f32(dq, (const uint16_t*) kv.k[0], (const uint16_t*) kv.v[0], dout, dpos, n_head, n_kv, n_head, 8, 256, 1024,
                         kv_start, ring, nullptr);
        lck("real decode SWA");
        const std::vector<float> got = ddown(dout, q.size());
        check(all_close(got.data(), want.data(), q.size()),
              "SWA decode (1099) == reference over the wrapped ring [76, 1099]");
        double out_max = 0;
        for (float x : got) out_max = std::max(out_max, (double) std::fabs(x));
        check(out_max < 100.0, "the markers at evicted positions 10/50 contribute zero weight (max |out| < 100)");
        std::printf("    measured max rel %.3e, max abs %.3e, max |out| %.3e\n",
                    max_rel(got.data(), want.data(), q.size()), max_abs(got.data(), want.data(), q.size()),
                    out_max);
        ck(cudaFree(dq), "free");
        ck(cudaFree(dpos), "free");
        ck(cudaFree(dout), "free");
    }
    {   // full decode at 1099: the linear cache holds all 1100 positions
        const std::vector<int32_t> pos = {1099};
        std::vector<float> q((size_t) n_head * 512);
        for (auto& x : q) x = nd(rng) * kQkScale;
        std::vector<float> want((size_t) n_head * 512);
        ref_attention(q.data(), k_full.data(), v_full.data(), want.data(), pos.data(), n_head, n_head,
                      2, 512, 0, 0, (int) n_pos);
        float* dq = dup(q);
        int32_t* dpos = dup(pos);
        float* dout = dzero(q.size());
        int kv_start = -1, n_kv = -1, ring = -1;
        kv.attn_args(1, 1099, &kv_start, &n_kv, &ring);
        check(kv_start == 0 && n_kv == 1100 && ring == 0, "full decode args at pos 1099: (0, 1100, 0)");
        gk::attn_fwd_f32(dq, (const uint16_t*) kv.k[1], (const uint16_t*) kv.v[1], dout, dpos, n_head, n_kv, n_head, 2, 512, 0, kv_start,
                         ring, nullptr);
        lck("real decode full");
        const std::vector<float> got = ddown(dout, q.size());
        check(all_close(got.data(), want.data(), q.size()),
              "full decode (1099) == reference over the whole linear history");
        std::printf("    measured max rel %.3e, max abs %.3e\n",
                    max_rel(got.data(), want.data(), q.size()), max_abs(got.data(), want.data(), q.size()));
        ck(cudaFree(dq), "free");
        ck(cudaFree(dpos), "free");
        ck(cudaFree(dout), "free");
    }
    kv.close();
}

bool bitwise_eq(const float* a, const float* b, size_t n) {
    for (size_t i = 0; i < n; ++i)
        if (std::memcmp(&a[i], &b[i], 4) != 0) return false;
    return true;
}

// --------------------------------------------------------------------------------------------
// the int8 format (--kv int8): the write quantises (scale = amax / 127 per 64-value block), the
// attention dequantises on its read
// --------------------------------------------------------------------------------------------

/// The host model of the write kernel's quantisation: per 64-value block, scale = amax / 127
/// (0 -> 1), code = clamp(lrintf(x / scale), -127, 127).  The dequantised row (code * scale) is
/// what the attention reads, so the reference computes on it.
void q8_model(const std::vector<float>& src, std::vector<int8_t>& codes, std::vector<float>& scales,
              size_t row) {
    codes.resize(src.size());
    scales.resize(src.size() / 64);
    for (size_t b = 0; b < src.size() / 64; ++b) {
        float amax = 0.0f;
        for (int i = 0; i < 64; ++i) amax = std::max(amax, std::fabs(src[b * 64 + (size_t) i]));
        const float scale = amax > 0.0f ? amax / 127.0f : 1.0f;
        scales[b] = scale;
        for (int i = 0; i < 64; ++i) {
            int c = (int) std::lrintf(src[b * 64 + (size_t) i] / scale);
            c = std::max(-127, std::min(127, c));
            codes[b * 64 + (size_t) i] = (int8_t) c;
        }
    }
}

void test_int8_format() {
    std::printf("int8 format (codes + fp32 scales / 64: write quantises, attention dequantises)\n");
    // a geometry whose rows are multiples of 64 (the format's block): SWA ring 64 + full, 128-wide rows
    strata::gemma4::Gemma4Geometry g;
    g.n_layers = 2;
    g.n_head = 4;
    g.n_head_kv = {2, 2};
    g.head_dim = {64, 64};
    g.n_rot = {64, 64};
    g.is_swa = {true, false};
    g.rope_base = {1e4, 1e6};
    g.sliding_window = 64;
    g.rms_eps = 1e-5;
    g.n_expert = 128;
    g.n_expert_used = 8;
    g.final_logit_softcap = 0;
    g.n_vocab = 256;
    g.n_ctx = 256;
    const int64_t n_pos = 200, window = 64;
    const size_t row = 2 * 64;

    std::mt19937 rng(kSeed + 120);
    std::normal_distribution<float> nd;
    std::vector<float> k_all((size_t) n_pos * row), v_all(k_all.size());
    for (auto& x : k_all) x = nd(rng) * kQkScale;
    for (auto& x : v_all) x = nd(rng);

    gk::Gemma4KvCache kv;
    check(kv.open(g, 256, 0, gk::KvFormat::Int8), "open (int8)");
    check(kv.fmt == gk::KvFormat::Int8, "fmt == Int8");
    // bytes: SWA 64 rows + full 256 rows, codes (1 B) + scales (4 B / 64 values), K + V
    const int64_t exp_bytes = (64 + 256) * (int64_t) row * 2 +
                              (64 + 256) * (int64_t) (row / 64) * (int64_t) sizeof(float) * 2;
    check(kv.bytes() == exp_bytes, "bytes() == codes + scales (exact)");
    fill_cache(kv, 0, 0, n_pos - 1, k_all.data(), v_all.data(), 2, 64);

    // the host model: the ring's last 64 rows hold positions 136..199 (the write's slot mapping)
    std::vector<float> ek, ev;
    gather(k_all, ek, 136, 199, row);
    gather(v_all, ev, 136, 199, row);
    std::vector<int8_t> kc, vc;
    std::vector<float> ksc, vsc;
    q8_model(ek, kc, ksc, row);
    q8_model(ev, vc, vsc, row);
    std::vector<float> kdq(ek.size()), vdq(ev.size());
    for (size_t i = 0; i < ek.size(); ++i) kdq[i] = (float) kc[i] * ksc[i / 64];
    for (size_t i = 0; i < ev.size(); ++i) vdq[i] = (float) vc[i] * vsc[i / 64];

    // the codes + scales read back must equal the model's, bitwise
    std::vector<int8_t> got_kc((size_t) 64 * row), got_vc(got_kc.size());
    std::vector<float> got_ks((size_t) 64 * (row / 64)), got_vs(got_ks.size());
    ck(cudaMemcpy(got_kc.data(), kv.k[0], got_kc.size(), cudaMemcpyDeviceToHost), "download codes K");
    ck(cudaMemcpy(got_vc.data(), kv.v[0], got_vc.size(), cudaMemcpyDeviceToHost), "download codes V");
    ck(cudaMemcpy(got_ks.data(), kv.ks[0], got_ks.size() * 4, cudaMemcpyDeviceToHost), "download scales K");
    ck(cudaMemcpy(got_vs.data(), kv.vs[0], got_vs.size() * 4, cudaMemcpyDeviceToHost), "download scales V");
    bool codes_ok = true;
    for (int64_t q = 136; q < 200 && codes_ok; ++q) {   // the ring's rows, in ring order
        const size_t slot = (size_t) (q % 64);
        for (size_t i = 0; i < row && codes_ok; ++i) {
            codes_ok &= (uint8_t) got_kc[slot * row + i] == (uint8_t) kc[(size_t) (q - 136) * row + i];
            codes_ok &= (uint8_t) got_vc[slot * row + i] == (uint8_t) vc[(size_t) (q - 136) * row + i];
        }
        for (size_t b = 0; b < row / 64 && codes_ok; ++b) {
            codes_ok &= got_ks[slot * (row / 64) + b] == ksc[(size_t) (q - 136) * (row / 64) + b];
            codes_ok &= got_vs[slot * (row / 64) + b] == vsc[(size_t) (q - 136) * (row / 64) + b];
        }
    }
    check(codes_ok, "codes + scales == the host model (bitwise, ring order)");

    // attention at 199 over the dequantised rows == the reference on them (the kernel's math)
    std::vector<float> q((size_t) 4 * 64);
    for (auto& x : q) x = nd(rng) * kQkScale;
    const std::vector<int32_t> pos = {199};
    std::vector<float> want((size_t) 4 * 64);
    ref_attention(q.data(), kdq.data(), vdq.data(), want.data(), pos.data(), 4, 4, 2, 64, window,
                  136, 64);
    float* dq = dup(q);
    int32_t* dpos = dup(pos);
    float* dout = dzero(q.size());
    int kv_start = -1, n_kv = -1, ring = -1, hot = 0;
    kv.attn_args(0, 199, &kv_start, &n_kv, &ring, &hot);
    check(kv_start == 136 && n_kv == 64 && ring == 64 && hot == -1,
          "attn_args(0, 199) = (136, 64, 64), hot_start -1 (int8 does not stream)");
    gk::attn_fwd_f32(dq, kv.view(0, 199), dout, dpos, 4, n_kv, 4, 2, 64, window, kv_start, ring,
                     nullptr);
    lck("int8 attention");
    const std::vector<float> got = ddown(dout, q.size());
    check(all_close(got.data(), want.data(), q.size()),
          "int8 attention == reference on the dequantised rows (1e-5 / 1e-6)");
    std::printf("    measured max rel %.3e, max abs %.3e\n",
                max_rel(got.data(), want.data(), q.size()), max_abs(got.data(), want.data(), q.size()));
    ck(cudaFree(dq), "free");
    ck(cudaFree(dpos), "free");
    ck(cudaFree(dout), "free");
    kv.close();
}

// --------------------------------------------------------------------------------------------
// the hybrid format (--kv k8v4): K stays unrotated int8 (the int8 format's quantiser), V is
// rotated by the orthonormal FWHT of head_dim and stored as q4_0 (the main engine's k8v4:
// kv_q4.hpp's rotation + q4_group's rule).  The attention dequantises V on its read and
// un-rotates its output row; the host models below mirror the kernel's rules op for op.
// --------------------------------------------------------------------------------------------

/// The host mirror of g4_fwht_shared: the orthonormal FWHT of one row of hd floats (the
/// len-ascending butterfly, scale 1/sqrt(hd)); its own inverse - the same call un-rotates.
void h_fwht(std::vector<float>& row, int hd) {
    for (int len = 1; len < hd; len <<= 1)
        for (int i = 0; i + len < hd; i += (len << 1))
            for (int j = i; j < i + len; ++j) {
                const float a = row[(size_t) j], c = row[(size_t) (j + len)];
                row[(size_t) j] = a + c;
                row[(size_t) (j + len)] = a - c;
            }
    const float s = 1.0f / std::sqrt((float) hd);
    for (float& x : row) x *= s;
}

/// One 32-value q4_0 block (g4_q4_group's rule): amax with the tie resolving to the LARGER
/// value, d = mval / -8 (the code's scale comes from the ROUNDED fp16 d), code =
/// clamp(trunc(x / d + 8.5), 0, 15); the byte packs element j in the low nibble and j + 16 in
/// the high one.  Returns d's fp16 bits, fills qs[16].
uint16_t h_q4_block(const float* x, uint8_t* qs) {
    float amax = std::fabs(x[0]), mval = x[0];
    for (int i = 1; i < 32; ++i) {
        const float a = std::fabs(x[i]);
        if (a > amax || (a == amax && x[i] > mval)) { amax = a; mval = x[i]; }
    }
    const float d = mval / -8.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    uint8_t code[32];
    for (int i = 0; i < 32; ++i) {
        int q = (int) (x[i] * id + 8.5f);   // truncation toward zero = __float2int_rz
        q = q < 0 ? 0 : (q > 15 ? 15 : q);
        code[(size_t) i] = (uint8_t) q;
    }
    for (int j = 0; j < 16; ++j) qs[j] = (uint8_t) (code[(size_t) j] | (code[(size_t) (j + 16)] << 4));
    return strata::kernels::f16_from_f32(d);
}

/// The host model of the hybrid write's V side for ONE slot: per kv head, rotate the row, then
/// one q4_0 block per 32 values - the pool bytes (nkv * hd/32 * 18) the cache holds.
void hybrid_v_model(const float* vsrc, int nkv, int hd, std::vector<uint8_t>& pool) {
    pool.resize((size_t) nkv * (size_t) (hd / 32) * 18);
    std::vector<float> row((size_t) hd);
    for (int h = 0; h < nkv; ++h) {
        for (int i = 0; i < hd; ++i) row[(size_t) i] = vsrc[(size_t) h * hd + i];
        h_fwht(row, hd);
        uint8_t* head = pool.data() + (size_t) h * (size_t) (hd / 32) * 18;
        for (int b = 0; b < hd / 32; ++b) {
            gk::kv_q4_block blk{};
            blk.d = h_q4_block(row.data() + (size_t) b * 32, blk.qs);
            std::memcpy(head + (size_t) b * 18, &blk, 18);
        }
    }
}

/// The pool slot back to the TRUE (unrotated) V rows: q4 dequantise, then the FWHT again (its
/// own inverse un-rotates).  Writes nkv * hd floats; this is what the attention reference
/// consumes.
void hybrid_v_dequant(const uint8_t* slot, int nkv, int hd, float* out) {
    std::vector<float> row((size_t) hd);
    for (int h = 0; h < nkv; ++h) {
        const uint8_t* head = slot + (size_t) h * (size_t) (hd / 32) * 18;
        for (int b = 0; b < hd / 32; ++b) {
            const gk::kv_q4_block* blk = reinterpret_cast<const gk::kv_q4_block*>(head + (size_t) b * 18);
            const float d = strata::kernels::f32_from_f16(blk->d);
            for (int rem = 0; rem < 32; ++rem) {
                const uint8_t byte = blk->qs[rem < 16 ? rem : rem - 16];
                const int nib = (rem < 16 ? (byte & 15) : (byte >> 4)) - 8;
                row[(size_t) b * 32 + (size_t) rem] = (float) nib * d;
            }
        }
        h_fwht(row, hd);
        std::memcpy(out + (size_t) h * hd, row.data(), (size_t) hd * sizeof(float));
    }
}

void test_hybrid_format() {
    std::printf("hybrid format (--kv k8v4: int8 K + rotated q4 V: write rotates + quantises, "
                "attention dequantises + un-rotates)\n");
    // a geometry whose rows are multiples of 64 (K's block) and head_dim a power of two >= 64
    // (the hybrid's guard): SWA ring 64 + full, 128-wide rows, head_dim 64
    strata::gemma4::Gemma4Geometry g;
    g.n_layers = 2;
    g.n_head = 4;
    g.n_head_kv = {2, 2};
    g.head_dim = {64, 64};
    g.n_rot = {64, 64};
    g.is_swa = {true, false};
    g.rope_base = {1e4, 1e6};
    g.sliding_window = 64;
    g.rms_eps = 1e-5;
    g.n_expert = 128;
    g.n_expert_used = 8;
    g.final_logit_softcap = 0;
    g.n_vocab = 256;
    g.n_ctx = 256;
    const int64_t n_pos = 200, window = 64;
    const size_t row = 2 * 64;

    std::mt19937 rng(kSeed + 150);
    std::normal_distribution<float> nd;
    std::vector<float> k_all((size_t) n_pos * row), v_all(k_all.size());
    for (auto& x : k_all) x = nd(rng) * kQkScale;
    for (auto& x : v_all) x = nd(rng);

    gk::Gemma4KvCache kv;
    check(kv.open(g, 256, 0, gk::KvFormat::Hybrid), "open (hybrid)");
    check(kv.fmt == gk::KvFormat::Hybrid, "fmt == Hybrid");
    // bytes: SWA 64 rows + full 256 rows: K codes (1 B) + K scales (4 B / 64 values) + the V
    // q4 pool (2 heads x 2 blocks x 18 B per row)
    const int64_t exp_bytes = (64 + 256) * ((int64_t) row + (int64_t) (row / 64) * (int64_t) sizeof(float) +
                                            (int64_t) 2 * 2 * 18);
    check(kv.bytes() == exp_bytes, "bytes() == K codes + K scales + V q4 pool (exact)");
    fill_cache(kv, 0, 0, n_pos - 1, k_all.data(), v_all.data(), 2, 64);

    // the host model: the ring's last 64 rows hold positions 136..199 (the write's slot mapping)
    std::vector<float> ek, ev;
    gather(k_all, ek, 136, 199, row);
    gather(v_all, ev, 136, 199, row);
    std::vector<int8_t> kc;
    std::vector<float> ksc;
    q8_model(ek, kc, ksc, row);
    std::vector<float> kdq(ek.size());
    for (size_t i = 0; i < ek.size(); ++i) kdq[i] = (float) kc[i] * ksc[i / 64];

    // the K codes + scales read back must equal the int8 model's, bitwise; the V pool must equal
    // the rotate-then-q4 model's, bitwise (d's fp16 bits included)
    std::vector<int8_t> got_kc((size_t) 64 * row);
    std::vector<float> got_ks((size_t) 64 * (row / 64));
    std::vector<uint8_t> got_vq((size_t) 64 * 2 * 2 * 18);
    ck(cudaMemcpy(got_kc.data(), kv.k[0], got_kc.size(), cudaMemcpyDeviceToHost), "download K codes");
    ck(cudaMemcpy(got_ks.data(), kv.ks[0], got_ks.size() * 4, cudaMemcpyDeviceToHost), "download K scales");
    ck(cudaMemcpy(got_vq.data(), kv.v[0], got_vq.size(), cudaMemcpyDeviceToHost), "download V pool");
    bool codes_ok = true, vq_ok = true;
    std::vector<float> vdq((size_t) 64 * row);   // the un-rotated dequantised V, per position
    for (int64_t q = 136; q < 200 && (codes_ok || vq_ok); ++q) {   // the ring's rows, in ring order
        const size_t slot = (size_t) (q % 64);
        for (size_t i = 0; i < row && codes_ok; ++i) {
            codes_ok &= (uint8_t) got_kc[slot * row + i] == (uint8_t) kc[(size_t) (q - 136) * row + i];
        }
        for (size_t b = 0; b < row / 64 && codes_ok; ++b) {
            codes_ok &= got_ks[slot * (row / 64) + b] == ksc[(size_t) (q - 136) * (row / 64) + b];
        }
        std::vector<uint8_t> evq;
        hybrid_v_model(ev.data() + (size_t) (q - 136) * row, 2, 64, evq);
        for (size_t i = 0; i < evq.size() && vq_ok; ++i)
            vq_ok &= got_vq[slot * evq.size() + i] == evq[i];
        hybrid_v_dequant(got_vq.data() + slot * evq.size(), 2, 64,
                         vdq.data() + (size_t) (q - 136) * row);
    }
    check(codes_ok, "K codes + scales == the int8 model (bitwise, ring order)");
    check(vq_ok, "V q4 pool == the rotate-then-q4 model (bitwise, fp16 d included)");

    // attention at 199 over the dequantised rows == the reference on them: the kernel's V path
    // dequantises the pool and un-rotates the output, so its output equals the reference on the
    // UN-ROTATED dequantised rows (a missing un-rotate would show as a rotated output)
    std::vector<float> q((size_t) 4 * 64);
    for (auto& x : q) x = nd(rng) * kQkScale;
    const std::vector<int32_t> pos = {199};
    std::vector<float> want((size_t) 4 * 64);
    ref_attention(q.data(), kdq.data(), vdq.data(), want.data(), pos.data(), 4, 4, 2, 64, window,
                  136, 64);
    float* dq = dup(q);
    int32_t* dpos = dup(pos);
    float* dout = dzero(q.size());
    int kv_start = -1, n_kv = -1, ring = -1, hot = 0;
    kv.attn_args(0, 199, &kv_start, &n_kv, &ring, &hot);
    check(kv_start == 136 && n_kv == 64 && ring == 64 && hot == -1,
          "attn_args(0, 199) = (136, 64, 64), hot_start -1 (hybrid does not stream)");
    gk::attn_fwd_f32(dq, kv.view(0, 199), dout, dpos, 4, n_kv, 4, 2, 64, window, kv_start, ring,
                     nullptr);
    lck("hybrid attention");
    const std::vector<float> got = ddown(dout, q.size());
    check(all_close(got.data(), want.data(), q.size()),
          "hybrid attention == reference on the dequantised rows (1e-5 / 1e-6)");
    std::printf("    measured max rel %.3e, max abs %.3e\n",
                max_rel(got.data(), want.data(), q.size()), max_abs(got.data(), want.data(), q.size()));
    ck(cudaFree(dq), "free");
    ck(cudaFree(dpos), "free");
    ck(cudaFree(dout), "free");
    kv.close();
}

// --------------------------------------------------------------------------------------------
// --kv-resident: the full layer's history lives in pinned RAM, the newest window in VRAM; the
// streamed attention must equal the unstreamed one BITWISE (the same bytes, the same math)
// --------------------------------------------------------------------------------------------

void test_streaming() {
    std::printf("streaming (--kv-resident 20480: full history pinned, newest window in VRAM)\n");
    strata::gemma4::Gemma4Geometry g;
    g.n_layers = 2;
    g.n_head = 4;
    g.n_head_kv = {2, 2};
    g.head_dim = {8, 8};
    g.n_rot = {8, 8};
    g.is_swa = {true, false};
    g.rope_base = {1e4, 1e6};
    g.sliding_window = 64;
    g.rms_eps = 1e-5;
    g.n_expert = 128;
    g.n_expert_used = 8;
    g.final_logit_softcap = 0;
    g.n_vocab = 256;
    g.n_ctx = 40000;
    const int64_t ctx = 40000, n_pos = 40000;
    const size_t row = 2 * 8;

    std::mt19937 rng(kSeed + 140);
    std::normal_distribution<float> nd;
    std::vector<float> k_all((size_t) n_pos * row), v_all(k_all.size());
    for (auto& x : k_all) x = nd(rng) * kQkScale;
    for (auto& x : v_all) x = nd(rng);
    round_b16(k_all);
    round_b16(v_all);

    gk::Gemma4KvCache kv, kv2;
    check(kv.open(g, ctx, 0, gk::KvFormat::Bf16, 20480), "open (streaming, --kv-resident 20480)");
    check(kv.stream_cells == 20480, "stream_cells == 20480 (the min honoured)");
    check(kv.rows[1] == 20480 && kv.host_rows[1] == ctx && kv.dev_ring[1] == 20480,
          "full layer: VRAM window 20480, host 40000 rows");
    check(kv.rows[0] == 64 && kv.host_rows[0] == 0 && kv.dev_ring[0] == 64,
          "SWA layer: device ring only (never streamed)");
    check(kv.host_bytes() == ctx * (int64_t) row * 2 * 2, "host_bytes() == the full history (exact)");
    check(kv2.open(g, ctx), "open (unstreamed reference)");
    // the engine's order: positions are written monotonically and attended at the last written
    // one - the window always holds the newest N writes.  The test follows it: 0..100 first (the
    // window covers them all - no cold read), then the rest (the window moves on).
    fill_cache(kv, 1, 0, 100, k_all.data(), v_all.data(), 2, 8);
    fill_cache(kv, 0, 0, n_pos - 1, k_all.data(), v_all.data(), 2, 8);
    fill_cache(kv2, 1, 0, n_pos - 1, k_all.data(), v_all.data(), 2, 8);

    std::vector<float> q((size_t) 4 * 8);
    for (auto& x : q) x = nd(rng) * kQkScale;

    // a position inside the window: hot_start 0, nothing cold - still the reference's values
    {
        const std::vector<int32_t> pos = {100};
        int kv_start = -1, n_kv = -1, ring = -1, hot = -2;
        kv.attn_args(1, 100, &kv_start, &n_kv, &ring, &hot);
        check(hot == 0 && n_kv == 101, "attn_args(1, 100): hot_start 0 (the window covers it all)");
        std::vector<float> want((size_t) 4 * 8);
        ref_attention(q.data(), k_all.data(), v_all.data(), want.data(), pos.data(), 4, 4, 2, 8, 0, 0,
                      101);
        float* dq = dup(q);
        int32_t* dpos = dup(pos);
        float* dout = dzero(q.size());
        gk::attn_fwd_f32(dq, kv.view(1, 100), dout, dpos, 4, n_kv, 4, 2, 8, 0, kv_start, ring,
                         nullptr);
        lck("streamed inside window");
        const std::vector<float> got = ddown(dout, q.size());
        check(all_close(got.data(), want.data(), q.size()),
              "a position inside the window == the reference (no cold read)");
        ck(cudaFree(dq), "free");
        ck(cudaFree(dpos), "free");
        ck(cudaFree(dout), "free");
    }

    // now the rest of the history: the window moves to [19520, 39999], [0, 19519] goes cold
    fill_cache(kv, 1, 101, n_pos - 1, k_all.data(), v_all.data(), 2, 8);

    // the full layer at 39999: the window holds [19520, 39999], the cold copy [0, 19519]
    {
        const std::vector<int32_t> pos = {39999};
        int kv_start = -1, n_kv = -1, ring = -1, hot = -2;
        kv.attn_args(1, 39999, &kv_start, &n_kv, &ring, &hot);
        check(kv_start == 0 && n_kv == 40000 && ring == 20480 && hot == 19520,
              "attn_args(1, 39999) = (0, 40000, 20480), hot_start 19520");
        std::vector<float> want((size_t) 4 * 8);
        ref_attention(q.data(), k_all.data(), v_all.data(), want.data(), pos.data(), 4, 4, 2, 8, 0, 0,
                      (int) n_pos);
        float* dq = dup(q);
        int32_t* dpos = dup(pos);
        float *dout = nullptr, *dout2 = nullptr;
        ck(cudaMalloc(&dout, q.size() * 4), "malloc out streamed");
        ck(cudaMalloc(&dout2, q.size() * 4), "malloc out unstreamed");
        gk::attn_fwd_f32(dq, kv.view(1, 39999), dout, dpos, 4, n_kv, 4, 2, 8, 0, kv_start, ring,
                         nullptr);
        lck("streamed full");
        gk::attn_fwd_f32(dq, kv2.view(1, 39999), dout2, dpos, 4, n_kv, 4, 2, 8, 0, 0, 0, nullptr);
        lck("unstreamed full");
        const std::vector<float> got = ddown(dout, q.size());
        const std::vector<float> got2 = ddown(dout2, q.size());
        check(all_close(got.data(), want.data(), q.size()),
              "streamed attention == the full-history reference (hot VRAM + cold pinned RAM)");
        std::printf("    measured max rel %.3e, max abs %.3e\n",
                    max_rel(got.data(), want.data(), q.size()), max_abs(got.data(), want.data(), q.size()));
        check(bitwise_eq(got.data(), got2.data(), q.size()),
              "streamed == unstreamed BITWISE (the same bytes, the same math)");
        ck(cudaFree(dq), "free");
        ck(cudaFree(dpos), "free");
        ck(cudaFree(dout), "free");
        ck(cudaFree(dout2), "free");
    }

    // the SWA layer under streaming: the device ring, hot_start -1, unchanged behaviour
    {
        const std::vector<int32_t> pos = {39999};
        int kv_start = -1, n_kv = -1, ring = -1, hot = -2;
        kv.attn_args(0, 39999, &kv_start, &n_kv, &ring, &hot);
        check(kv_start == 39936 && n_kv == 64 && ring == 64 && hot == -1,
              "SWA layer: (39936, 64, 64), hot_start -1 (never streamed)");
        std::vector<float> ek, ev;
        gather(k_all, ek, 39936, 39999, row);
        gather(v_all, ev, 39936, 39999, row);
        std::vector<float> want((size_t) 4 * 8);
        ref_attention(q.data(), ek.data(), ev.data(), want.data(), pos.data(), 4, 4, 2, 8, 64, 39936,
                      64);
        float* dq = dup(q);
        int32_t* dpos = dup(pos);
        float* dout = dzero(q.size());
        gk::attn_fwd_f32(dq, kv.view(0, 39999), dout, dpos, 4, n_kv, 4, 2, 8, 64, kv_start, ring,
                         nullptr);
        lck("streamed SWA");
        const std::vector<float> got = ddown(dout, q.size());
        check(all_close(got.data(), want.data(), q.size()), "the SWA layer == its window reference");
        ck(cudaFree(dq), "free");
        ck(cudaFree(dpos), "free");
        ck(cudaFree(dout), "free");
    }
    kv.close();
    kv2.close();
}

// --------------------------------------------------------------------------------------------
// the hybrid format under --kv-resident: the cold copy holds the same int8 K + q4 V bytes (the
// write kernel quantises once, both copies), so the streamed attention must equal the
// unstreamed one BITWISE and both must equal the reference on the dequantised rows
// --------------------------------------------------------------------------------------------

void test_hybrid_streaming() {
    std::printf("hybrid streaming (--kv k8v4 + --kv-resident 20480: cold q4 pool, hot window)\n");
    strata::gemma4::Gemma4Geometry g;
    g.n_layers = 2;
    g.n_head = 4;
    g.n_head_kv = {2, 2};
    g.head_dim = {64, 64};
    g.n_rot = {64, 64};
    g.is_swa = {true, false};
    g.rope_base = {1e4, 1e6};
    g.sliding_window = 64;
    g.rms_eps = 1e-5;
    g.n_expert = 128;
    g.n_expert_used = 8;
    g.final_logit_softcap = 0;
    g.n_vocab = 256;
    g.n_ctx = 40000;
    const int64_t ctx = 40000, n_pos = 40000;
    const size_t row = 2 * 64;

    std::mt19937 rng(kSeed + 160);
    std::normal_distribution<float> nd;
    std::vector<float> k_all((size_t) n_pos * row), v_all(k_all.size());
    for (auto& x : k_all) x = nd(rng) * kQkScale;
    for (auto& x : v_all) x = nd(rng);

    gk::Gemma4KvCache kv, kv2;
    check(kv.open(g, ctx, 0, gk::KvFormat::Hybrid, 20480), "open (hybrid, streaming)");
    check(kv.stream_cells == 20480, "stream_cells == 20480 (the min honoured)");
    check(kv.rows[1] == 20480 && kv.host_rows[1] == ctx && kv.dev_ring[1] == 20480,
          "full layer: VRAM window 20480, host 40000 rows");
    check(kv.host_bytes() == ctx * ((int64_t) row + (int64_t) (row / 64) * (int64_t) sizeof(float) +
                                    (int64_t) 2 * 2 * 18),
          "host_bytes() == the full history in the hybrid format (exact)");
    check(kv2.open(g, ctx, 0, gk::KvFormat::Hybrid), "open (hybrid, unstreamed reference)");
    // the engine's order: positions are written monotonically and attended at the last written
    // one - the window always holds the newest N writes.  The test follows it: 0..100 first (the
    // window covers them all - no cold read), THEN the rest (the window moves on and the ring
    // slots of 0..100 take later positions - so the inside-window check must run before that).
    fill_cache(kv, 1, 0, 100, k_all.data(), v_all.data(), 2, 64);
    fill_cache(kv, 0, 0, n_pos - 1, k_all.data(), v_all.data(), 2, 64);
    fill_cache(kv2, 1, 0, n_pos - 1, k_all.data(), v_all.data(), 2, 64);

    // the host model over every position: K as int8, V as the rotate-then-q4 pool dequantised
    // back (the FWHT is its own inverse) - the rows the reference consumes
    std::vector<int8_t> kc_all((size_t) n_pos * row);
    std::vector<float> ksc_all((size_t) n_pos * (row / 64));
    q8_model(k_all, kc_all, ksc_all, row);
    std::vector<float> kdq_all((size_t) n_pos * row), vdq_all(kdq_all.size());
    for (size_t i = 0; i < kc_all.size(); ++i) kdq_all[i] = (float) kc_all[i] * ksc_all[i / 64];
    std::vector<uint8_t> evq;
    std::vector<float> vrow(row);
    for (int64_t q = 0; q < n_pos; ++q) {
        hybrid_v_model(v_all.data() + (size_t) q * row, 2, 64, evq);
        hybrid_v_dequant(evq.data(), 2, 64, vrow.data());
        std::memcpy(vdq_all.data() + (size_t) q * row, vrow.data(), row * sizeof(float));
    }

    std::vector<float> q((size_t) 4 * 64);
    for (auto& x : q) x = nd(rng) * kQkScale;

    // a position inside the window: hot_start 0, nothing cold
    {
        const std::vector<int32_t> pos = {100};
        int kv_start = -1, n_kv = -1, ring = -1, hot = -2;
        kv.attn_args(1, 100, &kv_start, &n_kv, &ring, &hot);
        check(hot == 0 && n_kv == 101, "attn_args(1, 100): hot_start 0 (the window covers it all)");
        std::vector<float> want((size_t) 4 * 64);
        ref_attention(q.data(), kdq_all.data(), vdq_all.data(), want.data(), pos.data(), 4, 4, 2, 64,
                      0, 0, 101);
        float* dq = dup(q);
        int32_t* dpos = dup(pos);
        float* dout = dzero(q.size());
        gk::attn_fwd_f32(dq, kv.view(1, 100), dout, dpos, 4, n_kv, 4, 2, 64, 0, kv_start, ring,
                         nullptr);
        lck("hybrid streamed inside window");
        const std::vector<float> got = ddown(dout, q.size());
        check(all_close(got.data(), want.data(), q.size()),
              "a position inside the window == the reference (no cold read)");
        ck(cudaFree(dq), "free");
        ck(cudaFree(dpos), "free");
        ck(cudaFree(dout), "free");
    }

    // now the rest of the history: the window moves to [19520, 39999], [0, 19519] goes cold
    fill_cache(kv, 1, 101, n_pos - 1, k_all.data(), v_all.data(), 2, 64);

    // position 39999: the window holds [19520, 39999], the cold copy [0, 19519] - the slow path
    // (n_kv 40000 > kScoreMax): the three passes read the q4 pool hot AND cold
    {
        const std::vector<int32_t> pos = {39999};
        int kv_start = -1, n_kv = -1, ring = -1, hot = -2;
        kv.attn_args(1, 39999, &kv_start, &n_kv, &ring, &hot);
        check(kv_start == 0 && n_kv == 40000 && ring == 20480 && hot == 19520,
              "attn_args(1, 39999) = (0, 40000, 20480), hot_start 19520");
        std::vector<float> want((size_t) 4 * 64);
        ref_attention(q.data(), kdq_all.data(), vdq_all.data(), want.data(), pos.data(), 4, 4, 2, 64,
                      0, 0, (int) n_pos);
        float* dq = dup(q);
        int32_t* dpos = dup(pos);
        float *dout = nullptr, *dout2 = nullptr;
        ck(cudaMalloc(&dout, q.size() * 4), "malloc out streamed");
        ck(cudaMalloc(&dout2, q.size() * 4), "malloc out unstreamed");
        gk::attn_fwd_f32(dq, kv.view(1, 39999), dout, dpos, 4, n_kv, 4, 2, 64, 0, kv_start, ring,
                         nullptr);
        lck("hybrid streamed full");
        gk::attn_fwd_f32(dq, kv2.view(1, 39999), dout2, dpos, 4, n_kv, 4, 2, 64, 0, 0, 0, nullptr);
        lck("hybrid unstreamed full");
        const std::vector<float> got = ddown(dout, q.size());
        const std::vector<float> got2 = ddown(dout2, q.size());
        check(all_close(got.data(), want.data(), q.size()),
              "streamed attention == the full-history reference (hot VRAM + cold pinned RAM)");
        std::printf("    measured max rel %.3e, max abs %.3e\n",
                    max_rel(got.data(), want.data(), q.size()), max_abs(got.data(), want.data(), q.size()));
        check(bitwise_eq(got.data(), got2.data(), q.size()),
              "streamed == unstreamed BITWISE (the same bytes, the same math)");
        ck(cudaFree(dq), "free");
        ck(cudaFree(dpos), "free");
        ck(cudaFree(dout), "free");
        ck(cudaFree(dout2), "free");
    }

    // the SWA layer under streaming: the device ring, hot_start -1, unchanged behaviour
    {
        const std::vector<int32_t> pos = {39999};
        int kv_start = -1, n_kv = -1, ring = -1, hot = -2;
        kv.attn_args(0, 39999, &kv_start, &n_kv, &ring, &hot);
        check(kv_start == 39936 && n_kv == 64 && ring == 64 && hot == -1,
              "SWA layer: (39936, 64, 64), hot_start -1 (never streamed)");
        std::vector<float> want((size_t) 4 * 64);
        ref_attention(q.data(), kdq_all.data() + (size_t) 39936 * row,
                      vdq_all.data() + (size_t) 39936 * row, want.data(), pos.data(), 4, 4, 2, 64,
                      64, 39936, 64);
        float* dq = dup(q);
        int32_t* dpos = dup(pos);
        float* dout = dzero(q.size());
        gk::attn_fwd_f32(dq, kv.view(0, 39999), dout, dpos, 4, n_kv, 4, 2, 64, 64, kv_start, ring,
                         nullptr);
        lck("hybrid streamed SWA");
        const std::vector<float> got = ddown(dout, q.size());
        check(all_close(got.data(), want.data(), q.size()), "the SWA layer == its window reference");
        ck(cudaFree(dq), "free");
        ck(cudaFree(dpos), "free");
        ck(cudaFree(dout), "free");
    }
    kv.close();
    kv2.close();
}

}  // namespace

int main() {
    int ndev = 0;
    const cudaError_t e = cudaGetDeviceCount(&ndev);
    if (e != cudaSuccess || ndev <= 0) {
        std::printf("gemma4_kv_cache_test: SKIPPED - no HIP device (%s)\n",
                    e == cudaSuccess ? "device count 0" : cudaGetErrorString(e));
        return 77;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess)
        std::printf("gemma4 KV cache vs the block_forward:357-382 mirror (device: %s)\n", prop.name);
    test_slot_mapping();
    test_ring_eviction();
    test_ring_exact();
    test_full_history();
    test_sweep_positions();
    test_real_shapes();
    test_int8_format();
    test_hybrid_format();
    test_streaming();
    test_hybrid_streaming();
    std::printf(g_fail ? "FAILED (%d)\n" : "ALL PASSED\n", g_fail);
    return g_fail ? 1 : 0;
}
