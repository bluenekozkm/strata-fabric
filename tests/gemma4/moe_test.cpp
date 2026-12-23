// tests/gemma4/moe_test.cpp - the Gemma 4 MoE kernels (task 009: src/gemma4/gemma4_kernels.cuh's
// router_gemma4 / expert_ffn_gelu / dense_ffn_gelu) against the HOST oracle
// (include/strata/gemma4/host_reference.hpp, strata::gemma4::ref): the MoE branch
// (host_reference.hpp:453-538), expert_ffn (:156-172), the inline dense FFN (block_forward
// :404-451) and the dequantizers (strata::dequantize_* via ref::dequant_range, task 006's
// verified transcriptions).  Synthetic only: no model, no GGUF, bounded allocations (the largest
// buffers are the router's ~1.4 MB weight + ~1.1 MB inputs).
//
//   * dequant cross-check: every supported type (F32, F16, BF16, Q8_0, Q5_0, Q4_K, Q6_K),
//     element-by-element, BITWISE, device dev_dequant_elem vs ref::dequant_range - the kernels'
//     dequant must be the host's exact bits (the *_rn intrinsics keep the compilers from fusing
//     "d1 * q - m1" into one FMA; the te_dequant.cu precedent).
//   * router: the (128, 8) shape at the real width (n_embd 2816), 100 fixed-seed random rows -
//     kernel ids EXACTLY equal the test-side prologue (unweighted rms, * 1/sqrt(n_embd), *
//     ffn_gate_inp.scale [n_embd] - the GRAPH's length, see the kernel section header) +
//     ref::softmax_top8; weights agree within the
//     gate and sum to 1 per row; the single-row and multi-row APIs agree; the null-scale case
//     (the oracle's empty-scale guard) matches.  Plus the (128, 8) edges: all-tied experts (ties
//     by SMALLER INDEX FIRST), a top tie, k = 1, k = n_expert, k > n_expert (the oracle's clamp:
//     only min(k, n_expert) entries written, the rest of the row untouched), n_expert = 1.
//   * expert FFN: top-k weighted sum vs the oracle's expert_ffn + the (oe * sc) * w combine
//     (the DOWN scale FIRST, :525-527) over dequantized slabs - Q4_K/Q8_0 (this file's expert
//     types), Q6_K/Q8_0, Q4_K/Q5_0, Q8_0/Q8_0, with and without down_scales.
//   * dense FFN: the shared branch (NO scales) vs a line-by-line mirror of block_forward:404-451
//     - the Q8_0/Q5_0 dense-down mix (layout.hpp:28, task 003) plus Q6_K/Q4_K/F16/BF16/F32.
//   * the GELU-not-SwiGLU guard: a hand case where gate.h = -1, up.h = 1, so out[0] = gelu(-1) =
//     -0.1587...; silu(-1) = -0.2689... differs by ~0.11, so a SwiGLU kernel FAILS this test.
//     Checked through BOTH the dense and the expert path.
//
// Weight scales (the FFN's kQkScale, attention_test.cpp:61-69's pattern): the quantised blobs'
// f16 scale fields are drawn from the SUBNORMAL range (|d| ~ 2^-20 .. 2^-14) and the F16/BF16
// element types are generated at the same effective weight scale (|v| ~ 2^-12 .. 2^-7), with the
// inputs at N(0, 1).  At larger weight scales the ORACLE's own f32 sequential dots
// (host_reference.hpp:163, 169, 420, 430, 448) differ from the kernels' double-accumulated ones by
// the oracle's OWN rounding - measured here: ~5e-5 absolute at |v| ~ 2.5 (F16/BF16 blobs, n_embd
// 256), already past the 1e-6 absolute gate for near-zero outputs; the error grows with the weight
// scale and the dot width, so at the real shapes (n_embd 2816, n_ff 704, production Q4_K scales)
// it is the accuracy floor - task 014's parity tolerance has to live with it, same note as
// attention_test.  Scaled down, the measured kernel-vs-oracle differences are ~1e-9 absolute -
// the gate then measures the kernel's LOGIC (dequant indices, scale order, accumulation order),
// which is what this test is for.  The router's matvec is the exception: f32 SEQUENTIAL with the
// *_rn intrinsics, bit-exact against the oracle, so its rows run at production-like scales.
//
// Needs a HIP device: without one the test exits 77 (ctest SKIP_RETURN_CODE 77, the repo's GPU-test
// pattern); a CPU-only configure does not register it at all (cmake/strata_gpu_engine.cmake).
//
//   build: cmake --build build-hip --target gemma4_moe_test
//   run:   ./build-hip/gemma4_moe_test

#include "gemma4_kernels.cuh"

#include "strata/gemma4/host_reference.hpp"
#include "strata/kernels/native_router.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

namespace ref = strata::gemma4::ref;
namespace gk = gemma4k;

namespace {

constexpr uint32_t kSeed = 20261222u;   // fixed seed: every vector below is reproducible
constexpr float kEps = 1e-6f;           // the geometry's rms_eps (gemma4's attention.layer_norm_rms_epsilon)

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

bool bitwise_same(const float* a, const float* b, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        union { uint32_t u; float f; } x, y;
        x.f = a[i];
        y.f = b[i];
        if (x.u != y.u) return false;
    }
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

std::vector<int32_t> ddown32(const int32_t* d, size_t n) {
    std::vector<int32_t> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(int32_t), cudaMemcpyDeviceToHost), "cudaMemcpy D2H");
    return h;
}

// --------------------------------------------------------------------------------------------
// the test-side device kernel for the dequant cross-check: one element per thread, straight
// through gk::dev_dequant_elem - the same function the FFN kernels call
// --------------------------------------------------------------------------------------------

__global__ void k_dequant_all(uint32_t type, const uint8_t* blob, float* out, int64_t n) {
    const int64_t stride = (int64_t)gridDim.x * (int64_t)blockDim.x;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        out[i] = gk::dev_dequant_elem(type, blob, i);
}

// --------------------------------------------------------------------------------------------
// synthetic blob generators.  The f16 scale fields of the quantised types are drawn from the
// SUBNORMAL range (exp field 0, mantissa 16..1023 -> |d| ~ 2^-20 .. 2^-14): the FFN's kQkScale
// (the header note).  The F16/BF16 element types get every finite pattern (F16: exp field 0..30,
// subnormals included - the cross-check then also pins the device's subnormal normalisation loop
// against the host's; BF16: every pattern except the 0xFF exponent = Inf/NaN).
// --------------------------------------------------------------------------------------------

void put_u16_le(std::vector<uint8_t>& b, size_t pos, uint16_t v) {
    b[pos] = (uint8_t)(v & 0xFF);
    b[pos + 1] = (uint8_t)(v >> 8);
}

void put_f32_le(std::vector<uint8_t>& b, size_t pos, float f) {
    union { uint32_t u; float f; } x;
    x.f = f;
    b[pos] = (uint8_t)(x.u & 0xFF);
    b[pos + 1] = (uint8_t)((x.u >> 8) & 0xFF);
    b[pos + 2] = (uint8_t)((x.u >> 16) & 0xFF);
    b[pos + 3] = (uint8_t)((x.u >> 24) & 0xFF);
}

uint16_t subnormal_f16(std::mt19937& rng) {
    const uint32_t man = 16 + rng() % (1024u - 16u);   // |d| ~ 2^-20 .. 2^-14
    const uint32_t sign = rng() & 1u;
    return (uint16_t)((sign << 15) | man);              // exp field 0 = subnormal
}

/// n elements of `type` as one blob; n must be block-aligned for the quantised types (32 for
/// Q8_0/Q5_0, 256 for Q4_K/Q6_K - the same requirement the oracle's dequant_range carries).
/// `bounded` (the FFN tests): the F16/BF16 values stay at the quant types' effective weight
/// scale (|v| ~ 2^-12 .. 2^-7) so the oracle's OWN f32 sequential dots stay far inside the gate
/// (the kQkScale note above) - at O(1) weights its rounding error (~5e-5 absolute here) IS the
/// kernel-vs-oracle difference.  The dequant cross-check passes false: it compares BITS, no
/// arithmetic, and wants the full range (F16 subnormals, BF16 up to 2^127 included).
std::vector<uint8_t> gen_blob(uint32_t type, int64_t n, std::mt19937& rng, bool bounded = false) {
    const int64_t blk = type == gk::kTypeQ8_0 || type == gk::kTypeQ5_0 ? 32 : 256;
    if (type == gk::kTypeQ8_0 || type == gk::kTypeQ5_0 || type == gk::kTypeQ4_K ||
        type == gk::kTypeQ6_K)
        if (n % blk != 0) {
            std::fprintf(stderr, "gen_blob: n %lld not block-aligned for type %u\n", (long long) n, type);
            std::exit(2);
        }
    std::vector<uint8_t> b;
    switch (type) {
        case gk::kTypeF32: {
            b.resize((size_t)n * 4);
            std::normal_distribution<float> nd(0.0f, 0.01f);
            for (int64_t i = 0; i < n; ++i) put_f32_le(b, (size_t)i * 4, nd(rng));
            break;
        }
        case gk::kTypeF16: {
            b.resize((size_t)n * 2);
            for (int64_t i = 0; i < n; ++i) {
                // bounded: exp field 3..8 -> |v| ~ 2^-12 .. 2^-7, the quant types' effective
                // weight scale (the kQkScale note); else 0..30 (subnormals + normals)
                const uint32_t e = bounded ? (3u + rng() % 6u) : (rng() % 31u);
                const uint32_t man = rng() % 1024u;
                put_u16_le(b, (size_t)i * 2, (uint16_t)(((rng() & 1u) << 15) | (e << 10) | man));
            }
            break;
        }
        case gk::kTypeBF16: {
            b.resize((size_t)n * 2);
            for (int64_t i = 0; i < n; ++i) {
                uint32_t bits = 0;
                for (;;) {
                    bits = rng() & 0xFFFFu;
                    const uint32_t e = (bits >> 7) & 0xFFu;
                    // bounded: exp field 115..120 -> |v| ~ 2^-12 .. 2^-7; else every pattern but
                    // 0xFF (Inf/NaN)
                    if (bounded ? (e >= 115u && e <= 120u) : (e != 0xFFu)) break;
                }
                put_u16_le(b, (size_t)i * 2, (uint16_t)bits);
            }
            break;
        }
        case gk::kTypeQ8_0: {   // 34 B: fp16 d, 32 int8
            const int64_t nb = n / 32;
            b.resize((size_t)nb * 34);
            for (int64_t i = 0; i < nb; ++i) {
                uint8_t* p = b.data() + (size_t)i * 34;
                put_u16_le(b, (size_t)i * 34, subnormal_f16(rng));
                for (int j = 0; j < 32; ++j) p[2 + j] = (uint8_t)(rng() & 0xFF);
            }
            break;
        }
        case gk::kTypeQ5_0: {   // 22 B: fp16 d, qh[4], qs[16]
            const int64_t nb = n / 32;
            b.resize((size_t)nb * 22);
            for (int64_t i = 0; i < nb; ++i) {
                uint8_t* p = b.data() + (size_t)i * 22;
                put_u16_le(b, (size_t)i * 22, subnormal_f16(rng));
                for (int j = 0; j < 20; ++j) p[2 + j] = (uint8_t)(rng() & 0xFF);
            }
            break;
        }
        case gk::kTypeQ4_K: {   // 144 B: fp16 d, fp16 dmin, scales[12], qs[128]
            const int64_t nb = n / 256;
            b.resize((size_t)nb * 144);
            for (int64_t i = 0; i < nb; ++i) {
                uint8_t* p = b.data() + (size_t)i * 144;
                put_u16_le(b, (size_t)i * 144, subnormal_f16(rng));
                put_u16_le(b, (size_t)i * 144 + 2, subnormal_f16(rng));
                for (int j = 0; j < 140; ++j) p[4 + j] = (uint8_t)(rng() & 0xFF);
            }
            break;
        }
        case gk::kTypeQ6_K: {   // 210 B: ql[128], qh[64], sc[16], fp16 d LAST
            const int64_t nb = n / 256;
            b.resize((size_t)nb * 210);
            for (int64_t i = 0; i < nb; ++i) {
                uint8_t* p = b.data() + (size_t)i * 210;
                for (int j = 0; j < 208; ++j) p[j] = (uint8_t)(rng() & 0xFF);
                put_u16_le(b, (size_t)i * 210 + 208, subnormal_f16(rng));
            }
            break;
        }
        default:
            std::fprintf(stderr, "gen_blob: unsupported type %u\n", type);
            std::exit(2);
    }
    return b;
}

/// The host's dequantised f32 of one blob (ref::dequant_tensor - the oracle's own call).
std::vector<float> host_dequant(uint32_t type, const std::vector<uint8_t>& blob, int64_t n) {
    std::vector<float> out((size_t)n);
    ref::dequant_tensor(type, blob.data(), out.data(), n);
    return out;
}

// --------------------------------------------------------------------------------------------
// host references, written FROM the oracle (never from the kernels)
// --------------------------------------------------------------------------------------------

/// The router's logits for one row: the oracle's prologue + matvec, host_reference.hpp:488-507 -
/// unweighted rms_norm (:496), * 1/sqrt(n_embd) (:493, 498), * ffn_gate_inp.scale (:499, the
/// oracle's :466 copy of the GRAPH's [n_embd] length, gemma4.cpp:115/319), then rmat[e] . r,
/// f32 sequential (:502-505).  inp_w is [n_embd][n_expert] (the engine transposes the GGUF blob's
/// rows at load; the kernel's contract - moe_test feeds the kernel the same layout the engine does).
std::vector<float> ref_router_logits(const float* xrow, const float* inp_w,
                                     const float* inp_scale, int n_embd, int n_expert) {
    std::vector<float> r((size_t)n_embd);
    ref::rms_norm(xrow, r.data(), nullptr, n_embd, kEps);
    const float inv_sqrt = 1.0f / std::sqrt((float)n_embd);
    for (int i = 0; i < n_embd; ++i) {
        r[(size_t)i] *= inv_sqrt;
        if (inp_scale) r[(size_t)i] *= inp_scale[i];
    }
    std::vector<float> logits((size_t)n_expert);
    for (int e = 0; e < n_expert; ++e) {
        float acc = 0.0f;
        for (int i = 0; i < n_embd; ++i)
            acc += inp_w[(size_t) i * (size_t) n_expert + (size_t) e] * r[(size_t) i];
        logits[(size_t)e] = acc;
    }
    return logits;
}

/// The oracle's MoE expert sum for one token (:513-528): per selected expert, expert_ffn on the
/// DEQUANTISED slabs, then moe[o] += (oe[o] * sc) * wts[s] - the down scale FIRST (:525-527),
/// f32, s ascending.  The blobs are the task-012 per-expert slabs.
std::vector<float> ref_expert_sum(const float* h2, const std::vector<uint8_t>& gu_blob,
                                  uint32_t gu_type, const std::vector<uint8_t>& dn_blob,
                                  uint32_t dn_type, const float* down_scales, const int32_t* ids,
                                  const float* weights, int n_embd, int n_ff, int k) {
    const int64_t gu_n = (int64_t)2 * (int64_t)n_ff * (int64_t)n_embd;
    const int64_t dn_n = (int64_t)n_embd * (int64_t)n_ff;
    const int64_t gu_slab = gk::quant_blob_bytes(gu_type, gu_n);
    const int64_t dn_slab = gk::quant_blob_bytes(dn_type, dn_n);
    std::vector<float> out((size_t)n_embd, 0.0f);
    std::vector<float> gu((size_t)gu_n), dn((size_t)dn_n), oe((size_t)n_embd);
    for (int s = 0; s < k; ++s) {
        const int e = ids[s];
        ref::dequant_tensor(gu_type, gu_blob.data() + (size_t)e * (size_t)gu_slab, gu.data(), gu_n);
        ref::dequant_tensor(dn_type, dn_blob.data() + (size_t)e * (size_t)dn_slab, dn.data(), dn_n);
        ref::expert_ffn(h2, gu.data(), dn.data(), n_embd, n_ff, oe.data());
        const float sc = down_scales ? down_scales[e] : 1.0f;   // :525
        for (int o = 0; o < n_embd; ++o)
            out[(size_t)o] += (oe[(size_t)o] * sc) * weights[s];   // :527
    }
    return out;
}

/// The oracle's shared-branch (dense) FFN for one token, block_forward:404-451 LINE BY LINE
/// (the oracle inlines it; no standalone function - recorded deviation, like attention_test's
/// ref_attention): gate/up are separate [n_ff][n_embd] projections, act = gelu(gate)*up
/// (:436-442), then down @ act, f32 sequential (:443-450).  NO scales anywhere (:404-451).
std::vector<float> ref_dense_ffn(const float* h, const float* gate, const float* up,
                                 const float* down, int n_embd, int n_ff) {
    std::vector<float> act((size_t)n_ff), out((size_t)n_embd);
    for (int r = 0; r < n_ff; ++r) {
        float g = 0.0f, u = 0.0f;
        const float* gr = gate + (size_t)r * (size_t)n_embd;
        const float* ur = up + (size_t)r * (size_t)n_embd;
        for (int i = 0; i < n_embd; ++i) {
            g += gr[i] * h[i];
            u += ur[i] * h[i];
        }
        act[(size_t)r] = ref::gelu_tanh(g) * u;
    }
    for (int o = 0; o < n_embd; ++o) {
        float acc = 0.0f;
        const float* dr = down + (size_t)o * (size_t)n_ff;
        for (int r = 0; r < n_ff; ++r) acc += dr[r] * act[(size_t)r];
        out[(size_t)o] = acc;
    }
    return out;
}

// --------------------------------------------------------------------------------------------
// the dequant cross-check: every supported type, bitwise, device vs the host oracle
// --------------------------------------------------------------------------------------------

void test_dequant_crosscheck() {
    std::printf("dequant cross-check (device dev_dequant_elem vs ref::dequant_range, bitwise):\n");
    struct tc { uint32_t type; int64_t n; const char* name; };
    const tc cases[] = {
        {gk::kTypeF32, 4096, "F32"},   {gk::kTypeF16, 4096, "F16 (subnormals + normals)"},
        {gk::kTypeBF16, 4096, "BF16"}, {gk::kTypeQ8_0, 2048, "Q8_0"},
        {gk::kTypeQ5_0, 2048, "Q5_0"}, {gk::kTypeQ4_K, 4096, "Q4_K"},
        {gk::kTypeQ6_K, 4096, "Q6_K"},
    };
    std::mt19937 rng(kSeed + 1);
    for (const tc& c : cases) {
        const std::vector<uint8_t> blob = gen_blob(c.type, c.n, rng);
        check((int64_t)blob.size() == gk::quant_blob_bytes(c.type, c.n),
              (std::string(c.name) + ": blob size == quant_blob_bytes").c_str());
        const std::vector<float> want = host_dequant(c.type, blob, c.n);
        uint8_t* dblob = nullptr;
        ck(cudaMalloc(&dblob, blob.size()), "cudaMalloc blob");
        ck(cudaMemcpy(dblob, blob.data(), blob.size(), cudaMemcpyHostToDevice), "H2D blob");
        float* dgot = dzero((size_t)c.n);
        const int blocks = (int)((c.n + 255) / 256);
        k_dequant_all<<<blocks, 256>>>(c.type, dblob, dgot, c.n);
        lck(c.name);
        const std::vector<float> got = ddown(dgot, (size_t)c.n);
        check(bitwise_same(got.data(), want.data(), (size_t)c.n),
              (std::string(c.name) + ": all " + std::to_string(c.n) + " elements bitwise equal").c_str());
        ck(cudaFree(dblob), "free");
        ck(cudaFree(dgot), "free");
    }
}

// --------------------------------------------------------------------------------------------
// the router: (128, 8) at the real width, 100 random rows, exact ids
// --------------------------------------------------------------------------------------------

void test_router_random() {
    std::printf("router (128 experts / top-8, n_embd 2816), 100 random rows vs the oracle:\n");
    // the decision record: the native router's allowlist is (512,10)/(256,8) - (128,8) needs the
    // local kernel (src/kernels/cuda/native_router.cu:236)
    check(!strata::kernels::native_router_topk_supported(128, 8) &&
              strata::kernels::native_router_topk_supported(512, 10) &&
              strata::kernels::native_router_topk_supported(256, 8),
          "the native router allowlist is (512,10)/(256,8): (128,8) is the local kernel's");

    const int n_embd = 2816, n_expert = 128, k = 8, n_rows = 100;
    std::mt19937 rng(kSeed + 2);
    std::normal_distribution<float> nx(0.0f, 1.0f);
    std::normal_distribution<float> nw(0.0f, 0.1f);   // logits std ~ 0.1: the rms normalization
                                                      // (mean x^2 ~ 1) and the 1/sqrt(n_embd)
                                                      // factor cancel the width
    std::vector<float> x((size_t)n_rows * (size_t)n_embd);
    std::vector<float> inp_w((size_t)n_expert * (size_t)n_embd);
    std::vector<float> inp_scale((size_t)n_embd);
    for (auto& v : x) v = nx(rng);
    for (auto& v : inp_w) v = nw(rng);
    for (auto& v : inp_scale) v = 0.9f + 0.2f * (float)(rng() % 1000) / 1000.0f;   // U(0.9, 1.1)

    float* dx = dup(x);
    float* dw = dup(inp_w);
    float* ds = dup(inp_scale);
    int32_t* dids = nullptr;
    float* dwts = nullptr;
    ck(cudaMalloc(&dids, (size_t)n_rows * (size_t)k * sizeof(int32_t)), "cudaMalloc ids");
    ck(cudaMalloc(&dwts, (size_t)n_rows * (size_t)k * sizeof(float)), "cudaMalloc weights");
    gk::router_gemma4_multi(dx, dw, ds, n_embd, n_expert, k, kEps, dids, dwts, n_rows, nullptr);
    lck("router_gemma4_multi");
    const std::vector<int32_t> gids = ddown32(dids, (size_t)n_rows * (size_t)k);
    const std::vector<float> gwts = ddown(dwts, (size_t)n_rows * (size_t)k);

    // the single-row API on row 0 must equal the multi-row API's row 0
    int32_t* dids1 = nullptr;
    float* dwts1 = nullptr;
    ck(cudaMalloc(&dids1, (size_t)k * sizeof(int32_t)), "cudaMalloc ids1");
    ck(cudaMalloc(&dwts1, (size_t)k * sizeof(float)), "cudaMalloc weights1");
    gk::router_gemma4(dx, dw, ds, n_embd, n_expert, k, kEps, dids1, dwts1, nullptr);
    lck("router_gemma4 (single row)");
    const std::vector<int32_t> gids1 = ddown32(dids1, (size_t)k);
    const std::vector<float> gwts1 = ddown(dwts1, (size_t)k);

    int id_mismatch = 0, sum_bad = 0, w_bad = 0;
    double w_rel = 0, w_abs = 0, sum_err = 0;
    std::vector<int32_t> rid((size_t)k);
    std::vector<float> rw((size_t)k);
    std::vector<int32_t> rid0((size_t)k);   // row 0's reference, for the single-row API check
    std::vector<float> rw0((size_t)k);
    for (int t = 0; t < n_rows; ++t) {
        const std::vector<float> logits =
            ref_router_logits(x.data() + (size_t)t * (size_t)n_embd, inp_w.data(), inp_scale.data(),
                              n_embd, n_expert);
        ref::softmax_top8(logits.data(), n_expert, k, rid.data(), rw.data());
        if (t == 0) {
            rid0 = rid;
            rw0 = rw;
        }
        for (int s = 0; s < k; ++s) {
            if (gids[(size_t)t * (size_t)k + (size_t)s] != rid[(size_t)s]) ++id_mismatch;
            const double a = gwts[(size_t)t * (size_t)k + (size_t)s], b = rw[(size_t)s];
            if (!close(a, b)) ++w_bad;
            w_rel = std::max(w_rel, std::fabs(a - b) / std::max(std::fabs(b), 1e-12));
            w_abs = std::max(w_abs, std::fabs(a - b));
        }
        double sum = 0;
        for (int s = 0; s < k; ++s) sum += gwts[(size_t)t * (size_t)k + (size_t)s];
        sum_err = std::max(sum_err, std::fabs(sum - 1.0));
        if (std::fabs(sum - 1.0) > 1e-6) ++sum_bad;
    }
    check(id_mismatch == 0, (("ids exact on all " + std::to_string(n_rows) + " rows (mismatches: ") +
                             std::to_string(id_mismatch) + ")").c_str());
    check(sum_bad == 0, ("weights sum to 1 per row (max |sum - 1| = " + std::to_string(sum_err) +
                         ")").c_str());
    std::printf("  router weights: max_rel %.3e  max_abs %.3e  (gate 1e-5 rel / 1e-6 abs)\n", w_rel,
                w_abs);
    check(w_bad == 0, "weights within the gate (printed above)");

    // the single-row API: row 0 only (it is the decode shape) - against the oracle's row 0 AND
    // against the multi-row API's row 0 (same kernel, grid 1 vs grid n_rows)
    int single_bad = 0;
    for (int s = 0; s < k; ++s) {
        if (gids1[(size_t)s] != rid0[(size_t)s]) ++single_bad;
        if (!close(gwts1[(size_t)s], rw0[(size_t)s])) ++single_bad;
        if (gids1[(size_t)s] != gids[(size_t)s]) ++single_bad;
        if (!close(gwts1[(size_t)s], gwts[(size_t)s])) ++single_bad;
    }
    check(single_bad == 0,
          "single-row router_gemma4 == the oracle's row 0 == the multi-row API's row 0");

    // the null-scale case (the oracle's empty-scale guard, host_reference.hpp:499)
    gk::router_gemma4_multi(dx, dw, nullptr, n_embd, n_expert, k, kEps, dids, dwts, n_rows,
                            nullptr);
    lck("router_gemma4_multi (null inp_scale)");
    const std::vector<int32_t> gids_n = ddown32(dids, (size_t)n_rows * (size_t)k);
    int id_mismatch_n = 0;
    for (int t = 0; t < n_rows; ++t) {
        const std::vector<float> logits =
            ref_router_logits(x.data() + (size_t)t * (size_t)n_embd, inp_w.data(), nullptr, n_embd,
                              n_expert);
        ref::softmax_top8(logits.data(), n_expert, k, rid.data(), rw.data());
        for (int s = 0; s < k; ++s)
            if (gids_n[(size_t)t * (size_t)k + (size_t)s] != rid[(size_t)s]) ++id_mismatch_n;
    }
    check(id_mismatch_n == 0, ("null inp_scale: ids exact on all rows (mismatches: " +
                               std::to_string(id_mismatch_n) + ")").c_str());

    ck(cudaFree(dx), "free");
    ck(cudaFree(dw), "free");
    ck(cudaFree(ds), "free");
    ck(cudaFree(dids), "free");
    ck(cudaFree(dwts), "free");
    ck(cudaFree(dids1), "free");
    ck(cudaFree(dwts1), "free");
}

// --------------------------------------------------------------------------------------------
// the (128, 8) top-k edges: ties, duplicates, k = 1, k = n_expert, k > n_expert, n_expert = 1
// --------------------------------------------------------------------------------------------

void test_router_edges() {
    std::printf("router top-k edges (ties by smaller index, clamps):\n");
    const int n_embd = 16;   // the prologue is width-agnostic; keep the edges small
    std::mt19937 rng(kSeed + 3);
    std::normal_distribution<float> nx(0.0f, 1.0f);

    auto run_case = [&](const std::vector<float>& inp_w, int n_expert, int k,
                        const std::vector<float>& xrow, const float* inp_scale,
                        std::vector<int32_t>& gids, std::vector<float>& gwts) {
        float* dw = dup(inp_w);
        float* dx = dup(xrow);
        float* ds = nullptr;
        if (inp_scale) {   // [n_embd] scale (the caller passes nullptr for the no-scale case)
            ck(cudaMalloc(&ds, (size_t)n_embd * sizeof(float)), "cudaMalloc scale");
            ck(cudaMemcpy(ds, inp_scale, (size_t)n_embd * sizeof(float), cudaMemcpyHostToDevice),
               "H2D scale");
        }
        int32_t* dids = nullptr;
        float* dwts = nullptr;
        ck(cudaMalloc(&dids, (size_t)k * sizeof(int32_t)), "cudaMalloc ids");
        ck(cudaMalloc(&dwts, (size_t)k * sizeof(float)), "cudaMalloc weights");
        gk::router_gemma4(dx, dw, ds, n_embd, n_expert, k, kEps, dids, dwts, nullptr);
        lck("router edge case");
        gids = ddown32(dids, (size_t)k);
        gwts = ddown(dwts, (size_t)k);
        ck(cudaFree(dw), "free");
        ck(cudaFree(dx), "free");
        if (ds) ck(cudaFree(ds), "free");
        ck(cudaFree(dids), "free");
        ck(cudaFree(dwts), "free");
    };
    auto ref_case = [&](const std::vector<float>& inp_w, int n_expert, int k,
                        const std::vector<float>& xrow, const float* inp_scale,
                        std::vector<int32_t>& rid, std::vector<float>& rw) {
        const std::vector<float> logits =
            ref_router_logits(xrow.data(), inp_w.data(), inp_scale, n_embd, n_expert);
        rid.resize((size_t)std::min(k, n_expert));
        rw.resize((size_t)std::min(k, n_expert));
        ref::softmax_top8(logits.data(), n_expert, k, rid.data(), rw.data());
    };

    {   // all experts tied: identical inp_w columns -> identical logits -> ids 0,1 (k = 2), 0.5/0.5
        const int n_expert = 4, k = 2;
        std::vector<float> inp_w((size_t)n_expert * (size_t)n_embd);
        for (int i = 0; i < n_embd; ++i)
            for (int e = 0; e < n_expert; ++e)
                inp_w[(size_t)i * (size_t)n_expert + (size_t)e] = (float)(i % 5) * 0.25f - 0.5f;
        std::vector<float> xrow((size_t)n_embd);
        for (auto& v : xrow) v = nx(rng);
        std::vector<int32_t> gids, rid;
        std::vector<float> gwts, rw;
        run_case(inp_w, n_expert, k, xrow, nullptr, gids, gwts);
        ref_case(inp_w, n_expert, k, xrow, nullptr, rid, rw);
        check(gids == rid && gids[0] == 0 && gids[1] == 1,
              "all tied: ids = the two smallest indices, in order");
        check(close(gwts[0], 0.5) && close(gwts[1], 0.5) && close(gwts[0] + gwts[1], 1.0),
              "all tied: weights 0.5 / 0.5, sum 1");
    }
    {   // a top tie between non-adjacent experts: columns 1 and 3 identical and the largest
        const int n_expert = 5, k = 2;
        std::vector<float> inp_w((size_t)n_expert * (size_t)n_embd, 0.0f);
        for (int i = 0; i < n_embd; ++i) {
            inp_w[(size_t)i * (size_t)n_expert + (size_t)1] = 2.0f + (float)(i % 3);
            inp_w[(size_t)i * (size_t)n_expert + (size_t)3] =
                inp_w[(size_t)i * (size_t)n_expert + (size_t)1];   // column 3 == column 1: the tie
            inp_w[(size_t)i * (size_t)n_expert + (size_t)0] = -1.0f;
            inp_w[(size_t)i * (size_t)n_expert + (size_t)2] = -2.0f;
            inp_w[(size_t)i * (size_t)n_expert + (size_t)4] = 0.5f;
        }
        std::vector<float> xrow((size_t)n_embd, 1.0f);
        std::vector<int32_t> gids, rid;
        std::vector<float> gwts, rw;
        run_case(inp_w, n_expert, k, xrow, nullptr, gids, gwts);
        ref_case(inp_w, n_expert, k, xrow, nullptr, rid, rw);
        check(gids == rid && gids[0] == 1 && gids[1] == 3,
              "top tie between experts 1 and 3: smaller index first, matching the oracle");
    }
    {   // k > n_expert: the oracle's clamp (kk = min(k, n_expert)); only kk entries written
        const int n_expert = 4, k = 6;
        std::vector<float> inp_w((size_t)n_expert * (size_t)n_embd);
        for (int e = 0; e < n_expert; ++e)
            for (int i = 0; i < n_embd; ++i)
                inp_w[(size_t)i * (size_t)n_expert + (size_t)e] = (float)(e + 1) * 0.5f;
        std::vector<float> xrow((size_t)n_embd, 1.0f);
        // sentinels: the kernel must leave entries [kk, k) untouched
        std::vector<int32_t> hids((size_t)k, -777);
        std::vector<float> hwts((size_t)k, -99.0f);
        float* dw = dup(inp_w);
        float* dx = dup(xrow);
        int32_t* dids = dup(hids);
        float* dwts = dup(hwts);
        gk::router_gemma4(dx, dw, nullptr, n_embd, n_expert, k, kEps, dids, dwts, nullptr);
        lck("router k > n_expert");
        const std::vector<int32_t> gids = ddown32(dids, (size_t)k);
        const std::vector<float> gwts = ddown(dwts, (size_t)k);
        std::vector<int32_t> rid;
        std::vector<float> rw;
        ref_case(inp_w, n_expert, k, xrow, nullptr, rid, rw);   // kk = 4 entries
        bool ok = gids.size() == (size_t)k && gwts.size() == (size_t)k;
        for (int s = 0; s < n_expert; ++s) ok &= gids[(size_t)s] == rid[(size_t)s];
        for (int s = 0; s < n_expert; ++s) ok &= close(gwts[(size_t)s], rw[(size_t)s]);
        for (int s = n_expert; s < k; ++s) ok &= gids[(size_t)s] == -777 && gwts[(size_t)s] == -99.0f;
        check(ok, "k > n_expert: kk = min(k, n_expert) entries match the oracle, the rest untouched");
        ck(cudaFree(dw), "free");
        ck(cudaFree(dx), "free");
        ck(cudaFree(dids), "free");
        ck(cudaFree(dwts), "free");
    }
    {   // k = 1 (the argmax), k = n_expert (every expert, no duplicates), n_expert = 1
        const int n_expert = 6;
        std::vector<float> inp_w((size_t)n_expert * (size_t)n_embd);
        for (int e = 0; e < n_expert; ++e)
            for (int i = 0; i < n_embd; ++i)
                inp_w[(size_t)i * (size_t)n_expert + (size_t)e] =
                    (float)(e % 3) + 0.1f * (float)((i + e) % 7);
        std::vector<float> xrow((size_t)n_embd);
        for (auto& v : xrow) v = nx(rng);
        for (int k : {1, n_expert}) {
            std::vector<int32_t> gids, rid;
            std::vector<float> gwts, rw;
            run_case(inp_w, n_expert, k, xrow, nullptr, gids, gwts);
            ref_case(inp_w, n_expert, k, xrow, nullptr, rid, rw);
            bool ok = gids == rid;
            double sum = 0;
            for (size_t s = 0; s < gwts.size(); ++s) {
                ok &= close(gwts[s], rw[s]);
                sum += gwts[s];
            }
            for (size_t s = 1; s < gids.size(); ++s) ok &= gids[s] != gids[s - 1];   // no dups
            ok &= std::fabs(sum - 1.0) <= 1e-6;
            check(ok, (std::string("k = ") + std::to_string(k) +
                       (k == 1 ? " (the argmax)" : " = n_expert (every expert, no duplicates)") +
                       ": ids + weights + sum 1")
                          .c_str());
        }
        {   // n_expert = 1: the single expert wins with weight 1
            const int k = 1;
            std::vector<float> inp_w((size_t)n_embd, 0.5f);
            std::vector<int32_t> gids, rid;
            std::vector<float> gwts, rw;
            run_case(inp_w, 1, k, xrow, nullptr, gids, gwts);
            ref_case(inp_w, 1, k, xrow, nullptr, rid, rw);
            check(gids == rid && gids[0] == 0 && close(gwts[0], 1.0),
                  "n_expert = 1: ids = [0], weight = 1");
        }
    }
}

// --------------------------------------------------------------------------------------------
// the expert FFN: the top-k weighted sum vs the oracle's expert_ffn + combine
// --------------------------------------------------------------------------------------------

void test_expert_ffn() {
    std::printf("expert FFN (top-k weighted sum, down scale FIRST) vs the oracle:\n");
    const int n_embd = 256, n_ff = 64, n_expert = 8, k = 3;
    struct tc { uint32_t gu, dn; const char* name; };
    const tc cases[] = {
        {gk::kTypeQ4_K, gk::kTypeQ8_0, "Q4_K gate_up / Q8_0 down (this file's experts)"},
        {gk::kTypeQ6_K, gk::kTypeQ8_0, "Q6_K gate_up / Q8_0 down"},
        {gk::kTypeQ4_K, gk::kTypeQ5_0, "Q4_K gate_up / Q5_0 down (the dense-down mix type)"},
        {gk::kTypeQ8_0, gk::kTypeQ8_0, "Q8_0 gate_up / Q8_0 down"},
    };
    for (int seed = 0; seed < 2; ++seed) {
        std::mt19937 rng(kSeed + 10u + (uint32_t)seed);
        std::normal_distribution<float> nh(0.0f, 1.0f);
        std::uniform_real_distribution<float> u01(0.0f, 1.0f);
        std::uniform_real_distribution<float> usc(0.001f, 0.05f);   // ffn_down_exps.scale-like
        std::vector<float> h2((size_t)n_embd);
        for (auto& v : h2) v = nh(rng);
        // k distinct expert ids + positive weights renormalised to sum 1
        std::vector<int32_t> ids((size_t)n_expert);
        for (int e = 0; e < n_expert; ++e) ids[(size_t)e] = e;
        for (int i = n_expert - 1; i > 0; --i) std::swap(ids[(size_t)i], ids[(size_t)(rng() % (uint32_t)(i + 1))]);
        std::vector<float> wts((size_t)k);
        double wsum = 0;
        for (int s = 0; s < k; ++s) {
            wts[(size_t)s] = u01(rng);
            wsum += wts[(size_t)s];
        }
        for (auto& w : wts) w /= (float)wsum;

        for (const tc& c : cases) {
            const int64_t gu_n = (int64_t)2 * (int64_t)n_ff * (int64_t)n_embd;
            const int64_t dn_n = (int64_t)n_embd * (int64_t)n_ff;
            const int64_t gu_slab = gk::quant_blob_bytes(c.gu, gu_n);
            const int64_t dn_slab = gk::quant_blob_bytes(c.dn, dn_n);
            std::vector<uint8_t> gu_blob((size_t)n_expert * (size_t)gu_slab);
            std::vector<uint8_t> dn_blob((size_t)n_expert * (size_t)dn_slab);
            for (int e = 0; e < n_expert; ++e) {
                const std::vector<uint8_t> g = gen_blob(c.gu, gu_n, rng, true);
                const std::vector<uint8_t> d = gen_blob(c.dn, dn_n, rng, true);
                std::copy(g.begin(), g.end(), gu_blob.begin() + (size_t)e * (size_t)gu_slab);
                std::copy(d.begin(), d.end(), dn_blob.begin() + (size_t)e * (size_t)dn_slab);
            }
            std::vector<float> dsc((size_t)n_expert);
            for (auto& v : dsc) v = usc(rng);

            float* dh2 = dup(h2);
            uint8_t* dgu = dup(gu_blob);
            uint8_t* ddn = dup(dn_blob);
            float* dscd = dup(dsc);
            int32_t* dids = dup(ids);
            float* dwts = dup(wts);
            float* dout = dzero((size_t)n_embd);
            gk::expert_ffn_gelu(dh2, dgu, c.gu, ddn, c.dn, dscd, dids, dwts, n_embd, n_ff,
                                n_expert, k, dout, nullptr);
            lck(c.name);
            const std::vector<float> got = ddown(dout, (size_t)n_embd);
            const std::vector<float> want =
                ref_expert_sum(h2.data(), gu_blob, c.gu, dn_blob, c.dn, dsc.data(), ids.data(),
                               wts.data(), n_embd, n_ff, k);
            const double mr = max_rel(got.data(), want.data(), (size_t)n_embd);
            const double ma = max_abs(got.data(), want.data(), (size_t)n_embd);
            check(all_close(got.data(), want.data(), (size_t)n_embd),
                  (std::string("seed ") + std::to_string(seed) + ", " + c.name).c_str());
            std::printf("      max_rel %.3e  max_abs %.3e\n", mr, ma);

            ck(cudaFree(dh2), "free");
            ck(cudaFree(dgu), "free");
            ck(cudaFree(ddn), "free");
            ck(cudaFree(dscd), "free");
            ck(cudaFree(dids), "free");
            ck(cudaFree(dwts), "free");
            ck(cudaFree(dout), "free");
        }
    }
    {   // the null down_scales case (the oracle's empty-scale guard, host_reference.hpp:525)
        std::mt19937 rng(kSeed + 12);
        std::normal_distribution<float> nh(0.0f, 1.0f);
        std::vector<float> h2((size_t)n_embd);
        for (auto& v : h2) v = nh(rng);
        const int64_t gu_n = (int64_t)2 * (int64_t)n_ff * (int64_t)n_embd;
        const int64_t dn_n = (int64_t)n_embd * (int64_t)n_ff;
        const int64_t gu_slab = gk::quant_blob_bytes(gk::kTypeQ4_K, gu_n);
        const int64_t dn_slab = gk::quant_blob_bytes(gk::kTypeQ8_0, dn_n);
        std::vector<uint8_t> gu_blob((size_t)1 * (size_t)gu_slab), dn_blob((size_t)1 * (size_t)dn_slab);
        const std::vector<uint8_t> g = gen_blob(gk::kTypeQ4_K, gu_n, rng);
        const std::vector<uint8_t> d = gen_blob(gk::kTypeQ8_0, dn_n, rng);
        std::copy(g.begin(), g.end(), gu_blob.begin());
        std::copy(d.begin(), d.end(), dn_blob.begin());
        const std::vector<int32_t> ids = {0};
        const std::vector<float> wts = {1.0f};
        float* dh2 = dup(h2);
        uint8_t* dgu = dup(gu_blob);
        uint8_t* ddn = dup(dn_blob);
        int32_t* dids = dup(ids);
        float* dwts = dup(wts);
        float* dout = dzero((size_t)n_embd);
        gk::expert_ffn_gelu(dh2, dgu, gk::kTypeQ4_K, ddn, gk::kTypeQ8_0, nullptr, dids, dwts,
                            n_embd, n_ff, 1, 1, dout, nullptr);
        lck("expert FFN null down_scales");
        const std::vector<float> got = ddown(dout, (size_t)n_embd);
        const std::vector<float> want =
            ref_expert_sum(h2.data(), gu_blob, gk::kTypeQ4_K, dn_blob, gk::kTypeQ8_0, nullptr,
                           ids.data(), wts.data(), n_embd, n_ff, 1);
        check(all_close(got.data(), want.data(), (size_t)n_embd), "null down_scales: sc = 1, matches");
        ck(cudaFree(dh2), "free");
        ck(cudaFree(dgu), "free");
        ck(cudaFree(ddn), "free");
        ck(cudaFree(dids), "free");
        ck(cudaFree(dwts), "free");
        ck(cudaFree(dout), "free");
    }
}

// --------------------------------------------------------------------------------------------
// the dense FFN: the shared branch (no scales) vs the block_forward:404-451 mirror
// --------------------------------------------------------------------------------------------

void test_dense_ffn() {
    std::printf("dense FFN (shared branch, NO scales) vs the block_forward:404-451 mirror:\n");
    struct tc { uint32_t g, u, d; int n_embd, n_ff; const char* name; };
    const tc cases[] = {
        {gk::kTypeQ4_K, gk::kTypeQ4_K, gk::kTypeQ5_0, 256, 64, "Q4_K/Q4_K/Q5_0 (the down mix)"},
        {gk::kTypeQ4_K, gk::kTypeQ4_K, gk::kTypeQ8_0, 256, 64, "Q4_K/Q4_K/Q8_0"},
        {gk::kTypeQ6_K, gk::kTypeQ4_K, gk::kTypeQ8_0, 256, 64, "Q6_K/Q4_K/Q8_0"},
        {gk::kTypeQ5_0, gk::kTypeQ5_0, gk::kTypeQ5_0, 256, 64, "Q5_0/Q5_0/Q5_0"},
        {gk::kTypeF16, gk::kTypeBF16, gk::kTypeF32, 256, 64, "F16/BF16/F32"},
        {gk::kTypeQ4_K, gk::kTypeQ4_K, gk::kTypeQ8_0, 512, 128, "Q4_K/Q4_K/Q8_0 at 512/128"},
    };
    for (const tc& c : cases) {
        std::mt19937 rng(kSeed + 20u);
        std::normal_distribution<float> nh(0.0f, 1.0f);
        const std::vector<uint8_t> gb =
            gen_blob(c.g, (int64_t)c.n_ff * (int64_t)c.n_embd, rng, true);
        const std::vector<uint8_t> ub =
            gen_blob(c.u, (int64_t)c.n_ff * (int64_t)c.n_embd, rng, true);
        const std::vector<uint8_t> db =
            gen_blob(c.d, (int64_t)c.n_embd * (int64_t)c.n_ff, rng, true);
        std::vector<float> h((size_t)c.n_embd);
        for (auto& v : h) v = nh(rng);
        const std::vector<float> gate = host_dequant(c.g, gb, (int64_t)c.n_ff * (int64_t)c.n_embd);
        const std::vector<float> up = host_dequant(c.u, ub, (int64_t)c.n_ff * (int64_t)c.n_embd);
        const std::vector<float> dn = host_dequant(c.d, db, (int64_t)c.n_embd * (int64_t)c.n_ff);
        const std::vector<float> want = ref_dense_ffn(h.data(), gate.data(), up.data(), dn.data(),
                                                      c.n_embd, c.n_ff);

        float* dh = dup(h);
        uint8_t* dg = dup(gb);
        uint8_t* du = dup(ub);
        uint8_t* dd = dup(db);
        float* dout = dzero((size_t)c.n_embd);
        gk::dense_ffn_gelu(dh, dg, c.g, du, c.u, dd, c.d, c.n_embd, c.n_ff, dout, nullptr);
        lck(c.name);
        const std::vector<float> got = ddown(dout, (size_t)c.n_embd);
        const double mr = max_rel(got.data(), want.data(), (size_t)c.n_embd);
        const double ma = max_abs(got.data(), want.data(), (size_t)c.n_embd);
        check(all_close(got.data(), want.data(), (size_t)c.n_embd), c.name);
        std::printf("      max_rel %.3e  max_abs %.3e\n", mr, ma);

        ck(cudaFree(dh), "free");
        ck(cudaFree(dg), "free");
        ck(cudaFree(du), "free");
        ck(cudaFree(dd), "free");
        ck(cudaFree(dout), "free");
    }
}

// --------------------------------------------------------------------------------------------
// the GELU-not-SwiGLU guard: a hand case that a silu epilogue fails
// --------------------------------------------------------------------------------------------

void test_gelu_guard() {
    std::printf("GELU (not SwiGLU) guard: gelu(-1) vs silu(-1):\n");
    // h = [1, 0, ...]: gate row 0 = [-1, 0, ...] -> g = -1; up row 0 = [1, 0, ...] -> u = 1;
    // the other gate rows are 0 (gelu(0) * 0 = 0); down row 0 = [1, 0, ...] -> out[0] = gelu(-1).
    // A SwiGLU (silu) kernel gives out[0] = silu(-1) = -0.2689... instead of -0.1587... - a 0.11
    // miss, so the assertions below FAIL with silu.
    const int n_embd = 8, n_ff = 4;
    const float gval = ref::gelu_tanh(-1.0f);
    const float silu = -1.0f / (1.0f + std::exp(1.0));   // x * sigmoid(x) at x = -1
    // independent DOUBLE-precision pins of the same two formulas (not the oracle's f32 path, so a
    // wrong constant fails here instead of silently blessing the kernel): the tanh GELU and
    // x * sigmoid(x) at x = -1.  gelu(-1) = -0.158808..., silu(-1) = -0.268941... - a SwiGLU
    // kernel's output misses gelu(-1) by ~0.11, which the kernel checks below catch.
    const double gd =
        0.5 * (-1.0) * (1.0 + std::tanh(0.79788456080286535587989211986876 * (-1.0) *
                                        (1.0 + 0.044715)));
    const double sd = (-1.0) / (1.0 + std::exp(1.0));
    std::vector<float> h((size_t)n_embd, 0.0f);
    h[0] = 1.0f;
    std::vector<float> gate((size_t)n_ff * (size_t)n_embd, 0.0f), up((size_t)n_ff * (size_t)n_embd, 0.0f);
    gate[0] = -1.0f;   // gate row 0
    up[0] = 1.0f;      // up row 0
    std::vector<float> down((size_t)n_embd * (size_t)n_ff, 0.0f);
    down[0] = 1.0f;    // down row 0, column 0
    check(std::fabs((double) gval - gd) < 1e-6 && std::fabs((double) silu - sd) < 1e-6,
          ("hand constants: gelu(-1) = " + std::to_string(gval) + ", silu(-1) = " +
           std::to_string(silu))
              .c_str());

    // through the dense path (F32 blobs - no block alignment needed)
    {
        std::vector<uint8_t> gb(n_embd * n_ff * 4), ub(gb.size()), db(gb.size());
        for (int i = 0; i < n_ff * n_embd; ++i) {
            put_f32_le(gb, (size_t)i * 4, gate[(size_t)i]);
            put_f32_le(ub, (size_t)i * 4, up[(size_t)i]);
        }
        for (int i = 0; i < n_embd * n_ff; ++i) put_f32_le(db, (size_t)i * 4, down[(size_t)i]);
        float* dh = dup(h);
        uint8_t* dg = dup(gb);
        uint8_t* du = dup(ub);
        uint8_t* dd = dup(db);
        float* dout = dzero((size_t)n_embd);
        gk::dense_ffn_gelu(dh, dg, gk::kTypeF32, du, gk::kTypeF32, dd, gk::kTypeF32, n_embd, n_ff,
                           dout, nullptr);
        lck("dense GELU guard");
        const std::vector<float> got = ddown(dout, (size_t)n_embd);
        check(std::fabs(got[0] - gval) < 1e-6, "dense: out[0] == gelu(-1) (printed below)");
        check(std::fabs(got[0] - silu) > 1e-3, "dense: out[0] != silu(-1) - a SwiGLU kernel fails here");
        bool rest_zero = true;
        for (int o = 1; o < n_embd; ++o) rest_zero &= got[(size_t)o] == 0.0f;
        check(rest_zero, "dense: the other outputs are exactly 0 (the case is isolated)");
        std::printf("      out[0] = %.9f   (gelu(-1) = %.9f, silu(-1) = %.9f)\n", got[0], gval, silu);
        ck(cudaFree(dh), "free");
        ck(cudaFree(dg), "free");
        ck(cudaFree(du), "free");
        ck(cudaFree(dd), "free");
        ck(cudaFree(dout), "free");
    }
    // through the expert path (the same device gelu_tanh_dev, k = 1)
    {
        // the fused gate_up is [2*n_ff][n_embd]: rows [0,n_ff) gate, [n_ff,2*n_ff) up
        std::vector<float> gu((size_t)2 * (size_t)n_ff * (size_t)n_embd, 0.0f);
        std::copy(gate.begin(), gate.end(), gu.begin());
        std::copy(up.begin(), up.end(), gu.begin() + (size_t)n_ff * (size_t)n_embd);
        std::vector<uint8_t> gub(gu.size() * 4), db((size_t)n_embd * (size_t)n_ff * 4);
        for (size_t i = 0; i < gu.size(); ++i) put_f32_le(gub, i * 4, gu[i]);
        for (size_t i = 0; i < down.size(); ++i) put_f32_le(db, i * 4, down[i]);
        float* dh = dup(h);
        uint8_t* dg = dup(gub);
        uint8_t* dd = dup(db);
        const std::vector<int32_t> ids = {0};
        const std::vector<float> wts = {1.0f};
        int32_t* dids = dup(ids);
        float* dwts = dup(wts);
        float* dout = dzero((size_t)n_embd);
        gk::expert_ffn_gelu(dh, dg, gk::kTypeF32, dd, gk::kTypeF32, nullptr, dids, dwts, n_embd,
                            n_ff, 1, 1, dout, nullptr);
        lck("expert GELU guard");
        const std::vector<float> got = ddown(dout, (size_t)n_embd);
        check(std::fabs(got[0] - gval) < 1e-6, "expert: out[0] == gelu(-1) (printed below)");
        check(std::fabs(got[0] - silu) > 1e-3, "expert: out[0] != silu(-1) - a SwiGLU kernel fails here");
        std::printf("      out[0] = %.9f\n", got[0]);
        ck(cudaFree(dh), "free");
        ck(cudaFree(dg), "free");
        ck(cudaFree(dd), "free");
        ck(cudaFree(dids), "free");
        ck(cudaFree(dwts), "free");
        ck(cudaFree(dout), "free");
    }
}

}  // namespace

int main() {
    int ndev = 0;
    const cudaError_t e = cudaGetDeviceCount(&ndev);
    if (e != cudaSuccess || ndev <= 0) {
        std::printf("gemma4_moe_test: SKIPPED - no HIP device (%s)\n",
                    e == cudaSuccess ? "device count 0" : cudaGetErrorString(e));
        return 77;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess)
        std::printf("gemma4 MoE kernels vs the oracle's MoE branch (device: %s)\n", prop.name);
    test_dequant_crosscheck();
    test_router_random();
    test_router_edges();
    test_expert_ffn();
    test_dense_ffn();
    test_gelu_guard();
    std::printf(g_fail ? "FAILED (%d)\n" : "ALL PASSED\n", g_fail);
    return g_fail ? 1 : 0;
}