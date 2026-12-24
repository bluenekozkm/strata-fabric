// src/gemma4/gemma4_cpu_expert.hpp - the CPU expert path's math, gemma4's decode MoE branch.
//
// Why this exists: a decode step's expert misses stage their blobs over PCIe (~3.8 MB each) and
// the GPU idles while they land - measured, the host phase was 13.8 ms/token at 5858 ctx, 42% of
// the decode.  Computing the misses HERE (the RAM complement holds them pinned, so the reads are
// memory-speed, not PCIe) removes the weight bytes from the link entirely; only the ~11 KB output
// rows cross.  The GPU keeps the VRAM hits; the miss slots' table entries point at the zeroed
// staging arena, so the kernel's part rows for them come out 0 and the CPU rows replace them
// before the fold.
//
// The math is the GPU expert pair's, verbatim (gemma4_kernels.cuh):
//   act[r]  = gelu_tanh(gate_r . h) * (up_r . h)      (ffn_act_rows; the fused [gate|up] slab:
//                                                      the up rows sit at n_ff + r)
//   t[o]    = (down_o . act) * sc * w                 (k_expert_down_ptrs' epilogue, :527)
// Q4_K's superblock (144 B: d u16, dmin u16, scales[12], qs[128]) dequantises as
// w = (d*sc)*code - (mn*mm) (dev_get_scale_min_k4's 6-bit unpack); Q8_0 (34 B: d u16 + qs[32])
// as w = d*q; Q5_0 (22 B: d u16, qh u32, qs[16]) as w = (x-16)*d, the 5th bit of element j being
// bit j of qh.  gelu_tanh is the oracle's (gelu_tanh_dev's constants, tanhf).
//
// Accumulation ORDER differs from the GPU's (sequential f32 chains here / AVX2 lane chains vs
// the GPU's lane-stride partition + shuffle tree) - the same reassociation class the TC path
// documents, inside the 1e-5 rel / 1e-6 abs oracle gate (tests/gemma4/cpu_expert_test.cpp pins
// it).  The products and the epilogue's two multiplies are plain f32 (x86 mulss/mulsd round to
// nearest like __fmul_rn; this TU is compiled without -ffast-math).
//
// Two builds of every dot: a portable loop and an AVX2 one (the AVX2 bodies carry their own
// #pragma target; cpu_has_avx2() guards the choice - the engine picks once at load).  gemma4's
// shapes: n_embd a multiple of 256 (2816 = 11 superblocks), n_ff a multiple of 32 (704 = 22
// Q8_0/Q5_0 blocks) - the same block-alignment the GPU kernels require (warp_dot_typed's guards).
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define GEMMA4_CPU_X86 1
#endif

namespace strata::gemma4::cpu {

/// Whether this process may run the AVX2 bodies.
inline bool cpu_has_avx2() {
#ifdef GEMMA4_CPU_X86
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
    return false;
#endif
}

/// Whether this process may run the BMI2 bodies (pdep - the Q5_0 bit spread).  BMI2 arrived with
/// Haswell (2013); the guard keeps the engine runnable on anything older (the fallback Q5_0 dot
/// is the scalar-bit AVX2 build below).
inline bool cpu_has_bmi2() {
#ifdef GEMMA4_CPU_X86
    return __builtin_cpu_supports("bmi2");
#else
    return false;
#endif
}

/// dev_fp16_to_fp32 verbatim (gemma4_kernels.cuh:1492) - bit-cast, not a conversion.
inline float fp16_to_fp32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h >> 15) & 1u;
    uint32_t exp = (h >> 10) & 0x1Fu, man = h & 0x3FFu, f;
    if (exp == 0) {
        if (man == 0)
            f = sign << 31;
        else {
            exp = 127 - 15 + 1;
            while (!(man & 0x400u)) {
                man <<= 1;
                --exp;
            }
            man &= 0x3FFu;
            f = (sign << 31) | (exp << 23) | (man << 13);
        }
    } else if (exp == 31)
        f = (sign << 31) | 0x7F800000u | (man << 13);
    else
        f = (sign << 31) | ((exp - 15 + 127) << 23) | (man << 13);
    union { uint32_t u; float f; } bits;
    bits.u = f;
    return bits.f;
}

/// dev_get_scale_min_k4 verbatim (gemma4_kernels.cuh:1526; ggml-quants.c's own).
inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
    }
}

/// gelu_tanh_dev verbatim (gemma4_kernels.cuh:237).
inline float gelu_tanh(float v) {
    return 0.5f * v * (1.0f + tanhf(0.79788456080286535587989211986876f * v *
                                        (1.0f + 0.044715f * v * v)));
}

// --------------------------------------------------------------------------------------------
// the row dots - w = dequant(blob element), acc += w * h[element]; n is the row's element count
// (block-aligned: 256 for Q4_K, 32 for Q8_0/Q5_0)
// --------------------------------------------------------------------------------------------

inline float dot_q4_k(const uint8_t* __restrict__ blob, int64_t n, const float* __restrict__ h) {
    float acc = 0.0f;
    const int64_t nsb = n >> 8;
    for (int64_t sb = 0; sb < nsb; ++sb) {
        const uint8_t* b = blob + sb * 144;
        const float d = fp16_to_fp32((uint16_t)(b[0] | (b[1] << 8)));
        const float mn = fp16_to_fp32((uint16_t)(b[2] | (b[3] << 8)));
        const uint8_t* scales = b + 4;
        const uint8_t* q = b + 16;
        for (int m = 0; m < 8; ++m) {
            uint8_t sc, mm;
            get_scale_min_k4(m, scales, sc, mm);
            const float d1 = d * (float)sc, m1 = mn * (float)mm;
            const uint8_t* qb = q + (m >> 1) * 32;
            const float* hs = h + sb * 256 + m * 32;
            for (int j = 0; j < 32; ++j) {
                const uint8_t byte = qb[j];
                const float code = (float)((m & 1) ? (byte >> 4) : (byte & 0x0F));
                acc += (d1 * code - m1) * hs[j];
            }
        }
    }
    return acc;
}

inline float dot_q8_0(const uint8_t* __restrict__ blob, int64_t n, const float* __restrict__ h) {
    float acc = 0.0f;
    const int64_t nb = n >> 5;
    for (int64_t bi = 0; bi < nb; ++bi) {
        const uint8_t* b = blob + bi * 34;
        const float d = fp16_to_fp32((uint16_t)(b[0] | (b[1] << 8)));
        const int8_t* qs = (const int8_t*)(b + 2);
        const float* hs = h + bi * 32;
        for (int j = 0; j < 32; ++j) acc += (float)qs[j] * d * hs[j];
    }
    return acc;
}

inline float dot_q5_0(const uint8_t* __restrict__ blob, int64_t n, const float* __restrict__ h) {
    float acc = 0.0f;
    const int64_t nb = n >> 5;
    for (int64_t bi = 0; bi < nb; ++bi) {
        const uint8_t* b = blob + bi * 22;
        const float d = fp16_to_fp32((uint16_t)(b[0] | (b[1] << 8)));
        const uint32_t qh = (uint32_t)b[2] | ((uint32_t)b[3] << 8) | ((uint32_t)b[4] << 16) |
                            ((uint32_t)b[5] << 24);
        const uint8_t* qs = b + 6;
        const float* hs = h + bi * 32;
        for (int j = 0; j < 32; ++j) {
            const int x = (j < 16) ? ((int)(qs[j] & 0x0F) | (((qh >> j) & 1u) << 4))
                                   : ((int)(qs[j - 16] >> 4) | (((qh >> j) & 1u) << 4));
            acc += (float)(x - 16) * d * hs[j];
        }
    }
    return acc;
}

#ifdef GEMMA4_CPU_X86
// per-function target attributes, not #pragma GCC target: the engine TU is compiled by hipcc,
// whose host pass is clang - the pragma is a no-op there, the attribute works on both compilers.
namespace avx2 {

/// The Q4_K row's dot, AVX2: 32 elements (one group) at a time - the 32 qs bytes' nibbles
/// (low or high, per the group's parity) through vpmovzxbd + vcvtdq2ps, w = fma(d1, code, -m1),
/// acc = fma(w, h, acc) in four independent lane chains.  Same products as the portable build;
/// the accumulation reassociates (four chains + a horizontal sum) - inside the gate.
__attribute__((target("avx2,fma")))
inline float dot_q4_k(const uint8_t* __restrict__ blob, int64_t n, const float* __restrict__ h) {
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const int64_t nsb = n >> 8;
    for (int64_t sb = 0; sb < nsb; ++sb) {
        const uint8_t* b = blob + sb * 144;
        const float d = fp16_to_fp32((uint16_t)(b[0] | (b[1] << 8)));
        const float mn = fp16_to_fp32((uint16_t)(b[2] | (b[3] << 8)));
        const uint8_t* scales = b + 4;
        const uint8_t* q = b + 16;
        for (int m = 0; m < 8; ++m) {
            uint8_t sc, mm;
            get_scale_min_k4(m, scales, sc, mm);
            const __m256 d1 = _mm256_set1_ps(d * (float)sc);
            const __m256 m1 = _mm256_set1_ps(-mn * (float)mm);   // w = d1*code - m1 = fma(d1, code, -m1)
            const uint8_t* qb = q + (m >> 1) * 32;
            const float* hs = h + sb * 256 + m * 32;
            // one 8-byte chunk at a time: vpmovzxbd the bytes (high nibble pre-shifted for odd
            // groups - srli_epi16 by 4 then &0x0F per byte leaves each byte's high nibble)
            __m256 f[4];
            for (int k = 0; k < 4; ++k) {
                __m128i v = _mm_loadl_epi64((const __m128i*)(qb + k * 8));
                if (m & 1) v = _mm_srli_epi16(v, 4);
                v = _mm_and_si128(v, m0f);
                f[k] = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(v));
            }
            a0 = _mm256_fmadd_ps(_mm256_fmadd_ps(d1, f[0], m1), _mm256_loadu_ps(hs), a0);
            a1 = _mm256_fmadd_ps(_mm256_fmadd_ps(d1, f[1], m1), _mm256_loadu_ps(hs + 8), a1);
            a2 = _mm256_fmadd_ps(_mm256_fmadd_ps(d1, f[2], m1), _mm256_loadu_ps(hs + 16), a2);
            a3 = _mm256_fmadd_ps(_mm256_fmadd_ps(d1, f[3], m1), _mm256_loadu_ps(hs + 24), a3);
        }
    }
    __m256 s = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
    __m128 t = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
    t = _mm_add_ps(t, _mm_movehl_ps(t, t));
    t = _mm_add_ss(t, _mm_shuffle_ps(t, t, 0x55));
    return _mm_cvtss_f32(t);
}

/// The Q8_0 row's dot, AVX2: per 32-element block, d is scalar - the block's q*h sum lands in
/// four lane chains, then acc += d * chain (one broadcast FMA per block).
__attribute__((target("avx2,fma")))
inline float dot_q8_0(const uint8_t* __restrict__ blob, int64_t n, const float* __restrict__ h) {
    __m256 acc = _mm256_setzero_ps();
    const int64_t nb = n >> 5;
    for (int64_t bi = 0; bi < nb; ++bi) {
        const uint8_t* b = blob + bi * 34;
        const float d = fp16_to_fp32((uint16_t)(b[0] | (b[1] << 8)));
        const int8_t* qs = (const int8_t*)(b + 2);
        const float* hs = h + bi * 32;
        __m256 blk = _mm256_setzero_ps();
        for (int k = 0; k < 4; ++k) {
            __m128i v = _mm_loadl_epi64((const __m128i*)(qs + k * 8));
            __m256 qf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v));
            blk = _mm256_fmadd_ps(qf, _mm256_loadu_ps(hs + k * 8), blk);
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), blk, acc);
    }
    __m128 t = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    t = _mm_add_ps(t, _mm_movehl_ps(t, t));
    t = _mm_add_ss(t, _mm_shuffle_ps(t, t, 0x55));
    return _mm_cvtss_f32(t);
}

/// The Q5_0 row's dot, AVX2 + BMI2: the nibbles vectorise (the 16 qs bytes give elements 0-15's
/// low nibbles and 16-31's high ones), and the 5th bit of element j - bit j of qh - spreads to
/// 32 byte lanes with four pdep_u64's (one per qh byte, mask 0x0101..0101 puts each input bit at
/// its own byte's LSB).  x = nib + (bit<<4) - 16 then combines in vector and the block's dot is
/// four FMAs; acc += d * block_sum.  Same products as the portable build, the accumulation
/// reassociates (four lane chains + the horizontal sum) - inside the gate.
__attribute__((target("avx2,fma,bmi2")))
inline float dot_q5_0(const uint8_t* __restrict__ blob, int64_t n, const float* __restrict__ h) {
    __m256 acc = _mm256_setzero_ps();
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const int64_t nb = n >> 5;
    for (int64_t bi = 0; bi < nb; ++bi) {
        const uint8_t* b = blob + bi * 22;
        const float d = fp16_to_fp32((uint16_t)(b[0] | (b[1] << 8)));
        const uint32_t qh = (uint32_t)b[2] | ((uint32_t)b[3] << 8) | ((uint32_t)b[4] << 16) |
                            ((uint32_t)b[5] << 24);
        const uint8_t* qs = b + 6;
        const float* hs = h + bi * 32;
        // the nibbles: elements 0-15 = qs[j] & 0xF, elements 16-31 = qs[j-16] >> 4
        const __m128i v = _mm_loadu_si128((const __m128i*)qs);
        const __m128i lo = _mm_and_si128(v, m0f);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(v, 4), m0f);
        const __m256i nib[4] = {
            _mm256_cvtepu8_epi32(lo),
            _mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8)),
            _mm256_cvtepu8_epi32(hi),
            _mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8)),
        };
        // the 5th bits: qh's bit j lands at lane j - four pdeps of 8 bits each, one per qh byte
        int32_t bits[32];
        for (int k = 0; k < 4; ++k) {
            const uint64_t s = _pdep_u64((uint64_t)(qh >> (8 * k)) & 0xFFull,
                                         0x0101010101010101ull);
            _mm256_storeu_si256((__m256i*)(bits + 8 * k),
                                _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)&s)));
        }
        __m256 blk = _mm256_setzero_ps();
        for (int k = 0; k < 4; ++k) {
            const __m256i bv = _mm256_loadu_si256((const __m256i*)(bits + 8 * k));
            const __m256i xv = _mm256_add_epi32(
                _mm256_add_epi32(nib[k], _mm256_slli_epi32(bv, 4)), _mm256_set1_epi32(-16));
            blk = _mm256_fmadd_ps(_mm256_cvtepi32_ps(xv), _mm256_loadu_ps(hs + 8 * k), blk);
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), blk, acc);
    }
    __m128 t = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    t = _mm_add_ps(t, _mm_movehl_ps(t, t));
    t = _mm_add_ss(t, _mm_shuffle_ps(t, t, 0x55));
    return _mm_cvtss_f32(t);
}

/// The Q5_0 row's dot, AVX2 without BMI2: the 5th bit of element j is bit j of qh, which has no
/// variable-shift AVX2 intrinsic, so the 32 (nibble | bit<<4) - 16 values are assembled with a
/// short scalar loop per block (the block's heavy 32-element dot is still vectorised);
/// acc += d * block_sum.  The machines without BMI2 (pre-2013) take this; the pdep build above
/// is the production one.
__attribute__((target("avx2,fma")))
inline float dot_q5_0_nobmi2(const uint8_t* __restrict__ blob, int64_t n,
                             const float* __restrict__ h) {
    __m256 acc = _mm256_setzero_ps();
    const int64_t nb = n >> 5;
    for (int64_t bi = 0; bi < nb; ++bi) {
        const uint8_t* b = blob + bi * 22;
        const float d = fp16_to_fp32((uint16_t)(b[0] | (b[1] << 8)));
        const uint32_t qh = (uint32_t)b[2] | ((uint32_t)b[3] << 8) | ((uint32_t)b[4] << 16) |
                            ((uint32_t)b[5] << 24);
        const uint8_t* qs = b + 6;
        const float* hs = h + bi * 32;
        // x[j] = (j<16 ? qs[j]&0xF : qs[j-16]>>4) | ((qh>>j)&1)<<4, minus the 16
        int32_t xbuf[32];
        for (int j = 0; j < 32; ++j) {
            const int nib = (j < 16) ? (int)(qs[j] & 0x0F) : (int)(qs[j - 16] >> 4);
            const int bit = (int)((qh >> j) & 1u);
            xbuf[j] = (nib | (bit << 4)) - 16;
        }
        __m256 blk = _mm256_setzero_ps();
        for (int k = 0; k < 4; ++k) {
            const __m256 xf = _mm256_cvtepi32_ps(
                _mm256_loadu_si256((const __m256i*)(xbuf + k * 8)));
            blk = _mm256_fmadd_ps(xf, _mm256_loadu_ps(hs + k * 8), blk);
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), blk, acc);
    }
    __m128 t = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    t = _mm_add_ps(t, _mm_movehl_ps(t, t));
    t = _mm_add_ss(t, _mm_shuffle_ps(t, t, 0x55));
    return _mm_cvtss_f32(t);
}

}  // namespace avx2
#endif

// --------------------------------------------------------------------------------------------
// the two expert steps
// --------------------------------------------------------------------------------------------

/// expert_act over rows [r0, r1) of one expert's geglu: act[r] = gelu(gate_r . h) * (up_r . h).
/// The CPU expert path splits one expert's rows across workers (a layer's ~2 misses cannot fill
/// the pool alone); the rows are independent, so the split is exact: the ranged calls over
/// [0, n_ff) equal the full call's output element for element.  The fused [gate|up] slab's rows
/// are Q4_K (n_embd/256 superblocks of 144 B each); the up rows start n_ff rows in (the GPU's
/// u_base = n_ff * n_embd elements - the same row count in bytes).
template <typename Dot>
inline void expert_act_range(const uint8_t* __restrict__ gu, const float* __restrict__ h,
                             float* __restrict__ act, int64_t n_embd, int64_t n_ff,
                             int64_t r0, int64_t r1, Dot dot) {
    const int64_t row = (n_embd >> 8) * 144;
    for (int64_t r = r0; r < r1; ++r) {
        const float g = dot(gu + r * row, n_embd, h);
        const float u = dot(gu + (n_ff + r) * row, n_embd, h);
        act[r] = gelu_tanh(g) * u;
    }
}

/// One expert's full geglu act rows (the ranged call over [0, n_ff)).
template <typename Dot>
inline void expert_act(const uint8_t* __restrict__ gu, const float* __restrict__ h,
                       float* __restrict__ act, int64_t n_embd, int64_t n_ff, Dot dot) {
    expert_act_range(gu, h, act, n_embd, n_ff, 0, n_ff, dot);
}

/// expert_down_q8 over output rows [o0, o1): t[o] = (dn_o . act) * sc * w, o in
/// [0, n_embd).  The down slab is [n_embd rows][n_ff values], Q8_0 (34 B per 32) or Q5_0
/// (22 B per 32) rows (k_expert_down_ptrs' off = o * n_ff elements); the two row sizes live in
/// the two functions below.
template <typename Dot>
inline void expert_down_q8_range(const uint8_t* __restrict__ dn, const float* __restrict__ act,
                                 float* __restrict__ t, int64_t n_embd, int64_t n_ff,
                                 int64_t o0, int64_t o1, float sc, float w, Dot dot) {
    const int64_t row = (n_ff >> 5) * 34;
    for (int64_t o = o0; o < o1; ++o)
        t[o] = (dot(dn + o * row, n_ff, act) * sc) * w;
}

template <typename Dot>
inline void expert_down_q8(const uint8_t* __restrict__ dn, const float* __restrict__ act,
                           float* __restrict__ t, int64_t n_embd, int64_t n_ff, float sc, float w,
                           Dot dot) {
    expert_down_q8_range(dn, act, t, n_embd, n_ff, 0, n_embd, sc, w, dot);
}

template <typename Dot>
inline void expert_down_q5_range(const uint8_t* __restrict__ dn, const float* __restrict__ act,
                                 float* __restrict__ t, int64_t n_embd, int64_t n_ff,
                                 int64_t o0, int64_t o1, float sc, float w, Dot dot) {
    const int64_t row = (n_ff >> 5) * 22;
    for (int64_t o = o0; o < o1; ++o)
        t[o] = (dot(dn + o * row, n_ff, act) * sc) * w;
}

template <typename Dot>
inline void expert_down_q5(const uint8_t* __restrict__ dn, const float* __restrict__ act,
                           float* __restrict__ t, int64_t n_embd, int64_t n_ff, float sc, float w,
                           Dot dot) {
    expert_down_q5_range(dn, act, t, n_embd, n_ff, 0, n_embd, sc, w, dot);
}

}  // namespace strata::gemma4::cpu
