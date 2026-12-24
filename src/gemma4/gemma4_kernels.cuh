// gemma4_kernels.cuh - the Gemma 4 26B-A4B engine's kernel batches.  Task 007: the ops every layer
// uses - weighted / unweighted RMS norm, per-layer RoPE with proportional freq factors, GELU tanh.
// Task 008: the attention kernel (attn_fwd_f32 - dense causal attention, GQA by DIVISION, SWA
// window, score scale 1.0).  Task 009: the MoE path - router_gemma4 (the LOCAL (128, 8) router:
// rms+scale prologue, matvec, softmax, top-k), expert_ffn_gelu and dense_ffn_gelu (GELU, NOT
// SwiGLU, with on-device scalar dequant of the quantised weight blobs; see their section at the
// bottom of this file).  In the style of
// src/qwen35/q36_kernels.cuh (same include discipline, same namespace-per-engine shape, the
// host launch wrappers next to the kernels).  Every kernel is checked against the host reference,
// include/strata/gemma4/host_reference.hpp (strata::gemma4::ref), on fixed-seed random vectors at the
// real shapes (tests/gemma4/kernels_test.cpp, tests/gemma4/moe_test.cpp): the reference is the
// ORACLE - its comments carry the llama.cpp citations and the exact f32 semantics each kernel below
// mirrors.
//
// Arithmetic contract: this TU is compiled WITHOUT --use_fast_math (neither the CUDA nor the HIP flag
// set selects it for the gemma4 targets, mirroring q36_kernels.cuh's note), so every operator below is
// the IEEE f32 op the oracle uses - no approximations are spelled out.  The oracle itself is all-f32
// (C++11 float overloads: std::cos(float) -> cosf, std::tanh(float) -> tanhf, std::pow(float, float) ->
// powf); the kernels call the same function families on the device, so the only differences left are
// the reduction order (the RMS sum of squares: warp tree vs the oracle's sequential double sum) and
// host-vs-device transcendental implementations (~1-2 ulp) - both far inside the 1e-5 test gate.
// The one place the oracle's f32 ACCUMULATION ORDER matters (RoPE's theta chain) is mirrored
// literally; see k_rope.
//
// qk layout for rope_f32 - the contract task 008's attention consumes:
//   qk is [n_tokens][n_rows][dim] token-major: the rows of token t are the n_rows head rows at
//   qk + t * n_rows * dim, head h at + h * dim; every row of token t is rotated with pos[t] (the pos
//   array carries one int32 per token).  n_rows is n_head for a Q buffer and n_head_kv for a K buffer;
//   dim is the head width (512 on the full-attention layers, 256 on the SWA ones).  Within a row, the
//   NEOX pairs (k, k + n_rot/2) of the FIRST n_rot elements are rotated; the elements [n_rot, dim) are
//   not touched.  (The task-007 spec's signature left rows-per-token implicit; the layout above needs
//   it, so rope_f32 takes n_rows explicitly - see the report.)
//
// RoPE table decision: rope_f32 computes the angles ON THE FLY - one block per token puts the token's
// cos/sin in shared memory once and reuses them for all of its rows.  A per-(pair, position) table
// over the full 262144 context would be ~536 MB per layer class (256 pairs * 2 floats * 262144), so
// the engine's default path carries no table; rope_table_f32 below builds one anyway (oracle-exact)
// for a driver that wants to trade VRAM for transcendental throughput, and the test pins the builder's
// accumulation to the oracle's.
//
// The __global__ kernels live here (not in a .cu): include this from exactly ONE translation unit -
// the engine's .cu (task 010) and the kernel test each compile their own copy; a second TU including
// it would collide at link.
#pragma once

#include "kv_cache.hpp"   // KvView / KvWriteView / KvFormat: where a layer's K/V lives (same dir)

#include "strata/kernels/f16_bits.hpp"   // the hybrid's q4_0 scale: the project's RNE f16 codec

#include <cuda_runtime.h>
#include <cuda_fp16.h>   // step 1: the tensor-core prefill's FP32 -> FP16 activation image

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace gemma4k {

/// The oracle's warp shuffle (q36_kernels.cuh's wsum): a full-warp xor tree, here over a double.  The
/// oracle accumulates the sum of squares in ggml_float (double); the tree's order differs from its
/// sequential one - the f32-mean and the 1e-5 gate cover that (the squares themselves are exact in
/// double).  HIP's __shfl_xor_sync template carries the 64-bit value (verified on the gfx1201 toolchain).
__device__ __forceinline__ double wsum_d(double x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o, 32);
    return x;
}

/// The full-warp xor tree over a float sum (the wsum_d pattern): the FFN kernels' accumulator is
/// f32 like the oracle's (host_reference.hpp:163-171) - RDNA4's FP64 runs ~1/64 the FP32 rate, so
/// the double tree is out - and the tree's order differs from the oracle's sequential one, which
/// the 1e-5 rel / 1e-6 abs gate covers (the f32 products themselves are pinned by the caller).
__device__ __forceinline__ float wsum_f(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o, 32);
    return x;
}

/// bf16 <-> f32 (the project's highest float format is bf16): bf16 is the top 16 bits of an f32.
/// f2b rounds to nearest even; b2f is exact (the bf16 bits ARE an f32's top half).  Used by the KV
/// cache (stored bf16) - the write converts, the WMMA attention reads it natively, the f32 fallbacks
/// convert back on read.
__device__ __forceinline__ uint16_t g4_f2b(float x) {
    const uint32_t u = __float_as_uint(x);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ float g4_b2f(uint16_t b) { return __uint_as_float((uint32_t) b << 16); }

// ---- the hybrid format's (--kv k8v4) V side: the main engine's q4_0, rotated ------------------
//
// The V row is rotated by the orthonormal Walsh-Hadamard transform of head_dim (the main engine's
// kv_q4.hpp rotation - H spread the outliers over every dim, which is what makes 4 bits usable),
// then quantised to q4_0: 32 values per block, an fp16 scale + 16 nibble bytes.  The attention
// dequantises V on its read and UN-ROTATES its output row (H is its own inverse).  The scores
// never see the rotation: q and K (int8, unrotated) pair as they are.  Everything below mirrors
// the main engine's rules exactly - kv_q4.cu's q4_group / q4_store and the fwht256_kernel /
// hadamard_rows_kernel butterflies - so the two engines' q4_0 storage agrees byte for byte.

/// One q4_0 block: 32 values, the scale's fp16 bits + 16 nibble bytes (element j in the low
/// nibble of qs[j], element j + 16 in the high one).  include/strata/kernels/kv_q4.hpp's
/// block_q4_0, copied so the kernels stay one header.
struct kv_q4_block {
    uint16_t d;
    uint8_t qs[16];
};
static_assert(sizeof(kv_q4_block) == 18, "kv_q4_block must be 18 bytes");

/// One warp's q4_0 group (kv_q4.cu's q4_group): amax over the 32 values with the tie resolving
/// to the LARGER value (every lane must agree on it), d = mval / -8 rounded to fp16, the code
/// clamp(round_to_zero(x / d + 8.5), 0, 15); the byte packs lane j's element in the low nibble
/// and lane j + 16's in the high one.  Returns d's fp16 bits; `byte` is filled on every lane.
__device__ __forceinline__ uint16_t g4_q4_group(float x, uint8_t& byte) {
    float amax = fabsf(x), mval = x;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float a = __shfl_xor_sync(0xffffffffu, amax, o, 32);
        const float v = __shfl_xor_sync(0xffffffffu, mval, o, 32);
        if (a > amax || (a == amax && v > mval)) { amax = a; mval = v; }
    }
    const float d = mval / -8.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    const int q = __float2int_rz(x * id + 8.5f);
    const int qc = q < 0 ? 0 : (q > 15 ? 15 : q);
    const int qhi = __shfl_down_sync(0xffffffffu, qc, 16, 32);
    byte = (uint8_t) ((uint8_t) qc | ((uint8_t) qhi << 4));
    return strata::kernels::f16_from_f32(d);
}

/// The orthonormal FWHT of one shared-memory row of `hd` floats (hd a power of two, 64..512):
/// the len-ascending butterfly of the main engine's hadamard_rows_kernel / fwht256_kernel,
/// scale 1/sqrt(hd).  Its own inverse - the same call rotates V on the write and un-rotates the
/// attention output on the read.  256 threads, each owning ceil(hd / 256) elements; within a
/// stage every index is written by exactly one thread (the one whose bit `len` is clear) and
/// read from an index no thread writes this stage, so one __syncthreads per stage is race-free.
__device__ __forceinline__ void g4_fwht_shared(float* vsh, int hd, int tid) {
    for (int len = 1; len < hd; len <<= 1) {
        __syncthreads();
        for (int i = tid; i < hd; i += 256) {
            if ((i & len) == 0) {
                const float a = vsh[i], c = vsh[i + len];
                vsh[i] = a + c;
                vsh[i + len] = a - c;
            }
        }
    }
    __syncthreads();
    const float s = 1.0f / sqrtf((float) hd);   // correctly rounded, like the host model's
    for (int i = tid; i < hd; i += 256) vsh[i] *= s;
}

/// One block per row (grid-stride over rows), 256 threads: the oracle's rms_norm (host_reference.hpp,
/// ggml-cpu/ops.cpp:3924-3987) - the f32 square accumulated in double (ops.cpp:3960), mean =
/// (float)(sum / n) (3963), scale = 1.0f / sqrtf(mean + eps) (3964), then y = (x * scale) [* w]
/// left-associative (3978).  x and y may ALIAS (the per-head norms run in place, as the oracle's
/// block_forward does): the sum pass completes behind the barriers before any store.
__global__ void __launch_bounds__(256) k_rms_norm(const float* x, float* y, const float* __restrict__ w,
                                                  int n_rows, int n_cols, float eps) {
    __shared__ double warp_sums[8];
    __shared__ float scale_sh;
    for (int row = blockIdx.x; row < n_rows; row += gridDim.x) {
        const float* xr = x + (size_t)row * (size_t)n_cols;
        float* yr = y + (size_t)row * (size_t)n_cols;
        double acc = 0.0;
        for (int i = threadIdx.x; i < n_cols; i += 256) {
            const float v = xr[i];
            acc += (double)(v * v);   // ops.cpp:3960: the square in f32, the sum in double
        }
        acc = wsum_d(acc);
        if ((threadIdx.x & 31) == 0) warp_sums[threadIdx.x >> 5] = acc;
        __syncthreads();
        if (threadIdx.x == 0) {
            double s = 0.0;
            for (int i = 0; i < 8; ++i) s += warp_sums[i];   // the 8 warp partials, in order
            const float mean = (float)(s / (double)n_cols);
            scale_sh = 1.0f / sqrtf(mean + eps);   // ops.cpp:3963-3964
        }
        __syncthreads();
        const float scale = scale_sh;
        if (w) {
            for (int i = threadIdx.x; i < n_cols; i += 256) yr[i] = (xr[i] * scale) * w[i];   // ops.cpp:3978
        } else {
            for (int i = threadIdx.x; i < n_cols; i += 256) yr[i] = xr[i] * scale;
        }
    }
}

/// One block per token (256 threads).  Phase 1: the theta chain, pair by pair in f32 EXACTLY like the
/// oracle's cache init (host_reference.hpp's rope_apply; ggml-cpu/ops.cpp:5979-5989, 6143 - theta
/// starts at (float)pos and is multiplied by theta_scale after every pair; a double closed form would
/// drift from the oracle's f32 angles by more than the 1e-4 parity gate at long positions).  Phase 2:
/// angle = theta / freq_factors[k] - the factors DIVIDE the angle (ops.cpp:5981 theta/ff) - and
/// cos/sin per pair.  Phase 3: the NEOX rotation (ops.cpp:6212, 6076-6077) over every head row of the
/// token - they share pos[t] - leaving the elements >= n_rot untouched (ops.cpp:6221-6234).
__global__ void __launch_bounds__(256) k_rope(float* qk, const int32_t* __restrict__ pos, int n_rows,
                                              int n_rot, float theta_scale,
                                              const float* __restrict__ factors, int dim) {
    extern __shared__ float smem[];   // [n_rot/2] cos, then [n_rot/2] sin
    const int half = n_rot / 2;
    float* cs = smem;
    float* sn = smem + half;
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    if (tid == 0) {   // the chain: theta_0 = (float)pos, theta_{k+1} = theta_k * theta_scale
        float th = (float)pos[t];
        for (int k = 0; k < half; ++k) {
            cs[k] = th;
            th *= theta_scale;
        }
    }
    __syncthreads();
    for (int k = tid; k < half; k += blockDim.x) {   // one thread per pair: angle, cos, sin
        const float ff = factors ? factors[k] : 1.0f;
        const float angle = cs[k] / ff;
        cs[k] = cosf(angle);
        sn[k] = sinf(angle);
    }
    __syncthreads();
    float* token = qk + (size_t)t * (size_t)n_rows * (size_t)dim;
    for (int i = tid; i < n_rows * half; i += blockDim.x) {
        const int row = i / half;
        const int k = i - row * half;
        float* r = token + (size_t)row * (size_t)dim;
        const float c = cs[k], s = sn[k];
        const float x0 = r[k], x1 = r[k + half];
        r[k] = x0 * c - x1 * s;
        r[k + half] = x0 * s + x1 * c;
    }
}

/// GELU (tanh approximation), the EXACT scalar formula of the oracle (host_reference.hpp's gelu_tanh;
/// ggml-cpu/vec.h:963-970 - NOT the f16 table the CPU dumps used): the same constants, the same
/// left-associative order, tanhf against the oracle's std::tanh(float) (the C++11 float overload).
/// One source for the formula: k_gelu below and the task-009 FFN kernels (expert_ffn_gelu /
/// dense_ffn_gelu) all call it - a SwiGLU/silu epilogue anywhere would fail the moe_test hand case
/// (gelu(-1) = -0.1587 vs silu(-1) = -0.2689).
__device__ __forceinline__ float gelu_tanh_dev(float v) {
    return 0.5f * v * (1.0f + tanhf(0.79788456080286535587989211986876f * v *
                                        (1.0f + 0.044715f * v * v)));
}

__global__ void k_gelu(const float* x, float* y, int64_t n) {
    const int64_t stride = (int64_t)gridDim.x * (int64_t)blockDim.x;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float v = x[i];
        y[i] = gelu_tanh_dev(v);
    }
}

/// RMS norm over n_rows rows of n_cols columns (the per-head variant is the same kernel at n_cols =
/// head_dim): y = x / sqrt(mean(x^2) + eps) [* w]; w == nullptr is the unweighted form (V on every
/// layer, the router input - gemma4.cpp:256, 317).  eps is the geometry's rms_eps as f32 (1e-6).
/// x and y may alias.  The caller guarantees n_cols >= 1; rows of the grid beyond n_rows do nothing.
inline void rms_norm_f32(const float* x, float* y, const float* w, int n_rows, int n_cols, float eps,
                         void* stream) {
    if (n_rows <= 0 || n_cols <= 0) return;
    const int blocks = n_rows < 65535 ? n_rows : 65535;
    k_rms_norm<<<(unsigned)blocks, 256, 0, (cudaStream_t)stream>>>(x, y, w, n_rows, n_cols, eps);
}

/// RoPE over the [n_tokens][n_rows][dim] qk buffer - the layout contract at the top of this file.
/// Every row of token t is rotated with pos[t]; the NEOX pairs (k, k + n_rot/2) of the first n_rot
/// elements, the elements >= n_rot untouched.  base is the layer's rope base (1e6 full / 1e4 SWA);
/// freq_factors is the layer class's global factors (n_rot/2 floats, FULL-attention layers only;
/// nullptr for the SWA layers and when the file carries no rope_freqs.weight).  theta_scale is
/// computed HERE, on the host, with the oracle's exact expression (host_reference.hpp:109) - the
/// device never calls powf, so the chain multiplies by the same value the oracle does.  The caller
/// guarantees 0 < n_rot <= dim and n_rot even.
inline void rope_f32(float* qk, const int32_t* pos, int n_tokens, int n_rows, int n_rot, double base,
                     const float* freq_factors, int dim, void* stream) {
    if (n_tokens <= 0 || n_rows <= 0 || n_rot <= 0) return;
    const float theta_scale = (float)std::pow((float)base, -2.0f / (float)n_rot);
    const int smem_bytes = n_rot * (int)sizeof(float);   // cs + sn, one float per rotated element
    k_rope<<<(unsigned)n_tokens, 256, smem_bytes, (cudaStream_t)stream>>>(
        qk, pos, n_rows, n_rot, theta_scale, freq_factors, dim);
}

/// The RoPE angle table, ORACLE-EXACT: table[(p * (n_rot/2) + k) * 2 + 0/1] = the cos / sin of the
/// oracle's angle for position p (theta = (float)p, the f32 theta chain pair by pair, angle =
/// theta / factors[k]).  This is the host-side builder the task-007 spec asks for; the DEFAULT kernel
/// path (rope_f32) does NOT consume it - it computes the angles on the fly (the decision at the top of
/// this file).  It exists so a driver can trade VRAM for transcendental throughput (a full-context
/// table is ~536 MB per layer class - size it to the engine's max context), and so the test can pin
/// the builder's accumulation to the oracle's.  `factors` is a HOST pointer (n_rot/2 floats, or
/// nullptr).
inline void rope_table_f32(float* table, int n_positions, int n_rot, double base,
                           const float* factors) {
    const int half = n_rot / 2;
    const float theta_scale = (float)std::pow((float)base, -2.0f / (float)n_rot);
    for (int p = 0; p < n_positions; ++p) {
        float th = (float)p;
        for (int k = 0; k < half; ++k) {
            const float ff = factors ? factors[k] : 1.0f;
            const float angle = th / ff;   // the factors divide (ops.cpp:5981)
            float* e = table + ((size_t)p * (size_t)half + (size_t)k) * 2;
            e[0] = std::cos(angle);   // the oracle's exact calls (host_reference.hpp:114)
            e[1] = std::sin(angle);
            th *= theta_scale;   // ops.cpp:5979-5989: the chain, after EVERY pair's use
        }
    }
}

/// GELU tanh over n elements (the FFN intermediates: n_ff_dense 2112 / n_ff_exp 704 per token).
inline void gelu_tanh_f32(const float* x, float* y, int64_t n, void* stream) {
    if (n <= 0) return;
    const int64_t want = (n + 255) / 256;
    const int blocks = (int)(want < 8192 ? want : 8192);
    k_gelu<<<(unsigned)blocks, 256, 0, (cudaStream_t)stream>>>(x, y, n);
}

// --------------------------------------------------------------------------------------------
// Attention (task 008): scores -> mask -> softmax -> weighted sum.  The kernel receives ALREADY-
// PREPARED Q/K/V - the caller (task 010's driver) does the per-head norms, RoPE on Q/K, the V norm
// (V on the full-attention layers is the raw K projection, gemma4.cpp:245-247) and applies the
// output projection wo itself.  This kernel does none of that; it reads the buffers it is handed.
//
// Layout contract (task 013's KV cache must match):
//   q   [n_q, head_dim]              token-major, the same [n_tokens][n_rows][dim] contract as
//                                    rope_f32 above: row r = t * n_head + h is the head-h row of
//                                    token t.  Decode: n_q = n_head (one token, pos[0] is used).
//                                    Prefill: n_q = n_tokens_q * n_head, pos[t] per token - ONE
//                                    kernel serves both (the per-row range below).
//   k   [n_kv, n_head_kv, head_dim]  cache slot j at k + (j * n_head_kv + kvh) * head_dim, i.e.
//                                    contiguous per position.
//   v   the same shape as k.
//   pos one int32 per TOKEN: pos[t] is the ABSOLUTE position of token t's q rows (the same pos
//       array rope_f32 consumes).
//   out [n_q, head_dim], the layout of q.
//   Cache slot j <-> ABSOLUTE position kv_start + j; the cache holds [kv_start, kv_start + n_kv - 1].
//   ring (task 013): the cache's PHYSICAL slot count when the cache is a RING.  ring <= 0: the
//       cache is LINEAR - physical slot = j, the behaviour above, bit-identical.  ring > 0: the
//       physical slot holding absolute position q is q % ring, so cache index j reads physical
//       slot (kv_start + j) % ring.  The driver (kv_cache.hpp's Gemma4KvCache) sizes an SWA
//       layer's cache at exactly `window` rows and passes ring = window with
//       kv_start = max(0, p - window + 1), n_kv = min(p + 1, window); kv_start / n_kv / window
//       are unchanged, so the attended ABSOLUTE range is identical either way - only WHERE each
//       row lives in memory moves.
//
// Semantics - the oracle is the attention block INLINE in host_reference.hpp's block_forward
// (:357-382; there is no standalone oracle attention function - recorded deviation):
//   * GQA mapping is DIVISION: q head h uses kv head h / (n_head / n_head_kv) - consecutive q heads
//     share a kv head.  Verified on every llama.cpp path: ggml-cpu/ops.cpp:8662 (rk2 = neq2/nek2),
//     8725 (ik2 = iq2/rk2); fattn-tile.cuh:855-858 (head0 / gqa_ratio); repack.cpp:4220-4226;
//     fattn-mkl.cpp:544 (kvh_base_head = ikvh * gqa_ratio).  MODULO (h % n_head_kv) is a DIFFERENT
//     mapping and fails the oracle - the task-008 spec's "h % n_head_kv" claim is wrong.
//   * Score = q . k with NO 1/sqrt(head_dim) scaling: gemma4.cpp:11 f_attention_scale = 1.0
//     ("Gemma4 uses self.scaling = 1.0 (no pre-attn scaling)").
//   * Attended ABSOLUTE positions for q row (t, h), p = pos[t]:
//       [max(kv_start, p - window + 1), min(p, kv_start + n_kv - 1)]     (window == 0: full history)
//     the oracle's j0 = max(0, t - (win - 1)) (:364) with the cache clip above; causal = j <= p.
//   * Softmax fp32, the oracle's exact shape: max, exp(s - max) accumulated in DOUBLE
//     (host_reference.hpp:88), inv = 1/(float)sum (:93), then the weighted sum of V accumulated in
//     f32, j ascending (:376-380).  An EMPTY attended set (pos outside the cache) writes zeros -
//     the oracle never hits it (its cache holds every position 0..t); the kernel defines it as
//     zeros so a mis-wired driver fails loudly instead of reading garbage.
//
// Structure - one block per q row, 256 threads, THREE streaming passes over the attended cache
// range (max; the double sum of exp; p * V), the score recomputed per pass.  Each score is a
// block-reduced dot: the f32 products of the oracle's :370 accumulated in double (exact f32
// products - wsum_d tree + the 8 warp partials, the k_rms_norm pattern), cast to f32 to match the
// oracle's f32 scores.  K is read three times - the correctness-first shape (the oracle's own f32
// sequential dot is the accuracy floor; a flash-style single pass with online softmax is the
// follow-up optimization, the signature stays).  fp32 in/out, fp32 accumulation; fp16/bf16 inputs
// are deliberately not here yet (the parity tolerance decides - task 014).
// --------------------------------------------------------------------------------------------

/// The full-warp xor tree over a float max (the wsum_d pattern): the softmax max - the router's
/// (k_router_topk) and the attention fast path's (k_attn_fwd).
__device__ __forceinline__ float wmax_f(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, o, 32));
    return x;
}

/// Block-reduced dot of the shared q row against one K row: the f32 products (the oracle's
/// qr[d] * kr[d], host_reference.hpp:370) accumulated in double, warp tree + the 8 warp partials
/// (the k_rms_norm pattern), cast to f32 - the oracle's scores are f32.  Every thread gets the
/// score back; the two __syncthreads must be reached by ALL threads of the block (uniform control
/// flow - the caller guarantees it).
__device__ float block_dot(const float* qs, const uint16_t* kr, int head_dim, int tid,
                           double* warp_part, float* s_sh) {
    double acc = 0.0;
    for (int d = tid; d < head_dim; d += 256) acc += (double)(qs[d] * g4_b2f(kr[d]));
    acc = wsum_d(acc);
    if ((tid & 31) == 0) warp_part[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        double s = 0.0;
        for (int i = 0; i < 8; ++i) s += warp_part[i];   // the 8 warp partials, in order
        *s_sh = (float)s;
    }
    __syncthreads();
    return *s_sh;
}

/// block_dot for the int8 KV format: the K row is codes + one fp32 scale per kKvQ8Block values
/// (ksc[d >> 6] is this row's scale for element d).  The products become the oracle's qr[d] *
/// (code[d] * scale[d / 64]) - the quantisation's deviation, the same class as the bf16 operands
/// the WMMA path documents - accumulated in double exactly like block_dot (the oracle's f32
/// sequential dot is the accuracy floor).
__device__ float block_dot_q8(const float* qs, const int8_t* kr, const float* ksc, int head_dim,
                              int tid, double* warp_part, float* s_sh) {
    double acc = 0.0;
    for (int d = tid; d < head_dim; d += 256) acc += (double)(qs[d] * ((float)kr[d] * ksc[d >> 6]));
    acc = wsum_d(acc);
    if ((tid & 31) == 0) warp_part[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        double s = 0.0;
        for (int i = 0; i < 8; ++i) s += warp_part[i];
        *s_sh = (float)s;
    }
    __syncthreads();
    return *s_sh;
}

/// The int8 format's scale row for one position's one kv head: scales are [slot][width / 64] with
/// width = n_head_kv * head_dim, so (slot, kvh)'s row base is (slot * n_head_kv + kvh) *
/// (head_dim / 64) - head_dim a multiple of 64 on every gemma4 shape (256, 512) and on the tests'
/// smallest (64), so a 64-value block never spans two kv heads.
__device__ __forceinline__ const float* q8_scale_row(const float* scales, int64_t slot, int n_head_kv,
                                                     int kvh, int head_dim) {
    return scales + (slot * n_head_kv + kvh) * (int64_t) (head_dim >> 6);
}

/// The score cap for the fast path below: a row whose attended range is <= this many positions
/// keeps its scores in shared; longer ones fall back to the three-pass form.  The cap is a RUNTIME
/// bound (the launcher sizes the shared allocation for min(n_kv, kScoreMax)): a decode step or a
/// prefill chunk whose whole history fits stays on the one-score-per-position path, and only the
/// genuinely long ranges (full-attention layers past kScoreMax positions) pay the three passes.
constexpr int kScoreMax = 8192;

/// TWO shapes, one kernel.  The FAST path (ns <= score_cap, the launcher's min(n_kv, kScoreMax)) computes each score ONCE into shared
/// and reuses it for the max, the exp-sum and the p*V pass - the old form ran the same double
/// block_dot THREE times per position (the profile: 3x the dot work for zero extra information,
/// 135 us per launch on the RX 9070).  Its values are the old ones: block_dot is unchanged (the
/// f32 products, the DOUBLE accumulation - the oracle's f32 sequential dot is the accuracy floor,
/// see attention_test's header), the max is order-exact, the exp-sum is the oracle's double sum
/// (:88-92, tree order instead of index order - a double-level difference), inv = 1 / (float)sum
/// (:93), p = expf(s - m) * inv (:90, :95), and the V accumulation is j-ascending f32 (:374-380)
/// as before.  The SLOW path (ns > score_cap) is the old three-pass code verbatim - correct for
/// any context length, it just cannot amortise a row over shared.
__global__ void __launch_bounds__(256) k_attn_fwd(const float* __restrict__ q, KvView kv,
                                                  float* __restrict__ out,
                                                  const int32_t* __restrict__ pos, int n_q, int n_kv,
                                                  int n_head, int n_head_kv, int head_dim, int window,
                                                  int kv_start, int ring, int score_cap) {
    extern __shared__ float smem[];   // [head_dim] qs, [head_dim] accs, [score_cap] scores
    __shared__ float s_sh;
    __shared__ float wmax_sh[8];
    __shared__ double warp_part[8];
    float* qs = smem;
    float* accs = smem + head_dim;
    float* scores = smem + 2 * head_dim;
    const int tid = threadIdx.x;
    const int gqa = n_head / n_head_kv;
    for (int row = blockIdx.x; row < n_q; row += gridDim.x) {
        const int t = row / n_head;              // the token this row belongs to
        const int h = row - t * n_head;          // the head
        const int kvh = h / gqa;                 // DIVISION mapping (the section header)
        const int p = pos[t];                    // this token's ABSOLUTE position
        const int lo = window > 0 ? max(kv_start, p - window + 1) : kv_start;
        const int hi = min(p, kv_start + n_kv - 1);
        for (int d = tid; d < head_dim; d += 256) {
            qs[d] = q[(size_t)row * (size_t)head_dim + d];
            accs[d] = 0.0f;
        }
        __syncthreads();
        if (hi < lo) {   // the token's position is outside the cache: zeros (the section header)
            for (int d = tid; d < head_dim; d += 256) out[(size_t)row * (size_t)head_dim + d] = 0.0f;
            __syncthreads();
            continue;
        }
        const int j_lo = lo - kv_start, j_hi = hi - kv_start;
        const int ns = j_hi - j_lo + 1;
        if (ns <= score_cap) {
            // phase A: one block_dot per position, the score into shared (the same call the old
            // three passes each ran; every thread gets the same s and stores it - same value).
            // The int8 format dequantises in the dot (block_dot_q8); --kv-resident reads the
            // positions older than the window from the host cold copy (linear rows), the rest
            // from the device copy (its ring) - the same bytes either way.
            for (int j = j_lo; j <= j_hi; ++j) {
                const int64_t a = kv_start + j;
                const bool cold = kv.hot_start >= 0 && a < kv.hot_start;
                const size_t phys = cold ? (size_t) a
                                         : (ring > 0 ? (size_t) ((kv_start + j) % ring) : (size_t) j);
                if (kv.kc) {
                    scores[j - j_lo] =
                        block_dot_q8(qs, (cold ? kv.hkc : kv.kc) + (phys * n_head_kv + kvh) * (size_t) head_dim,
                                     q8_scale_row(cold ? kv.hks : kv.ks, phys, n_head_kv, kvh, head_dim),
                                     head_dim, tid, warp_part, &s_sh);
                } else {
                    scores[j - j_lo] =
                        block_dot(qs, (cold ? kv.hk16 : kv.k16) + (phys * n_head_kv + kvh) * (size_t) head_dim,
                                  head_dim, tid, warp_part, &s_sh);
                }
            }
            __syncthreads();
            // phase B: the oracle's softmax over the row's scores (host_reference.hpp:86-96):
            // f32 max (a tree - max is order-exact), expf(s - m) (:90), the sum in DOUBLE (:91),
            // inv = 1 / (float)sum (:92-93), y *= inv (:95) - all in place in scores[].
            float m = -INFINITY;
            for (int i = tid; i < ns; i += 256) m = fmaxf(m, scores[i]);
            m = wmax_f(m);
            if ((tid & 31) == 0) wmax_sh[tid >> 5] = m;
            __syncthreads();
            if (tid == 0) {
                float mm = wmax_sh[0];
                for (int i = 1; i < 8; ++i) mm = fmaxf(mm, wmax_sh[i]);
                s_sh = mm;
            }
            __syncthreads();
            const float maxv = s_sh;
            double l = 0.0;
            for (int i = tid; i < ns; i += 256) {
                scores[i] = expf(scores[i] - maxv);           // :90 (std::exp(float) -> expf)
                l += (double) scores[i];                      // :91, the sum in double
            }
            l = wsum_d(l);
            if ((tid & 31) == 0) warp_part[tid >> 5] = l;
            __syncthreads();
            if (tid == 0) {
                double s = 0.0;
                for (int i = 0; i < 8; ++i) s += warp_part[i];   // the 8 warp partials, in order
                s_sh = 1.0f / (float) s;                         // :92-93
            }
            __syncthreads();
            const float inv = s_sh;
            for (int i = tid; i < ns; i += 256) scores[i] *= inv;   // :95
            __syncthreads();
            // phase C: the weighted sum of V (the old pass 3 without its block_dot): p from
            // shared, j ascending, accs f32 - :374-380 line for line.  Same int8 / q4 / cold-copy
            // selection as phase A (the hybrid's V is the rotated q4_0 pool: the dequantised value
            // enters the sum rotated, and the row is un-rotated below before it is written out).
            for (int j = j_lo; j <= j_hi; ++j) {
                const int64_t a = kv_start + j;
                const bool cold = kv.hot_start >= 0 && a < kv.hot_start;
                const size_t phys = cold ? (size_t) a
                                         : (ring > 0 ? (size_t) ((kv_start + j) % ring) : (size_t) j);
                const float pj = scores[j - j_lo];
                if (kv.vc) {
                    const int8_t* vr = (cold ? kv.hvc : kv.vc) + (phys * n_head_kv + kvh) * (size_t) head_dim;
                    const float* vsc = q8_scale_row(cold ? kv.hvs : kv.vs, phys, n_head_kv, kvh, head_dim);
                    for (int d = tid; d < head_dim; d += 256) accs[d] += pj * ((float) vr[d] * vsc[d >> 6]);
                } else if (kv.vq) {
                    const uint8_t* vp = (cold ? kv.hvq : kv.vq) +
                                        (phys * n_head_kv + kvh) * (size_t) (head_dim >> 5) * kKvQ4BlockBytes;
                    for (int d = tid; d < head_dim; d += 256) {
                        const int blk = d >> 5, rem = d & 31;
                        const kv_q4_block* qb = (const kv_q4_block*) (vp + (size_t) blk * kKvQ4BlockBytes);
                        const uint8_t byte = qb->qs[rem < 16 ? rem : rem - 16];
                        const int nib = (rem < 16 ? (byte & 15) : (byte >> 4)) - 8;
                        accs[d] += pj * (nib * strata::kernels::f32_from_f16(qb->d));
                    }
                } else {
                    const uint16_t* vr = (cold ? kv.hv16 : kv.v16) + (phys * n_head_kv + kvh) * (size_t) head_dim;
                    for (int d = tid; d < head_dim; d += 256) accs[d] += pj * g4_b2f(vr[d]);
                }
            }
        } else {
            // the slow path: the old three passes (max, exp-sum, p*V - each pass runs its own
            // block_dot; correct for any ns, the fast path's shared is what runs out).  The
            // int8 / cold-copy selection lives in the two lambdas below - the passes call the
            // same per-position score and V step the fast path's phases A and C use.
            auto score_at = [&](int j) {
                const int64_t a = kv_start + j;
                const bool cold = kv.hot_start >= 0 && a < kv.hot_start;
                const size_t phys = cold ? (size_t) a
                                         : (ring > 0 ? (size_t) ((kv_start + j) % ring) : (size_t) j);
                if (kv.kc)
                    return block_dot_q8(
                        qs, (cold ? kv.hkc : kv.kc) + (phys * n_head_kv + kvh) * (size_t) head_dim,
                        q8_scale_row(cold ? kv.hks : kv.ks, phys, n_head_kv, kvh, head_dim), head_dim,
                        tid, warp_part, &s_sh);
                return block_dot(
                    qs, (cold ? kv.hk16 : kv.k16) + (phys * n_head_kv + kvh) * (size_t) head_dim, head_dim,
                    tid, warp_part, &s_sh);
            };
            auto v_add = [&](int j, float pj) {
                const int64_t a = kv_start + j;
                const bool cold = kv.hot_start >= 0 && a < kv.hot_start;
                const size_t phys = cold ? (size_t) a
                                         : (ring > 0 ? (size_t) ((kv_start + j) % ring) : (size_t) j);
                if (kv.vc) {
                    const int8_t* vr = (cold ? kv.hvc : kv.vc) + (phys * n_head_kv + kvh) * (size_t) head_dim;
                    const float* vsc = q8_scale_row(cold ? kv.hvs : kv.vs, phys, n_head_kv, kvh, head_dim);
                    for (int d = tid; d < head_dim; d += 256) accs[d] += pj * ((float) vr[d] * vsc[d >> 6]);
                } else if (kv.vq) {
                    const uint8_t* vp = (cold ? kv.hvq : kv.vq) +
                                        (phys * n_head_kv + kvh) * (size_t) (head_dim >> 5) * kKvQ4BlockBytes;
                    for (int d = tid; d < head_dim; d += 256) {
                        const int blk = d >> 5, rem = d & 31;
                        const kv_q4_block* qb = (const kv_q4_block*) (vp + (size_t) blk * kKvQ4BlockBytes);
                        const uint8_t byte = qb->qs[rem < 16 ? rem : rem - 16];
                        const int nib = (rem < 16 ? (byte & 15) : (byte >> 4)) - 8;
                        accs[d] += pj * (nib * strata::kernels::f32_from_f16(qb->d));
                    }
                } else {
                    const uint16_t* vr = (cold ? kv.hv16 : kv.v16) + (phys * n_head_kv + kvh) * (size_t) head_dim;
                    for (int d = tid; d < head_dim; d += 256) accs[d] += pj * g4_b2f(vr[d]);   // j ascending, :376-380
                }
            };
            float m = -INFINITY;                     // pass 1: the max score (exact)
            for (int j = j_lo; j <= j_hi; ++j) m = max(m, score_at(j));
            double l = 0.0;                          // pass 2: sum exp(s - m), double (oracle :88)
            for (int j = j_lo; j <= j_hi; ++j) l += (double) expf(score_at(j) - m);
            const float inv = 1.0f / (float) l;      // oracle :93
            for (int j = j_lo; j <= j_hi; ++j)       // pass 3: p = exp(s - m) * inv, acc += p * V
                v_add(j, expf(score_at(j) - m) * inv);
        }
        // the hybrid's V was stored rotated, so the row just accumulated is a mix of rotated
        // values: un-rotate it (H is self-inverse - the main engine's layer.cpp:1329) before the
        // write.  bf16 / int8 V are unrotated: nothing to do.
        if (kv.vq) g4_fwht_shared(accs, head_dim, tid);
        for (int d = tid; d < head_dim; d += 256) out[(size_t)row * (size_t)head_dim + d] = accs[d];
        __syncthreads();
    }
}

/// One launch of k_attn_fwd - the section header carries the full layout contract and semantics.
/// window == 0 is full history, window > 0 the SWA window (the attended lower bound is
/// p - window + 1).  kv_start is the cache's first ABSOLUTE position (slot j <-> kv_start + j).
/// ring <= 0: linear cache (physical slot = j, bit-identical to task 008); ring > 0: the cache is
/// a ring of `ring` physical rows, cache index j reads physical slot (kv_start + j) % ring (task
/// 013's Gemma4KvCache).  n_q = n_head for one decode token, n_q = n_tokens_q * n_head for a
/// prefill chunk (row r = t * n_head + h, pos[t] per token).  No launch for a degenerate shape
/// (n_q / n_head / n_head_kv / head_dim <= 0); n_kv == 0 leaves every range empty and writes zeros
/// (no k/v read).
inline void attn_fwd_f32(const float* q, const KvView& kv, float* out, const int32_t* pos,
                         int n_q, int n_kv, int n_head, int n_head_kv, int head_dim, int window,
                         int kv_start, int ring, void* stream) {
    if (n_q <= 0 || n_head <= 0 || n_head_kv <= 0 || head_dim <= 0) return;
    const int blocks = n_q < 65535 ? n_q : 65535;
    // the fast path's shared budget: scores for the launch's longest attended range (min(n_kv,
    // kScoreMax)); ranges longer than the cap keep the three-pass form below
    const int cap = n_kv < kScoreMax ? n_kv : kScoreMax;
    const int smem_bytes = (2 * head_dim + cap) * (int)sizeof(float);
    // opt in to the largest dynamic shared the cap can need (head_dim is at most 512, the full
    // attention class): the driver's default limit is lower than kScoreMax's budget
    static bool attr_done = false;
    if (!attr_done) {
        (void)cudaFuncSetAttribute(k_attn_fwd, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                   (2 * 512 + kScoreMax) * (int)sizeof(float));
        attr_done = true;
    }
    k_attn_fwd<<<(unsigned)blocks, 256, smem_bytes, (cudaStream_t)stream>>>(
        q, kv, out, pos, n_q, n_kv, n_head, n_head_kv, head_dim, window, kv_start, ring, cap);
}

/// The task-013 shape: a bf16 device cache, no streaming (the kv_start 0 / ring 0 or SWA ring
/// calls the tests and the unstreamed engine make).
inline void attn_fwd_f32(const float* q, const uint16_t* k, const uint16_t* v, float* out,
                         const int32_t* pos, int n_q, int n_kv, int n_head, int n_head_kv,
                         int head_dim, int window, int kv_start, int ring, void* stream) {
    KvView kv;
    kv.k16 = k;
    kv.v16 = v;
    attn_fwd_f32(q, kv, out, pos, n_q, n_kv, n_head, n_head_kv, head_dim, window, kv_start, ring, stream);
}

/// The hybrid's un-rotate, as its own launch: the WMMA / warp-per-row kernels accumulate the
/// weighted sum of the ROTATED q4 V pool, and FWHT is linear and self-inverse - un-rotating the
/// row just accumulated un-rotates every V in it (the main engine's layer.cpp:1329).  One block
/// per output row, the same butterfly as g4_fwht_shared; the k_attn_fwd (f32) kernel un-rotates
/// in-kernel and never calls this.
__global__ void __launch_bounds__(256) k_unrotate_rows(float* __restrict__ out, int n_rows,
                                                        int head_dim) {
    __shared__ float vsh[512];
    const int row = blockIdx.x;
    if (row >= n_rows) return;
    float* r = out + (size_t) row * head_dim;
    for (int d = threadIdx.x; d < head_dim; d += 256) vsh[d] = r[d];
    g4_fwht_shared(vsh, head_dim, threadIdx.x);
    for (int d = threadIdx.x; d < head_dim; d += 256) r[d] = vsh[d];
}

inline void unrotate_rows(float* out, int n_rows, int head_dim, void* stream) {
    if (!out || n_rows <= 0 || head_dim <= 0) return;
    k_unrotate_rows<<<(unsigned) n_rows, 256, 0, (cudaStream_t) stream>>>(out, n_rows, head_dim);
}

// --------------------------------------------------------------------------------------------
// Step 3 (prefill rebuild): the tensor-core path's attention - WARP-PER-ROW, online softmax.
// The pair path's k_attn_fwd spends two __syncthreads and a DOUBLE tree per score; at prefill's
// scale (2048 tokens x 16 heads x up to 2048 positions) the barriers dominate the phase.  This
// kernel keeps the pair path's MATH CONTRACT (the same q/k/v/out layout, the same per-row lo/hi,
// the same window/ring semantics, the same zero rows) but:
//   * one WARP per output row (row r = t*n_head + h): the score is the warp's 32-lane partial
//     dot of qr[d]*kr[d] (f32 products, the oracle's f32 dots) + a 5-step xor tree - no barrier,
//   * the softmax is ONLINE (flash form): m/l rescale as scores stream, so no score storage and
//     no second pass over the range - the reassociation is the documented deviation (the same
//     class as steps 1-2's FP16 rounding; the pair path stays the default and bit-identical),
//   * K/V rows stream from global per position: consecutive rows of a block are the same token's
//     heads, which share each kv head's slice (the full layers are 8:1 GQA, kv_heads 2) - the L2
//     serves the group from one read.
// q/k/v stay FP32 here (the cache is FP32; converting would add rounding for no phase win - the
// phase is barrier-bound, not bandwidth-bound).  Off unless STRATA_GEMMA4_TC=1.
// --------------------------------------------------------------------------------------------

/// Warp-per-row forward attention.  Same layout contract as k_attn_fwd's header above.
/// NQ4 = head_dim / 128: each lane owns the float4 tiles at d = lane*4 + i*128, so a K/V row is
/// NQ4 vectorised loads per position (4 at head_dim 512, 2 at 256) - the same bytes as the scalar
/// form in a quarter of the load instructions, fully coalesced and 16B-aligned (head_dim a
/// multiple of 128; every cache row's base a multiple of 256 floats).  Templated so the inner
/// loops fold completely.
template <int NQ4>
__global__ void __launch_bounds__(256) k_attn_fwd_tc(const float* __restrict__ q, KvView kv,
                                                     float* __restrict__ out,
                                                     const int32_t* __restrict__ pos, int n_q,
                                                     int n_kv, int n_head, int n_head_kv,
                                                     int head_dim, int window, int kv_start,
                                                     int ring) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (row >= n_q) return;
    const int lane = threadIdx.x & 31;
    const int t = row / n_head;
    const int h = row - t * n_head;
    const int kvh = h / (n_head / n_head_kv);          // DIVISION mapping (the section header)
    const int p = pos[t];
    const int lo = window > 0 ? max(kv_start, p - window + 1) : kv_start;
    const int hi = min(p, kv_start + n_kv - 1);
    if (hi < lo) {                                      // the position is outside the cache: zeros
        float4* o = (float4*) (out + (size_t) row * head_dim) + lane;
        for (int i = 0; i < NQ4; ++i) o[i * 32] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }
    const float* qr = q + (size_t) row * head_dim + lane * 4;
    float4 qk[NQ4];
#pragma unroll
    for (int i = 0; i < NQ4; ++i) qk[i] = *(const float4*) (qr + i * 128);
    float4 acc[NQ4];
#pragma unroll
    for (int i = 0; i < NQ4; ++i) acc[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float m = -INFINITY, l = 0.0f;
    // j is the ABSOLUTE position (lo/hi are absolute): the device slot is j % ring, and under
    // --kv-resident the positions below hot_start read the host cold copy's linear rows.  (The
    // pre-streaming form added kv_start here; every caller passes kv_start 0, where the two are
    // the same - the corrected form is the one the f32 kernel's cache-index contract implies.)
    for (int j = lo; j <= hi; ++j) {
        const bool cold = kv.hot_start >= 0 && j < kv.hot_start;
        const size_t phys = cold ? (size_t) j
                                 : (ring > 0 ? (size_t) (j % ring) : (size_t) j);
        float s = 0.0f;
        if (kv.kc) {
            const int8_t* kr =
                (cold ? kv.hkc : kv.kc) + (phys * n_head_kv + kvh) * (size_t) head_dim + lane * 4;
            const float* ksc = q8_scale_row(cold ? kv.hks : kv.ks, phys, n_head_kv, kvh, head_dim);
#pragma unroll
            for (int i = 0; i < NQ4; ++i) {
                const int8_t* kp = kr + i * 128;
                // this lane's four dims (lane*4 + i*128 + 0..3) share one 64-value block
                const float qsc = ksc[(lane >> 4) + i * 2];
                s += qk[i].x * ((float) kp[0] * qsc) + qk[i].y * ((float) kp[1] * qsc) +
                     qk[i].z * ((float) kp[2] * qsc) + qk[i].w * ((float) kp[3] * qsc);
            }
        } else {
            const uint16_t* kr =
                (cold ? kv.hk16 : kv.k16) + (phys * n_head_kv + kvh) * (size_t) head_dim + lane * 4;
#pragma unroll
            for (int i = 0; i < NQ4; ++i) {
                const uint16_t* kp = kr + i * 128;
                s += qk[i].x * g4_b2f(kp[0]) + qk[i].y * g4_b2f(kp[1]) + qk[i].z * g4_b2f(kp[2]) +
                     qk[i].w * g4_b2f(kp[3]);
            }
        }
        s = wsum_f(s);                                  // the score, f32 products, no barrier
        const float mn = fmaxf(m, s);                   // online softmax (flash form)
        const float sc = (m == -INFINITY) ? 0.0f : expf(m - mn);
        const float pj = expf(s - mn);
        l = l * sc + pj;
        m = mn;
        if (kv.vc) {
            const int8_t* vr =
                (cold ? kv.hvc : kv.vc) + (phys * n_head_kv + kvh) * (size_t) head_dim + lane * 4;
            const float* vsc = q8_scale_row(cold ? kv.hvs : kv.vs, phys, n_head_kv, kvh, head_dim);
#pragma unroll
            for (int i = 0; i < NQ4; ++i) {
                const int8_t* vp = vr + i * 128;
                const float qsc = vsc[(lane >> 4) + i * 2];
                acc[i].x = acc[i].x * sc + pj * ((float) vp[0] * qsc);
                acc[i].y = acc[i].y * sc + pj * ((float) vp[1] * qsc);
                acc[i].z = acc[i].z * sc + pj * ((float) vp[2] * qsc);
                acc[i].w = acc[i].w * sc + pj * ((float) vp[3] * qsc);
            }
        } else if (kv.vq) {
            // the hybrid's V: the rotated q4_0 pool.  The lane's four dims (lane*4 + i*128) sit
            // in ONE 32-value block (4 divides 32); element j of the block is the low nibble of
            // qs[j] and j + 16 the high one, and the block's scale is its fp16 d.
            const uint8_t* vrow = (cold ? kv.hvq : kv.vq) +
                                  (phys * n_head_kv + kvh) * (size_t) (head_dim >> 5) * kKvQ4BlockBytes;
#pragma unroll
            for (int i = 0; i < NQ4; ++i) {
                const int d0 = lane * 4 + i * 128;
                const kv_q4_block* qb = (const kv_q4_block*) (vrow + (size_t) (d0 >> 5) * kKvQ4BlockBytes);
                const float vd = strata::kernels::f32_from_f16(qb->d);
                const int rem = d0 & 31;
                const uint8_t* bytes = qb->qs + (rem < 16 ? rem : rem - 16);
                const int sh = rem < 16 ? 0 : 4;
                acc[i].x = acc[i].x * sc + pj * (float) (((int) bytes[0] >> sh & 15) - 8) * vd;
                acc[i].y = acc[i].y * sc + pj * (float) (((int) bytes[1] >> sh & 15) - 8) * vd;
                acc[i].z = acc[i].z * sc + pj * (float) (((int) bytes[2] >> sh & 15) - 8) * vd;
                acc[i].w = acc[i].w * sc + pj * (float) (((int) bytes[3] >> sh & 15) - 8) * vd;
            }
        } else {
            const uint16_t* vr =
                (cold ? kv.hv16 : kv.v16) + (phys * n_head_kv + kvh) * (size_t) head_dim + lane * 4;
#pragma unroll
            for (int i = 0; i < NQ4; ++i) {
                const uint16_t* vp = vr + i * 128;
                acc[i].x = acc[i].x * sc + pj * g4_b2f(vp[0]);
                acc[i].y = acc[i].y * sc + pj * g4_b2f(vp[1]);
                acc[i].z = acc[i].z * sc + pj * g4_b2f(vp[2]);
                acc[i].w = acc[i].w * sc + pj * g4_b2f(vp[3]);
            }
        }
    }
    const float inv = 1.0f / l;
    float4* o = (float4*) (out + (size_t) row * head_dim) + lane;
#pragma unroll
    for (int i = 0; i < NQ4; ++i)
        o[i * 32] = make_float4(acc[i].x * inv, acc[i].y * inv, acc[i].z * inv, acc[i].w * inv);
}

/// One launch of k_attn_fwd_tc - the layout contract is k_attn_fwd's (same arguments minus
/// score_cap).  8 rows (warps) per block; degenerate shapes write nothing, as there.  A head_dim
/// that is not a multiple of 128 (or past the register tile, 512) falls back to the pair path's
/// kernel - the TC path's shapes are 512 (full) and 256 (SWA).
///
/// SPLIT-KV (flash-decoding), for decode's small n_q: k_attn_fwd_tc gives one row per warp and
/// scans the whole attended range, so a decode step (n_q = n_head = 16) launches (16+7)/8 = 2
/// blocks - 2 of the card's 56 CUs - and the attention phase becomes the long-context decode's
/// whole cost (measured 62.5 ms/token at 5858 ctx, RX 9070 XT).  When a workspace is passed
/// (part_ws / ws_stride / ws_pairs) and n_q is small, every row's range is split into `chunks`
/// pieces instead: one (row, chunk) pair per warp writes that piece's partial online-softmax
/// state (m, l, acc) - the MATH CONTRACT is k_attn_fwd_tc's (the same q/k/v/out layout, the same
/// per-row lo/hi, window/ring/cold semantics, zero rows), only the summation order changes - and
/// k_attn_merge_tc combines the pieces per row (m = max m_c, l = sum l_c e^(m_c-m), acc likewise).
/// Workspace layout: pair = chunk * n_q + row, (head_dim + 4) floats each - [m, l, 2 pad,
/// acc[head_dim]], the pad keeping acc 16B-aligned for the float4 stores; a block's consecutive
/// pairs are the same chunk's rows, so the GQA rows sharing a kv head stay adjacent (the L2
/// reuse the unsplit kernel's block layout gets).  The chunk count comes out of a pair budget and
/// the cache's extent; a launch computing 1 chunk runs the unsplit kernel untouched (the parity
/// dumps and every no-workspace caller keep their exact bytes).
constexpr int kSplitTargetPairs = 448;   // ~56 CUs x 8 warps: the pair count that fills the card
constexpr int kSplitMaxNq = 64;          // above this the unsplit kernel is already parallel
constexpr int kSplitMaxChunks = 64;
constexpr int kSplitMinChunk = 32;       // a chunk shorter than this is launch overhead, not work

template <int NQ4>
__global__ void __launch_bounds__(256) k_attn_split_tc(const float* __restrict__ q, KvView kv,
                                                       float* __restrict__ part,
                                                       const int32_t* __restrict__ pos, int n_q,
                                                       int n_kv, int n_head, int n_head_kv,
                                                       int head_dim, int window, int kv_start,
                                                       int ring, int chunks) {
    const int pair = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (pair >= n_q * chunks) return;
    const int row = pair % n_q;
    const int lane = threadIdx.x & 31;
    const int t = row / n_head;
    const int h = row - t * n_head;
    const int kvh = h / (n_head / n_head_kv);          // DIVISION mapping (the section header)
    const int p = pos[t];
    const int lo0 = window > 0 ? max(kv_start, p - window + 1) : kv_start;
    const int hi0 = min(p, kv_start + n_kv - 1);
    float* const pdst = part + (size_t) pair * (head_dim + 4);
    // This chunk's slice of the row's range: the step is uniform, the last piece may be shorter.
    const int ns = hi0 - lo0 + 1;
    const int step = ns > 0 ? (ns + chunks - 1) / chunks : 0;
    const int lo = lo0 + (pair / n_q) * step;
    const int hi = min(hi0, lo + step - 1);
    if (hi < lo) {                       // an empty piece: the merge skips it (m = -inf)
        pdst[0] = -INFINITY;
        pdst[1] = 0.0f;
        return;
    }
    const float* qr = q + (size_t) row * head_dim + lane * 4;
    float4 qk[NQ4];
#pragma unroll
    for (int i = 0; i < NQ4; ++i) qk[i] = *(const float4*) (qr + i * 128);
    float4 acc[NQ4];
#pragma unroll
    for (int i = 0; i < NQ4; ++i) acc[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float m = -INFINITY, l = 0.0f;
    // j is the ABSOLUTE position, exactly as the unsplit kernel's loop - the same cold/ring
    // index contract; only the range is this chunk's slice.
    for (int j = lo; j <= hi; ++j) {
        const bool cold = kv.hot_start >= 0 && j < kv.hot_start;
        const size_t phys = cold ? (size_t) j
                                 : (ring > 0 ? (size_t) (j % ring) : (size_t) j);
        float s = 0.0f;
        if (kv.kc) {
            const int8_t* kr =
                (cold ? kv.hkc : kv.kc) + (phys * n_head_kv + kvh) * (size_t) head_dim + lane * 4;
            const float* ksc = q8_scale_row(cold ? kv.hks : kv.ks, phys, n_head_kv, kvh, head_dim);
#pragma unroll
            for (int i = 0; i < NQ4; ++i) {
                const int8_t* kp = kr + i * 128;
                // this lane's four dims (lane*4 + i*128 + 0..3) share one 64-value block
                const float qsc = ksc[(lane >> 4) + i * 2];
                s += qk[i].x * ((float) kp[0] * qsc) + qk[i].y * ((float) kp[1] * qsc) +
                     qk[i].z * ((float) kp[2] * qsc) + qk[i].w * ((float) kp[3] * qsc);
            }
        } else {
            const uint16_t* kr =
                (cold ? kv.hk16 : kv.k16) + (phys * n_head_kv + kvh) * (size_t) head_dim + lane * 4;
#pragma unroll
            for (int i = 0; i < NQ4; ++i) {
                const uint16_t* kp = kr + i * 128;
                s += qk[i].x * g4_b2f(kp[0]) + qk[i].y * g4_b2f(kp[1]) + qk[i].z * g4_b2f(kp[2]) +
                     qk[i].w * g4_b2f(kp[3]);
            }
        }
        s = wsum_f(s);                                  // the score, f32 products, no barrier
        const float mn = fmaxf(m, s);                   // online softmax (flash form)
        const float sc = (m == -INFINITY) ? 0.0f : expf(m - mn);
        const float pj = expf(s - mn);
        l = l * sc + pj;
        m = mn;
        if (kv.vc) {
            const int8_t* vr =
                (cold ? kv.hvc : kv.vc) + (phys * n_head_kv + kvh) * (size_t) head_dim + lane * 4;
            const float* vsc = q8_scale_row(cold ? kv.hvs : kv.vs, phys, n_head_kv, kvh, head_dim);
#pragma unroll
            for (int i = 0; i < NQ4; ++i) {
                const int8_t* vp = vr + i * 128;
                const float qsc = vsc[(lane >> 4) + i * 2];
                acc[i].x = acc[i].x * sc + pj * ((float) vp[0] * qsc);
                acc[i].y = acc[i].y * sc + pj * ((float) vp[1] * qsc);
                acc[i].z = acc[i].z * sc + pj * ((float) vp[2] * qsc);
                acc[i].w = acc[i].w * sc + pj * ((float) vp[3] * qsc);
            }
        } else if (kv.vq) {
            // the hybrid's V: the rotated q4_0 pool.  The lane's four dims (lane*4 + i*128) sit
            // in ONE 32-value block (4 divides 32); element j of the block is the low nibble of
            // qs[j] and j + 16 the high one, and the block's scale is its fp16 d.
            const uint8_t* vrow = (cold ? kv.hvq : kv.vq) +
                                  (phys * n_head_kv + kvh) * (size_t) (head_dim >> 5) * kKvQ4BlockBytes;
#pragma unroll
            for (int i = 0; i < NQ4; ++i) {
                const int d0 = lane * 4 + i * 128;
                const kv_q4_block* qb = (const kv_q4_block*) (vrow + (size_t) (d0 >> 5) * kKvQ4BlockBytes);
                const float vd = strata::kernels::f32_from_f16(qb->d);
                const int rem = d0 & 31;
                const uint8_t* bytes = qb->qs + (rem < 16 ? rem : rem - 16);
                const int sh = rem < 16 ? 0 : 4;
                acc[i].x = acc[i].x * sc + pj * (float) (((int) bytes[0] >> sh & 15) - 8) * vd;
                acc[i].y = acc[i].y * sc + pj * (float) (((int) bytes[1] >> sh & 15) - 8) * vd;
                acc[i].z = acc[i].z * sc + pj * (float) (((int) bytes[2] >> sh & 15) - 8) * vd;
                acc[i].w = acc[i].w * sc + pj * (float) (((int) bytes[3] >> sh & 15) - 8) * vd;
            }
        } else {
            const uint16_t* vr =
                (cold ? kv.hv16 : kv.v16) + (phys * n_head_kv + kvh) * (size_t) head_dim + lane * 4;
#pragma unroll
            for (int i = 0; i < NQ4; ++i) {
                const uint16_t* vp = vr + i * 128;
                acc[i].x = acc[i].x * sc + pj * g4_b2f(vp[0]);
                acc[i].y = acc[i].y * sc + pj * g4_b2f(vp[1]);
                acc[i].z = acc[i].z * sc + pj * g4_b2f(vp[2]);
                acc[i].w = acc[i].w * sc + pj * g4_b2f(vp[3]);
            }
        }
    }
    pdst[0] = m;
    pdst[1] = l;
    float4* o = (float4*) (pdst + 4) + lane;
#pragma unroll
    for (int i = 0; i < NQ4; ++i) o[i * 32] = acc[i];   // unscaled: the merge weights and divides
}

/// The split path's merge: one warp per row, the C pieces' (m, l, acc) combined by the standard
/// flash-decoding merge.  A piece with m = -inf contributed nothing (its acc was never written -
/// skipping it also keeps 0 * uninitialized out of the sum); a row whose every piece is empty is
/// outside the cache and gets zeros, the unsplit kernel's contract.
template <int NQ4>
__global__ void __launch_bounds__(256) k_attn_merge_tc(const float* __restrict__ part,
                                                       float* __restrict__ out, int n_q, int chunks,
                                                       int head_dim) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (row >= n_q) return;
    const int lane = threadIdx.x & 31;
    const size_t stride = (size_t) (head_dim + 4);
    float m = -INFINITY;
    for (int c = 0; c < chunks; ++c)
        m = fmaxf(m, part[(size_t) (c * n_q + row) * stride]);
    float4* o = (float4*) (out + (size_t) row * head_dim) + lane;
    if (m == -INFINITY) {
        for (int i = 0; i < NQ4; ++i) o[i * 32] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }
    float4 acc[NQ4];
#pragma unroll
    for (int i = 0; i < NQ4; ++i) acc[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float l = 0.0f;
    for (int c = 0; c < chunks; ++c) {
        const float* p = part + (size_t) (c * n_q + row) * stride;
        const float mc = p[0];
        if (mc == -INFINITY) continue;
        const float w = expf(mc - m);
        l += p[1] * w;
        const float4* a = (const float4*) (p + 4) + lane;
#pragma unroll
        for (int i = 0; i < NQ4; ++i) {
            const float4 x = a[i * 32];
            acc[i].x += x.x * w;
            acc[i].y += x.y * w;
            acc[i].z += x.z * w;
            acc[i].w += x.w * w;
        }
    }
    const float inv = 1.0f / l;
#pragma unroll
    for (int i = 0; i < NQ4; ++i)
        o[i * 32] = make_float4(acc[i].x * inv, acc[i].y * inv, acc[i].z * inv, acc[i].w * inv);
}

inline void attn_fwd_tc(const float* q, const KvView& kv, float* out, const int32_t* pos, int n_q,
                        int n_kv, int n_head, int n_head_kv, int head_dim, int window, int kv_start,
                        int ring, void* stream, float* part_ws = nullptr, int ws_stride = 0,
                        int ws_pairs = 0) {
    if (n_q <= 0 || n_head <= 0 || n_head_kv <= 0 || head_dim <= 0) return;
    if (head_dim % 128 != 0 || head_dim > 512) {
        attn_fwd_f32(q, kv, out, pos, n_q, n_kv, n_head, n_head_kv, head_dim, window, kv_start,
                     ring, stream);
        return;
    }
    const int blocks = (n_q + 7) / 8;
    const unsigned b = (unsigned) blocks;
    cudaStream_t st = (cudaStream_t) stream;
    // The chunk count: the pair budget over n_q, bounded by the cache's extent (a chunk shorter
    // than kSplitMinChunk is overhead, not work) and the workspace's capacity.  1 chunk = the
    // unsplit kernel's launch, byte for byte.
    int chunks = 1;
    if (part_ws && ws_stride >= head_dim + 4 && n_q <= kSplitMaxNq && n_kv > 0) {
        int by_budget = kSplitTargetPairs / n_q;
        int by_extent = n_kv / kSplitMinChunk;
        int by_ws = ws_pairs / n_q;
        chunks = by_budget < by_extent ? by_budget : by_extent;
        if (by_ws < chunks) chunks = by_ws;
        if (chunks < 1) chunks = 1;
    }
    if (chunks > 1) {
        const unsigned sb = (unsigned) ((n_q * chunks + 7) / 8);
        if (head_dim == 512) {
            k_attn_split_tc<4><<<sb, 256, 0, st>>>(q, kv, part_ws, pos, n_q, n_kv, n_head,
                                                   n_head_kv, head_dim, window, kv_start, ring,
                                                   chunks);
            k_attn_merge_tc<4><<<b, 256, 0, st>>>(part_ws, out, n_q, chunks, head_dim);
        } else if (head_dim == 256) {
            k_attn_split_tc<2><<<sb, 256, 0, st>>>(q, kv, part_ws, pos, n_q, n_kv, n_head,
                                                   n_head_kv, head_dim, window, kv_start, ring,
                                                   chunks);
            k_attn_merge_tc<2><<<b, 256, 0, st>>>(part_ws, out, n_q, chunks, head_dim);
        } else {
            k_attn_split_tc<1><<<sb, 256, 0, st>>>(q, kv, part_ws, pos, n_q, n_kv, n_head,
                                                   n_head_kv, head_dim, window, kv_start, ring,
                                                   chunks);
            k_attn_merge_tc<1><<<b, 256, 0, st>>>(part_ws, out, n_q, chunks, head_dim);
        }
        if (kv.vq) unrotate_rows(out, n_q, head_dim, stream);   // the merged rows are rotated sums
        return;
    }
    if (head_dim == 512)
        k_attn_fwd_tc<4><<<b, 256, 0, st>>>(q, kv, out, pos, n_q, n_kv, n_head, n_head_kv,
                                            head_dim, window, kv_start, ring);
    else if (head_dim == 256)
        k_attn_fwd_tc<2><<<b, 256, 0, st>>>(q, kv, out, pos, n_q, n_kv, n_head, n_head_kv,
                                            head_dim, window, kv_start, ring);
    else
        k_attn_fwd_tc<1><<<b, 256, 0, st>>>(q, kv, out, pos, n_q, n_kv, n_head, n_head_kv,
                                            head_dim, window, kv_start, ring);
    if (kv.vq) unrotate_rows(out, n_q, head_dim, stream);   // the hybrid's rows are rotated sums
}

/// The task-013 shape: a bf16 device cache, no streaming.
inline void attn_fwd_tc(const float* q, const uint16_t* k, const uint16_t* v, float* out,
                        const int32_t* pos, int n_q, int n_kv, int n_head, int n_head_kv,
                        int head_dim, int window, int kv_start, int ring, void* stream,
                        float* part_ws = nullptr, int ws_stride = 0, int ws_pairs = 0) {
    KvView kv;
    kv.k16 = k;
    kv.v16 = v;
    attn_fwd_tc(q, kv, out, pos, n_q, n_kv, n_head, n_head_kv, head_dim, window, kv_start, ring,
                stream, part_ws, ws_stride, ws_pairs);
}

// --------------------------------------------------------------------------------------------
// Step 4 (prefill rebuild): the WMMA attention - the batched prefill's attention on the gfx12
// matrix cores.  One block per (tile of query tokens, KV head): the tile's 16 rows are the
// 16/G query heads of 16/G tokens (G = n_head / n_head_kv, 8 on a full layer, 2 on an SWA one),
// so a KV head's rows fill one 16-row WMMA tile.  S = q k^T and O += p v are 16x16x16 BF16 WMMA
// with FP32 accumulation; the online softmax keeps the pair path's per-row lo/hi, window and ring
// contract.  BF16 operands are the documented deviation (the project's highest float format: bf16's
// fp32-sized exponent range, no fp16 overflow); the pair path stays the default and bit-identical.
// --------------------------------------------------------------------------------------------
#if defined(__HIPCC__)
#define STRATA_G4_WMMA 1
typedef short g4_b8 __attribute__((ext_vector_type(8)));   // BF16 bit patterns
typedef float g4_f8 __attribute__((ext_vector_type(8)));
__device__ __forceinline__ g4_f8 g4_wmma(g4_b8 a, g4_b8 b, g4_f8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}

template <int HD, int G, int BN, int WARPS, int RT>
__global__ void __launch_bounds__(WARPS * 32)
    k_attn_fwd_wmma(const float* __restrict__ q, KvView view, float* __restrict__ out,
                    const int32_t* __restrict__ pos, int n_q, int n_kv, int n_head,
                    int n_head_kv, int window, int kv_start, int ring) {
    constexpr int THREADS = WARPS * 32;
    constexpr int LD = HD + 8;          // bf16s per K/V row (16-byte aligned, banks spread)
    constexpr int PSTRIDE = BN + 8;     // bf16s per P row
    constexpr int M = 16 * RT;          // query rows per block (RT row tiles of 16)
    constexpr int TP = M / G;           // query tokens per block
    constexpr int KT = 64 / 16;         // this warp's 64 dims as 16-dim WMMA steps
    constexpr int JT = 64 / 16;         // this warp's 64 output dims as 16-dim tiles
    constexpr int NT = BN / 16;         // this chunk's 16-key tiles
    __shared__ uint16_t kv[BN][LD];
    __shared__ float part[WARPS][M][BN + 1];
    __shared__ uint16_t ph[M][PSTRIDE];
    __shared__ float s_m[M], s_l[M], s_alpha[M];
    __shared__ int s_lo[M], s_hi[M], s_valid[M];
    __shared__ int s_jlo, s_jhi;

    const int kvh = blockIdx.y;
    const int t0 = (int) blockIdx.x * TP;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int col = lane & 15, half = lane >> 4;   // fragment column / k half
    const int dim0 = warp * 64;
    const int n_tok = n_q / n_head;

    // this block's rows: TP tokens x G query heads of kvh
    if (tid < M) {
        const int t = t0 + tid / G, g = tid % G;
        const bool ok = t < n_tok;
        const int p = ok ? pos[t] : -1;
        const int lo = window > 0 ? (p - window + 1 > 0 ? p - window + 1 : 0) : 0;
        const int hi = p < n_kv - 1 ? p : n_kv - 1;
        s_valid[tid] = ok && hi >= lo ? 1 : 0;
        s_lo[tid] = lo;
        s_hi[tid] = hi;
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
        s_alpha[tid] = 0.0f;
    }
    // this warp's Q fragments: row = the row tile's col, k = dim0 + kt*16 + half*8 + i
    g4_b8 qf[RT][KT];
#pragma unroll
    for (int rt = 0; rt < RT; ++rt)
#pragma unroll
        for (int kt = 0; kt < KT; ++kt) {
            const int r = rt * 16 + col, t = t0 + r / G, g = r % G;
            const bool ok = t < n_tok;
            const float* qr = ok ? q + ((size_t) t * n_head + kvh * G + g) * HD + dim0 + kt * 16 + half * 8
                                 : nullptr;
            g4_b8 a;
#pragma unroll
            for (int i = 0; i < 8; ++i) a[i] = (short)(ok ? g4_f2b(qr[i]) : 0);
            qf[rt][kt] = a;
        }
    g4_f8 acc[RT][JT];
#pragma unroll
    for (int rt = 0; rt < RT; ++rt)
#pragma unroll
        for (int j = 0; j < JT; ++j)
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[rt][j][i] = 0.0f;
    __syncthreads();
    if (tid == 0) {   // the block's key range: every valid row's window, unioned
        int lo = 0x7fffffff, hi = -1;
        for (int r = 0; r < M; ++r)
            if (s_valid[r]) {
                lo = lo < s_lo[r] ? lo : s_lo[r];
                hi = hi > s_hi[r] ? hi : s_hi[r];
            }
        s_jlo = lo == 0x7fffffff ? 1 : lo;
        s_jhi = hi;
    }
    __syncthreads();

    // stage BN keys of one tensor (K, then V into the same buffer): BF16 is a copy (no
    // conversion) - half the global bytes of the old f32 read + round; the int8 format dequantises
    // on the store (code * its 64-value block's scale) and the hybrid's rotated q4_0 V dequantises
    // the same way (one 32-value block's fp16 d + two nibble halves) into the same BF16 shared;
    // --kv-resident reads the positions older than the window (j < hot_start) from the host cold
    // copy's linear rows, the rest from the device copy's ring.
    auto stage = [&](const uint16_t* src16, const int8_t* srcc, const float* srcs,
                     const uint16_t* hc16, const int8_t* hcc, const float* hcs,
                     const uint8_t* srcq, const uint8_t* hcq, int j0) {
        for (int e = tid; e < BN * HD / 4; e += THREADS) {
            const int key = e / (HD / 4), d = (e % (HD / 4)) * 4;
            const int j = j0 + key;
            uint16_t* dst = &kv[key][d];
            if (j >= 0 && j < n_kv) {
                const bool cold = view.hot_start >= 0 && j < view.hot_start;
                const size_t phys = cold ? (size_t) j
                                         : (ring > 0 ? (size_t) (j % ring) : (size_t) j);
                if (srcq) {
                    // the hybrid's V: d a multiple of 4, so its four dims sit in ONE half of one
                    // 32-value block (element j of the block is the low nibble of qs[j] and j+16
                    // the high one) - dequantise on the store, the same bf16 shared the int8
                    // path fills.  The rows stay rotated here; the caller's un-rotate pass fixes
                    // the accumulated output (FWHT is linear and self-inverse).
                    const kv_q4_block* qb =
                        (const kv_q4_block*) ((cold ? hcq : srcq) +
                                              (phys * n_head_kv + kvh) * (HD >> 5) * kKvQ4BlockBytes +
                                              (size_t) (d >> 5) * kKvQ4BlockBytes);
                    const float vd = strata::kernels::f32_from_f16(qb->d);
                    const int rem = d & 31;
                    const uint8_t* qbs = qb->qs + (rem & 15);
                    const int sh = rem < 16 ? 0 : 4;
                    dst[0] = g4_f2b((float) (((int) qbs[0] >> sh & 15) - 8) * vd);
                    dst[1] = g4_f2b((float) (((int) qbs[1] >> sh & 15) - 8) * vd);
                    dst[2] = g4_f2b((float) (((int) qbs[2] >> sh & 15) - 8) * vd);
                    dst[3] = g4_f2b((float) (((int) qbs[3] >> sh & 15) - 8) * vd);
                } else if (srcc) {
                    const int8_t* sp = (cold ? hcc : srcc) + (phys * n_head_kv + kvh) * HD + d;
                    const float* scp = q8_scale_row(cold ? hcs : srcs, phys, n_head_kv, kvh, HD);
                    const float s0 = scp[d >> 6];
                    dst[0] = g4_f2b((float) sp[0] * s0);
                    dst[1] = g4_f2b((float) sp[1] * s0);
                    dst[2] = g4_f2b((float) sp[2] * s0);
                    dst[3] = g4_f2b((float) sp[3] * s0);
                } else {
                    const uint16_t* sp = (cold ? hc16 : src16) + (phys * n_head_kv + kvh) * HD + d;
                    dst[0] = sp[0];
                    dst[1] = sp[1];
                    dst[2] = sp[2];
                    dst[3] = sp[3];
                }
            } else {
                dst[0] = dst[1] = dst[2] = dst[3] = 0;
            }
        }
    };
    const auto stage_k = [&](int j0) {
        stage(view.k16, view.kc, view.ks, view.hk16, view.hkc, view.hks, nullptr, nullptr, j0);
    };
    const auto stage_v = [&](int j0) {
        stage(view.v16, view.vc, view.vs, view.hv16, view.hvc, view.hvs, view.vq, view.hvq, j0);
    };

    for (int j0 = s_jlo; j0 <= s_jhi; j0 += BN) {
        stage_k(j0);
        __syncthreads();
        // S partials: this warp's 64 dims of q.k for every row tile and 16-key tile
#pragma unroll
        for (int rt = 0; rt < RT; ++rt)
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                g4_f8 s;
#pragma unroll
                for (int i = 0; i < 8; ++i) s[i] = 0.0f;
#pragma unroll
                for (int kt = 0; kt < KT; ++kt) {
                    const g4_b8 b = *reinterpret_cast<const g4_b8*>(
                        &kv[nt * 16 + col][dim0 + kt * 16 + half * 8]);
                    s = g4_wmma(qf[rt][kt], b, s);
                }
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    part[warp][rt * 16 + 8 * half + i][nt * 16 + col] = s[i];
            }
        __syncthreads();
        // the scores: TPR threads a row, the row's online-softmax step
        constexpr int TPR = THREADS / M;
        {
            const int r = tid / TPR, sub = tid % TPR;
            constexpr int NTC = BN / TPR;
            float mx = -INFINITY;
            float x[NTC];
#pragma unroll
            for (int u = 0; u < NTC; ++u) {
                const int c = sub + u * TPR;
                const int j = j0 + c;
                float s = 0.0f;
#pragma unroll
                for (int w = 0; w < WARPS; ++w) s += part[w][r][c];
                const bool ok = s_valid[r] && j >= s_lo[r] && j <= s_hi[r];
                x[u] = ok ? s : -INFINITY;
                mx = fmaxf(mx, x[u]);
            }
#pragma unroll
            for (int off = TPR / 2; off > 0; off >>= 1)
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
            const float m_old = s_m[r], m_new = fmaxf(m_old, mx);
            const float alpha = m_old == -INFINITY ? 0.0f : expf(m_old - m_new);
            float sum = 0.0f;
#pragma unroll
            for (int u = 0; u < NTC; ++u) {
                const int c = sub + u * TPR;
                const float e = x[u] == -INFINITY ? 0.0f : expf(x[u] - m_new);
                ph[r][c] = g4_f2b(e);
                sum += e;
            }
#pragma unroll
            for (int off = TPR / 2; off > 0; off >>= 1)
                sum += __shfl_xor_sync(0xffffffffu, sum, off);
            if (sub == 0) {
                s_alpha[r] = alpha;
                s_l[r] = s_l[r] * alpha + sum;
                s_m[r] = m_new;
            }
        }
        __syncthreads();
        stage_v(j0);
        __syncthreads();
        // O += p v, rescaled by this chunk's alpha first
#pragma unroll
        for (int rt = 0; rt < RT; ++rt)
#pragma unroll
            for (int j = 0; j < JT; ++j)
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[rt][j][i] *= s_alpha[rt * 16 + 8 * half + i];
#pragma unroll
        for (int rt = 0; rt < RT; ++rt)
#pragma unroll
            for (int ks = 0; ks < NT; ++ks) {
                const g4_b8 a = *reinterpret_cast<const g4_b8*>(&ph[rt * 16 + col][ks * 16 + half * 8]);
#pragma unroll
                for (int jt = 0; jt < JT; ++jt) {
                    g4_b8 b;
#pragma unroll
                    for (int i = 0; i < 8; ++i)
                        b[i] = (short)kv[ks * 16 + half * 8 + i][dim0 + jt * 16 + col];
                    acc[rt][jt] = g4_wmma(a, b, acc[rt][jt]);
                }
            }
        __syncthreads();
    }

    // the rows: row 8*half+i of each row tile's accumulator, this warp's 64 output dims
#pragma unroll
    for (int rt = 0; rt < RT; ++rt)
#pragma unroll
        for (int jt = 0; jt < JT; ++jt) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = rt * 16 + 8 * half + i;
                if (!s_valid[r]) continue;
                const int t = t0 + r / G, g = r % G;
                const float inv = s_l[r] > 0.0f ? 1.0f / s_l[r] : 0.0f;
                out[((size_t) t * n_head + kvh * G + g) * HD + dim0 + jt * 16 + col] = acc[rt][jt][i] * inv;
            }
        }
}
#endif

/// Step 4's launcher: the WMMA attention on the production shapes, the warp-per-row kernel
/// otherwise.  Same contract as attn_fwd_tc (same arguments, same output).
inline void attn_fwd_wmma(const float* q, const KvView& view, float* out, const int32_t* pos,
                          int n_q, int n_kv, int n_head, int n_head_kv, int head_dim, int window,
                          int kv_start, int ring, void* stream) {
#if defined(STRATA_G4_WMMA)
    if (head_dim == 512 && n_head == 16 && n_head_kv == 2) {
        const int tp = 8;   // 4 row tiles x 16 rows / G=8
        k_attn_fwd_wmma<512, 8, 16, 8, 4><<<dim3((n_q / n_head + tp - 1) / tp, n_head_kv), 256,
                                          0, (cudaStream_t) stream>>>(
            q, view, out, pos, n_q, n_kv, n_head, n_head_kv, window, kv_start, ring);
        if (view.vq) unrotate_rows(out, n_q, head_dim, stream);   // the hybrid's rotated V
        return;
    }
    if (head_dim == 256 && n_head == 16 && n_head_kv == 8) {
        const int tp = 8;
        k_attn_fwd_wmma<256, 2, 64, 4, 1><<<dim3((n_q / n_head + tp - 1) / tp, n_head_kv), 128,
                                          0, (cudaStream_t) stream>>>(
            q, view, out, pos, n_q, n_kv, n_head, n_head_kv, window, kv_start, ring);
        if (view.vq) unrotate_rows(out, n_q, head_dim, stream);   // the hybrid's rotated V
        return;
    }
#endif
    attn_fwd_tc(q, view, out, pos, n_q, n_kv, n_head, n_head_kv, head_dim, window, kv_start, ring,
                stream);
}

/// The task-013 shape: a bf16 device cache, no streaming.
inline void attn_fwd_wmma(const float* q, const uint16_t* k, const uint16_t* v, float* out,
                          const int32_t* pos, int n_q, int n_kv, int n_head, int n_head_kv,
                          int head_dim, int window, int kv_start, int ring, void* stream) {
    KvView view;
    view.k16 = k;
    view.v16 = v;
    attn_fwd_wmma(q, view, out, pos, n_q, n_kv, n_head, n_head_kv, head_dim, window, kv_start,
                  ring, stream);
}

// --------------------------------------------------------------------------------------------
// MoE (task 009): the LOCAL router (128 experts / top-8), the GELU-gated expert FFN and the GELU
// dense FFN.  All three are checked in tests/gemma4/moe_test.cpp against the oracle's MoE branch
// (host_reference.hpp:453-538), its expert_ffn (:156-172), its inline dense FFN (block_forward
// :404-451) and its dequant (strata::dequantize_* via ref::dequant_range).
//
// Why a LOCAL router and not the native top-k router (decision, recorded): the native router is a
// fixed allowlist - native_router_topk_supported is (n_expert == 512 && k == 10) ||
// (n_expert == 256 && k == 8) (src/kernels/cuda/native_router.cu:236, verified; the 256/8 path
// instantiates route_topk<256, 8>) - so gemma4's (128, 8) is unsupported, and the router here
// carries the rms+scale prologue anyway (gemma4.cpp:317-320: unweighted rms_norm, then
// * 1/sqrt(n_embd), then * ffn_gate_inp.scale).  Keeping it in this file leaves src/kernels/
// untouched; moe_test asserts the allowlist state so the decision gets revisited if it changes.
//
// Layout contracts (verified against include/strata/gemma4/layout.hpp and the GGUF dim0-contiguous
// convention - layout.hpp:50 "GGUF shapes are element counts, dim 0 contiguous"; a repack that
// copies a slab verbatim therefore needs NO transpose anywhere):
//   inp_w      [n_expert][n_embd] f32 row-major - expert e's row at inp_w + e * n_embd.  This is
//              byte-identical to the GGUF ffn_gate_inp.weight [n_embd, n_expert] (layout.hpp:74-77,
//              dim0 = n_embd contiguous) and to the oracle's rmat indexing (host_reference.hpp:503).
//              The engine dequantises it to f32 first (the router weight is F32 in this file; the
//              table also allows Q8_0/F16/BF16 for it, types::kRouter - layout.hpp:33).
//   inp_scale  [n_embd] f32, PER INPUT CHANNEL (gemma4.cpp:115 create_tensor {n_embd}; the graph
//              multiplies it into the [n_embd] tmp at gemma4.cpp:319; layout.hpp:133 d_n_embd;
//              block_forward copies the same n_embd entries, host_reference.hpp:466).  nullptr =
//              no scale.
//   gate_up    per expert: [2 * n_ff][n_embd] row-major QUANTISED - rows [0, n_ff) the gate,
//              [n_ff, 2 * n_ff) the up (the oracle's fused split, host_reference.hpp:151-155;
//              llama-graph.cpp:2183-2187).  The GGUF ffn_gate_up_exps.weight [n_embd, 2 * n_ff,
//              n_expert] (layout.hpp:79-83) dim0-contiguous IS this layout per expert slab.
//   down       per expert: [n_embd][n_ff] row-major QUANTISED (the oracle's down, :168).  The GGUF
//              ffn_down_exps.weight [n_ff, n_embd, n_expert] (layout.hpp:84-88) dim0-contiguous IS
//              this, verbatim.  down_scales (ffn_down_exps.scale, F32 [n_expert]) may be null
//              (the oracle's empty-scale case, :525).
//   The task-012 repack blob stays [gate rows][up rows][down rows] per expert: gate_up points at
//   the gate rows (the fused gate+up section), down at the down rows - two pointers into one blob.
//   Types are PARAMETRIC: the ids below are the ggml numbers host_reference.hpp's Gemma4RefType
//   uses.  This file's experts are Q4_K gate/up + Q8_0 down, but the layout table allows
//   Q4_K/Q5_K/Q6_K/Q8_0/Q5_0/F16/BF16/F32 (types::kProj, layout.hpp:34) and ffn_down /
//   ffn_down_exps are a per-layer Q8_0/Q5_0 mix (layout.hpp:28; task 003: the Q5_0 down layers
//   3,4,6,7,9,...).  Supported here: F32, F16, BF16, Q8_0, Q5_0, Q4_K, Q6_K - everything the 26B
//   file carries plus the spec's minimums; Q5_K is in the table but no gemma4 file carries it.
//
// Dequant decision (recorded): SCALAR device dequant in this file (dev_dequant_elem), bit-exact
//   mirrors of the host strata::dequantize_* (include/strata/artifact/dequant.hpp, itself
//   transcribed from ggml-quants.c and verified by task 006) - NOT the iq_kernels machinery: the
//   native expert path's epilogue is SwiGLU and its f16 intermediate layout belongs to the prompt
//   path, while gemma4 needs GELU on f32 (the spec's option (b)).  The repo precedent for
//   bit-exact device dequant is src/image/te/te_dequant.cu: every multiply/subtract is
//   __fmul_rn / __fsub_rn / __fadd_rn so no compiler fuses "d1 * q - m1" into one FMA (one
//   rounding instead of two would give other bits than the host's).  The host reference on
//   x86-64 baseline cannot contract either (no FMA ISA), so the bits agree; moe_test cross-checks
//   every supported type element-by-element, BITWISE, against ref::dequant_range.
//
// Arithmetic: the router's matvec mirrors the oracle's f32 SEQUENTIAL accumulation
//   (host_reference.hpp:502-505) with the *_rn intrinsics - bit-exact against the host.  A
//   double-accumulated matvec would differ from the oracle by the oracle's OWN f32 rounding
//   (~1e-5 absolute on logits of this width at N(0, 0.1) weights - the attention_test's measured
//   scaling law), which the 1e-5 weight agreement and the exact-id requirement cannot afford.
//   The FFN dots keep the house's double block-reduction pattern (k_attn_fwd's block_dot) because
//   moe_test scales its synthetic weights so the oracle's own f32 error stays far inside the gate
//   (attention_test.cpp's kQkScale precedent - the oracle's f32 dot is the accuracy floor and
//   task 014's parity tolerance has to live with it; same note as there).  GELU is the SAME tanh
//   formula as k_gelu (gelu_tanh_dev) - NOT SwiGLU/silu.
//
// Structure: one block per token for the router (grid-stride; the multi-row prefill variant is
//   the same kernel at n_rows > 1 - the spec's "multi-row if cheap").  The expert/dense FFNs are
//   ONE block for the decode token: the k experts are summed SEQUENTIALLY (the oracle's order,
//   host_reference.hpp:517-527 - (oe[o] * sc) * wts[s], the DOWN scale FIRST, then the router
//   weight), which keeps the f32 accumulation order deterministic without atomics.  Throughput is
//   deliberately not the point here (correctness first, the spec's option (b)); the report notes
//   what prefill (task 010/011) should do instead.
// --------------------------------------------------------------------------------------------

/// ggml type ids - the same numbers host_reference.hpp's Gemma4RefType uses (this header does not
/// include the oracle; the test uses ref::kType* and the values agree).
enum Gemma4QuantType : uint32_t {
    kTypeF32 = 0, kTypeF16 = 1, kTypeQ5_0 = 6, kTypeQ8_0 = 8,
    kTypeQ4_K = 12, kTypeQ6_K = 14, kTypeBF16 = 30,
};

/// Bytes one quantised blob of n elements occupies - the per-expert slab stride.  The block sizes
/// are the ones host_reference.hpp's dequant_range uses (Q8_0 34/32, Q5_0 22/32, Q4_K 144/256,
/// Q6_K 210/256).  -1 for a type the kernels do not dequant (the caller validates; the layout
/// table does the same at load).
__host__ __device__ inline int64_t quant_blob_bytes(uint32_t type, int64_t n) {
    switch (type) {
        case kTypeF32: return n * 4;
        case kTypeF16:
        case kTypeBF16: return n * 2;
        case kTypeQ8_0: return ((n + 31) / 32) * 34;
        case kTypeQ5_0: return ((n + 31) / 32) * 22;
        case kTypeQ4_K: return ((n + 255) / 256) * 144;
        case kTypeQ6_K: return ((n + 255) / 256) * 210;
        default: return -1;
    }
}

__device__ __forceinline__ uint16_t dev_read_u16(const uint8_t* p) {
    return (uint16_t)(p[0] | ((uint32_t) p[1] << 8));
}

/// Bit-exact mirror of strata::fp16_to_fp32 (dequant.hpp:33-55): subnormals normalised by the
/// same shift loop, infinities/NaNs re-assembled the same way, bit-cast (not a conversion).
/// (No std::memcpy here: the HIP device pass has no <cstring> - the union is the bit-cast.)
__device__ __forceinline__ float dev_fp16_to_fp32(uint16_t h) {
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

/// Bit-exact mirror of strata::bf16_to_fp32 (dequant.hpp:57-62).
__device__ __forceinline__ float dev_bf16_to_fp32(uint16_t h) {
    union { uint32_t u; float f; } bits;
    bits.u = (uint32_t)h << 16;
    return bits.f;
}

/// Bit-exact mirror of strata::get_scale_min_k4 (dequant.hpp:178-186).  The q[j - 0] in the m
/// branch is VERBATIM (ggml-quants.c's own; the dequant.hpp comment: the high 2 bits of the
/// second half come from the low halves' top bits, q[j-4] and q[j]).
__device__ __forceinline__ void dev_get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
    }
}

/// ONE element of a quantised blob, bit-exact against strata::dequantize_* (dequant.hpp) for the
/// supported types: every f32 multiply/subtract that feeds an add/sub is the *_rn intrinsic so no
/// FMA fusion happens (the te_dequant.cu precedent; the host reference cannot contract on
/// x86-64 baseline either, so the bits agree - moe_test checks this bitwise per type).  off is an
/// ELEMENT offset; the quantised types need block-aligned rows (true for every gemma4 shape:
/// n_embd is a multiple of 256 and n_ff of 32 - the oracle's dequant_range requires the same).
__device__ float dev_dequant_elem(uint32_t type, const uint8_t* data, int64_t off) {
    switch (type) {
        case kTypeF32: {   // strata::dequantize_f32 is a straight bit copy (dequant.hpp:298-300)
            const uint8_t* p = data + off * 4;
            union { uint32_t u; float f; } bits;
            bits.u = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
                     ((uint32_t)p[3] << 24);   // little-endian, like the host's memcpy on LE
            return bits.f;
        }
        case kTypeF16:
            return dev_fp16_to_fp32(dev_read_u16(data + off * 2));
        case kTypeBF16:
            return dev_bf16_to_fp32(dev_read_u16(data + off * 2));
        case kTypeQ8_0: {   // dequant.hpp:81-85
            const uint8_t* b = data + (off / 32) * 34;
            const float d = dev_fp16_to_fp32(dev_read_u16(b));
            const int8_t q = ((const int8_t*)(b + 2))[off % 32];
            return __fmul_rn((float)q, d);
        }
        case kTypeQ5_0: {   // dequant.hpp:99-111: the 5th bit of element j is bit j of qh[4]
            const uint8_t* b = data + (off / 32) * 22;
            const float d = dev_fp16_to_fp32(dev_read_u16(b));
            const uint8_t* qh = b + 2;
            const uint8_t* qs = b + 6;
            const uint32_t h =
                (uint32_t)qh[0] | ((uint32_t)qh[1] << 8) | ((uint32_t)qh[2] << 16) | ((uint32_t)qh[3] << 24);
            const int64_t j = off % 32;
            const int x = j < 16
                              ? (int)(qs[j] & 0x0F) | (int)(((h >> j) & 1u) << 4)
                              : (int)(qs[j - 16] >> 4) | (int)(((h >> j) & 1u) << 4);
            return __fmul_rn((float)(x - 16), d);
        }
        case kTypeQ4_K: {   // dequant.hpp:188-206: fp16 d, fp16 dmin, scales[12], qs[128]
            const uint8_t* b = data + (off / 256) * 144;
            const float d = dev_fp16_to_fp32(dev_read_u16(b));        // d
            const float mn = dev_fp16_to_fp32(dev_read_u16(b + 2));   // dmin
            const uint8_t* scales = b + 4;   // 12 bytes
            const uint8_t* q = b + 16;       // 128 bytes
            const int64_t j = off % 256;
            const int g = (int)(j / 64);          // the 64-element group (4 per super-block)
            const int l = (int)(j % 64);
            const int half = l / 32, ll = l - half * 32;   // low nibble / high nibble half
            uint8_t sc, m;
            dev_get_scale_min_k4(2 * g + half, scales, sc, m);
            const float d1 = d * (float)sc, m1 = mn * (float)m;
            const float code = (float)(half ? (q[g * 32 + ll] >> 4) : (q[g * 32 + ll] & 0x0F));
            return __fsub_rn(__fmul_rn(d1, code), m1);   // the FMA-shaped expression, unfused
        }
        case kTypeQ6_K: {   // dequant.hpp:149-172: ql[128], qh[64], scales[16] int8, fp16 d LAST
            const uint8_t* b = data + (off / 256) * 210;
            const uint8_t* ql = b;                        // 128 bytes
            const uint8_t* qh = b + 128;                  // 64
            const int8_t* sc = (const int8_t*)(b + 192);  // 16
            const float d = dev_fp16_to_fp32(dev_read_u16(b + 208));
            const int64_t j = off % 256;
            const int nhalf = (int)(j / 128), w = (int)(j % 128);
            const int l = w % 32, slot = w / 32;   // the two 128-halves; the 4 positions in a 32-group
            const int is = l / 16;
            const uint8_t qb = ql[nhalf * 64 + l + 32 * (slot & 1)];
            const int nib = (slot >> 1) ? (qb >> 4) : (qb & 0x0F);   // slots 2,3 take the HIGH nibble
            const int qv = nib | (((qh[nhalf * 32 + l] >> (2 * slot)) & 3) << 4);
            const int q = qv - 32;
            // (d * sc) * q, left-associative like the host (dequant.hpp:162-165)
            return __fmul_rn(__fmul_rn(d, (float)sc[nhalf * 8 + is + 2 * slot]), (float)q);
        }
        default:
            return 0.0f;   // an unsupported type: the caller validates (the layout table does)
    }
}

/// TWO kernels per call, because ONE block cannot stream the router's weights fast: the old
/// <<<n_rows, 256>>> shape (one block per row, one thread per expert) measured 190 us per launch
/// on the RX 9070 - 23% of decode on a single CU whose only work was the matvec's loads.
/// k_router_logits splits a row's experts over CHUNKS = ceil(n_expert / 16) blocks (8 CUs for
/// this model's 128): each block recomputes the rms prologue into its OWN shared (the code is
/// deterministic, so every chunk of a row sees the same r bit-for-bit) and its 16 threads run
/// the oracle's f32 SEQUENTIAL logit chain - bit-exact against the host (host_reference.hpp:
/// 502-505, the *_rn intrinsics; the section header above explains why not double) - with a
/// 32-deep prefetch batch so the streaming column reads keep 32 loads in flight instead of
/// eating one memory latency per element.  The logits land in a device scratch; k_router_topk
/// then runs the old phases 3+4 VERBATIM (phase 3: softmax over ALL experts, the oracle's exact
/// shape :85-95: f32 max, expf(x - max), the sum in DOUBLE, inv = 1 / (float)sum, probs *= inv.
/// Phase 4: top-k DESC, ties by SMALLER INDEX FIRST, kept weights renormalised with the sum
/// clamped to >= 2^-14 (softmax_top8, :128-149) - ONE WARP: lane l holds experts l, l+32,
/// l+64, l+96 in registers and each of the kk = min(k, n_expert) passes takes the lane-local
/// best (strict > keeps the smallest index within the lane), then the 5-step (prob, index)
/// tree with larger-prob-wins, ties-by-smaller-index - the same total order the old sequential
/// thread-0 scan produced (which cost 60.9 us per launch on one thread); a taken expert is
/// masked to -1, then the double sum, the clamp, the divide - the oracle's :139-148 line by
/// line).
///
/// The prologue (phase 1, in every block): r = unweighted rms_norm(x) * (1 / sqrt(n_embd)) *
/// inp_scale[i] - the THREE separate f32 steps of gemma4.cpp:317-320 / host_reference.hpp:
/// 496-500, in that order (the rms result into shared, then the two in-place multiplies; fusing
/// them would change the rounding).  The rms itself is the k_rms_norm pattern (f32 squares in
/// double, the warp tree).  The weights are [n_embd][n_expert] (TRANSPOSED at load, the engine's
/// f32_router_t): one thread's column read walks the 512 B rows, and the block's 16 threads
/// share each 64 B line - one coalesced line per step.
__global__ void __launch_bounds__(256) k_router_logits(const float* __restrict__ x,
                                                        const float* __restrict__ inp_w,
                                                        const float* __restrict__ inp_scale,
                                                        int n_embd, int n_expert, float eps,
                                                        int chunks, float* __restrict__ logits) {
    extern __shared__ float smem[];   // r[n_embd]
    __shared__ double warp_part[8];
    __shared__ float scale_sh;
    float* r = smem;
    const int tid = threadIdx.x;
    const int row = blockIdx.x / chunks;
    const int chunk = blockIdx.x % chunks;
    const float* xr = x + (size_t) row * (size_t) n_embd;
    const float inv_sqrt = 1.0f / sqrtf((float) n_embd);   // gemma4.cpp:318, f32 like the oracle :493
    // phase 1: the unweighted rms norm into shared (the old k_router's phase 1, verbatim)
    double acc = 0.0;
    for (int i = tid; i < n_embd; i += 256) {
        const float v = xr[i];
        acc += (double) (v * v);
    }
    acc = wsum_d(acc);
    if ((tid & 31) == 0) warp_part[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        double s = 0.0;
        for (int i = 0; i < 8; ++i) s += warp_part[i];
        const float mean = (float) (s / (double) n_embd);
        scale_sh = 1.0f / sqrtf(mean + eps);
    }
    __syncthreads();
    const float scale = scale_sh;
    for (int i = tid; i < n_embd; i += 256) {
        float v = xr[i] * scale;                    // the unweighted rms result (:496)
        v = v * inv_sqrt;                           // gemma4.cpp:318, a separate step (:498)
        if (inp_scale) v = v * inp_scale[i];        // gemma4.cpp:319, a separate step (:499)
        r[i] = v;
    }
    __syncthreads();   // the matvec below reads the WHOLE r: every writer must be through
    // phase 2: this chunk's 16 experts - one thread per expert, the oracle's f32 SEQUENTIAL
    // chain (bit-exact: same values, same order, the *_rn intrinsics).  The 32-deep batch keeps
    // 32 column loads in flight: the weights stream (each line read once per block), so without
    // it every batch would eat a full memory latency.  (Measured on the RX 9070: 32-deep is the
    // faster end - the wider batch costs more registers, but the decode loop runs ~0.4 ms/token
    // quicker than 16-deep; per-launch averages between profile runs swing by 2x with clocks.)
    if (tid < 16) {
        const int e = chunk * 16 + tid;
        if (e < n_expert) {
            const float* wp = inp_w + (size_t) e;
            const int64_t step = (int64_t) n_expert;
            float a = 0.0f;
            int i = 0;
            for (; i + 32 <= n_embd; i += 32) {
                const float* wb = wp + (int64_t) i * step;   // this batch's first row
                float w[32];
#pragma unroll
                for (int j = 0; j < 32; ++j) w[j] = wb[(int64_t) j * step];
#pragma unroll
                for (int j = 0; j < 32; ++j) a = __fadd_rn(a, __fmul_rn(w[j], r[i + j]));
            }
            for (; i < n_embd; ++i)
                a = __fadd_rn(a, __fmul_rn(wp[(int64_t) i * step], r[i]));
            logits[(size_t) row * (size_t) n_expert + (size_t) e] = a;
        }
    }
}

/// The old k_router's phases 3+4 over the logits k_router_logits left in scratch: one block per
/// row (grid-stride), 256 threads.
__global__ void __launch_bounds__(256) k_router_topk(const float* __restrict__ logits,
                                                      int n_expert, int k, int n_rows,
                                                      int32_t* __restrict__ ids,
                                                      float* __restrict__ weights) {
    extern __shared__ float probs[];   // probs[n_expert] (logits, then probs)
    __shared__ double warp_part[8];
    __shared__ float warp_max[8];
    __shared__ float max_sh, sum_sh;
    const int tid = threadIdx.x;
    for (int row = blockIdx.x; row < n_rows; row += gridDim.x) {
        for (int i = tid; i < n_expert; i += 256)
            probs[i] = logits[(size_t) row * (size_t) n_expert + (size_t) i];
        __syncthreads();
        // phase 3: softmax over ALL experts (the old k_router's phase 3, verbatim)
        float m = -INFINITY;
        for (int i = tid; i < n_expert; i += 256) m = fmaxf(m, probs[i]);
        m = wmax_f(m);
        if ((tid & 31) == 0) warp_max[tid >> 5] = m;
        __syncthreads();
        if (tid == 0) {
            float mm = warp_max[0];
            for (int i = 1; i < 8; ++i) mm = fmaxf(mm, warp_max[i]);
            max_sh = mm;
        }
        __syncthreads();
        const float maxv = max_sh;
        double l = 0.0;
        for (int i = tid; i < n_expert; i += 256) {
            probs[i] = expf(probs[i] - maxv);           // :90 (std::exp(float) -> expf)
            l += (double) probs[i];                     // :91, the sum in double
        }
        l = wsum_d(l);
        if ((tid & 31) == 0) warp_part[tid >> 5] = l;
        __syncthreads();
        if (tid == 0) {
            double s = 0.0;
            for (int i = 0; i < 8; ++i) s += warp_part[i];
            sum_sh = (float) s;
        }
        __syncthreads();
        const float inv = 1.0f / sum_sh;                // :93
        for (int i = tid; i < n_expert; i += 256) probs[i] = probs[i] * inv;   // :94
        __syncthreads();
        // phase 4: top-k + renorm - ONE WARP (the old thread-0 scan measured 60.9 us per launch
        // on the RX 9070: kk * n_expert sequential shared reads on a single thread).  Lane l
        // holds experts l, l+32, l+64, l+96 in registers; each pass: the lane-local best (strict
        // > keeps the smallest index within the lane), then the 5-step (prob, index) tree with
        // "larger prob wins, ties by SMALLER index" - a total order, so the tree yields the same
        // (max prob, min index) the sequential scan did.  Selection semantics are unchanged
        // (softmax_top8 :128-149: ties by smaller index first, a taken expert masked to -1).
        if (tid < 32) {
            const int lane = tid;
            float v[4];
            int ei[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int e = lane + 32 * j;
                ei[j] = e;
                v[j] = (e < n_expert) ? probs[e] : -1.0f;   // slots past n_expert: never win
            }
            const int kk = k < n_expert ? k : n_expert;   // softmax_top8 :129: k > n_expert clamps
            for (int s = 0; s < kk; ++s) {
                int bj = 0;
#pragma unroll
                for (int j = 1; j < 4; ++j)
                    if (v[j] > v[bj]) bj = j;               // strict >: smallest index in lane
                float bp = v[bj];
                int be = ei[bj];
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {          // (prob desc, index asc) tree
                    const float op = __shfl_xor_sync(0xffffffffu, bp, o);
                    const int oe = __shfl_xor_sync(0xffffffffu, be, o);
                    if (op > bp || (op == bp && oe < be)) {
                        bp = op;
                        be = oe;
                    }
                }
                if (lane == 0) {
                    ids[(size_t) row * (size_t) k + s] = be;
                    weights[(size_t) row * (size_t) k + s] = bp;
                }
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    if (ei[j] == be) v[j] = -1.0f;           // taken
            }
            if (lane == 0) {
                double sum = 0.0;
                for (int s = 0; s < kk; ++s)
                    sum += (double) weights[(size_t) row * (size_t) k + s];   // :139-144, double
                if (sum < 6.103515625e-5) sum = 6.103515625e-5;            // :146 (2^-14)
                const float winv = 1.0f / (float) sum;                      // :147
                for (int s = 0; s < kk; ++s) {
                    float* w = weights + (size_t) row * (size_t) k + s;
                    *w = *w * winv;                                        // :148
                }
            }
        }
        __syncthreads();
    }
}

/// The router's logits scratch (n_rows * n_expert f32): k_router_logits writes, k_router_topk
/// reads, same stream - the two-kernel split's only state.  Grown on demand like ffn_scratch.
inline float* router_scratch(size_t need) {
    static float* buf = nullptr;
    static size_t cap = 0;
    if (cap >= need) return buf;
    float* nb = nullptr;
    const size_t ncap = need < 4096 ? 4096 : need * 2;   // decode's n_expert floats get the floor
    if (cudaMalloc(&nb, ncap * sizeof(float)) != cudaSuccess) {
        std::fprintf(stderr, "gemma4k: router scratch allocation failed (%zu floats)\n", need);
        std::exit(1);
    }
    if (buf) (void) cudaFree(buf);   // the new buffer is already live; a free failure is not fatal
    buf = nb;
    cap = ncap;
    return buf;
}

/// n_rows rows (prefill): x [n_rows][n_embd] token-major, ids / weights [n_rows][k].  Only kk =
/// min(k, n_expert) entries per row are written (the oracle's clamp - the caller's arrays are
/// [n_rows][k] wide either way).  k and eps are parameters (the spec's sketch omitted them; the
/// k > n_expert edge and the geometry's rms_eps need them).  TWO launches (the logits chunks,
/// then the softmax/top-k) - same stream, so the order is guaranteed.
inline void router_gemma4_multi(const float* x, const float* inp_w, const float* inp_scale,
                                int n_embd, int n_expert, int k, float eps, int32_t* ids,
                                float* weights, int n_rows, void* stream) {
    if (!x || !inp_w || !ids || !weights || n_rows <= 0 || n_embd <= 0 || n_expert <= 0) return;
    const int chunks = (n_expert + 15) / 16;   // 16 experts per block (one thread each)
    float* lg = router_scratch((size_t) n_rows * (size_t) n_expert);
    k_router_logits<<<(unsigned) ((size_t) n_rows * (size_t) chunks), 256,
                      (size_t) n_embd * (int) sizeof(float), (cudaStream_t) stream>>>(
        x, inp_w, inp_scale, n_embd, n_expert, eps, chunks, lg);
    const int blocks = n_rows < 65535 ? n_rows : 65535;
    k_router_topk<<<(unsigned) blocks, 256, (size_t) n_expert * (int) sizeof(float),
                    (cudaStream_t) stream>>>(lg, n_expert, k, n_rows, ids, weights);
}

/// One row (the decode token): x [n_embd], ids / weights [k].  The multi-row form above is the
/// same kernel at n_rows = 1; both exist so the caller picks by shape (the spec's decode
/// signature + its "multi-row variant for prefill if cheap").
inline void router_gemma4(const float* x, const float* inp_w, const float* inp_scale, int n_embd,
                          int n_expert, int k, float eps, int32_t* ids, float* weights,
                          void* stream) {
    router_gemma4_multi(x, inp_w, inp_scale, n_embd, n_expert, k, eps, ids, weights, 1, stream);
}

/// Type-specialised fused-dequant dot, lane-stride-32 partition (warp_dot_dequant's inner loop).
/// THE SWITCH IS OUTSIDE THE ELEMENT LOOP: each quant type gets its own tight loop the compiler can
/// unroll and pipeline, and the per-superblock invariants are hoisted (Q4_K/Q6_K: d, dmin + the
/// 12 scale bytes once per 256 elements; Q8_0/Q5_0: d once per 32).  The old per-element
/// dev_dequant_elem call serialized the row behind one switch + call + full memory-latency stall
/// per element: measured on the RX 9070 every dequant kernel sat at ~1-4% of ALU peak for want of
/// exactly this.  Bit-exactness: same nibble / scale / fp16 derivation as dev_dequant_elem, same
/// __fmul_rn / __fsub_rn shapes (no FMA fusion), same f32 products; the accumulation ORDER is the
/// lane-stride-32 partition + the caller's wsum_f tree - unchanged, inside the 1e-5 rel / 1e-6 abs
/// gate.  Rows that are not block-aligned, or types not listed here, fall through to the generic
/// per-element path (bit-identical to before).
__device__ __forceinline__ float warp_dot_typed(uint32_t type, const uint8_t* __restrict__ blob,
                                                 int64_t off, const float* __restrict__ hs, int n,
                                                 int lane) {
    float acc = 0.0f;
    if (type == kTypeQ4_K && (off & 255) == 0 && (n & 255) == 0) {
        // 256-element superblock (144 B: d u16, dmin u16, scales[12], qs[128]).  This lane's
        // element j = lane + 32*m sits in group g = m/2, half = m%2, so its scale index 2g+half
        // is just m - one dev_get_scale_min_k4 per unrolled iteration, the 12 scale bytes CSE.
        const int64_t base = off >> 8;
        for (int sb = 0; sb < n >> 8; ++sb) {
            const uint8_t* b = blob + (base + sb) * 144;
            const float d = dev_fp16_to_fp32(dev_read_u16(b));
            const float mn = dev_fp16_to_fp32(dev_read_u16(b + 2));
            const uint8_t* scales = b + 4;
            const uint8_t* q = b + 16;
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                uint8_t sc, mm;
                dev_get_scale_min_k4(m, scales, sc, mm);
                const float d1 = d * (float)sc, m1 = mn * (float)mm;
                const uint8_t qb = q[(m >> 1) * 32 + lane];
                const float code = (float)((m & 1) ? (qb >> 4) : (qb & 0x0F));
                acc += __fsub_rn(__fmul_rn(d1, code), m1) * hs[sb * 256 + lane + 32 * m];
            }
        }
    } else if (type == kTypeQ6_K && (off & 255) == 0 && (n & 255) == 0) {
        // 256-element superblock (210 B: ql[128], qh[64], scales[16] int8, d u16 LAST).  j =
        // lane + 32*m: nhalf = m/4, slot = m%4, the 32-group position is lane, is = lane/16.
        const int64_t base = off >> 8;
        for (int sb = 0; sb < n >> 8; ++sb) {
            const uint8_t* b = blob + (base + sb) * 210;
            const uint8_t* ql = b;
            const uint8_t* qh = b + 128;
            const int8_t* sc = (const int8_t*)(b + 192);
            const float d = dev_fp16_to_fp32(dev_read_u16(b + 208));
            const int is = lane >> 4;
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                const int nhalf = m >> 2;
                const uint8_t qb = ql[nhalf * 64 + lane + 32 * (m & 1)];
                const int nib = (m & 2) ? (qb >> 4) : (qb & 0x0F);
                const int qv = nib | (((qh[nhalf * 32 + lane] >> (2 * (m & 3))) & 3) << 4);
                const int q = qv - 32;
                acc += __fmul_rn(__fmul_rn(d, (float)sc[nhalf * 8 + is + 2 * (m & 3)]), (float)q) *
                       hs[sb * 256 + lane + 32 * m];
            }
        }
    } else if (type == kTypeQ8_0 && (off & 31) == 0 && (n & 31) == 0) {
        // 32-element block (34 B: d u16 + qs[32] int8).  j = lane + 32*m -> block m.
        const int64_t base = off >> 5;
        for (int m = 0; m < n >> 5; ++m) {
            const uint8_t* b = blob + (base + m) * 34;
            const float d = dev_fp16_to_fp32(dev_read_u16(b));
            const int8_t q = ((const int8_t*)(b + 2))[lane];
            acc += __fmul_rn((float)q, d) * hs[lane + 32 * m];
        }
    } else if (type == kTypeQ5_0 && (off & 31) == 0 && (n & 31) == 0) {
        // 32-element block (22 B: d u16, qh[4], qs[16]).  j = lane + 32*m -> block m; the 5th bit
        // of element j is bit j of qh (dev_dequant_elem's Q5_0 case, verbatim).
        const int64_t base = off >> 5;
        for (int m = 0; m < n >> 5; ++m) {
            const uint8_t* b = blob + (base + m) * 22;
            const float d = dev_fp16_to_fp32(dev_read_u16(b));
            const uint32_t h = (uint32_t) b[2] | ((uint32_t) b[3] << 8) | ((uint32_t) b[4] << 16) |
                               ((uint32_t) b[5] << 24);
            const uint8_t* qs = b + 6;
            const int x = (lane < 16)
                              ? (int) (qs[lane] & 0x0F) | (int) (((h >> lane) & 1u) << 4)
                              : (int) (qs[lane - 16] >> 4) | (int) (((h >> lane) & 1u) << 4);
            acc += __fmul_rn((float) (x - 16), d) * hs[lane + 32 * m];
        }
    } else {
        for (int i = lane; i < n; i += 32)
            acc += dev_dequant_elem(type, blob, off + i) * hs[i];
    }
    return acc;
}

/// Warp-per-row fused-dequant dot (task 024): ONE warp reduces ONE row against the shared hs row,
/// NO __syncthreads (a warp shuffle is synchronous - the per-dot-product barrier storm collapses).
/// The 32 lanes cover n with stride 32 (lane, lane + 32, ...); the dot itself is warp_dot_typed's
/// type-specialised loop; then the 5-step __shfl_xor tree (wsum_f) - every lane gets the sum back,
/// the caller (ffn_act_rows) has lane 0 store act[r].  f32 accumulation like the oracle's
/// expert_ffn dots (host_reference.hpp:163-170); a double accumulator is ~1/64 the FP32 rate on
/// RDNA4 and dominated it.  The reduction ORDER is the lane-stride-32 partition + 32-lane tree -
/// the oracle gate (1e-5 rel / 1e-6 abs) covers it.  All 32 lanes of a warp run the same row (the
/// row index depends only on the warp), so the full-mask __shfl_xor_sync is always converged.
__device__ float warp_dot_dequant(uint32_t type, const uint8_t* __restrict__ row, int64_t elem_off,
                                   const float* __restrict__ hs, int n, int lane) {
    return wsum_f(warp_dot_typed(type, row, elem_off, hs, n, lane));
}

// --------------------------------------------------------------------------------------------
// task 024: the FFN kernels are MULTI-BLOCK, and the arithmetic lives in the shared device bodies
// (ffn_act_rows for the act rows; the same warp-per-output down loop in all three down kernels)
// that BOTH kernel families call, so the expert pair and the dense FFN cannot drift.  Measured on the RX 9070 (gfx1201, ~56 CUs): the old <<<1,256>>> launch put
// the whole expert FFN (8 experts x 30 layers x 3*704*2816 ~= 1.4 billion dequantised elements per
// token) - and the dense FFN (535 million) - on ONE compute unit while the GPU sat at 6.3%
// utilization.  Killing the per-dot-product barrier storm FIRST (warp-per-row, above) changed
// NOTHING (0.3 -> 0.3 tok/s): the unit was ALU-saturated, not barrier-stalled, so the only lever
// left is more BLOCKS.  The split keeps every oracle-pinned bit: the geglu act rows are the
// shared body ffn_act_rows and the three down kernels run the same warp-per-output loop (f32
// products, f32 accumulation, f32 cast), the per-expert contribution t_s = (oe_s * sc_s) * w_s
// keeps the *_rn
// epilogue (:527), and the fold over experts is a left-to-right f32 chain in ROUTING ORDER -
// bit-identical to the oracle's sequential accumulation (host_reference.hpp:517-528: moe starts at
// 0 and takes k plain f32 += of the independent t_s; fadd(0, t_0) == t_0, so folding from 0 in
// order is the same chain).  No atomics anywhere: K1 writes private act-row slices, K2 writes
// private per-expert contributions, K3 folds - three stream-ordered launches per layer, no
// cross-block sync.
// --------------------------------------------------------------------------------------------

/// The geglu act rows (shared body 1): the gate / up blob rows dotted against the shared hs row,
/// act[r] = gelu(g_r . h) * (u_r . h) (host_reference.hpp:160-166).  WARP-PER-ROW and INTERLEAVED:
/// this block's chunk c owns rows c, c + stride, c + 2*stride, ... (stride = the blocks per
/// expert), and its 8 warps split the chunk warp-stride-8 within it - every chunk gets the same
/// row count (+-1), so no tail block idles a compute unit (the contiguous split at 4 blocks/CU
/// left one 2-row chunk of 26).  The 32 lanes cover n_embd with stride 32; warp_dot_dequant
/// reduces with __shfl_xor - NO __syncthreads per dot.  The expert kernels pass the FUSED
/// gate_up blob (the up rows sit at n_ff + r, hence u_base = n_ff * n_embd); the dense kernel
/// passes its two separate blobs (u_base = 0).  The reduction ORDER is the lane-stride-32
/// partition + the 32-lane tree (warp_dot_typed + wsum_f) - the oracle gate (1e-5 rel / 1e-6 abs)
/// covers that; the pinned semantics (the f32 products v * hs[i], the f32 accumulation,
/// gelu_tanh_dev) are preserved exactly.
__device__ __forceinline__ void ffn_act_rows(uint32_t g_type, const uint8_t* __restrict__ gblob,
                                             int64_t g_base, uint32_t u_type,
                                             const uint8_t* __restrict__ ublob, int64_t u_base,
                                             const float* __restrict__ hs, float* __restrict__ act,
                                             int c, int stride, int n_ff, int n_embd, int warp,
                                             int lane) {
    for (int r = c + warp * stride; r < n_ff; r += 8 * stride) {
        const float g = warp_dot_dequant(g_type, gblob, g_base + (int64_t)r * (int64_t)n_embd, hs,
                                         n_embd, lane);
        const float u = warp_dot_dequant(u_type, ublob, u_base + (int64_t)r * (int64_t)n_embd, hs,
                                         n_embd, lane);
        if (lane == 0) act[r] = gelu_tanh_dev(g) * u;   // geglu = gelu(gate) * up (:165)
    }
}

/// The FFN scratch (task 024): the act rows (k * n_ff for the expert pair, n_ff for the dense) and
/// the per-expert contributions (k * n_embd) in ONE device buffer, allocated on first use and
/// grown on demand - the launchers run once per layer per token, so the allocation amortises to
/// nothing.  A failure here is unrecoverable (the engine's CK() exits on any CUDA error too).
inline float* ffn_scratch(size_t need) {
    static float* buf = nullptr;
    static size_t cap = 0;
    if (cap >= need) return buf;
    float* nb = nullptr;
    // the 65536-float floor covers the engine's whole working set (k * (n_embd + n_ff) = 8 *
    // 3520) from the FIRST call, so the expert and dense launchers never realloc each other's
    // buffer whatever order they run in; only a genuinely larger model grows past it.
    const size_t ncap = need < 65536 ? 65536 : need * 2;
    if (cudaMalloc(&nb, ncap * sizeof(float)) != cudaSuccess) {
        std::fprintf(stderr, "gemma4k: FFN scratch allocation failed (%zu floats)\n", need);
        std::exit(1);
    }
    if (buf) (void)cudaFree(buf);   // the new buffer is already live; a free failure is not fatal
    buf = nb;
    cap = ncap;
    return buf;
}

/// Blocks per expert (task 024): the k experts share the card's compute units.  FOUR blocks per CU
/// (b = 4*SMs/k, 32 warps resident - the card's wave occupancy): the dequant loop streams the
/// expert weights from HBM and 8 warps on one block cannot hide that latency.  Measured on the
/// RX 9070: 1 block/CU -> 6.6 tok/s, 2 -> 8.8, 4 -> 9.9, 6 -> 9.7 (saturated).  (The old
/// <<<1,256>>> put ONE block on ONE CU and left the rest idle - 0.3 tok/s.)
inline int ffn_blocks_per_expert(int k) {
    static int sms = 0;
    if (sms == 0) {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) dev = 0;
        int v = 0;
        (void)cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev);   // failure -> v = 0 -> sms = 1
        sms = v > 0 ? v : 1;
    }
    const int b = (4 * sms) / (k > 0 ? k : 1);
    return b < 1 ? 1 : b;
}

/// K1 (id-indexed, the cache-off path + the oracle test): the act rows of ALL k routed experts in
/// one launch - block (s, c) computes the INTERLEAVED row set {c, c + b, c + 2b, ...} of expert
/// ids[s]'s FUSED gate_up blob into its private act_buf[s*n_ff ...] slice.  Grid = k*b.
__global__ void __launch_bounds__(256) k_expert_act_ids(const float* __restrict__ h2,
                                                        const uint8_t* __restrict__ gate_up,
                                                        uint32_t gu_type,
                                                        const int32_t* __restrict__ ids,
                                                        int n_embd, int n_ff, int b,
                                                        float* __restrict__ act_buf) {
    extern __shared__ float smem[];   // hs[n_embd]
    float* hs = smem;
    const int tid = threadIdx.x;
    for (int i = tid; i < n_embd; i += 256) hs[i] = h2[i];
    __syncthreads();
    const int s = blockIdx.x / b;             // the expert slot (routing order)
    const int64_t gu_slab = quant_blob_bytes(gu_type, (int64_t)2 * (int64_t)n_ff * (int64_t)n_embd);
    const uint8_t* gu = gate_up + (size_t)ids[s] * (size_t)gu_slab;
    ffn_act_rows(gu_type, gu, 0, gu_type, gu, (int64_t)n_ff * (int64_t)n_embd, hs,
                 act_buf + (size_t)s * (size_t)n_ff, blockIdx.x - s * b, b, n_ff, n_embd, tid >> 5,
                 tid & 31);
}

/// K1 (pointer-indexed, the engine's expert-tier path): identical to k_expert_act_ids except the
/// blobs come from the per-expert DEVICE POINTER table (gu_ptrs[s]) instead of id * slab offsets.
__global__ void __launch_bounds__(256) k_expert_act_ptrs(const float* __restrict__ h2,
                                                         const uint8_t* const* __restrict__ gu_ptrs,
                                                         uint32_t gu_type, int n_embd, int n_ff,
                                                         int b, int k,
                                                         float* __restrict__ act_buf) {
    extern __shared__ float smem[];   // hs[n_embd]
    float* hs = smem;
    const int tid = threadIdx.x;
    // PAIR-INDEXED (task 025): s2 = (token, routing slot), [0, n_tokens*k); the grid is
    // n_tokens*k*b blocks.  At n_tokens = 1 this is the decode shape exactly (token 0, s2 = s).
    const int s2 = blockIdx.x / b;
    for (int i = tid; i < n_embd; i += 256) hs[i] = h2[(size_t)(s2 / k) * (size_t)n_embd + i];
    __syncthreads();
    ffn_act_rows(gu_type, gu_ptrs[s2], 0, gu_type, gu_ptrs[s2], (int64_t)n_ff * (int64_t)n_embd, hs,
                 act_buf + (size_t)s2 * (size_t)n_ff, blockIdx.x - s2 * b, b, n_ff, n_embd, tid >> 5,
                 tid & 31);
}

/// K2 (id-indexed): the down projection of every routed expert, one block per (expert, output
/// chunk).  The block loads ITS expert's act rows into shared, computes the INTERLEAVED outputs
/// {o : o % b == c} - thread tid takes o = tid * b + c, then + 256b, a residue-class split that
/// covers every output EXACTLY once and balances the blocks to +-1 - as t_s[o] = (oe * sc) * w with
/// the *_rn epilogue (:527), and writes them to its PRIVATE slice part[s*n_embd ...] - no other
/// block touches them, no atomics.
__global__ void __launch_bounds__(256) k_expert_down_ids(const uint8_t* __restrict__ down,
                                                         uint32_t dn_type,
                                                         const float* __restrict__ down_scales,
                                                         const int32_t* __restrict__ ids,
                                                         const float* __restrict__ weights,
                                                         const float* __restrict__ act_buf,
                                                         int n_embd, int n_ff, int b,
                                                         float* __restrict__ part) {
    extern __shared__ float act[];   // this expert's act[n_ff]
    const int tid = threadIdx.x;
    const int s = blockIdx.x / b;
    for (int r = tid; r < n_ff; r += 256) act[r] = act_buf[(size_t)s * (size_t)n_ff + r];
    __syncthreads();
    const int c = blockIdx.x - s * b;
    const int e = ids[s];
    const float sc = down_scales ? down_scales[e] : 1.0f;   // :525
    const int64_t dn_slab = quant_blob_bytes(dn_type, (int64_t)n_embd * (int64_t)n_ff);
    const uint8_t* dn = down + (size_t)e * (size_t)dn_slab;
    float* out_s = part + (size_t)s * (size_t)n_embd;
    const float w = weights[s];
    // WARP-PER-OUTPUT (the qwen4 bf16_gemv_warp shape): the block's 8 warps take the n_embd rows in
    // warp-stride order and each row's n_ff dot is split across 32 lanes (r, r+32, ...), so the
    // quantised row reads COALESCED and the chain is n_ff/32 steps per lane.  The old one-thread-per-
    // row left ~60% of the block idle (o = tid*b+c runs out of rows at tid~100 of 256) and put n_ff
    // serial dequants on every live thread.  The warp tree (wsum_f) replaces the sequential acc - the
    // same reordering the act rows already make, inside the 1e-5 / 1e-6 gate.
    const int warp = tid >> 5, lane = tid & 31;
    for (int o = c * 8 + warp; o < n_embd; o += b * 8) {
        const int64_t off = (int64_t)o * (int64_t)n_ff;
        const float acc = wsum_f(warp_dot_typed(dn_type, dn, off, act, n_ff, lane));
        if (lane == 0) out_s[o] = __fmul_rn(__fmul_rn(acc, sc), w);   // t_s = (oe * sc) * w, :527
    }
}

/// K2 (pointer-indexed): identical to k_expert_down_ids except the blob comes from the per-expert
/// DEVICE POINTER table (dn_ptrs[s]).  ids stays for the down_scales lookup (as in the old
/// k_expert_ffn_gelu_ptrs).
__global__ void __launch_bounds__(256) k_expert_down_ptrs(const uint8_t* const* __restrict__ dn_ptrs,
                                                          uint32_t dn_type,
                                                          const float* __restrict__ down_scales,
                                                          const int32_t* __restrict__ ids,
                                                          const float* __restrict__ weights,
                                                          const float* __restrict__ act_buf,
                                                          int n_embd, int n_ff, int b,
                                                          float* __restrict__ part) {
    extern __shared__ float act[];   // this pair's act[n_ff]
    const int tid = threadIdx.x;
    // PAIR-INDEXED (task 025): s2 = (token, routing slot), [0, n_tokens*k); ids / weights are the
    // same-shaped arrays.  At n_tokens = 1 this is the decode shape exactly (s2 = s).
    const int s2 = blockIdx.x / b;
    for (int r = tid; r < n_ff; r += 256) act[r] = act_buf[(size_t)s2 * (size_t)n_ff + r];
    __syncthreads();
    const int c = blockIdx.x - s2 * b;
    const float sc = down_scales ? down_scales[ids[s2]] : 1.0f;   // :525 (ids: the scale lookup)
    const uint8_t* dn = dn_ptrs[s2];
    float* out_s = part + (size_t)s2 * (size_t)n_embd;
    const float w = weights[s2];
    // WARP-PER-OUTPUT (the qwen4 bf16_gemv_warp shape): the block's 8 warps take the n_embd rows in
    // warp-stride order and each row's n_ff dot is split across 32 lanes (r, r+32, ...), so the
    // quantised row reads COALESCED and the chain is n_ff/32 steps per lane.  The old one-thread-per-
    // row left ~60% of the block idle (o = tid*b+c runs out of rows at tid~100 of 256) and put n_ff
    // serial dequants on every live thread.  The warp tree (wsum_f) replaces the sequential acc - the
    // same reordering the act rows already make, inside the 1e-5 / 1e-6 gate.
    const int warp = tid >> 5, lane = tid & 31;
    for (int o = c * 8 + warp; o < n_embd; o += b * 8) {
        const int64_t off = (int64_t)o * (int64_t)n_ff;
        const float acc = wsum_f(warp_dot_typed(dn_type, dn, off, act, n_ff, lane));
        if (lane == 0) out_s[o] = __fmul_rn(__fmul_rn(acc, sc), w);   // t_s = (oe * sc) * w, :527
    }
}

/// K3: the deterministic expert fold - out[o] = the left-to-right f32 chain ((t_0 + t_1) + t_2) +
/// ... in ROUTING ORDER, starting from 0 - bit-identical to the oracle's sequential moe
/// accumulation (host_reference.hpp:517-528).  One thread per output; the k reads are stream-ordered
/// AFTER every K2 store (separate launches), so no sync is needed inside the kernel.
__global__ void __launch_bounds__(256) k_expert_fold(const float* __restrict__ part, int n_embd,
                                                     int k, int n_tokens, float* __restrict__ out) {
    // PAIR-INDEXED (task 025): out is [n_tokens][n_embd]; token t's chain runs over its k slots in
    // ROUTING ORDER, starting from 0 - bit-identical to the oracle's sequential moe accumulation
    // (host_reference.hpp:517-528) and to the decode fold at n_tokens = 1.
    const int64_t total = (int64_t)n_tokens * (int64_t)n_embd;
    for (int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x; i < total;
         i += (int64_t)gridDim.x * 256) {
        const int64_t token = i / (int64_t)n_embd;
        const int64_t o = i - token * (int64_t)n_embd;
        float acc = 0.0f;
        for (int s = 0; s < k; ++s)
            acc = __fadd_rn(acc, part[((size_t)token * (size_t)k + (size_t)s) * (size_t)n_embd + o]);
        out[i] = acc;   // :517-528, routing order
    }
}

/// The top-k weighted expert sum, decode (ONE token): out = sum_s (expert_ffn(h2, e_s) * sc_s) *
/// w_s, the oracle's order (:517-528).  The blobs are the task-012 per-expert slabs (the section
/// header's layout contract); gate_up / down are element-type-parametric (the section header's
/// supported set).  n_expert is carried for the contract (ids in [0, n_expert)); the kernels read
/// only ids / weights.  Task 024: THREE stream-ordered launches - K1 the act rows (k*b blocks),
/// K2 the per-expert contributions (k*b blocks), K3 the ordered fold - no atomics, no cross-block
/// sync; the launcher signature is unchanged, so the engine and the tests compile untouched.
inline void expert_ffn_gelu(const float* h2, const void* gate_up, uint32_t gu_type, const void* down,
                            uint32_t dn_type, const float* down_scales, const int32_t* ids,
                            const float* weights, int n_embd, int n_ff, int n_expert, int k,
                            float* out, void* stream) {
    if (!h2 || !gate_up || !down || !ids || !weights || !out || n_embd <= 0 || n_ff <= 0 ||
        n_expert <= 0 || k <= 0)
        return;
    float* scr = ffn_scratch((size_t)k * ((size_t)n_embd + (size_t)n_ff));
    float* act_buf = scr;                      // k * n_ff act rows
    float* part = scr + (size_t)k * (size_t)n_ff;   // k * n_embd per-expert contributions
    const int b = ffn_blocks_per_expert(k);
    k_expert_act_ids<<<k * b, 256, n_embd * (int)sizeof(float), (cudaStream_t)stream>>>(
        h2, (const uint8_t*)gate_up, gu_type, ids, n_embd, n_ff, b, act_buf);
    k_expert_down_ids<<<k * b, 256, n_ff * (int)sizeof(float), (cudaStream_t)stream>>>(
        (const uint8_t*)down, dn_type, down_scales, ids, weights, act_buf, n_embd, n_ff, b, part);
    k_expert_fold<<<(n_embd + 255) / 256, 256, 0, (cudaStream_t)stream>>>(part, n_embd, k, 1, out);
}

/// The routing-order fold on its own (k_expert_fold's launcher): the grouped path's scatter
/// fills the per-pair part buffer, this finishes the sum exactly as expert_ffn_gelu_ptrs' K3.
/// The CPU-expert decode path uses the pair without the fold: it launches expert_act_down_ptrs,
/// computes the miss slots' rows on the host meanwhile, H2Ds them into `part` at the miss slots'
/// positions, then calls this - the fold sees exactly the routing-order chain it would otherwise.
inline void expert_fold(const float* part, int n_embd, int k, int n_tokens, float* out,
                        void* stream) {
    if (!part || !out || n_tokens <= 0) return;
    const int64_t total = (int64_t) n_tokens * (int64_t) n_embd;
    const int64_t want = (total + 255) / 256;
    k_expert_fold<<<(unsigned) (want < 65535 ? want : 65535), 256, 0, (cudaStream_t) stream>>>(
        part, n_embd, k, n_tokens, out);
}

/// The expert-tier launch (k_expert_act_ptrs / k_expert_down_ptrs): gu_ptrs / dn_ptrs are DEVICE
/// arrays of k blob pointers (one per routed expert, in routing order); everything else is
/// expert_ffn_gelu's - the same three-launch split (task 024).
inline void expert_act_down_ptrs(const float* h2, const uint8_t* const* gu_ptrs, uint32_t gu_type,
                                 const uint8_t* const* dn_ptrs, uint32_t dn_type,
                                 const float* down_scales, const int32_t* ids,
                                 const float* weights, int n_embd, int n_ff, int k, int n_tokens,
                                 float* act_buf, float* part, void* stream) {
    if (!h2 || !gu_ptrs || !dn_ptrs || !ids || !weights || n_embd <= 0 || n_ff <= 0 ||
        k <= 0 || n_tokens <= 0)
        return;
    // PAIR-INDEXED (task 025): the launch covers n_tokens tokens x k routed slots.  gu_ptrs /
    // dn_ptrs / ids / weights are [n_tokens * k] arrays in (token, routing slot) order; act_buf is
    // [n_tokens * k][n_ff], part is [n_tokens * k][n_embd] - BOTH caller-owned (the Session sizes
    // them for the prefill batch; the decode path passes n_tokens = 1 and its first slice).  The
    // arithmetic is the decode pair's, unchanged - the parity test pins batch == single.
    const int b = ffn_blocks_per_expert(k);
    k_expert_act_ptrs<<<(unsigned)(n_tokens * k * b), 256, n_embd * (int)sizeof(float),
                        (cudaStream_t)stream>>>(h2, gu_ptrs, gu_type, n_embd, n_ff, b, k,
                                                act_buf);
    k_expert_down_ptrs<<<(unsigned)(n_tokens * k * b), 256, n_ff * (int)sizeof(float),
                         (cudaStream_t)stream>>>(dn_ptrs, dn_type, down_scales, ids, weights, act_buf,
                                                 n_embd, n_ff, b, part);
}

inline void expert_ffn_gelu_ptrs(const float* h2, const uint8_t* const* gu_ptrs, uint32_t gu_type,
                                 const uint8_t* const* dn_ptrs, uint32_t dn_type,
                                 const float* down_scales, const int32_t* ids,
                                 const float* weights, int n_embd, int n_ff, int k, int n_tokens,
                                 float* act_buf, float* part, float* out, void* stream) {
    if (!h2 || !gu_ptrs || !dn_ptrs || !ids || !weights || !out || n_embd <= 0 || n_ff <= 0 ||
        k <= 0 || n_tokens <= 0)
        return;
    expert_act_down_ptrs(h2, gu_ptrs, gu_type, dn_ptrs, dn_type, down_scales, ids, weights,
                         n_embd, n_ff, k, n_tokens, act_buf, part, stream);
    expert_fold(part, n_embd, k, n_tokens, out, stream);
}

// --------------------------------------------------------------------------------------------
// Step 2 (prefill rebuild): the grouped tensor-core expert path.  The per-pair kernels above
// dequantize each pair's expert weights on the fly - a chunk's n_tok*k pairs re-read the same
// blobs k times over.  The grouped path runs each DISTINCT expert's blob ONCE per chunk: its
// pairs' rows are gathered (rounded to FP16, the tensor-core input), multiplied by the fused
// gate_up blob and the down blob through strata::prefill::Gemm (tensor cores), and the scaled
// results scattered back into the per-pair part buffer the existing fold consumes.  The math is
// the pair path's - geglu (host_reference.hpp:160-166), t_s = (oe * sc) * w (:527), the
// routing-order fold (:517-528); the FP16 rounding of the two GEMM inputs is the documented
// deviation (the same class llama.cpp's batched path takes).  Off unless STRATA_GEMMA4_TC=1.
// --------------------------------------------------------------------------------------------

/// Gather: element i of the output is pair `rows[base + j]`'s token's h2 row (i = j*n_embd + t),
/// rounded to FP16.  total = nrows * n_embd.
__global__ void __launch_bounds__(256) k_expert_gather_f16(const float* __restrict__ h2,
                                                           const int32_t* __restrict__ rows,
                                                           int base, int k, int n_embd,
                                                           __half* __restrict__ out,
                                                           int64_t total) {
    for (int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x; i < total;
         i += (int64_t) gridDim.x * 256) {
        const int64_t j = i / (int64_t) n_embd;
        const int64_t t = i - j * (int64_t) n_embd;
        const int32_t p = rows[base + j];
        out[i] = __float2half(h2[((int64_t) p / (int64_t) k) * (int64_t) n_embd + t]);
    }
}

/// geglu on the GEMM's output rows: act[j*n_ff + r] = gelu(h[j*2n_ff + r]) * h[j*2n_ff + n_ff + r]
/// (:165, the fused gate_up blob's layout), rounded to FP16 - the down GEMM's input.
/// total = nrows * n_ff.
__global__ void __launch_bounds__(256) k_expert_geglu_f16(const float* __restrict__ h,
                                                          __half* __restrict__ act, int n_ff,
                                                          int64_t total) {
    for (int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x; i < total;
         i += (int64_t) gridDim.x * 256) {
        const int64_t j = i / (int64_t) n_ff;
        const int64_t r = i - j * (int64_t) n_ff;
        const int64_t b = j * 2 * (int64_t) n_ff;
        act[i] = __float2half(gelu_tanh_dev(h[b + r]) * h[b + n_ff + r]);
    }
}

/// The dense FFN's geglu on TWO separate GEMM outputs (gate and up are separate blobs there):
/// act[i] = fp16(gelu(g[i]) * u[i]) - the same :165 math, rounded to FP16 for the down GEMM.
__global__ void __launch_bounds__(256) k_dense_geglu_f16(const float* __restrict__ g,
                                                         const float* __restrict__ u,
                                                         __half* __restrict__ act, int64_t total) {
    for (int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x; i < total;
         i += (int64_t) gridDim.x * 256)
        act[i] = __float2half(gelu_tanh_dev(g[i]) * u[i]);
}

inline void dense_geglu_f16(const float* g, const float* u, void* act, int64_t total,
                            void* stream) {
    if (!g || !u || !act || total <= 0) return;
    const int64_t want = (total + 255) / 256;
    k_dense_geglu_f16<<<(unsigned) (want < 65535 ? want : 65535), 256, 0, (cudaStream_t) stream>>>(
        g, u, (__half*) act, total);
}

/// Scatter: part[rows[base + j]*n_embd + o] = (y[j*n_embd + o] * sc) * w - the pair path's K2
/// epilogue (t_s = (oe * sc) * w, :527) with sc = down_scales[ids[p]] (1 when null) and
/// w = weights[p], p the pair.  total = nrows * n_embd.
__global__ void __launch_bounds__(256) k_expert_scatter_scale(const float* __restrict__ y,
                                                              const int32_t* __restrict__ rows,
                                                              int base,
                                                              const float* __restrict__ down_scales,
                                                              const int32_t* __restrict__ ids,
                                                              const float* __restrict__ weights,
                                                              float* __restrict__ part,
                                                              int n_embd, int64_t total) {
    for (int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x; i < total;
         i += (int64_t) gridDim.x * 256) {
        const int64_t j = i / (int64_t) n_embd;
        const int64_t o = i - j * (int64_t) n_embd;
        const int32_t p = rows[base + j];
        const float sc = down_scales ? down_scales[ids[p]] : 1.0f;
        part[(int64_t) p * (int64_t) n_embd + o] = __fmul_rn(__fmul_rn(y[i], sc), weights[p]);
    }
}

inline void expert_gather_f16(const float* h2, const int32_t* rows, int base, int nrows, int k,
                              int n_embd, void* out, void* stream) {
    if (!h2 || !rows || !out || nrows <= 0) return;
    const int64_t total = (int64_t) nrows * (int64_t) n_embd;
    const int64_t want = (total + 255) / 256;
    k_expert_gather_f16<<<(unsigned) (want < 65535 ? want : 65535), 256, 0, (cudaStream_t) stream>>>(
        h2, rows, base, k, n_embd, (__half*) out, total);
}

inline void expert_geglu_f16(const float* h, void* act, int n_ff, int64_t total, void* stream) {
    if (!h || !act || n_ff <= 0 || total <= 0) return;
    const int64_t want = (total + 255) / 256;
    k_expert_geglu_f16<<<(unsigned) (want < 65535 ? want : 65535), 256, 0, (cudaStream_t) stream>>>(
        h, (__half*) act, n_ff, total);
}

inline void expert_scatter_scale(const float* y, const int32_t* rows, int base,
                                 const float* down_scales, const int32_t* ids,
                                 const float* weights, float* part, int n_embd, int nrows,
                                 void* stream) {
    if (!y || !rows || !part || nrows <= 0) return;
    const int64_t total = (int64_t) nrows * (int64_t) n_embd;
    const int64_t want = (total + 255) / 256;
    k_expert_scatter_scale<<<(unsigned) (want < 65535 ? want : 65535), 256, 0,
                             (cudaStream_t) stream>>>(y, rows, base, down_scales, ids, weights,
                                                      part, n_embd, total);
}

/// The shared-branch (dense) FFN, decode (ONE token), MULTI-BLOCK (task 024) - the same split as
/// the expert pair minus the expert fold: K1 writes the act rows (act_buf), K2 writes out directly
/// (block_forward:404-451 has ONE branch: out is WRITTEN, not accumulated, so there is no
/// sequential fold to preserve).  NO scales anywhere (the oracle's block_forward:404-451 has
/// none: ffn_gate / ffn_up / ffn_down plain, act = gelu(gate) * up elementwise (:436-442), then
/// down @ act (:443-450)).  gate / up are [n_ff][n_embd] row-major (the GGUF ffn_gate / ffn_up
/// [n_embd, n_ff] dim0-contiguous, layout.hpp:66-69), down [n_embd][n_ff] row-major (the GGUF
/// ffn_down [n_ff, n_embd] dim0-contiguous, :70-73).
__global__ void __launch_bounds__(256) k_dense_act(const float* __restrict__ h,
                                                   const uint8_t* __restrict__ gate, uint32_t g_type,
                                                   const uint8_t* __restrict__ up, uint32_t u_type,
                                                   int n_embd, int n_ff, int b,
                                                   float* __restrict__ act_buf) {
    extern __shared__ float smem[];   // hs[n_embd]
    float* hs = smem;
    const int tid = threadIdx.x;
    for (int i = tid; i < n_embd; i += 256) hs[i] = h[i];
    __syncthreads();
    ffn_act_rows(g_type, gate, 0, u_type, up, 0, hs, act_buf, blockIdx.x, b, n_ff, n_embd,
                 tid >> 5, tid & 31);
}

__global__ void __launch_bounds__(256) k_dense_down(const uint8_t* __restrict__ down,
                                                    uint32_t d_type,
                                                    const float* __restrict__ act_buf, int n_embd,
                                                    int n_ff, int b, float* __restrict__ out) {
    extern __shared__ float act[];   // act[n_ff]
    const int tid = threadIdx.x;
    for (int r = tid; r < n_ff; r += 256) act[r] = act_buf[r];
    __syncthreads();
    // WARP-PER-OUTPUT (the k_expert_down_ptrs shape): the block's 8 warps take the n_embd rows in
    // warp-stride order and each row's n_ff dot is split across 32 lanes (r, r+32, ...), so the
    // quantised row reads COALESCED and the chain is n_ff/32 steps per lane.  The old
    // o = tid*b + blockIdx.x left only ~n_embd/b of 256 threads live (b=224 -> ~13, 95% idle) and
    // put n_ff serial dequants on every live thread.  The dense branch has NO down scale (the
    // oracle writes out plainly, host_reference.hpp:443-450), so out[o] = acc.
    const int warp = tid >> 5, lane = tid & 31;
    for (int o = blockIdx.x * 8 + warp; o < n_embd; o += b * 8) {
        const int64_t off = (int64_t)o * (int64_t)n_ff;
        const float acc = wsum_f(warp_dot_typed(d_type, down, off, act, n_ff, lane));
        if (lane == 0) out[o] = acc;   // :443-450
    }
}

/// The dense (shared-branch) FFN, decode (ONE token): out = down @ (gelu(gate @ h) * (up @ h)),
/// no scales (the oracle's block_forward:404-451).  n_ff is parametric (2112 dense / 704 expert
/// in this file); the element types are per-tensor parameters.  Task 024: TWO stream-ordered
/// launches (act rows, then down) with INTERLEAVED row / output chunks - the old <<<1,256>>>
/// put this 535-million-dequant-per-token kernel on ONE compute unit.
inline void dense_ffn_gelu(const float* h, const void* gate, uint32_t g_type, const void* up,
                           uint32_t u_type, const void* down, uint32_t d_type, int n_embd, int n_ff,
                           float* out, void* stream) {
    if (!h || !gate || !up || !down || !out || n_embd <= 0 || n_ff <= 0) return;
    float* act_buf = ffn_scratch((size_t)n_ff);
    const int b = ffn_blocks_per_expert(1);
    k_dense_act<<<b, 256, n_embd * (int)sizeof(float), (cudaStream_t)stream>>>(
        h, (const uint8_t*)gate, g_type, (const uint8_t*)up, u_type, n_embd, n_ff, b, act_buf);
    k_dense_down<<<b, 256, n_ff * (int)sizeof(float), (cudaStream_t)stream>>>(
        (const uint8_t*)down, d_type, act_buf, n_embd, n_ff, b, out);
}

// --------------------------------------------------------------------------------------------
// Batched prefill (task 025): the prompt runs in chunks of tokens through the SAME per-layer math
// as the decode path, and these are the batch-shaped kernels the chunk needs.  The contract that
// keeps this safe: every kernel here computes each output element with warp_dot_typed's EXACT
// shape - the lane-stride-32 partition, the per-lane sequential accumulation over (superblock, m),
// the wsum_f tree at the end, the same *_rn dequant expressions - so a batched output is
// BIT-IDENTICAL to the decode kernel's for the same row (tests/gemma4/batch_test.cpp pins it, and
// the engine's greedy tokens are then the per-position path's tokens by construction).  What the
// batching buys is the DEQUANT amortisation: one weight row's chunk is dequantised into shared
// once per BT-token tile instead of once per token, the dequant being the matvec / dense-FFN
// bottleneck (the profile: ~460 G elem/s, the ALU wall for on-the-fly Q4_K).
// --------------------------------------------------------------------------------------------

/// y[t][o] = sum_i dequant(W[o][i]) * x[t][i] for a TILE of tokens - WARP-PER-ROW over the o's,
/// shared-staged x tile, shared-staged dequantised W chunk.  BT = 32 tokens per b-tile (one
/// accumulator per lane, the dequant amortisation), KT = 256 elements per chunk (the Q4_K / Q6_K
/// superblock; a partial last chunk falls to the generic per-element dequant - same values).  Grid:
/// (n_out + 7) / 8 blocks, 256 threads, 40 KiB shared (opt-in).
__global__ void __launch_bounds__(256) k_matmul_dequant(const float* __restrict__ x,
                                                        const uint8_t* __restrict__ w, uint32_t type,
                                                        float* __restrict__ y, int n_tok, int n_out,
                                                        int n_in) {
    constexpr int BT = 32, KT = 256;
    extern __shared__ float smem[];   // x_sh[BT*KT], then w_sh[8*KT]
    float* x_sh = smem;
    float* w_sh = smem + BT * KT;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int o = blockIdx.x * 8 + warp;
    const int64_t row_bytes = quant_blob_bytes(type, n_in);
    const uint8_t* wrow = (o < n_out) ? w + (int64_t) o * row_bytes : nullptr;
    float acc[BT];
#pragma unroll
    for (int b = 0; b < BT; ++b) acc[b] = 0.0f;
    for (int bt0 = 0; bt0 < n_tok; bt0 += BT) {
        const int nb = (n_tok - bt0) < BT ? (n_tok - bt0) : BT;
        for (int c0 = 0; c0 < n_in; c0 += KT) {
            const int ce = (n_in - c0) < KT ? (n_in - c0) : KT;   // this chunk's element count
            // the x tile: nb rows x ce elements, coalesced (every thread of the block, all warps)
            for (int r = 0; r < nb; ++r)
                for (int i = threadIdx.x; i < ce; i += 256)
                    x_sh[r * KT + i] = x[(int64_t)(bt0 + r) * (int64_t)n_in + c0 + i];
            __syncthreads();
            // the warp's row chunk into ITS shared row: lane takes elements lane + 32*m (m = 0..7),
            // warp_dot_typed's partition, with warp_dot_typed's per-type dequant expressions - the
            // values are bit-identical to what the decode kernels dequantise on the fly.
            float* wr = w_sh + warp * KT;
            if (o < n_out && ce == KT) {
                if (type == kTypeQ4_K) {
                    const uint8_t* bl = wrow + (int64_t)(c0 >> 8) * 144;
                    const float d = dev_fp16_to_fp32(dev_read_u16(bl));
                    const float mn = dev_fp16_to_fp32(dev_read_u16(bl + 2));
                    const uint8_t* scales = bl + 4;
                    const uint8_t* q = bl + 16;
#pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        uint8_t sc, mm;
                        dev_get_scale_min_k4(m, scales, sc, mm);
                        const float d1 = d * (float)sc, m1 = mn * (float)mm;
                        const uint8_t qb = q[(m >> 1) * 32 + lane];
                        const float code = (float)((m & 1) ? (qb >> 4) : (qb & 0x0F));
                        wr[lane + 32 * m] = __fsub_rn(__fmul_rn(d1, code), m1);
                    }
                } else if (type == kTypeQ6_K) {
                    const uint8_t* bl = wrow + (int64_t)(c0 >> 8) * 210;
                    const uint8_t* ql = bl;
                    const uint8_t* qh = bl + 128;
                    const int8_t* sc8 = (const int8_t*)(bl + 192);
                    const float d = dev_fp16_to_fp32(dev_read_u16(bl + 208));
                    const int is = lane >> 4;
#pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        const int nhalf = m >> 2;
                        const uint8_t qb = ql[nhalf * 64 + lane + 32 * (m & 1)];
                        const int nib = (m & 2) ? (qb >> 4) : (qb & 0x0F);
                        const int qv = nib | (((qh[nhalf * 32 + lane] >> (2 * (m & 3))) & 3) << 4);
                        const int q = qv - 32;
                        wr[lane + 32 * m] =
                            __fmul_rn(__fmul_rn(d, (float)sc8[nhalf * 8 + is + 2 * (m & 3)]), (float)q);
                    }
                } else if (type == kTypeQ8_0) {
                    const uint8_t* base = wrow + (int64_t)(c0 >> 5) * 34;
#pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        const uint8_t* bl = base + (int64_t)m * 34;
                        const float d = dev_fp16_to_fp32(dev_read_u16(bl));
                        const int8_t q = ((const int8_t*)(bl + 2))[lane];
                        wr[lane + 32 * m] = __fmul_rn((float)q, d);
                    }
                } else if (type == kTypeQ5_0) {
                    const uint8_t* base = wrow + (int64_t)(c0 >> 5) * 22;
#pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        const uint8_t* bl = base + (int64_t)m * 22;
                        const float d = dev_fp16_to_fp32(dev_read_u16(bl));
                        const uint32_t h = (uint32_t) bl[2] | ((uint32_t) bl[3] << 8) |
                                           ((uint32_t) bl[4] << 16) | ((uint32_t) bl[5] << 24);
                        const uint8_t* qs = bl + 6;
                        const int xq = (lane < 16)
                                           ? (int)(qs[lane] & 0x0F) | (int)(((h >> lane) & 1u) << 4)
                                           : (int)(qs[lane - 16] >> 4) | (int)(((h >> lane) & 1u) << 4);
                        wr[lane + 32 * m] = __fmul_rn((float)(xq - 16), d);
                    }
                }
            }
            if (o < n_out && !(ce == KT && (type == kTypeQ4_K || type == kTypeQ6_K || type == kTypeQ8_0 ||
                                            type == kTypeQ5_0))) {
                // the generic per-element form (a partial chunk, or a type without a chunk fast
                // path): dev_dequant_elem, lane-stride-32 - warp_dot_typed's fallback, same order.
                for (int m = 0; lane + 32 * m < ce; ++m)
                    wr[lane + 32 * m] = dev_dequant_elem(type, wrow, (int64_t)c0 + lane + 32 * m);
            }
            __syncthreads();
            if (o < n_out) {
                for (int b = 0; b < nb; ++b) {
                    const float* xs = x_sh + b * KT;
                    for (int m = 0; lane + 32 * m < ce; ++m)
                        acc[b] += wr[lane + 32 * m] * xs[lane + 32 * m];
                }
            }
            __syncthreads();   // before the next chunk overwrites x_sh / w_sh
        }
        if (o < n_out)
            for (int b = 0; b < nb; ++b) {
                const float v = wsum_f(acc[b]);
                if (lane == 0) y[(int64_t)(bt0 + b) * (int64_t)n_out + o] = v;
            }
#pragma unroll
        for (int b = 0; b < BT; ++b) acc[b] = 0.0f;
    }
}

inline void matmul_dequant(const float* x, const void* w, uint32_t type, float* y, int n_tok,
                           int n_out, int n_in, void* stream) {
    if (!x || !w || !y || n_tok <= 0 || n_out <= 0 || n_in <= 0) return;
    constexpr int smem = (32 * 256 + 8 * 256) * (int)sizeof(float);   // 40 KiB, opt-in
    static bool attr_done = false;
    if (!attr_done) {
        (void)cudaFuncSetAttribute(k_matmul_dequant,
                                   cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        attr_done = true;
    }
    const int blocks = (n_out + 7) / 8;
    k_matmul_dequant<<<(unsigned)blocks, 256, smem, (cudaStream_t)stream>>>(
        x, (const uint8_t*)w, type, y, n_tok, n_out, n_in);
}

/// Step 1 (prefill rebuild): the FP32 activation -> FP16 image the tensor-core GEMM reads.  llama.cpp
/// rounds its batched-path activations to 16-bit for the same reason; the FP32 path keeps f32 acts.
/// Purely elementwise - it only has to land on the same stream as the GEMM that consumes it.
__global__ void k_f32_to_f16(const float* __restrict__ in, __half* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half(in[i]);
}

inline void f32_to_f16(const float* in, void* out, int64_t n, void* stream) {
    if (!in || !out || n <= 0) return;
    const int64_t want = (n + 255) / 256;
    k_f32_to_f16<<<(unsigned) (want < 65535 ? want : 65535), 256, 0, (cudaStream_t) stream>>>(
        in, (__half*) out, n);
}

/// act[i] = gelu(g[i]) * u[i] over n elements - ffn_act_rows' epilogue (gelu_tanh_dev(g) * u, the
/// geglu of :436-442), elementwise, so the batched dense FFN's act rows are the decode pair's.
__global__ void k_glu_mul(const float* __restrict__ g, const float* __restrict__ u,
                          float* __restrict__ act, int64_t n) {
    const int64_t stride = (int64_t)gridDim.x * (int64_t)blockDim.x;
    for (int64_t i = (int64_t)blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < n; i += stride)
        act[i] = gelu_tanh_dev(g[i]) * u[i];
}

inline void glu_mul(const float* g, const float* u, float* act, int64_t n, void* stream) {
    if (!g || !u || !act || n <= 0) return;
    const int64_t want = (n + 255) / 256;
    k_glu_mul<<<(unsigned)(want < 65535 ? want : 65535), 256, 0, (cudaStream_t)stream>>>(g, u, act, n);
}

/// The batched KV write (task 013's cache write for a chunk), every shape: one block per token.
/// The device copy takes the layer's ring (ring > 0: slot pos % ring, 0: linear - the SWA ring,
/// the streamed window, or the unstreamed full history); the host cold copy (--kv-resident) takes
/// the linear row pos.  bf16 format: the f32 row rounds to bf16 - the cache's storage.  int8
/// format: the row is quantised per kKvQ8Block values (scale = amax / 127, 0 -> 1; codes clamped
/// to [-127, 127]) and the codes + fp32 scales go to both copies - the same bytes the attention
/// kernels dequantise on their read, so a hot (device) and a cold (host) read agree bit for bit.
/// hybrid (k8v4): K as int8 above; each V row is rotated by the orthonormal FWHT of head_dim,
/// quantised to q4_0 per 32 values (g4_q4_group's rule) and the blocks go to both copies - the
/// attention dequantises them and un-rotates its output.  src stride: the Session's k / v buffers
/// are max_kv wide across layers, the cache's are width.
///
/// CONTRACT: the positions of ONE launch must not share a device slot - two blocks writing the
/// same slot run concurrently and their order is undefined.  The engine's launches never do: a
/// prefill chunk is at most the ring (the SWA ring carries the batch's rows_extra margin, the
/// streamed window is kKvResidentMin at least), a decode step writes one position.  A caller that
/// fills a ring with more positions than it has rows (a test, a dump) must chunk at the ring size
/// and sync between chunks - the last chunk's write to a shared slot is the one that settles.
__global__ void k_kv_write(const float* __restrict__ ks, const float* __restrict__ vs,
                           KvWriteView w, const int32_t* __restrict__ pos, int width, int src_stride,
                           int n_tok) {
    const int b = blockIdx.x;
    if (b >= n_tok) return;
    const int64_t p = pos[b];
    const int64_t dslot = w.ring > 0 ? p % (int64_t) w.ring : p;
    const int64_t hslot = w.host_ring > 0 ? p % (int64_t) w.host_ring : p;
    const float* ksrc = ks + (int64_t) b * (int64_t) src_stride;
    const float* vsrc = vs + (int64_t) b * (int64_t) src_stride;
    const int nblk = width >> 6;   // width a multiple of kKvQ8Block (the cache's open() guards it)
    if (w.kc && w.vq) {            // hybrid K8V4: K int8, V rotated then q4_0
        auto quant = [&](const float* src, int8_t* codes, float* scales, int64_t slot) {
            int8_t* dc = codes + slot * (int64_t) width;
            float* ds = scales + slot * (int64_t) nblk;
            for (int t = threadIdx.x; t < nblk; t += 256) {
                const int base = t << 6;
                float amax = 0.0f;
#pragma unroll
                for (int i = 0; i < 64; ++i) amax = fmaxf(amax, fabsf(src[base + i]));
                const float scale = amax > 0.0f ? amax / 127.0f : 1.0f;
                ds[t] = scale;
#pragma unroll
                for (int i = 0; i < 64; ++i) {
                    int c = (int) lrintf(src[base + i] / scale);
                    c = c > 127 ? 127 : (c < -127 ? -127 : c);
                    dc[base + i] = (int8_t) c;
                }
            }
        };
        quant(ksrc, w.kc, w.ks, dslot);
        if (w.hkc) quant(ksrc, w.hkc, w.hks, hslot);
        // V: one head at a time - rotate the row in shared (g4_fwht_shared), then one warp per
        // 32-value q4 block (the main engine's kv_append_q4_kernel shape).  head_dim <= 512
        // (open()'s guard), so the shared row fits.
        __shared__ float vsh[512];
        const int hd = w.head_dim;
        const int nkv = width / hd;
        const int nblkv = hd >> 5;            // q4 blocks per head row
        const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
        for (int h = 0; h < nkv; ++h) {
            for (int i = threadIdx.x; i < hd; i += 256) vsh[i] = vsrc[h * (int64_t) hd + i];
            g4_fwht_shared(vsh, hd, threadIdx.x);
            for (int blk = warp; blk < nblkv; blk += 8) {
                uint8_t byte;
                const uint16_t dbits = g4_q4_group(vsh[blk * 32 + lane], byte);
                kv_q4_block* dd = (kv_q4_block*) (w.vq + ((size_t) dslot * nkv + h) *
                                                      (size_t) (nblkv * kKvQ4BlockBytes)) + blk;
                if (lane == 0) dd->d = dbits;
                if (lane < 16) dd->qs[lane] = byte;
                if (w.hvq) {
                    kv_q4_block* dh = (kv_q4_block*) (w.hvq + ((size_t) hslot * nkv + h) *
                                                        (size_t) (nblkv * kKvQ4BlockBytes)) + blk;
                    if (lane == 0) dh->d = dbits;
                    if (lane < 16) dh->qs[lane] = byte;
                }
            }
            __syncthreads();   // the next head reuses vsh
        }
        return;
    }
    if (w.kc) {                    // int8: quantise per 64-value block, device copy + host cold copy
        auto quant = [&](const float* src, int8_t* codes, float* scales, int64_t slot) {
            int8_t* dc = codes + slot * (int64_t) width;
            float* ds = scales + slot * (int64_t) nblk;
            for (int t = threadIdx.x; t < nblk; t += 256) {
                const int base = t << 6;
                float amax = 0.0f;
#pragma unroll
                for (int i = 0; i < 64; ++i) amax = fmaxf(amax, fabsf(src[base + i]));
                const float scale = amax > 0.0f ? amax / 127.0f : 1.0f;
                ds[t] = scale;
#pragma unroll
                for (int i = 0; i < 64; ++i) {
                    int c = (int) lrintf(src[base + i] / scale);
                    c = c > 127 ? 127 : (c < -127 ? -127 : c);
                    dc[base + i] = (int8_t) c;
                }
            }
        };
        quant(ksrc, w.kc, w.ks, dslot);
        quant(vsrc, w.vc, w.vs, dslot);
        if (w.hkc) {
            quant(ksrc, w.hkc, w.hks, hslot);
            quant(vsrc, w.hvc, w.hvs, hslot);
        }
        return;
    }
    auto copy = [&](const float* src, uint16_t* dst, int64_t slot) {
        uint16_t* d = dst + slot * (int64_t) width;
        for (int i = threadIdx.x; i < width; i += 256) d[i] = g4_f2b(src[i]);
    };
    copy(ksrc, w.k16, dslot);
    copy(vsrc, w.v16, dslot);
    if (w.hk16) {
        copy(ksrc, w.hk16, hslot);
        copy(vsrc, w.hv16, hslot);
    }
}

inline void kv_write(const float* ks, const float* vs, const KvWriteView& w, const int32_t* pos,
                     int width, int src_stride, int n_tok, void* stream) {
    if (!ks || n_tok <= 0 || width <= 0) return;
    k_kv_write<<<(unsigned) n_tok, 256, 0, (cudaStream_t) stream>>>(ks, vs, w, pos, width,
                                                                    src_stride, n_tok);
}

/// The task-013 shape: bf16 rows into the device copy only.
inline void kv_write_batch(const float* ks, const float* vs, uint16_t* kc, uint16_t* vc,
                           const int32_t* pos, int width, int src_stride, int ring, int n_tok,
                           void* stream) {
    if (!kc || !vc) return;
    KvWriteView w;
    w.k16 = kc;
    w.v16 = vc;
    w.ring = ring;
    kv_write(ks, vs, w, pos, width, src_stride, n_tok, stream);
}

/// The batched dense (shared-branch) FFN: the decode pair's math at n_tok tokens - gate / up are
/// matmul_dequant (the same lane-stride-32 + wsum_f shape as ffn_act_rows' dots), the act rows the
/// elementwise geglu, the down projection a matmul_dequant.  Caller owns g_buf / u_buf / act_buf
/// ([n_tok * n_ff] each).  BIT-IDENTICAL to n_tok x dense_ffn_gelu (the parity test pins it).
inline void dense_ffn_gelu_batch(const float* h, const void* gate, uint32_t g_type, const void* up,
                                 uint32_t u_type, const void* down, uint32_t d_type, int n_embd,
                                 int n_ff, int n_tok, float* g_buf, float* u_buf, float* act_buf,
                                 float* out, void* stream) {
    if (!h || !gate || !up || !down || !out || n_embd <= 0 || n_ff <= 0 || n_tok <= 0) return;
    matmul_dequant(h, gate, g_type, g_buf, n_tok, n_ff, n_embd, stream);
    matmul_dequant(h, up, u_type, u_buf, n_tok, n_ff, n_embd, stream);
    glu_mul(g_buf, u_buf, act_buf, (int64_t)n_tok * (int64_t)n_ff, stream);
    matmul_dequant(act_buf, down, d_type, out, n_tok, n_embd, n_ff, stream);
}

}  // namespace gemma4k
