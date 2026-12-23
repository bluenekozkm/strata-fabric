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

#include <cuda_runtime.h>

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

/// Block-reduced dot of the shared q row against one K row: the f32 products (the oracle's
/// qr[d] * kr[d], host_reference.hpp:370) accumulated in double, warp tree + the 8 warp partials
/// (the k_rms_norm pattern), cast to f32 - the oracle's scores are f32.  Every thread gets the
/// score back; the two __syncthreads must be reached by ALL threads of the block (uniform control
/// flow - the caller guarantees it).
__device__ float block_dot(const float* qs, const float* kr, int head_dim, int tid,
                           double* warp_part, float* s_sh) {
    double acc = 0.0;
    for (int d = tid; d < head_dim; d += 256) acc += (double)(qs[d] * kr[d]);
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

__global__ void __launch_bounds__(256) k_attn_fwd(const float* __restrict__ q, const float* __restrict__ k,
                                                  const float* __restrict__ v, float* __restrict__ out,
                                                  const int32_t* __restrict__ pos, int n_q, int n_kv,
                                                  int n_head, int n_head_kv, int head_dim, int window,
                                                  int kv_start, int ring) {
    extern __shared__ float smem[];   // [head_dim] the q row, then [head_dim] the V accumulator
    __shared__ float s_sh;
    __shared__ double warp_part[8];
    float* qs = smem;
    float* accs = smem + head_dim;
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
        float m = -INFINITY;                     // pass 1: the max score (exact)
        for (int j = j_lo; j <= j_hi; ++j) {
            const size_t phys = (ring > 0) ? (size_t)((kv_start + j) % ring) : (size_t)j;
            const float s = block_dot(qs, k + (phys * n_head_kv + kvh) * (size_t)head_dim,
                                      head_dim, tid, warp_part, &s_sh);
            m = max(m, s);
        }
        double l = 0.0;                          // pass 2: sum exp(s - m), double (oracle :88)
        for (int j = j_lo; j <= j_hi; ++j) {
            const size_t phys = (ring > 0) ? (size_t)((kv_start + j) % ring) : (size_t)j;
            const float s = block_dot(qs, k + (phys * n_head_kv + kvh) * (size_t)head_dim,
                                      head_dim, tid, warp_part, &s_sh);
            l += (double)expf(s - m);
        }
        const float inv = 1.0f / (float)l;       // oracle :93
        for (int j = j_lo; j <= j_hi; ++j) {     // pass 3: p = exp(s - m) * inv, acc += p * V
            const size_t phys = (ring > 0) ? (size_t)((kv_start + j) % ring) : (size_t)j;
            const float s = block_dot(qs, k + (phys * n_head_kv + kvh) * (size_t)head_dim,
                                      head_dim, tid, warp_part, &s_sh);
            const float pj = expf(s - m) * inv;
            const float* vr = v + (phys * n_head_kv + kvh) * (size_t)head_dim;
            for (int d = tid; d < head_dim; d += 256) accs[d] += pj * vr[d];   // j ascending, :376-380
        }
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
inline void attn_fwd_f32(const float* q, const float* k, const float* v, float* out, const int32_t* pos,
                         int n_q, int n_kv, int n_head, int n_head_kv, int head_dim, int window,
                         int kv_start, int ring, void* stream) {
    if (n_q <= 0 || n_head <= 0 || n_head_kv <= 0 || head_dim <= 0) return;
    const int blocks = n_q < 65535 ? n_q : 65535;
    const int smem_bytes = 2 * head_dim * (int)sizeof(float);
    k_attn_fwd<<<(unsigned)blocks, 256, smem_bytes, (cudaStream_t)stream>>>(
        q, k, v, out, pos, n_q, n_kv, n_head, n_head_kv, head_dim, window, kv_start, ring);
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

/// The full-warp xor tree over a float max (the wsum_d pattern): for the router's softmax max.
__device__ __forceinline__ float wmax_f(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, o, 32));
    return x;
}

/// One block per token (grid-stride over rows), 256 threads.  Phase 1: the router input
/// r = unweighted rms_norm(x) * (1 / sqrt(n_embd)) * inp_scale[i] - the THREE separate f32 steps
/// of gemma4.cpp:317-320 / host_reference.hpp:496-500, in that order (the rms result into shared,
/// then the two in-place multiplies; fusing them would change the rounding).  The rms itself is
/// the k_rms_norm pattern (f32 squares in double, the warp tree).  Phase 2: logits[e] = r .
/// inp_w[e], f32 SEQUENTIAL in the oracle's order (host_reference.hpp:502-505) with the *_rn
/// intrinsics - bit-exact against the host (the section header explains why not double).  Phase
/// 3: softmax over ALL experts, the oracle's exact shape (:85-95: f32 max, expf(x - max), the
/// sum in DOUBLE, inv = 1 / (float)sum, probs *= inv).  Phase 4: top-k DESC, ties by SMALLER
/// INDEX FIRST, kept weights renormalised with the sum clamped to >= 2^-14 (softmax_top8,
/// :128-149) - thread 0 alone: kk = min(k, n_expert) selection passes over the shared probs
/// (the strict > scan keeps the smallest index on ties by construction; a taken expert is masked
/// to -1), then the double sum, the clamp, the divide - the oracle's :139-148 line by line.
__global__ void __launch_bounds__(256) k_router(const float* __restrict__ x,
                                                const float* __restrict__ inp_w,
                                                const float* __restrict__ inp_scale, int n_embd,
                                                int n_expert, int k, float eps, int n_rows,
                                                int32_t* __restrict__ ids,
                                                float* __restrict__ weights) {
    extern __shared__ float smem[];   // r[n_embd] then probs[n_expert] (logits, then probs)
    __shared__ double warp_part[8];
    __shared__ float warp_max[8];
    __shared__ float scale_sh, max_sh, sum_sh;
    float* r = smem;
    float* probs = smem + n_embd;
    const int tid = threadIdx.x;
    const float inv_sqrt = 1.0f / sqrtf((float)n_embd);   // gemma4.cpp:318, f32 like the oracle :493
    for (int row = blockIdx.x; row < n_rows; row += gridDim.x) {
        const float* xr = x + (size_t)row * (size_t)n_embd;
        // phase 1: the unweighted rms norm into shared
        double acc = 0.0;
        for (int i = tid; i < n_embd; i += 256) {
            const float v = xr[i];
            acc += (double)(v * v);
        }
        acc = wsum_d(acc);
        if ((tid & 31) == 0) warp_part[tid >> 5] = acc;
        __syncthreads();
        if (tid == 0) {
            double s = 0.0;
            for (int i = 0; i < 8; ++i) s += warp_part[i];
            const float mean = (float)(s / (double)n_embd);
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
        // phase 2: the matvec - one thread per expert, f32 sequential (the section header)
        for (int e = tid; e < n_expert; e += 256) {
            const float* wr = inp_w + (size_t)e * (size_t)n_embd;
            float a = 0.0f;
            for (int i = 0; i < n_embd; ++i) a = __fadd_rn(a, __fmul_rn(wr[i], r[i]));
            probs[e] = a;
        }
        __syncthreads();
        // phase 3: softmax over ALL experts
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
            l += (double)probs[i];                      // :91, the sum in double
        }
        l = wsum_d(l);
        if ((tid & 31) == 0) warp_part[tid >> 5] = l;
        __syncthreads();
        if (tid == 0) {
            double s = 0.0;
            for (int i = 0; i < 8; ++i) s += warp_part[i];
            sum_sh = (float)s;
        }
        __syncthreads();
        const float inv = 1.0f / sum_sh;                // :93
        for (int i = tid; i < n_expert; i += 256) probs[i] = probs[i] * inv;   // :94
        __syncthreads();
        // phase 4: top-k + renorm (thread 0; the section header)
        if (tid == 0) {
            const int kk = k < n_expert ? k : n_expert;   // softmax_top8 :129: k > n_expert clamps
            for (int s = 0; s < kk; ++s) {
                float best = -1.0f;
                int be = -1;
                for (int e = 0; e < n_expert; ++e) {
                    const float p = probs[e];
                    if (p > best) { best = p; be = e; }   // strict >: ties keep the smaller index
                }
                ids[(size_t)row * (size_t)k + s] = be;
                weights[(size_t)row * (size_t)k + s] = best;
                probs[be] = -1.0f;                        // taken
            }
            double sum = 0.0;
            for (int s = 0; s < kk; ++s)
                sum += (double)weights[(size_t)row * (size_t)k + s];   // :139-144, double
            if (sum < 6.103515625e-5) sum = 6.103515625e-5;            // :146 (2^-14)
            const float winv = 1.0f / (float)sum;                      // :147
            for (int s = 0; s < kk; ++s) {
                float* w = weights + (size_t)row * (size_t)k + s;
                *w = *w * winv;                                        // :148
            }
        }
        __syncthreads();
    }
}

/// n_rows rows (prefill): x [n_rows][n_embd] token-major, ids / weights [n_rows][k].  Only kk =
/// min(k, n_expert) entries per row are written (the oracle's clamp - the caller's arrays are
/// [n_rows][k] wide either way).  k and eps are parameters (the spec's sketch omitted them; the
/// k > n_expert edge and the geometry's rms_eps need them).
inline void router_gemma4_multi(const float* x, const float* inp_w, const float* inp_scale,
                                int n_embd, int n_expert, int k, float eps, int32_t* ids,
                                float* weights, int n_rows, void* stream) {
    if (!x || !inp_w || !ids || !weights || n_rows <= 0 || n_embd <= 0 || n_expert <= 0) return;
    const int blocks = n_rows < 65535 ? n_rows : 65535;
    const int smem_bytes = (n_embd + n_expert) * (int)sizeof(float);
    k_router<<<(unsigned)blocks, 256, smem_bytes, (cudaStream_t)stream>>>(
        x, inp_w, inp_scale, n_embd, n_expert, k, eps, n_rows, ids, weights);
}

/// One row (the decode token): x [n_embd], ids / weights [k].  The multi-row form above is the
/// same kernel at n_rows = 1; both exist so the caller picks by shape (the spec's decode
/// signature + its "multi-row variant for prefill if cheap").
inline void router_gemma4(const float* x, const float* inp_w, const float* inp_scale, int n_embd,
                          int n_expert, int k, float eps, int32_t* ids, float* weights,
                          void* stream) {
    router_gemma4_multi(x, inp_w, inp_scale, n_embd, n_expert, k, eps, ids, weights, 1, stream);
}

/// Fused-dequant block dot: the row is DEQUANTISED on the fly (dev_dequant_elem at element offset
/// elem_off + i) against the shared h row; the f32 products (the oracle's gr[i] * h[i],
/// host_reference.hpp:163) accumulate in DOUBLE, warp tree + the 8 warp partials (the
/// k_attn_fwd block_dot pattern), cast to f32 - the oracle's g / u / acc are f32.  Every thread
/// gets the value back; the two __syncthreads must be reached by ALL threads of the block.
/// Task 024 note: the FFN kernels no longer call this - they are warp-per-row (warp_dot_dequant)
/// AND multi-block now (the single-block launch was the real 0.3 tok/s limit, not the barriers).
/// It stays because the engine's k_matvec_dequant (gemma4_engine.cu:620) still uses it, and that
/// file is out of this task's scope.
__device__ float block_dot_dequant(uint32_t type, const uint8_t* __restrict__ row, int64_t elem_off,
                                   const float* __restrict__ hs, int n, int tid, double* warp_part,
                                   float* s_sh) {
    double acc = 0.0;
    for (int i = tid; i < n; i += 256) {
        const float v = dev_dequant_elem(type, row, elem_off + (int64_t)i);
        acc += (double)(v * hs[i]);
    }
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

/// Warp-per-row fused-dequant dot (task 024): ONE warp reduces ONE row against the shared hs row -
/// the barrier-free replacement for block_dot_dequant inside the expert FFN.  The 32 lanes cover n
/// with stride 32 (lane, lane + 32, ...), dequantise + MAC into a double (the f32 product v * hs[i]
/// widened exactly as block_dot_dequant does), then the 5-step __shfl_xor warp tree (wsum_d).  No
/// __syncthreads: a warp shuffle is synchronous, so the per-dot-product barrier storm (2 barriers x
/// 1408 dots x 8 experts x 30 layers = 675,840 per token) collapses.  Every lane gets the sum back;
/// the caller (ffn_act_rows) has lane 0 store act[r].  The reduction ORDER differs from the block
/// version (lane-stride-32 partition + 32-lane tree vs tid-stride-256 + the 8 warp partials) - the
/// oracle gate (1e-5 rel / 1e-6 abs) covers that; the task pins only the f32 products, the double
/// accumulation and the f32 cast, all preserved here.  All 32 lanes of a warp run the same row (the
/// row index depends only on the warp), so the full-mask __shfl_xor_sync is always converged.
__device__ float warp_dot_dequant(uint32_t type, const uint8_t* __restrict__ row, int64_t elem_off,
                                  const float* __restrict__ hs, int n, int lane) {
    double acc = 0.0;
    for (int i = lane; i < n; i += 32) {
        const float v = dev_dequant_elem(type, row, elem_off + (int64_t)i);
        acc += (double)(v * hs[i]);
    }
    acc = wsum_d(acc);
    return (float)acc;
}

// --------------------------------------------------------------------------------------------
// task 024: the FFN kernels are MULTI-BLOCK, and the arithmetic lives in TWO shared device bodies
// (ffn_act_rows + ffn_down_dot) that BOTH kernel families call, so the expert pair and the dense
// FFN cannot drift.  Measured on the RX 9070 (gfx1201, ~56 CUs): the old <<<1,256>>> launch put
// the whole expert FFN (8 experts x 30 layers x 3*704*2816 ~= 1.4 billion dequantised elements per
// token) - and the dense FFN (535 million) - on ONE compute unit while the GPU sat at 6.3%
// utilization.  Killing the per-dot-product barrier storm FIRST (warp-per-row, above) changed
// NOTHING (0.3 -> 0.3 tok/s): the unit was ALU-saturated, not barrier-stalled, so the only lever
// left is more BLOCKS.  The split keeps every oracle-pinned bit: the geglu act rows and the down
// dot product are the SAME device bodies as the single-block kernel used (f32 products, double
// accumulation, f32 cast), the per-expert contribution t_s = (oe_s * sc_s) * w_s keeps the *_rn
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
/// passes its two separate blobs (u_base = 0).  The reduction ORDER differs from
/// block_dot_dequant's (lane-stride-32 partition + the 32-lane tree vs tid-stride-256 + the 8
/// warp partials) - the oracle gate (1e-5 rel / 1e-6 abs) covers that; the pinned semantics (the
/// f32 products v * hs[i], the double accumulation, the f32 cast, gelu_tanh_dev) are preserved
/// exactly.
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

/// The down-projection dot (shared body 2): one output row o of the [n_embd][n_ff] down blob
/// against the shared act vector - the f32 products widened to double, accumulated sequentially
/// (the oracle's acc, host_reference.hpp:167-172), cast to f32.  The EPILOGUE is the caller's: the
/// expert fold applies (oe * sc) * w with the *_rn intrinsics (:527), the dense FFN writes
/// (float)acc straight to out (:443-450).
__device__ __forceinline__ float ffn_down_dot(uint32_t d_type, const uint8_t* __restrict__ dblob,
                                              const float* __restrict__ act, int64_t off, int n_ff) {
    double acc = 0.0;
    for (int r = 0; r < n_ff; ++r)
        acc += (double)(dev_dequant_elem(d_type, dblob, off + r) * act[r]);
    return (float)acc;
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
                                                         int b, float* __restrict__ act_buf) {
    extern __shared__ float smem[];   // hs[n_embd]
    float* hs = smem;
    const int tid = threadIdx.x;
    for (int i = tid; i < n_embd; i += 256) hs[i] = h2[i];
    __syncthreads();
    const int s = blockIdx.x / b;
    ffn_act_rows(gu_type, gu_ptrs[s], 0, gu_type, gu_ptrs[s], (int64_t)n_ff * (int64_t)n_embd, hs,
                 act_buf + (size_t)s * (size_t)n_ff, blockIdx.x - s * b, b, n_ff, n_embd, tid >> 5,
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
    for (int o = tid * b + c; o < n_embd; o += 256 * b) {
        const float oe = ffn_down_dot(dn_type, dn, act, (int64_t)o * (int64_t)n_ff, n_ff);
        out_s[o] = __fmul_rn(__fmul_rn(oe, sc), w);   // t_s = (oe * sc) * w, :527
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
    extern __shared__ float act[];   // this expert's act[n_ff]
    const int tid = threadIdx.x;
    const int s = blockIdx.x / b;
    for (int r = tid; r < n_ff; r += 256) act[r] = act_buf[(size_t)s * (size_t)n_ff + r];
    __syncthreads();
    const int c = blockIdx.x - s * b;
    const float sc = down_scales ? down_scales[ids[s]] : 1.0f;   // :525 (ids: the scale lookup)
    const uint8_t* dn = dn_ptrs[s];
    float* out_s = part + (size_t)s * (size_t)n_embd;
    const float w = weights[s];
    for (int o = tid * b + c; o < n_embd; o += 256 * b) {
        const float oe = ffn_down_dot(dn_type, dn, act, (int64_t)o * (int64_t)n_ff, n_ff);
        out_s[o] = __fmul_rn(__fmul_rn(oe, sc), w);   // t_s = (oe * sc) * w, :527
    }
}

/// K3: the deterministic expert fold - out[o] = the left-to-right f32 chain ((t_0 + t_1) + t_2) +
/// ... in ROUTING ORDER, starting from 0 - bit-identical to the oracle's sequential moe
/// accumulation (host_reference.hpp:517-528).  One thread per output; the k reads are stream-ordered
/// AFTER every K2 store (separate launches), so no sync is needed inside the kernel.
__global__ void __launch_bounds__(256) k_expert_fold(const float* __restrict__ part, int n_embd,
                                                     int k, float* __restrict__ out) {
    for (int o = blockIdx.x * 256 + threadIdx.x; o < n_embd; o += gridDim.x * 256) {
        float acc = 0.0f;
        for (int s = 0; s < k; ++s)
            acc = __fadd_rn(acc, part[(size_t)s * (size_t)n_embd + o]);   // :517-528, routing order
        out[o] = acc;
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
    k_expert_fold<<<(n_embd + 255) / 256, 256, 0, (cudaStream_t)stream>>>(part, n_embd, k, out);
}

/// The expert-tier launch (k_expert_act_ptrs / k_expert_down_ptrs): gu_ptrs / dn_ptrs are DEVICE
/// arrays of k blob pointers (one per routed expert, in routing order); everything else is
/// expert_ffn_gelu's - the same three-launch split (task 024).
inline void expert_ffn_gelu_ptrs(const float* h2, const uint8_t* const* gu_ptrs, uint32_t gu_type,
                                 const uint8_t* const* dn_ptrs, uint32_t dn_type,
                                 const float* down_scales, const int32_t* ids,
                                 const float* weights, int n_embd, int n_ff, int k, float* out,
                                 void* stream) {
    if (!h2 || !gu_ptrs || !dn_ptrs || !ids || !weights || !out || n_embd <= 0 || n_ff <= 0 ||
        k <= 0)
        return;
    float* scr = ffn_scratch((size_t)k * ((size_t)n_embd + (size_t)n_ff));
    float* act_buf = scr;
    float* part = scr + (size_t)k * (size_t)n_ff;
    const int b = ffn_blocks_per_expert(k);
    k_expert_act_ptrs<<<k * b, 256, n_embd * (int)sizeof(float), (cudaStream_t)stream>>>(
        h2, gu_ptrs, gu_type, n_embd, n_ff, b, act_buf);
    k_expert_down_ptrs<<<k * b, 256, n_ff * (int)sizeof(float), (cudaStream_t)stream>>>(
        dn_ptrs, dn_type, down_scales, ids, weights, act_buf, n_embd, n_ff, b, part);
    k_expert_fold<<<(n_embd + 255) / 256, 256, 0, (cudaStream_t)stream>>>(part, n_embd, k, out);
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
    for (int o = tid * b + blockIdx.x; o < n_embd; o += 256 * b)   // INTERLEAVED: o % b == block
        out[o] = ffn_down_dot(d_type, down, act, (int64_t)o * (int64_t)n_ff, n_ff);   // :443-450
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

}  // namespace gemma4k
