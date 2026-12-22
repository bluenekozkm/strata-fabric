// gemma4_kernels.cuh - the Gemma 4 26B-A4B engine's kernel batches.  Task 007: the ops every layer
// uses - weighted / unweighted RMS norm, per-layer RoPE with proportional freq factors, GELU tanh.
// Task 008: the attention kernel (attn_fwd_f32 - dense causal attention, GQA by DIVISION, SWA
// window, score scale 1.0; see its section at the bottom of this file).  In the style of
// src/qwen35/q36_kernels.cuh (same include discipline, same namespace-per-engine shape, the
// host launch wrappers next to the kernels).  Every kernel is checked against the host reference,
// include/strata/gemma4/host_reference.hpp (strata::gemma4::ref), on fixed-seed random vectors at the
// real shapes (tests/gemma4/kernels_test.cpp): the reference is the ORACLE - its comments carry the
// llama.cpp citations and the exact f32 semantics each kernel below mirrors.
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
__global__ void k_gelu(const float* x, float* y, int64_t n) {
    const int64_t stride = (int64_t)gridDim.x * (int64_t)blockDim.x;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float v = x[i];
        y[i] = 0.5f * v * (1.0f + tanhf(0.79788456080286535587989211986876f * v *
                                            (1.0f + 0.044715f * v * v)));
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
                                                  int kv_start) {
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
            const float s = block_dot(qs, k + ((size_t)j * n_head_kv + kvh) * (size_t)head_dim,
                                      head_dim, tid, warp_part, &s_sh);
            m = max(m, s);
        }
        double l = 0.0;                          // pass 2: sum exp(s - m), double (oracle :88)
        for (int j = j_lo; j <= j_hi; ++j) {
            const float s = block_dot(qs, k + ((size_t)j * n_head_kv + kvh) * (size_t)head_dim,
                                      head_dim, tid, warp_part, &s_sh);
            l += (double)expf(s - m);
        }
        const float inv = 1.0f / (float)l;       // oracle :93
        for (int j = j_lo; j <= j_hi; ++j) {     // pass 3: p = exp(s - m) * inv, acc += p * V
            const float s = block_dot(qs, k + ((size_t)j * n_head_kv + kvh) * (size_t)head_dim,
                                      head_dim, tid, warp_part, &s_sh);
            const float pj = expf(s - m) * inv;
            const float* vr = v + ((size_t)j * n_head_kv + kvh) * (size_t)head_dim;
            for (int d = tid; d < head_dim; d += 256) accs[d] += pj * vr[d];   // j ascending, :376-380
        }
        for (int d = tid; d < head_dim; d += 256) out[(size_t)row * (size_t)head_dim + d] = accs[d];
        __syncthreads();
    }
}

/// One launch of k_attn_fwd - the section header carries the full layout contract and semantics.
/// window == 0 is full history, window > 0 the SWA window (the attended lower bound is
/// p - window + 1).  kv_start is the cache's first ABSOLUTE position (slot j <-> kv_start + j).
/// n_q = n_head for one decode token, n_q = n_tokens_q * n_head for a prefill chunk (row r =
/// t * n_head + h, pos[t] per token).  No launch for a degenerate shape (n_q / n_head / n_head_kv /
/// head_dim <= 0); n_kv == 0 leaves every range empty and writes zeros (no k/v read).
inline void attn_fwd_f32(const float* q, const float* k, const float* v, float* out, const int32_t* pos,
                         int n_q, int n_kv, int n_head, int n_head_kv, int head_dim, int window,
                         int kv_start, void* stream) {
    if (n_q <= 0 || n_head <= 0 || n_head_kv <= 0 || head_dim <= 0) return;
    const int blocks = n_q < 65535 ? n_q : 65535;
    const int smem_bytes = 2 * head_dim * (int)sizeof(float);
    k_attn_fwd<<<(unsigned)blocks, 256, smem_bytes, (cudaStream_t)stream>>>(
        q, k, v, out, pos, n_q, n_kv, n_head, n_head_kv, head_dim, window, kv_start);
}

}  // namespace gemma4k
