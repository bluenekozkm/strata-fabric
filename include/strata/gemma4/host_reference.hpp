// include/strata/gemma4/host_reference.hpp - the Gemma 4 26B-A4B transformer block as a HOST scalar
// reference: the ORACLE that the GPU kernel tasks (007-011) are checked against.  "Exactness first"
// (the repo's q36ref.cu pattern): fp32, plain scalar ops, no cache, one function per op plus the
// block driver.  Every op is transcribed from the llama.cpp oracle graph with file:line citations;
// the per-layer graph itself is third_party/strata-llama/src/models/gemma4.cpp.
//
// This is the PER-KERNEL oracle; the task-002 llama.cpp reference dumps are the end-to-end one.
//
// Recorded deviations / facts a naive reading gets wrong:
//   * The tensor getter takes (name, expert), not name alone: the fused gate_up
//     [n_embd, 2*n_ff_exp, n_expert] is 2.03 GB as f32, so the reference streams ONE expert slab at
//     a time (>5 GB rule).  expert < 0 asks for a whole tensor.  See TensorGetter below.
//   * argsort_top_k tie order is UNSPECIFIED in the oracle (a non-stable std::sort with strict >,
//     ggml-cpu/ops.cpp:8477-8509); this reference breaks ties by smaller index first.
//   * GELU is the EXACT scalar formula (ggml_gelu_f32, ggml-cpu/vec.h:968-970).  The task-002 dumps
//     ran the CPU's f16 GELU table (vec.h:1415-1427; GGML_GELU_FP16 is defined unconditionally at
//     vec.h:46), which differs by up to ~1e-3 relative on FFN intermediates - the real-file check
//     gates at 1e-1 relative (measured per-layer divergence reaches ~5e-2) and prints the measured
//     error for that reason.
//   * GQA: q head h uses kv head h / (n_head / n_head_kv) - DIVISION, confirmed on every path:
//     CPU flash-attn ggml-cpu/ops.cpp:8662,8725 (ik2 = iq2/rk2); CUDA tile fattn-tile.cuh:855-858
//     (head0 / gqa_ratio); non-flash ggml-cpu.c:1221,1308,1391 (i12 / r2, r2 = ne12/ne02).
//   * RoPE: NEOX pairs (i, i + n_rot/2); angle_k = pos * base^(-2k/n_rot) / freq_factors[k]
//     (ggml-cpu/ops.cpp:5975-5989 cache init, 6143 theta_scale, 6212 NEOX pairs, 6076-6077 the
//     rotation).  freq_factors is the GLOBAL rope_freqs.weight [head_dim/2], FULL-ATTENTION layers
//     ONLY (gemma4.cpp:201-205; the tensor name has no %d, llama-arch.cpp:438).  Dims >= n_rot are
//     copied untouched (ops.cpp:6221-6234).  rope_yarn defaults are inert (freq_scale 1, ext 0).
//   * V on the FULL-ATTENTION layers is the RAW K projection (gemma4.cpp:245-247: no attn_v tensor),
//     then an UNWEIGHTED per-head rms_norm (gemma4.cpp:256).  The router input is likewise an
//     UNWEIGHTED rms_norm of attn_out (gemma4.cpp:317).  V is never RoPEd.
//   * build_norm is rms then a SEPARATE weighted multiply (llama-graph.cpp:1583-1616); the fused
//     CPU path computes y = x*scale*w in that order (ops.cpp:3978).  il=-1 only changes the
//     callback name, never the math.
#pragma once

#include "strata/artifact/dequant.hpp"
#include "strata/gemma4/geometry.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace strata::gemma4::ref {

// ggml type ids (gguf_reader.hpp's ggml_type_name): the types a gemma4 file's weights carry.
enum Gemma4RefType : uint32_t {
    kTypeF32 = 0, kTypeF16 = 1, kTypeQ5_0 = 6, kTypeQ8_0 = 8,
    kTypeQ4_K = 12, kTypeQ6_K = 14, kTypeBF16 = 30,
};

// --------------------------------------------------------------------------------------------
// scalar ops
// --------------------------------------------------------------------------------------------

/// Weighted / unweighted RMS norm: y = x / sqrt(mean(x^2) + eps) [* w].  w == nullptr is the
/// unweighted form (V on every layer, gemma4.cpp:256; the router input, gemma4.cpp:317).
/// Oracle ggml_compute_forward_rms_norm_f32 (ggml-cpu/ops.cpp:3924-3987): the sum of squares is
/// accumulated in ggml_float (double), the square itself in f32 (ops.cpp:3960); mean = sum/n cast
/// to f32 (3963); scale = 1.0f/sqrtf(mean + eps) (3964); the weighted result is x*scale*w
/// (3978), left-associative f32, matching build_norm's separate multiply (llama-graph.cpp:1604).
inline void rms_norm(const float* x, float* y, const float* w, int64_t n, float eps) {
    double sum = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const float v = x[i];
        sum += (double)(v * v);
    }
    const float mean = (float)(sum / (double)n);
    const float scale = 1.0f / std::sqrt(mean + eps);
    for (int64_t i = 0; i < n; ++i)
        y[i] = w ? (x[i] * scale) * w[i] : (x[i] * scale);
}

/// GELU (tanh approximation).  Oracle ggml_gelu_f32 (ggml-cpu/vec.h:968-970), the EXACT scalar
/// formula - NOT the f16 table the CPU dumps used (see the header note).
inline float gelu_tanh(float x) {
    constexpr float kSqrt2OverPi = 0.79788456080286535587989211986876f;  // vec.h:965
    constexpr float kCoefA = 0.044715f;                                   // vec.h:963
    return 0.5f * x * (1.0f + std::tanh(kSqrt2OverPi * x * (1.0f + kCoefA * x * x)));
}

/// Plain softmax over n: subtract the max, exp, divide by the sum.  Oracle
/// ggml_compute_forward_soft_max_f32 (ggml-cpu/ops.cpp:5584+), scale 1.0 / max_bias 0.
inline void softmax(const float* x, float* y, int64_t n) {
    float maxv = x[0];
    for (int64_t i = 1; i < n; ++i) maxv = std::max(maxv, x[i]);
    double sum = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        y[i] = std::exp(x[i] - maxv);
        sum += y[i];
    }
    const float inv = 1.0f / (float)sum;
    for (int64_t i = 0; i < n; ++i) y[i] *= inv;
}

/// RoPE, NEOX style, in place over the first n_rot elements of qk.  Pair k (k < n_rot/2) is
/// (k, k + n_rot/2); angle_k = pos * base^(-2k/n_rot) / freq_factors[k] (freq_factors == nullptr ->
/// 1.0).  dst[k] = x0*cos - x1*sin, dst[k + n_rot/2] = x0*sin + x1*cos with x0 = qk[k],
/// x1 = qk[k + n_rot/2] (ops.cpp:6076-6077, 6212).  Elements >= n_rot are NOT touched (the caller's
/// buffer keeps them; ops.cpp:6221-6234 copies them).
/// Theta is accumulated in f32, pair by pair, exactly like the oracle's cache (ops.cpp:5979-5989:
/// `float theta = theta_base; ... rope_yarn(theta/ff, ...); theta *= theta_scale;`) with
/// theta_scale = powf(base, -2.0f/n_rot) (ops.cpp:6143) - a double closed form would drift from
/// the dumps' f32 angles by more than the 1e-4 parity gate at long positions.  The yarn knobs are
/// inert here (freq_scale 1, ext_factor 0, attn_factor 1: llama-context.cpp:169,173;
/// hparams.yarn_attn_factor default 1.0, llama-hparams.h:160), so rope_yarn reduces to cosf/sinf.
inline void rope_apply(float* qk, int64_t n_rot, int64_t pos, double base, const float* freq_factors) {
    const float theta_scale = std::pow((float)base, -2.0f / (float)n_rot);
    float theta = (float)pos;
    for (int64_t k = 0; k < n_rot / 2; ++k) {
        const float ff = freq_factors ? freq_factors[k] : 1.0f;
        const float angle = theta / ff;
        const float c = std::cos(angle), s = std::sin(angle);
        const float x0 = qk[k], x1 = qk[k + n_rot / 2];
        qk[k] = x0 * c - x1 * s;
        qk[k + n_rot / 2] = x0 * s + x1 * c;
        theta *= theta_scale;
    }
}

/// MoE router top-k: softmax over ALL experts, keep the k largest, renormalise the kept weights to
/// sum 1.  Oracle build_moe_ffn (llama-graph.cpp): probs = softmax(logits) (2043); selected =
/// argsort_top_k(probs, k) DESC (2109); weights = probs[selected] (2123); renorm sums the weights,
/// clamps the sum to >= 2^-14 = 6.103515625e-5 and divides (2134-2148).  With softmax gating the
/// top-k sum is >= k/n_expert, so the clamp never fires for k >= 1 - it is kept for fidelity.
/// Ties are broken by smaller index first (the oracle's order is unspecified; see the header note).
inline void softmax_top8(const float* logits, int64_t n_expert, int64_t k, int32_t* ids, float* weights) {
    const int64_t kk = std::min(k, n_expert);
    std::vector<float> probs((size_t)n_expert);
    softmax(logits, probs.data(), n_expert);
    // order by prob DESC, ties by smaller index first
    std::vector<int64_t> order((size_t)n_expert);
    for (int64_t i = 0; i < n_expert; ++i) order[(size_t)i] = i;
    std::sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
        if (probs[(size_t)a] != probs[(size_t)b]) return probs[(size_t)a] > probs[(size_t)b];
        return a < b;
    });
    double sum = 0.0;
    for (int64_t s = 0; s < kk; ++s) {
        const int64_t e = order[(size_t)s];
        ids[s] = (int32_t)e;
        weights[s] = probs[(size_t)e];
        sum += weights[s];
    }
    if (sum < 6.103515625e-5) sum = 6.103515625e-5;   // 2^-14, llama-graph.cpp:2141
    const float inv = 1.0f / (float)sum;
    for (int64_t s = 0; s < kk; ++s) weights[s] *= inv;
}

/// One expert's FFN: out = down @ (gelu(gate @ h) * (up @ h)), the fused gate_up split at row n_ff.
/// gate_up is [2*n_ff][n_embd] row-major (rows [0,n_ff) = gate, [n_ff,2*n_ff) = up); down is
/// [n_embd][n_ff] row-major.  Oracle build_moe_ffn's fused path: gate = rows [0,n_ff), up = rows
/// [n_ff,2*n_ff) (llama-graph.cpp:2183-2187); geglu = gelu(gate)*up (2269, ggml_geglu_split ->
/// ggml_vec_geglu_f32, vec.h:1430-1434); then down (2304).
inline void expert_ffn(const float* h, const float* gate_up, const float* down,
                       int64_t n_embd, int64_t n_ff, float* out) {
    std::vector<float> act((size_t)n_ff);
    for (int64_t r = 0; r < n_ff; ++r) {
        float g = 0.0f, u = 0.0f;
        const float* gr = gate_up + r * n_embd;
        const float* ur = gate_up + (n_ff + r) * n_embd;
        for (int64_t i = 0; i < n_embd; ++i) { g += gr[i] * h[i]; u += ur[i] * h[i]; }
        act[(size_t)r] = gelu_tanh(g) * u;
    }
    for (int64_t o = 0; o < n_embd; ++o) {
        float acc = 0.0f;
        const float* dr = down + o * n_ff;
        for (int64_t r = 0; r < n_ff; ++r) acc += dr[r] * act[(size_t)r];
        out[o] = acc;
    }
}

/// Final logit softcap: cap * tanh(x / cap); cap <= 0 means no softcap.  Oracle gemma4.cpp:426-430.
inline float tanh_softcap(float x, float cap) {
    return cap > 0.0f ? cap * std::tanh(x / cap) : x;
}

/// Embedding scale: row *= sqrt(n).  Oracle gemma4.cpp:164 (ggml_scale by sqrtf(n_embd)).
inline void scale_embedding(float* row, int64_t n) {
    const float s = std::sqrt((float)n);
    for (int64_t i = 0; i < n; ++i) row[i] *= s;
}

// --------------------------------------------------------------------------------------------
// dequant (the real file's weights are quantised; the reference dequantises on demand)
// --------------------------------------------------------------------------------------------

/// Dequantise cnt elements of one ggml type starting at element offset off.  Per-block functions
/// are strata::dequantize_* from artifact/dequant.hpp, transcribed from ggml-quants.c (q8_0:553,
/// q5_0:500, q4_K:1529 + get_scale_min_k4:880, q6_K:1939) and verified line-by-line against the
/// vendored source.  off must be block-aligned for the quantised types (true for every gemma4
/// shape: n_embd is a multiple of 256).
inline void dequant_range(uint32_t type, const uint8_t* data, int64_t off, float* out, int64_t cnt) {
    switch (type) {
    case kTypeF32:  strata::dequantize_f32(data + off * 4, out, (int)cnt); break;
    case kTypeF16:  strata::dequantize_f16(data + off * 2, out, (int)cnt); break;
    case kTypeBF16: strata::dequantize_bf16(data + off * 2, out, (int)cnt); break;
    case kTypeQ8_0:
        for (int64_t b = 0; b * 32 < cnt; ++b) strata::dequantize_q8_0(data + (off / 32 + b) * 34, out + b * 32);
        break;
    case kTypeQ5_0:
        for (int64_t b = 0; b * 32 < cnt; ++b) strata::dequantize_q5_0(data + (off / 32 + b) * 22, out + b * 32);
        break;
    case kTypeQ4_K:
        for (int64_t b = 0; b * 256 < cnt; ++b) strata::dequantize_q4_K(data + (off / 256 + b) * 144, out + b * 256);
        break;
    case kTypeQ6_K:
        for (int64_t b = 0; b * 256 < cnt; ++b) strata::dequantize_q6_K(data + (off / 256 + b) * 210, out + b * 256);
        break;
    default: break;   // an unsupported type leaves out untouched; the caller checks
    }
}

/// Dequantise a whole tensor (element offset 0).
inline void dequant_tensor(uint32_t type, const uint8_t* data, float* out, int64_t n) {
    dequant_range(type, data, 0, out, n);
}

/// Dequantise a GGUF tensor of shape [dim0, dim1, (n_expert)] (dim0 contiguous) into the
/// row-major [dim1][dim0] layout this reference consumes: out[r*dim0 + c] = element(c, r).
/// ggml stores the projection weights [in, out] and the expert tensors [in, out, expert]; with
/// dim0 contiguous that linear layout IS the row-major [out, in] one the matmuls want (element
/// (in, out) sits at in + n_in*out), so the data copy is the identity - what this function really
/// does is pick the expert's slab.  expert >= 0 selects that expert's slab of a 3D tensor (the
/// >5 GB rule: one expert at a time, never the whole fused gate_up).
inline void dequant_transposed(uint32_t type, const uint8_t* data, int64_t dim0, int64_t dim1,
                               float* out, int64_t expert = -1) {
    const int64_t n = dim0 * dim1;
    const int64_t base = expert < 0 ? 0 : expert * n;   // element offset of the slab / tensor
    std::vector<float> tmp((size_t)n);
    dequant_range(type, data, base, tmp.data(), n);
    for (int64_t r = 0; r < dim1; ++r)
        for (int64_t c = 0; c < dim0; ++c)
            out[r * dim0 + c] = tmp[c + dim0 * r];   // tmp[c + dim0*r] = element(c, r)
}

// --------------------------------------------------------------------------------------------
// the block driver
// --------------------------------------------------------------------------------------------

/// A tensor getter for block_forward.  Returns the dequantised f32 data of tensor `name`, or
/// nullptr when the model does not carry it (attn_v on a full-attention layer, ffn_gate_inp on a
/// non-MoE layer, output.weight when tied).  expert < 0 asks for a whole tensor; expert >= 0 asks
/// for that expert's slab of a 3D expert tensor, already laid out row-major [dim1][dim0] by
/// dequant_transposed (fused gate_up [n_embd, 2*n_ff_exp, n_expert] -> [2*n_ff_exp][n_embd];
/// down_exps [n_ff_exp, n_embd, n_expert] -> [n_embd][n_ff_exp]).
///
/// LIFETIME: block_forward consumes each whole-tensor result before its next getter call; the one
/// exception is an expert's gate_up and down slabs, which it holds together (expert_ffn needs
/// both) and releases before the next slot.  A getter with three scratch buffers - one for whole
/// tensors, one per expert-slab role - is the intended implementation; a getter that keeps a
/// persistent map (the synthetic test) trivially satisfies this.  The getter must NEVER dequantise
/// a whole 3D expert tensor (the fused gate_up is 2.03 GB as f32) - only one slab at a time.
using TensorGetter = const float* (*)(const std::string& name, int64_t expert);

/// One transformer block, fp32, over a token range.  x_in / x_out are [n_tokens][n_embd]
/// token-major (the task-002 dump layout); token t sits at position t (the prompt starts at 0).
/// This reproduces gemma4.cpp's per-layer graph (lines 184-401): attn_norm -> Q/K/V (per-head
/// norms, RoPE on Q and K, V = raw K on full layers) -> attention (scale 1.0, causal, SWA window)
/// -> wo -> post_attention_norm + residual -> the shared-expert FFN and the MoE branch ->
/// ffn_post_norm + residual -> layer_output_scale.  The embedding scale (gemma4.cpp:164), the
/// final output_norm / tied head / softcap (405-430) are OUTSIDE the block: the caller scales the
/// embeddings before layer 0 and applies tanh_softcap after the head.
///
/// A non-MoE layer (ffn_gate_inp absent) skips the MoE branch and post_ffw_norm_1 (gemma4.cpp:
/// 345-357).  Every tensor is fetched through `get` and consumed before the next fetch (the
/// >5 GB rule); only an expert's gate_up + down slabs are held together, for one slot at a time.
inline void block_forward(const Gemma4Geometry& geo, int64_t layer, int64_t n_tokens,
                          const float* x_in, float* x_out, TensorGetter get) {
    if (n_tokens <= 0) return;
    const int64_t ne = geo.n_embd;
    const int64_t nh = geo.n_head;
    const int64_t nkv = geo.n_head_kv[(size_t)layer];
    const int64_t hd = geo.head_dim[(size_t)layer];
    const int64_t nr = geo.n_rot[(size_t)layer];
    const bool swa = geo.is_swa[(size_t)layer];
    const double base = geo.rope_base[(size_t)layer];
    const float eps = (float)geo.rms_eps;
    const int64_t nff = geo.n_ff_exp;
    const int64_t win = geo.sliding_window;
    const std::string B = "blk." + std::to_string(layer) + ".";

    // RoPE factors: FULL-ATTENTION layers ONLY (gemma4.cpp:201-205), the GLOBAL rope_freqs.weight
    // [n_rot/2] (llama-arch.cpp:438: the name carries no %d).  Copied out of the getter's result
    // immediately (1 KB) so the strict "one fetch at a time" lifetime below never holds two
    // getter results at once (a norm weight + the factors would otherwise overlap).
    std::vector<float> freqs;
    const float* ff = nullptr;
    if (!swa && geo.has_rope_freqs) {
        const float* gf = get("rope_freqs.weight", -1);
        freqs.assign(gf, gf + nr / 2);
        ff = freqs.data();
    }

    std::vector<float> hn((size_t)n_tokens * ne);
    std::vector<float> q((size_t)n_tokens * nh * hd);
    std::vector<float> k((size_t)n_tokens * nkv * hd);
    std::vector<float> v((size_t)n_tokens * nkv * hd);
    std::vector<float> attn((size_t)n_tokens * nh * hd);

    // ---- attention: norm -> Q/K/V -> per-head norms -> RoPE (Q, K) ----
    {
        const float* w = get((B + "attn_norm.weight").c_str(), -1);
        for (int64_t t = 0; t < n_tokens; ++t)
            rms_norm(x_in + t * ne, hn.data() + t * ne, w, ne, eps);
    }
    {
        const float* wq = get((B + "attn_q.weight").c_str(), -1);
        for (int64_t t = 0; t < n_tokens; ++t)
            for (int64_t o = 0; o < nh * hd; ++o) {
                float acc = 0.0f;
                const float* wr = wq + o * ne;
                for (int64_t i = 0; i < ne; ++i) acc += wr[i] * hn[(size_t)t * ne + i];
                q[(size_t)t * nh * hd + o] = acc;
            }
        const float* wqn = get((B + "attn_q_norm.weight").c_str(), -1);
        for (int64_t t = 0; t < n_tokens; ++t)
            for (int64_t h = 0; h < nh; ++h) {
                float* seg = q.data() + (size_t)t * nh * hd + h * hd;
                rms_norm(seg, seg, wqn, hd, eps);
                rope_apply(seg, nr, t, base, ff);
            }
    }
    {
        const float* wk = get((B + "attn_k.weight").c_str(), -1);
        for (int64_t t = 0; t < n_tokens; ++t)
            for (int64_t o = 0; o < nkv * hd; ++o) {
                float acc = 0.0f;
                const float* wr = wk + o * ne;
                for (int64_t i = 0; i < ne; ++i) acc += wr[i] * hn[(size_t)t * ne + i];
                k[(size_t)t * nkv * hd + o] = acc;
            }
        // V: the attn_v projection on an SWA layer, the RAW K projection on a full layer
        // (gemma4.cpp:245-247).  v is a copy of k here; the full layer's v is normed below.
        v = k;
        const float* wv = get((B + "attn_v.weight").c_str(), -1);
        if (wv)
            for (int64_t t = 0; t < n_tokens; ++t)
                for (int64_t o = 0; o < nkv * hd; ++o) {
                    float acc = 0.0f;
                    const float* wr = wv + o * ne;
                    for (int64_t i = 0; i < ne; ++i) acc += wr[i] * hn[(size_t)t * ne + i];
                    v[(size_t)t * nkv * hd + o] = acc;
                }
        const float* wkn = get((B + "attn_k_norm.weight").c_str(), -1);
        for (int64_t t = 0; t < n_tokens; ++t)
            for (int64_t h = 0; h < nkv; ++h) {
                float* ks = k.data() + (size_t)t * nkv * hd + h * hd;
                rms_norm(ks, ks, wkn, hd, eps);          // K: weighted per-head norm, then RoPE
                rope_apply(ks, nr, t, base, ff);
                float* vs = v.data() + (size_t)t * nkv * hd + h * hd;
                rms_norm(vs, vs, nullptr, hd, eps);      // V: UNWEIGHTED per-head norm, no RoPE
            }
    }

    // ---- attention: score = q.k (scale 1.0), causal, SWA window, softmax, weighted sum of V ----
    {
        const int64_t gqa = nh / nkv;   // DIVISION mapping (see the header note)
        std::vector<float> scores((size_t)n_tokens);
        for (int64_t t = 0; t < n_tokens; ++t)
            for (int64_t h = 0; h < nh; ++h) {
                const int64_t kv = h / gqa;
                const int64_t j0 = swa ? std::max<int64_t>(0, t - (win - 1)) : 0;
                const int64_t ns = t - j0 + 1;
                for (int64_t j = j0; j <= t; ++j) {
                    float acc = 0.0f;
                    const float* qr = q.data() + (size_t)t * nh * hd + h * hd;
                    const float* kr = k.data() + (size_t)j * nkv * hd + kv * hd;
                    for (int64_t d = 0; d < hd; ++d) acc += qr[d] * kr[d];
                    scores[(size_t)(j - j0)] = acc;
                }
                softmax(scores.data(), scores.data(), ns);
                float* ar = attn.data() + (size_t)t * nh * hd + h * hd;
                for (int64_t d = 0; d < hd; ++d) ar[d] = 0.0f;
                for (int64_t j = j0; j <= t; ++j) {
                    const float p = scores[(size_t)(j - j0)];
                    const float* vr = v.data() + (size_t)j * nkv * hd + kv * hd;
                    for (int64_t d = 0; d < hd; ++d) ar[d] += p * vr[d];
                }
            }
    }

    // ---- wo -> post_attention_norm + residual ----
    std::vector<float> attn_out((size_t)n_tokens * ne);
    {
        const float* wo = get((B + "attn_output.weight").c_str(), -1);
        std::vector<float> proj((size_t)n_tokens * ne);
        for (int64_t t = 0; t < n_tokens; ++t)
            for (int64_t o = 0; o < ne; ++o) {
                float acc = 0.0f;
                const float* wr = wo + o * (nh * hd);
                for (int64_t i = 0; i < nh * hd; ++i) acc += wr[i] * attn[(size_t)t * nh * hd + i];
                proj[(size_t)t * ne + o] = acc;
            }
        const float* wp = get((B + "post_attention_norm.weight").c_str(), -1);
        std::vector<float> normed((size_t)n_tokens * ne);
        for (int64_t t = 0; t < n_tokens; ++t)
            rms_norm(proj.data() + t * ne, normed.data() + t * ne, wp, ne, eps);
        for (int64_t t = 0; t < n_tokens * ne; ++t)
            attn_out[(size_t)t] = normed[(size_t)t] + x_in[t];
    }

    // ---- the shared-expert FFN ----
    std::vector<float> mlp((size_t)n_tokens * ne);
    {
        const float* wn = get((B + "ffn_norm.weight").c_str(), -1);
        std::vector<float> h1((size_t)n_tokens * ne);
        for (int64_t t = 0; t < n_tokens; ++t)
            rms_norm(attn_out.data() + t * ne, h1.data() + t * ne, wn, ne, eps);
        // gate and up are projected in SEPARATE loops so only one whole-tensor result is alive at a
        // time (the getter may reuse its scratch between the two fetches)
        std::vector<float> gate((size_t)n_tokens * geo.n_ff_dense), up((size_t)n_tokens * geo.n_ff_dense);
        {
            const float* wg = get((B + "ffn_gate.weight").c_str(), -1);
            for (int64_t t = 0; t < n_tokens; ++t)
                for (int64_t o = 0; o < geo.n_ff_dense; ++o) {
                    float g = 0.0f;
                    const float* gr = wg + o * ne;
                    for (int64_t i = 0; i < ne; ++i) g += gr[i] * h1[(size_t)t * ne + i];
                    gate[(size_t)t * geo.n_ff_dense + o] = g;
                }
        }
        {
            const float* wu = get((B + "ffn_up.weight").c_str(), -1);
            for (int64_t t = 0; t < n_tokens; ++t)
                for (int64_t o = 0; o < geo.n_ff_dense; ++o) {
                    float u = 0.0f;
                    const float* ur = wu + o * ne;
                    for (int64_t i = 0; i < ne; ++i) u += ur[i] * h1[(size_t)t * ne + i];
                    up[(size_t)t * geo.n_ff_dense + o] = u;
                }
        }
        const float* wd = get((B + "ffn_down.weight").c_str(), -1);
        // build_ffn (llama-graph.cpp:1748-1947): act = gelu(gate)*up elementwise, then down @ act
        std::vector<float> act((size_t)n_tokens * geo.n_ff_dense);
        for (int64_t t = 0; t < n_tokens; ++t)
            for (int64_t r = 0; r < geo.n_ff_dense; ++r) {
                const float g = gate[(size_t)t * geo.n_ff_dense + r];
                const float u = up[(size_t)t * geo.n_ff_dense + r];
                act[(size_t)t * geo.n_ff_dense + r] = gelu_tanh(g) * u;
            }
        for (int64_t t = 0; t < n_tokens; ++t)
            for (int64_t o = 0; o < ne; ++o) {
                float acc = 0.0f;
                const float* dr = wd + o * geo.n_ff_dense;
                for (int64_t r = 0; r < geo.n_ff_dense; ++r)
                    acc += dr[r] * act[(size_t)t * geo.n_ff_dense + r];
                mlp[(size_t)t * ne + o] = acc;
            }
    }

    // ---- the MoE branch (skipped on a non-MoE layer: ffn_gate_inp absent) ----
    const float* router = get((B + "ffn_gate_inp.weight").c_str(), -1);
    if (router) {
        // The router weight [n_embd][n_expert] and the two scale vectors are small at 26B scale
        // (rscale = ffn_gate_inp.scale [n_embd] ~ 11 KB, dscale = ffn_down_exps.scale [n_expert]
        // ~ 0.5 KB); they are copied out of the getter's result immediately so every fetch below is
        // consumed before the next one (the >5 GB rule is about the big tensors: the expert slabs,
        // which are the only results held across a fetch, one pair at a time).  rscale is indexed by
        // the INPUT channel below (i < n_embd), so it must carry n_embd entries -- NOT n_expert.
        std::vector<float> rmat(router, router + (size_t)ne * geo.n_expert);
        std::vector<float> rscale;
        {
            const float* s = get((B + "ffn_gate_inp.scale").c_str(), -1);
            if (s) rscale.assign(s, s + geo.n_embd);
        }
        std::vector<float> dscale;
        {
            const float* s = get((B + "ffn_down_exps.scale").c_str(), -1);
            if (s) dscale.assign(s, s + geo.n_expert);
        }
        // post_ffw_norm_1 on the shared branch (gemma4.cpp:305-307)
        {
            const float* w1 = get((B + "post_ffw_norm_1.weight").c_str(), -1);
            std::vector<float> tmp((size_t)n_tokens * ne);
            for (int64_t t = 0; t < n_tokens; ++t)
                rms_norm(mlp.data() + t * ne, tmp.data() + t * ne, w1, ne, eps);
            mlp = tmp;
        }
        // the experts' input: pre_ffw_norm_2 (gemma4.cpp:311-313)
        std::vector<float> moe_in((size_t)n_tokens * ne);
        {
            const float* w2 = get((B + "pre_ffw_norm_2.weight").c_str(), -1);
            for (int64_t t = 0; t < n_tokens; ++t)
                rms_norm(attn_out.data() + t * ne, moe_in.data() + t * ne, w2, ne, eps);
        }
        // router logits: W_inp @ (UNWEIGHTED rms(attn_out) * 1/sqrt(n_embd) * ffn_gate_inp_s)
        // (gemma4.cpp:317-320: ggml_rms_norm, then ggml_scale by 1.0f/sqrtf(n_embd), then ggml_mul
        // by ffn_gate_inp_s - two separate f32 steps, kept in that order here)
        std::vector<float> logits((size_t)n_tokens * geo.n_expert);
        {
            const float inv_sqrt = 1.0f / std::sqrt((float)ne);
            std::vector<float> r((size_t)ne);
            for (int64_t t = 0; t < n_tokens; ++t) {
                rms_norm(attn_out.data() + t * ne, r.data(), nullptr, ne, eps);
                for (int64_t i = 0; i < ne; ++i) {
                    r[i] *= inv_sqrt;
                    if (!rscale.empty()) r[i] *= rscale[(size_t)i];
                }
                for (int64_t e = 0; e < geo.n_expert; ++e) {
                    float acc = 0.0f;
                    const float* wr = &rmat[(size_t)e * ne];
                    for (int64_t i = 0; i < ne; ++i) acc += wr[i] * r[i];
                    logits[(size_t)t * geo.n_expert + e] = acc;
                }
            }
        }
        // top-k experts + renormalised weights, then the weighted expert sum
        std::vector<int32_t> ids((size_t)geo.n_expert_used);
        std::vector<float> wts((size_t)geo.n_expert_used);
        std::vector<float> moe((size_t)n_tokens * ne, 0.0f);
        for (int64_t t = 0; t < n_tokens; ++t) {
            softmax_top8(logits.data() + t * geo.n_expert, geo.n_expert, geo.n_expert_used,
                         ids.data(), wts.data());
            std::fill(moe.begin() + t * ne, moe.begin() + (t + 1) * ne, 0.0f);
            for (int64_t s = 0; s < geo.n_expert_used; ++s) {
                const int64_t e = ids[s];
                // the ONE pair of expert slabs held together (expert_ffn needs both); released
                // before the next slot's fetch (the contract's single exception)
                const float* gu = get((B + "ffn_gate_up_exps.weight").c_str(), e);
                const float* dn = get((B + "ffn_down_exps.weight").c_str(), e);
                std::vector<float> oe((size_t)ne);
                expert_ffn(moe_in.data() + t * ne, gu, dn, ne, nff, oe.data());
                const float sc = dscale.empty() ? 1.0f : dscale[(size_t)e];   // down_exps_s, llama-graph.cpp:2304
                for (int64_t o = 0; o < ne; ++o)
                    moe[(size_t)t * ne + o] += (oe[o] * sc) * wts[s];
            }
        }
        // post_ffw_norm_2 (gemma4.cpp:338-340), then mlp + moe (343)
        {
            const float* w2 = get((B + "post_ffw_norm_2.weight").c_str(), -1);
            std::vector<float> tmp((size_t)n_tokens * ne);
            for (int64_t t = 0; t < n_tokens; ++t)
                rms_norm(moe.data() + t * ne, tmp.data() + t * ne, w2, ne, eps);
            for (int64_t i = 0; i < n_tokens * ne; ++i) mlp[(size_t)i] += tmp[(size_t)i];
        }
    }

    // ---- the layer tail: post_ffw_norm (gemma4.cpp's ffn_post_norm field, GGUF name post_ffw_norm,
    // llama-arch.cpp:462) + residual + layer_output_scale ----
    {
        const float* wp = get((B + "post_ffw_norm.weight").c_str(), -1);
        std::vector<float> normed((size_t)n_tokens * ne);
        for (int64_t t = 0; t < n_tokens; ++t)
            rms_norm(mlp.data() + t * ne, normed.data() + t * ne, wp, ne, eps);
        for (int64_t t = 0; t < n_tokens * ne; ++t)
            mlp[(size_t)t] = normed[(size_t)t] + attn_out[(size_t)t];
        const float* os = get((B + "layer_output_scale.weight").c_str(), -1);
        if (os)
            for (int64_t i = 0; i < n_tokens * ne; ++i) mlp[(size_t)i] *= os[0];
        std::memcpy(x_out, mlp.data(), (size_t)n_tokens * ne * sizeof(float));
    }
}

}  // namespace strata::gemma4::ref
