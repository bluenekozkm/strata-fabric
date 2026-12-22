// tests/gemma4/host_reference_test.cpp - hand-vector tests for the Gemma 4 host scalar reference
// (include/strata/gemma4/host_reference.hpp): the ORACLE the GPU kernel tasks (007-011) are checked
// against.  No model load, no GPU: everything here is synthetic or hand-computed.
//
//   * per-op hand vectors: every op's expected values are computed independently in python f64
//     (the one-liner in each comment), never from any strata C++;
//   * dequant units: one hand-built block per quantised type the gemma4 file carries (Q8_0/Q5_0/
//     Q4_K/Q6_K) plus the f16/bf16/f32 passthroughs, cross-checked against artifact/dequant.hpp
//     (the transcription of ggml-quants.c: q8_0:553, q5_0:500, q4_K:1529 + get_scale_min_k4:880
//     with its q[j-0] quirk, q6_K:1939);
//   * block_forward: a tiny synthetic geometry - GQA ratio 2 (n_head 4, n_head_kv 2, so the
//     DIVISION mapping heads {0,1}->{kv0}, {2,3}->{kv1} is distinguishable from a modulo bug),
//     SWA window 3, one expert, RoPE with freq_factors on the full layer - against f64 python
//     expected values;
//   * the real-file check, gated: STRATA_GEMMA4_GGUF (the model) + STRATA_GEMMA4_DUMPS (the
//     task-002 dumps).  Either unset or absent -> a stated skip printing the env var's name.
//
// The synthetic block's geometry and weights are reproducible from the formulas in this file; the
// expected rows were computed by an independent f64 python transcription of the llama.cpp oracle
// graph (gemma4.cpp, llama-graph.cpp, ggml-cpu/ops.cpp) - not by any strata code.
//
//   build: cmake --build build-test --target gemma4_host_reference_test
//   run:   ./build-test/gemma4_host_reference_test            (synthetic only)
//          STRATA_GEMMA4_GGUF=<model.gguf> STRATA_GEMMA4_DUMPS=<dump dir>
//              ./build-test/gemma4_host_reference_test        (adds the real-file check)

#include "strata/gemma4/host_reference.hpp"
#include "strata/gemma4/geometry.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace ref = strata::gemma4::ref;

namespace {

int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-96s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

/// f64-vs-f32 comparison: relative tolerance, with an absolute floor for values near zero and
/// sign-aware infinity handling (f16's 0x7C00/0xFC00 are inf).
bool feq(double a, double b, double rel) {
    if (std::isnan(a) || std::isnan(b)) return false;
    if (std::isinf(a) || std::isinf(b)) return a == b;
    return std::fabs(a - b) <= rel * (std::fabs(b) + 1e-300) || std::fabs(a - b) < 1e-12;
}

// ============================================================================================
// per-op hand vectors (expected values: independent python f64, one-liners in the comments)
// ============================================================================================

void test_ops() {
    std::printf("per-op hand vectors\n");

    // rms_norm: y = x / sqrt(mean(x^2) + eps) [* w]; the sum of squares is accumulated in double,
    // mean/scale in f32 (ggml-cpu/ops.cpp:3924-3987).
    {   // python: x=[1,2,3,4]; s=sum(v*v for v in x); sc=1/sqrt(s/4+1e-6)  (f32-rounded)
        const float x[4] = {1, 2, 3, 4};
        float y[4];
        ref::rms_norm(x, y, nullptr, 4, 1e-6f);
        const double want[4] = {0.36514833569526672, 0.73029667139053345,
                                1.0954450070858002, 1.4605933427810669};
        bool ok = true;
        for (int i = 0; i < 4; ++i) ok &= feq(y[i], want[i], 1e-5);
        check(ok, "rms_norm unweighted [1,2,3,4] eps 1e-6");
    }
    {   // python: same x, w=[1,2,3,4]: y[i] = (x[i]*scale)*w[i]
        const float x[4] = {1, 2, 3, 4};
        const float w[4] = {1, 2, 3, 4};
        float y[4];
        ref::rms_norm(x, y, w, 4, 1e-6f);
        const double want[4] = {0.36514833569526672, 1.4605933427810669,
                                3.2863350212574005, 5.8423733711242676};
        bool ok = true;
        for (int i = 0; i < 4; ++i) ok &= feq(y[i], want[i], 1e-5);
        check(ok, "rms_norm weighted w=[1,2,3,4]");
    }
    {   // per-head: head0 = [1,2,3,4] w=[1,1,1,1] (the unweighted case); head1 = [2,0,2,0]
        // w=[1,0.5,1,0.5]: sum sq = 8, mean = 2, scale = 1/sqrt(2+1e-6); y = [2*sc*1, 0, 2*sc*1, 0]
        const float h0[4] = {1, 2, 3, 4}, w0[4] = {1, 1, 1, 1};
        const float h1[4] = {2, 0, 2, 0}, w1[4] = {1, 0.5f, 1, 0.5f};
        float y[8];
        ref::rms_norm(h0, y, w0, 4, 1e-6f);
        ref::rms_norm(h1, y + 4, w1, 4, 1e-6f);
        const double want[8] = {0.36514833569526672, 0.73029667139053345, 1.0954450070858002,
                                1.4605933427810669,
                                1.4142131805419922, 0, 1.4142131805419922, 0};
        bool ok = true;
        for (int i = 0; i < 8; ++i) ok &= feq(y[i], want[i], 1e-5);
        check(ok, "rms_norm per-head (q/k head norms use this shape)");
    }

    // gelu_tanh: 0.5*x*(1 + tanh(sqrt(2/pi)*x*(1 + 0.044715*x^2)))  (ggml-cpu/vec.h:968-970)
    {   // python: gelu(0)=0; gelu(1)=0.5*(1+tanh(0.7978845608028654*1.044715))=0.84119199060827676
        const double in[6] = {0, 1, -1, 10, -10, 0.5};
        const double want[6] = {0, 0.84119199060827676, -0.15880800939172329,
                                10, -0, 0.34571400982514394};
        bool ok = true;
        for (int i = 0; i < 6; ++i) ok &= feq(ref::gelu_tanh((float) in[i]), want[i], 1e-5);
        check(ok, "gelu_tanh 0/1/-1/10/-10/0.5 (the EXACT f32 formula, not the f16 table)");
    }

    // rope_apply: NEOX pairs (k, k + n_rot/2); angle_k = pos * base^(-2k/n_rot) / freq_factors[k];
    // theta accumulated in f32 (ggml-cpu/ops.cpp:5975-5989, 6076-6077, 6143, 6212).
    {   // python: pos 0 -> angle 0 -> identity
        float q[4] = {1, 2, 3, 4};
        ref::rope_apply(q, 4, 0, 1e4, nullptr);
        check(q[0] == 1 && q[1] == 2 && q[2] == 3 && q[3] == 4, "rope pos 0 is the identity");
    }
    {   // python: pos 1, base 1e4, n_rot 4 -> angles (1, 0.01); x=[1,2,3,4]:
        // y[0] = 1*cos(1) - 2*sin(1) = -1.9841106485555495; y[2] = 1*cos(0.01) - 2*sin(0.01) = ...
        float q[4] = {1, 2, 3, 4};
        ref::rope_apply(q, 4, 1, 1e4, nullptr);
        const double want[4] = {-1.9841106485555495, 1.9599006674966639,
                                2.4623779024123156, 4.0197996683349944};
        bool ok = true;
        for (int i = 0; i < 4; ++i) ok &= feq(q[i], want[i], 1e-5);
        check(ok, "rope pos 1 n_rot 4 base 1e4 (NEOX pairs (0,2),(1,3))");
    }
    {   // python: same but freq_factors=[2,1] -> angles (0.5, 0.01); the factors DIVIDE the angle
        // (ops.cpp:5981 theta/ff); y[0] = 1*cos(0.5) - 2*sin(0.5) = -0.56069405392223626
        const float ff[2] = {2.0f, 1.0f};
        float q[4] = {1, 2, 3, 4};
        ref::rope_apply(q, 4, 1, 1e4, ff);
        const double want[4] = {-0.56069405392223626, 1.9599006674966639,
                                3.1121732242753213, 4.0197996683349944};
        bool ok = true;
        for (int i = 0; i < 4; ++i) ok &= feq(q[i], want[i], 1e-5);
        check(ok, "rope pos 1 with freq_factors [2,1] (angle halved on pair 0)");
    }
    {   // python: pos 2, n_rot 2 -> ONE pair (0,1), angle 2; dims 2,3 are >= n_rot and UNTOUCHED
        // (ops.cpp:6221-6234); y[0] = 1*cos(2) - 2*sin(2) = -2.234741690198506
        float q[4] = {1, 2, 3, 4};
        ref::rope_apply(q, 2, 2, 1e4, nullptr);
        check(feq(q[0], -2.234741690198506, 1e-5) && feq(q[1], 0.077003753731396896, 1e-5) &&
                  q[2] == 3 && q[3] == 4,
              "rope n_rot 2 < n: dims >= n_rot untouched");
    }

    // softmax: max-subtract, exp, divide by the sum (ggml-cpu/ops.cpp:5584+)
    {   // python: e = exp([0,1,2]); p = e/sum(e)
        const float x[3] = {1, 2, 3};
        float y[3];
        ref::softmax(x, y, 3);
        const double want[3] = {0.090030573170380462, 0.24472847105479764, 0.66524095577482178};
        bool ok = true;
        for (int i = 0; i < 3; ++i) ok &= feq(y[i], want[i], 1e-5);
        check(ok, "softmax [1,2,3]");
    }

    // softmax_top8: softmax over ALL experts, keep the k largest DESC (ties by smaller index),
    // renormalise with the sum clamped to >= 2^-14 (llama-graph.cpp:2043, 2109, 2123, 2134-2148).
    {   // python: probs all 0.25; top-2 by (-p, index) -> ids [0,1]; renorm [0.25,0.25]/0.5
        const float x[4] = {1, 1, 1, 1};
        int32_t ids[2];
        float w[2];
        ref::softmax_top8(x, 4, 2, ids, w);
        check(ids[0] == 0 && ids[1] == 1 && feq(w[0], 0.5, 1e-5) && feq(w[1], 0.5, 1e-5),
              "softmax_top8 ties -> smaller index first, weights renormalised to 1");
    }
    {   // python: logits = [ln 0.5, ln 0.3, ln 0.2] -> softmax gives the probs [0.5,0.3,0.2] back
        // (exp(ln p) = p, and they sum to 1); top-2 -> ids [0,1]; renorm [0.5,0.3]/0.8 = [0.625, 0.375]
        const float x[3] = {(float) std::log(0.5), (float) std::log(0.3), (float) std::log(0.2)};
        int32_t ids[2];
        float w[2];
        ref::softmax_top8(x, 3, 2, ids, w);
        check(ids[0] == 0 && ids[1] == 1 && feq(w[0], 0.625, 1e-5) && feq(w[1], 0.375, 1e-5),
              "softmax_top8 renorm [0.5,0.3] -> [0.625, 0.375]");
    }
    {   // python: n_expert=3, k=8 -> kk=3; probs of [0,1,2]; ids DESC [2,1,0]; sum already 1
        const float x[3] = {0, 1, 2};
        int32_t ids[3];
        float w[3];
        ref::softmax_top8(x, 3, 8, ids, w);
        check(ids[0] == 2 && ids[1] == 1 && ids[2] == 0 &&
                  feq(w[0], 0.6652409557748219, 1e-5) && feq(w[1], 0.24472847105479767, 1e-5) &&
                  feq(w[2], 0.090030573170380476, 1e-5),
              "softmax_top8 k > n_expert -> all, sorted DESC");
    }
    // (the 2^-14 clamp itself is unreachable through softmax gating - the top-k sum of a softmax is
    // >= 1/n_expert >= 2^-14 for any n_expert <= 2^14 - it is kept for fidelity, llama-graph.cpp:2141)

    // expert_ffn: out = down @ (gelu(gate @ h) * (up @ h)), the fused gate_up split at row n_ff
    // (llama-graph.cpp:2183-2187, 2269)
    {   // python: h=[1,-1]; gate=[[1,0],[0,1]]; up=[[0,1],[1,0]]; down=[[1,1],[1,-1]]:
        // act = [gelu(1)*(-1), gelu(-1)*1] = [-0.84119199060827676, -0.15880800939172329];
        // out = [act0+act1, act0-act1] = [-1, -0.68238398121655353]
        //       (exactly -1: -gelu(1)+gelu(-1) = -tanh(sqrt(2/pi)*1.044715) - ... the identity
        //        gelu(x)+gelu(-x) = x for the tanh form is NOT what fires here; the sum simply is)
        const float h[2] = {1, -1};
        const float gu[8] = {1, 0, 0, 1, 0, 1, 1, 0};   // gate rows [1,0],[0,1]; up rows [0,1],[1,0]
        const float dn[4] = {1, 1, 1, -1};
        float out[2];
        ref::expert_ffn(h, gu, dn, 2, 2, out);
        check(feq(out[0], -1.0, 1e-5) && feq(out[1], -0.68238398121655353, 1e-5),
              "expert_ffn gelu(gate*h)*(up*h) -> down");
    }

    // tanh_softcap: cap * tanh(x / cap); cap <= 0 passes through (gemma4.cpp:426-430)
    {   // python: 30*tanh(x/30)
        check(feq(ref::tanh_softcap(0, 30), 0, 1e-5) &&
                  feq(ref::tanh_softcap(30, 30), 22.847824678672946, 1e-5) &&
                  feq(ref::tanh_softcap(-30, 30), -22.847824678672946, 1e-5) &&
                  feq(ref::tanh_softcap(100, 30), 29.92373902421512, 1e-5) &&
                  feq(ref::tanh_softcap(-100, 30), -29.92373902421512, 1e-5),
              "tanh_softcap 30*tanh(x/30)");
        check(ref::tanh_softcap(3.5f, 0) == 3.5f && ref::tanh_softcap(3.5f, -1) == 3.5f,
              "tanh_softcap cap <= 0 passes through");
    }

    // scale_embedding: row *= sqrt(n) (gemma4.cpp:164)
    {   // python: [1,2,3,4] * sqrt(4) = [2,4,6,8]
        float x[4] = {1, 2, 3, 4};
        ref::scale_embedding(x, 4);
        check(x[0] == 2 && x[1] == 4 && x[2] == 6 && x[3] == 8, "scale_embedding x sqrt(n)");
    }
}

// ============================================================================================
// dequant units: one hand-built block per type, expected values computed independently in python
// f64 from the block's own bytes (the byte layouts are the ones in artifact/dequant.hpp, which is
// the transcription of ggml-quants.c; the hand blocks use exactly-representable f16 scales)
// ============================================================================================

// Q8_0 (34 B: f16 d + 32 x int8 qs; y = qs * d, ggml-quants.c:553-567).  d = 0.5.
static const uint8_t kQ8Blk[] = {
    0x00, 0x38, 0x01, 0xFF, 0x7F, 0x80, 0x03, 0xFD, 0x00, 0x3F, 0xC0, 0x02, 0x0F, 0xF0, 0x64, 0x9C,
    0x7E, 0x81, 0x08, 0xF8, 0x01, 0xFF, 0x00, 0x00, 0x05, 0xFB, 0x07, 0xF9, 0x09, 0xF7, 0x0B, 0xF5,
    0x0D, 0xF3,
};
static const int kQ8Exp[] = {   // y*2 = qs (d = 0.5 -> y = qs/2 exact, so y*2 is the integer qs)
    1, -1, 127, -128, 3, -3, 0, 63, -64, 2, 15, -16, 100, -100, 126, -127,
    8, -8, 1, -1, 0, 0, 5, -5, 7, -7, 9, -9, 11, -11, 13, -13,
};

// Q5_0 (22 B: f16 d + uint32 qh + 16 x uint8 qs; the 5th bit lives in qh, ggml-quants.c:500-524).
// d = 2.0; qh bit 0 -> elem 0, bit 16 -> elem 16.
static const uint8_t kQ5Blk[] = {
    0x00, 0x40, 0x01, 0x00, 0x01, 0x00, 0x1F, 0x23, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
};
static const int kQ5Exp[] = {   // (x - 16) * d, exact
    30, -26, -32, -32, -32, -32, -32, -32, -32, -32, -32, -32, -32, -32, -32, -32,
    2, -28, -32, -32, -32, -32, -32, -32, -32, -32, -32, -32, -32, -32, -32, -32,
};

// Q4_K (144 B: f16 d + f16 dmin + 12 scale bytes + 128 qs; ggml-quants.c:1529-1551,
// get_scale_min_k4:880-887 WITH the q[j-0] quirk).  d = dmin = 1 -> every expected value an exact
// integer.  The 12 scale bytes give the 8 (sc, m) pairs [(34,17),(5,9),(10,11),(12,13),(23,16),
// (16,27),(3,0),(15,0)].
static const uint8_t kQ4Blk[] = {
    0x00, 0x3C, 0x00, 0x3C, 0x62, 0x45, 0x0A, 0x0C, 0x51, 0x49, 0x0B, 0x0D, 0x07, 0xB0, 0x03, 0x0F,
    0x00, 0x51, 0xA2, 0xF3, 0x44, 0x95, 0xE6, 0x37, 0x88, 0xD9, 0x2A, 0x7B, 0xCC, 0x1D, 0x6E, 0xBF,
    0x00, 0x51, 0xA2, 0xF3, 0x44, 0x95, 0xE6, 0x37, 0x88, 0xD9, 0x2A, 0x7B, 0xCC, 0x1D, 0x6E, 0xBF,
    0x00, 0x51, 0xA2, 0xF3, 0x44, 0x95, 0xE6, 0x37, 0x88, 0xD9, 0x2A, 0x7B, 0xCC, 0x1D, 0x6E, 0xBF,
    0x00, 0x51, 0xA2, 0xF3, 0x44, 0x95, 0xE6, 0x37, 0x88, 0xD9, 0x2A, 0x7B, 0xCC, 0x1D, 0x6E, 0xBF,
    0x00, 0x51, 0xA2, 0xF3, 0x44, 0x95, 0xE6, 0x37, 0x88, 0xD9, 0x2A, 0x7B, 0xCC, 0x1D, 0x6E, 0xBF,
    0x00, 0x51, 0xA2, 0xF3, 0x44, 0x95, 0xE6, 0x37, 0x88, 0xD9, 0x2A, 0x7B, 0xCC, 0x1D, 0x6E, 0xBF,
    0x00, 0x51, 0xA2, 0xF3, 0x44, 0x95, 0xE6, 0x37, 0x88, 0xD9, 0x2A, 0x7B, 0xCC, 0x1D, 0x6E, 0xBF,
    0x00, 0x51, 0xA2, 0xF3, 0x44, 0x95, 0xE6, 0x37, 0x88, 0xD9, 0x2A, 0x7B, 0xCC, 0x1D, 0x6E, 0xBF,
};
static const int kQ4Exp[] = {   // d*sc*(q&0xF) - dmin*m  (lower nibble) /  d*sc*(q>>4) - dmin*m (upper)
    -17, 17, 51, 85, 119, 153, 187, 221, 255, 289, 323, 357, 391, 425, 459, 493,
    -17, 17, 51, 85, 119, 153, 187, 221, 255, 289, 323, 357, 391, 425, 459, 493,
    -9, 16, 41, 66, 11, 36, 61, 6, 31, 56, 1, 26, 51, -4, 21, 46,
    -9, 16, 41, 66, 11, 36, 61, 6, 31, 56, 1, 26, 51, -4, 21, 46,
    -11, -1, 9, 19, 29, 39, 49, 59, 69, 79, 89, 99, 109, 119, 129, 139,
    -11, -1, 9, 19, 29, 39, 49, 59, 69, 79, 89, 99, 109, 119, 129, 139,
    -13, 47, 107, 167, 35, 95, 155, 23, 83, 143, 11, 71, 131, -1, 59, 119,
    -13, 47, 107, 167, 35, 95, 155, 23, 83, 143, 11, 71, 131, -1, 59, 119,
    -16, 7, 30, 53, 76, 99, 122, 145, 168, 191, 214, 237, 260, 283, 306, 329,
    -16, 7, 30, 53, 76, 99, 122, 145, 168, 191, 214, 237, 260, 283, 306, 329,
    -27, 53, 133, 213, 37, 117, 197, 21, 101, 181, 5, 85, 165, -11, 69, 149,
    -27, 53, 133, 213, 37, 117, 197, 21, 101, 181, 5, 85, 165, -11, 69, 149,
    0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42, 45,
    0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42, 45,
    0, 75, 150, 225, 60, 135, 210, 45, 120, 195, 30, 105, 180, 15, 90, 165,
    0, 75, 150, 225, 60, 135, 210, 45, 120, 195, 30, 105, 180, 15, 90, 165,
};

// Q6_K (210 B: 128 ql + 64 qh + 16 int8 sc + f16 d LAST at offset 208; ggml-quants.c:1939-1990).
// d = 0.25; the 16 sub-scales are [1,-2,3,4,-5,6,7,-8,8,-9,10,11,-12,13,14,-15]; ql = ((l*7)&0xF)
// | (((l*3)&0xF)<<4) x8, qh = [00,5D,AAF7] x16 (the pattern repeats, so the two 128-element halves
// differ only through the scale pointer, which advances by 8 per half).  Expected values are
// multiples of 0.25 -> embedded x4 as ints.
static const uint8_t kQ6Blk[] = {
    0x00, 0x37, 0x6E, 0x95, 0xCC, 0xF3, 0x2A, 0x51, 0x88, 0xBF, 0xE6, 0x1D, 0x44, 0x7B, 0xA2, 0xD9,
    0x00, 0x37, 0x6E, 0x95, 0xCC, 0xF3, 0x2A, 0x51, 0x88, 0xBF, 0xE6, 0x1D, 0x44, 0x7B, 0xA2, 0xD9,
    0x00, 0x37, 0x6E, 0x95, 0xCC, 0xF3, 0x2A, 0x51, 0x88, 0xBF, 0xE6, 0x1D, 0x44, 0x7B, 0xA2, 0xD9,
    0x00, 0x37, 0x6E, 0x95, 0xCC, 0xF3, 0x2A, 0x51, 0x88, 0xBF, 0xE6, 0x1D, 0x44, 0x7B, 0xA2, 0xD9,
    0x00, 0x37, 0x6E, 0x95, 0xCC, 0xF3, 0x2A, 0x51, 0x88, 0xBF, 0xE6, 0x1D, 0x44, 0x7B, 0xA2, 0xD9,
    0x00, 0x37, 0x6E, 0x95, 0xCC, 0xF3, 0x2A, 0x51, 0x88, 0xBF, 0xE6, 0x1D, 0x44, 0x7B, 0xA2, 0xD9,
    0x00, 0x37, 0x6E, 0x95, 0xCC, 0xF3, 0x2A, 0x51, 0x88, 0xBF, 0xE6, 0x1D, 0x44, 0x7B, 0xA2, 0xD9,
    0x00, 0x37, 0x6E, 0x95, 0xCC, 0xF3, 0x2A, 0x51, 0x88, 0xBF, 0xE6, 0x1D, 0x44, 0x7B, 0xA2, 0xD9,
    0x00, 0x5D, 0xAA, 0xF7, 0x00, 0x5D, 0xAA, 0xF7, 0x00, 0x5D, 0xAA, 0xF7, 0x00, 0x5D, 0xAA, 0xF7,
    0x00, 0x5D, 0xAA, 0xF7, 0x00, 0x5D, 0xAA, 0xF7, 0x00, 0x5D, 0xAA, 0xF7, 0x00, 0x5D, 0xAA, 0xF7,
    0x00, 0x5D, 0xAA, 0xF7, 0x00, 0x5D, 0xAA, 0xF7, 0x00, 0x5D, 0xAA, 0xF7, 0x00, 0x5D, 0xAA, 0xF7,
    0x00, 0x5D, 0xAA, 0xF7, 0x00, 0x5D, 0xAA, 0xF7, 0x00, 0x5D, 0xAA, 0xF7, 0x00, 0x5D, 0xAA, 0xF7,
    0x01, 0xFE, 0x03, 0x04, 0xFB, 0x06, 0x07, 0xF8, 0x08, 0xF7, 0x0A, 0x0B, 0xF4, 0x0D, 0x0E, 0xF1,
    0x00, 0x34,
};
static const int kQ6Exp4[] = {   // y x4 = 4 * d * sc * q  (d = 0.25 -> exact).  Rows 0-7 use
    // sc[0..7], rows 8-15 use sc[8..15]: the block is processed in two 128-element halves and the
    // scale pointer advances by 8 per half (ggml-quants.c:1939-1965, `sc += 8`).
    -32, -9, 14, 21, -20, -13, 10, 17, -24, -1, 6, 29, -28, -5, 2, 25,
    64, 18, -28, -42, 40, 26, -20, -34, 48, 2, -12, -58, 56, 10, -4, -50,
    -96, 69, 42, -33, -60, 57, 30, -45, -72, 93, 18, -9, -84, 81, 6, -21,
    -128, 92, 56, -44, -80, 76, 40, -60, -96, 124, 24, -12, -112, 108, 8, -28,
    160, 65, -30, -125, 100, 5, -10, -105, 120, 25, -70, -85, 140, 45, -50, -145,
    -192, -78, 36, 150, -120, -6, 12, 126, -144, -30, 84, 102, -168, -54, 60, 174,
    -224, -91, 42, 175, -140, -7, 14, 147, -168, -35, 98, 119, -196, -63, 70, 203,
    256, 104, -48, -200, 160, 8, -16, -168, 192, 40, -112, -136, 224, 72, -80, -232,
    -256, -72, 112, 168, -160, -104, 80, 136, -192, -8, 48, 232, -224, -40, 16, 200,
    288, 81, -126, -189, 180, 117, -90, -153, 216, 9, -54, -261, 252, 45, -18, -225,
    -320, 230, 140, -110, -200, 190, 100, -150, -240, 310, 60, -30, -280, 270, 20, -70,
    -352, 253, 154, -121, -220, 209, 110, -165, -264, 341, 66, -33, -308, 297, 22, -77,
    384, 156, -72, -300, 240, 12, -24, -252, 288, 60, -168, -204, 336, 108, -120, -348,
    -416, -169, 78, 325, -260, -13, 26, 273, -312, -65, 182, 221, -364, -117, 130, 377,
    -448, -182, 84, 350, -280, -14, 28, 294, -336, -70, 196, 238, -392, -126, 140, 406,
    480, 195, -90, -375, 300, 15, -30, -315, 360, 75, -210, -255, 420, 135, -150, -435,
};

void test_dequant() {
    std::printf("dequant units (hand blocks, exact expected values)\n");
    {
        float y[32];
        ref::dequant_range(ref::kTypeQ8_0, kQ8Blk, 0, y, 32);
        bool ok = true;
        for (int i = 0; i < 32; ++i) ok &= (y[i] * 2.0f == (float) kQ8Exp[i]);
        check(ok, "Q8_0: y = qs * d (d = 0.5)");
    }
    {
        float y[32];
        ref::dequant_range(ref::kTypeQ5_0, kQ5Blk, 0, y, 32);
        bool ok = true;
        for (int i = 0; i < 32; ++i) ok &= (y[i] == (float) kQ5Exp[i]);
        check(ok, "Q5_0: the 5th bit from qh, (x - 16) * d (d = 2.0)");
    }
    {
        float y[256];
        ref::dequant_range(ref::kTypeQ4_K, kQ4Blk, 0, y, 256);
        bool ok = true;
        for (int i = 0; i < 256; ++i) ok &= (y[i] == (float) kQ4Exp[i]);
        check(ok, "Q4_K: per-32 (sc, m) pairs, both nibbles, the q[j-0] quirk included");
    }
    {
        float y[256];
        ref::dequant_range(ref::kTypeQ6_K, kQ6Blk, 0, y, 256);
        bool ok = true;
        for (int i = 0; i < 256; ++i) ok &= (y[i] * 4.0f == (float) kQ6Exp4[i]);
        check(ok, "Q6_K: 6-bit quants, -32, per-32 sub-scales, d LAST (d = 0.25)");
    }
    {   // f16 passthrough: 0x3C00=1, 0xC000=-2, 0x0000=0, 0x7C00=+inf, 0x0001=2^-24,
        // 0x3555=0.333251953125, 0xFC00=-inf, 0x7BFF=65504 (max finite)
        const uint16_t bits[8] = {0x3C00, 0xC000, 0x0000, 0x7C00, 0x0001, 0x3555, 0xFC00, 0x7BFF};
        uint8_t data[16];
        std::memcpy(data, bits, sizeof bits);
        float y[8];
        ref::dequant_range(ref::kTypeF16, data, 0, y, 8);
        const double want[8] = {1, -2, 0, INFINITY, 5.9604644775390625e-08,
                                0.333251953125, -INFINITY, 65504};
        bool ok = true;
        for (int i = 0; i < 8; ++i) ok &= feq(y[i], want[i], 0);
        check(ok, "F16 passthrough (incl. inf and subnormal)");
    }
    {   // bf16 passthrough: the top 16 bits of the f32
        const uint16_t bits[4] = {0x3F80, 0xC000, 0x4000, 0x0000};
        uint8_t data[8];
        std::memcpy(data, bits, sizeof bits);
        float y[4];
        ref::dequant_range(ref::kTypeBF16, data, 0, y, 4);
        check(y[0] == 1.0f && y[1] == -2.0f && y[2] == 2.0f && y[3] == 0.0f, "BF16 passthrough");
    }
    {   // f32 passthrough
        const float x[4] = {1.5f, -2.25f, 0.0f, 1e30f};
        uint8_t data[16];
        std::memcpy(data, x, sizeof x);
        float y[4];
        ref::dequant_range(ref::kTypeF32, data, 0, y, 4);
        bool ok = true;
        for (int i = 0; i < 4; ++i) ok &= (y[i] == x[i]);
        check(ok, "F32 passthrough");
    }
    {   // dequant_transposed: a 2D [dim0=2, dim1=3] F32 tensor.  GGUF stores dim0 contiguous, so
        // element (c, r) of the [in=2][out=3] tensor sits at linear c + 2*r, and the reference's
        // [out][in] row-major out[r*2 + c] = element(c, r) reads the SAME linear data: the layout
        // conversion is free, and the function's real work is the expert-slab offset (below).
        const float x[6] = {1, 2, 3, 4, 5, 6};   // (0,0)=1 (1,0)=2 (0,1)=3 (1,1)=4 (0,2)=5 (1,2)=6
        uint8_t data[24];
        std::memcpy(data, x, sizeof x);
        float y[6];
        ref::dequant_transposed(ref::kTypeF32, data, 2, 3, y, -1);
        bool same = true;
        for (int i = 0; i < 6; ++i) same &= (y[i] == x[i]);
        check(same, "dequant_transposed: [in][out] dim0-contiguous == [out][in] row-major");
    }
    {   // the expert-slab offset: a 3D [dim0=2, dim1=2, n_expert=2] F32 tensor; expert 1's slab is
        // the second dim0*dim1 elements, laid out [dim1][dim0] row-major
        const float x[8] = {1, 2, 3, 4, 5, 6, 7, 8};   // expert 0: (0,0)=1 (1,0)=2 (0,1)=3 (1,1)=4
        uint8_t data[32];
        std::memcpy(data, x, sizeof x);
        float y[4];
        ref::dequant_transposed(ref::kTypeF32, data, 2, 2, y, 1);
        check(y[0] == 5 && y[1] == 6 && y[2] == 7 && y[3] == 8,
              "dequant_transposed: expert 1 slab = elements [4,8), row-major [out][in]");
    }
}

// ============================================================================================
// block_forward: the tiny synthetic geometry against f64 python expected values
// ============================================================================================

// The synthetic weight formula, shared with the python oracle: w(i, j) = (((i*3 + j*5) % 9) - 4) * 0.125
double swt(int i, int j) { return (double) (((i * 3 + j * 5) % 9) - 4) * 0.125; }

// row-major [nout][nin]: row o, col i = w(o + salt, i)
std::vector<float> smat(int64_t nout, int64_t nin, int salt) {
    std::vector<float> m((size_t) (nout * nin));
    for (int64_t o = 0; o < nout; ++o)
        for (int64_t i = 0; i < nin; ++i) m[(size_t) (o * nin + i)] = (float) swt(o + salt, i);
    return m;
}

// w(i + salt, 0) for i in [0, n)
std::vector<float> svec(int64_t n, int salt) {
    std::vector<float> v((size_t) n);
    for (int64_t i = 0; i < n; ++i) v[(size_t) i] = (float) swt(i + salt, 0);
    return v;
}

// The synthetic registry: key = tensor name (expert slabs carry "#<expert>"), value = the
// row-major [out][in] f32 data.  Pointers stay valid for the whole test (the map is never mutated
// while block_forward runs), which the TensorGetter contract allows.
std::map<std::string, std::vector<float>> g_synth;

void build_synth() {
    g_synth.clear();
    for (int L = 0; L < 2; ++L) {
        const int b = L * 100;   // the per-layer salt, as in the python oracle
        const std::string B = "blk." + std::to_string(L) + ".";
        g_synth[B + "attn_norm.weight"] = svec(8, b);
        g_synth[B + "attn_q.weight"] = smat(16, 8, b + 1);        // n_head*head_dim = 4*4
        g_synth[B + "attn_q_norm.weight"] = svec(4, b + 2);
        g_synth[B + "attn_k.weight"] = smat(8, 8, b + 3);         // n_head_kv*head_dim = 2*4
        g_synth[B + "attn_k_norm.weight"] = svec(4, b + 4);
        if (L == 0) g_synth[B + "attn_v.weight"] = smat(8, 8, b + 5);   // SWA layer carries attn_v
        g_synth[B + "attn_output.weight"] = smat(8, 16, b + 6);
        g_synth[B + "post_attention_norm.weight"] = svec(8, b + 7);
        g_synth[B + "ffn_norm.weight"] = svec(8, b + 8);
        g_synth[B + "ffn_gate.weight"] = smat(4, 8, b + 9);
        g_synth[B + "ffn_up.weight"] = smat(4, 8, b + 10);
        g_synth[B + "ffn_down.weight"] = smat(8, 4, b + 11);
        g_synth[B + "post_ffw_norm_1.weight"] = svec(8, b + 12);
        g_synth[B + "pre_ffw_norm_2.weight"] = svec(8, b + 13);
        g_synth[B + "ffn_gate_inp.weight"] = smat(1, 8, b + 14);  // [n_expert=1][n_embd=8]
        g_synth[B + "ffn_gate_inp.scale"] = svec(8, b + 15);
        // the expert slabs: expert 0 -> salt b + 2000*0 / b + 3000*0 = b (the python oracle's salts)
        g_synth[B + "ffn_gate_up_exps.weight#0"] = smat(8, 8, b);   // [2*n_ff=8][n_embd=8]
        g_synth[B + "ffn_down_exps.weight#0"] = smat(8, 4, b);      // [n_embd=8][n_ff=4]
        g_synth[B + "ffn_down_exps.scale"] = svec(1, b + 16);       // -0.125 (L0) / 0.25 (L1)
        g_synth[B + "post_ffw_norm_2.weight"] = svec(8, b + 17);
        g_synth[B + "post_ffw_norm.weight"] = svec(8, b + 18);      // the tail norm (GGUF naming)
        g_synth[B + "layer_output_scale.weight"] = svec(1, b + 19);
    }
    g_synth["rope_freqs.weight"] = {2.0f, 1.0f};   // the GLOBAL factors, full layer only
}

const float* synth_get(const std::string& name, int64_t expert) {
    auto it = g_synth.find(expert >= 0 ? name + "#" + std::to_string(expert) : name);
    return it == g_synth.end() ? nullptr : it->second.data();
}

// token t: x[i] = (((t*3 + i*5) % 7) - 3) * 0.25
std::vector<float> xtok(int t) {
    std::vector<float> x(8);
    for (int i = 0; i < 8; ++i) x[(size_t) i] = (float) ((((t * 3 + i * 5) % 7) - 3) * 0.25);
    return x;
}

// The expected rows: f64 python (the independent oracle transcription), gate 1e-4 relative.
const double kExpL0_1[8] = {0.14987093147155989, -0.03100813496774963, -0.067923967769202384,
                            0.11862093147155989, -0.06225813496774963, -0.09917396776920237,
                            0.087370931471559887, 0.12524186503225038};
const double kExpL1_1[8] = {0.13515080699770665, -0.014289949752929866, 0.15751270216623442,
                            0.12733830699770665, -0.022102449752929867, 0.14970020216623442,
                            0.11952580699770665, 0.024772550247070136};
const double kExpL0_5[5][8] = {
    {0.14987093147155989, -0.03100813496774963, -0.067923967769202384, 0.11862093147155989,
     -0.06225813496774963, -0.09917396776920237, 0.087370931471559887, 0.12524186503225038},
    {-0.012840925911117115, 0.10226614572454704, -0.052955525108273747, -0.044090925911117115,
     0.071016145724547036, 0.13454447489172625, -0.075340925911117115, 0.039766145724547036},
    {0.015990808699492473, -0.0037320816266241614, -0.0014129168631462768, 0.20349080869949249,
     -0.03498208162662416, -0.032662916863146277, 0.17224080869949249, -0.066232081626624154},
    {0.043823606815554236, 0.098787899587306702, -0.065545333553659019, 0.012573606815554242,
     0.067537899587306702, -0.096795333553659019, -0.018676393184445757, 0.036287899587306709},
    {-0.12356593666896173, -0.017574020534162082, 0.098012132579819042, -0.15481593666896173,
     -0.048824020534162085, 0.066762132579819042, 0.032684063331038266, -0.080074020534162085},
};
const double kExpL1_5[5][8] = {
    {0.13515080699770665, -0.014289949752929866, 0.15751270216623442, 0.12733830699770665,
     -0.022102449752929867, 0.14970020216623442, 0.11952580699770665, 0.024772550247070136},
    {0.0045025354804412278, 0.0072362160923979332, 0.1496412256063582, -0.0033099645195587722,
     -0.00057628390760206677, 0.1965162256063582, -0.011122464519558773, -0.0083887839076020668},
    {-0.028806343619428514, 0.035043993911242896, 0.0019210732381265763, 0.018068656380571486,
     0.027231493911242896, -0.0058914267618734237, 0.010256156380571486, 0.019418993911242896},
    {0.029341018190234117, 0.18421532515065206, 0.19469720013652372, 0.021528518190234124,
     0.17640282515065206, 0.18688470013652372, 0.013716018190234124, 0.16859032515065206},
    {-0.083964684568052131, 0.14450756923194505, 0.20884973471122126, -0.091777184568052131,
     0.13669506923194505, 0.20103723471122126, -0.044902184568052131, 0.12888256923194505},
};

void test_block() {
    std::printf("block_forward (tiny synthetic geometry vs f64 python)\n");
    build_synth();

    strata::gemma4::Gemma4Geometry geo;
    geo.n_embd = 8;
    geo.n_layers = 2;
    geo.n_head = 4;                       // SCALAR: both layers share it
    geo.n_head_kv = {2, 2};               // GQA ratio 2 -> DIVISION heads {0,1}->{kv0}, {2,3}->{kv1}
    geo.head_dim = {4, 4};
    geo.n_rot = {4, 4};
    geo.is_swa = {true, false};           // layer 0 SWA (base 1e4, carries attn_v), layer 1 full
    geo.rope_base = {1e4, 1e6};
    geo.sliding_window = 3;
    geo.rms_eps = 1e-6;
    geo.n_expert = 1;
    geo.n_expert_used = 1;
    geo.n_ff_dense = 4;
    geo.n_ff_exp = 4;
    geo.final_logit_softcap = 30.0;
    geo.has_rope_freqs = true;

    // Per-ROW relative L2 (the same metric the real-file check uses): a per-element relative metric
    // would explode on the rows' near-zero elements (f32-vs-f64 noise of ~1e-7 absolute on a ~1e-3
    // element reads as ~1e-4 relative), while the row L2 dilutes it the way the dump comparison does.
    double worst = 0.0;
    auto cmp = [&](const float* got, const double* want) {
        double num = 0.0, den = 0.0;
        for (int i = 0; i < 8; ++i) {
            num += ((double) got[i] - want[i]) * ((double) got[i] - want[i]);
            den += want[i] * want[i];
        }
        worst = std::max(worst, std::sqrt(num) / (std::sqrt(den) + 1e-12));
    };

    // 1 token through layer 0 (SWA), then layer 1 (full) on its output
    std::vector<float> o1(8), o1b(8);
    {
        const std::vector<float> x = xtok(0);
        ref::block_forward(geo, 0, 1, x.data(), o1.data(), synth_get);
        ref::block_forward(geo, 1, 1, o1.data(), o1b.data(), synth_get);
        cmp(o1.data(), kExpL0_1);
        cmp(o1b.data(), kExpL1_1);
        check(true, "1 token: layer 0 (SWA) + layer 1 (full) computed");
    }
    // 5 tokens through layer 0: row 0 must equal the 1-token row BITWISE (causality - row 0's whole
    // computation touches only row 0), the SWA window (3) must bind rows 3, 4, and layer 1 then
    // runs on those outputs
    {
        std::vector<float> x(5 * 8), l0(5 * 8), l1(5 * 8);
        for (int t = 0; t < 5; ++t) {
            const std::vector<float> xt = xtok(t);
            std::copy(xt.begin(), xt.end(), x.begin() + t * 8);
        }
        ref::block_forward(geo, 0, 5, x.data(), l0.data(), synth_get);
        ref::block_forward(geo, 1, 5, l0.data(), l1.data(), synth_get);
        for (int t = 0; t < 5; ++t) {
            cmp(l0.data() + t * 8, kExpL0_5[t]);
            cmp(l1.data() + t * 8, kExpL1_5[t]);
        }
        bool causal = true;
        for (int i = 0; i < 8; ++i) causal &= (l0[(size_t) i] == o1[(size_t) i]);
        check(causal, "5 tokens: row 0 == the 1-token row, bitwise (causality)");
    }
    check(worst <= 1e-4, "block_forward within 1e-4 per-row relative L2 of the f64 oracle");
    std::printf("  block_forward measured max per-row relative L2: %.3e (gate 1e-4)\n", worst);
}

// ============================================================================================
// the real file, when STRATA_GEMMA4_GGUF and STRATA_GEMMA4_DUMPS both point at one
// ============================================================================================

// The real-file getter: dequantises ONE tensor at a time out of the mmapped GGUF into a scratch
// (the >5 GB rule).  Whole tensors share one scratch (block_forward consumes each result before
// its next fetch); the two expert-slab roles get their own (gate_up and down are held together
// for one slot).  It NEVER dequantises a whole 3D expert tensor.
const strata::GgufFile* g_real = nullptr;
std::vector<float> g_whole;
std::vector<float> g_slab_gu;
std::vector<float> g_slab_dn;

const float* real_get(const std::string& name, int64_t expert) {
    const strata::TensorInfo* ti = g_real->find(name);
    if (!ti) return nullptr;   // absent: attn_v on a full layer, ffn_gate_inp on a non-MoE layer
    const uint8_t* data = g_real->tensor_data(*ti);
    if (expert < 0) {
        const int64_t n = (int64_t) ti->elements();
        if ((int64_t) g_whole.size() < n) g_whole.resize((size_t) n);
        if (ti->shape.size() == 1)
            ref::dequant_range(ti->type, data, 0, g_whole.data(), n);
        else {
            if (ti->shape.size() != 2)
                throw std::runtime_error("real_get: whole 3D tensor " + name +
                                         " refused (>5 GB rule: ask for one expert slab)");
            ref::dequant_transposed(ti->type, data, (int64_t) ti->shape[0], (int64_t) ti->shape[1],
                                    g_whole.data(), -1);
        }
        return g_whole.data();
    }
    // an expert slab: [dim0, dim1, n_expert] -> row-major [dim1][dim0]
    std::vector<float>& buf = name.find("gate_up") != std::string::npos ? g_slab_gu : g_slab_dn;
    const int64_t slab = (int64_t) ti->shape[0] * (int64_t) ti->shape[1];
    if ((int64_t) buf.size() < slab) buf.resize((size_t) slab);
    ref::dequant_transposed(ti->type, data, (int64_t) ti->shape[0], (int64_t) ti->shape[1],
                            buf.data(), expert);
    return buf.data();
}

/// Per-row relative L2 error of one block_forward output against the dump's rows.
double row_rel_err(const std::vector<float>& got, const std::vector<float>& dump, int64_t layer,
                   int64_t P, int64_t ne, int64_t nl) {
    double worst = 0.0;
    for (int64_t t = 0; t < P; ++t) {
        const float* a = got.data() + (size_t) t * ne;
        const float* b = dump.data() + ((size_t) t * (size_t) nl + (size_t) layer) * (size_t) ne;
        double num = 0.0, den = 0.0;
        for (int64_t i = 0; i < ne; ++i) {
            num += (double) (a[i] - b[i]) * (double) (a[i] - b[i]);
            den += (double) b[i] * (double) b[i];
        }
        worst = std::max(worst, std::sqrt(num) / (std::sqrt(den) + 1e-12));
    }
    return worst;
}

void test_real_file() {
    std::printf("real-file check (gated)\n");
    const char* gguf_env = std::getenv("STRATA_GEMMA4_GGUF");
    const char* dumps_env = std::getenv("STRATA_GEMMA4_DUMPS");
    if (!gguf_env || !*gguf_env) {
        std::printf("  real-file check: SKIPPED - set STRATA_GEMMA4_GGUF to a gemma4 main GGUF "
                    "to run it\n");
        return;
    }
    if (!fs::exists(gguf_env)) {
        std::printf("  real-file check: SKIPPED - STRATA_GEMMA4_GGUF (%s) does not exist\n",
                    gguf_env);
        return;
    }
    if (!dumps_env || !*dumps_env) {
        std::printf("  real-file check: SKIPPED - set STRATA_GEMMA4_DUMPS to the task-002 dump "
                    "directory to run it\n");
        return;
    }
    if (!fs::is_directory(dumps_env)) {
        std::printf("  real-file check: SKIPPED - STRATA_GEMMA4_DUMPS (%s) is not a directory\n",
                    dumps_env);
        return;
    }
    // the first *.layers with a matching *.stdout (sorted, for determinism)
    std::vector<fs::path> cands;
    for (const auto& e : fs::directory_iterator(dumps_env))
        if (e.path().extension() == ".layers") cands.push_back(e.path());
    std::sort(cands.begin(), cands.end());
    fs::path layers_path;
    for (const auto& c : cands) {
        fs::path sp = c;
        sp.replace_extension(".stdout");
        if (fs::exists(sp)) {
            layers_path = c;
            break;
        }
    }
    if (layers_path.empty()) {
        std::printf("  real-file check: SKIPPED - no <name>.layers + <name>.stdout pair in %s\n",
                    dumps_env);
        return;
    }

    strata::GgufFile g(gguf_env);
    strata::gemma4::Gemma4Geometry geo;
    const std::string e = strata::gemma4::geometry_from_gguf_gemma4(g, geo);
    check(e.empty(), "real file: geometry reads" + (e.empty() ? std::string() : ": " + e));
    if (!e.empty()) return;
    // has_rope_freqs is not metadata: the tensor directory decides (layout.hpp's rule)
    if (g.find("rope_freqs.weight")) geo.has_rope_freqs = true;

    // the dump: prompt ids from <name>.stdout line 1, layer rows from <name>.layers
    std::ifstream sf(layers_path.string().substr(0, layers_path.string().size() - 7) + ".stdout",
                     std::ios::binary);
    std::string line;
    std::getline(sf, line);
    std::vector<int64_t> ids;
    {
        std::istringstream ss(line);
        std::string kw;
        ss >> kw;   // "prompt:"
        int64_t id;
        while (ss >> id) ids.push_back(id);
    }
    const int64_t P = (int64_t) ids.size();
    check(P > 0, "real file: the dump's prompt line carries ids");
    if (P <= 0) return;

    std::ifstream lf(layers_path, std::ios::binary);
    std::vector<float> dump((size_t) P * (size_t) geo.n_layers * (size_t) geo.n_embd);
    lf.read(reinterpret_cast<char*>(dump.data()),
            static_cast<std::streamsize>(dump.size() * sizeof(float)));
    check(static_cast<int64_t>(lf.gcount()) ==
              static_cast<int64_t>(dump.size() * sizeof(float)),
          "real file: .layers holds P * n_layers * n_embd floats (token-major)");
    if (static_cast<int64_t>(lf.gcount()) !=
        static_cast<int64_t>(dump.size() * sizeof(float)))
        return;

    g_real = &g;

    // layer 0 (SWA): input = token_embd rows * sqrt(n_embd); compare against dump rows [t][0]
    const strata::TensorInfo* te = g.find("token_embd.weight");
    check(te != nullptr, "real file: token_embd.weight exists");
    if (!te) return;
    std::vector<float> x0((size_t) P * (size_t) geo.n_embd);
    for (int64_t t = 0; t < P; ++t)
        ref::dequant_range(te->type, g.tensor_data(*te), ids[(size_t) t] * geo.n_embd,
                           x0.data() + (size_t) t * (size_t) geo.n_embd, geo.n_embd);
    for (int64_t t = 0; t < P; ++t) ref::scale_embedding(x0.data() + (size_t) t * (size_t) geo.n_embd, geo.n_embd);

    std::vector<float> out0((size_t) P * (size_t) geo.n_embd);
    ref::block_forward(geo, 0, P, x0.data(), out0.data(), real_get);
    const double err0 = row_rel_err(out0, dump, 0, P, geo.n_embd, geo.n_layers);

    // layer 5 (full): input = the dump's OWN layer-4 rows (each layer is checked against the
    // oracle with its true input; layers 1-4 are llama.cpp's, not ours); compare [t][5]
    std::vector<float> in5((size_t) P * (size_t) geo.n_embd);
    for (int64_t t = 0; t < P; ++t)
        std::memcpy(in5.data() + (size_t) t * (size_t) geo.n_embd,
                    dump.data() + ((size_t) t * (size_t) geo.n_layers + 4) * (size_t) geo.n_embd,
                    (size_t) geo.n_embd * sizeof(float));
    std::vector<float> out5((size_t) P * (size_t) geo.n_embd);
    ref::block_forward(geo, 5, P, in5.data(), out5.data(), real_get);
    const double err5 = row_rel_err(out5, dump, 5, P, geo.n_embd, geo.n_layers);

    // The dumps ran llama.cpp's CPU path, which diverges from this reference in three known ways:
    // Q8_K activation quantisation in every mul_mat (~1e-3 relative), the f16 GELU table
    // (~1e-3 on FFN intermediates, up to ~2e-2 on a layer output - see the reference header), and
    // the f16 KV cache (~5e-4).  Measured worst per-row values on the 26B Q4_K_M reference dumps:
    // layer 0 1.6e-2, layer 5 4.5e-2.  The gate is 1e-1 per-row relative L2: ~2x the measured
    // envelope, still ~14x below what a wrong-input construction bug produces (embedding the
    // position index instead of the prompt ids measured 1.4 at layer 0).  The measured number is
    // printed for a human.
    std::printf("  real-file check: %s, %ld tokens - layer 0 max per-row rel err %.3e, "
                "layer 5 %.3e (gate 1e-1)\n",
                layers_path.filename().string().c_str(), (long) P, err0, err5);
    check(err0 <= 1e-1 && err5 <= 1e-1, "real file: block_forward matches the dumps within 1e-1");
    g_real = nullptr;
}

}  // namespace

int main() {
    test_ops();
    test_dequant();
    test_block();
    test_real_file();
    std::printf(g_fail ? "FAILED (%d)\n" : "ALL PASSED\n", g_fail);
    return g_fail ? 1 : 0;
}
