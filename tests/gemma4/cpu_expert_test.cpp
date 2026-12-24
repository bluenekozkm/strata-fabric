// tests/gemma4/cpu_expert_test.cpp - the CPU expert path's math (src/gemma4/gemma4_cpu_expert.hpp)
// against an independent reference: every quantised row dequantised element-by-element into doubles
// and dotted in doubles, the geglu / down / epilogue chain rebuilt naively.  Catches the layout and
// indexing bugs the optimized builds could hide (wrong row stride, wrong nibble parity, wrong qh
// bit, wrong epilogue) - those deviate by O(1); the f32-vs-f64 accumulation noise is gated against
// the TERM magnitude (|want| + sum|w*h|), the standard backward-error form: the portable build's
// sequential f32 chain is bounded by ~n*eps*sumabs, the AVX2 lane chains by less, so a 1e-3 gate
// on the normalized deviation passes rounding by ~5x and fails any real bug by ~1000x.
//
// Pure CPU: no HIP device, no GGUF - this test runs anywhere the suite runs.
//
//   build: cmake --build build-hip --target gemma4_cpu_expert_test
//   run:   ./build-hip/gemma4_cpu_expert_test

#include "gemma4_cpu_expert.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace gc = strata::gemma4::cpu;

namespace {

int g_failures = 0;

// the normalized deviation gate: |got - want| <= gate * (|want| + sumabs)
bool check(const char* what, double got, double want, double sumabs, double gate) {
    const double den = std::fabs(want) + sumabs;
    const double dev = std::fabs(got - want);
    const bool ok = dev <= gate * den;
    if (!ok) {
        std::printf("FAIL: %s dev %.3e > gate %.1e * den (got %.6f want %.6f sumabs %.3e)\n", what,
                    den > 0.0 ? dev / den : dev, gate, got, want, sumabs);
        ++g_failures;
    }
    return ok;
}

// --------------------------------------------------------------------------------------------
// the fp16 conversion's known values (the function is the GPU kernel's verbatim)
// --------------------------------------------------------------------------------------------
void test_fp16() {
    struct { uint16_t h; float f; } cases[] = {
        {0x3C00, 1.0f}, {0x4000, 2.0f}, {0x0000, 0.0f}, {0x8000, -0.0f},
        {0x0001, 5.9604645e-08f},   // the smallest subnormal, 2^-24
        {0x7C00, INFINITY},
    };
    for (const auto& c : cases) {
        const float got = gc::fp16_to_fp32(c.h);
        const bool ok = (std::isnan(c.f) && std::isnan(got)) || got == c.f ||
                        (c.h == 0x0001 && std::fabs(got - c.f) < 1e-15f);
        if (!ok) {
            std::printf("FAIL: fp16_to_fp32(0x%04X) = %g, want %g\n", c.h, (double) got,
                        (double) c.f);
            ++g_failures;
        }
    }
    // gelu_tanh's hand value (the moe_test precedent: gelu(-1) = -0.1587, NOT silu(-1) = -0.2689)
    const float g = gc::gelu_tanh(-1.0f);
    if (std::fabs(g - (-0.1588f)) > 1e-3f) {
        std::printf("FAIL: gelu_tanh(-1) = %.6f, want ~-0.1588\n", (double) g);
        ++g_failures;
    }
    std::printf("ok: fp16 + gelu_tanh known values\n");
}

// --------------------------------------------------------------------------------------------
// synthetic blobs - the scale fields are fp16 BIT PATTERNS (decoded with the same conversion
// the reference uses; no f32->fp16 round-trip needed)
// --------------------------------------------------------------------------------------------
struct Rng {
    std::mt19937 rng{20261224};
    uint16_t f16() { return (uint16_t)(0x3800 + (rng() & 0x03FF)); }   // 0.5..1.0 normals
    uint8_t u8() { return (uint8_t)(rng() & 0xFF); }
    float f32() { std::normal_distribution<float> nx(0.0f, 1.0f); return nx(rng); }
};

std::vector<uint8_t> make_q4_k(Rng& r, int64_t n) {
    const int64_t nsb = n / 256;
    std::vector<uint8_t> blob((size_t) nsb * 144);
    for (int64_t sb = 0; sb < nsb; ++sb) {
        uint8_t* b = blob.data() + (size_t) sb * 144;
        const uint16_t d = r.f16(), mn = r.f16();
        b[0] = (uint8_t)(d & 0xFF); b[1] = (uint8_t)(d >> 8);
        b[2] = (uint8_t)(mn & 0xFF); b[3] = (uint8_t)(mn >> 8);
        for (int i = 0; i < 12; ++i) b[4 + i] = r.u8();
        for (int i = 0; i < 128; ++i) b[16 + i] = r.u8();
    }
    return blob;
}

std::vector<uint8_t> make_q8_0(Rng& r, int64_t n) {
    const int64_t nb = n / 32;
    std::vector<uint8_t> blob((size_t) nb * 34);
    for (int64_t bi = 0; bi < nb; ++bi) {
        uint8_t* b = blob.data() + (size_t) bi * 34;
        const uint16_t d = r.f16();
        b[0] = (uint8_t)(d & 0xFF); b[1] = (uint8_t)(d >> 8);
        for (int i = 0; i < 32; ++i) b[2 + i] = r.u8();
    }
    return blob;
}

std::vector<uint8_t> make_q5_0(Rng& r, int64_t n) {
    const int64_t nb = n / 32;
    std::vector<uint8_t> blob((size_t) nb * 22);
    for (int64_t bi = 0; bi < nb; ++bi) {
        uint8_t* b = blob.data() + (size_t) bi * 22;
        const uint16_t d = r.f16();
        b[0] = (uint8_t)(d & 0xFF); b[1] = (uint8_t)(d >> 8);
        uint32_t qh = 0;
        for (int i = 0; i < 4; ++i) qh |= (uint32_t) r.u8() << (8 * i);
        b[2] = (uint8_t)(qh & 0xFF); b[3] = (uint8_t)((qh >> 8) & 0xFF);
        b[4] = (uint8_t)((qh >> 16) & 0xFF); b[5] = (uint8_t)((qh >> 24) & 0xFF);
        for (int i = 0; i < 16; ++i) b[6 + i] = r.u8();
    }
    return blob;
}

// --------------------------------------------------------------------------------------------
// the independent reference: dequantise a row element-by-element into doubles
// --------------------------------------------------------------------------------------------
void ref_q4_k(const uint8_t* blob, int64_t n, std::vector<double>& out) {
    out.assign((size_t) n, 0.0);
    for (int64_t sb = 0; sb < n / 256; ++sb) {
        const uint8_t* b = blob + (size_t) sb * 144;
        const double d = gc::fp16_to_fp32((uint16_t)(b[0] | (b[1] << 8)));
        const double mn = gc::fp16_to_fp32((uint16_t)(b[2] | (b[3] << 8)));
        for (int m = 0; m < 8; ++m) {
            uint8_t sc, mm;
            gc::get_scale_min_k4(m, b + 4, sc, mm);
            const double d1 = d * (double) sc, m1 = mn * (double) mm;
            for (int j = 0; j < 32; ++j) {
                const uint8_t byte = b[16 + (m >> 1) * 32 + j];
                const double code = (double)((m & 1) ? (byte >> 4) : (byte & 0x0F));
                out[(size_t) sb * 256 + m * 32 + j] = d1 * code - m1;
            }
        }
    }
}

void ref_q8_0(const uint8_t* blob, int64_t n, std::vector<double>& out) {
    out.assign((size_t) n, 0.0);
    for (int64_t bi = 0; bi < n / 32; ++bi) {
        const uint8_t* b = blob + (size_t) bi * 34;
        const double d = gc::fp16_to_fp32((uint16_t)(b[0] | (b[1] << 8)));
        for (int j = 0; j < 32; ++j)
            out[(size_t) bi * 32 + j] = (double)(int8_t) b[2 + j] * d;
    }
}

void ref_q5_0(const uint8_t* blob, int64_t n, std::vector<double>& out) {
    out.assign((size_t) n, 0.0);
    for (int64_t bi = 0; bi < n / 32; ++bi) {
        const uint8_t* b = blob + (size_t) bi * 22;
        const double d = gc::fp16_to_fp32((uint16_t)(b[0] | (b[1] << 8)));
        const uint32_t qh = (uint32_t) b[2] | ((uint32_t) b[3] << 8) | ((uint32_t) b[4] << 16) |
                            ((uint32_t) b[5] << 24);
        for (int j = 0; j < 32; ++j) {
            const int x = (j < 16) ? ((int)(b[6 + j] & 0x0F) | (int)(((qh >> j) & 1u) << 4))
                                   : ((int)(b[6 + j - 16] >> 4) | (int)(((qh >> j) & 1u) << 4));
            out[(size_t) bi * 32 + j] = ((double) x - 16.0) * d;
        }
    }
}

template <typename V>
double dot_ref(const std::vector<double>& w, const V* h, int64_t n, double* sumabs = nullptr) {
    double s = 0.0, sa = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const double term = w[(size_t) i] * (double) h[i];
        s += term;
        sa += std::fabs(term);
    }
    if (sumabs) *sumabs = sa;
    return s;
}

// --------------------------------------------------------------------------------------------
// the cases
// --------------------------------------------------------------------------------------------
void test_rows(Rng& r, int64_t n_embd, int64_t n_ff, const char* tag) {
    // one row of each type against its reference, all builds
    std::vector<float> h((size_t) n_embd);
    for (float& x : h) x = r.f32();

    const std::vector<uint8_t> q4k = make_q4_k(r, n_embd);
    std::vector<double> w4;
    ref_q4_k(q4k.data(), n_embd, w4);
    double sa4 = 0.0;
    const double ref4 = dot_ref(w4, h.data(), n_embd, &sa4);
    check("q4_k portable vs ref", gc::dot_q4_k(q4k.data(), n_embd, h.data()), ref4, sa4, 1e-3);
#ifdef GEMMA4_CPU_X86
    if (gc::cpu_has_avx2())
        check("q4_k avx2 vs ref", gc::avx2::dot_q4_k(q4k.data(), n_embd, h.data()), ref4, sa4,
              1e-3);
#endif

    std::vector<float> act((size_t) n_ff);
    for (float& x : act) x = r.f32();

    const std::vector<uint8_t> q8 = make_q8_0(r, n_ff);
    std::vector<double> w8;
    ref_q8_0(q8.data(), n_ff, w8);
    double sa8 = 0.0;
    const double ref8 = dot_ref(w8, act.data(), n_ff, &sa8);
    check("q8_0 portable vs ref", gc::dot_q8_0(q8.data(), n_ff, act.data()), ref8, sa8, 1e-3);
#ifdef GEMMA4_CPU_X86
    if (gc::cpu_has_avx2())
        check("q8_0 avx2 vs ref", gc::avx2::dot_q8_0(q8.data(), n_ff, act.data()), ref8, sa8,
              1e-3);
#endif

    const std::vector<uint8_t> q5 = make_q5_0(r, n_ff);
    std::vector<double> w5;
    ref_q5_0(q5.data(), n_ff, w5);
    double sa5 = 0.0;
    const double ref5 = dot_ref(w5, act.data(), n_ff, &sa5);
    check("q5_0 portable vs ref", gc::dot_q5_0(q5.data(), n_ff, act.data()), ref5, sa5, 1e-3);
#ifdef GEMMA4_CPU_X86
    if (gc::cpu_has_avx2()) {
        check("q5_0 avx2-nobmi2 vs ref", gc::avx2::dot_q5_0_nobmi2(q5.data(), n_ff, act.data()),
              ref5, sa5, 1e-3);
        if (gc::cpu_has_bmi2())
            check("q5_0 avx2-bmi2 vs ref", gc::avx2::dot_q5_0(q5.data(), n_ff, act.data()), ref5,
                  sa5, 1e-3);
    }
#endif
    std::printf("ok: row dots (%s, n_embd %lld, n_ff %lld)\n", tag, (long long) n_embd,
                (long long) n_ff);
}

void test_expert_chain(Rng& r, int64_t n_embd, int64_t n_ff, const char* tag) {
    // the full decode chain in TWO isolated stages (each gated on its own term magnitudes):
    //   1. fused gate_up -> geglu act (the up rows at n_ff + r, the epilogue gelu(g)*u)
    //   2. down + epilogue, fed the SAME act floats the implementation produced (so stage 2's
    //      deviation is purely the down dot's, and stage 1's is purely the act rows')
    std::vector<float> h((size_t) n_embd);
    for (float& x : h) x = r.f32();

    const std::vector<uint8_t> gu = make_q4_k(r, 2 * n_ff * n_embd);
    const std::vector<uint8_t> dn8 = make_q8_0(r, n_embd * n_ff);
    const std::vector<uint8_t> dn5 = make_q5_0(r, n_embd * n_ff);

    // the reference act rows (all doubles)
    std::vector<double> act_ref((size_t) n_ff);
    std::vector<double> sa_g((size_t) n_ff), sa_u((size_t) n_ff), u_ref((size_t) n_ff),
        gt_ref((size_t) n_ff);
    for (int64_t rr = 0; rr < n_ff; ++rr) {
        std::vector<double> gr, ur;
        ref_q4_k(gu.data() + (size_t) rr * (n_embd / 256) * 144, n_embd, gr);
        ref_q4_k(gu.data() + (size_t) (n_ff + rr) * (n_embd / 256) * 144, n_embd, ur);
        double sag = 0.0, sau = 0.0;
        const double g = dot_ref(gr, h.data(), n_embd, &sag);
        const double u = dot_ref(ur, h.data(), n_embd, &sau);
        sa_g[(size_t) rr] = sag;
        sa_u[(size_t) rr] = sau;
        u_ref[(size_t) rr] = u;
        const double gt = 0.5 * g * (1.0 + tanh(0.79788456080286535587989211986876 * g *
                                                (1.0 + 0.044715 * g * g)));
        gt_ref[(size_t) rr] = gt;
        act_ref[(size_t) rr] = gt * u;
    }

    // stage 1: the act rows, portable + AVX2
    std::vector<float> act_p((size_t) n_ff), act_x((size_t) n_ff);
    gc::expert_act(gu.data(), h.data(), act_p.data(), n_embd, n_ff, gc::dot_q4_k);
#ifdef GEMMA4_CPU_X86
    if (gc::cpu_has_avx2())
        gc::expert_act(gu.data(), h.data(), act_x.data(), n_embd, n_ff, gc::avx2::dot_q4_k);
#endif
    // |gelu'| <= ~1.1, the portable dot's error <= ~n*eps*sumabs: the act deviation is bounded by
    // ~2e-4 * (|u|*sumabs_g + |gelu|*sumabs_u); the 1e-3 gate carries ~5x margin
    for (int64_t rr = 0; rr < n_ff; ++rr) {
        const double den = std::fabs(act_ref[(size_t) rr]) +
                           std::fabs(u_ref[(size_t) rr]) * sa_g[(size_t) rr] +
                           std::fabs(gt_ref[(size_t) rr]) * sa_u[(size_t) rr];
        check("expert_act portable vs ref", act_p[(size_t) rr], act_ref[(size_t) rr], den, 1e-3);
#ifdef GEMMA4_CPU_X86
        if (gc::cpu_has_avx2())
            check("expert_act avx2 vs ref", act_x[(size_t) rr], act_ref[(size_t) rr], den, 1e-3);
#endif
    }

    // stage 2: the down + epilogue, fed the SAME act floats (act_p) to both sides
    const float sc = 0.37f, w = 0.11f;
    std::vector<float> t_p((size_t) 2 * n_embd), t_x((size_t) 2 * n_embd);   // [q8 rows][q5 rows]
    gc::expert_down_q8(dn8.data(), act_p.data(), t_p.data(), n_embd, n_ff, sc, w, gc::dot_q8_0);
    gc::expert_down_q5(dn5.data(), act_p.data(), t_p.data() + n_embd, n_embd, n_ff, sc, w,
                       gc::dot_q5_0);
#ifdef GEMMA4_CPU_X86
    if (gc::cpu_has_avx2()) {
        gc::expert_down_q8(dn8.data(), act_p.data(), t_x.data(), n_embd, n_ff, sc, w,
                           gc::avx2::dot_q8_0);
        gc::expert_down_q5(dn5.data(), act_p.data(), t_x.data() + n_embd, n_embd, n_ff, sc, w,
                           gc::avx2::dot_q5_0_nobmi2);   // the pdep build is pinned row-level above
    }
#endif
    std::vector<double> act_f((size_t) n_ff);
    for (int64_t rr = 0; rr < n_ff; ++rr) act_f[(size_t) rr] = act_p[(size_t) rr];
    for (int64_t o = 0; o < n_embd; ++o) {
        std::vector<double> r8, r5;
        ref_q8_0(dn8.data() + (size_t) o * (n_ff / 32) * 34, n_ff, r8);
        ref_q5_0(dn5.data() + (size_t) o * (n_ff / 32) * 22, n_ff, r5);
        double sa8 = 0.0, sa5 = 0.0;
        const double e8 = dot_ref(r8, act_f.data(), n_ff, &sa8) * (double) sc * (double) w;
        const double e5 = dot_ref(r5, act_f.data(), n_ff, &sa5) * (double) sc * (double) w;
        check("expert_down_q8 portable vs ref", t_p[(size_t) o], e8, sa8 * std::fabs((double) sc * (double) w), 1e-3);
        check("expert_down_q5 portable vs ref", t_p[(size_t) (n_embd + o)], e5,
              sa5 * std::fabs((double) sc * (double) w), 1e-3);
#ifdef GEMMA4_CPU_X86
        if (gc::cpu_has_avx2()) {
            check("expert_down_q8 avx2 vs ref", t_x[(size_t) o], e8,
                  sa8 * std::fabs((double) sc * (double) w), 1e-3);
            check("expert_down_q5 avx2 vs ref", t_x[(size_t) (n_embd + o)], e5,
                  sa5 * std::fabs((double) sc * (double) w), 1e-3);
        }
#endif
    }
    std::printf("ok: expert chain (%s, n_embd %lld, n_ff %lld)\n", tag, (long long) n_embd,
                (long long) n_ff);
}

}  // namespace

int main() {
    Rng r;
    test_fp16();
    test_rows(r, 256, 32, "tiny");
    test_rows(r, 2816, 704, "production");
    test_expert_chain(r, 256, 32, "tiny");
    test_expert_chain(r, 2816, 704, "production");
    if (g_failures) {
        std::printf("cpu_expert_test: %d FAILURE(S)\n", g_failures);
        return 1;
    }
    std::printf("cpu_expert_test: the CPU expert math matches the reference\n");
    return 0;
}
