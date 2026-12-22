// tests/gemma4/kernels_test.cpp - the Gemma 4 26B-A4B kernel batch (task 007:
// src/gemma4/gemma4_kernels.cuh) against the task-006 host reference (strata::gemma4::ref,
// include/strata/gemma4/host_reference.hpp) - the ORACLE.  Synthetic only: no model, no GGUF, bounded
// allocations.  Fixed-seed random vectors at the real shapes (n_embd 2816; head_dim 512 on the
// full-attention layers, 256 on the SWA ones; 256 rope freq factors) plus the hand vectors of
// tests/gemma4/host_reference_test.cpp (the same python f64 values).
//
//   * rms_norm: hand [1,2,3,4] weighted / unweighted / per-head; random n = 2816 (the block norm's
//     width) and n = 512 per-head (16 q rows weighted, 2 kv rows unweighted - the V path - and 8
//     rows of 256, the SWA head); out-of-place and in-place.
//   * rope: pos 0 = bitwise identity; pos 1 hand vectors (the factors DIVIDE the angle); the
//     FULL-attention layer path - n_rot 512, base 1e6, 256 factors, 16 head rows, token positions
//     {0, 1, 37, 4096, 262143} - and the SWA path - n_rot 256, base 1e4, no factors, 8 kv rows.
//     Every (token, row) is checked against ref::rope_apply at that token's position, which pins
//     the [n_tokens][n_rows][dim] layout contract of gemma4_kernels.cuh (a kernel that read pos[0]
//     for every token, or used the wrong row stride, fails loudly).  The factors are random in
//     [0.5, 2): a wrong mapping (reversed, off by one, multiplied instead of divided) moves every
//     angle by up to 4x and the output by O(1) - it cannot pass.  The elements >= n_rot are checked
//     bitwise untouched on a tail case (n_rot 384 < dim 512).
//   * gelu: the hand values (0 -> 0, 1 -> 0.841192...) + random n = 2816 / n = 512 vs the reference.
//   * rope_table_f32: the builder's cos/sin against ref::rope_apply's OWN cos/sin, bit for bit (a
//     {1, 0} pair vector extracts them), pinning the f32 theta chain and the factor mapping.
//
// Tolerance: the task's 1e-5 relative, with a 1e-6 absolute floor for the reference values that are
// themselves ~0 (a rotation's cancellation, gelu deep in tanh saturation), where a relative error
// is meaningless.  The kernels differ from the oracle only in the RMS reduction order (the oracle's
// sequential double sum vs the warp tree - both exact to ~1e-12 relative in double) and the
// device-vs-host cosf/sinf/tanhf implementations; the measured max errors are printed per case for
// the report.
//
// Needs a HIP device: without one the test exits 77 (ctest SKIP_RETURN_CODE 77, the repo's GPU-test
// pattern); a CPU-only configure does not register it at all (cmake/strata_gpu_engine.cmake).
//
//   build: cmake --build build-hip --target gemma4_kernels_test
//   run:   ./build-hip/gemma4_kernels_test

#include "gemma4_kernels.cuh"

#include "strata/gemma4/host_reference.hpp"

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
// rms_norm: the hand vectors (the oracle test's python f64 values) + fixed-seed random at the
// real widths, weighted / unweighted / per-head / in-place
// --------------------------------------------------------------------------------------------

void test_rms() {
    std::printf("rms_norm (hand vectors + fixed-seed random vs the host reference)\n");
    const float eps = 1e-6f;

    {   // unweighted [1,2,3,4]
        const float x[4] = {1, 2, 3, 4};
        float* dx = dup(std::vector<float>(x, x + 4));
        float* dy = dzero(4);
        gk::rms_norm_f32(dx, dy, nullptr, 1, 4, eps, nullptr);
        lck("rms hand unweighted");
        const std::vector<float> y = ddown(dy, 4);
        const double want[4] = {0.36514833569526672, 0.73029667139053345,
                                1.0954450070858002, 1.4605933427810669};
        bool ok = true;
        for (int i = 0; i < 4; ++i) ok &= close(y[i], want[i]);
        check(ok, "hand: unweighted [1,2,3,4] eps 1e-6");
        ck(cudaFree(dx), "free");
        ck(cudaFree(dy), "free");
    }
    {   // weighted [1,2,3,4] w=[1,2,3,4]
        const float x[4] = {1, 2, 3, 4};
        const float w[4] = {1, 2, 3, 4};
        float* dx = dup(std::vector<float>(x, x + 4));
        float* dw = dup(std::vector<float>(w, w + 4));
        float* dy = dzero(4);
        gk::rms_norm_f32(dx, dy, dw, 1, 4, eps, nullptr);
        lck("rms hand weighted");
        const std::vector<float> y = ddown(dy, 4);
        const double want[4] = {0.36514833569526672, 1.4605933427810669,
                                3.2863350212574005, 5.8423733711242676};
        bool ok = true;
        for (int i = 0; i < 4; ++i) ok &= close(y[i], want[i]);
        check(ok, "hand: weighted [1,2,3,4] w=[1,2,3,4]");
        ck(cudaFree(dx), "free");
        ck(cudaFree(dw), "free");
        ck(cudaFree(dy), "free");
    }
    {   // per-head (the q/k norm's shape): head0 = [1,2,3,4] w = ones; head1 = [2,0,2,0] w = [.5,..]
        const float x[8] = {1, 2, 3, 4, 2, 0, 2, 0};
        const float w[8] = {1, 1, 1, 1, 1, 0.5f, 1, 0.5f};
        float* dx = dup(std::vector<float>(x, x + 8));
        float* dw = dup(std::vector<float>(w, w + 8));
        float* dy = dzero(8);
        gk::rms_norm_f32(dx, dy, dw, 2, 4, eps, nullptr);
        lck("rms hand per-head");
        const std::vector<float> y = ddown(dy, 8);
        const double want[8] = {0.36514833569526672, 0.73029667139053345, 1.0954450070858002,
                                1.4605933427810669,
                                1.4142131805419922, 0, 1.4142131805419922, 0};
        bool ok = true;
        for (int i = 0; i < 8; ++i) ok &= close(y[i], want[i]);
        check(ok, "hand: per-head (2 rows of 4 - the q/k norm's shape)");
        ck(cudaFree(dx), "free");
        ck(cudaFree(dw), "free");
        ck(cudaFree(dy), "free");
    }

    {   // random n = 2816 (the block norm's width): weighted, unweighted, in-place
        std::mt19937 rng(kSeed);
        std::normal_distribution<float> nd;
        std::vector<float> x(2816), w(2816);
        for (size_t i = 0; i < x.size(); ++i) {
            x[i] = nd(rng);
            w[i] = nd(rng);
        }
        std::vector<float> yw(x.size()), yu(x.size());
        ref::rms_norm(x.data(), yw.data(), w.data(), (int64_t) x.size(), eps);
        ref::rms_norm(x.data(), yu.data(), nullptr, (int64_t) x.size(), eps);

        float* dx = dup(x);
        float* dw = dup(w);
        float* dy = dzero(x.size());
        gk::rms_norm_f32(dx, dy, dw, 1, (int) x.size(), eps, nullptr);
        lck("rms random n=2816 weighted");
        const std::vector<float> y = ddown(dy, x.size());
        check(all_close(y.data(), yw.data(), x.size()), "random n=2816 weighted vs ref");
        std::printf("    measured max rel %.3e abs %.3e (gate 1e-5 rel / 1e-6 abs)\n",
                    max_rel(y.data(), yw.data(), x.size()), max_abs(y.data(), yw.data(), x.size()));

        float* dyu = dzero(x.size());
        gk::rms_norm_f32(dx, dyu, nullptr, 1, (int) x.size(), eps, nullptr);
        lck("rms random n=2816 unweighted");
        const std::vector<float> yu2 = ddown(dyu, x.size());
        check(all_close(yu2.data(), yu.data(), x.size()), "random n=2816 unweighted vs ref");
        std::printf("    measured max rel %.3e abs %.3e\n",
                    max_rel(yu2.data(), yu.data(), x.size()), max_abs(yu2.data(), yu.data(), x.size()));

        // in-place: the per-head norms run in place (block_forward's rms_norm(seg, seg, ...)); the
        // kernel must give the same bytes as the out-of-place run
        float* dxp = dup(x);
        gk::rms_norm_f32(dxp, dxp, dw, 1, (int) x.size(), eps, nullptr);
        lck("rms random n=2816 in-place");
        const std::vector<float> yp = ddown(dxp, x.size());
        bool same = true;
        for (size_t i = 0; i < x.size(); ++i) same &= (yp[i] == y[i]);
        check(same, "random n=2816 in-place == out-of-place, bitwise");

        ck(cudaFree(dx), "free");
        ck(cudaFree(dxp), "free");
        ck(cudaFree(dw), "free");
        ck(cudaFree(dy), "free");
        ck(cudaFree(dyu), "free");
    }

    {   // random n = 512 per-head (the head_dim): the Q / V / SWA-V row shapes
        std::mt19937 rng(kSeed + 1);
        std::normal_distribution<float> nd;
        auto run = [&](int rows, int cols, const float* w, const char* what) {
            std::vector<float> x((size_t) rows * (size_t) cols);
            for (auto& v : x) v = nd(rng);
            std::vector<float> yref(x.size());
            for (int r = 0; r < rows; ++r)
                ref::rms_norm(x.data() + (size_t) r * (size_t) cols,
                              yref.data() + (size_t) r * (size_t) cols, w, cols, eps);
            float* dx = dup(x);
            float* dy = dzero(x.size());
            float* dw = w ? dup(std::vector<float>(w, w + cols)) : nullptr;
            gk::rms_norm_f32(dx, dy, dw, rows, cols, eps, nullptr);
            lck(what);
            const std::vector<float> y = ddown(dy, x.size());
            check(all_close(y.data(), yref.data(), x.size()), what);
            std::printf("    measured max rel %.3e abs %.3e (gate 1e-5 rel / 1e-6 abs)\n",
                        max_rel(y.data(), yref.data(), x.size()),
                        max_abs(y.data(), yref.data(), x.size()));
            ck(cudaFree(dx), "free");
            ck(cudaFree(dy), "free");
            if (dw) ck(cudaFree(dw), "free");
        };
        std::vector<float> w512(512), w256(256);
        for (auto& v : w512) v = nd(rng);
        for (auto& v : w256) v = nd(rng);
        run(16, 512, w512.data(), "random per-head 16 rows x 512 weighted (the full layer's Q)");
        run(2, 512, nullptr, "random per-head 2 rows x 512 unweighted (the full layer's V)");
        run(8, 256, nullptr, "random per-head 8 rows x 256 unweighted (the SWA layer's V)");
    }
}

// --------------------------------------------------------------------------------------------
// gelu: the hand values + fixed-seed random at the real widths
// --------------------------------------------------------------------------------------------

void test_gelu() {
    std::printf("gelu_tanh (hand vectors + fixed-seed random vs the host reference)\n");
    {   // the hand values: the same python f64 values as the oracle test
        const float x[6] = {0, 1, -1, 10, -10, 0.5};
        const double want[6] = {0, 0.84119199060827676, -0.15880800939172329,
                                10, -0, 0.34571400982514394};
        float* dx = dup(std::vector<float>(x, x + 6));
        float* dy = dzero(6);
        gk::gelu_tanh_f32(dx, dy, 6, nullptr);
        lck("gelu hand");
        const std::vector<float> y = ddown(dy, 6);
        bool ok = true;
        for (int i = 0; i < 6; ++i) ok &= close(y[i], want[i]);
        check(ok, "hand: gelu(0)=0, gelu(1)=0.841192, gelu(-10)=-0 (tanh saturation)");
        std::printf("    gelu(-10) on the device: %.3e (the oracle's f32 formula gives -0)\n",
                    (double) y[4]);
        ck(cudaFree(dx), "free");
        ck(cudaFree(dy), "free");
    }
    {
        std::mt19937 rng(kSeed + 2);
        std::normal_distribution<float> nd;
        for (size_t n : {size_t(2816), size_t(512)}) {
            std::vector<float> x(n), yref(n);
            for (auto& v : x) v = nd(rng);
            for (size_t i = 0; i < n; ++i) yref[i] = ref::gelu_tanh(x[i]);
            float* dx = dup(x);
            float* dy = dzero(n);
            gk::gelu_tanh_f32(dx, dy, (int64_t) n, nullptr);
            lck("gelu random");
            const std::vector<float> y = ddown(dy, n);
            check(all_close(y.data(), yref.data(), n),
                  "random n=" + std::to_string(n) + " vs ref");
            std::printf("    measured max rel %.3e abs %.3e (gate 1e-5 rel / 1e-6 abs)\n",
                        max_rel(y.data(), yref.data(), n), max_abs(y.data(), yref.data(), n));
            ck(cudaFree(dx), "free");
            ck(cudaFree(dy), "free");
        }
    }
}

// --------------------------------------------------------------------------------------------
// rope: the hand vectors + the full-factor and SWA random paths + the tail + the table builder
// --------------------------------------------------------------------------------------------

void test_rope() {
    std::printf("rope (hand vectors + fixed-seed random, full-factor and SWA paths, vs the host reference)\n");

    {   // pos 0 is the identity, bitwise - the full-layer shape (16 rows, n_rot 512, base 1e6) and
        // with factors present (every angle is 0 at pos 0 regardless)
        std::mt19937 rng(kSeed + 3);
        std::normal_distribution<float> nd;
        std::uniform_real_distribution<float> ud(0.5f, 2.0f);
        const int rows = 16, dim = 512, nrot = 512;
        std::vector<float> q((size_t) rows * dim), ff(nrot / 2);
        for (auto& v : q) v = nd(rng);
        for (auto& v : ff) v = ud(rng);
        const std::vector<float> orig = q;
        const int32_t pos[1] = {0};
        float* dq = dup(q);
        float* dff = dup(ff);
        int32_t* dpos = dup(std::vector<int32_t>(pos, pos + 1));
        gk::rope_f32(dq, dpos, 1, rows, nrot, 1e6, dff, dim, nullptr);
        lck("rope pos 0 identity");
        const std::vector<float> y = ddown(dq, q.size());
        bool same = true;
        for (size_t i = 0; i < y.size(); ++i) same &= (y[i] == orig[i]);
        check(same, "pos 0: bitwise identity (16 rows x 512, factors present)");
        ck(cudaFree(dq), "free");
        ck(cudaFree(dff), "free");
        ck(cudaFree(dpos), "free");
    }

    {   // pos 1, n_rot 4, base 1e4, no factors: the oracle test's python f64 values
        const float q[4] = {1, 2, 3, 4};
        const int32_t pos[1] = {1};
        float* dq = dup(std::vector<float>(q, q + 4));
        int32_t* dpos = dup(std::vector<int32_t>(pos, pos + 1));
        gk::rope_f32(dq, dpos, 1, 1, 4, 1e4, nullptr, 4, nullptr);
        lck("rope pos 1 hand");
        const std::vector<float> y = ddown(dq, 4);
        const double want[4] = {-1.9841106485555495, 1.9599006674966639,
                                2.4623779024123156, 4.0197996683349944};
        bool ok = true;
        for (int i = 0; i < 4; ++i) ok &= close(y[i], want[i]);
        check(ok, "hand: pos 1, n_rot 4, base 1e4 (NEOX pairs (0,2),(1,3))");
        ck(cudaFree(dq), "free");
        ck(cudaFree(dpos), "free");
    }
    {   // pos 1 with factors [2,1]: the factors DIVIDE the angle (angle_0 = 1/2)
        const float q[4] = {1, 2, 3, 4};
        const float ff[2] = {2.0f, 1.0f};
        const int32_t pos[1] = {1};
        float* dq = dup(std::vector<float>(q, q + 4));
        float* dff = dup(std::vector<float>(ff, ff + 2));
        int32_t* dpos = dup(std::vector<int32_t>(pos, pos + 1));
        gk::rope_f32(dq, dpos, 1, 1, 4, 1e4, dff, 4, nullptr);
        lck("rope pos 1 hand factors");
        const std::vector<float> y = ddown(dq, 4);
        const double want[4] = {-0.56069405392223626, 1.9599006674966639,
                                3.1121732242753213, 4.0197996683349944};
        bool ok = true;
        for (int i = 0; i < 4; ++i) ok &= close(y[i], want[i]);
        check(ok, "hand: pos 1, freq_factors [2,1] (the factors divide the angle)");
        ck(cudaFree(dq), "free");
        ck(cudaFree(dff), "free");
        ck(cudaFree(dpos), "free");
    }
    {   // n_rot 2 < dim 4, pos 2: the tail (the elements >= n_rot) bitwise untouched
        const float q[4] = {1, 2, 3, 4};
        const int32_t pos[1] = {2};
        float* dq = dup(std::vector<float>(q, q + 4));
        int32_t* dpos = dup(std::vector<int32_t>(pos, pos + 1));
        gk::rope_f32(dq, dpos, 1, 1, 2, 1e4, nullptr, 4, nullptr);
        lck("rope tail hand");
        const std::vector<float> y = ddown(dq, 4);
        check(close(y[0], -2.234741690198506) && close(y[1], 0.077003753731396896) &&
                  y[2] == 3.0f && y[3] == 4.0f,
              "hand: n_rot 2 < dim 4 - the tail untouched, bitwise");
        ck(cudaFree(dq), "free");
        ck(cudaFree(dpos), "free");
    }

    {   // The FULL-attention layer path: n_rot 512, base 1e6, 256 factors (random in [0.5, 2): a
        // wrong mapping moves every angle by up to 4x and fails loudly), 16 head rows, 5 tokens at
        // positions {0, 1, 37, 4096, 262143} - the top of the context, where the f32 theta chain
        // and the device transcendentals get their hardest test.  Every (token, row) against
        // ref::rope_apply at that token's position: the [n_tokens][n_rows][dim] layout contract.
        std::mt19937 rng(kSeed + 4);
        std::normal_distribution<float> nd;
        std::uniform_real_distribution<float> ud(0.5f, 2.0f);
        const int rows = 16, dim = 512, nrot = 512, ntok = 5;
        const int32_t pos[5] = {0, 1, 37, 4096, 262143};
        std::vector<float> q((size_t) ntok * (size_t) rows * dim), ff(nrot / 2);
        for (auto& v : q) v = nd(rng);
        for (auto& v : ff) v = ud(rng);
        float* dq = dup(q);
        float* dff = dup(ff);
        int32_t* dpos = dup(std::vector<int32_t>(pos, pos + ntok));
        gk::rope_f32(dq, dpos, ntok, rows, nrot, 1e6, dff, dim, nullptr);
        lck("rope full-layer random");
        const std::vector<float> y = ddown(dq, q.size());
        double per_pos[5] = {0, 0, 0, 0, 0}, per_pos_abs[5] = {0, 0, 0, 0, 0};
        bool ok = true;
        for (int t = 0; t < ntok; ++t) {
            for (int h = 0; h < rows; ++h) {
                std::vector<float> row(dim);
                for (int d = 0; d < dim; ++d)
                    row[d] = q[(size_t) t * (size_t) rows * dim + (size_t) h * dim + d];
                ref::rope_apply(row.data(), nrot, pos[t], 1e6, ff.data());
                const float* got = y.data() + ((size_t) t * (size_t) rows + h) * dim;
                for (int d = 0; d < dim; ++d) {
                    ok &= close(got[d], row[d]);
                    const double a = std::fabs((double) got[d] - (double) row[d]);
                    per_pos_abs[t] = std::max(per_pos_abs[t], a);
                    // rel on a floored denominator: the max lands on the cancellation-zero refs
                    // (|ref| < 1e-6), where the abs diff is ulp-level - the 1e-6 floor covers them
                    per_pos[t] = std::max(per_pos[t], a / std::max((double) std::fabs(row[d]), 1e-6));
                }
            }
        }
        check(ok, "FULL layer: n_rot 512, base 1e6, 256 factors, 16 rows x 5 tokens vs ref");
        std::printf("    per-position max rel (floored denom): ");
        for (int t = 0; t < ntok; ++t) std::printf("%.1e(p=%d) ", per_pos[t], pos[t]);
        std::printf("\n    per-position max abs:                      ");
        for (int t = 0; t < ntok; ++t) std::printf("%.1e(p=%d) ", per_pos_abs[t], pos[t]);
        std::printf("  (gate 1e-5 rel / 1e-6 abs)\n");
        ck(cudaFree(dq), "free");
        ck(cudaFree(dff), "free");
        ck(cudaFree(dpos), "free");
    }

    {   // The SWA path: n_rot 256, base 1e4, NO factors, 8 kv rows, positions {0, 1, 37, 4096}
        std::mt19937 rng(kSeed + 5);
        std::normal_distribution<float> nd;
        const int rows = 8, dim = 256, nrot = 256, ntok = 4;
        const int32_t pos[4] = {0, 1, 37, 4096};
        std::vector<float> q((size_t) ntok * (size_t) rows * dim);
        for (auto& v : q) v = nd(rng);
        float* dq = dup(q);
        int32_t* dpos = dup(std::vector<int32_t>(pos, pos + ntok));
        gk::rope_f32(dq, dpos, ntok, rows, nrot, 1e4, nullptr, dim, nullptr);
        lck("rope SWA random");
        const std::vector<float> y = ddown(dq, q.size());
        double worst = 0, worst_abs = 0;
        bool ok = true;
        for (int t = 0; t < ntok; ++t) {
            for (int h = 0; h < rows; ++h) {
                std::vector<float> row(dim);
                for (int d = 0; d < dim; ++d)
                    row[d] = q[(size_t) t * (size_t) rows * dim + (size_t) h * dim + d];
                ref::rope_apply(row.data(), nrot, pos[t], 1e4, nullptr);
                const float* got = y.data() + ((size_t) t * (size_t) rows + h) * dim;
                for (int d = 0; d < dim; ++d) {
                    ok &= close(got[d], row[d]);
                    const double a = std::fabs((double) got[d] - (double) row[d]);
                    worst_abs = std::max(worst_abs, a);
                    worst = std::max(worst, a / std::max((double) std::fabs(row[d]), 1e-6));
                }
            }
        }
        check(ok, "SWA: n_rot 256, base 1e4, no factors, 8 rows x 4 tokens vs ref");
        std::printf("    measured max rel %.3e (floored denom), max abs %.3e (gate 1e-5 / 1e-6)\n",
                    worst, worst_abs);
        ck(cudaFree(dq), "free");
        ck(cudaFree(dpos), "free");
    }

    {   // The tail at a random shape: n_rot 384 < dim 512 - the elements >= 384 bitwise untouched,
        // the first 384 vs the reference (192 factors)
        std::mt19937 rng(kSeed + 6);
        std::normal_distribution<float> nd;
        std::uniform_real_distribution<float> ud(0.5f, 2.0f);
        const int rows = 3, dim = 512, nrot = 384, ntok = 2;
        const int32_t pos[2] = {5, 77};
        std::vector<float> q((size_t) ntok * (size_t) rows * dim), ff(nrot / 2);
        for (auto& v : q) v = nd(rng);
        for (auto& v : ff) v = ud(rng);
        float* dq = dup(q);
        float* dff = dup(ff);
        int32_t* dpos = dup(std::vector<int32_t>(pos, pos + ntok));
        gk::rope_f32(dq, dpos, ntok, rows, nrot, 1e6, dff, dim, nullptr);
        lck("rope tail random");
        const std::vector<float> y = ddown(dq, q.size());
        bool tail_same = true, head_ok = true;
        for (int t = 0; t < ntok; ++t) {
            for (int h = 0; h < rows; ++h) {
                std::vector<float> row(dim);
                for (int d = 0; d < dim; ++d)
                    row[d] = q[(size_t) t * (size_t) rows * dim + (size_t) h * dim + d];
                ref::rope_apply(row.data(), nrot, pos[t], 1e6, ff.data());
                const float* got = y.data() + ((size_t) t * (size_t) rows + h) * dim;
                for (int d = 0; d < dim; ++d) {
                    if (d >= nrot)
                        tail_same &= (got[d] == q[(size_t) t * (size_t) rows * dim + (size_t) h * dim + d]);
                    else
                        head_ok &= close(got[d], row[d]);
                }
            }
        }
        check(tail_same, "tail: n_rot 384 < dim 512 - elements >= 384 bitwise untouched");
        check(head_ok, "tail: the first 384 elements vs ref");
        ck(cudaFree(dq), "free");
        ck(cudaFree(dff), "free");
        ck(cudaFree(dpos), "free");
    }

    {   // rope_table_f32: the builder's cos/sin against ref::rope_apply's OWN cos/sin, bit for bit.
        // A pair vector with q[k] = 1 and the rest 0 makes rope_apply's pair-k output exactly
        // (cos_k, sin_k) (1*c - 0*s = c, 1*s + 0*c = s), so the table is pinned to the oracle's
        // angles - the f32 theta chain and the factor mapping included.
        std::mt19937 rng(kSeed + 7);
        std::uniform_real_distribution<float> ud(0.5f, 2.0f);
        const int nrot = 512, half = nrot / 2;
        const int npos = 4097;   // positions 0..4096 (the checks below read p = 4096)
        std::vector<float> ff(half);
        for (auto& v : ff) v = ud(rng);
        std::vector<float> table((size_t) npos * (size_t) half * 2);
        gk::rope_table_f32(table.data(), npos, nrot, 1e6, ff.data());
        bool ok = true;
        for (int p : {0, 3, 4096}) {
            for (int k = 0; k < half; ++k) {
                std::vector<float> q((size_t) nrot, 0.0f);
                q[k] = 1.0f;
                ref::rope_apply(q.data(), nrot, p, 1e6, ff.data());
                const float* e = table.data() + ((size_t) p * (size_t) half + (size_t) k) * 2;
                ok &= (e[0] == q[k] && e[1] == q[k + half]);
            }
        }
        check(ok, "rope_table_f32: cos/sin bit-for-bit vs ref::rope_apply (f32 chain, factors divide)");
    }
}

}  // namespace

int main() {
    int ndev = 0;
    const cudaError_t e = cudaGetDeviceCount(&ndev);
    if (e != cudaSuccess || ndev <= 0) {
        std::printf("gemma4_kernels_test: SKIPPED - no HIP device (%s)\n",
                    e == cudaSuccess ? "device count 0" : cudaGetErrorString(e));
        return 77;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess)
        std::printf("gemma4 kernels vs the host reference (device: %s)\n", prop.name);
    test_rms();
    test_gelu();
    test_rope();
    std::printf(g_fail ? "FAILED (%d)\n" : "ALL PASSED\n", g_fail);
    return g_fail ? 1 : 0;
}
