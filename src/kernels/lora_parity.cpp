// src/kernels/lora_parity.cpp - the LoRA post-pass (strata/kernels/lora.hpp) against a host reference.
//   1. not loaded: lora_apply is a no-op that leaves the logits untouched.
//   2. loaded: logits[r, :] += scale * (mixed[r, :] @ A) @ B for one row and for a full window, against a
//      double-precision reference that reads the SAME F16 bits the kernel does (so the only difference is
//      the accumulation order).
//   3. the scale is folded in (the reference multiplies by it; an unfolded kernel misses by a factor).
//   4. a window wider than the scratch is refused, and a second upload is refused (the engine applies one).

#include "strata/kernels/lora.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;

namespace {

int g_fail = 0;

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}

template <typename T>
T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T)), "malloc");
    return p;
}

template <typename T>
void up(T* d, const std::vector<T>& h) {
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "up");
}
template <typename T>
std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "down");
    return h;
}

void check(bool ok, const char* what) {
    std::printf("  %-66s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

// F16 the test's way: the reference converts the SAME bits back, so rounding is not what is measured.
uint16_t f2h(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    const uint32_t sign = (u >> 16) & 0x8000;
    const int32_t exp = (int32_t)((u >> 23) & 0xff) - 127 + 15;
    const uint32_t man = u & 0x7fffff;
    if (exp <= 0) return (uint16_t) sign;   // zero / subnormal: the test's values never go there
    if (exp >= 31) return (uint16_t)(sign | 0x7c00);
    return (uint16_t)(sign | ((uint32_t) exp << 10) | (man >> 13));
}
float h2f(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    const uint32_t exp = (h >> 10) & 0x1f;
    const uint32_t man = h & 0x3ff;
    uint32_t u;
    if (exp == 0) u = sign | (man << 13);
    else u = sign | ((exp - 15 + 127) << 23) | (man << 13);
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

}  // namespace

int main() {
    constexpr int64_t N = 2048, R = 37, V = 512;   // the shipped adapter's n_embd and rank, a small vocab
    constexpr float SCALE = 2.5f;
    std::mt19937 rng(4321);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<uint16_t> A((size_t)(N * R)), B((size_t)(R * V));
    for (auto& x : A) x = f2h(nd(rng) * 0.1f);
    for (auto& x : B) x = f2h(nd(rng) * 0.1f);
    std::vector<float> mixed1((size_t) N), logits1((size_t) V);
    for (auto& x : mixed1) x = nd(rng) * 3.0f;
    for (auto& x : logits1) x = nd(rng);

    std::string err;
    // ---- 1. not loaded: a no-op
    {
        float* dL = dalloc<float>(V);
        up(dL, logits1);
        check(k::lora_apply(mixed1.data(), dL, 1, N, V, nullptr, err) && !k::lora_loaded(),
              "not loaded: lora_apply succeeds and changes nothing");
        ck(cudaDeviceSynchronize(), "noop");
        check(down(dL, V) == logits1, "not loaded: the logits are untouched");
        cudaFree(dL);
    }

    // ---- 2/3. loaded: one row, then a full window, against the double reference
    if (!k::lora_upload(A.data(), B.data(), N, R, V, SCALE, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 2;
    }
    check(k::lora_loaded() && k::lora().scale == SCALE, "loaded: scale kept");
    uint16_t* dA = dalloc<uint16_t>(A.size());
    uint16_t* dB = dalloc<uint16_t>(B.size());
    float* dM = dalloc<float>((size_t) k::kWindowMaxT * N);
    float* dL = dalloc<float>((size_t) k::kWindowMaxT * V);
    up(dA, A);
    up(dB, B);
    up(dM, mixed1);

    auto reference = [&](const float* mx, const float* lg, int T, std::vector<float>& out) {
        out.assign((size_t) T * V, 0.0f);
        for (int64_t r = 0; r < T; ++r)
            for (int64_t v = 0; v < V; ++v) {
                double acc = 0.0;
                for (int64_t j = 0; j < R; ++j) {
                    double z = 0.0;
                    for (int64_t kk = 0; kk < N; ++kk)
                        z += (double) mx[(size_t)(r * N + kk)] * (double) h2f(A[(size_t)(kk + N * j)]);
                    acc += SCALE * z * (double) h2f(B[(size_t)(j + R * v)]);
                }
                out[(size_t)(r * V + v)] = lg[(size_t)(r * V + v)] + (float) acc;
            }
    };

    {   // one row (the solo decode's shape)
        up(dL, logits1);
        check(k::lora_apply(dM, dL, 1, N, V, nullptr, err), "apply T=1");
        ck(cudaDeviceSynchronize(), "T=1");
        std::vector<float> want;
        reference(mixed1.data(), logits1.data(), 1, want);
        const auto got = down(dL, V);
        double worst = 0.0;
        for (int64_t v = 0; v < V; ++v) worst = std::fmax(worst, std::fabs(got[v] - want[v]));
        std::printf("    T=1: max |err| %.3g\n", worst);
        check(worst < 1e-2, "T=1 matches scale * (mixed @ A) @ B added to the logits");
    }
    {   // a full window (the verify head's shape), every row its own mixed
        const int T = k::kWindowMaxT;
        std::vector<float> mx((size_t) T * N), lg((size_t) T * V);
        for (auto& x : mx) x = nd(rng) * 3.0f;
        for (auto& x : lg) x = nd(rng);
        up(dM, mx);
        up(dL, lg);
        check(k::lora_apply(dM, dL, T, N, V, nullptr, err), "apply T=kWindowMaxT");
        ck(cudaDeviceSynchronize(), "T=window");
        std::vector<float> want;
        reference(mx.data(), lg.data(), T, want);
        const auto got = down(dL, (size_t) T * V);
        double worst = 0.0;
        for (size_t i = 0; i < got.size(); ++i) worst = std::fmax(worst, std::fabs(got[i] - want[i]));
        std::printf("    T=%d: max |err| %.3g\n", T, worst);
        check(worst < 1e-2, "T=kWindowMaxT matches, row by row");
    }

    // ---- 4. refusals
    {
        check(!k::lora_apply(dM, dL, k::kWindowMaxT + 1, N, V, nullptr, err), "a window wider than the scratch is refused");
        check(!k::lora_upload(A.data(), B.data(), N, R, V, 1.0f, err), "a second upload is refused (one adapter)");
    }

    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dM);
    cudaFree(dL);
    std::printf(g_fail ? "lora_parity: %d FAILED\n" : "lora_parity: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
