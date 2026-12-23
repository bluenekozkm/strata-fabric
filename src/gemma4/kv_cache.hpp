// src/gemma4/kv_cache.hpp - the Gemma 4 KV cache (task 013): per-layer K/V device buffers with
// per-layer geometry.  An SWA layer (window g.sliding_window) gets a RING of `window` physical
// rows - position q lives at row q % window - because it only ever attends the last `window`
// positions; a full-attention layer gets a LINEAR buffer of ctx rows (position q lives at row q)
// because it attends the whole history.  Sized from --max-context up front: serve gets positions
// incrementally (GEN lines) and cannot size from a batch's total_pos.  K and V are f32 (gemma4 v1
// does not quantise the KV cache; --kv is refused by the engine).
//
// Why the ring: 25 of gemma4's 30 layers are SWA (8 kv heads x head_dim 256 = 16 KiB per position
// K+V); a linear cache at ctx 32768 would cost 25 x 32768 x 16 KiB ~ 12.8 GiB, the ring is bounded
// at 25 x 1024 x 16 KiB = 400 MiB.  The 5 full layers (2 kv heads x head_dim 512 = 8 KiB) stay
// linear: 5 x 32768 x 8 KiB = 1.28 GiB.  Total ~1.64 GiB at ctx 32768 (bytes() reports it).
//
// The kernel side is ONE additive parameter (gemma4_kernels.cuh): physical slot = (kv_start + j)
// % ring for cache index j; ring <= 0 keeps the linear slot = j, bit-identical to task 008.  The
// arithmetic (softmax, accumulation, GQA, scale) is untouched and oracle-gated by
// tests/gemma4/attention_test.cpp on the ring <= 0 path.
//
// Header-only, inline like gemma4_kernels.cuh; the engine (src/gemma4/gemma4_engine.cu) and the
// test (tests/gemma4/kv_cache_test.cpp) share this one implementation.

#pragma once

#include "strata/gemma4/geometry.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

namespace gemma4k {

struct Gemma4KvCache {
    std::vector<float*> k;        // [n_layers] per-layer device K buffer
    std::vector<float*> v;        // [n_layers] per-layer device V buffer
    std::vector<int64_t> rows;    // [n_layers] physical rows allocated (SWA: window, full: ctx)
    std::vector<int64_t> width;   // [n_layers] the row width in floats (n_head_kv * head_dim)
    std::vector<bool> swa;        // [n_layers] the layer class (copied at open)
    int64_t window = 0;           // g.sliding_window - the SWA ring size
    int64_t ctx = 0;              // the context the cache was sized for

    /// Per-layer allocation from the geometry + ctx.  Fails (false) on a non-positive shape, an
    /// SWA layer without a window, or a cudaMalloc error - a failed open leaves nothing allocated
    /// (close() runs on the error path).
    ///
    /// rows_extra: the batched-prefill margin (task 025).  An SWA ring of exactly `window` rows
    /// cannot serve a CHUNK of n_tok positions in one pass: the chunk writes n_tok positions, and
    /// the rows early in the chunk attend windows that start up to window-1 positions BEFORE the
    /// chunk's first position - positions the ring has already overwritten by the time the chunk's
    /// attention runs.  rows_extra >= n_tok - 1 keeps every row's window alive: the ring then holds
    /// the last window + rows_extra positions, a superset of every row's window.  attn_args reports
    /// the PHYSICAL ring (rows[l]) so the kernel's (kv_start + j) % ring reads the same slot
    /// slot() wrote; rows_extra = 0 keeps the task-013 shape bit for bit.
    bool open(const strata::gemma4::Gemma4Geometry& g, int64_t ctx_, int64_t rows_extra = 0) {
        if (ctx_ <= 0 || g.n_layers <= 0) return false;
        bool any_swa = false;
        for (int64_t l = 0; l < g.n_layers; ++l) any_swa = any_swa || g.is_swa[(size_t) l];
        if (any_swa && g.sliding_window <= 0) return false;
        close();
        ctx = ctx_;
        window = g.sliding_window;
        k.assign((size_t) g.n_layers, nullptr);
        v.assign((size_t) g.n_layers, nullptr);
        rows.resize((size_t) g.n_layers);
        width.resize((size_t) g.n_layers);
        swa.assign((size_t) g.n_layers, false);
        for (int64_t l = 0; l < g.n_layers; ++l) {
            const int64_t nkv = g.n_head_kv[(size_t) l];
            const int64_t hd = g.head_dim[(size_t) l];
            if (nkv <= 0 || hd <= 0) { close(); return false; }
            const bool s = g.is_swa[(size_t) l];
            swa[(size_t) l] = s;
            rows[(size_t) l] = s ? window + rows_extra : ctx;
            width[(size_t) l] = nkv * hd;
            const size_t bytes = (size_t) rows[(size_t) l] * (size_t) width[(size_t) l] * sizeof(float);
            if (cudaMalloc(&k[(size_t) l], bytes) != cudaSuccess ||
                cudaMalloc(&v[(size_t) l], bytes) != cudaSuccess) {
                close();
                return false;
            }
        }
        return true;
    }

    void close() {
        for (float* p : k) if (p) (void) cudaFree(p);
        for (float* p : v) if (p) (void) cudaFree(p);
        k.clear();
        v.clear();
        rows.clear();
        width.clear();
        swa.clear();
        window = 0;
        ctx = 0;
    }

    /// The physical row holding absolute position `pos`: an SWA layer wraps inside the ring
    /// (pos % rows), a full layer is linear (pos).  The caller guarantees pos < rows (the engine
    /// guards the ctx bound before the decode loop).
    int64_t slot(int64_t l, int64_t pos) const {
        return swa[(size_t) l] ? pos % rows[(size_t) l] : pos;
    }

    /// Store this position's K/V row (nkv * hd floats each, device side) at the layer's slot for
    /// `pos` - two async D2D copies, queued in the caller's stream order (the default stream here).
    cudaError_t write(int64_t l, int64_t pos, const float* k_dev, const float* v_dev, int64_t nkv,
                      int64_t hd) {
        const size_t row = (size_t) slot(l, pos) * (size_t) width[(size_t) l];
        const size_t bytes = (size_t) nkv * hd * sizeof(float);
        cudaError_t e = cudaMemcpyAsync(k[(size_t) l] + row, k_dev, bytes, cudaMemcpyDeviceToDevice);
        if (e != cudaSuccess) return e;
        return cudaMemcpyAsync(v[(size_t) l] + row, v_dev, bytes, cudaMemcpyDeviceToDevice);
    }

    /// The attention kernel's cache arguments for layer l at position pos (the kernel's contract,
    /// gemma4_kernels.cuh's header: the attended ABSOLUTE range for a q row at position p is
    /// [max(kv_start, p - window + 1), min(p, kv_start + n_kv - 1)]).
    ///
    /// Derivation - SWA layer (attention window w, ring of rows[l] >= w rows, position p >= 0): the
    /// cache must hold exactly the last w positions [max(0, p - w + 1), p], so
    ///     kv_start = max(0, p - w + 1),  n_kv = p + 1 - kv_start = min(p + 1, w).
    /// Then lo = max(kv_start, p - w + 1) = kv_start and hi = min(p, kv_start + n_kv - 1) = p
    /// (kv_start + n_kv - 1 = p): the attended range is [max(0, p - w + 1), p], the SWA window.
    /// The PHYSICAL ring is rows[l] (window + the batched-prefill margin, task 025), NOT the
    /// attention window: cache index j holds absolute position kv_start + j and reads physical row
    /// (kv_start + j) % rows[l] - exactly where write() put it (slot(l, pos) = pos % rows[l]).
    /// With rows[l] = w (no margin) this is the task-013 shape bit for bit; with a margin the ring
    /// simply holds older positions too, which a chunked prefill's early rows still need.
    /// Edge cases: p < w - 1 -> kv_start 0, n_kv p + 1 (the history so far, no wrap yet);
    /// p = w - 1 -> the ring first fills (0, w); p = w -> position 0 evicted (1, w).
    ///
    /// Full layer (linear, ring 0): kv_start = 0, n_kv = p + 1, ring = 0 - with the kernel's
    /// window 0 the attended range is [0, p], the whole history, over the linear cache.
    void attn_args(int64_t l, int64_t pos, int* kv_start, int* n_kv, int* ring) const {
        if (swa[(size_t) l]) {
            *kv_start = (int) (pos - window + 1 > 0 ? pos - window + 1 : 0);
            *n_kv = (int) (pos + 1 < window ? pos + 1 : window);
            *ring = (int) rows[(size_t) l];
        } else {
            *kv_start = 0;
            *n_kv = (int) (pos + 1);
            *ring = 0;
        }
    }

    /// The allocated bytes (K + V, f32) - the budget report.
    int64_t bytes() const {
        int64_t n = 0;
        for (size_t l = 0; l < rows.size(); ++l)
            n += rows[l] * width[l] * (int64_t) sizeof(float) * 2;
        return n;
    }
};

}  // namespace gemma4k
