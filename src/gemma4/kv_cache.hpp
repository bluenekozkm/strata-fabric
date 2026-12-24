// src/gemma4/kv_cache.hpp - the Gemma 4 KV cache (task 013): per-layer K/V device buffers with
// per-layer geometry.  An SWA layer (window g.sliding_window) gets a RING of `window` physical
// rows - position q lives at row q % window - because it only ever attends the last `window`
// positions; a full-attention layer gets a LINEAR buffer of ctx rows (position q lives at row q)
// because it attends the whole history.  Sized from --max-context up front: serve gets positions
// incrementally (GEN lines) and cannot size from a batch's total_pos.
//
// Why the ring: 25 of gemma4's 30 layers are SWA (8 kv heads x head_dim 256 = 16 KiB per position
// K+V); a linear cache at ctx 32768 would cost 25 x 32768 x 16 KiB ~ 12.8 GiB, the ring is bounded
// at 25 x 1024 x 16 KiB = 400 MiB.  The 5 full layers (2 kv heads x head_dim 512 = 8 KiB) stay
// linear: 5 x 32768 x 8 KiB = 1.28 GiB.  Total ~1.64 GiB at ctx 32768 (bytes() reports it).
//
// Two independent axes on top of that shape (the qwen4 config's flags, gemma4's spellings):
//
//   --kv int8 (KvFormat::Int8): the rows are int8 codes + one fp32 scale per 64-value block
//   ([rows][width / kKvQ8Block]), half the bytes of the bf16 rows.  The write kernel quantises
//   each row (scale = amax / 127 per block); the attention kernels dequantise on their read, so
//   the math contract (q . k, softmax, p . v) is untouched - the deviation is the quantisation
//   itself, the same class as the bf16 operands the WMMA path already documents.  --kv fp16 keeps
//   the bf16 rows (the task-013 storage; the name matches the main engine's flag).
//
//   --kv k8v4 (KvFormat::Hybrid): the main engine's hybrid - K stays UNROTATED int8 (the exact
//   scores of the int8 format), V is rotated by the orthonormal Walsh-Hadamard transform of its
//   head_dim (the main engine's q4_0 rotation, kv_q4.hpp / hadamard_rows) and stored as Q4_0:
//   32-value blocks of an fp16 scale + 16 nibble bytes (block_q4_0's 18-byte layout, copied from
//   include/strata/kernels/kv_q4.hpp).  The write kernel rotates each V row, then quantises it;
//   the attention dequantises V on its read and UN-ROTATES its output row (H is self-inverse, so
//   the p . v mix of rotated values rotates back - the main engine's layer.cpp:1329).  The scores
//   never see the rotation: q and K are both unrotated.
//
//   --kv-resident N (streaming): a full layer's K/V lives in PINNED, device-mapped host RAM for
//   the whole context, and VRAM holds only the newest N cells (a ring of N rows, position q at
//   row q % N).  The attention reads the hot cells from the VRAM ring exactly as the ring contract
//   describes (kv_start 0, n_kv pos + 1, ring N); positions older than the window (a <
//   hot_start = max(0, pos - N + 1)) are read from the host copy's linear rows over the link.  A
//   context of N cells or fewer never touches the host copy - it runs at full device speed, which
//   is the main engine's promise for --kv-resident.  SWA layers never stream: their ring is the
//   window (1024 rows), already small.  The freed VRAM goes to the expert tier's slots.
//
// The kernel side stays ONE contract (gemma4_kernels.cuh's header): physical slot = (kv_start +
// j) % ring for cache index j; ring <= 0 keeps the linear slot = j.  Streaming adds the host
// fallback (KvView's cold copies + hot_start); the arithmetic (softmax, accumulation, GQA, scale)
// is untouched and oracle-gated by tests/gemma4/attention_test.cpp on the no-stream path.
//
// Header-only, inline like gemma4_kernels.cuh; the engine (src/gemma4/gemma4_engine.cu) and the
// test (tests/gemma4/kv_cache_test.cpp) share this one implementation.  gemma4_kernels.cuh
// includes this file for the view structs; neither direction defines a __global__ kernel here.

#pragma once

#include "strata/gemma4/geometry.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

namespace gemma4k {

/// The KV storage format (--kv).  Bf16: the task-013 rows.  Int8: codes + fp32 scales per
/// 64-value block (kKvQ8Block), half the bytes.  Hybrid (k8v4): K as int8, V as the q4_0 rows
/// rotated by the orthonormal FWHT of head_dim (the main engine's k8v4).
enum class KvFormat { Bf16 = 0, Int8 = 1, Hybrid = 2 };

/// Values per int8 scale block - the main engine's int8 KV uses 64 (generate.cpp's --kv int8).
constexpr int64_t kKvQ8Block = 64;

/// The hybrid's V block: q4_0 - 32 values per block, one fp16 scale + 16 nibble bytes (18 B),
/// the layout of include/strata/kernels/kv_q4.hpp's block_q4_0.
constexpr int64_t kKvQ4Block = 32;
constexpr int64_t kKvQ4BlockBytes = 18;

/// The smallest --kv-resident window the engine honours (the main engine's qsa_kv_resident_min):
/// below it the window would thrash, so the value is raised to it.
constexpr int64_t kKvResidentMin = 20480;

/// Where one layer's K/V lives for one attention launch: the device copy (bf16 rows, int8
/// codes + scales, or the hybrid's int8 K + q4_0 V) and - under --kv-resident - the host cold
/// copy (pinned, device-mapped, the SAME format).  hot_start is the absolute position the device
/// window covers from; < 0: nothing streams, the device copy is all there is.  The layout inside
/// every copy is the cache's: [slot][n_head_kv][head_dim]; the scales
/// [slot][n_head_kv * head_dim / kKvQ8Block]; the hybrid's V [slot][n_head_kv] rows of
/// head_dim / kKvQ4Block q4_0 blocks (kKvQ4BlockBytes each).
struct KvView {
    const uint16_t* k16 = nullptr;   // device bf16 K rows
    const uint16_t* v16 = nullptr;
    const int8_t* kc = nullptr;      // device int8 K codes (non-null: the int8 or hybrid format)
    const int8_t* vc = nullptr;
    const float* ks = nullptr;       // device K scales [slot][width / kKvQ8Block]
    const float* vs = nullptr;
    const uint8_t* vq = nullptr;     // device V q4_0 blocks (hybrid only)
    const uint16_t* hk16 = nullptr;  // host cold bf16 K rows [pos][...] (mapped; int8 format: null)
    const uint16_t* hv16 = nullptr;
    const int8_t* hkc = nullptr;     // host cold int8 K codes
    const int8_t* hvc = nullptr;
    const float* hks = nullptr;      // host cold K scales
    const float* hvs = nullptr;
    const uint8_t* hvq = nullptr;    // host cold V q4_0 blocks (hybrid + streaming)
    int hot_start = -1;              // < 0: no streaming
};

/// Where one layer's K/V rows are WRITTEN (the write kernel's destination set): the device copy
/// (its ring) always, the host cold copy (linear rows) when the layer streams.  Same pointers as
/// KvView's, writable; ring / host_ring are the two wrap sizes (0: linear).
struct KvWriteView {
    uint16_t* k16 = nullptr;
    uint16_t* v16 = nullptr;
    int8_t* kc = nullptr;
    int8_t* vc = nullptr;
    float* ks = nullptr;             // device scales
    float* vs = nullptr;
    uint8_t* vq = nullptr;           // device V q4_0 blocks (hybrid only)
    uint16_t* hk16 = nullptr;        // host cold (null: the layer does not stream)
    uint16_t* hv16 = nullptr;
    int8_t* hkc = nullptr;
    int8_t* hvc = nullptr;
    float* hks = nullptr;
    float* hvs = nullptr;
    uint8_t* hvq = nullptr;          // host cold V q4_0 blocks (hybrid + streaming)
    int ring = 0;                    // the device copy's ring (0: linear)
    int host_ring = 0;               // the host copy's ring (always 0: the host holds the context)
    int head_dim = 0;                // the layer's head_dim (hybrid: rotate + block each V row)
};

struct Gemma4KvCache {
    std::vector<void*> k;         // [n_layers] device K: uint16_t* rows (bf16) / int8_t* codes (int8)
    std::vector<void*> v;         // [n_layers] device V, same
    std::vector<float*> ks;       // [n_layers] device K scales (int8); null otherwise
    std::vector<float*> vs;
    std::vector<void*> hk;        // [n_layers] host cold K rows, the DEVICE-mapped pointer (streaming; null otherwise)
    std::vector<void*> hv;
    std::vector<float*> hks;      // [n_layers] host cold K scales (streaming int8)
    std::vector<float*> hvs;
    std::vector<void*> hk_raw;    // [n_layers] the host allocations' HOST pointers (cudaFreeHost)
    std::vector<void*> hv_raw;
    std::vector<void*> hks_raw;
    std::vector<void*> hvs_raw;
    std::vector<int64_t> rows;      // [n_layers] DEVICE physical rows (SWA: window + margin, full: ctx or the window)
    std::vector<int64_t> dev_ring;  // [n_layers] the ring a device write/read wraps at (0: linear)
    std::vector<int64_t> width;     // [n_layers] the row width in floats (n_head_kv * head_dim)
    std::vector<int64_t> n_head_kv; // [n_layers] the kv head count (copied at open; the hybrid's V rows)
    std::vector<int64_t> head_dim;  // [n_layers] the head dim (copied at open; the hybrid's rotation + blocks)
    std::vector<int64_t> host_rows; // [n_layers] host cold rows (ctx when streaming, else 0)
    std::vector<bool> swa;          // [n_layers] the layer class (copied at open)
    KvFormat fmt = KvFormat::Bf16;
    int64_t window = 0;             // g.sliding_window - the SWA ring size
    int64_t ctx = 0;                // the context the cache was sized for
    int64_t stream_cells = 0;       // the honoured --kv-resident window (0: off)

    /// One slot's V in the hybrid's q4_0 pool: n_head_kv rows of head_dim / kKvQ4Block blocks,
    /// kKvQ4BlockBytes each.
    int64_t vq_row(int64_t l) const {
        return n_head_kv[(size_t) l] * (head_dim[(size_t) l] / kKvQ4Block) * kKvQ4BlockBytes;
    }

    /// Per-layer allocation from the geometry + ctx.  Fails (false) on a non-positive shape, an
    /// SWA layer without a window, an int8 layer whose width is not a multiple of kKvQ8Block, or
    /// a cudaMalloc / cudaHostAlloc error - a failed open leaves nothing allocated (close() runs
    /// on the error path).
    ///
    /// rows_extra: the batched-prefill margin (task 025).  An SWA ring of exactly `window` rows
    /// cannot serve a CHUNK of n_tok positions in one pass: the chunk writes n_tok positions, and
    /// the rows early in the chunk attend windows that start up to window-1 positions BEFORE the
    /// chunk's first position - positions the ring has already overwritten by the time the chunk's
    /// attention runs.  rows_extra >= n_tok - 1 keeps every row's window alive: the ring then holds
    /// the last window + rows_extra positions, a superset of every row's window.  attn_args reports
    /// the PHYSICAL ring (rows[l]) so the kernel's (kv_start + j) % ring reads the same slot
    /// slot() wrote; rows_extra = 0 keeps the task-013 shape bit for bit.
    ///
    /// fmt: the storage (Bf16 rows / Int8 codes + scales).  stream_cells > 0 (--kv-resident): the
    /// full layers' K/V go to pinned, device-mapped host RAM for the whole context and their VRAM
    /// holds a ring of max(stream_cells, kKvResidentMin) rows (clamped down to ctx - a window of
    /// the whole context IS the unstreamed shape); SWA layers stay device-only.
    bool open(const strata::gemma4::Gemma4Geometry& g, int64_t ctx_, int64_t rows_extra = 0,
              KvFormat fmt_ = KvFormat::Bf16, int64_t stream_req = 0) {
        if (ctx_ <= 0 || g.n_layers <= 0) return false;
        bool any_swa = false;
        for (int64_t l = 0; l < g.n_layers; ++l) any_swa = any_swa || g.is_swa[(size_t) l];
        if (any_swa && g.sliding_window <= 0) return false;
        close();
        ctx = ctx_;
        window = g.sliding_window;
        fmt = fmt_;
        // the honoured window: the min raised to kKvResidentMin, clamped down to ctx (a window of
        // the whole context IS the unstreamed shape)
        const int64_t want = stream_req > 0 ? std::max(stream_req, kKvResidentMin) : 0;
        stream_cells = want > ctx_ ? ctx_ : want;
        k.assign((size_t) g.n_layers, nullptr);
        v.assign((size_t) g.n_layers, nullptr);
        ks.assign((size_t) g.n_layers, nullptr);
        vs.assign((size_t) g.n_layers, nullptr);
        hk.assign((size_t) g.n_layers, nullptr);
        hv.assign((size_t) g.n_layers, nullptr);
        hks.assign((size_t) g.n_layers, nullptr);
        hvs.assign((size_t) g.n_layers, nullptr);
        hk_raw.assign((size_t) g.n_layers, nullptr);
        hv_raw.assign((size_t) g.n_layers, nullptr);
        hks_raw.assign((size_t) g.n_layers, nullptr);
        hvs_raw.assign((size_t) g.n_layers, nullptr);
        rows.resize((size_t) g.n_layers);
        dev_ring.resize((size_t) g.n_layers);
        width.resize((size_t) g.n_layers);
        n_head_kv.resize((size_t) g.n_layers);
        head_dim.resize((size_t) g.n_layers);
        host_rows.assign((size_t) g.n_layers, 0);
        swa.assign((size_t) g.n_layers, false);
        for (int64_t l = 0; l < g.n_layers; ++l) {
            const int64_t nkv = g.n_head_kv[(size_t) l];
            const int64_t hd = g.head_dim[(size_t) l];
            if (nkv <= 0 || hd <= 0) { close(); return false; }
            if ((fmt_ == KvFormat::Int8 || fmt_ == KvFormat::Hybrid) && (nkv * hd) % kKvQ8Block != 0) {
                close();
                return false;
            }
            // the hybrid's V: q4_0 blocks of 32 within one head (hd a multiple of it), and the
            // rotation's FWHT needs a power-of-two head_dim the kernel's shared fits (<= 512)
            if (fmt_ == KvFormat::Hybrid &&
                (hd % kKvQ8Block != 0 || (hd & (hd - 1)) != 0 || hd > 512)) {
                close();
                return false;
            }
            const bool s = g.is_swa[(size_t) l];
            swa[(size_t) l] = s;
            n_head_kv[(size_t) l] = nkv;
            head_dim[(size_t) l] = hd;
            const bool stream = stream_cells > 0 && !s;
            rows[(size_t) l] = s ? window + rows_extra : (stream ? stream_cells : ctx_);
            dev_ring[(size_t) l] = (s || stream) ? rows[(size_t) l] : 0;
            width[(size_t) l] = nkv * hd;
            if (stream) host_rows[(size_t) l] = ctx_;
            if (!alloc_layer((size_t) l, rows[(size_t) l]) ||
                (stream && !alloc_host((size_t) l, ctx_))) {
                close();
                return false;
            }
        }
        return true;
    }

    void close() {
        for (void* p : k) if (p) (void) cudaFree(p);
        for (void* p : v) if (p) (void) cudaFree(p);
        for (float* p : ks) if (p) (void) cudaFree(p);
        for (float* p : vs) if (p) (void) cudaFree(p);
        for (void* p : hk_raw) if (p) (void) cudaFreeHost(p);
        for (void* p : hv_raw) if (p) (void) cudaFreeHost(p);
        for (void* p : hks_raw) if (p) (void) cudaFreeHost(p);
        for (void* p : hvs_raw) if (p) (void) cudaFreeHost(p);
        k.clear();
        v.clear();
        ks.clear();
        vs.clear();
        hk.clear();
        hv.clear();
        hks.clear();
        hvs.clear();
        hk_raw.clear();
        hv_raw.clear();
        hks_raw.clear();
        hvs_raw.clear();
        rows.clear();
        dev_ring.clear();
        width.clear();
        n_head_kv.clear();
        head_dim.clear();
        host_rows.clear();
        swa.clear();
        window = 0;
        ctx = 0;
        stream_cells = 0;
        fmt = KvFormat::Bf16;
    }

    /// The physical DEVICE row holding absolute position `pos`: an SWA layer wraps inside the ring
    /// (pos % rows), a streamed full layer wraps inside its window, an unstreamed full layer is
    /// linear (pos).  The caller guarantees pos < rows (the engine guards the ctx bound before the
    /// decode loop).
    int64_t slot(int64_t l, int64_t pos) const {
        return dev_ring[(size_t) l] > 0 ? pos % rows[(size_t) l] : pos;
    }

    /// The attention kernel's cache arguments for layer l at position pos (the kernel's contract,
    /// gemma4_kernels.cuh's header: the attended ABSOLUTE range for a q row at position p is
    /// [max(kv_start, p - window + 1), min(p, kv_start + n_kv - 1)))).
    ///
    /// Derivation - SWA layer (attention window w, ring of rows[l] >= w rows, position p >= 0): the
    /// cache must hold exactly the last w positions [max(0, p - w + 1), p], so
    ///     kv_start = max(0, p - w + 1),  n_kv = p + 1 - kv_start = min(p + 1, w).
    /// Then lo = max(kv_start, p - w + 1) = kv_start and hi = min(p, kv_start + n_kv - 1) = p
    /// (kv_start + n_kv - 1 = p): the attended range is [max(0, p - w + 1), p], the SWA window.
    /// The PHYSICAL ring is rows[l] (window + the batched-prefill margin, task 025), NOT the
    /// attention window: cache index j holds absolute position kv_start + j and reads physical row
    /// (kv_start + j) % rows[l] - exactly where write() put it.
    /// Edge cases: p < w - 1 -> kv_start 0, n_kv p + 1 (the history so far, no wrap yet);
    /// p = w - 1 -> the ring first fills (0, w); p = w -> position 0 evicted (1, w).
    ///
    /// Full layer, unstreamed (linear, ring 0): kv_start = 0, n_kv = p + 1, ring = 0 - with the
    /// kernel's window 0 the attended range is [0, p], the whole history, over the linear cache.
    ///
    /// Full layer, streamed (--kv-resident, window N): kv_start = 0, n_kv = p + 1, ring = N - the
    /// kernel reads the device window's ring exactly as an SWA ring (cache index j = absolute
    /// position j, physical row j % N, where write() put it), and hot_start marks where the host
    /// cold copy takes over: positions below hot_start = max(0, p - N + 1) are older than the
    /// window and live in the host copy's linear rows.
    void attn_args(int64_t l, int64_t pos, int* kv_start, int* n_kv, int* ring, int* hot_start) const {
        const int64_t N = stream_cells;
        if (swa[(size_t) l]) {
            *kv_start = (int) (pos - window + 1 > 0 ? pos - window + 1 : 0);
            *n_kv = (int) (pos + 1 < window ? pos + 1 : window);
            *ring = (int) rows[(size_t) l];
            if (hot_start) *hot_start = -1;
        } else if (N > 0) {
            *kv_start = 0;
            *n_kv = (int) (pos + 1);
            *ring = (int) N;
            if (hot_start) *hot_start = (int) (pos - N + 1 > 0 ? pos - N + 1 : 0);
        } else {
            *kv_start = 0;
            *n_kv = (int) (pos + 1);
            *ring = 0;
            if (hot_start) *hot_start = -1;
        }
    }

    /// The 5-argument form (no hot_start): the callers that do not stream.
    void attn_args(int64_t l, int64_t pos, int* kv_start, int* n_kv, int* ring) const {
        int hot = 0;
        attn_args(l, pos, kv_start, n_kv, ring, &hot);
    }

    /// The kernel's view of layer l at position pos: the device copy's pointers (bf16 rows or
    /// int8 codes + scales), the host cold copy when layer l streams, and hot_start (attn_args'
    /// derivation).  One call per launch; the engine hands it to the attention kernel.
    KvView view(int64_t l, int64_t pos) const {
        KvView kv;
        const bool streamed = host_rows[(size_t) l] > 0;
        if (fmt == KvFormat::Int8 || fmt == KvFormat::Hybrid) {
            kv.kc = (const int8_t*) k[(size_t) l];
            kv.ks = ks[(size_t) l];
            if (fmt == KvFormat::Hybrid) {
                kv.vq = (const uint8_t*) v[(size_t) l];
                if (streamed) kv.hvq = (const uint8_t*) hv[(size_t) l];
            } else {
                kv.vc = (const int8_t*) v[(size_t) l];
                kv.vs = vs[(size_t) l];
                if (streamed) {
                    kv.hvc = (const int8_t*) hv[(size_t) l];
                    kv.hvs = hvs[(size_t) l];
                }
            }
            if (streamed) {
                kv.hkc = (const int8_t*) hk[(size_t) l];
                kv.hks = hks[(size_t) l];
            }
        } else {
            kv.k16 = (const uint16_t*) k[(size_t) l];
            kv.v16 = (const uint16_t*) v[(size_t) l];
            if (streamed) {
                kv.hk16 = (const uint16_t*) hk[(size_t) l];
                kv.hv16 = (const uint16_t*) hv[(size_t) l];
            }
        }
        int kv_start = 0, n_kv = 0, ring = 0;
        attn_args(l, pos, &kv_start, &n_kv, &ring, &kv.hot_start);
        return kv;
    }

    /// The write kernel's destination set for layer l (the pointers + the two rings); the caller
    /// passes the f32 source rows, the width and the token count to gemma4k::kv_write.
    KvWriteView write_view(int64_t l) const {
        KvWriteView w;
        w.ring = (int) dev_ring[(size_t) l];
        w.head_dim = (int) head_dim[(size_t) l];
        const bool streamed = host_rows[(size_t) l] > 0;
        if (fmt == KvFormat::Int8 || fmt == KvFormat::Hybrid) {
            w.kc = (int8_t*) k[(size_t) l];
            w.ks = ks[(size_t) l];
            if (fmt == KvFormat::Hybrid) {
                w.vq = (uint8_t*) v[(size_t) l];
                if (streamed) w.hvq = (uint8_t*) hv[(size_t) l];
            } else {
                w.vc = (int8_t*) v[(size_t) l];
                w.vs = vs[(size_t) l];
                if (streamed) {
                    w.hvc = (int8_t*) hv[(size_t) l];
                    w.hvs = hvs[(size_t) l];
                }
            }
            if (streamed) {
                w.hkc = (int8_t*) hk[(size_t) l];
                w.hks = hks[(size_t) l];
            }
        } else {
            w.k16 = (uint16_t*) k[(size_t) l];
            w.v16 = (uint16_t*) v[(size_t) l];
            if (streamed) {
                w.hk16 = (uint16_t*) hk[(size_t) l];
                w.hv16 = (uint16_t*) hv[(size_t) l];
            }
        }
        return w;
    }

    /// The allocated DEVICE bytes (K + V: rows, or codes + scales, or the hybrid's int8 K +
    /// q4_0 V pool) - the budget report.
    int64_t bytes() const {
        int64_t n = 0;
        for (size_t l = 0; l < rows.size(); ++l) {
            if (fmt == KvFormat::Hybrid) {
                n += rows[l] * width[l];                                   // K codes
                n += rows[l] * (width[l] / kKvQ8Block) * (int64_t) sizeof(float);   // K scales
                n += rows[l] * vq_row((int64_t) l);                        // V q4_0 pool
                continue;
            }
            const int64_t w = width[l] * (int64_t) (fmt == KvFormat::Int8 ? 1 : 2);
            n += rows[l] * w * 2;   // K + V
            if (fmt == KvFormat::Int8)
                n += rows[l] * (width[l] / kKvQ8Block) * (int64_t) sizeof(float) * 2;
        }
        return n;
    }

    /// The allocated HOST bytes (the streamed cold copies) - 0 when nothing streams.
    int64_t host_bytes() const {
        int64_t n = 0;
        for (size_t l = 0; l < rows.size(); ++l) {
            if (host_rows[l] <= 0) continue;
            if (fmt == KvFormat::Hybrid) {
                n += host_rows[l] * width[l];
                n += host_rows[l] * (width[l] / kKvQ8Block) * (int64_t) sizeof(float);
                n += host_rows[l] * vq_row((int64_t) l);
                continue;
            }
            const int64_t w = width[l] * (int64_t) (fmt == KvFormat::Int8 ? 1 : 2);
            n += host_rows[l] * w * 2;
            if (fmt == KvFormat::Int8)
                n += host_rows[l] * (width[l] / kKvQ8Block) * (int64_t) sizeof(float) * 2;
        }
        return n;
    }

private:
    /// One layer's device allocation: n_rows x width, bf16 (uint16_t) or int8 (codes + scales);
    /// the hybrid's K is int8 and its V the q4_0 pool (vq_row bytes per slot).
    bool alloc_layer(size_t l, int64_t n_rows) {
        const int64_t w = width[l];
        const bool q8k = fmt == KvFormat::Int8 || fmt == KvFormat::Hybrid;
        const size_t code_bytes = q8k ? (size_t) n_rows * (size_t) w
                                      : (size_t) n_rows * (size_t) w * sizeof(uint16_t);
        if (cudaMalloc(&k[l], code_bytes) != cudaSuccess) return false;
        if (fmt == KvFormat::Hybrid) {
            const size_t v_bytes = (size_t) n_rows * (size_t) vq_row((int64_t) l);
            if (cudaMalloc(&v[l], v_bytes) != cudaSuccess) return false;
        } else if (cudaMalloc(&v[l], code_bytes) != cudaSuccess) return false;
        if (q8k) {
            const size_t scale_bytes = (size_t) n_rows * (size_t) (w / kKvQ8Block) * sizeof(float);
            if (cudaMalloc(&ks[l], scale_bytes) != cudaSuccess) return false;
            // the hybrid's V scales live inside the q4_0 blocks - no separate V scale run
            if (fmt == KvFormat::Int8 && cudaMalloc(&vs[l], scale_bytes) != cudaSuccess) return false;
        }
        return true;
    }

    /// One streamed layer's host allocation: the cold copy in the SAME format as the device copy,
    /// pinned (cudaHostAllocMapped) with its device-mapped pointer for the kernels' reads.
    bool alloc_host(size_t l, int64_t n_rows) {
        const int64_t w = width[l];
        const bool q8k = fmt == KvFormat::Int8 || fmt == KvFormat::Hybrid;
        const size_t code_bytes = q8k ? (size_t) n_rows * (size_t) w
                                      : (size_t) n_rows * (size_t) w * sizeof(uint16_t);
        if (!host_alloc(&hk_raw[l], &hk[l], code_bytes)) return false;
        if (fmt == KvFormat::Hybrid) {
            const size_t v_bytes = (size_t) n_rows * (size_t) vq_row((int64_t) l);
            if (!host_alloc(&hv_raw[l], &hv[l], v_bytes)) return false;
        } else if (!host_alloc(&hv_raw[l], &hv[l], code_bytes)) return false;
        if (q8k) {
            const size_t scale_bytes = (size_t) n_rows * (size_t) (w / kKvQ8Block) * sizeof(float);
            if (!host_alloc(&hks_raw[l], &hks[l], scale_bytes)) return false;
            if (fmt == KvFormat::Int8 && !host_alloc(&hvs_raw[l], &hvs[l], scale_bytes)) return false;
        }
        return true;
    }

    /// cudaHostAlloc(mapped) + the device-mapped pointer; on failure the host block is freed and
    /// false returned (a half-streamed cache is worse than none).  TH / TD are the two pointer
    /// types stored (the raw block's and the view's, void* / float*); the CUDA runtime takes
    /// void* of the pointer itself.
    template <typename TH, typename TD>
    static bool host_alloc(TH** host_out, TD** dev_out, size_t bytes) {
        if (cudaHostAlloc((void**) host_out, bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess)
            return false;
        if (cudaHostGetDevicePointer((void**) dev_out, *host_out, 0) != cudaSuccess) {
            (void) cudaFreeHost(*host_out);
            *host_out = nullptr;
            return false;
        }
        return true;
    }
};

}  // namespace gemma4k