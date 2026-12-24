// src/gemma4/gemma4_engine.cu - strata-gemma4: the engine path for Gemma 4 26B-A4B (GGUF architecture gemma4),
// the same shape as Qwen3.6's (src/qwen35): a library `strata` switches to for a gemma4 model (the family switch)
// and a strata-gemma4 executable around the same entry point.  Built from Strata's kernels like q36_engine.cu:
// the weights straight from the GGUF, the per-layer geometry contract of include/strata/gemma4/geometry.hpp, the
// complete tensor tables of include/strata/gemma4/layout.hpp.
//
// Task 010 adds the forward: one greedy token at a time - token_embd[tok] * sqrt(n_embd) -> the 30 blocks of
// include/strata/gemma4/host_reference.hpp's block_forward (the per-layer ops are gemma4k's kernels from tasks
// 007-009, included below; the projections the block needs but no kernel batch provides yet are the small
// dequant-on-the-fly matvec kernels of this file) -> output_norm -> the tied head (token_embd, Q6_K, dequant
// on the fly - no repack: the 26B file is 16.8 GB against 16 GB of VRAM, and the head alone is 577 MiB) ->
// the logit softcap (the graph's three steps, third_party/strata-llama/src/models/gemma4.cpp:426-429) ->
// the pick: the greedy argmax, or a request's sampling chain (strata::kernels::sample_tokens - the same
// one the qwen4 engine runs: penalties -> top_k -> top_p -> min_p -> temperature -> Philox draw) when the
// request's GEN keys name one.  The per-position layer dump is llama.cpp's "l_out-N" (gemma4.cpp:398: the block output AFTER
// the layer_output_scale multiply, gemma4.cpp:392-393) in the [pos][layer][n_embd] f32 layout the reference
// dumper writes; the full-logits dump is the POST-softcap logits of every greedy step (the reference graph
// softcaps in-graph, so its dumps are post-softcap too).
//
// Memory: the GGUF is mmap'd (strata::GgufModel) and only its metadata and tensor directory are read at open -
// the 16.8 GB model file is never materialised here.  The loader uploads the small tensors (every norm, the
// router weight/scales, output_norm, rope_freqs) as f32 and every projection / the embedding as its GGUF
// bytes (cudaMalloc + cudaMemcpy, task 004's pattern).  The experts are the exception (STEP-1a, qwen4's
// management logic): 128 fused gate_up slabs + 128 down slabs per layer are ~14.4 GB - more than the VRAM -
// so they live in the VRAM expert cache (strata::core::ExpertCache, the same class the Qwen4 path uses:
// slot arena + residency table + per-layer admission + compulsory-miss fills), a RAM complement
// (--resident-budget-gib) holds the experts no slot holds, and the file's own mmap streams the rest.  One
// expert's blob is its GGUF bytes unchanged - [gate_up slab][down slab] - no repack.  The kernel takes one
// device pointer per routed expert (expert_ffn_gelu_ptrs), so a cache hit reads its slot with no copy at
// all.  --expert-cache 0 falls back to staging every routed expert (the pre-cache path's bytes).
// Nothing is dequantised on the host anywhere: every quantised tensor is dequantised in the kernels
// (gemma4k::dev_dequant_elem, bitwise against the host reference's strata::dequantize_*).
#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/expert_cache.hpp"    // STEP-1a: the VRAM expert tier (qwen4's ExpertCache)
#include "strata/core/expert_source.hpp"   // host_available_memory: the RAM guard for the complement
#include "strata/gemma4/engine.hpp"
#include "strata/gemma4/geometry.hpp"
#include "strata/gemma4/images.hpp"
#include "strata/gemma4/layout.hpp"
#include "strata/kernels/sampler.hpp"   // the family's sampler chain (penalties -> top_k -> top_p -> min_p -> temperature)
#if defined(STRATA_GEMMA4_TENSOR_CORE)
#include "strata/prefill/gemm.hpp"   // step 1: the prefill subsystem's tensor-core GEMM (hipBLASLt / WMMA)
#endif

#include "gemma4_kernels.cuh"   // tasks 007-009's kernels (ONE translation unit includes them: this file)
#include "gemma4_cpu_expert.hpp" // the CPU expert path's math (decode's misses, host side)
#include "kv_cache.hpp"         // task 013: the SWA ring + full-history KV cache

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#include <io.h>
#else
#include <unistd.h>
#endif

namespace {

#define CK(x)                                                                                                          \
    do {                                                                                                               \
        cudaError_t e_ = (x);                                                                                          \
        if (e_ != cudaSuccess) {                                                                                       \
            std::fprintf(stderr, "strata-gemma4: %s failed: %s (%s:%d)\n", #x, cudaGetErrorString(e_), __FILE__, __LINE__); \
            std::exit(1);                                                                                              \
        }                                                                                                              \
    } while (0)

using Clock = std::chrono::steady_clock;
namespace cpe = strata::gemma4::cpu;   // the CPU expert path's math
double ms_since(const Clock::time_point& t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

/// The spin-loop pause: x86's PAUSE yields the SMT sibling's issue slot (the pool's workers
/// spin between layers); elsewhere a no-op (the spin budget bounds the burn regardless).
inline void cpu_pause() {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#else
    std::this_thread::yield();
#endif
}

std::vector<int32_t> parse_ids(const char* s) {
    std::vector<int32_t> v;
    while (*s) {
        while (*s == ',' || *s == ' ') ++s;
        if (!*s) break;
        char* e = nullptr;
        const long x = std::strtol(s, &e, 10);
        if (e == s) break;
        v.push_back((int32_t) x);
        s = e;
    }
    return v;
}

float bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

/// IEEE binary16 -> f32 by hand (q36_engine.cu's upload_f32 helper: upload runs on the host, where the
/// __ushort_as_half intrinsic is not available).
float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000) << 16;
    const uint32_t exponent = (h >> 10) & 0x1f;
    const uint32_t mantissa = h & 0x3ff;
    uint32_t u;
    if (exponent == 0) {
        if (mantissa == 0) {
            u = sign;                                               // +-0
        } else {
            uint32_t m = mantissa, shift = 0;                        // subnormal: normalize it
            while ((m & 0x400) == 0) {
                m <<= 1;
                ++shift;
            }
            u = sign | ((uint32_t) (127 - 14 - shift) << 23) | ((m & 0x3ff) << 13);
        }
    } else if (exponent == 0x1f) {
        u = sign | (0x7f800000u) | (mantissa << 13);                 // inf / nan
    } else {
        u = sign | ((uint32_t) (exponent + (127 - 15)) << 23) | (mantissa << 13);
    }
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

/// A tensor as f32 on the device (F32 as it is, BF16 / F16 widened) - task 004's upload pattern.  The
/// layout table only allows these three types for the norms / scales / router tensors uploaded here.
float* upload_f32(const strata::TensorInfo& t, const uint8_t* src) {
    std::vector<float> h((size_t) t.elements());
    if (t.type == 0)
        std::memcpy(h.data(), src, h.size() * 4);
    else if (t.type == 30)
        for (size_t i = 0; i < h.size(); ++i) h[i] = bf16_to_f32((uint16_t) (src[2 * i] | (src[2 * i + 1] << 8)));
    else if (t.type == 1)
        for (size_t i = 0; i < h.size(); ++i) h[i] = f16_to_f32((uint16_t) (src[2 * i] | (src[2 * i + 1] << 8)));
    else {
        std::fprintf(stderr, "strata-gemma4: %s is %s, expected F32, BF16 or F16\n", t.name.c_str(), t.type_name());
        std::exit(1);
    }
    float* d = nullptr;
    CK(cudaMalloc(&d, h.size() * 4));
    CK(cudaMemcpy(d, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
    return d;
}

/// Whether gemma4k::dev_dequant_elem dequantises `type` (the kernel set of tasks 008/009: F32, F16, BF16,
/// Q8_0, Q5_0, Q4_K, Q6_K).  The layout table is wider (it also allows Q5_K, which no gemma4 file carries
/// and dev_dequant_elem would silently zero); the loader refuses such a tensor by name instead.
bool quant_type_supported(uint32_t type) {
    switch (type) {
        case 0: case 1: case 30: case 8: case 6: case 12: case 14: return true;
        default: return false;
    }
}

/// One block's tensors.  The quantised projections and the embedding are the GGUF bytes on the device; the
/// experts stay in the host mapping (gate_up_exps / down_exps are mmap pointers - see the file header).
struct LayerWeights {
    float* attn_norm = nullptr;          // [n_embd]
    float* attn_q_norm = nullptr;        // [head_dim]
    float* attn_k_norm = nullptr;        // [head_dim]
    float* post_attention_norm = nullptr;
    float* ffn_norm = nullptr;
    float* post_ffw_norm_1 = nullptr;
    float* post_ffw_norm_2 = nullptr;
    float* pre_ffw_norm_2 = nullptr;
    float* post_ffw_norm = nullptr;      // the layer tail's norm
    float* layer_output_scale = nullptr; // [1]
    float* router_inp = nullptr;         // ffn_gate_inp.weight, f32 [n_embd][n_expert] - TRANSPOSED at
                                         // load (f32_router_t) from the GGUF [n_embd, n_expert]
                                         // dim0-contiguous blob so the router matvec's lanes coalesce
    float* router_scale = nullptr;       // ffn_gate_inp.scale [n_embd]
    float* down_exps_scale = nullptr;    // ffn_down_exps.scale [n_expert]
    std::vector<float> down_exps_scale_h; // the host mirror (the CPU experts read sc per miss)
    uint8_t* attn_q = nullptr;
    uint32_t attn_q_type = 0;
    uint8_t* attn_k = nullptr;
    uint32_t attn_k_type = 0;
    uint8_t* attn_v = nullptr;           // nullptr on a full-attention layer (V is the raw K projection)
    uint32_t attn_v_type = 0;
    uint8_t* attn_o = nullptr;
    uint32_t attn_o_type = 0;
    uint8_t* ffn_gate = nullptr;
    uint32_t ffn_gate_type = 0;
    uint8_t* ffn_up = nullptr;
    uint32_t ffn_up_type = 0;
    uint8_t* ffn_down = nullptr;
    uint32_t ffn_down_type = 0;
    // the experts: HOST pointers into the mmap (never uploaded; the driver streams selected slabs)
    const uint8_t* gate_up_exps = nullptr;
    uint32_t gate_up_exps_type = 0;
    int64_t gu_slab = 0;                 // one expert's fused gate+up blob (bytes)
    const uint8_t* down_exps = nullptr;
    uint32_t down_exps_type = 0;
    int64_t dn_slab = 0;                 // one expert's down blob (bytes)
    // the layer's geometry snapshot
    int64_t n_head_kv = 0, head_dim = 0, n_rot = 0;
    bool is_swa = false;
    double rope_base = 0;
};

/// The model as the engine holds it: the metadata shard's geometry, the GGUF itself (mmap'd) and the
/// uploaded tensors.
struct Model {
    std::shared_ptr<strata::GgufModel> file;
    strata::gemma4::Gemma4Geometry g;
    int64_t eos_id = 1;                  // tokenizer.ggml.eos_token_id (the Gemma layout's <eos>); serve stops a reply on it
    float* output_norm = nullptr;        // [n_embd]
    float* rope_freqs = nullptr;         // [n_rot_full / 2], nullptr when the file carries none
    uint8_t* token_embd = nullptr;       // Q6_K [n_embd, n_vocab] (the tied head AND the embedding)
    uint32_t token_embd_type = 0;
    std::vector<LayerWeights> layers;
    uint64_t uploaded = 0;               // device bytes uploaded at load (for the log line)
};

// --------------------------------------------------------------------------------------------
// The expert tier (STEP-1a): qwen4's VRAM expert cache on this engine - the same mechanism as
// src/program/generate.cpp's --expert-cache, on this model's shapes.  strata::core::ExpertCache is
// the slot arena + residency table + per-layer admission (R4.2g) + compulsory-miss fills; a RAM
// complement (--resident-budget-gib) holds whole the experts no slot holds, so a miss reads RAM
// instead of the file; the GGUF's own mmap streams what neither holds.  One expert's blob is its
// GGUF bytes unchanged - [gate_up slab][down slab] - NO repack.
//
// The kernel (gemma4k::expert_ffn_gelu_ptrs) gets one device pointer per routed expert: a hit's is
// its VRAM slot (no copy at all), a miss's is a staging slot (one H2D - from the RAM complement
// once the background filler (fill_loop) has copied the blob there, else from the file).  The first
// fill of a run is read back and compared (the cache's verify_slot - qwen4's startup check, once),
// so a residency table that is right about indices and wrong about bytes cannot produce a
// plausible token.
// --------------------------------------------------------------------------------------------
struct ExpertTier {
    bool on = false;                       // --expert-cache 0: the tier is off, every expert is staged
    strata::core::ExpertCache cache;       // the VRAM slots + residency table (qwen4's class)
    int64_t max_gu = 0, max_dn = 0;        // the widest gate_up / down slab across the layers (staging sizing);
                                           // the down slab's quantisation differs by layer, so every layer's
                                           // blob is its own [gate_up][down] and the cache is opened SIZED
    int64_t quota = 0;                     // slots per layer (per-layer admission, R4.2g)
    // The RAM complement: append-only host copies of the experts no slot holds, up to
    // --resident-budget-gib (qwen4's resident mode), so a miss reads RAM instead of the file.
    // Two fill paths, both off resolve()'s critical path: an EAGER pre-fill at tier open
    // (eager_prefill: round-robin across layers until the budget is spent - qwen4's
    // pin_cache_complement shape, so the first request's misses read RAM, not the file), and
    // the BACKGROUND filler (fill_loop) for whatever the budget could not take: a miss stages
    // this launch from the file (the mmap reads at the same ~13 GiB/s as the complement) and
    // queues the blob; once the filler has it, later misses read RAM fault-free.  Measured:
    // a synchronous fill on resolve()'s path cost ~0.9 s of the host phase per 2048-token
    // prefill and bought that launch nothing - but the on-demand filler alone lagged a
    // burst's miss stream (16% of a 5858-token request's staging copies read the file).
    uint8_t* ram = nullptr;
    int64_t ram_size = 0;
    bool ram_pinned = false;              // the complement is cudaHostAlloc'd: staging copies are true DMA
    std::vector<int64_t> ram_at;           // [n_layers * n_expert]: -1 absent, -2 queued/filling,
                                           // >=0 offset in ram (written by the filler, read under ram_mu)
    int64_t ram_used = 0;
    int64_t ram_prefilled = 0;             // blobs the eager pre-fill copied at open
    int64_t ram_wasted = 0;                // complement copies a later VRAM admission made dead weight
    struct RamFill {
        const uint8_t* gu;
        const uint8_t* dn;
        int64_t gu_slab;
        int64_t dn_slab;
        int64_t at;
    };
    std::mutex ram_mu;                     // guards ram_at / ram_used / ram_q
    std::condition_variable ram_cv;
    std::deque<RamFill> ram_q;
    std::thread ram_th;
    bool ram_stop = false;
    // Staging: k slots (one per routed expert) for the misses a saturated layer serves - and for
    // every expert when the tier is off.
    uint8_t* stage_gu = nullptr;
    uint8_t* stage_dn = nullptr;
    // The kernel's pointer tables (device): one blob address per routed expert, this layer's.
    const uint8_t** gu_ptrs = nullptr;     // device, k entries
    const uint8_t** dn_ptrs = nullptr;     // device, k entries
    std::vector<const uint8_t*> h_gu, h_dn;   // the host side, k entries
    // Counters for the end-of-run report.
    int64_t hits = 0, admits = 0, staged = 0, ram_served = 0, file_served = 0;
    bool verified = false;                 // the first fill has been read back

    // ---- the CPU experts (decode).  A layer whose VRAM quota is full sends its misses
    // here: the host computes them from the RAM complement (or the file's mmap) - zero weight
    // bytes cross PCIe - while the GPU runs the hits and the miss slots' zeros (the pointer
    // table points them at the zeroed arena below, so their part rows come out 0).  The host's
    // rows then land in `part` at the miss slots' positions and expert_fold finishes the
    // routing-order chain.  Measured motivation: the H2D staging of ~72 misses/token was 13.8 ms
    // of a 33 ms decode (the host phase), the GPU idle for the whole of it.
    bool cpu_moe = false;                  // STRATA_GEMMA4_CPU_MOE=0 disables; default on with the tier
    uint8_t* zero_gu = nullptr;            // device, zeroed max_gu bytes: the miss slots' gu blob
    uint8_t* zero_dn = nullptr;            // device, zeroed max_dn bytes: the miss slots' dn blob
    float* cpu_rows = nullptr;             // pinned host, [n_expert_used][n_embd]: the computed rows
    struct CpuJob {
        const uint8_t* gu = nullptr;       // host blob addresses (complement or file mmap)
        const uint8_t* dn = nullptr;
        const float* h = nullptr;          // moe_in, host side
        float* out = nullptr;              // the slot's part row (pinned, [n_embd])
        int32_t slot = 0;                  // the routing slot (where out lands in part)
        int32_t n_embd = 0, n_ff = 0;
        uint32_t gu_type = 0, dn_type = 0;
        float sc = 0.0f, w = 0.0f;         // down scale + router weight
    };
    std::vector<CpuJob> cpu_jobs;          // this layer's misses, in routing order
    bool cpu_avx2 = false;
    bool cpu_bmi2 = false;                 // the pdep Q5_0 bit spread (Haswell+)
    int cpu_nthreads = 0;
    std::atomic<uint64_t> cpu_gen{0};      // the published generation (release)
    std::atomic<int> cpu_done{0};          // workers finished this generation
    std::atomic<bool> cpu_stop{false};
    std::mutex cpu_mu;
    std::condition_variable cpu_cv;
    std::vector<std::thread> cpu_ths;
    int64_t cpu_served = 0;                // misses computed on the host (report counter)
    // the row-split scheduling: a layer's ~2 misses cannot fill the pool alone, so each job's
    // rows are split across cpu_nthreads workers (a task = (job, row range)); the tasks are
    // published with the generation and walked stride-wise (worker w takes tasks w, w+W, ...).
    // The act phase of a job needs a barrier (its down rows read EVERY act row) - cpu_arrived[j]
    // counts the job's act tasks; the workers' assignment is computed at publish.
    std::vector<float> cpu_acts;                    // [n_expert_used][n_ff]: the act scratch
    std::atomic<int> cpu_arrived[64];               // [n_expert_used]: per-job barrier counters
    int cpu_ntasks = 0;
    int cpu_task_job[64] = {}, cpu_task_sub[64] = {}, cpu_task_nsub[64] = {};

    ~ExpertTier() {
        {                                   // step 6: stop the complement filler before ram dies
            std::lock_guard<std::mutex> lk(ram_mu);
            ram_stop = true;
        }
        ram_cv.notify_one();
        if (ram_th.joinable()) ram_th.join();
        {                                   // stop the CPU expert pool before its inputs die
            cpu_stop.store(true, std::memory_order_relaxed);
            cpu_cv.notify_all();
        }
        for (std::thread& t : cpu_ths)
            if (t.joinable()) t.join();
        if (zero_gu) (void) cudaFree(zero_gu);
        if (zero_dn) (void) cudaFree(zero_dn);
        if (cpu_rows) (void) cudaFreeHost(cpu_rows);
        if (gu_ptrs) (void) cudaFree((void*) gu_ptrs);
        if (dn_ptrs) (void) cudaFree((void*) dn_ptrs);
        if (stage_gu) (void) cudaFree(stage_gu);
        if (stage_dn) (void) cudaFree(stage_dn);
        if (ram) { if (ram_pinned) (void) cudaFreeHost(ram); else std::free(ram); }
        cache.close();
    }

    /// Open the tier: the slot arena (auto-sized from the free VRAM less --vram-reserve-mib, or
    /// --expert-cache N slots), the staging slots, the pointer tables and the RAM complement.
    /// want_slots < 0 = auto.  Returns false with err when the cache cannot be opened.
    bool open(const Model& m, int64_t want_slots, double resident_gib, int64_t reserve_mib, std::string& err) {
        const strata::gemma4::Gemma4Geometry& g = m.g;
        on = want_slots != 0;
        // Every layer's expert blob is its own [gate_up][down]: the fused gate_up slabs are uniform here,
        // but the down slab's quantisation differs by layer (this GGUF mixes Q8_0 with a smaller type), so
        // the slabs are NOT one size and the cache is opened SIZED (qwen4's open_sized: "blobs differ per
        // layer").  max_gu / max_dn size the staging buffers (the widest slab of any layer).
        std::vector<int64_t> blob_of((size_t) g.n_layers, 0);
        for (int64_t l = 0; l < g.n_layers; ++l) {
            blob_of[(size_t) l] = m.layers[(size_t) l].gu_slab + m.layers[(size_t) l].dn_slab;
            max_gu = std::max(max_gu, m.layers[(size_t) l].gu_slab);
            max_dn = std::max(max_dn, m.layers[(size_t) l].dn_slab);
        }
        // Staging (k slots, the widest slab) and the pointer tables - also with the tier off (the
        // --expert-cache 0 path stages every routed expert).
        const int64_t k = g.n_expert_used;
        CK(cudaMalloc(&stage_gu, (size_t) k * (size_t) max_gu));
        CK(cudaMalloc(&stage_dn, (size_t) k * (size_t) max_dn));
        CK(cudaMalloc((void**) &gu_ptrs, (size_t) k * sizeof(const uint8_t*)));
        CK(cudaMalloc((void**) &dn_ptrs, (size_t) k * sizeof(const uint8_t*)));
        h_gu.resize((size_t) k);
        h_dn.resize((size_t) k);
        if (!on) return true;
        // Slots per layer.  open_sized lays the layers' slots out back to back at their OWN sizes, so one
        // "set" of per-layer slots costs the sum of the layers' strides; auto fits that in the free VRAM
        // less the reserve (qwen4's --expert-cache auto shape).  An explicit --expert-cache N is that
        // per-layer quota.
        int64_t quota_slots = want_slots;
        if (quota_slots < 0) {
            int64_t per = 0;   // bytes one full set of per-layer slots costs
            for (int64_t l = 0; l < g.n_layers; ++l)
                per += strata::core::ExpertCache::slot_stride(blob_of[(size_t) l]);
            const uint64_t free_b = strata::core::device_free_bytes();
            const int64_t avail = (int64_t) free_b - reserve_mib * (1ll << 20);
            quota_slots = per > 0 ? avail / per : 0;
            if (quota_slots <= 0) {
                err = "no VRAM for the expert cache: " + std::to_string((int64_t) (free_b >> 20)) +
                      " MiB free, " + std::to_string(reserve_mib) + " MiB reserved, one set of per-layer "
                      "slots is " + std::to_string(per) + " B - lower --vram-reserve-mib or set --expert-cache 0";
                return false;
            }
        }
        quota_slots = std::min<int64_t>(quota_slots, g.n_expert);   // beyond one per expert no slot is used
        // The slot table: layer l's quota_slots slots, each blob_of[l] bytes (open_sized pads each to a
        // 256-byte stride).  Per-layer admission then gives each layer its own range of them (R4.2g).
        std::vector<int64_t> slot_bytes;
        slot_bytes.reserve((size_t) (g.n_layers * quota_slots));
        for (int64_t l = 0; l < g.n_layers; ++l)
            for (int64_t s = 0; s < quota_slots; ++s) slot_bytes.push_back(blob_of[(size_t) l]);
        if (!cache.open_sized(slot_bytes, g.n_layers, g.n_expert, err)) return false;
        cache.set_per_layer_admission(true);   // qwen4 measured 2.97% hits global vs 54.4% per-layer
        quota = quota_slots;
        // The RAM complement, guarded by the host's RAM (expert_source.hpp's host_available_memory -
        // qwen4's resident-mode guard): the complement takes what the host can give beside the OS
        // and the engine's own host side.
        uint64_t want = resident_gib > 0.0 ? (uint64_t) (resident_gib * 1073741824.0) : 0;
        if (want > 0) {
            strata::core::detail::HostMemory hm;
            if (strata::core::detail::host_available_memory(hm)) {
                const uint64_t headroom = 4ull << 30;
                const uint64_t clamped = hm.available > headroom ? std::min(want, hm.available - headroom) : 0;
                if (clamped != want)   // say it: the budget the flag asked for is not the one the host gives
                    std::fprintf(stderr,
                                 "strata-gemma4: RAM complement: the budget asks %.1f GiB but the host has %.1f GiB "
                                 "available minus the 4 GiB headroom - the complement takes %.1f GiB\n",
                                 (double) want / 1073741824.0, (double) hm.available / 1073741824.0,
                                 (double) clamped / 1073741824.0);
                want = clamped;
            }
            if (want > 0) {
                // Pin the complement (cudaHostAlloc): a miss's staging copy then runs as true DMA
                // instead of the driver's bounce copy through a temporary pinned buffer - the pinning
                // the engine's own expert staging already uses (expert_cache.cpp's blocking staging)
                // and what --resident-budget-gib promises.  A host whose pin limit refuses falls back
                // to plain RAM: the complement still dodges the file's page faults, only the copy
                // bounces.  Not zeroed: written before read.
                cudaError_t he = cudaHostAlloc((void**) &ram, (size_t) want, cudaHostAllocDefault);
                if (he != cudaSuccess) {
                    std::fprintf(stderr,
                                 "strata-gemma4: RAM complement: cudaHostAlloc refused (%s) - the complement falls "
                                 "back to malloc'd RAM (pageable: the staging copies bounce through the driver)\n",
                                 cudaGetErrorString(he));
                    (void) cudaGetLastError();               // clear: the fallback below decides
                    ram = (uint8_t*) std::malloc((size_t) want);
                } else {
                    ram_pinned = true;
                }
                if (!ram) {
                    std::fprintf(stderr,
                                 "strata-gemma4: RAM complement: the allocation of %.1f GiB failed - no complement, "
                                 "every miss reads the file\n",
                                 (double) want / 1073741824.0);
                    want = 0;
                } else {
                    ram_size = (int64_t) want;
                    std::fprintf(stderr,
                                 "strata-gemma4: RAM complement: %.1f GiB %s\n",
                                 (double) want / 1073741824.0,
                                 ram_pinned ? "pinned (cudaHostAlloc)" : "malloc'd (pageable)");
                }
            }
        }
        cpu_setup(m);                                            // the CPU expert path's pool
        ram_at.assign((size_t) (g.n_layers * g.n_expert), -1);
        if (ram) {
            eager_prefill(m);                                   // qwen4's resident mode fills at open
            ram_th = std::thread([this] { fill_loop(); });       // step 6: the rest of the fill runs off-path
        }
        return true;
    }

    /// The eager complement fill at tier open: copy expert blobs into the arena now, round-robin
    /// across layers (expert e of every layer, then e+1, ...), until the budget is exhausted.
    /// Why not leave the fill to the background filler alone: measured, a burst's miss stream
    /// outruns it - 16% of a 5858-token request's staging copies read the file instead of RAM -
    /// and the flag's promise is qwen4's resident mode, which fills at open.  The order is
    /// deterministic (this model carries no expert profile); blobs the budget cannot take stay
    /// for the filler / the file, as before.  Runs inside open(), before serve(): no resolve()
    /// runs yet, so the copy holds ram_mu for its whole duration.
    void eager_prefill(const Model& m) {
        const strata::gemma4::Gemma4Geometry& g = m.g;
        int64_t done = 0;
        bool full = false;
        for (int64_t e = 0; e < g.n_expert && !full; ++e) {
            for (int64_t l = 0; l < g.n_layers && !full; ++l) {
                const LayerWeights& L = m.layers[(size_t) l];
                const size_t at = (size_t) (l * g.n_expert + e);
                if (ram_at[at] >= 0) continue;   // cannot happen at open, but never overwrite
                const int64_t bl = L.gu_slab + L.dn_slab;
                std::lock_guard<std::mutex> lk(ram_mu);
                if (ram_used + bl > ram_size) { full = true; break; }
                const int64_t off = ram_used;
                ram_used += bl;
                uint8_t* dst = ram + (size_t) off;
                std::memcpy(dst, L.gate_up_exps + (size_t) e * (size_t) L.gu_slab, (size_t) L.gu_slab);
                std::memcpy(dst + L.gu_slab, L.down_exps + (size_t) e * (size_t) L.dn_slab, (size_t) L.dn_slab);
                ram_at[at] = off;
                ++done;
            }
        }
        ram_prefilled = done;
        std::fprintf(stderr,
                     "strata-gemma4: RAM complement: pre-filled %lld blobs (%.2f GiB) at open - "
                     "the first request's misses read RAM, not the file\n",
                     (long long) done, (double) ram_used / 1073741824.0);
    }

    /// decide the CPU expert path at tier open and bring its pool up.  Env-gated
    /// (STRATA_GEMMA4_CPU_MOE=0 disables; STRATA_GEMMA4_CPU_MOE_THREADS sets the worker count,
    /// default hardware_concurrency - 1 so the serving thread keeps a core), default ON with the
    /// tier.  The quant mix must be the CPU math's set - gate_up Q4_K, down Q8_0 / Q5_0, block-
    /// aligned shapes (gemma4_cpu_expert.hpp's contract) - anything else keeps the GPU staging.
    void cpu_setup(const Model& m) {
        if (!on) return;
        const strata::gemma4::Gemma4Geometry& g = m.g;
        const char* ce = std::getenv("STRATA_GEMMA4_CPU_MOE");
        const bool want = !(ce && ce[0] == '0');
        bool shapes = g.n_embd % 256 == 0 && g.n_ff_exp % 32 == 0;
        for (int64_t l = 0; l < g.n_layers && shapes; ++l) {
            const LayerWeights& L = m.layers[(size_t) l];
            shapes = L.gate_up_exps_type == gemma4k::kTypeQ4_K &&
                     (L.down_exps_type == gemma4k::kTypeQ8_0 ||
                      L.down_exps_type == gemma4k::kTypeQ5_0) &&
                     !L.down_exps_scale_h.empty();
        }
        if (!want) return;
        if (!shapes) {
            std::fprintf(stderr,
                         "strata-gemma4: CPU experts off - the expert quant mix is not the CPU "
                         "path's (gate_up Q4_K + down Q8_0/Q5_0, block-aligned shapes)\n");
            return;
        }
        cpu_moe = true;
        int nt = (int) std::thread::hardware_concurrency();
        const char* tenv = std::getenv("STRATA_GEMMA4_CPU_MOE_THREADS");
        if (tenv && tenv[0] != '\0') {
            const long v = std::strtol(tenv, nullptr, 10);
            if (v > 0) nt = (int) v;
        }
        // hw - 2: the serving thread keeps a core for the launch/sync path, the OS one - bandwidth
        // saturates around 6 threads anyway (measured 42 GB/s aggregate at 11), so the extra
        // workers only add sync pressure
        cpu_nthreads = std::max(1, std::min(nt, 32) - 2);
        cpu_avx2 = cpe::cpu_has_avx2();
        cpu_bmi2 = cpu_avx2 && cpe::cpu_has_bmi2();
        CK(cudaMalloc(&zero_gu, (size_t) max_gu));
        CK(cudaMemset(zero_gu, 0, (size_t) max_gu));
        CK(cudaMalloc(&zero_dn, (size_t) max_dn));
        CK(cudaMemset(zero_dn, 0, (size_t) max_dn));
        CK(cudaHostAlloc((void**) &cpu_rows,
                         (size_t) g.n_expert_used * (size_t) g.n_embd * 4, cudaHostAllocDefault));
        cpu_acts.resize((size_t) g.n_expert_used * (size_t) g.n_ff_exp);
        for (int64_t j = 0; j < g.n_expert_used && j < 64; ++j)
            cpu_arrived[j].store(0, std::memory_order_relaxed);
        cpu_jobs.reserve((size_t) g.n_expert_used);
        for (int i = 0; i < cpu_nthreads; ++i)
            cpu_ths.emplace_back([this, i] { cpu_worker(i); });
        std::fprintf(stderr,
                     "strata-gemma4: CPU experts on (%d threads, %s%s) - decode misses compute on "
                     "the host from the RAM complement, zero weight bytes over PCIe\n",
                     cpu_nthreads, cpu_avx2 ? "AVX2" : "portable",
                     cpu_bmi2 ? "+BMI2" : "");
    }

    /// One worker: wait for the next publish, walk this worker's tasks (stride cpu_nthreads)
    /// and compute their rows.  HOT SPIN first (decode publishes a layer's misses every ~0.3-2 ms;
    /// measured, a sleep-per-publish storm costs ~1 ms/layer of wake latency - 30 ms/token), then
    /// the condvar: prefill and idle burn nothing (one spin, then sleep until the next publish).
    void cpu_worker(int idx) {
        uint64_t my_gen = 0;
        while (true) {
            uint64_t g = 0;
            for (int spins = 0; spins < 250000; ++spins) {   // ~2-5 ms: a decode's layer gap
                g = cpu_gen.load(std::memory_order_acquire);
                if (g != my_gen || cpu_stop.load(std::memory_order_relaxed)) break;
                cpu_pause();
            }
            if (g == my_gen && !cpu_stop.load(std::memory_order_relaxed)) {
                std::unique_lock<std::mutex> lk(cpu_mu);
                cpu_cv.wait(lk, [&] {
                    return cpu_stop.load(std::memory_order_relaxed) ||
                           cpu_gen.load(std::memory_order_acquire) != my_gen;
                });
            }
            if (cpu_stop.load(std::memory_order_relaxed)) return;
            my_gen = cpu_gen.load(std::memory_order_acquire);
            const int nt = cpu_nthreads;
            const int ntasks = cpu_ntasks;          // published before the gen's release store
            for (int task = idx; task < ntasks; task += nt) {
                const int j = cpu_task_job[task];
                const int sub = cpu_task_sub[task], nsub = cpu_task_nsub[task];
                const CpuJob& jb = cpu_jobs[(size_t) j];
                const int64_t ne = jb.n_embd, nf = jb.n_ff;
                float* const act = cpu_acts.data() + (size_t) j * (size_t) nf;
                // the act rows [sub, (sub+1)/nsub * n_ff): gate/up dots + the geglu epilogue
                const int64_t a0 = (int64_t) sub * nf / nsub, a1 = (int64_t)(sub + 1) * nf / nsub;
                if (jb.gu_type == gemma4k::kTypeQ4_K) {
                    if (cpu_avx2)
                        cpe::expert_act_range(jb.gu, jb.h, act, ne, nf, a0, a1,
                                              cpe::avx2::dot_q4_k);
                    else
                        cpe::expert_act_range(jb.gu, jb.h, act, ne, nf, a0, a1, cpe::dot_q4_k);
                }
                if (nsub > 1) {   // the job's down rows read EVERY act row: barrier on the count
                    cpu_arrived[(size_t) j].fetch_add(1, std::memory_order_release);
                    while (cpu_arrived[(size_t) j].load(std::memory_order_acquire) < nsub)
                        cpu_pause();
                }
                // the down rows [sub, (sub+1)/nsub * n_embd) with the GPU's epilogue
                const int64_t d0 = (int64_t) sub * ne / nsub, d1 = (int64_t)(sub + 1) * ne / nsub;
                if (jb.dn_type == gemma4k::kTypeQ8_0) {
                    if (cpu_avx2)
                        cpe::expert_down_q8_range(jb.dn, act, jb.out, ne, nf, d0, d1, jb.sc, jb.w,
                                                  cpe::avx2::dot_q8_0);
                    else
                        cpe::expert_down_q8_range(jb.dn, act, jb.out, ne, nf, d0, d1, jb.sc, jb.w,
                                                  cpe::dot_q8_0);
                } else if (jb.dn_type == gemma4k::kTypeQ5_0) {
                    if (cpu_bmi2)
                        cpe::expert_down_q5_range(jb.dn, act, jb.out, ne, nf, d0, d1, jb.sc, jb.w,
                                                  cpe::avx2::dot_q5_0);
                    else if (cpu_avx2)
                        cpe::expert_down_q5_range(jb.dn, act, jb.out, ne, nf, d0, d1, jb.sc, jb.w,
                                                  cpe::avx2::dot_q5_0_nobmi2);
                    else
                        cpe::expert_down_q5_range(jb.dn, act, jb.out, ne, nf, d0, d1, jb.sc, jb.w,
                                                  cpe::dot_q5_0);
                }
            }
            cpu_done.fetch_add(1, std::memory_order_release);   // every worker counts, tasks or none
        }
    }

    /// Publish this layer's miss tasks to the pool and wait for the rows.  Called between
    /// expert_act_down_ptrs' launch and the part H2D: the stream order (K2 -> memcpy -> fold)
    /// needs the rows READY in the pinned buffer when the memcpy executes, and this wait is the
    /// only sync the CPU path adds (the GPU's K1+K2 run while the workers compute).
    ///
    /// The split: each job's rows go to as many workers as the pool allows (a layer's ~2 misses
    /// cannot fill 10 workers alone); worker w walks tasks w, w+W, ...  When the pool is larger
    /// than the job count every worker gets exactly one task; when smaller, jobs go whole.
    void cpu_publish_wait() {
        const int n = (int) cpu_jobs.size();
        const int W = cpu_nthreads;
        auto ceil_div = [](long long a, long long b) { return (a + b - 1) / b; };
        int t = 0;
        for (int j = 0; j < n && j < 64; ++j) {   // 64: cpu_arrived / the task arrays' size
            const int nsub = W >= n ? (int)(ceil_div((long long)(j + 1) * W, n) -
                                            ceil_div((long long) j * W, n))
                                    : 1;
            for (int s = 0; s < nsub && t < 64; ++s) {
                cpu_task_job[t] = j;
                cpu_task_sub[t] = s;
                cpu_task_nsub[t] = nsub;
                ++t;
            }
        }
        cpu_ntasks = t;
        for (int j = 0; j < n && j < 64; ++j)
            cpu_arrived[(size_t) j].store(0, std::memory_order_relaxed);
        cpu_done.store(0, std::memory_order_relaxed);
        cpu_gen.fetch_add(1, std::memory_order_release);
        cpu_cv.notify_all();
        int spins = 0;
        while (cpu_done.load(std::memory_order_acquire) < W) {
            if (++spins > 20000) std::this_thread::yield();
        }
    }

    /// Step 6's complement filler: pops queued blobs and copies them file->RAM, off every
    /// launch's critical path.  The copy is the whole point - once a blob sits in ram, the
    /// decode steps' reads are fault-free instead of mmap page-fault reads (~5% decode on the
    /// 26B).  A blob the budget cannot take is dropped (ram_at stays -2: never re-queued);
    /// later reads of it use the file.
    void fill_loop() {
        while (true) {
            RamFill f;
            {
                std::unique_lock<std::mutex> lk(ram_mu);
                ram_cv.wait(lk, [this] { return ram_stop || !ram_q.empty(); });
                if (ram_stop) return;   // exiting: the queue's blobs simply stay in the file
                f = ram_q.front();
                ram_q.pop_front();
            }
            int64_t off;
            {
                std::lock_guard<std::mutex> lk(ram_mu);
                const int64_t bl = f.gu_slab + f.dn_slab;
                if (ram_used + bl > ram_size) continue;   // budget full: drop, reads use the file
                off = ram_used;
                ram_used += bl;
            }
            // The two tensors are NOT one contiguous file range (gate_up and down are separate
            // tensors), so the copy is two memcpys laid out [gu][dn] - the slot's own layout.
            uint8_t* dst = ram + (size_t) off;
            std::memcpy(dst, f.gu, (size_t) f.gu_slab);
            std::memcpy(dst + f.gu_slab, f.dn, (size_t) f.dn_slab);
            {
                std::lock_guard<std::mutex> lk(ram_mu);
                ram_at[(size_t) f.at] = off;   // the copies above happen-before this store
            }
        }
    }

    /// Resolve one routed expert (layer l, expert e) to the two device blob addresses this layer's
    /// kernel launch reads; stage_i is the routed expert's staging slot (used when the layer's
    /// quota is full, or always when the tier is off).  A HIT reads the VRAM slot with no copy; a
    /// compulsory MISS is admitted into a free slot of its layer's quota and filled on the way
    /// (queued on stream 0, ordered before the kernel), the first fill read back and compared (the
    /// cache's own verify_slot).  The RAM complement (--resident-budget-gib) backs the experts a full
    /// quota cannot admit: the first miss stages from the file and queues the blob for the
    /// background filler (fill_loop), later misses read RAM.  Returns false with err when a fill
    /// or the read-back failed.
    ///
    /// st_gu / st_dn / st_stride_gu / st_stride_dn (task 025): an ALTERNATE staging arena - the
    /// batched prefill's, sized n_expert slots per slab so one chunk's distinct misses all fit at
    /// once (the k-slot default arena is the decode shape).  stage_i then indexes THAT arena with
    /// the given strides.  All four null/zero (the default) = the tier's own stage_gu / stage_dn at
    /// the max_gu / max_dn strides - the decode path, unchanged.
    ///
    /// kind_out / host_gu / host_dn: the CPU expert path's query.  kind_out (when set)
    /// receives 0 = the device pointers are the launch's (a hit, or an admission), 1 = a quota-full
    /// miss the CPU takes: gu_out / dn_out then point at the zeroed arena (the GPU's miss slots
    /// compute zeros) and host_gu / host_dn carry the blob's HOST addresses (the RAM complement
    /// when it holds the blob, else the file's mmap) for the host's own compute.  The prefill
    /// batch path leaves all three null - the staging path, unchanged.
    bool resolve(int64_t l, int64_t e, int64_t stage_i, const LayerWeights& L, int64_t n_expert,
                 const uint8_t** gu_out, const uint8_t** dn_out, std::string& err,
                 uint8_t* st_gu = nullptr, uint8_t* st_dn = nullptr,
                 int64_t st_stride_gu = 0, int64_t st_stride_dn = 0,
                 int* kind_out = nullptr, const uint8_t** host_gu = nullptr,
                 const uint8_t** host_dn = nullptr) {
        // This layer's OWN slabs: the down slab's quantisation differs by layer, so the file offsets, the
        // slot fill and the RAM complement all use L's sizes, never a uniform guess.
        const int64_t gu_slab = L.gu_slab;
        const int64_t dn_slab = L.dn_slab;
        if (e < 0 || e >= n_expert) {   // a NaN input can make the router's top-k hand back a -1 id: fail
            err = "routed expert id " + std::to_string(e) + " is outside [0, " + std::to_string(n_expert) + ")";
            return false;               // loudly instead of reading a wild file pointer through the GPU
        }
        const uint8_t* file_gu = L.gate_up_exps + (size_t) e * (size_t) gu_slab;
        const uint8_t* file_dn = L.down_exps + (size_t) e * (size_t) dn_slab;
        const int64_t gs = st_gu ? st_stride_gu : max_gu;   // the staging arena's gu slot stride
        const int64_t ds = st_dn ? st_stride_dn : max_dn;   // and its down slot stride
        uint8_t* gbase = st_gu ? st_gu : stage_gu;          // the arena (decode default: the tier's)
        uint8_t* dbase = st_dn ? st_dn : stage_dn;
        if (!on) {   // --expert-cache 0: stage every routed expert (the pre-cache path's bytes)
            file_served++;
            CK(cudaMemcpyAsync(gbase + (size_t) stage_i * (size_t) gs, file_gu,
                               (size_t) gu_slab, cudaMemcpyHostToDevice, nullptr));
            CK(cudaMemcpyAsync(dbase + (size_t) stage_i * (size_t) ds, file_dn,
                               (size_t) dn_slab, cudaMemcpyHostToDevice, nullptr));
            *gu_out = gbase + (size_t) stage_i * (size_t) gs;
            *dn_out = dbase + (size_t) stage_i * (size_t) ds;
            if (kind_out) *kind_out = 0;
            staged++;
            return true;
        }
        // A HIT: the expert is already in a VRAM slot - the kernel reads it, NO copy at all.
        int32_t slot = cache.slot_of(l, e);
        if (slot >= 0) {
            hits++;
            *gu_out = cache.device_slot(slot);
            *dn_out = *gu_out + gu_slab;
            if (kind_out) *kind_out = 0;
            return true;
        }
        // A MISS.  Try the VRAM quota first: a free slot of this layer's is claimed and filled
        // straight from the file (the compulsory miss - the bytes must come from somewhere; one NVMe
        // read per distinct expert, then it is a hit for the rest of the run).
        slot = cache.admit(l, e);
        if (slot >= 0) {
            strata::core::BlobPart parts[2] = {{file_gu, (uint64_t) gu_slab, 0},
                                               {file_dn, (uint64_t) dn_slab, (uint64_t) gu_slab}};
            if (!cache.fill_slot_queued_parts(slot, parts, 2, err)) return false;
            if (!verified) {   // qwen4's startup check, once: the slot holds the file's bytes
                verified = true;
                if (!cache.verify_slot(slot, file_gu, err, gu_slab)) return false;
            }
            admits++;
            file_served++;
            if (ram) {   // the expert also sits in the complement: the VRAM slot made that copy dead weight
                std::lock_guard<std::mutex> lk(ram_mu);
                if (ram_at[(size_t) (l * n_expert + e)] >= 0) ram_wasted++;
            }
            *gu_out = cache.device_slot(slot);
            *dn_out = *gu_out + gu_slab;
            if (kind_out) *kind_out = 0;
            return true;
        }
        // This layer's quota is full: the expert cannot live in VRAM.  Stage it for this launch
        // (one H2D) - from the RAM complement when it already holds the blob, else from the file
        // (the mmap reads at the same ~13 GiB/s as the complement) and the blob is QUEUED for the
        // background filler, so the REST of the run (later chunks, the decode steps) reads RAM
        // fault-free - step 6 moved the file->RAM copy off this critical path (~0.9 s of host
        // phase per 2048-token prefill, measured).
        const size_t at = (size_t) (l * n_expert + e);
        const uint8_t* src_gu = file_gu;
        const uint8_t* src_dn = file_dn;
        bool from_ram = false;
        if (ram) {
            int64_t off;
            {
                std::lock_guard<std::mutex> lk(ram_mu);
                off = ram_at[at];
                if (off < 0) {   // absent or being filled: this launch reads the file, the filler copies
                    ram_at[at] = -2;
                    ram_q.push_back({file_gu, file_dn, gu_slab, dn_slab, (int64_t) at});
                    ram_cv.notify_one();
                    off = -1;
                }
            }
            if (off >= 0) {
                src_gu = ram + (size_t) off;
                src_dn = src_gu + gu_slab;
                from_ram = true;
            }
        }
        if (from_ram) ram_served++;
        else file_served++;
        if (kind_out) {   // the CPU expert path takes it from here - no H2D at all
            *kind_out = 1;
            if (host_gu) *host_gu = src_gu;
            if (host_dn) *host_dn = src_dn;
            *gu_out = zero_gu;   // the GPU's miss slots compute zeros (the part rows come out 0)
            *dn_out = zero_dn;
            cpu_served++;
            return true;
        }
        CK(cudaMemcpyAsync(gbase + (size_t) stage_i * (size_t) gs, src_gu,
                           (size_t) gu_slab, cudaMemcpyHostToDevice, nullptr));
        CK(cudaMemcpyAsync(dbase + (size_t) stage_i * (size_t) ds, src_dn,
                           (size_t) dn_slab, cudaMemcpyHostToDevice, nullptr));
        *gu_out = gbase + (size_t) stage_i * (size_t) gs;
        *dn_out = dbase + (size_t) stage_i * (size_t) ds;
        staged++;
        return true;
    }
};

bool load(const std::string& path, Model& m, std::string& err) {
    m.file = std::make_shared<strata::GgufModel>(strata::GgufModel::open(path));
    const strata::GgufModel& gm = *m.file;
    const strata::ModelFamily fam = strata::model_family(gm.meta());
    if (fam == strata::ModelFamily::Gemma4Assistant) {
        err = strata::model_family_not_supported(fam);
        return false;
    }
    if (fam != strata::ModelFamily::Gemma4) {
        err = "strata-gemma4 runs gemma4 files only";
        return false;
    }
    if (gm.size() > 1) {
        // the layout tables check one file's tensor directory; a split Gemma 4 file is not supported yet
        err = "a split Gemma 4 file is not supported yet: the layout tables check one file's tensors";
        return false;
    }
    const strata::GgufFile& meta = gm.meta();   // the metadata shard: the whole file while it is one file
    if (const std::string e = strata::gemma4::geometry_from_gguf_gemma4(meta, m.g); !e.empty()) {
        err = e;
        return false;
    }
    m.g.has_rope_freqs = strata::gemma4::has_gemma4_rope_freqs(meta);
    if (const std::string e = strata::gemma4::check_gemma4_layout(meta, m.g); !e.empty()) {
        err = e;
        return false;
    }
    if (const strata::MetaValue* v = meta.get("tokenizer.ggml.eos_token_id"))
        if (v->is_num() && v->u > 0) m.eos_id = (int64_t) v->u;

    // ---- the uploads.  The layout check above has already validated every name, shape and type, so a
    // missing tensor here is an internal inconsistency; the optional ones (rope_freqs) are the only
    // tensors a file may legitimately lack (output.weight is tied to token_embd and never read).
    const auto& g = m.g;
    size_t shard = 0;
    auto find = [&](const std::string& name) -> const strata::TensorInfo* {
        const strata::TensorInfo* t = gm.find(name, &shard);
        if (!t) {
            err = "missing " + name;
            return nullptr;
        }
        if (!gm.in_bounds(*t, shard)) {
            err = name + " has no known size inside " + gm.shard(shard).path();
            return nullptr;
        }
        return t;
    };
    auto f32 = [&](const std::string& name) -> float* {
        const strata::TensorInfo* t = find(name);
        if (!t) return nullptr;
        const uint8_t* src = gm.shard(shard).tensor_data(*t);
        m.uploaded += t->elements() * 4;
        return upload_f32(*t, src);
    };
    // The router's matvec runs ONE THREAD PER EXPERT, f32 sequential (the oracle's order, bit-exact
    // - gemma4_kernels.cuh's k_router); with the GGUF [n_expert][n_embd] row-major upload a step's
    // 32 lanes read 32 rows n_embd apart - every load instruction pulls 32 cache lines for 128
    // bytes of use (measured on the RX 9070: k_router 190 us per launch, 23% of decode).  Transpose
    // once at load into [n_embd][n_expert] so a step's lanes read CONTIGUOUS bytes; the per-expert
    // accumulation order is untouched, so the logits stay bit-exact.
    auto f32_router_t = [&](const std::string& name, int64_t n_embd, int64_t n_expert) -> float* {
        const strata::TensorInfo* t = find(name);
        if (!t) return nullptr;
        if (t->type != 0) {   // F32 only (the layout table's router type; upload_f32's BF16/F16 widening would go here if a file ever needed it)
            std::fprintf(stderr, "strata-gemma4: %s is %s, expected F32\n", t->name.c_str(),
                         t->type_name());
            std::exit(1);
        }
        const size_t n = (size_t) n_embd * (size_t) n_expert;
        const float* src = (const float*) gm.shard(shard).tensor_data(*t);
        std::vector<float> tr(n);
        for (int64_t e = 0; e < n_expert; ++e)
            for (int64_t i = 0; i < n_embd; ++i)
                tr[(size_t) i * (size_t) n_expert + (size_t) e] =
                    src[(size_t) e * (size_t) n_embd + (size_t) i];
        float* d = nullptr;
        CK(cudaMalloc(&d, n * 4));
        CK(cudaMemcpy(d, tr.data(), n * 4, cudaMemcpyHostToDevice));
        m.uploaded += n * 4;
        return d;
    };
    auto raw = [&](const std::string& name, uint32_t* type) -> uint8_t* {
        const strata::TensorInfo* t = find(name);
        if (!t) return nullptr;
        if (!quant_type_supported(t->type)) {
            err = name + " is " + t->type_name() + ", which the engine's kernels do not dequantise";
            return nullptr;
        }
        const uint64_t nb = strata::tensor_payload_bytes(*t);
        uint8_t* d = nullptr;
        CK(cudaMalloc(&d, nb));
        CK(cudaMemcpy(d, gm.shard(shard).tensor_data(*t), nb, cudaMemcpyHostToDevice));
        m.uploaded += nb;
        *type = t->type;
        return d;
    };
    // a host (mmap) pointer for a tensor that stays out of VRAM (the experts)
    auto host_ptr = [&](const std::string& name, uint32_t* type) -> const uint8_t* {
        const strata::TensorInfo* t = find(name);
        if (!t) return nullptr;
        if (!quant_type_supported(t->type)) {
            err = name + " is " + t->type_name() + ", which the engine's kernels do not dequantise";
            return nullptr;
        }
        *type = t->type;
        return gm.shard(shard).tensor_data(*t);
    };

    m.output_norm = f32("output_norm.weight");
    if (!m.output_norm) return false;
    if (m.g.has_rope_freqs) {
        m.rope_freqs = f32("rope_freqs.weight");
        if (!m.rope_freqs) return false;
    }
    {
        uint32_t tt = 0;
        m.token_embd = raw("token_embd.weight", &tt);
        if (!m.token_embd) return false;
        m.token_embd_type = tt;
    }
    m.layers.resize((size_t) g.n_layers);
    for (int64_t l = 0; l < g.n_layers; ++l) {
        LayerWeights& L = m.layers[(size_t) l];
        const std::string B = "blk." + std::to_string(l) + ".";
        // the geometry snapshot first: attn_v exists iff the layer is SWA (layout.hpp:116)
        L.n_head_kv = g.n_head_kv[(size_t) l];
        L.head_dim = g.head_dim[(size_t) l];
        L.n_rot = g.n_rot[(size_t) l];
        L.is_swa = g.is_swa[(size_t) l];
        L.rope_base = g.rope_base[(size_t) l];
        L.attn_norm = f32(B + "attn_norm.weight");
        L.attn_q_norm = f32(B + "attn_q_norm.weight");
        L.attn_k_norm = f32(B + "attn_k_norm.weight");
        L.post_attention_norm = f32(B + "post_attention_norm.weight");
        L.ffn_norm = f32(B + "ffn_norm.weight");
        L.post_ffw_norm_1 = f32(B + "post_ffw_norm_1.weight");
        L.post_ffw_norm_2 = f32(B + "post_ffw_norm_2.weight");
        L.pre_ffw_norm_2 = f32(B + "pre_ffw_norm_2.weight");
        L.post_ffw_norm = f32(B + "post_ffw_norm.weight");
        L.layer_output_scale = f32(B + "layer_output_scale.weight");
        L.router_inp = f32_router_t(B + "ffn_gate_inp.weight", g.n_embd, g.n_expert);
        L.router_scale = f32(B + "ffn_gate_inp.scale");
        L.down_exps_scale = f32(B + "ffn_down_exps.scale");
        {   // the host mirror (the CPU experts' epilogue reads sc on the host)
            const strata::TensorInfo* ts = find(B + "ffn_down_exps.scale");
            if (ts && ts->type == 0) {
                const float* src = (const float*) gm.shard(shard).tensor_data(*ts);
                L.down_exps_scale_h.assign(src, src + (size_t) g.n_expert);
            }
        }
        for (const float* p : {L.attn_norm, L.attn_q_norm, L.attn_k_norm, L.post_attention_norm, L.ffn_norm,
                               L.post_ffw_norm_1, L.post_ffw_norm_2, L.pre_ffw_norm_2, L.post_ffw_norm,
                               L.layer_output_scale, L.router_inp, L.router_scale, L.down_exps_scale})
            if (!p) {
                err = "missing a tensor of " + B;
                return false;
            }
        L.attn_q = raw(B + "attn_q.weight", &L.attn_q_type);
        L.attn_k = raw(B + "attn_k.weight", &L.attn_k_type);
        L.attn_o = raw(B + "attn_output.weight", &L.attn_o_type);
        L.ffn_gate = raw(B + "ffn_gate.weight", &L.ffn_gate_type);
        L.ffn_up = raw(B + "ffn_up.weight", &L.ffn_up_type);
        L.ffn_down = raw(B + "ffn_down.weight", &L.ffn_down_type);
        if (L.is_swa) L.attn_v = raw(B + "attn_v.weight", &L.attn_v_type);
        if (!L.attn_q || !L.attn_k || !L.attn_o || !L.ffn_gate || !L.ffn_up || !L.ffn_down ||
            (L.is_swa && !L.attn_v))
            return false;
        // the experts stay host-mapped (the file header): the slab strides are the kernels' own
        // (gemma4_kernels.cuh's quant_blob_bytes over one expert's elements)
        L.gate_up_exps = host_ptr(B + "ffn_gate_up_exps.weight", &L.gate_up_exps_type);
        L.down_exps = host_ptr(B + "ffn_down_exps.weight", &L.down_exps_type);
        if (!L.gate_up_exps || !L.down_exps) return false;
        L.gu_slab = gemma4k::quant_blob_bytes(L.gate_up_exps_type, 2 * g.n_ff_exp * g.n_embd);
        L.dn_slab = gemma4k::quant_blob_bytes(L.down_exps_type, g.n_embd * g.n_ff_exp);
        if (L.gu_slab < 0 || L.dn_slab < 0) {
            err = B + "expert tensors carry a type the kernels do not dequantise";
            return false;
        }
    }
    return true;
}

/// The geometry line the parity harness reads: one line, key=value, after the load.  The per-layer classes are
/// reported by their first layer (the real file is uniform within a class: head_dim 512 / 256, KV heads 2 / 8).
void print_geometry(const strata::gemma4::Gemma4Geometry& g) {
    int64_t hd_full = 0, hd_swa = 0, kv_full = 0, kv_swa = 0;
    bool full = false, swa = false;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        if (g.is_swa[(size_t) l]) {
            if (!swa) { swa = true; hd_swa = g.head_dim[(size_t) l]; kv_swa = g.n_head_kv[(size_t) l]; }
        } else if (!full) {
            full = true; hd_full = g.head_dim[(size_t) l]; kv_full = g.n_head_kv[(size_t) l];
        }
    }
    std::printf("GEO n_embd=%lld layers=%lld head_dim_full=%lld head_dim_swa=%lld kv_heads_full=%lld kv_heads_swa=%lld "
                "experts=%lld softcap=%g n_vocab=%lld\n",
                (long long) g.n_embd, (long long) g.n_layers, (long long) hd_full, (long long) hd_swa,
                (long long) kv_full, (long long) kv_swa, (long long) g.n_expert, g.final_logit_softcap,
                (long long) g.n_vocab);
    std::fflush(stdout);
}

// (task 014's --serve lives at the end of this namespace, after the session + decode machinery it
// calls - the stub that used to sit here printed READY and one ERR line per request.)

// --------------------------------------------------------------------------------------------
// The forward's own kernels: the projections and the head are matvecs against QUANTISED weights (the
// GGUF bytes, dequantised on the fly - the same dev_dequant_elem the FFN kernels use, bitwise against
// the host reference), and the block's residuals, the layer tail and the logit softcap / argmax are
// small f32 ops.  The arithmetic follows the house pattern: the matvec dot is warp-per-row with f32
// accumulation (the oracle's f32 sequential dot is the accuracy floor, the 1e-4 parity gate lives
// with it; recorded - the old double block reduction ran ~1/64 rate on RDNA4's FP64), and the
// residual / tail fusions keep the oracle's op
// order with the *_rn intrinsics so no FMA fuses a step the host reference performs separately.
// --------------------------------------------------------------------------------------------

/// y[o] = sum_i dequant(W[o * n_in + i]) * x[i] - WARP-PER-ROW: the block's 8 warps take the output
/// rows in warp-stride order and each row's n_in dot is split across 32 lanes (r, r+32, ...), so the
/// quantised row reads COALESCED, the accumulation is FLOAT (RDNA4's FP64 runs ~1/64 the FP32 rate,
/// and the oracle's dot is f32 sequential anyway - host_reference.hpp), and the 5-step shfl tree
/// (wsum_f) replaces block_dot_dequant's 2 __syncthreads + double reduction per row.  W is
/// [n_out][n_in] row-major: the GGUF dim0-contiguous projection layout IS this (layout.hpp:50), no
/// transpose anywhere.  Used for attn_q / attn_k / attn_v ([n_head*hd | nkv*hd][n_embd]),
/// attn_output ([n_embd][n_head*hd]) and the tied head ([n_vocab][n_embd]).
__global__ void __launch_bounds__(256) k_matvec_dequant(const float* __restrict__ x, const uint8_t* __restrict__ w,
                                                        uint32_t type, float* __restrict__ y, int n_out, int n_in) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int o = blockIdx.x * 8 + warp; o < n_out; o += gridDim.x * 8) {
        const int64_t off = (int64_t) o * (int64_t) n_in;
        const float acc = gemma4k::wsum_f(gemma4k::warp_dot_typed(type, w, off, x, n_in, lane));
        if (lane == 0) y[o] = acc;
    }
}

/// dst[i] = dequant(emb[tok * n + i]) * scale - the embedding row (one block).  The scale is sqrt(n_embd)
/// (gemma4.cpp:164: the token embeddings are scaled by sqrtf(n_embd); raw image embeddings are not, and
/// there is no vision here).
__global__ void __launch_bounds__(256) k_embed_scale(float* __restrict__ dst, const uint8_t* __restrict__ emb,
                                                     uint32_t type, int tok, int n, float scale) {
    for (int i = threadIdx.x; i < n; i += 256)
        dst[i] = gemma4k::dev_dequant_elem(type, emb, (int64_t) tok * (int64_t) n + (int64_t) i) * scale;
}

/// The batched embedding (task 025): ONE BLOCK PER TOKEN, the same per-row dequant * scale as
/// k_embed_scale - bit-identical rows, so the chunk's x is the per-position path's x.
__global__ void __launch_bounds__(256) k_embed_scale_batch(float* __restrict__ dst, const uint8_t* __restrict__ emb,
                                                           uint32_t type, const int32_t* __restrict__ toks, int n_tok,
                                                           int n, float scale) {
    const int b = blockIdx.x;
    if (b >= n_tok) return;
    const int64_t base = (int64_t) toks[b] * (int64_t) n;
    float* drow = dst + (int64_t) b * (int64_t) n;
    for (int i = threadIdx.x; i < n; i += 256)
        drow[i] = gemma4k::dev_dequant_elem(type, emb, base + (int64_t) i) * scale;
}

/// dst[i] = dst[i] + (src[i] * scale) * w[i], scale = 1/sqrt(mean(src^2) + eps) - the post-attention
/// residual fused: attn_out = x + rmsnorm(wo) * post_attention_norm.weight (host_reference.hpp:396-401;
/// the norm itself is ops.cpp:3960-3978's shape - the square in f32, the sum in double, the weighted
/// result (x * scale) * w left-associative).  ONE BLOCK PER ROW (task 025: the batched prefill runs
/// n_rows of them; at n_rows = 1 this is the decode launch, bit-identical).
__global__ void __launch_bounds__(256) k_rms_add(float* __restrict__ dst, const float* __restrict__ src,
                                                 const float* __restrict__ w, int n, float eps) {
    __shared__ double warp_part[8];
    __shared__ float scale_sh;
    const int tid = threadIdx.x;
    dst += (int64_t) blockIdx.x * (int64_t) n;
    src += (int64_t) blockIdx.x * (int64_t) n;
    double acc = 0.0;
    for (int i = tid; i < n; i += 256) {
        const float v = src[i];
        acc += (double) (v * v);
    }
    acc = gemma4k::wsum_d(acc);
    if ((tid & 31) == 0) warp_part[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        double s = 0.0;
        for (int i = 0; i < 8; ++i) s += warp_part[i];
        const float mean = (float) (s / (double) n);
        scale_sh = 1.0f / sqrtf(mean + eps);
    }
    __syncthreads();
    const float scale = scale_sh;
    for (int i = tid; i < n; i += 256)
        dst[i] = __fadd_rn(dst[i], __fmul_rn(__fmul_rn(src[i], scale), w[i]));
}

/// The layer tail, fused: dst[i] = (dst[i] + (src[i] * scale) * w[i]) * los[0] - x = attn_out +
/// rmsnorm(mlp) * post_ffw_norm.weight, then * layer_output_scale (host_reference.hpp:542-552; the
/// scale is a single scalar multiply, los[0], gemma4.cpp:392-393).  ONE BLOCK PER ROW (task 025:
/// the batched prefill runs n_rows of them; at n_rows = 1 this is the decode launch, bit-identical).
__global__ void __launch_bounds__(256) k_tail(float* __restrict__ dst, const float* __restrict__ src,
                                              const float* __restrict__ w, const float* __restrict__ los, int n,
                                              float eps) {
    __shared__ double warp_part[8];
    __shared__ float scale_sh;
    const int tid = threadIdx.x;
    dst += (int64_t) blockIdx.x * (int64_t) n;
    src += (int64_t) blockIdx.x * (int64_t) n;
    double acc = 0.0;
    for (int i = tid; i < n; i += 256) {
        const float v = src[i];
        acc += (double) (v * v);
    }
    acc = gemma4k::wsum_d(acc);
    if ((tid & 31) == 0) warp_part[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        double s = 0.0;
        for (int i = 0; i < 8; ++i) s += warp_part[i];
        const float mean = (float) (s / (double) n);
        scale_sh = 1.0f / sqrtf(mean + eps);
    }
    __syncthreads();
    const float scale = scale_sh, l0 = los[0];
    for (int i = tid; i < n; i += 256)
        dst[i] = __fmul_rn(__fadd_rn(dst[i], __fmul_rn(__fmul_rn(src[i], scale), w[i])), l0);
}

/// dst[i] += src[i] - the MoE branch's final add (host_reference.hpp:536: mlp += rmsnorm(moe) * w2).
__global__ void k_vec_add(float* __restrict__ dst, const float* __restrict__ src, int64_t n) {
    const int64_t stride = (int64_t) gridDim.x * (int64_t) blockDim.x;
    for (int64_t i = (int64_t) blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += stride)
        dst[i] = __fadd_rn(dst[i], src[i]);
}

/// The logit softcap, in place: y = cap * tanhf(x * (1 / cap)) - the graph's three f32 steps
/// (gemma4.cpp:426-429: ggml_scale(1/cap), ggml_tanh, ggml_scale(cap)); cap <= 0 means none and the
/// caller skips the launch.
__global__ void k_softcap(float* __restrict__ x, int64_t n, float cap, float inv_cap) {
    const int64_t stride = (int64_t) gridDim.x * (int64_t) blockDim.x;
    for (int64_t i = (int64_t) blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += stride) {
        const float v = __fmul_rn(x[i], inv_cap);
        x[i] = __fmul_rn(tanhf(v), cap);
    }
}

/// Greedy argmax over n logits: strict >, ties by SMALLER INDEX FIRST - the reference dumper's scan
/// (tools/gemma4/gemma4_llama_dump.cpp:154: `if (lg[j] > lg[a]) a = j`).  One block.
__global__ void k_argmax(const float* __restrict__ x, int n, int* __restrict__ out) {
    __shared__ float wval[8];
    __shared__ int widx[8];
    const int tid = threadIdx.x;
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int i = tid; i < n; i += 256) {
        if (x[i] > bv) { bv = x[i]; bi = i; }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o, 32);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o, 32);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if ((tid & 31) == 0) { wval[tid >> 5] = bv; widx[tid >> 5] = bi; }
    __syncthreads();
    if (tid == 0) {
        float best = wval[0];
        int b = widx[0];
        for (int i = 1; i < 8; ++i)
            if (wval[i] > best || (wval[i] == best && widx[i] < b)) { best = wval[i]; b = widx[i]; }
        *out = b;
    }
}

inline void matvec_dequant(const float* x, const void* w, uint32_t type, float* y, int n_out, int n_in,
                           void* stream) {
    if (n_out <= 0 || n_in <= 0) return;
    const int rows_per_block = 8;   // one warp per output row
    const int blocks = (n_out + rows_per_block - 1) / rows_per_block < 65535
                           ? (n_out + rows_per_block - 1) / rows_per_block
                           : 65535;
    k_matvec_dequant<<<(unsigned) blocks, 256, 0, (cudaStream_t) stream>>>(x, (const uint8_t*) w, type, y, n_out,
                                                                           n_in);
}

inline void embed_scale(float* dst, const void* emb, uint32_t type, int tok, int n, float scale, void* stream) {
    k_embed_scale<<<1, 256, 0, (cudaStream_t) stream>>>(dst, (const uint8_t*) emb, type, tok, n, scale);
}

inline void embed_scale_batch(float* dst, const void* emb, uint32_t type, const int32_t* toks, int n_tok, int n,
                              float scale, void* stream) {
    if (n_tok <= 0) return;
    const unsigned blocks = (unsigned)(n_tok < 65535 ? n_tok : 65535);
    k_embed_scale_batch<<<blocks, 256, 0, (cudaStream_t) stream>>>(dst, (const uint8_t*) emb, type, toks, n_tok, n,
                                                                   scale);
}

inline void rms_add(float* dst, const float* src, const float* w, int n, float eps, int n_rows,
                    void* stream) {
    if (n_rows <= 0) return;
    // ONE BLOCK PER ROW (the grid is the row count; the kernel indexes rows by blockIdx.x)
    k_rms_add<<<(unsigned)n_rows, 256, 0, (cudaStream_t) stream>>>(dst, src, w, n, eps);
}

inline void tail(float* dst, const float* src, const float* w, const float* los, int n, float eps,
                 int n_rows, void* stream) {
    if (n_rows <= 0) return;
    k_tail<<<(unsigned)n_rows, 256, 0, (cudaStream_t) stream>>>(dst, src, w, los, n, eps);
}

inline void vec_add(float* dst, const float* src, int64_t n, void* stream) {
    if (n <= 0) return;
    const int64_t want = (n + 255) / 256;
    const int blocks = (int) (want < 8192 ? want : 8192);
    k_vec_add<<<(unsigned) blocks, 256, 0, (cudaStream_t) stream>>>(dst, src, n);
}

inline void softcap(float* x, int64_t n, float cap, void* stream) {
    if (cap <= 0.0f || n <= 0) return;
    const float inv_cap = 1.0f / cap;
    const int64_t want = (n + 255) / 256;
    const int blocks = (int) (want < 8192 ? want : 8192);
    k_softcap<<<(unsigned) blocks, 256, 0, (cudaStream_t) stream>>>(x, n, cap, inv_cap);
}

inline void argmax(const float* x, int n, int* out, void* stream) {
    k_argmax<<<1, 256, 0, (cudaStream_t) stream>>>(x, n, out);
}

// --------------------------------------------------------------------------------------------
// The session: one forward's device state.  The activations are a handful of [n_embd] buffers; the KV
// cache is task 013's Gemma4KvCache - per-layer geometry: an SWA layer is a ring of `window` rows
// (bounded, 400 MiB total at window 1024), a full-attention layer linear over --max-context - sized
// from ctx up front (serve gets positions incrementally), not from the run's positions.  The MoE
// branch's expert bytes live in the ExpertTier (STEP-1a): the kernel reads them through per-expert
// device pointers, one launch per layer covers the top-8 in the oracle's sequential order
// (host_reference.hpp:517-527).
// --------------------------------------------------------------------------------------------
#if defined(STRATA_GEMMA4_TENSOR_CORE)
/// Step 2: the grouped expert path processes a distinct expert's pairs in slices of this many rows
/// (the buffers below are sized for it; a typical chunk's experts hold far fewer - 2048 tokens x
/// top-8 over 128 experts is ~128 rows each at batch 2048).
constexpr int64_t kTCExpertRows = 512;
#endif

struct Session {
    float *x = nullptr, *hn = nullptr, *head_in = nullptr, *q = nullptr, *k = nullptr, *v = nullptr;
    float *attn_buf = nullptr, *wo = nullptr, *h1 = nullptr, *mlp = nullptr, *moe_out = nullptr;
    float *moe_in = nullptr, *logits = nullptr;
    int32_t* ids = nullptr;      // the router's top-k ids [n_expert_used]
    float* wts = nullptr;        // their renormalised weights
    int32_t* pos = nullptr;      // [1] the absolute position of the token being run
    int32_t* top1 = nullptr;     // [1] the argmax of the last head_logits()
    float* dump_buf = nullptr;   // [n_layers][n_embd] the per-position layer dump (--dump-layers only)
    float* attn_part = nullptr;  // the split-KV workspace decode's attention shares (attn_fwd_tc's
                                 // split path): kSplitMaxNq rows x kSplitMaxChunks chunks x the
                                 // widest partial (512 + 4 floats) - 8.4 MiB, sized for the gate
    cudaEvent_t ev_a0 = nullptr, ev_a1 = nullptr;   // STRATA_PHASE_STATS: the attn kernels' GPU time
    cudaEvent_t ev_w0 = nullptr, ev_w1 = nullptr;   // the whole attn group's GPU time (projections in)
    ExpertTier tier;             // the VRAM expert tier (STEP-1a): slots + RAM complement + staging
    std::vector<int32_t> ids_h;  // the router's top-k ids, host side (the tier resolves them)
    // CPU experts (decode): moe_in's pinned host copy (the ids D2H window carries it) and
    // the router weights' host copy - the inputs the host's miss compute reads
    float* moe_in_h = nullptr;
    std::vector<float> wts_h;
    gemma4k::Gemma4KvCache kv;   // task 013: per-layer K/V - SWA ring (window rows) + full (ctx rows)

    // ---- task 025: the batched prefill - the prompt runs in chunks of `batch` tokens through the
    // same per-layer math as the decode path (block_forward_batch), the dequant amortised over the
    // chunk.  `batch` = 1 (STRATA_PREFILL_BATCH=1, or the dump path) keeps the per-position path.
    // The _b buffers are the chunk's activations; bst_gu / bst_dn the batch staging arena (n_expert
    // slots per slab - one chunk's distinct misses all fit at once); bgu / bgd the pair-indexed
    // pointer tables ([batch*k], (token, routing slot) order) the batched expert kernels read.
    int batch = 256;
    bool batch_on = false;
    bool batch_ready = false;    // the staging arena is allocated (first batch MoE layer)
    float *xb = nullptr, *hnb = nullptr, *qb = nullptr, *kb = nullptr, *vb = nullptr;
    float *attnb = nullptr, *wob = nullptr, *h1b = nullptr, *mlpb = nullptr;
    float *moe_inb = nullptr, *moe_outb = nullptr;
    float *dgb = nullptr, *dub = nullptr, *dab = nullptr;   // dense FFN scratch [batch*n_ff_dense]
    float *mab = nullptr, *mpb = nullptr;                   // expert act [batch*k*n_ff], part [batch*k*n_embd]
    float *e_act1 = nullptr, *e_part1 = nullptr;           // the decode pair's expert scratch (k rows)
    int32_t *idsb = nullptr, *posb = nullptr;
    int32_t* tokb = nullptr;   // the chunk's token ids, device side [batch]
    float* wtsb = nullptr;
    const uint8_t** bgu = nullptr;   // device pair pointer tables [batch*k]
    const uint8_t** bgd = nullptr;
    uint8_t* bst_gu = nullptr;       // the staging arena [n_expert * max_gu] / [n_expert * max_dn]
    uint8_t* bst_dn = nullptr;
    // ---- step 7: WHOLE-TENSOR staging for the batched prefill.  Each layer's ffn_gate_up_exps /
    // ffn_down_exps are ONE contiguous tensor each in the file (n_expert slabs).  Instead of a
    // per-expert H2D (~180 small copies per layer at the ~7 GiB/s the small-copy rate measures),
    // the whole tensors go in TWO big copies (~20 GiB/s, measured) into a parity arena (l & 1),
    // and every expert of the layer resolves against it: a hit reads its VRAM slot, a miss is
    // admitted D2D from the arena into the slot, an overflow expert reads the arena directly - no
    // per-expert copy at all.  Layer l+1's copy is queued on a non-blocking side stream during
    // layer l's host section: layer l's blocking ids D2H already ordered layer l-1's kernels, so
    // the parity arena's last reader is done and the overwrite is safe; the consumer waits
    // trdy[parity] before its expert kernels.  A copy failure sets tens_ok and the layer and the
    // rest fall back to the per-expert staging path (the same bytes, one launch at a time).
    uint8_t* tens_gu[2] = {nullptr, nullptr};   // [0] aliases bst_gu, [1] is the new allocation
    uint8_t* tens_dn[2] = {nullptr, nullptr};
    cudaStream_t tstr = nullptr;                // the side stream (cudaStreamNonBlocking)
    cudaEvent_t trdy[2] = {nullptr, nullptr};   // recorded after each parity's tensor copy
    bool tens_on = false;                       // arenas + stream + events allocated
    bool tens_ok = true;                        // side-stream path healthy (false: sync fallback)
    bool tens_vfy = false;                      // the arena's bytes read back and compared once
    std::vector<int32_t> ids_bh;     // the chunk's router ids, host side [batch*k]
    std::vector<const uint8_t*> hbg_u, hbg_d;   // the pair tables, host side
    std::vector<const uint8_t*> gu_of, dn_of;   // [n_expert] the resolved blob of each distinct expert
    std::vector<int32_t> dedup_owner;           // [n_expert] the distinct index of each expert, -1 none
    std::vector<int32_t> distinct;              // the chunk's distinct expert ids, in first-seen order
    std::vector<int32_t> pos_h;                 // the chunk's positions, host side [batch]
    std::vector<int32_t> tok_h;                 // the chunk's token ids, host side [batch]

    // ---- pictures (GENI / --emb, with --vision): the encoder's rows on the device and the prompt's
    // cell -> row map (images.hpp).  A request sets them (set_images), the prefill overlays the rows
    // over the cells' embeddings, and the next request clears them (clear_images): a text-only
    // request must never see a previous request's pictures.
    float* d_img = nullptr;
    size_t img_cap = 0;
    std::vector<int32_t> img_map;
    bool img_on = false;

    void set_images(const std::vector<float>& rows, const std::vector<int32_t>& cell_row) {
        const size_t need = rows.size();
        if (need > img_cap) {
            if (d_img) CK(cudaFree(d_img));
            CK(cudaMalloc((void**) &d_img, need * 4));
            img_cap = need;
        }
        if (need) CK(cudaMemcpy(d_img, rows.data(), need * 4, cudaMemcpyHostToDevice));
        img_map = cell_row;
        img_on = true;
    }
    void clear_images() {
        img_map.clear();
        img_on = false;
    }

#if defined(STRATA_GEMMA4_TENSOR_CORE)
    // ---- step 1 (prefill rebuild): the tensor-core route for the dense projections.  The plain
    // matmul_dequant runs on the CUDA cores; STRATA_GEMMA4_TC=1 moves the batched prefill's Q/K/V/O
    // (and later the dense FFN) onto strata::prefill::Gemm - weights dequantized to FP16 on the fly,
    // the product on the tensor cores - the same machinery qwen4's prefill uses.  Off by default: the
    // FP32 path stays bit-identical to the decode path; the TC path rounds activations to FP16 (llama.cpp
    // rounds to BF16 for the same reason), so it is opt-in until its gen-id delta is measured.
    strata::prefill::Gemm tc_gemm;
    uint16_t* act16 = nullptr;   // [batch*max_q] the FP16 image of a GEMM's activation input
    bool tc_on = false;
    // ---- step 2: the grouped tensor-core expert path's buffers.  A distinct expert's pairs are
    // processed in slices of kTCExpertRows rows: its rows gathered to FP16 (tc_x), the gate_up
    // product (tc_h, FP32), the geglu act (tc_act, FP16 - the down GEMM's input), the down product
    // (tc_y, FP32) scattered into mpb.  tc_rows / tc_offs group the chunk's (token, slot) pairs by
    // expert, built host-side from the router's ids (ids_bh) and uploaded per layer.
    uint16_t *tc_x = nullptr, *tc_act = nullptr;
    float *tc_h = nullptr, *tc_y = nullptr;
    int32_t *tc_rows = nullptr, *tc_offs = nullptr;
    std::vector<int32_t> tc_offs_h, tc_rows_h, tc_fill_h;
#endif

    ~Session() {
        void** all[] = {(void**) &x, (void**) &hn, (void**) &head_in, (void**) &q, (void**) &k, (void**) &v,
                        (void**) &attn_buf, (void**) &wo, (void**) &h1, (void**) &mlp, (void**) &moe_out,
                        (void**) &moe_in, (void**) &logits, (void**) &ids, (void**) &wts, (void**) &pos,
                        (void**) &top1, (void**) &dump_buf,
                        (void**) &xb, (void**) &hnb, (void**) &qb, (void**) &kb, (void**) &vb,
                        (void**) &attnb, (void**) &wob, (void**) &h1b, (void**) &mlpb,
                        (void**) &moe_inb, (void**) &moe_outb, (void**) &dgb, (void**) &dub,
                        (void**) &dab, (void**) &mab, (void**) &mpb, (void**) &idsb, (void**) &posb,
                        (void**) &tokb, (void**) &wtsb, (void**) &bgu, (void**) &bgd,
                        (void**) &bst_gu, (void**) &bst_dn, (void**) &e_act1, (void**) &e_part1,
                        (void**) &attn_part, (void**) &d_img};
        // (void): a destructor cannot report a failed free (the house CK would exit(1) mid-unload)
        for (void** p : all)
            if (*p) (void) cudaFree(*p);
#if defined(STRATA_GEMMA4_TENSOR_CORE)
        if (act16) (void) cudaFree(act16);   // tc_gemm frees its own scratch in ~Gemm
        if (tc_x) (void) cudaFree(tc_x);
        if (tc_act) (void) cudaFree(tc_act);
        if (tc_h) (void) cudaFree(tc_h);
        if (tc_y) (void) cudaFree(tc_y);
        if (tc_rows) (void) cudaFree(tc_rows);
        if (tc_offs) (void) cudaFree(tc_offs);
#endif
        if (moe_in_h) (void) cudaFreeHost(moe_in_h);
        if (ev_a0) (void) cudaEventDestroy(ev_a0);
        if (ev_a1) (void) cudaEventDestroy(ev_a1);
        if (ev_w0) (void) cudaEventDestroy(ev_w0);
        if (ev_w1) (void) cudaEventDestroy(ev_w1);
        kv.close();
    }

    /// ctx: --max-context - every position this run may reach is < ctx (the caller guards
    /// P + n_gen - 1 <= ctx before the decode loop); the caches are sized for exactly that.
    /// kv_fmt / kv_resident: the --kv storage and the --kv-resident window (kv_cache.hpp's open).
    bool alloc(const Model& m, int64_t ctx, bool want_dump_layers,
               gemma4k::KvFormat kv_fmt = gemma4k::KvFormat::Bf16, int64_t kv_resident = 0) {
        const strata::gemma4::Gemma4Geometry& g = m.g;
        const int64_t ne = g.n_embd;
        int64_t max_q = 0, max_kv = 0;
        for (int64_t l = 0; l < g.n_layers; ++l) {
            max_q = std::max(max_q, g.n_head * g.head_dim[(size_t) l]);
            max_kv = std::max(max_kv, g.n_head_kv[(size_t) l] * g.head_dim[(size_t) l]);
        }
        auto fbuf = [&](float*& p, int64_t n) { CK(cudaMalloc(&p, (size_t) n * 4)); };
        fbuf(x, ne); fbuf(hn, ne); fbuf(head_in, ne); fbuf(q, max_q); fbuf(k, max_kv); fbuf(v, max_kv);
        fbuf(attn_buf, max_q); fbuf(wo, ne); fbuf(h1, ne); fbuf(mlp, ne); fbuf(moe_out, ne); fbuf(moe_in, ne);
        fbuf(logits, g.n_vocab);
        // the decode pair's expert scratch (task 025: expert_ffn_gelu_ptrs now takes caller-owned
        // act / part buffers; the decode path's are k rows)
        fbuf(e_act1, g.n_expert_used * g.n_ff_exp);
        fbuf(e_part1, g.n_expert_used * ne);
        // the split-KV workspace decode's attention shares (attn_fwd_tc's split path): every
        // gated row x chunk pair x the widest partial (head_dim 512 + the 4-float header)
        CK(cudaMalloc((void**) &attn_part,
                      (size_t) gemma4k::kSplitMaxNq * gemma4k::kSplitMaxChunks * (512 + 4) * 4));
        // STRATA_PHASE_STATS: the attn kernels' GPU-time pair (the diagnostic separates the GPU's
        // attn work from the phase wall's CPU/sync share)
        CK(cudaEventCreate(&ev_a0));
        CK(cudaEventCreate(&ev_a1));
        CK(cudaEventCreate(&ev_w0));
        CK(cudaEventCreate(&ev_w1));
        CK(cudaMalloc(&ids, (size_t) g.n_expert_used * sizeof(int32_t)));
        CK(cudaMalloc(&wts, (size_t) g.n_expert_used * sizeof(float)));
        CK(cudaMalloc(&pos, sizeof(int32_t)));
        CK(cudaMalloc(&top1, sizeof(int32_t)));
        if (want_dump_layers) fbuf(dump_buf, g.n_layers * ne);
        ids_h.resize((size_t) g.n_expert_used);
        // CPU experts: moe_in's pinned host copy + the router weights' host copy
        wts_h.resize((size_t) g.n_expert_used);
        CK(cudaHostAlloc((void**) &moe_in_h, (size_t) ne * 4, cudaHostAllocDefault));

        // ---- task 025: the batched prefill's buffers.  STRATA_PREFILL_BATCH overrides the chunk
        // size (clamped [1, 2048]); 1 = the per-position path.  The SWA ring's extra rows are the
        // chunk's margin (kv.open below): a chunk of n positions needs every row's window alive.
        const char* be = std::getenv("STRATA_PREFILL_BATCH");
        if (be && be[0] != '\0') {
            const long v = std::strtol(be, nullptr, 10);
            if (v > 0) batch = (int) std::min<long>(v, 2048);
        }
        batch_on = batch > 1;
        if (batch_on) {
            const int64_t B = batch;
            fbuf(xb, B * ne); fbuf(hnb, B * ne); fbuf(attnb, B * max_q); fbuf(qb, B * max_q);
            fbuf(kb, B * max_kv); fbuf(vb, B * max_kv); fbuf(wob, ne * B); fbuf(h1b, B * ne);
            fbuf(mlpb, B * ne); fbuf(moe_inb, B * ne); fbuf(moe_outb, B * ne);
            fbuf(dgb, B * g.n_ff_dense); fbuf(dub, B * g.n_ff_dense); fbuf(dab, B * g.n_ff_dense);
            fbuf(mab, B * g.n_expert_used * g.n_ff_exp); fbuf(mpb, B * g.n_expert_used * ne);
            CK(cudaMalloc(&idsb, (size_t) B * g.n_expert_used * sizeof(int32_t)));
            CK(cudaMalloc(&wtsb, (size_t) B * g.n_expert_used * sizeof(float)));
            CK(cudaMalloc(&posb, (size_t) B * sizeof(int32_t)));
            CK(cudaMalloc(&tokb, (size_t) B * sizeof(int32_t)));
            CK(cudaMalloc((void**) &bgu, (size_t) B * g.n_expert_used * sizeof(const uint8_t*)));
            CK(cudaMalloc((void**) &bgd, (size_t) B * g.n_expert_used * sizeof(const uint8_t*)));
            ids_bh.resize((size_t) B * g.n_expert_used);
            hbg_u.resize((size_t) B * g.n_expert_used);
            hbg_d.resize((size_t) B * g.n_expert_used);
            gu_of.resize((size_t) g.n_expert);
            dn_of.resize((size_t) g.n_expert);
            dedup_owner.resize((size_t) g.n_expert);
            pos_h.resize((size_t) B);
            tok_h.resize((size_t) B);
#if defined(STRATA_GEMMA4_TENSOR_CORE)
            // step 1: STRATA_GEMMA4_TC=1 moves the batched prefill's projections onto the tensor cores.
            const char* tc = std::getenv("STRATA_GEMMA4_TC");
            if (tc && tc[0] == '1') {
                std::string err;
                // the scratch holds the largest single weight dequantized at once: the Q/O projections'
                // [max_q, n_embd] (max_q = n_head * the widest head_dim).
                if (!tc_gemm.init(nullptr, (int64_t) max_q * ne, err)) {
                    std::fprintf(stderr, "gemma4: tensor-core GEMM init failed (%s); staying FP32\n",
                                 err.c_str());
                } else {
                    tc_on = true;
                    CK(cudaMalloc(&act16, (size_t) B * max_q * sizeof(uint16_t)));
                    // step 2: the grouped expert path's buffers - kTCExpertRows rows at a time.
                    const int64_t R = kTCExpertRows;
                    CK(cudaMalloc(&tc_x, (size_t) R * ne * sizeof(uint16_t)));
                    CK(cudaMalloc(&tc_h, (size_t) R * 2 * (int64_t) g.n_ff_exp * sizeof(float)));
                    CK(cudaMalloc(&tc_act, (size_t) R * (int64_t) g.n_ff_exp * sizeof(uint16_t)));
                    CK(cudaMalloc(&tc_y, (size_t) R * ne * sizeof(float)));
                    CK(cudaMalloc(&tc_rows, (size_t) B * (int64_t) g.n_expert_used * sizeof(int32_t)));
                    CK(cudaMalloc(&tc_offs, ((size_t) g.n_expert + 1) * sizeof(int32_t)));
                    tc_offs_h.resize((size_t) g.n_expert + 1);
                    tc_rows_h.resize((size_t) B * (int64_t) g.n_expert_used);
                    tc_fill_h.resize((size_t) g.n_expert);
                }
            }
#endif
        }
        // the ring's margin: rows_extra >= batch - 1 keeps every chunk row's window alive (kv_cache.hpp)
        return kv.open(g, ctx, batch_on ? batch : 0, kv_fmt, kv_resident);
    }
};

/// One transformer block over the current token (host_reference.hpp's block_forward, :269-554, op for
/// op): attn_norm -> Q/K/V (per-head norms, RoPE on Q and K, V = the raw K projection on a full layer)
/// -> attention (scale 1.0, causal, the SWA window over the task-013 cache: an SWA layer reads its
/// ring of `window` rows, a full layer its linear history) -> wo -> post_attention residual -> the
/// shared FFN -> post_ffw_norm_1 -> the MoE branch (router, top-8, the streamed expert slabs,
/// post_ffw_norm_2) -> post_ffw_norm + residual -> layer_output_scale.  x holds the running hidden
/// state [n_embd]; s.pos carries the token's absolute position; the cache stores it at slot(l, pos)
/// (an SWA layer: pos % window).
// --------------------------------------------------------------------------------------------
// STRATA_PHASE_STATS=1: per-phase timing, DIAGNOSTIC ONLY.  Every boundary cudaDeviceSynchronize-s,
// so the numbers are the serialized truth (no overlap across a boundary) - that is the point: it
// shows where the ms/token actually goes.  Off by default; generate() sets g_ph.on per call.
// --------------------------------------------------------------------------------------------
struct PhaseStats {
    bool on = false;
    double attn = 0, dense = 0, host = 0, expert = 0, tail = 0, head = 0, sample = 0;
    // the attn kernels' GPU time (hipEvent pair, STRATA_PHASE_STATS only): attn minus this is the
    // phase's CPU/sync share - the split tells a GPU slowdown from a stalled serving thread
    double attn_gpu = 0;
    // the whole attn group's GPU time (the projections + kv_write in, too): against the sync's
    // wait it separates "the GPU's work grew" from "the sync's completion took longer to see"
    double attn_gw = 0;
    // the phase's two CPU shares, split: the launch group's own time and the closing sync's wait
    // (total / worst single layer - a few big outliers read differently from a uniform slowdown)
    double attn_launch = 0, attn_launch_max = 0, attn_sync = 0, attn_sync_max = 0;
    // the host phase's three parts (decode's MoE branch only, diagnostic): the ids D2H's wait,
    // the resolve loop, the pointer tables' H2D - their sum against host is the sync's own cost
    double d2h = 0, resolve = 0, ptr = 0;
    // the CPU experts' wait (publish -> rows ready), inside the host phase
    double cpu = 0;
    long long n_moe = 0, n_pos = 0;
    Clock::time_point t{};
};
PhaseStats g_ph;

inline void ph_mark(double& acc) {
    // The default stream carries every decode kernel (the side stream is the prefill's parity
    // copies); the stream sync is the phase boundary's cheaper half - the device-wide sync's
    // extra bookkeeping was measured to stall up to a few ms on loaded machines.
    CK(cudaStreamSynchronize(nullptr));
    acc += std::chrono::duration<double, std::milli>(Clock::now() - g_ph.t).count();
    g_ph.t = Clock::now();
}

void block_forward(const Model& m, Session& s, int64_t l, int pos) {
    const LayerWeights& L = m.layers[(size_t) l];
    const strata::gemma4::Gemma4Geometry& g = m.g;
    const int ne = (int) g.n_embd;
    const int nh = (int) g.n_head;
    const int nkv = (int) L.n_head_kv;
    const int hd = (int) L.head_dim;
    const int nr = (int) L.n_rot;
    const float eps = (float) g.rms_eps;
    // RoPE factors: FULL-ATTENTION layers ONLY, the global rope_freqs.weight (gemma4.cpp:201-205;
    // host_reference.hpp:288-294)
    const float* factors = (!L.is_swa && m.rope_freqs) ? m.rope_freqs : nullptr;
    if (g_ph.on) {
        g_ph.t = Clock::now();
        CK(cudaEventRecord(s.ev_w0, nullptr));   // the whole attn group's GPU time starts here
    }

    // ---- attention: norm -> Q -> per-head norm + RoPE ----
    gemma4k::rms_norm_f32(s.x, s.hn, L.attn_norm, 1, ne, eps, nullptr);
    matvec_dequant(s.hn, L.attn_q, L.attn_q_type, s.q, nh * hd, ne, nullptr);
    gemma4k::rms_norm_f32(s.q, s.q, L.attn_q_norm, nh, hd, eps, nullptr);
    gemma4k::rope_f32(s.q, s.pos, 1, nh, nr, L.rope_base, factors, hd, nullptr);

    // ---- K, then V: the attn_v projection on an SWA layer, the RAW K projection on a full layer
    // (gemma4.cpp:245-247; the copy happens BEFORE the K norm / RoPE, host_reference.hpp:336) ----
    matvec_dequant(s.hn, L.attn_k, L.attn_k_type, s.k, nkv * hd, ne, nullptr);
    if (L.is_swa) {
        matvec_dequant(s.hn, L.attn_v, L.attn_v_type, s.v, nkv * hd, ne, nullptr);
    } else {
        CK(cudaMemcpyAsync(s.v, s.k, (size_t) nkv * hd * 4, cudaMemcpyDeviceToDevice));
    }
    gemma4k::rms_norm_f32(s.k, s.k, L.attn_k_norm, nkv, hd, eps, nullptr);
    gemma4k::rope_f32(s.k, s.pos, 1, nkv, nr, L.rope_base, factors, hd, nullptr);
    gemma4k::rms_norm_f32(s.v, s.v, nullptr, nkv, hd, eps, nullptr);   // V: UNWEIGHTED, no RoPE (:353)

    // ---- the cache append + attention (task 013): the cache owns the geometry - an SWA layer is a
    // ring of `window` rows (position q -> row q % window), a full layer linear over ctx; the kernel
    // gets the ring as ONE additive parameter (ring <= 0 = the linear path, bit-identical).  The cache
    // stores BF16: this rounds the f32 K/V row to bf16 (the same rounding the attention reads back). ----
    // the cache owns the geometry AND the format: write_view() carries the device ring (the SWA
    // window, the streamed window, or linear) and the host cold copy; view() the kernel's read
    // side (the same pointers + hot_start).  attn_args still hands the kernel its kv_start /
    // n_kv / ring contract.
    gemma4k::kv_write(s.k, s.v, s.kv.write_view(l), s.pos, nkv * hd, nkv * hd, 1, nullptr);
    int kv_start = 0, n_kv = 0, ring = 0;
    s.kv.attn_args(l, pos, &kv_start, &n_kv, &ring);
    // STRATA_PHASE_STATS: bracket the attention kernels' GPU time (the projections' and wo's
    // launches stay outside - the pair answers "did the GPU's attn work change?")
    if (g_ph.on) CK(cudaEventRecord(s.ev_a0, nullptr));
#if defined(STRATA_GEMMA4_TENSOR_CORE)
    // Decode's attention, routed exactly like the batched prefill's (block_forward): with
    // STRATA_GEMMA4_TC=1 the warp-per-row kernel replaces the pair path - no two-syncthreads-double-tree
    // per score, an online (flash) softmax, and a block's consecutive rows are the heads of this one
    // token sharing each kv head's slice, so L2 serves the group from a single read.  That per-score
    // barrier is what made a long-context decode crawl (the pair path reads every kv row once per query
    // head).  Off - the default, and the parity dumps - the pair path runs, bit-identical.
    // The split-KV workspace (attn_part) turns the small-n_q launch into (row, chunk) pairs + a
    // merge - 2 blocks on 56 CUs was the long-context decode's whole cost (see attn_fwd_tc's
    // header); the unsplit kernel still runs when the chunk count computes to 1.
    if (s.tc_on)
        gemma4k::attn_fwd_tc(s.q, s.kv.view(l, pos), s.attn_buf, s.pos, nh, n_kv, nh, nkv, hd,
                             L.is_swa ? (int) g.sliding_window : 0, kv_start, ring, nullptr,
                             s.attn_part, hd + 4,
                             gemma4k::kSplitMaxNq * gemma4k::kSplitMaxChunks);
    else
#endif
        gemma4k::attn_fwd_f32(s.q, s.kv.view(l, pos), s.attn_buf, s.pos, nh, n_kv, nh, nkv, hd,
                              L.is_swa ? (int) g.sliding_window : 0, kv_start, ring, nullptr);
    if (g_ph.on) CK(cudaEventRecord(s.ev_a1, nullptr));

    // ---- wo -> post_attention_norm + residual ----
    matvec_dequant(s.attn_buf, L.attn_o, L.attn_o_type, s.wo, ne, nh * hd, nullptr);
    rms_add(s.x, s.wo, L.post_attention_norm, ne, eps, 1, nullptr);   // s.x = attn_out from here on
    if (g_ph.on) {
        CK(cudaEventRecord(s.ev_w1, nullptr));
        double lms = ms_since(g_ph.t);
        g_ph.attn_launch += lms;
        if (lms > g_ph.attn_launch_max) g_ph.attn_launch_max = lms;
        auto tw = Clock::now();
        ph_mark(g_ph.attn);   // the sync completes both event pairs
        double sm = ms_since(tw);
        g_ph.attn_sync += sm;
        if (sm > g_ph.attn_sync_max) g_ph.attn_sync_max = sm;
        float ams = 0;
        CK(cudaEventElapsedTime(&ams, s.ev_a0, s.ev_a1));
        g_ph.attn_gpu += ams;
        float wms = 0;
        CK(cudaEventElapsedTime(&wms, s.ev_w0, s.ev_w1));
        g_ph.attn_gw += wms;
    }

    // ---- the shared (dense) FFN ----
    gemma4k::rms_norm_f32(s.x, s.h1, L.ffn_norm, 1, ne, eps, nullptr);
    gemma4k::dense_ffn_gelu(s.h1, L.ffn_gate, L.ffn_gate_type, L.ffn_up, L.ffn_up_type, L.ffn_down,
                            L.ffn_down_type, ne, (int) g.n_ff_dense, s.mlp, nullptr);
    if (g_ph.on) ph_mark(g_ph.dense);

    // ---- the MoE branch (a non-MoE layer - no ffn_gate_inp - skips it whole, gemma4.cpp:291;
    // host_reference.hpp:453-538) ----
    if (L.router_inp) {
        gemma4k::rms_norm_f32(s.mlp, s.mlp, L.post_ffw_norm_1, 1, ne, eps, nullptr);   // :474-480
        gemma4k::rms_norm_f32(s.x, s.moe_in, L.pre_ffw_norm_2, 1, ne, eps, nullptr);   // :482-487
        // the router reads attn_out (gemma4.cpp:317): the kernel's prologue is the unweighted rms of
        // its input * 1/sqrt(n_embd) * ffn_gate_inp.scale (:317-320)
        gemma4k::router_gemma4(s.x, L.router_inp, L.router_scale, ne, (int) g.n_expert, (int) g.n_expert_used, eps,
                               s.ids, s.wts, nullptr);
        // the expert ids come to the host: the tier resolves each routed expert to the two device blob
        // addresses this launch reads - a VRAM slot on a cache hit (NO copy at all), a staging slot on a
        // miss (one H2D, from the RAM complement when it fits, else the file's mmap).  The fills are
        // queued on the default stream, ordered before this layer's kernel; the kernel then runs the
        // oracle's sequential top-8 in routing order (host_reference.hpp:517-527), no extra rounding.
        s.ids_h.resize((size_t) g.n_expert_used);
        const bool ph_on = g_ph.on;
        auto ph_t = Clock::now();
        if (s.tier.cpu_moe) {
            // the ids + router weights + moe_in ride the D2H window - one sync covers all
            // three.  The host's miss-expert compute reads these after the sync.
            CK(cudaMemcpyAsync(s.ids_h.data(), s.ids, (size_t) g.n_expert_used * sizeof(int32_t),
                               cudaMemcpyDeviceToHost, nullptr));
            CK(cudaMemcpyAsync(s.wts_h.data(), s.wts, (size_t) g.n_expert_used * sizeof(float),
                               cudaMemcpyDeviceToHost, nullptr));
            CK(cudaMemcpyAsync(s.moe_in_h, s.moe_in, (size_t) ne * 4, cudaMemcpyDeviceToHost,
                               nullptr));
            CK(cudaStreamSynchronize(nullptr));
        } else {
            CK(cudaMemcpy(s.ids_h.data(), s.ids,
                          (size_t) g.n_expert_used * sizeof(int32_t), cudaMemcpyDeviceToHost));
        }
        if (ph_on) {
            g_ph.d2h += std::chrono::duration<double, std::milli>(Clock::now() - ph_t).count();
            ph_t = Clock::now();
        }
        std::string terr;
        s.tier.cpu_jobs.clear();
        for (int64_t i = 0; i < g.n_expert_used; ++i) {
            const uint8_t *gu = nullptr, *dn = nullptr;
            int kind = 0;                       // 0 = the device pointers are the launch's
            const uint8_t *hgu = nullptr, *hdn = nullptr;   // a CPU miss's host blob addresses
            const bool cpu_q = s.tier.cpu_moe;
            if (!s.tier.resolve(l, s.ids_h[(size_t) i], i, L, g.n_expert, &gu, &dn, terr,
                                nullptr, nullptr, 0, 0,
                                cpu_q ? &kind : nullptr, cpu_q ? &hgu : nullptr,
                                cpu_q ? &hdn : nullptr)) {
                std::fprintf(stderr, "strata-gemma4: expert tier resolve(layer %lld, expert %lld) failed: %s\n",
                             (long long) l, (long long) s.ids_h[(size_t) i], terr.c_str());
                std::exit(1);
            }
            s.tier.h_gu[(size_t) i] = gu;
            s.tier.h_dn[(size_t) i] = dn;
            if (kind == 1) {
                ExpertTier::CpuJob jb;
                jb.gu = hgu;
                jb.dn = hdn;
                jb.h = s.moe_in_h;
                jb.out = s.tier.cpu_rows + (size_t) i * (size_t) ne;
                jb.slot = (int32_t) i;
                jb.n_embd = (int32_t) ne;
                jb.n_ff = (int32_t) g.n_ff_exp;
                jb.gu_type = L.gate_up_exps_type;
                jb.dn_type = L.down_exps_type;
                jb.sc = L.down_exps_scale_h[(size_t) s.ids_h[(size_t) i]];
                jb.w = s.wts_h[(size_t) i];
                s.tier.cpu_jobs.push_back(jb);
            }
        }
        if (ph_on) {
            g_ph.resolve += std::chrono::duration<double, std::milli>(Clock::now() - ph_t).count();
            ph_t = Clock::now();
        }
        // the pointer tables to the device (a synchronous copy: it orders after this layer's fills and
        // lands the addresses where the kernel reads them), then ONE top-8 launch
        CK(cudaMemcpy(s.tier.gu_ptrs, s.tier.h_gu.data(), (size_t) g.n_expert_used * sizeof(const uint8_t*),
                      cudaMemcpyHostToDevice));
        CK(cudaMemcpy(s.tier.dn_ptrs, s.tier.h_dn.data(), (size_t) g.n_expert_used * sizeof(const uint8_t*),
                      cudaMemcpyHostToDevice));
        if (ph_on) g_ph.ptr += std::chrono::duration<double, std::milli>(Clock::now() - ph_t).count();
        if (g_ph.on) { ph_mark(g_ph.host); ++g_ph.n_moe; }
        if (!s.tier.cpu_jobs.empty()) {
            // the GPU runs the hits (the miss slots read the zeroed arena - their part rows
            // come out 0) WHILE the host computes the misses' rows from the RAM complement; the
            // rows land in `part` at the miss slots' positions (stream-ordered after K2's zeros)
            // and the fold finishes the routing-order chain exactly as expert_ffn_gelu_ptrs' K3.
            gemma4k::expert_act_down_ptrs(s.moe_in, s.tier.gu_ptrs, L.gate_up_exps_type,
                                          s.tier.dn_ptrs, L.down_exps_type, L.down_exps_scale,
                                          s.ids, s.wts, ne, (int) g.n_ff_exp,
                                          (int) g.n_expert_used, 1, s.e_act1, s.e_part1, nullptr);
            const auto cpu_t = Clock::now();
            s.tier.cpu_publish_wait();
            for (const auto& jb : s.tier.cpu_jobs)
                CK(cudaMemcpyAsync(s.e_part1 + (size_t) jb.slot * (size_t) ne, jb.out,
                                   (size_t) ne * 4, cudaMemcpyHostToDevice, nullptr));
            gemma4k::expert_fold(s.e_part1, ne, (int) g.n_expert_used, 1, s.moe_out, nullptr);
            if (ph_on) g_ph.cpu += ms_since(cpu_t);
        } else {
            gemma4k::expert_ffn_gelu_ptrs(s.moe_in, s.tier.gu_ptrs, L.gate_up_exps_type, s.tier.dn_ptrs,
                                          L.down_exps_type, L.down_exps_scale, s.ids, s.wts, ne,
                                          (int) g.n_ff_exp, (int) g.n_expert_used, 1, s.e_act1,
                                          s.e_part1, s.moe_out, nullptr);
        }
        if (g_ph.on) ph_mark(g_ph.expert);
        // post_ffw_norm_2 on the expert sum, then mlp + moe (:531-537)
        gemma4k::rms_norm_f32(s.moe_out, s.moe_out, L.post_ffw_norm_2, 1, ne, eps, nullptr);
        vec_add(s.mlp, s.moe_out, ne, nullptr);
    }

    // ---- the layer tail: post_ffw_norm + residual + layer_output_scale ----
    tail(s.x, s.mlp, L.post_ffw_norm, L.layer_output_scale, ne, eps, 1, nullptr);
    if (g_ph.on) { ph_mark(g_ph.tail); ++g_ph.n_pos; }
}

/// One transformer block over a CHUNK of tokens (task 025): block_forward's op for op, at n_tok
/// rows.  Every step is the decode kernel at its batch shape - the SAME partition, the SAME *_rn
/// dequant chain, the SAME wsum_f tree - so each row's output is bit-identical to the per-position
/// path's (tests/gemma4/batch_test.cpp pins the kernels; the engine's greedy tokens then equal the
/// per-position path's by construction).  What the chunk buys: the weight dequant amortises over
/// the tokens (matmul_dequant's shared-staged W chunks, BT=32 tiles), the per-layer host
/// round-trips happen ONCE per chunk (the ids D2H + the pair tables H2D), and the expert kernels
/// fill the card (n_tok*k*b blocks instead of k*b).  s.xb holds [n_tok][n_embd]; s.posb the
/// chunk's absolute positions; the cache append + attention follow the chunk's contract:
/// kv_write_batch stores each row at slot(pos), and attn_fwd_f32 gets kv_start 0 with n_kv up to
/// the chunk's last position - the kernel's per-row lo/hi then reads exactly each row's window
/// (SWA) or history (full), over the ring sized window + batch (kv_cache.hpp's rows_extra).
// --------------------------------------------------------------------------------------------
#if defined(STRATA_GEMMA4_TENSOR_CORE)
/// Step 1 (prefill rebuild): one dense projection, tensor-core route.  The FP32 activations are
/// rounded to FP16 (the same 16-bit rounding llama.cpp's batched path does), the GGUF weight blocks
/// are dequantized to FP16 on the fly and the product runs on the tensor cores - strata::prefill::
/// Gemm::native, the machinery qwen4's prefill uses.  s.tc_on gates it at runtime
/// (STRATA_GEMMA4_TC=1): off, the CUDA-core matmul_dequant runs, bit-identical to decode.
inline void tc_matmul(Session& s, const void* w, uint32_t type, const float* x, float* y, int n_tok,
                      int n_out, int n_in) {
    if (!s.tc_on) {
        gemma4k::matmul_dequant(x, w, type, y, n_tok, n_out, n_in, nullptr);
        return;
    }
    gemma4k::f32_to_f16(x, s.act16, (int64_t) n_tok * (int64_t) n_in, nullptr);
    s.tc_gemm.native(s.act16, (int) type, w, y, n_tok, n_out, n_in);
}
#else
inline void tc_matmul(Session&, const void* w, uint32_t type, const float* x, float* y, int n_tok,
                      int n_out, int n_in) {
    gemma4k::matmul_dequant(x, w, type, y, n_tok, n_out, n_in, nullptr);
}
#endif
// --------------------------------------------------------------------------------------------
void block_forward_batch(const Model& m, Session& s, int64_t l, int n_tok, int64_t pos0) {
    const LayerWeights& L = m.layers[(size_t) l];
    const strata::gemma4::Gemma4Geometry& g = m.g;
    const int ne = (int) g.n_embd;
    const int nh = (int) g.n_head;
    const int nkv = (int) L.n_head_kv;
    const int hd = (int) L.head_dim;
    const int nr = (int) L.n_rot;
    const int k = (int) g.n_expert_used;
    const float eps = (float) g.rms_eps;
    const float* factors = (!L.is_swa && m.rope_freqs) ? m.rope_freqs : nullptr;
    if (g_ph.on) g_ph.t = Clock::now();

    // ---- attention: norm -> Q -> per-head norm + RoPE (one block per row, n_tok*nh rows) ----
    gemma4k::rms_norm_f32(s.xb, s.hnb, L.attn_norm, n_tok, ne, eps, nullptr);
    tc_matmul(s, L.attn_q, L.attn_q_type, s.hnb, s.qb, n_tok, nh * hd, ne);
    gemma4k::rms_norm_f32(s.qb, s.qb, L.attn_q_norm, n_tok * nh, hd, eps, nullptr);
    gemma4k::rope_f32(s.qb, s.posb, n_tok, nh, nr, L.rope_base, factors, hd, nullptr);

    // ---- K, then V: the attn_v projection on an SWA layer, the RAW K projection on a full layer
    // (the copy is one contiguous D2D - the chunk's rows are adjacent) ----
    tc_matmul(s, L.attn_k, L.attn_k_type, s.hnb, s.kb, n_tok, nkv * hd, ne);
    if (L.is_swa) {
        tc_matmul(s, L.attn_v, L.attn_v_type, s.hnb, s.vb, n_tok, nkv * hd, ne);
    } else {
        CK(cudaMemcpyAsync(s.vb, s.kb, (size_t) n_tok * (size_t) nkv * (size_t) hd * 4,
                           cudaMemcpyDeviceToDevice));
    }
    gemma4k::rms_norm_f32(s.kb, s.kb, L.attn_k_norm, n_tok * nkv, hd, eps, nullptr);
    gemma4k::rope_f32(s.kb, s.posb, n_tok, nkv, nr, L.rope_base, factors, hd, nullptr);
    gemma4k::rms_norm_f32(s.vb, s.vb, nullptr, n_tok * nkv, hd, eps, nullptr);   // V: UNWEIGHTED, no RoPE

    // ---- the cache append + attention: every row at its own slot (write_view: the device ring +
    // the host cold copy), the kernel's per-row lo/hi reading each row's window (kv_start 0,
    // n_kv up to the chunk's last position).  hot_start is the CHUNK'S LAST position's: every
    // row's window sits inside it, and everything older than it the device ring no longer holds -
    // the host copy does. ----
    const gemma4k::KvWriteView wv = s.kv.write_view(l);
    gemma4k::kv_write(s.kb, s.vb, wv, s.posb, (int) s.kv.width[(size_t) l],
                      (int) s.kv.width[(size_t) l], n_tok, nullptr);
    const gemma4k::KvView kvv = s.kv.view(l, pos0 + n_tok - 1);
    const int ring = wv.ring;
#if defined(STRATA_GEMMA4_TENSOR_CORE)
    // the hybrid's V is the rotated q4_0 pool: the WMMA / warp-per-row kernels dequantise it on
    // the store (the same place int8 dequantises) and a post-pass un-rotates the accumulated rows
    // (FWHT is linear and self-inverse), so a hybrid launch runs the same fast path.  The FFN's
    // tensor-core paths are untouched - they never see the cache.
    if (s.tc_on) {
        // step 4: the WMMA attention on the matrix cores (the same math contract, FP16 operands).
        // Short prompts keep the warp-per-row kernel: at a few chunks the WMMA path's staging is
        // not yet paid for, and the pair path's FP32 scores are the bit-exact reference.
        if (pos0 + n_tok > 4096)
            gemma4k::attn_fwd_wmma(s.qb, kvv, s.attnb, s.posb, n_tok * nh, (int) (pos0 + n_tok),
                                   nh, nkv, hd, L.is_swa ? (int) g.sliding_window : 0, 0, ring,
                                   nullptr);
        else
            gemma4k::attn_fwd_tc(s.qb, kvv, s.attnb, s.posb, n_tok * nh, (int) (pos0 + n_tok), nh,
                                 nkv, hd, L.is_swa ? (int) g.sliding_window : 0, 0, ring, nullptr);
    } else
#endif
    gemma4k::attn_fwd_f32(s.qb, kvv, s.attnb, s.posb, n_tok * nh, (int) (pos0 + n_tok), nh, nkv,
                          hd, L.is_swa ? (int) g.sliding_window : 0, 0, ring, nullptr);

    // ---- wo -> post_attention_norm + residual ----
    tc_matmul(s, L.attn_o, L.attn_o_type, s.attnb, s.wob, n_tok, ne, nh * hd);
    rms_add(s.xb, s.wob, L.post_attention_norm, ne, eps, n_tok, nullptr);   // s.xb = attn_out from here
    if (g_ph.on) ph_mark(g_ph.attn);

    // ---- the shared (dense) FFN: the decode pair's math at n_tok tokens ----
    gemma4k::rms_norm_f32(s.xb, s.h1b, L.ffn_norm, n_tok, ne, eps, nullptr);
#if defined(STRATA_GEMMA4_TENSOR_CORE)
    if (s.tc_on) {
        // step 2b: the dense FFN on the tensor cores - gate and up as two GEMMs of the same
        // FP16 activation, geglu rounded to FP16 (the documented deviation), down as the third.
        // The types divide: gate/up are [n_ff, n_embd] (2816 = 11 Q4_K blocks), down
        // [n_embd, n_ff] (2112 = 66 x a 32-value block - a Q4_K down cannot exist at this
        // width, the GGUF row would not be block-aligned).
        const int nffd = (int) g.n_ff_dense;
        gemma4k::f32_to_f16(s.h1b, s.act16, (int64_t) n_tok * ne, nullptr);
        s.tc_gemm.native(s.act16, (int) L.ffn_gate_type, L.ffn_gate, s.dgb, n_tok, nffd, ne);
        s.tc_gemm.native(s.act16, (int) L.ffn_up_type, L.ffn_up, s.dub, n_tok, nffd, ne);
        gemma4k::dense_geglu_f16(s.dgb, s.dub, s.act16, (int64_t) n_tok * nffd, nullptr);
        s.tc_gemm.native(s.act16, (int) L.ffn_down_type, L.ffn_down, s.mlpb, n_tok, ne, nffd);
    } else
#endif
    {
        gemma4k::dense_ffn_gelu_batch(s.h1b, L.ffn_gate, L.ffn_gate_type, L.ffn_up,
                                      L.ffn_up_type, L.ffn_down, L.ffn_down_type, ne,
                                      (int) g.n_ff_dense, n_tok, s.dgb, s.dub, s.dab, s.mlpb,
                                      nullptr);
    }
    if (g_ph.on) ph_mark(g_ph.dense);

    // ---- the MoE branch: the router at n_tok rows, then the chunk's distinct experts resolved
    // ONCE each and the pair tables gathered - (token, routing slot) order, the batched expert
    // kernels' contract ----
    if (L.router_inp) {
        gemma4k::rms_norm_f32(s.mlpb, s.mlpb, L.post_ffw_norm_1, n_tok, ne, eps, nullptr);
        gemma4k::rms_norm_f32(s.xb, s.moe_inb, L.pre_ffw_norm_2, n_tok, ne, eps, nullptr);
        gemma4k::router_gemma4_multi(s.xb, L.router_inp, L.router_scale, ne, (int) g.n_expert, k, eps,
                                     s.idsb, s.wtsb, n_tok, nullptr);
        // the staging arena: n_expert slots per slab - one chunk's distinct misses ALL fit at once
        // (the tier's k-slot arena is the decode shape).  Allocated on the first batch MoE layer.
        if (!s.batch_ready) {
            const size_t gu_b = (size_t) g.n_expert * (size_t) s.tier.max_gu;
            const size_t dn_b = (size_t) g.n_expert * (size_t) s.tier.max_dn;
            cudaError_t e1 = cudaMalloc(&s.bst_gu, gu_b);
            cudaError_t e2 = e1 == cudaSuccess ? cudaMalloc(&s.bst_dn, dn_b) : e1;
            if (e1 != cudaSuccess || e2 != cudaSuccess) {
                std::fprintf(stderr,
                             "strata-gemma4: the batched prefill's staging arena needs %.0f MiB of free "
                             "VRAM and could not be allocated (%s): raise --vram-reserve-mib or set "
                             "STRATA_PREFILL_BATCH=1\n",
                             (double) (gu_b + dn_b) / (1024.0 * 1024.0), cudaGetErrorString(e1));
                std::exit(1);
            }
            s.batch_ready = true;
        }
        // the chunk's ids to the host; the distinct experts resolved once each (a hit's VRAM slot,
        // or the arena-staged blob of a miss - the tier's fills queue on stream 0, ordered before
        // this layer's kernel); the pair tables gathered and uploaded
        CK(cudaMemcpy(s.ids_bh.data(), s.idsb, (size_t) n_tok * (size_t) k * sizeof(int32_t),
                      cudaMemcpyDeviceToHost));
        std::fill(s.dedup_owner.begin(), s.dedup_owner.end(), -1);
        s.distinct.clear();
        for (int64_t i = 0; i < (int64_t) n_tok * k; ++i) {
            const int32_t e = s.ids_bh[(size_t) i];
            if (e < 0 || e >= (int32_t) g.n_expert) {   // the router's NaN-id guard, resolve()'s own
                std::fprintf(stderr,
                             "strata-gemma4: routed expert id %d is outside [0, %lld)\n", e,
                             (long long) g.n_expert);
                std::exit(1);
            }
            if (s.dedup_owner[(size_t) e] < 0) {
                s.dedup_owner[(size_t) e] = (int32_t) s.distinct.size();
                s.distinct.push_back(e);
            }
        }
        std::string terr;
        for (size_t d = 0; d < s.distinct.size(); ++d) {
            const int64_t e = s.distinct[d];
            const uint8_t *gu = nullptr, *dn = nullptr;
            if (!s.tier.resolve(l, e, (int64_t) d, L, g.n_expert, &gu, &dn, terr, s.bst_gu,
                                s.bst_dn, s.tier.max_gu, s.tier.max_dn)) {
                std::fprintf(stderr, "strata-gemma4: expert tier resolve(layer %lld, expert %lld) failed: %s\n",
                             (long long) l, (long long) e, terr.c_str());
                std::exit(1);
            }
            s.gu_of[(size_t) e] = gu;
            s.dn_of[(size_t) e] = dn;
        }
#if defined(STRATA_GEMMA4_TENSOR_CORE)
        if (s.tc_on) {
            // ---- step 2: the grouped tensor-core expert path.  The host groups the chunk's pairs
            // by expert (ids_bh is host-side), then each distinct expert's blob runs ONCE: its rows
            // gathered to FP16, the gate_up GEMM, geglu to FP16, the down GEMM, the scaled results
            // scattered into the per-pair part buffer - the existing fold finishes in routing order.
            // The pair path's on-the-fly per-pair dequant becomes one dequant per expert per chunk
            // and the products run on the tensor cores (the FP16 rounding is the documented
            // deviation, as in step 1's projections).
            const int nff = (int) g.n_ff_exp;
            const int64_t npairs = (int64_t) n_tok * k;
            std::fill(s.tc_offs_h.begin(),
                      s.tc_offs_h.begin() + (int64_t) s.distinct.size() + 1, 0);
            for (int64_t i = 0; i < npairs; ++i)
                ++s.tc_offs_h[(size_t) s.dedup_owner[(size_t) s.ids_bh[(size_t) i]] + 1];
            for (size_t d = 1; d <= s.distinct.size(); ++d)
                s.tc_offs_h[d] += s.tc_offs_h[d - 1];
            for (size_t d = 0; d < s.distinct.size(); ++d) s.tc_fill_h[d] = s.tc_offs_h[d];
            for (int64_t i = 0; i < npairs; ++i) {
                const int32_t d = s.dedup_owner[(size_t) s.ids_bh[(size_t) i]];
                s.tc_rows_h[(size_t) s.tc_fill_h[(size_t) d]++] = (int32_t) i;
            }
            CK(cudaMemcpy(s.tc_rows, s.tc_rows_h.data(), (size_t) npairs * sizeof(int32_t),
                          cudaMemcpyHostToDevice));
            CK(cudaMemcpy(s.tc_offs, s.tc_offs_h.data(),
                          (s.distinct.size() + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
            if (g_ph.on) { ph_mark(g_ph.host); ++g_ph.n_moe; }
            for (size_t d = 0; d < s.distinct.size(); ++d) {
                const int64_t e = s.distinct[d];
                const uint8_t* gu = s.gu_of[(size_t) e];
                const uint8_t* dn = s.dn_of[(size_t) e];
                for (int64_t r0 = s.tc_offs_h[d]; r0 < s.tc_offs_h[d + 1]; r0 += kTCExpertRows) {
                    const int64_t nr = s.tc_offs_h[d + 1] - r0 < kTCExpertRows
                                           ? s.tc_offs_h[d + 1] - r0
                                           : kTCExpertRows;
                    gemma4k::expert_gather_f16(s.moe_inb, s.tc_rows, (int) r0, (int) nr, k, ne,
                                               s.tc_x, nullptr);
                    s.tc_gemm.native(s.tc_x, (int) L.gate_up_exps_type, gu, s.tc_h, nr, 2 * nff,
                                     ne);
                    gemma4k::expert_geglu_f16(s.tc_h, s.tc_act, nff, nr * (int64_t) nff, nullptr);
                    s.tc_gemm.native(s.tc_act, (int) L.down_exps_type, dn, s.tc_y, nr, ne, nff);
                    gemma4k::expert_scatter_scale(s.tc_y, s.tc_rows, (int) r0, L.down_exps_scale,
                                                  s.idsb, s.wtsb, s.mpb, ne, (int) nr, nullptr);
                }
            }
            gemma4k::expert_fold(s.mpb, ne, k, n_tok, s.moe_outb, nullptr);
        } else {
            for (int64_t i = 0; i < (int64_t) n_tok * k; ++i) {
                const int32_t e = s.ids_bh[(size_t) i];
                s.hbg_u[(size_t) i] = s.gu_of[(size_t) e];
                s.hbg_d[(size_t) i] = s.dn_of[(size_t) e];
            }
            CK(cudaMemcpy(s.bgu, s.hbg_u.data(), (size_t) n_tok * (size_t) k * sizeof(const uint8_t*),
                          cudaMemcpyHostToDevice));
            CK(cudaMemcpy(s.bgd, s.hbg_d.data(), (size_t) n_tok * (size_t) k * sizeof(const uint8_t*),
                          cudaMemcpyHostToDevice));
            if (g_ph.on) { ph_mark(g_ph.host); ++g_ph.n_moe; }
            gemma4k::expert_ffn_gelu_ptrs(s.moe_inb, s.bgu, L.gate_up_exps_type, s.bgd,
                                          L.down_exps_type, L.down_exps_scale, s.idsb, s.wtsb, ne,
                                          (int) g.n_ff_exp, k, n_tok, s.mab, s.mpb, s.moe_outb,
                                          nullptr);
        }
#else
        for (int64_t i = 0; i < (int64_t) n_tok * k; ++i) {
            const int32_t e = s.ids_bh[(size_t) i];
            s.hbg_u[(size_t) i] = s.gu_of[(size_t) e];
            s.hbg_d[(size_t) i] = s.dn_of[(size_t) e];
        }
        CK(cudaMemcpy(s.bgu, s.hbg_u.data(), (size_t) n_tok * (size_t) k * sizeof(const uint8_t*),
                      cudaMemcpyHostToDevice));
        CK(cudaMemcpy(s.bgd, s.hbg_d.data(), (size_t) n_tok * (size_t) k * sizeof(const uint8_t*),
                      cudaMemcpyHostToDevice));
        if (g_ph.on) { ph_mark(g_ph.host); ++g_ph.n_moe; }
        gemma4k::expert_ffn_gelu_ptrs(s.moe_inb, s.bgu, L.gate_up_exps_type, s.bgd, L.down_exps_type,
                                      L.down_exps_scale, s.idsb, s.wtsb, ne, (int) g.n_ff_exp, k,
                                      n_tok, s.mab, s.mpb, s.moe_outb, nullptr);
#endif
        if (g_ph.on) ph_mark(g_ph.expert);
        // post_ffw_norm_2 on the expert sum, then mlp + moe (:531-537)
        gemma4k::rms_norm_f32(s.moe_outb, s.moe_outb, L.post_ffw_norm_2, n_tok, ne, eps, nullptr);
        vec_add(s.mlpb, s.moe_outb, (int64_t) n_tok * (int64_t) ne, nullptr);
    }

    // ---- the layer tail: post_ffw_norm + residual + layer_output_scale ----
    tail(s.xb, s.mlpb, L.post_ffw_norm, L.layer_output_scale, ne, eps, n_tok, nullptr);
    if (g_ph.on) { ph_mark(g_ph.tail); ++g_ph.n_pos; }
}

/// task 013's report: the kv cache budget - SWA layers ring at the window, full layers linear over
/// ctx.  Reported once per session open (run() and serve() share it, byte for byte).
void report_kv(const Model& m, const Session& s, int64_t ctx) {
    const strata::gemma4::Gemma4Geometry& g = m.g;
    int64_t n_swa = 0;
    for (int64_t l = 0; l < g.n_layers; ++l)
        if (g.is_swa[(size_t) l]) ++n_swa;
    std::fprintf(stderr,
                 "strata-gemma4: kv cache: %.1f MiB, %s (%lld SWA layers: ring of %lld slots, %lld "
                 "full layers: %lld positions%s)\n",
                 (double) s.kv.bytes() / (1024.0 * 1024.0),
                 s.kv.fmt == gemma4k::KvFormat::Int8 ? "int8 codes + fp32 scales / 64"
                 : s.kv.fmt == gemma4k::KvFormat::Hybrid ? "int8 K + rotated q4 V (k8v4)"
                                                         : "bf16 rows",
                 (long long) n_swa, (long long) g.sliding_window, (long long) (g.n_layers - n_swa),
                 (long long) ctx,
                 s.kv.stream_cells > 0 ? ", full layers streamed" : "");
    if (s.kv.host_bytes() > 0)
        std::fprintf(stderr,
                     "strata-gemma4: kv streaming: newest %lld cells/layer in VRAM, the rest in a "
                     "%.1f MiB pinned host copy (read over the link past the window)\n",
                     (long long) s.kv.stream_cells,
                     (double) s.kv.host_bytes() / (1024.0 * 1024.0));
}

/// STEP-1a's report: the expert tier's open - VRAM slots, GiB, the per-layer quota, the RAM
/// complement.  Reported once per tier open (run() and serve() share it, byte for byte).
void report_tier(const Session& s) {
    if (!s.tier.on) return;
    std::fprintf(stderr,
                 "strata-gemma4: expert tier: %lld VRAM slots (%.2f GiB, %lld/layer) + %.1f GiB RAM complement\n",
                 (long long) s.tier.cache.slots(), s.tier.cache.gib(), (long long) s.tier.quota,
                 (double) s.tier.ram_size / 1073741824.0);
}

// --------------------------------------------------------------------------------------------
// The decode machinery (task 014): the prompt + greedy loop shared by --tokens (run()) and --serve.
// A VALUE-PRESERVING refactor of run()'s loop - the op order is the same, step for step - so
// --tokens produces the same tokens as before.  One position at a time (the per-position prefill
// contract): the prompt's P positions, then n_gen steps - head_logits -> pick -> on_token
// -> run_position of the next token (forced[i] when --force names one, else the pick; the last
// generated token is never fed back).  The pick is the request's sampling chain (rs: temperature /
// top_k / top_p / min_p / penalties / seed, the family's strata::kernels::sample_tokens) when the
// request named one, the greedy argmax otherwise - --tokens passes no rs, so the dumps and the
// parity gates stay bit-identical.  `stop` (serve's STOP flag) is checked before every prompt
// position and every decode step: set mid-run, the loop ends with finish "cancel" (the tokens
// already emitted are the ones counted); reaching max_new is "length".  With `eos_stop` (serve only,
// qwen4's contract, generate.cpp:5150) the model's own end token (m.eos_id) ends the reply - the
// token is emitted, then finish "stop"; --tokens leaves it off, so the parity dumps stay complete.
// on_prompt fires once after
// the prompt (serve's PP line); on_token fires per generated token (serve's "T <id>" line).  ff / fl
// are the --dump-full-logits / --dump-layers files (--tokens only; serve passes nullptr).
// --------------------------------------------------------------------------------------------
// --------------------------------------------------------------------------------------------
/// Overwrites a prompt chunk's picture cells' embeddings with the encoder's rows (the cell -> row
/// map is the request's, images.hpp): a run of consecutive cells is a run of consecutive rows, so
/// the run is one copy.  The rows are raw (the vision tower's pooler already scaled them by
/// sqrt(n_embd)); the token embeddings around them carry k_embed_scale's sqrt(n_embd) - gemma4's
/// own contract (gemma4.cpp:164), the two must not be mixed up.
void overlay_image_rows(const Session& s, int64_t p0, int n_tok, int n_embd) {
    if (!s.img_on) return;
    for (int t = 0; t < n_tok; ) {
        const int64_t c = p0 + t;
        const int32_t r = c < (int64_t) s.img_map.size() ? s.img_map[(size_t) c] : -1;
        if (r < 0) { ++t; continue; }
        int t2 = t + 1;
        while (t2 < n_tok) {
            const int64_t c2 = p0 + t2;
            const int32_t r2 = c2 < (int64_t) s.img_map.size() ? s.img_map[(size_t) c2] : -1;
            if (r2 != r + (t2 - t)) break;
            ++t2;
        }
        CK(cudaMemcpyAsync(s.xb + (int64_t) t * n_embd, s.d_img + (int64_t) r * n_embd,
                           (size_t) (t2 - t) * (size_t) n_embd * 4, cudaMemcpyDeviceToDevice));
        t = t2;
    }
}

struct GenResult {
    std::vector<int32_t> gen;      // the generated tokens (produced = gen.size())
    double prompt_ms = 0.0, decode_ms = 0.0;
    bool cancelled = false;        // `stop` was set mid-run
    bool stopped = false;          // the model's own end token was picked (serve only; qwen4's "stop", generate.cpp:16923)
    const char* finish() const { return stopped ? "stop" : cancelled ? "cancel" : "length"; }
};

// One request's sampling: the family's chain parameters (include/strata/kernels/sampler.hpp - the same
// SamplerParams the qwen4 engine fills from a request's GEN keys) plus pen_from, where a continued
// request's reply began: the penalty window's start (qwen4's key of the same name, generate.cpp:17993).
// Absent from a request: the greedy argmax, v1's contract.
struct ReqSampling {
    strata::kernels::SamplerParams sp;
    long long pen_from = -1;
    ReqSampling() { sp.top_p = 1.0f; }   // an absent top_p key is the filter off, as qwen4's request default
};                                       // (generate.cpp:17988) - SamplerParams' own 0.95 is not this engine's

GenResult generate(const Model& m, Session& s, const std::vector<int32_t>& ids, int64_t n_gen,
                   const std::vector<int32_t>& forced, FILE* ff, FILE* fl,
                   const std::atomic<bool>* stop,
                   const std::function<void(int64_t, double)>& on_prompt,
                   const std::function<void(int32_t)>& on_token,
                   const ReqSampling* rs = nullptr, bool eos_stop = false) {
    const char* phs = std::getenv("STRATA_PHASE_STATS");
    g_ph.on = phs != nullptr && phs[0] != '\0';
    const strata::gemma4::Gemma4Geometry& g = m.g;
    const float emb_scale = std::sqrt((float) g.n_embd);   // gemma4.cpp:164
    const int64_t P = (int64_t) ids.size();
    GenResult r;
    std::vector<float> layer_row, logits_row;   // the dumps' host rows (only when the file is open)
    if (fl) layer_row.resize((size_t) g.n_layers * (size_t) g.n_embd);
    if (ff) logits_row.resize((size_t) g.n_vocab);
    int32_t pos_host = 0, top1_host = 0;

    // one position: the embedding, then every block; the per-layer outputs land in dump_buf
    auto run_position = [&](int32_t tok, int pos) {
        embed_scale(s.x, m.token_embd, m.token_embd_type, (int) tok, (int) g.n_embd, emb_scale, nullptr);
        if (s.img_on) {   // a picture cell: the encoder's row replaces the token's embedding
            const int32_t r = pos < (int64_t) s.img_map.size() ? s.img_map[(size_t) pos] : -1;
            if (r >= 0)
                CK(cudaMemcpyAsync(s.x, s.d_img + (int64_t) r * g.n_embd, (size_t) g.n_embd * 4,
                                   cudaMemcpyDeviceToDevice));
        }
        pos_host = pos;
        CK(cudaMemcpy(s.pos, &pos_host, sizeof(int32_t), cudaMemcpyHostToDevice));
        for (int64_t l = 0; l < g.n_layers; ++l) {
            block_forward(m, s, l, pos);
            if (fl)
                CK(cudaMemcpyAsync(s.dump_buf + (size_t) l * g.n_embd, s.x, (size_t) g.n_embd * 4,
                                   cudaMemcpyDeviceToDevice));
        }
    };
    // the head: output_norm -> the tied-head matvec -> the softcap; the logits stay on the device
    auto head_logits = [&]() {
        gemma4k::rms_norm_f32(s.x, s.head_in, m.output_norm, 1, (int) g.n_embd, (float) g.rms_eps, nullptr);
        matvec_dequant(s.head_in, m.token_embd, m.token_embd_type, s.logits, (int) g.n_vocab,
                       (int) g.n_embd, nullptr);
        softcap(s.logits, g.n_vocab, (float) g.final_logit_softcap, nullptr);
    };
    auto write_layers = [&]() {
        CK(cudaMemcpy(layer_row.data(), s.dump_buf, layer_row.size() * 4, cudaMemcpyDeviceToHost));
        if (std::fwrite(layer_row.data(), 4, layer_row.size(), fl) != layer_row.size()) {
            std::fprintf(stderr, "strata-gemma4: short write on the layer dump\n");
            std::exit(1);
        }
    };

    int64_t p_done = 0;
    const auto t0 = Clock::now();
    // task 025: the prompt runs in CHUNKS of s.batch tokens (block_forward_batch) unless a dump
    // file is open - the dumps are per-position rows, and the parity tooling reads them position by
    // position.  STRATA_PREFILL_BATCH=1 also keeps the per-position path (the kernels' batch shapes
    // are pinned equal by tests/gemma4/batch_test.cpp; this is the escape hatch).
    const bool use_batch = s.batch_on && !fl && !ff;
    int last_chunk = 0;
    if (use_batch) {
        while (p_done < P) {
            if (stop && stop->load()) { r.cancelled = true; break; }
            const int n_tok = (int) std::min<int64_t>((int64_t) s.batch, P - p_done);
            for (int t = 0; t < n_tok; ++t) {
                s.pos_h[(size_t) t] = (int32_t) (p_done + t);
                s.tok_h[(size_t) t] = ids[(size_t) (p_done + t)];
            }
            CK(cudaMemcpy(s.posb, s.pos_h.data(), (size_t) n_tok * sizeof(int32_t),
                          cudaMemcpyHostToDevice));
            CK(cudaMemcpy(s.tokb, s.tok_h.data(), (size_t) n_tok * sizeof(int32_t),
                          cudaMemcpyHostToDevice));
            embed_scale_batch(s.xb, m.token_embd, m.token_embd_type, s.tokb, n_tok, (int) g.n_embd,
                              emb_scale, nullptr);
            overlay_image_rows(s, p_done, n_tok, (int) g.n_embd);
            for (int64_t l = 0; l < g.n_layers; ++l) block_forward_batch(m, s, l, n_tok, p_done);
            last_chunk = n_tok;
            p_done += n_tok;
        }
        if (p_done > 0 && last_chunk > 0) {
            // the decode loop reads s.x: the chunk's LAST row is the prompt's final hidden state
            CK(cudaMemcpyAsync(s.x, s.xb + (int64_t) (last_chunk - 1) * (size_t) g.n_embd,
                               (size_t) g.n_embd * 4, cudaMemcpyDeviceToDevice));
        }
    } else {
        for (; p_done < P; ++p_done) {
            if (stop && stop->load()) { r.cancelled = true; break; }
            run_position(ids[(size_t) p_done], (int) p_done);
            if (fl) write_layers();
        }
    }
    r.prompt_ms = ms_since(t0);
    if (on_prompt) on_prompt(p_done, r.prompt_ms);
    if (g_ph.on) {
        // Split the measurement: the prompt's own phases are reported here and the accumulators
        // zeroed, so the end-of-run line covers the DECODE loop alone (per token = value / the
        // token count the line reports).  Both lines are the serialized truth: every ph_mark
        // cudaDeviceSynchronizes.
        std::fprintf(stderr,
                     "strata-gemma4: phase stats ms PROMPT: attn=%.1f dense=%.1f host=%.1f expert=%.1f "
                     "tail=%.1f | positions=%lld moe-calls=%lld\n",
                     g_ph.attn, g_ph.dense, g_ph.host, g_ph.expert, g_ph.tail,
                     (long long) p_done, (long long) g_ph.n_moe);
        g_ph.attn = g_ph.dense = g_ph.host = g_ph.expert = g_ph.tail = g_ph.head = g_ph.sample = 0;
        g_ph.d2h = g_ph.resolve = g_ph.ptr = g_ph.cpu = g_ph.attn_gpu = g_ph.attn_gw = 0;
        g_ph.attn_launch = g_ph.attn_launch_max = g_ph.attn_sync = g_ph.attn_sync_max = 0;
        g_ph.n_moe = g_ph.n_pos = 0;
        std::fflush(stderr);
    }
    const auto t1 = Clock::now();
    // The pick: the request's sampling chain when it named one (a temperature > 0), the greedy argmax
    // otherwise.  The penalty window is the reply's own tokens (#4590 - the prompt is not counted), or
    // from pen_from on a continued request; the kernel counts occurrences over its last penalty_last_n.
    const bool sampled = rs != nullptr && !rs->sp.greedy && rs->sp.temperature > 0.0f;
    const bool penalized = sampled && rs->sp.penalty_last_n > 0;
    std::vector<int32_t> pen_prefill, pen_win;
    int32_t* pen_dev = nullptr;
    if (penalized) {
        const int64_t from = rs->pen_from >= 0 ? std::max<long long>(0, rs->pen_from) : P;
        for (int64_t t = from; t < P; ++t) pen_prefill.push_back(ids[(size_t) t]);
        CK(cudaMalloc(&pen_dev, (size_t) rs->sp.penalty_last_n * sizeof(int32_t)));
    }
    for (int64_t i = 0; i < n_gen; ++i) {
        if (stop && stop->load()) { r.cancelled = true; break; }
        if (g_ph.on) g_ph.t = Clock::now();
        head_logits();
        if (g_ph.on) ph_mark(g_ph.head);
        if (ff) {
            CK(cudaMemcpy(logits_row.data(), s.logits, logits_row.size() * 4, cudaMemcpyDeviceToHost));
            if (std::fwrite(logits_row.data(), 4, logits_row.size(), ff) != logits_row.size()) {
                std::fprintf(stderr, "strata-gemma4: short write on the logits dump\n");
                std::exit(1);
            }
        }
        // The pick: Philox(seed, the token's position) over the request's chain, as qwen4's decode draws
        // (generate.cpp:22956); the greedy argmax keeps v1's contract (the --tokens path, the parity dumps).
        int hist_len = 0;
        if (sampled) {
            strata::kernels::SamplerParams q = rs->sp;
            q.counter = (uint64_t) (P + i);
            if (penalized) {
                const int64_t pre = (int64_t) pen_prefill.size();
                const int64_t total = pre + (int64_t) r.gen.size();
                const int64_t take = std::min<int64_t>((int64_t) q.penalty_last_n, total);
                pen_win.clear();
                for (int64_t t = total - take; t < total; ++t)
                    pen_win.push_back(t < pre ? pen_prefill[(size_t) t] : r.gen[(size_t) (t - pre)]);
                // the kernel needs a row whenever penalty_last_n > 0; -1 is outside the vocabulary and
                // counts nothing (the first pick of a request with an empty window)
                if (pen_win.empty()) pen_win.push_back(-1);
                CK(cudaMemcpy(pen_dev, pen_win.data(), pen_win.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
                hist_len = (int) pen_win.size();
            }
            strata::kernels::sample_tokens(s.logits, 1, (int) g.n_vocab, pen_dev, hist_len, q, s.top1, nullptr);
        } else {
            argmax(s.logits, (int) g.n_vocab, s.top1, nullptr);
        }
        CK(cudaMemcpy(&top1_host, s.top1, sizeof(int32_t), cudaMemcpyDeviceToHost));
        if (g_ph.on) ph_mark(g_ph.sample);
        r.gen.push_back(top1_host);
        if (on_token) on_token(top1_host);
        if (eos_stop && top1_host == (int32_t) m.eos_id) { r.stopped = true; break; }
        if (i + 1 == n_gen) break;
        const int32_t nx = i < (int64_t) forced.size() ? forced[(size_t) i] : top1_host;
        run_position(nx, (int) (P + i));
        if (fl) write_layers();
    }
    r.decode_ms = ms_since(t1);
    if (pen_dev) CK(cudaFree(pen_dev));
    if (g_ph.on) {
        std::fprintf(stderr,
                     "strata-gemma4: phase stats ms DECODE: attn=%.1f (gpu=%.1f gpuw=%.1f "
                     "launch=%.1f/%.1f sync=%.1f/%.1f) dense=%.1f host=%.1f "
                     "(d2h=%.1f resolve=%.1f ptr=%.1f cpu=%.1f) expert=%.1f "
                     "tail=%.1f head=%.1f sample=%.1f | tokens=%zu layer-calls=%lld moe-calls=%lld\n",
                     g_ph.attn, g_ph.attn_gpu, g_ph.attn_gw, g_ph.attn_launch, g_ph.attn_launch_max,
                     g_ph.attn_sync, g_ph.attn_sync_max,
                     g_ph.dense, g_ph.host, g_ph.d2h, g_ph.resolve, g_ph.ptr, g_ph.cpu,
                     g_ph.expert, g_ph.tail, g_ph.head, g_ph.sample,
                     r.gen.size(), g_ph.n_pos, g_ph.n_moe);
        std::fflush(stderr);
    }
    return r;
}

// --------------------------------------------------------------------------------------------
// --serve (task 014): the line protocol serve/server.py reads.  One resident engine, one session:
// the KV cache + expert tier open ONCE at startup (sized from ctx) and the memory is reused across
// requests; each GEN recomputes from position 0 (v1's session model - no prefix reuse).  Engine ->
// server, EVERY line std::fflush-ed (a missed flush hangs the server on readline): READY <ctx> stop
// at startup, then per request PP <done> <fresh> <ms> <tok/s>, one T <id> per generated token
// (flushed as it is generated), DONE <produced> <prompt_tokens> <prompt_ms> <decode_ms> <finish>;
// finish is "length" at max_new, "cancel" after a STOP.  Server -> engine: GEN <max_new>
// [key=value ...] <id,id,...> (the server's per-request keys - sampling, budget, penalties - ride
// between max_new and the ids and are skipped; the ids start at the first token without '='), STOP
// (cancel the running request at its next step; the engine stays resident), BGEN (refused: BADM 0 0,
// single session), QUIT / EOF (exit 0).  GENI <max_new> [key=value ...] <embeddings file> <ids> is
// GEN plus the pictures (--vision): the file is the encoder's strata-vision records (images.hpp),
// laid over the prompt's <|image|> runs before the prompt is read.  A reader thread owns stdin - raw read(2), qwen4's pattern:
// glibc's exit() flushes every stream and waits on stdin's lock, which a std::getline blocked in
// input holds, so an engine ending on an error through std::getline's stdin would hang in exit() -
// so a STOP can interrupt a decode in flight.  The stop flag is reset per request (a STOP that
// arrived between requests is stale, qwen4's rule).
// --------------------------------------------------------------------------------------------
struct ServeInput {
    std::atomic<bool> stop{false};   // STOP: cancel the running request at its next step
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::string> lines;   // the queued request lines (STOP itself never queues)
    bool eof = false;                // stdin closed: exit 0
};

// The gemma4 picture cell: <|image|>, the token the canonical template writes per picture.  The
// server expands it into <|image> + this token x N + <image|> (the HF processor's layout:
// boi_token_id 255999, image_token_id 258880, eoi_token_id 258882 in gemma4's config); the engine
// lays the encoder's rows over the runs of this token (images.hpp) and the markers around them
// keep their own token embeddings.
constexpr int32_t kImageCell = 258880;

int serve(const Model& m, int ctx, int64_t expert_cache_slots, double resident_gib, int64_t vram_reserve_mib,
          gemma4k::KvFormat kv_fmt, int64_t kv_resident, bool vision) {
    std::printf("READY %d stop\n", ctx);   // "stop": this engine honours STOP (server.py:1270); no hold/holdb
    std::fflush(stdout);
    std::string err;
    Session sess;
    if (!sess.alloc(m, ctx, false, kv_fmt, kv_resident)) {
        std::fprintf(stderr, "strata-gemma4: session allocation failed\n");
        return 1;
    }
    report_kv(m, sess, ctx);
    if (!sess.tier.open(m, expert_cache_slots, resident_gib, vram_reserve_mib, err)) {
        std::fprintf(stderr, "strata-gemma4: %s\n", err.c_str());
        return 1;
    }
    report_tier(sess);
    if (sess.batch_on)
        std::fprintf(stderr, "strata-gemma4: prefill batch: %d tokens/chunk\n", sess.batch);

    // the reader: a detached thread owns stdin (raw read(2) - see the block comment above).  STOP
    // sets the flag; anything else queues; EOF ends the engine.  What the thread touches is the
    // shared ServeInput, never this function's locals: it may sit in read(2) past the return (qwen4's
    // 0.1.44 note).
    const auto in = std::make_shared<ServeInput>();
    std::thread([in] {
        std::string l, buf;
        char chunk[4096];
        auto getline_fd = [&](std::string& out) -> bool {
            for (;;) {
                const size_t nlpos = buf.find('\n');
                if (nlpos != std::string::npos) {
                    out.assign(buf, 0, nlpos);
                    buf.erase(0, nlpos + 1);
                    return true;
                }
#if defined(_WIN32)
                const int n = _read(0, chunk, (unsigned) sizeof chunk);
#else
                const ssize_t n = ::read(0, chunk, sizeof chunk);
                if (n < 0 && errno == EINTR) continue;
#endif
                if (n <= 0) {
                    if (buf.empty()) return false;
                    out.swap(buf);
                    buf.clear();
                    return true;
                }
                buf.append(chunk, (size_t) n);
            }
        };
        while (getline_fd(l)) {
            if (!l.empty() && l.back() == '\r') l.pop_back();
            if (l.empty()) continue;
            if (l == "STOP") { in->stop.store(true); continue; }   // cancel the running request
            std::lock_guard<std::mutex> lk(in->mu);
            in->lines.push_back(l);
            in->cv.notify_one();
        }
        std::lock_guard<std::mutex> lk(in->mu);
        in->eof = true;
        in->cv.notify_one();
    }).detach();

    std::string line;
    while (true) {
        // the next request line: the queue first, then EOF (qwen4's next_line shape)
        {
            std::unique_lock<std::mutex> lk(in->mu);
            while (in->lines.empty() && !in->eof)
                in->cv.wait(lk);
            if (in->lines.empty()) break;   // EOF: exit 0
            line = std::move(in->lines.front());
            in->lines.pop_front();
        }
        in->stop.store(false);   // a STOP that arrived between requests is stale
        if (line == "QUIT") break;   // the server's close(): STOP + QUIT, then stdin closed
        if (line.rfind("BGEN ", 0) == 0 || line.rfind("BGENI ", 0) == 0) {
            std::printf("BADM 0 0\n");   // single session: refuse the batch slot (server.py's BADM reader)
            std::fflush(stdout);
            continue;
        }
        // GEN / GENI, one parse (q36's shape): GEN <max_new> [key=value ...] <id,id,...>, GENI adds
        // the embeddings file between the keys and the ids.  qwen4's field-splitting shape
        // (generate.cpp:17971) - the tokens with '=' are the request's keys, the next token without one
        // starts the payload (GEN: the ids; GENI: the file path, then the ids).  The sampling keys are
        // read (qwen4's names and defaults, generate.cpp:17988): temperature=F, top_p=F, top_k=N,
        // min_p=F, penalty_last_n=N, penalty_repeat=F, penalty_freq=F, penalty_present=F, seed=N,
        // pen_from=N.  A request with no temperature (or 0) keeps the greedy argmax; the engine's other
        // keys (hold, cvec, logprobs, ...) are still skipped.
        const bool geni = line.rfind("GENI ", 0) == 0;
        if (!geni && line.rfind("GEN ", 0) != 0) {
            std::printf("ERR expected: GEN <max_new> [key=value ...] <id,id,...> or "
                        "GENI <max_new> [key=value ...] <file> <id,id,...>\n");
            std::fflush(stdout);
            continue;
        }
        char* endp = nullptr;
        const long long max_new = std::strtoll(line.c_str() + (geni ? 5 : 4), &endp, 10);
        ReqSampling rsp;
        float req_temperature = 0.0f;
        unsigned long long req_seed = 0;
        for (;;) {
            while (*endp == ' ') ++endp;
            const char* start = endp;
            while (*endp != '\0' && *endp != ' ') ++endp;
            if (endp == start) break;
            const std::string tok(start, (size_t) (endp - start));
            const size_t eq = tok.find('=');
            if (eq == std::string::npos) { endp = const_cast<char*>(start); break; }
            const std::string key = tok.substr(0, eq);
            const std::string val = tok.substr(eq + 1);
            if (key == "temperature") req_temperature = std::strtof(val.c_str(), nullptr);
            else if (key == "top_p") rsp.sp.top_p = std::strtof(val.c_str(), nullptr);
            else if (key == "top_k") rsp.sp.top_k = std::atoi(val.c_str());
            else if (key == "min_p") rsp.sp.min_p = std::clamp(std::strtof(val.c_str(), nullptr), 0.0f, 1.0f);
            else if (key == "penalty_last_n") rsp.sp.penalty_last_n = std::max(0, std::atoi(val.c_str()));
            else if (key == "penalty_repeat") rsp.sp.penalty_repeat = std::strtof(val.c_str(), nullptr);
            else if (key == "penalty_freq") rsp.sp.penalty_freq = std::strtof(val.c_str(), nullptr);
            else if (key == "penalty_present") rsp.sp.penalty_present = std::strtof(val.c_str(), nullptr);
            else if (key == "seed") req_seed = std::strtoull(val.c_str(), nullptr, 10);
            else if (key == "pen_from") rsp.pen_from = std::atoll(val.c_str());
            // every other key is skipped as before
        }
        rsp.sp.greedy = req_temperature <= 0.0f;
        rsp.sp.temperature = req_temperature;
        if (!rsp.sp.greedy && req_seed == 0)
            req_seed = (unsigned long long) Clock::now().time_since_epoch().count();   // qwen4's serve default
        rsp.sp.seed = req_seed;
        std::string emb;
        if (geni) {   // the token without '=' at endp is the embeddings file's path (no spaces)
            char* e = endp;
            while (*e != '\0' && *e != ' ') ++e;
            emb.assign(endp, (size_t) (e - endp));
            endp = const_cast<char*>(e);
        }
        std::vector<int32_t> ids;
        if (endp != nullptr) ids = parse_ids(endp);
        if (max_new < 1 || ids.empty() || (geni && emb.empty())) {
            std::printf("ERR bad request: %s\n", max_new < 1 ? "max_new" : (geni && emb.empty()) ? "no embeddings file" : "no ids");
            std::fflush(stdout);
            continue;
        }
        if (geni) {
            if (!vision) {
                std::printf("ERR this engine was started without --vision\n");
                std::fflush(stdout);
                continue;
            }
            strata::gemma4::Images imgs;
            const std::string ve = read_images(emb, ids, kImageCell, m.g.n_embd, imgs);
            if (!ve.empty()) {
                std::printf("ERR %s\n", ve.c_str());
                std::fflush(stdout);
                continue;
            }
            sess.set_images(imgs.rows, imgs.cell_row);
        } else {
            sess.clear_images();   // a text request never sees a previous request's pictures
        }
        // task 013's guard, serve's shape: the run's positions are 0..P+max_new-2 (the last generated
        // token is never fed back) and the full layers are linear over ctx - the server respects
        // max_tokens, so this only fires on a misuse; the engine stays resident (server.py: an ERR
        // ends the request without a DONE, #1059).  max_new > ctx first: strtoll saturates at
        // LLONG_MAX, and the sum below must not overflow.
        if (max_new > ctx || (int64_t) ids.size() + max_new - 1 > ctx) {
            std::printf("ERR request exceeds --max-context %d\n", ctx);
            std::fflush(stdout);
            continue;
        }
        const int64_t P = (int64_t) ids.size();
        // recompute-per-request (v1's session model): the cache rows are overwritten from position 0;
        // the KV cache + expert tier are NOT re-allocated (the memory is reused)
        const GenResult r = generate(m, sess, ids, max_new, {}, nullptr, nullptr, &in->stop,
                                     [](int64_t done, double ms) {
                                         // PP <done> <fresh> <ms> <tok/s>: the server's progress reader
                                         // (server.py:1872) - one line for the whole prompt (v1 reads it in
                                         // one pass, no chunks); the tok/s is the prompt's own rate
                                         std::printf("PP %lld %lld %.1f %.2f\n", (long long) done,
                                                     (long long) done, ms,
                                                     ms > 0.0 ? (double) done / (ms / 1000.0) : 0.0);
                                         std::fflush(stdout);
                                     },
                                     [](int32_t tok) {
                                         std::printf("T %d\n", tok);   // streamed as it is generated
                                         std::fflush(stdout);
                                     },
                                     &rsp, true);   // eos_stop: the model's end token ends the reply, finish "stop"
        std::printf("DONE %d %d %.1f %.1f %s\n", (int) r.gen.size(), (int) P, r.prompt_ms, r.decode_ms,
                    r.finish());
        std::fflush(stdout);
        if (const char* ts = std::getenv("STRATA_TIER_STATS"); ts != nullptr && ts[0] != '\0') {
            const ExpertTier& t = sess.tier;
            const long long tot = (long long) (t.hits + t.staged + t.file_served);
            std::fprintf(stderr,
                         "strata-gemma4: tier stats: hits=%lld (%.1f%%) admits=%lld staged=%lld ram_served=%lld file_served=%lld cpu_served=%lld total_refs=%lld\n",
                         (long long) t.hits, tot > 0 ? 100.0 * (double) t.hits / (double) tot : 0.0,
                         (long long) t.admits, (long long) t.staged, (long long) t.ram_served,
                         (long long) t.file_served, (long long) t.cpu_served, tot);
            std::fprintf(stderr,
                         "strata-gemma4: tier stats: RAM complement holds %lld of %lld MiB (%s), pre-filled %lld, "
                         "%lld copies wasted by VRAM admission\n",
                         (long long) (t.ram_used >> 20), (long long) (t.ram_size >> 20),
                         t.ram ? (t.ram_pinned ? "pinned" : "malloc'd") : "none",
                         (long long) t.ram_prefilled, (long long) t.ram_wasted);
            std::fflush(stderr);
        }
    }
    return 0;
}

}  // namespace

int strata::gemma4::run(int argc, char** argv) {
    std::string model, tokens, force, dump_full, dump_layers, emb_file;
    int ctx = 32768, n_gen = 64;
    bool serve_mode = false;
    bool vision = false;
    // STEP-1a: the VRAM expert tier (qwen4's management logic).  Names and defaults match the
    // qwen4.json config the family switch passes on, so one config drives both engines.
    int64_t expert_cache_slots = -1;   // --expert-cache: auto (-1), 0 (off), or N slots
    double resident_gib = 6.0;         // --resident-budget-gib (qwen4.json's default)
    int64_t vram_reserve_mib = 3072;   // --vram-reserve-mib (qwen4.json's default)
    gemma4k::KvFormat kv_fmt = gemma4k::KvFormat::Bf16;   // --kv fp16|int8
    int64_t kv_resident = 0;                              // --kv-resident N (0: the whole KV in VRAM)
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "strata-gemma4: %s needs a value\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        // strata's names where they mean the same thing (the family switch passes strata's command line on)
        if (a == "--model" || a == "--native") model = next();
        else if (a == "--gpu") (void) next();   // applied by strata before the switch (CUDA/HIP_VISIBLE_DEVICES)
        else if (a == "--max-context") ctx = std::atoi(next().c_str());
        else if (a == "--tokens") tokens = next();
        else if (a == "--tokens-file") {   // the same list of ids, whitespace-separated, for prompts past ARG_MAX
            const std::string path = next();
            std::ifstream in(path);
            if (!in) { std::fprintf(stderr, "strata-gemma4: cannot open %s\n", path.c_str()); return 2; }
            std::string txt((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            for (char& c : txt)
                if (c == ',') c = ' ';
            tokens += txt;
        }
        else if (a == "--n") n_gen = std::atoi(next().c_str());
        else if (a == "--force") force = next();
        else if (a == "--dump-full-logits") dump_full = next();
        else if (a == "--dump-layers") dump_layers = next();
        else if (a == "--serve") serve_mode = true;
        else if (a == "--vision") vision = true;   // pictures: GENI / --emb take the encoder's rows
        else if (a == "--emb") emb_file = next();  // --tokens with pictures: a strata-vision file (the ids carry the <|image|> runs)
        else if (a == "--sfarbic") (void) next();   // the whole model in one file: accepted, unused until then
        // STEP-1a: the expert tier's knobs (qwen4's names).  --mmap-experts is the GGUF's own mapping
        // (always on here), accepted so a qwen4-style config passes through untouched.
        else if (a == "--expert-cache") {
            const std::string v = next();
            expert_cache_slots = (v == "auto") ? -1 : (int64_t) std::atoll(v.c_str());
        }
        else if (a == "--resident-budget-gib") resident_gib = std::atof(next().c_str());
        else if (a == "--vram-reserve-mib") vram_reserve_mib = (int64_t) std::atoll(next().c_str());
        else if (a == "--mmap-experts") {}
        // task 014: single session - the batch family flags refuse with their own message instead of
        // falling into the usage branch (generate.cpp's spellings: --batch / --slots, plus the server's
        // --parallel and the group knobs, so a config that asks for batch slots is refused by name)
        else if (a == "--batch" || a == "--slots" || a == "--parallel" || a == "--batch-groups" ||
                 a == "--batch-mtp") {
            std::fprintf(stderr,
                         "strata-gemma4: batch decoding: not supported yet for gemma4 (single session)\n");
            return 2;
        }
        else if (a == "--mtp" || a == "--spec") {
            (void) next();
            std::fprintf(stderr,
                         "strata-gemma4: MTP not supported yet — the Gemma 4 assistant is not implemented; use the main "
                         "model file\n");
            return 2;
        }
        // the KV storage (--kv) and the streaming window (--kv-resident): the qwen4 config's
        // knobs.  fp16 = the bf16 rows (task 013's storage, the name the main engine's flag
        // carries); int8 = codes + fp32 scales per 64 values, half the cache; k8v4 = the main
        // engine's hybrid (unrotated int8 K + the FWHT-rotated q4_0 V).  The main engine's
        // q4_0 / q4s are refused with their own message instead of the usage branch.
        else if (a == "--kv") {
            const std::string v = next();
            if (v == "fp16") kv_fmt = gemma4k::KvFormat::Bf16;
            else if (v == "int8") kv_fmt = gemma4k::KvFormat::Int8;
            else if (v == "k8v4") kv_fmt = gemma4k::KvFormat::Hybrid;
            else {
                std::fprintf(stderr,
                             "strata-gemma4: --kv %s: not supported yet for gemma4 (fp16, int8, k8v4)\n",
                             v.c_str());
                return 2;
            }
        }
        else if (a == "--kv-resident") {
            kv_resident = (int64_t) std::atoll(next().c_str());
            if (kv_resident < 0) {
                std::fprintf(stderr, "strata-gemma4: --kv-resident must be >= 0\n");
                return 2;
            }
        } else {
            std::fprintf(stderr,
                         "usage: strata-gemma4 --model GGUF [--max-context N] [--vision]\n"
                         "       (--serve | --tokens IDS [--n N] [--force IDS] [--dump-full-logits F] "
                         "[--dump-layers F] [--emb FILE])\n");
            return 2;
        }
    }
    if (model.empty()) { std::fprintf(stderr, "strata-gemma4: --model is required\n"); return 2; }
    if (ctx < 256) { std::fprintf(stderr, "strata-gemma4: bad --max-context\n"); return 2; }

    Model m;
    std::string err;
    try {
        if (!load(model, m, err)) { std::fprintf(stderr, "strata-gemma4: %s\n", err.c_str()); return 1; }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "strata-gemma4: %s\n", e.what());
        return 1;
    }
    std::fprintf(stderr,
                 "strata-gemma4: %s: %zu tensors (layout checked), %.1f MiB uploaded (the experts stay host-mapped)\n",
                 model.c_str(), m.file->meta().tensors().size(), (double) m.uploaded / (1024.0 * 1024.0));
    print_geometry(m.g);
    if (serve_mode)
        return serve(m, ctx, expert_cache_slots, resident_gib, vram_reserve_mib, kv_fmt, kv_resident, vision);
    // q36's contract (q36_engine.cu:4084): with neither --tokens nor --serve there is nothing to run -
    // an error, not a silent success (the family switch returns this rc, generate.cpp:3984)
    if (tokens.empty()) {
        std::fprintf(stderr, "strata-gemma4: --tokens or --serve is required\n");
        return 2;
    }
    const std::vector<int32_t> ids = parse_ids(tokens.c_str());
    if (ids.empty()) { std::fprintf(stderr, "strata-gemma4: --tokens has no ids\n"); return 2; }
    std::printf("ids:");
    for (int32_t t : ids) std::printf(" %d", t);
    std::printf("\n");

    // ---- the run: one position at a time (the FFN kernels of tasks 008/009 are single-row; the
    // per-position prefill loop is this task's contract), greedy, with the two dumps ----
    const std::vector<int32_t> forced = parse_ids(force.c_str());
    if (!forced.empty()) n_gen = (int) forced.size() + 1;   // q36's rule (q36_engine.cu's run shape)
    const int64_t P = (int64_t) ids.size();
    const int64_t total_pos = P + (n_gen > 0 ? (int64_t) n_gen - 1 : 0);
    // task 013: the cache is sized from --max-context (serve gets positions incrementally); a batch
    // run may not exceed it - the server respects max_tokens, so this only fires on a misuse.
    if (total_pos > ctx) {
        std::fprintf(stderr, "strata-gemma4: prompt + generation exceeds --max-context %d\n", ctx);
        return 2;
    }
    FILE* ff = nullptr;
    FILE* fl = nullptr;
    if (!dump_full.empty() && !(ff = std::fopen(dump_full.c_str(), "wb"))) {
        std::fprintf(stderr, "strata-gemma4: cannot open %s for writing\n", dump_full.c_str());
        return 1;
    }
    if (!dump_layers.empty() && !(fl = std::fopen(dump_layers.c_str(), "wb"))) {
        std::fprintf(stderr, "strata-gemma4: cannot open %s for writing\n", dump_layers.c_str());
        return 1;
    }

    Session sess;
    if (!sess.alloc(m, ctx, fl != nullptr, kv_fmt, kv_resident)) {
        std::fprintf(stderr, "strata-gemma4: session allocation failed\n");
        return 1;
    }
    report_kv(m, sess, ctx);
    // STEP-1a: the VRAM expert tier.  --expert-cache 0 disables it (every routed expert is staged,
    // the pre-cache path's bytes); auto sizes the slot arena from the free VRAM less the reserve.
    if (!sess.tier.open(m, expert_cache_slots, resident_gib, vram_reserve_mib, err)) {
        std::fprintf(stderr, "strata-gemma4: %s\n", err.c_str());
        return 1;
    }
    report_tier(sess);
    if (sess.batch_on)
        std::fprintf(stderr, "strata-gemma4: prefill batch: %d tokens/chunk\n", sess.batch);
    // --emb: the offline picture path (q36's rule: it needs --vision) - the ids carry the <|image|>
    // runs, the file the encoder's rows; the prefill lays them over the cells like a GENI request
    if (!emb_file.empty()) {
        if (!vision) {
            std::fprintf(stderr, "strata-gemma4: --emb needs --vision\n");
            return 2;
        }
        strata::gemma4::Images imgs;
        const std::string ve = read_images(emb_file, ids, kImageCell, m.g.n_embd, imgs);
        if (!ve.empty()) {
            std::fprintf(stderr, "strata-gemma4: %s\n", ve.c_str());
            return 1;
        }
        sess.set_images(imgs.rows, imgs.cell_row);
        std::fprintf(stderr, "strata-gemma4: %lld picture rows over %zu prompt cells\n",
                     (long long) imgs.n_rows, ids.size());
    }
    // task 014: the prompt + greedy loop is generate()'s - the same code --serve runs per request,
    // the refactor value-preserving (the dumps and --force's rule ride with it)
    const GenResult r = generate(m, sess, ids, n_gen, forced, ff, fl, nullptr, {}, {});
    if (ff) std::fclose(ff);
    if (fl) std::fclose(fl);
    std::printf("gen:");
    for (int32_t t : r.gen) std::printf(" %d", t);
    std::printf("\n");
    std::fprintf(stderr,
                 "strata-gemma4: prompt %zu tokens in %.1f ms (%.1f tok/s), %zu generated in %.1f ms (%.1f tok/s)\n",
                 (size_t) P, r.prompt_ms, r.prompt_ms > 0 ? (double) P / (r.prompt_ms / 1000.0) : 0.0,
                 r.gen.size(), r.decode_ms, r.decode_ms > 0 ? (double) r.gen.size() / (r.decode_ms / 1000.0) : 0.0);
    if (sess.tier.on)
        std::fprintf(stderr,
                     "strata-gemma4: expert tier: %lld resident of %lld slots, hits %lld, admits %lld, staged %lld "
                     "(ram %lld, file %lld), cpu %lld, RAM complement %lld/%lld MiB\n",
                     (long long) sess.tier.cache.resident(), (long long) sess.tier.cache.slots(),
                     (long long) sess.tier.hits, (long long) sess.tier.admits, (long long) sess.tier.staged,
                     (long long) sess.tier.ram_served, (long long) sess.tier.file_served,
                     (long long) sess.tier.cpu_served,
                     (long long) (sess.tier.ram_used >> 20), (long long) (sess.tier.ram_size >> 20));
    return 0;
}