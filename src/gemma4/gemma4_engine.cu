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
// greedy argmax.  The per-position layer dump is llama.cpp's "l_out-N" (gemma4.cpp:398: the block output AFTER
// the layer_output_scale multiply, gemma4.cpp:392-393) in the [pos][layer][n_embd] f32 layout the reference
// dumper writes; the full-logits dump is the POST-softcap logits of every greedy step (the reference graph
// softcaps in-graph, so its dumps are post-softcap too).
//
// Memory: the GGUF is mmap'd (strata::GgufModel) and only its metadata and tensor directory are read at open -
// the 16.8 GB model file is never materialised here.  The loader uploads the small tensors (every norm, the
// router weight/scales, output_norm, rope_freqs) as f32 and every projection / the embedding as its GGUF
// bytes (cudaMalloc + cudaMemcpy, task 004's pattern).  The experts are the exception: 128 fused gate_up
// slabs + 128 down slabs per layer are ~14.4 GB - more than the VRAM - so they STAY HOST-MAPPED (the mmap)
// and the driver streams the selected experts' slabs into a device scratch laid out at expert-id slab offsets
// (k_expert_ffn_gelu indexes gate_up + e * slab, so the scratch mimics the file's per-expert layout) before
// each layer's top-8 launch.  Slow but correct by construction; the resident-budget planner is a later task.
// Nothing is dequantised on the host anywhere: every quantised tensor is dequantised in the kernels
// (gemma4k::dev_dequant_elem, bitwise against the host reference's strata::dequantize_*).
#include "strata/artifact/gguf_reader.hpp"
#include "strata/gemma4/engine.hpp"
#include "strata/gemma4/geometry.hpp"
#include "strata/gemma4/layout.hpp"

#include "gemma4_kernels.cuh"   // tasks 007-009's kernels (ONE translation unit includes them: this file)

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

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
double ms_since(const Clock::time_point& t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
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
    float* router_inp = nullptr;         // ffn_gate_inp.weight, f32 [n_expert][n_embd] (byte-identical to the
                                         // GGUF [n_embd, n_expert] dim0-contiguous - gemma4_kernels.cuh's
                                         // router contract)
    float* router_scale = nullptr;       // ffn_gate_inp.scale [n_embd]
    float* down_exps_scale = nullptr;    // ffn_down_exps.scale [n_expert]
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
    float* output_norm = nullptr;        // [n_embd]
    float* rope_freqs = nullptr;         // [n_rot_full / 2], nullptr when the file carries none
    uint8_t* token_embd = nullptr;       // Q6_K [n_embd, n_vocab] (the tied head AND the embedding)
    uint32_t token_embd_type = 0;
    std::vector<LayerWeights> layers;
    uint64_t uploaded = 0;               // device bytes uploaded at load (for the log line)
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
        L.router_inp = f32(B + "ffn_gate_inp.weight");
        L.router_scale = f32(B + "ffn_gate_inp.scale");
        L.down_exps_scale = f32(B + "ffn_down_exps.scale");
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

/// --serve's stub (the protocol comes with task 014): READY, then one ERR line per request until STOP or EOF.
int serve(int ctx) {
    std::printf("READY %d stop\n", ctx);
    std::fflush(stdout);
    std::string l;
    while (std::getline(std::cin, l)) {
        if (!l.empty() && l.back() == '\r') l.pop_back();
        if (l.empty()) continue;
        if (l == "STOP") break;
        std::printf("ERR serve: not implemented yet\n");
        std::fflush(stdout);
    }
    return 0;
}

// --------------------------------------------------------------------------------------------
// The forward's own kernels: the projections and the head are matvecs against QUANTISED weights (the
// GGUF bytes, dequantised on the fly - the same dev_dequant_elem the FFN kernels use, bitwise against
// the host reference), and the block's residuals, the layer tail and the logit softcap / argmax are
// small f32 ops.  The arithmetic follows the house pattern: the matvec dot is block_dot_dequant's
// double block reduction (k_attn_fwd's shape - the oracle's f32 sequential dot is the accuracy floor,
// the 1e-4 parity gate lives with it; recorded), and the residual / tail fusions keep the oracle's op
// order with the *_rn intrinsics so no FMA fuses a step the host reference performs separately.
// --------------------------------------------------------------------------------------------

/// y[o] = sum_i dequant(W[o * n_in + i]) * x[i] - one block per output row (grid-stride), the row
/// dequantised on the fly against the shared x.  W is [n_out][n_in] row-major: the GGUF dim0-contiguous
/// projection layout IS this (layout.hpp:50), no transpose anywhere.  Used for attn_q / attn_k / attn_v
/// ([n_head*hd | nkv*hd][n_embd]), attn_output ([n_embd][n_head*hd]) and the tied head
/// ([n_vocab][n_embd]).
__global__ void __launch_bounds__(256) k_matvec_dequant(const float* __restrict__ x, const uint8_t* __restrict__ w,
                                                        uint32_t type, float* __restrict__ y, int n_out, int n_in) {
    __shared__ double warp_part[8];
    __shared__ float s_sh;
    const int tid = threadIdx.x;
    for (int o = blockIdx.x; o < n_out; o += gridDim.x)
        y[o] = gemma4k::block_dot_dequant(type, w, (int64_t) o * (int64_t) n_in, x, n_in, tid, warp_part, &s_sh);
}

/// dst[i] = dequant(emb[tok * n + i]) * scale - the embedding row (one block).  The scale is sqrt(n_embd)
/// (gemma4.cpp:164: the token embeddings are scaled by sqrtf(n_embd); raw image embeddings are not, and
/// there is no vision here).
__global__ void __launch_bounds__(256) k_embed_scale(float* __restrict__ dst, const uint8_t* __restrict__ emb,
                                                     uint32_t type, int tok, int n, float scale) {
    for (int i = threadIdx.x; i < n; i += 256)
        dst[i] = gemma4k::dev_dequant_elem(type, emb, (int64_t) tok * (int64_t) n + (int64_t) i) * scale;
}

/// dst[i] = dst[i] + (src[i] * scale) * w[i], scale = 1/sqrt(mean(src^2) + eps) - the post-attention
/// residual fused: attn_out = x + rmsnorm(wo) * post_attention_norm.weight (host_reference.hpp:396-401;
/// the norm itself is ops.cpp:3960-3978's shape - the square in f32, the sum in double, the weighted
/// result (x * scale) * w left-associative).  One block.
__global__ void __launch_bounds__(256) k_rms_add(float* __restrict__ dst, const float* __restrict__ src,
                                                 const float* __restrict__ w, int n, float eps) {
    __shared__ double warp_part[8];
    __shared__ float scale_sh;
    const int tid = threadIdx.x;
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
/// scale is a single scalar multiply, los[0], gemma4.cpp:392-393).  One block.
__global__ void __launch_bounds__(256) k_tail(float* __restrict__ dst, const float* __restrict__ src,
                                              const float* __restrict__ w, const float* __restrict__ los, int n,
                                              float eps) {
    __shared__ double warp_part[8];
    __shared__ float scale_sh;
    const int tid = threadIdx.x;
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
    const int blocks = n_out < 65535 ? n_out : 65535;
    k_matvec_dequant<<<(unsigned) blocks, 256, 0, (cudaStream_t) stream>>>(x, (const uint8_t*) w, type, y, n_out,
                                                                           n_in);
}

inline void embed_scale(float* dst, const void* emb, uint32_t type, int tok, int n, float scale, void* stream) {
    k_embed_scale<<<1, 256, 0, (cudaStream_t) stream>>>(dst, (const uint8_t*) emb, type, tok, n, scale);
}

inline void rms_add(float* dst, const float* src, const float* w, int n, float eps, void* stream) {
    k_rms_add<<<1, 256, 0, (cudaStream_t) stream>>>(dst, src, w, n, eps);
}

inline void tail(float* dst, const float* src, const float* w, const float* los, int n, float eps, void* stream) {
    k_tail<<<1, 256, 0, (cudaStream_t) stream>>>(dst, src, w, los, n, eps);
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
// cache is a plain per-layer in-memory vector (task 013 gives it a structure - here it simply grows with
// the positions run, and the attention kernel's window handles the SWA layers over it).  The expert
// scratch mimics the GGUF's per-expert slab layout at expert-id offsets so the UNMODIFIED
// gemma4k::expert_ffn_gelu (which indexes gate_up + e * slab) can read streamed slabs: one launch per
// layer covers the top-8 in the oracle's sequential order (host_reference.hpp:517-527).
// --------------------------------------------------------------------------------------------
struct Session {
    float *x = nullptr, *hn = nullptr, *head_in = nullptr, *q = nullptr, *k = nullptr, *v = nullptr;
    float *attn_buf = nullptr, *wo = nullptr, *h1 = nullptr, *mlp = nullptr, *moe_out = nullptr;
    float *moe_in = nullptr, *logits = nullptr;
    int32_t* ids = nullptr;      // the router's top-k ids [n_expert_used]
    float* wts = nullptr;        // their renormalised weights
    int32_t* pos = nullptr;      // [1] the absolute position of the token being run
    int32_t* top1 = nullptr;     // [1] the argmax of the last head_logits()
    float* dump_buf = nullptr;   // [n_layers][n_embd] the per-position layer dump (--dump-layers only)
    uint8_t* gu_scratch = nullptr;
    uint8_t* dn_scratch = nullptr;
    std::vector<float*> k_cache, v_cache;   // per layer [total_pos][n_head_kv * head_dim]

    ~Session() {
        void** all[] = {(void**) &x, (void**) &hn, (void**) &head_in, (void**) &q, (void**) &k, (void**) &v,
                        (void**) &attn_buf, (void**) &wo, (void**) &h1, (void**) &mlp, (void**) &moe_out,
                        (void**) &moe_in, (void**) &logits, (void**) &ids, (void**) &wts, (void**) &pos,
                        (void**) &top1, (void**) &dump_buf, (void**) &gu_scratch, (void**) &dn_scratch};
        // (void): a destructor cannot report a failed free (the house CK would exit(1) mid-unload)
        for (void** p : all)
            if (*p) (void) cudaFree(*p);
        for (float* p : k_cache) if (p) (void) cudaFree(p);
        for (float* p : v_cache) if (p) (void) cudaFree(p);
    }

    /// total_pos: every position this run will execute (the prompt + the tokens fed back); the caches
    /// are sized for exactly that many slots.
    bool alloc(const Model& m, int64_t total_pos, bool want_dump_layers) {
        const strata::gemma4::Gemma4Geometry& g = m.g;
        const int64_t ne = g.n_embd;
        int64_t max_q = 0, max_kv = 0, gu_max = 0, dn_max = 0;
        for (int64_t l = 0; l < g.n_layers; ++l) {
            max_q = std::max(max_q, g.n_head * g.head_dim[(size_t) l]);
            max_kv = std::max(max_kv, g.n_head_kv[(size_t) l] * g.head_dim[(size_t) l]);
            gu_max = std::max(gu_max, g.n_expert * m.layers[(size_t) l].gu_slab);
            dn_max = std::max(dn_max, g.n_expert * m.layers[(size_t) l].dn_slab);
        }
        auto fbuf = [&](float*& p, int64_t n) { CK(cudaMalloc(&p, (size_t) n * 4)); };
        fbuf(x, ne); fbuf(hn, ne); fbuf(head_in, ne); fbuf(q, max_q); fbuf(k, max_kv); fbuf(v, max_kv);
        fbuf(attn_buf, max_q); fbuf(wo, ne); fbuf(h1, ne); fbuf(mlp, ne); fbuf(moe_out, ne); fbuf(moe_in, ne);
        fbuf(logits, g.n_vocab);
        CK(cudaMalloc(&ids, (size_t) g.n_expert_used * sizeof(int32_t)));
        CK(cudaMalloc(&wts, (size_t) g.n_expert_used * sizeof(float)));
        CK(cudaMalloc(&pos, sizeof(int32_t)));
        CK(cudaMalloc(&top1, sizeof(int32_t)));
        if (want_dump_layers) fbuf(dump_buf, g.n_layers * ne);
        CK(cudaMalloc(&gu_scratch, (size_t) gu_max));
        CK(cudaMalloc(&dn_scratch, (size_t) dn_max));
        k_cache.resize((size_t) g.n_layers);
        v_cache.resize((size_t) g.n_layers);
        for (int64_t l = 0; l < g.n_layers; ++l) {
            const int64_t n = total_pos * g.n_head_kv[(size_t) l] * g.head_dim[(size_t) l];
            CK(cudaMalloc(&k_cache[(size_t) l], (size_t) n * 4));
            CK(cudaMalloc(&v_cache[(size_t) l], (size_t) n * 4));
        }
        return true;
    }
};

/// One transformer block over the current token (host_reference.hpp's block_forward, :269-554, op for
/// op): attn_norm -> Q/K/V (per-head norms, RoPE on Q and K, V = the raw K projection on a full layer)
/// -> attention (scale 1.0, causal, the SWA window over the in-memory cache) -> wo -> post_attention
/// residual -> the shared FFN -> post_ffw_norm_1 -> the MoE branch (router, top-8, the streamed expert
/// slabs, post_ffw_norm_2) -> post_ffw_norm + residual -> layer_output_scale.  x holds the running
/// hidden state [n_embd]; s.pos carries the token's absolute position; the cache slot is `pos`.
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

    // ---- the cache append (slot j <-> absolute position kv_start + j, kv_start = 0: slot pos <-> pos) ----
    const size_t kv_row = (size_t) nkv * hd * 4;
    CK(cudaMemcpyAsync(s.k_cache[(size_t) l] + (size_t) pos * nkv * hd, s.k, kv_row, cudaMemcpyDeviceToDevice));
    CK(cudaMemcpyAsync(s.v_cache[(size_t) l] + (size_t) pos * nkv * hd, s.v, kv_row, cudaMemcpyDeviceToDevice));

    // ---- attention: scale 1.0, causal, the SWA window over [0, pos]; one q row per head ----
    gemma4k::attn_fwd_f32(s.q, s.k_cache[(size_t) l], s.v_cache[(size_t) l], s.attn_buf, s.pos, nh, pos + 1, nh,
                          nkv, hd, L.is_swa ? (int) g.sliding_window : 0, 0, nullptr);

    // ---- wo -> post_attention_norm + residual ----
    matvec_dequant(s.attn_buf, L.attn_o, L.attn_o_type, s.wo, ne, nh * hd, nullptr);
    rms_add(s.x, s.wo, L.post_attention_norm, ne, eps, nullptr);   // s.x = attn_out from here on

    // ---- the shared (dense) FFN ----
    gemma4k::rms_norm_f32(s.x, s.h1, L.ffn_norm, 1, ne, eps, nullptr);
    gemma4k::dense_ffn_gelu(s.h1, L.ffn_gate, L.ffn_gate_type, L.ffn_up, L.ffn_up_type, L.ffn_down,
                            L.ffn_down_type, ne, (int) g.n_ff_dense, s.mlp, nullptr);

    // ---- the MoE branch (a non-MoE layer - no ffn_gate_inp - skips it whole, gemma4.cpp:291;
    // host_reference.hpp:453-538) ----
    if (L.router_inp) {
        gemma4k::rms_norm_f32(s.mlp, s.mlp, L.post_ffw_norm_1, 1, ne, eps, nullptr);   // :474-480
        gemma4k::rms_norm_f32(s.x, s.moe_in, L.pre_ffw_norm_2, 1, ne, eps, nullptr);   // :482-487
        // the router reads attn_out (gemma4.cpp:317): the kernel's prologue is the unweighted rms of
        // its input * 1/sqrt(n_embd) * ffn_gate_inp.scale (:317-320)
        gemma4k::router_gemma4(s.x, L.router_inp, L.router_scale, ne, (int) g.n_expert, (int) g.n_expert_used, eps,
                               s.ids, s.wts, nullptr);
        // the expert ids come to the host: the slab copies below address the file by expert id
        std::vector<int32_t> ids_h((size_t) g.n_expert_used);
        CK(cudaMemcpy(ids_h.data(), s.ids, (size_t) g.n_expert_used * sizeof(int32_t), cudaMemcpyDeviceToHost));
        // stream the selected experts' slabs into the id-offset scratch, then ONE top-8 launch: the
        // kernel zeroes out and accumulates (oe * down_scale) * weight per expert IN ORDER
        // (host_reference.hpp:517-527) - the oracle's own order, no extra rounding anywhere
        for (int64_t i = 0; i < g.n_expert_used; ++i) {
            const int64_t e = ids_h[(size_t) i];
            CK(cudaMemcpyAsync(s.gu_scratch + (size_t) e * L.gu_slab, L.gate_up_exps + (size_t) e * L.gu_slab,
                               (size_t) L.gu_slab, cudaMemcpyHostToDevice));
            CK(cudaMemcpyAsync(s.dn_scratch + (size_t) e * L.dn_slab, L.down_exps + (size_t) e * L.dn_slab,
                               (size_t) L.dn_slab, cudaMemcpyHostToDevice));
        }
        gemma4k::expert_ffn_gelu(s.moe_in, s.gu_scratch, L.gate_up_exps_type, s.dn_scratch, L.down_exps_type,
                                 L.down_exps_scale, s.ids, s.wts, ne, (int) g.n_ff_exp, (int) g.n_expert,
                                 (int) g.n_expert_used, s.moe_out, nullptr);
        // post_ffw_norm_2 on the expert sum, then mlp + moe (:531-537)
        gemma4k::rms_norm_f32(s.moe_out, s.moe_out, L.post_ffw_norm_2, 1, ne, eps, nullptr);
        vec_add(s.mlp, s.moe_out, ne, nullptr);
    }

    // ---- the layer tail: post_ffw_norm + residual + layer_output_scale ----
    tail(s.x, s.mlp, L.post_ffw_norm, L.layer_output_scale, ne, eps, nullptr);
}

}  // namespace

int strata::gemma4::run(int argc, char** argv) {
    std::string model, tokens, force, dump_full, dump_layers;
    int ctx = 32768, n_gen = 64;
    bool serve_mode = false;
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
        else if (a == "--n") n_gen = std::atoi(next().c_str());
        else if (a == "--force") force = next();
        else if (a == "--dump-full-logits") dump_full = next();
        else if (a == "--dump-layers") dump_layers = next();
        else if (a == "--serve") serve_mode = true;
        else if (a == "--vision") {}   // pictures: the encoder comes with it; accepted, unused until then
        else if (a == "--sfarbic") (void) next();   // the whole model in one file: accepted, unused until then
        else if (a == "--mtp" || a == "--spec") {
            (void) next();
            std::fprintf(stderr,
                         "strata-gemma4: MTP not supported yet — the Gemma 4 assistant is not implemented; use the main "
                         "model file\n");
            return 2;
        } else {
            std::fprintf(stderr,
                         "usage: strata-gemma4 --model GGUF [--max-context N]\n"
                         "       (--serve | --tokens IDS [--n N] [--force IDS] [--dump-full-logits F] "
                         "[--dump-layers F])\n");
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
    if (serve_mode) return serve(ctx);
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
    if (!sess.alloc(m, total_pos, fl != nullptr)) {
        std::fprintf(stderr, "strata-gemma4: session allocation failed\n");
        return 1;
    }
    const strata::gemma4::Gemma4Geometry& g = m.g;
    const float emb_scale = std::sqrt((float) g.n_embd);   // gemma4.cpp:164
    std::vector<int32_t> gen;
    std::vector<float> layer_row((size_t) g.n_layers * (size_t) g.n_embd);
    std::vector<float> logits_row((size_t) g.n_vocab);
    int32_t pos_host = 0, top1_host = 0;

    // one position: the embedding, then every block; the per-layer outputs land in dump_buf
    auto run_position = [&](int32_t tok, int pos) {
        embed_scale(sess.x, m.token_embd, m.token_embd_type, (int) tok, (int) g.n_embd, emb_scale, nullptr);
        pos_host = pos;
        CK(cudaMemcpy(sess.pos, &pos_host, sizeof(int32_t), cudaMemcpyHostToDevice));
        for (int64_t l = 0; l < g.n_layers; ++l) {
            block_forward(m, sess, l, pos);
            if (fl)
                CK(cudaMemcpyAsync(sess.dump_buf + (size_t) l * g.n_embd, sess.x, (size_t) g.n_embd * 4,
                                   cudaMemcpyDeviceToDevice));
        }
    };
    // the head: output_norm -> the tied-head matvec -> the softcap; the logits stay on the device
    auto head_logits = [&]() {
        gemma4k::rms_norm_f32(sess.x, sess.head_in, m.output_norm, 1, (int) g.n_embd, (float) g.rms_eps, nullptr);
        matvec_dequant(sess.head_in, m.token_embd, m.token_embd_type, sess.logits, (int) g.n_vocab,
                       (int) g.n_embd, nullptr);
        softcap(sess.logits, g.n_vocab, (float) g.final_logit_softcap, nullptr);
    };
    auto write_layers = [&]() {
        CK(cudaMemcpy(layer_row.data(), sess.dump_buf, layer_row.size() * 4, cudaMemcpyDeviceToHost));
        if (std::fwrite(layer_row.data(), 4, layer_row.size(), fl) != layer_row.size()) {
            std::fprintf(stderr, "strata-gemma4: short write on the layer dump\n");
            std::exit(1);
        }
    };

    const auto t0 = Clock::now();
    for (int64_t p = 0; p < P; ++p) {
        run_position(ids[(size_t) p], (int) p);
        if (fl) write_layers();
    }
    const double pp_ms = ms_since(t0);
    const auto t1 = Clock::now();
    for (int i = 0; i < n_gen; ++i) {
        head_logits();
        if (ff) {
            CK(cudaMemcpy(logits_row.data(), sess.logits, logits_row.size() * 4, cudaMemcpyDeviceToHost));
            if (std::fwrite(logits_row.data(), 4, logits_row.size(), ff) != logits_row.size()) {
                std::fprintf(stderr, "strata-gemma4: short write on the logits dump\n");
                std::exit(1);
            }
        }
        argmax(sess.logits, (int) g.n_vocab, sess.top1, nullptr);
        CK(cudaMemcpy(&top1_host, sess.top1, sizeof(int32_t), cudaMemcpyDeviceToHost));
        gen.push_back(top1_host);
        if (i + 1 == n_gen) break;
        const int32_t nx = i < (int) forced.size() ? forced[(size_t) i] : top1_host;
        run_position(nx, (int) (P + (int64_t) i));
        if (fl) write_layers();
    }
    const double gen_ms = ms_since(t1);
    if (ff) std::fclose(ff);
    if (fl) std::fclose(fl);
    std::printf("gen:");
    for (int32_t t : gen) std::printf(" %d", t);
    std::printf("\n");
    std::fprintf(stderr,
                 "strata-gemma4: prompt %zu tokens in %.1f ms (%.1f tok/s), %zu generated in %.1f ms (%.1f tok/s)\n",
                 (size_t) P, pp_ms, pp_ms > 0 ? (double) P / (pp_ms / 1000.0) : 0.0, gen.size(), gen_ms,
                 gen_ms > 0 ? (double) gen.size() / (gen_ms / 1000.0) : 0.0);
    return 0;
}