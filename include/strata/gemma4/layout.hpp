// include/strata/gemma4/layout.hpp - the Gemma 4 tensor layout tables: every tensor of a gemma4 file, by name
// and GGUF shape, checked against a model file's directory.  Self-contained like geometry.hpp: nothing from Qwen
// (core/geometry.hpp, family_layout.hpp).
//
// The table is complete for the family: check_gemma4_layout refuses any tensor the tables do not name (an
// unknown blk.N.* is a file this engine cannot read), requires every non-optional tensor, and checks each
// shape, type and payload against the geometry.  The per-layer classes differ in one tensor only: attn_v.weight
// exists on the SWA layers; on the full-attention layers V is the raw K projection (no attn_v in the file).
// output.weight is optional (the 26B-A4B file ties it to token_embd) and rope_freqs.weight is optional (the
// global proportional-RoPE factors of the full-attention layers).
//
// The engine loader (src/gemma4) calls check_gemma4_layout at load, then sets geo.has_rope_freqs from
// has_gemma4_rope_freqs (a property of the file's tensors, not of its metadata).
#pragma once

#include "strata/gemma4/geometry.hpp"

#include <cstdint>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace strata::gemma4 {

/// The type sets the tables allow, by role.  The 26B-A4B file is a mixed quantisation ("Q4_K_M" in its name):
/// attention / dense / expert gate+up Q4_K, token_embd Q6_K, ffn_down and ffn_down_exps a per-layer mix of Q8_0
/// and Q5_0, attn_v Q6_K or Q4_K, every norm and scale F32, the router weight F32.  Other gemma4 files may
/// differ further, so the tables validate type compatibility, not one fixed type.
namespace types {
inline constexpr const char* kNorms = "F32,BF16,F16";
inline constexpr const char* kRouter = "F32,BF16,F16,Q8_0";
inline constexpr const char* kProj = "Q4_K,Q5_K,Q6_K,Q8_0,Q5_0,F16,BF16,F32";
}  // namespace types

/// One tensor of the layout table.
struct Gemma4TensorSpec {
    const char* name;          ///< "blk.%d.attn_q.weight" for a layer's tensor (%d = the layer), the full name for a global one
    int rank;                  ///< 1, 2 or 3
    /// The shape rule: fills `dims` (rank entries) from the geometry.  `layer` is the layer index for a layer
    /// tensor, -1 for a global one.
    void (*dims)(const Gemma4Geometry&, int64_t layer, int64_t* dims);
    const char* allowed_types; ///< comma-separated ggml type names ("F32,BF16,F16"); empty = any type
    bool optional;             ///< a file may omit it (output.weight: the tied token_embd; rope_freqs.weight)
};

enum class Gemma4LayerClass { kSwa, kFull };

// The shape rules.  GGUF shapes are element counts, dim 0 contiguous, as tools/gguf_reader.py prints them.
inline void d_n_embd(const Gemma4Geometry& geo, int64_t, int64_t* d) { d[0] = geo.n_embd; }
inline void d_one(const Gemma4Geometry&, int64_t, int64_t* d) { d[0] = 1; }
inline void d_head_dim(const Gemma4Geometry& geo, int64_t l, int64_t* d) { d[0] = geo.head_dim[(size_t) l]; }
inline void d_q(const Gemma4Geometry& geo, int64_t l, int64_t* d) {
    d[0] = geo.n_embd;
    d[1] = geo.n_head * geo.head_dim[(size_t) l];
}
inline void d_kv(const Gemma4Geometry& geo, int64_t l, int64_t* d) {
    d[0] = geo.n_embd;
    d[1] = geo.n_head_kv[(size_t) l] * geo.head_dim[(size_t) l];
}
inline void d_attn_out(const Gemma4Geometry& geo, int64_t l, int64_t* d) {
    d[0] = geo.n_head * geo.head_dim[(size_t) l];
    d[1] = geo.n_embd;
}
inline void d_dense_gate_up(const Gemma4Geometry& geo, int64_t, int64_t* d) {
    d[0] = geo.n_embd;
    d[1] = geo.n_ff_dense;
}
inline void d_dense_down(const Gemma4Geometry& geo, int64_t, int64_t* d) {
    d[0] = geo.n_ff_dense;
    d[1] = geo.n_embd;
}
inline void d_router(const Gemma4Geometry& geo, int64_t, int64_t* d) {
    d[0] = geo.n_embd;
    d[1] = geo.n_expert;
}
/// The fused gate+up per expert: 2*n_ff_exp rows (the first half gate, the next half up), n_expert slabs.
inline void d_fused_gate_up(const Gemma4Geometry& geo, int64_t, int64_t* d) {
    d[0] = geo.n_embd;
    d[1] = 2 * geo.n_ff_exp;
    d[2] = geo.n_expert;
}
inline void d_down_exps(const Gemma4Geometry& geo, int64_t, int64_t* d) {
    d[0] = geo.n_ff_exp;
    d[1] = geo.n_embd;
    d[2] = geo.n_expert;
}
inline void d_expert(const Gemma4Geometry& geo, int64_t, int64_t* d) { d[0] = geo.n_expert; }
inline void d_embd_vocab(const Gemma4Geometry& geo, int64_t, int64_t* d) {
    d[0] = geo.n_embd;
    d[1] = geo.n_vocab;
}
/// The global proportional-RoPE factors, one tensor: [head_dim / 2] of the full-attention layers (0 when the
/// model has none, which skips the entry - a file without full layers carries no rope_freqs).
inline void d_rope_freqs(const Gemma4Geometry& geo, int64_t, int64_t* d) {
    d[0] = 0;
    for (size_t l = 0; l < geo.is_swa.size() && l < geo.head_dim.size(); ++l)
        if (!geo.is_swa[l]) {
            d[0] = geo.head_dim[l] / 2;
            break;
        }
}

/// The tensors of one layer class, in file order.  The classes differ in attn_v.weight alone: it exists on the
/// SWA layers; the full-attention layers' file has no attn_v (V is the raw K projection).
inline std::vector<Gemma4TensorSpec> gemma4_layer_specs(Gemma4LayerClass cls) {
    std::vector<Gemma4TensorSpec> t;
    auto add = [&](const char* name, int rank, void (*d)(const Gemma4Geometry&, int64_t, int64_t*),
                   const char* types, bool optional = false) {
        t.push_back({name, rank, d, types, optional});
    };
    add("blk.%d.attn_norm.weight", 1, d_n_embd, types::kNorms);
    add("blk.%d.attn_q.weight", 2, d_q, types::kProj);
    add("blk.%d.attn_k.weight", 2, d_kv, types::kProj);
    if (cls == Gemma4LayerClass::kSwa) add("blk.%d.attn_v.weight", 2, d_kv, types::kProj);
    add("blk.%d.attn_output.weight", 2, d_attn_out, types::kProj);
    // both norms exist on both classes in the real file (every layer has KV in the main model)
    add("blk.%d.attn_q_norm.weight", 1, d_head_dim, types::kNorms);
    add("blk.%d.attn_k_norm.weight", 1, d_head_dim, types::kNorms);
    add("blk.%d.post_attention_norm.weight", 1, d_n_embd, types::kNorms);
    add("blk.%d.ffn_norm.weight", 1, d_n_embd, types::kNorms);
    add("blk.%d.post_ffw_norm.weight", 1, d_n_embd, types::kNorms);
    add("blk.%d.pre_ffw_norm_2.weight", 1, d_n_embd, types::kNorms);
    add("blk.%d.post_ffw_norm_1.weight", 1, d_n_embd, types::kNorms);
    add("blk.%d.post_ffw_norm_2.weight", 1, d_n_embd, types::kNorms);
    // the shared/dense branch, every layer (the experts' "shared expert")
    add("blk.%d.ffn_gate.weight", 2, d_dense_gate_up, types::kProj);
    add("blk.%d.ffn_up.weight", 2, d_dense_gate_up, types::kProj);
    add("blk.%d.ffn_down.weight", 2, d_dense_down, types::kProj);
    // the MoE router and the experts
    add("blk.%d.ffn_gate_inp.weight", 2, d_router, types::kRouter);
    add("blk.%d.ffn_gate_inp.scale", 1, d_n_embd, types::kNorms);
    add("blk.%d.ffn_gate_up_exps.weight", 3, d_fused_gate_up, types::kProj);
    add("blk.%d.ffn_down_exps.weight", 3, d_down_exps, types::kProj);
    add("blk.%d.ffn_down_exps.scale", 1, d_expert, types::kNorms);
    add("blk.%d.layer_output_scale.weight", 1, d_one, types::kNorms);
    return t;
}

/// The tensors outside the layers.
inline std::vector<Gemma4TensorSpec> gemma4_global_specs() {
    return {
        {"token_embd.weight", 2, d_embd_vocab, types::kProj, false},
        {"output_norm.weight", 1, d_n_embd, types::kNorms, false},
        {"output.weight", 2, d_embd_vocab, types::kProj, true},   // absent: the tied token_embd
        {"rope_freqs.weight", 1, d_rope_freqs, types::kNorms, true},
    };
}

/// The full name of a layer tensor: the spec's name with %d filled by `layer` ("blk.%d.attn_q.weight" ->
/// "blk.5.attn_q.weight").
inline std::string gemma4_layer_tensor_name(const Gemma4TensorSpec& s, int64_t layer) {
    std::string n = s.name;
    const size_t at = n.find("%d");
    if (at != std::string::npos) n.replace(at, 2, std::to_string(layer));
    return n;
}

/// Whether `type` (a ggml type id) is one of the comma-separated names in `allowed`.
inline bool gemma4_type_allowed(const char* allowed, uint32_t type) {
    const std::string name = strata::ggml_type_name(type);
    const char* p = allowed;
    while (*p) {
        const char* comma = std::strchr(p, ',');
        const size_t n = comma ? (size_t) (comma - p) : std::strlen(p);
        if (name.size() == n && std::memcmp(name.data(), p, n) == 0) return true;
        if (!comma) break;
        p = comma + 1;
    }
    return false;
}

/// Whether the file carries the global proportional-RoPE factor tensor (the full-attention layers'
/// freq_factors).  The loader sets geo.has_rope_freqs from this: it is a property of the file's tensors,
/// not of its metadata.
inline bool has_gemma4_rope_freqs(const strata::GgufFile& g) { return g.find("rope_freqs.weight") != nullptr; }

/// "" or the first problem.  The tables are complete: every tensor of `g` must be named by them (an unknown
/// blk.N.* tensor is refused), every non-optional tensor must be present, and each shape, type and payload
/// must agree with `geo` and lie inside the file.  attn_v is present iff the layer is SWA: on a full layer it
/// is an unknown tensor, on an SWA layer it is required.
inline std::string check_gemma4_layout(const strata::GgufFile& g, const Gemma4Geometry& geo) {
    if (geo.n_embd <= 0 || geo.n_layers <= 0 || geo.n_head <= 0 || geo.n_vocab <= 0 || geo.n_expert <= 0 ||
        geo.n_ff_dense <= 0 || geo.n_ff_exp <= 0)
        return "the geometry is incomplete: n_embd / n_layers / n_head / n_vocab / n_expert / n_ff must be > 0";
    if ((int64_t) geo.n_head_kv.size() != geo.n_layers || (int64_t) geo.head_dim.size() != geo.n_layers ||
        (int64_t) geo.n_rot.size() != geo.n_layers || (int64_t) geo.is_swa.size() != geo.n_layers ||
        (int64_t) geo.rope_base.size() != geo.n_layers)
        return "the geometry's per-layer lists do not agree with n_layers";
    for (int64_t l = 0; l < geo.n_layers; ++l)
        if (geo.head_dim[(size_t) l] <= 0 || geo.n_head_kv[(size_t) l] <= 0)
            return "the geometry's per-layer head_dim / n_head_kv must be > 0 (layer " + std::to_string(l) + ")";

    struct Want {
        std::vector<int64_t> shape;
        Gemma4TensorSpec spec{};   // by value: the tables return their specs in temporaries
    };
    std::map<std::string, Want> want;
    auto add = [&](const Gemma4TensorSpec& s, int64_t layer) {
        std::vector<int64_t> d((size_t) s.rank);
        s.dims(geo, layer, d.data());
        for (int64_t x : d)
            if (x <= 0) return;   // a degenerate rule (no full-attention layer: no rope_freqs shape): not checked
        want.emplace(layer < 0 ? std::string(s.name) : gemma4_layer_tensor_name(s, layer),
                     Want{std::move(d), s});
    };
    for (const Gemma4TensorSpec& s : gemma4_global_specs()) add(s, -1);
    for (int64_t l = 0; l < geo.n_layers; ++l)
        for (const Gemma4TensorSpec& s :
             gemma4_layer_specs(geo.is_swa[(size_t) l] ? Gemma4LayerClass::kSwa : Gemma4LayerClass::kFull))
            add(s, l);

    std::set<std::string> seen;
    for (const strata::TensorInfo& t : g.tensors()) {
        const auto it = want.find(t.name);
        if (it == want.end()) return t.name + " is not in the gemma4 layout";
        const Gemma4TensorSpec& s = it->second.spec;
        if ((int) t.shape.size() != s.rank)
            return t.name + " has " + std::to_string(t.shape.size()) + " dimensions, the gemma4 layout wants " +
                   std::to_string(s.rank);
        bool same = true;
        for (int i = 0; i < s.rank; ++i)
            same = same && t.shape[(size_t) i] == (uint64_t) it->second.shape[(size_t) i];
        if (!same) {
            std::string got, w;
            for (uint64_t d : t.shape) got += (got.empty() ? "" : ", ") + std::to_string(d);
            for (int64_t d : it->second.shape) w += (w.empty() ? "" : ", ") + std::to_string(d);
            return t.name + " is [" + got + "], the gemma4 layout wants [" + w + "]";
        }
        if (s.allowed_types[0] && !gemma4_type_allowed(s.allowed_types, t.type))
            return t.name + " is " + t.type_name() + ", the gemma4 layout allows " + s.allowed_types;
        const uint64_t bytes = strata::tensor_payload_bytes(t);
        const uint64_t payload = g.file_size() - g.data_start();
        if (bytes == 0 || t.offset > payload || bytes > payload - t.offset)
            return t.name + " (" + t.type_name() + ") has no known size inside " + g.path();
        seen.insert(t.name);
    }
    for (const auto& [name, w] : want)
        if (!seen.count(name) && !w.spec.optional) return "missing " + name;
    return {};
}

}  // namespace strata::gemma4
