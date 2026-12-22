// include/strata/gemma4/geometry.hpp - the Gemma 4 26B-A4B geometry contract: the per-layer shapes the dedicated
// gemma4 engine (src/gemma4) is built around, read from a GGUF's metadata.  Self-contained on purpose: nothing
// from Qwen (core/geometry.hpp, family_layout.hpp) - Gemma 4 changes nearly every per-layer shape (head_dim 512
// on the full-attention layers / 256 on the SWA layers, KV heads 2 / 8, RoPE n_rot 512/256 with bases 1e6/1e4,
// fused gate+up experts, attn_v only on the SWA layers), so it gets its own struct rather than Qwen's scalar
// core::ModelGeometry.
//
//   * geometry_from_gguf_gemma4: fills Gemma4Geometry from the "gemma4.*" keys; "" or the first problem.
//     head_count_kv may be an array (one per block) or a scalar broadcast; sliding_window_pattern must be a
//     bool array of block_count; the *_swa keys default to their full counterparts when absent;
//     embedding_length_per_layer_input != 0 is refused (no PLE in v1).
//   * geometry_from_gguf_gemma4_assistant: the MTP draft's minimal contract (recognition only - the assistant
//     engine is out of scope): the fields the family's guards and the draft's shared-KV mapping need.
//
// has_rope_freqs is NOT metadata: the parser leaves it false; the loader sets it from the file's tensor
// directory (layout.hpp's has_gemma4_rope_freqs).
#pragma once

#include "strata/artifact/gguf_reader.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace strata::gemma4 {

struct Gemma4Geometry {
    int64_t n_embd = 0;            // 2816
    int64_t n_layers = 0;          // 30
    int64_t n_head = 0;            // 16
    std::vector<int64_t> n_head_kv;      // per layer (30)
    std::vector<int64_t> head_dim;       // per layer (512 full / 256 SWA)
    std::vector<int64_t> n_rot;          // per layer (512 full / 256 SWA)
    std::vector<bool>    is_swa;         // per layer (pattern False = full attention)
    std::vector<double>  rope_base;      // per layer (1e6 full / 1e4 SWA)
    int64_t sliding_window = 0;    // 1024 (scalar, all layers)
    double  rms_eps = 0;           // attention.layer_norm_rms_epsilon
    int64_t n_expert = 0;          // 128
    int64_t n_expert_used = 0;     // 8
    int64_t n_ff_dense = 0;        // 2112 (feed_forward_length, shared branch)
    int64_t n_ff_exp = 0;          // 704  (expert_feed_forward_length; fused gate_up = 2*n_ff_exp rows)
    double  final_logit_softcap = 0;     // 30.0; 0 = absent (support both)
    bool    has_rope_freqs = false;      // a global rope_freqs.weight tensor exists (the loader sets it)
    int64_t n_vocab = 0;           // from tokenizer.ggml.tokens count
    int64_t n_ctx = 0;             // context_length (262144)
};

// Minimal assistant contract (recognition only; the assistant engine is out of scope):
struct Gemma4AssistantGeometry {
    int64_t n_embd = 0;            // 1024
    int64_t n_embd_out = 0;        // 2816
    int64_t n_layers = 0;          // 4
    std::vector<int64_t> head_dim; std::vector<int64_t> n_head_kv;
    std::vector<bool> is_swa;      std::vector<double> rope_base;
    int64_t n_ff = 0;              // 8192
    int64_t shared_kv_layers = 0;  // 4
};

namespace detail {

/// Whether `v` holds an integer (the GGUF integer value types; not F32/F64/BOOL/STRING/ARRAY).
inline bool is_int(const strata::MetaValue& v) {
    switch (v.type) {
    case strata::MetaType::U8: case strata::MetaType::I8:
    case strata::MetaType::U16: case strata::MetaType::I16:
    case strata::MetaType::U32: case strata::MetaType::I32:
    case strata::MetaType::U64: case strata::MetaType::I64:
        return true;
    default:
        return false;
    }
}

/// The per-block sliding-window pattern: an array of `blocks` bools (True = SWA layer).  The real files carry a
/// bool array (GGUF element type 7); an integer array of 0/1 is accepted too.  Errors name the key.
inline std::string swa_pattern(const strata::GgufFile& g, const std::string& key, int64_t blocks,
                               std::vector<bool>& out) {
    const strata::MetaValue* v = g.get(key);
    if (!v) return "missing " + key;
    if (v->type != strata::MetaType::ARRAY)
        return key + " is not an array, one bool for each of the " + std::to_string(blocks) + " blocks";
    if (v->count != (uint64_t) blocks)
        return key + " has " + std::to_string(v->count) + " entries, one for each of the " + std::to_string(blocks) +
               " blocks";
    if (v->count > v->items.size())
        return key + " has " + std::to_string(v->count) + " entries; the reader keeps only the first " +
               std::to_string(v->items.size()) + " of an array";
    for (uint64_t i = 0; i < v->count; ++i) {
        const strata::MetaValue& e = v->items[i];
        const bool integer = is_int(e);
        if ((e.type != strata::MetaType::BOOL && !integer) || e.u > 1)
            return key + "[" + std::to_string(i) + "] is not a bool (0 or 1)";
        out.push_back(e.u != 0);
    }
    return {};
}

/// head_count_kv: one entry per block, or a single entry broadcast to every layer.  Errors name the key.
inline std::string kv_heads(const strata::GgufFile& g, const std::string& key, int64_t blocks, int64_t heads,
                            std::vector<int64_t>& out) {
    const strata::MetaValue* v = g.get(key);
    if (!v) return "missing " + key;
    auto bad_entry = [&](uint64_t i, int64_t h) {
        return key + "[" + std::to_string(i) + "] = " + std::to_string(h) + ": every entry must be > 0 and divide " +
               "attention.head_count = " + std::to_string(heads);
    };
    if (v->type == strata::MetaType::ARRAY) {
        if (v->count != (uint64_t) blocks && v->count != 1)
            return key + " has " + std::to_string(v->count) + " entries, one for each of the " +
                   std::to_string(blocks) + " blocks (or one entry for every layer)";
        if (v->count > v->items.size())
            return key + " has " + std::to_string(v->count) + " entries; the reader keeps only the first " +
                   std::to_string(v->items.size()) + " of an array";
        for (uint64_t i = 0; i < v->count; ++i) {
            if (!is_int(v->items[i])) return key + "[" + std::to_string(i) + "] is not an integer";
            const int64_t h = (int64_t) v->items[i].u;
            if (h <= 0 || (heads > 0 && heads % h != 0)) return bad_entry(i, h);
            out.push_back(h);
        }
        if (v->count == 1) {   // one entry broadcast to every layer
            const int64_t h = out.front();
            out.assign((size_t) blocks, h);
        }
        return {};
    }
    if (!is_int(*v)) return key + " is not an integer (one per block, or one for every layer)";
    const int64_t h = (int64_t) v->u;
    if (h <= 0 || (heads > 0 && heads % h != 0)) return bad_entry(0, h);
    out.assign((size_t) blocks, h);
    return {};
}

}  // namespace detail

/// "" or the first problem.  head_count_kv may be an array (one per block) or a scalar broadcast;
/// sliding_window_pattern must be a bool array of block_count; *_swa keys default to their full
/// counterparts when absent; embedding_length_per_layer_input != 0 is refused (no PLE in v1).
inline std::string geometry_from_gguf_gemma4(const strata::GgufFile& g, Gemma4Geometry& out) {
    out = Gemma4Geometry{};
    const std::string p = "gemma4.";
    std::string e;
    auto need_int = [&](const char* key, int64_t& dst) {
        const std::string k = p + key;
        const strata::MetaValue* v = g.get(k);
        if (!v) return "missing " + k;
        if (!detail::is_int(*v)) return k + " is not an integer";
        dst = (int64_t) v->u;
        return std::string();
    };
    auto need_num = [&](const char* key, double& dst) {
        const std::string k = p + key;
        const strata::MetaValue* v = g.get(k);
        if (!v) return "missing " + k;
        if (!v->is_num() || v->type == strata::MetaType::BOOL) return k + " is not a number";
        dst = v->num();
        return std::string();
    };

    int64_t block_count = 0, embd = 0, heads = 0, ctx = 0, kl = 0, vl = 0, kls = 0, vls = 0, sw = 0, rope_dim = 0,
            rope_dim_swa = 0, n_expert = 0, n_used = 0, n_ff_e = 0, n_ff_d = 0;
    double freq_base = 0, freq_base_swa = 0, eps = 0, softcap = 0;

    if (!(e = need_int("block_count", block_count)).empty()) return e;
    if (!(e = need_int("embedding_length", embd)).empty()) return e;
    if (!(e = need_int("context_length", ctx)).empty()) return e;
    if (!(e = need_int("attention.head_count", heads)).empty()) return e;
    if (!(e = need_int("attention.key_length", kl)).empty()) return e;
    if (!(e = need_int("attention.value_length", vl)).empty()) return e;
    if (!(e = need_int("attention.sliding_window", sw)).empty()) return e;
    if (!(e = need_int("rope.dimension_count", rope_dim)).empty()) return e;
    if (!(e = need_int("expert_count", n_expert)).empty()) return e;
    if (!(e = need_int("expert_used_count", n_used)).empty()) return e;
    if (!(e = need_int("expert_feed_forward_length", n_ff_e)).empty()) return e;
    if (!(e = need_int("feed_forward_length", n_ff_d)).empty()) return e;
    if (!(e = need_num("rope.freq_base", freq_base)).empty()) return e;
    if (!(e = need_num("attention.layer_norm_rms_epsilon", eps)).empty()) return e;

    // the *_swa keys default to their full-attention counterparts when a file omits them
    if (g.get(p + "attention.key_length_swa")) {
        if (!(e = need_int("attention.key_length_swa", kls)).empty()) return e;
    } else kls = kl;
    if (g.get(p + "attention.value_length_swa")) {
        if (!(e = need_int("attention.value_length_swa", vls)).empty()) return e;
    } else vls = vl;
    if (g.get(p + "rope.dimension_count_swa")) {
        if (!(e = need_int("rope.dimension_count_swa", rope_dim_swa)).empty()) return e;
    } else rope_dim_swa = rope_dim;
    if (g.get(p + "rope.freq_base_swa")) {
        if (!(e = need_num("rope.freq_base_swa", freq_base_swa)).empty()) return e;
    } else freq_base_swa = freq_base;

    std::vector<int64_t> kv;
    if (!(e = detail::kv_heads(g, p + "attention.head_count_kv", block_count, heads, kv)).empty()) return e;
    std::vector<bool> pat;
    if (!(e = detail::swa_pattern(g, p + "attention.sliding_window_pattern", block_count, pat)).empty()) return e;

    // PLE (per-layer inputs) is out of scope for gemma4 v1: the key is absent or 0
    if (const strata::MetaValue* ple = g.get(p + "embedding_length_per_layer_input")) {
        if (!detail::is_int(*ple)) return p + "embedding_length_per_layer_input is not an integer";
        if (ple->u != 0)
            return p + "embedding_length_per_layer_input = " + std::to_string(ple->u) +
                   ": PLE (per-layer inputs) is not supported";
    }
    // the logit softcap is optional: absent (or 0) means no softcap
    if (const strata::MetaValue* sc = g.get(p + "final_logit_softcapping")) {
        if (!sc->is_num() || sc->type == strata::MetaType::BOOL) return p + "final_logit_softcapping is not a number";
        softcap = sc->num();
        if (softcap < 0) return p + "final_logit_softcapping = " + std::to_string(softcap) + ": it cannot be negative";
    }

    if (block_count <= 0) return p + "block_count = " + std::to_string(block_count) + ": the model has no layers";
    if (embd <= 0) return p + "embedding_length = " + std::to_string(embd) + ": the hidden state cannot be empty";
    if (heads <= 0) return p + "attention.head_count = " + std::to_string(heads) + ": the model has no heads";
    if (ctx <= 0) return p + "context_length = " + std::to_string(ctx) + ": the context cannot be empty";
    if (kl <= 0) return p + "attention.key_length = " + std::to_string(kl) + ": the head width cannot be empty";
    if (kls <= 0) return p + "attention.key_length_swa = " + std::to_string(kls) + ": the SWA head width cannot be empty";
    if (kl != vl)
        return p + "attention.key_length = " + std::to_string(kl) + " and " + p +
               "attention.value_length = " + std::to_string(vl) + ": the attention heads are one width for keys and values";
    if (kls != vls)
        return p + "attention.key_length_swa = " + std::to_string(kls) + " and " + p +
               "attention.value_length_swa = " + std::to_string(vls) +
               ": the SWA attention heads are one width for keys and values";
    if (rope_dim <= 0 || rope_dim_swa <= 0)
        return p + "rope.dimension_count = " + std::to_string(rope_dim) + " / " + p + "rope.dimension_count_swa = " +
               std::to_string(rope_dim_swa) + ": the RoPE widths must be positive";
    if (freq_base <= 0 || freq_base_swa <= 0)
        return p + "rope.freq_base = " + std::to_string(freq_base) + " / " + p + "rope.freq_base_swa = " +
               std::to_string(freq_base_swa) + ": the RoPE bases must be positive";
    if (eps <= 0) return p + "attention.layer_norm_rms_epsilon = " + std::to_string(eps) + ": the epsilon must be positive";
    if (n_expert <= 0) return p + "expert_count = " + std::to_string(n_expert) + ": the model has no experts";
    if (n_used <= 0 || n_used > n_expert)
        return p + "expert_used_count = " + std::to_string(n_used) + ", " + p + "expert_count = " +
               std::to_string(n_expert) + ": the router takes at most expert_count of the experts";
    if (n_ff_d <= 0) return p + "feed_forward_length = " + std::to_string(n_ff_d) + ": the shared FFN cannot be empty";
    if (n_ff_e <= 0) return p + "expert_feed_forward_length = " + std::to_string(n_ff_e) + ": the experts cannot be empty";

    out.n_embd = embd;
    out.n_layers = block_count;
    out.n_head = heads;
    out.n_head_kv = std::move(kv);
    out.is_swa = std::move(pat);
    out.head_dim.resize((size_t) block_count);
    out.n_rot.resize((size_t) block_count);
    out.rope_base.resize((size_t) block_count);
    for (int64_t l = 0; l < block_count; ++l) {
        const bool swa = out.is_swa[(size_t) l];
        out.head_dim[(size_t) l] = swa ? kls : kl;
        out.n_rot[(size_t) l] = swa ? rope_dim_swa : rope_dim;
        out.rope_base[(size_t) l] = swa ? freq_base_swa : freq_base;
    }
    out.sliding_window = sw;
    out.rms_eps = eps;
    out.n_expert = n_expert;
    out.n_expert_used = n_used;
    out.n_ff_dense = n_ff_d;
    out.n_ff_exp = n_ff_e;
    out.final_logit_softcap = softcap;
    out.has_rope_freqs = false;   // the loader sets it from the file's tensor directory (layout.hpp)
    if (const strata::MetaValue* tok = g.get("tokenizer.ggml.tokens"))
        if (tok->type == strata::MetaType::ARRAY) out.n_vocab = (int64_t) tok->count;
    out.n_ctx = ctx;
    return {};
}

/// The MTP draft's contract, recognition only: the fields the family's guards and the draft's shared-KV mapping
/// need.  "" or the first problem.  head_count_kv may be an array (one per block) or a scalar broadcast;
/// sliding_window_pattern must be a bool array of block_count; value_length(_swa) default to
/// key_length(_swa) and must match them when present.
inline std::string geometry_from_gguf_gemma4_assistant(const strata::GgufFile& g, Gemma4AssistantGeometry& out) {
    out = Gemma4AssistantGeometry{};
    const std::string p = "gemma4-assistant.";
    std::string e;
    auto need_int = [&](const char* key, int64_t& dst) {
        const std::string k = p + key;
        const strata::MetaValue* v = g.get(k);
        if (!v) return "missing " + k;
        if (!detail::is_int(*v)) return k + " is not an integer";
        dst = (int64_t) v->u;
        return std::string();
    };
    auto need_num = [&](const char* key, double& dst) {
        const std::string k = p + key;
        const strata::MetaValue* v = g.get(k);
        if (!v) return "missing " + k;
        if (!v->is_num() || v->type == strata::MetaType::BOOL) return k + " is not a number";
        dst = v->num();
        return std::string();
    };

    int64_t block_count = 0, embd = 0, embd_out = 0, n_ff = 0, heads = 0, kl = 0, kls = 0, shared = 0;
    int64_t vl = -1, vls = -1;   // -1: the key is absent and defaults to the key length
    double freq_base = 0, freq_base_swa = 0;

    if (!(e = need_int("block_count", block_count)).empty()) return e;
    if (!(e = need_int("embedding_length", embd)).empty()) return e;
    if (!(e = need_int("embedding_length_out", embd_out)).empty()) return e;
    if (!(e = need_int("feed_forward_length", n_ff)).empty()) return e;
    if (!(e = need_int("attention.head_count", heads)).empty()) return e;
    if (!(e = need_int("attention.key_length", kl)).empty()) return e;
    if (!(e = need_int("attention.key_length_swa", kls)).empty()) return e;
    if (!(e = need_num("rope.freq_base", freq_base)).empty()) return e;
    if (!(e = need_num("rope.freq_base_swa", freq_base_swa)).empty()) return e;
    if (g.get(p + "attention.value_length")) {
        if (!(e = need_int("attention.value_length", vl)).empty()) return e;
    }
    if (g.get(p + "attention.value_length_swa")) {
        if (!(e = need_int("attention.value_length_swa", vls)).empty()) return e;
    }
    if (g.get(p + "attention.shared_kv_layers")) {
        if (!(e = need_int("attention.shared_kv_layers", shared)).empty()) return e;
    }

    std::vector<int64_t> kv;
    if (!(e = detail::kv_heads(g, p + "attention.head_count_kv", block_count, heads, kv)).empty()) return e;
    std::vector<bool> pat;
    if (!(e = detail::swa_pattern(g, p + "attention.sliding_window_pattern", block_count, pat)).empty()) return e;

    if (block_count <= 0) return p + "block_count = " + std::to_string(block_count) + ": the draft has no layers";
    if (embd <= 0) return p + "embedding_length = " + std::to_string(embd) + ": the hidden state cannot be empty";
    if (embd_out <= 0)
        return p + "embedding_length_out = " + std::to_string(embd_out) + ": the output width cannot be empty";
    if (n_ff <= 0) return p + "feed_forward_length = " + std::to_string(n_ff) + ": the FFN cannot be empty";
    if (kl <= 0) return p + "attention.key_length = " + std::to_string(kl) + ": the head width cannot be empty";
    if (kls <= 0) return p + "attention.key_length_swa = " + std::to_string(kls) + ": the SWA head width cannot be empty";
    if (vl >= 0 && vl != kl)
        return p + "attention.key_length = " + std::to_string(kl) + " and " + p + "attention.value_length = " +
               std::to_string(vl) + ": the attention heads are one width for keys and values";
    if (vls >= 0 && vls != kls)
        return p + "attention.key_length_swa = " + std::to_string(kls) + " and " + p +
               "attention.value_length_swa = " + std::to_string(vls) +
               ": the SWA attention heads are one width for keys and values";
    if (freq_base <= 0 || freq_base_swa <= 0)
        return p + "rope.freq_base = " + std::to_string(freq_base) + " / " + p + "rope.freq_base_swa = " +
               std::to_string(freq_base_swa) + ": the RoPE bases must be positive";
    if (shared < 0 || shared > block_count)
        return p + "attention.shared_kv_layers = " + std::to_string(shared) + ": the draft cannot share more layers "
               "than it has (" + std::to_string(block_count) + ")";

    out.n_embd = embd;
    out.n_embd_out = embd_out;
    out.n_layers = block_count;
    out.n_head_kv = std::move(kv);
    out.is_swa = std::move(pat);
    out.head_dim.resize((size_t) block_count);
    out.rope_base.resize((size_t) block_count);
    for (int64_t l = 0; l < block_count; ++l) {
        const bool swa = out.is_swa[(size_t) l];
        out.head_dim[(size_t) l] = swa ? kls : kl;
        out.rope_base[(size_t) l] = swa ? freq_base_swa : freq_base;
    }
    out.n_ff = n_ff;
    out.shared_kv_layers = shared;
    return {};
}

}  // namespace strata::gemma4
