// tests/gemma4/geometry_test.cpp - the Gemma 4 geometry contract and the tensor layout tables on synthetic
// GGUFs, and once against the real file when STRATA_GEMMA4_GGUF points at one: no model load, no GPU.
//
//   * geometry_from_gguf_gemma4 reads the real 26B-A4B header's values (30 blocks, layers 5/11/17/23/29 the
//     full-attention ones with 2 KV heads and head_dim 512, the rest 8 and 256; rope bases 1e6/1e4; softcap 30);
//   * a scalar head_count_kv broadcasts; a wrong pattern / kv array length, PLE and key != value length are
//     refused by key;
//   * check_gemma4_layout passes a complete tiny file (tied head, no rope_freqs), refuses a missing attn_v on an
//     SWA layer, an attn_v on a full layer, missing fused experts, an unknown blk.N.* tensor, a wrong shape/rank
//     and a wrong type;
//   * the assistant header reads as 4 layers / 1024 / 2816;
//   * the real file (STRATA_GEMMA4_GGUF) passes the guard, the geometry and the layout, with the per-layer
//     shapes the real header carries - skipped with the env var's name when it is unset or the file is absent.
#include "gguf_fixture.hpp"

#include "strata/gemma4/geometry.hpp"
#include "strata/gemma4/layout.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

namespace gemma4 = strata::gemma4;   // the family's contract, read from its metadata and tensors

namespace fs = std::filesystem;

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-96s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

struct TempDir {
    fs::path path;
    TempDir() {
        path = fs::temp_directory_path() /
               ("strata-gemma4-geometry-test-" +
                std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

using fixture::Kv;
using fixture::Tensor;
const uint32_t F32 = 0;

/// The real main file's metadata (gemma4, 30 blocks): the values its header carries, layers 5, 11, 17, 23 and
/// 29 the full-attention ones with 2 KV heads, the rest 8; bool sliding_window_pattern; no PLE; softcap 30.
std::vector<Kv> gemma4_main_metadata(uint64_t vocab) {
    std::vector<uint64_t> kv_heads;
    std::vector<uint8_t> swa;
    for (uint64_t l = 0; l < 30; ++l) {
        const bool full = l % 6 == 5;
        kv_heads.push_back(full ? 2 : 8);
        swa.push_back(full ? 0 : 1);
    }
    std::vector<std::string> tokens;
    for (uint64_t i = 0; i < vocab; ++i) tokens.push_back("t" + std::to_string(i));
    return {fixture::str("general.architecture", "gemma4"),
            fixture::u32("gemma4.block_count", 30),
            fixture::u32("gemma4.embedding_length", 2816),
            fixture::u32("gemma4.context_length", 262144),
            fixture::u32("gemma4.attention.head_count", 16),
            fixture::u32s("gemma4.attention.head_count_kv", kv_heads),
            fixture::u32("gemma4.attention.key_length", 512),
            fixture::u32("gemma4.attention.value_length", 512),
            fixture::u32("gemma4.attention.key_length_swa", 256),
            fixture::u32("gemma4.attention.value_length_swa", 256),
            fixture::u32("gemma4.attention.sliding_window", 1024),
            fixture::bools("gemma4.attention.sliding_window_pattern", swa),
            fixture::f32("gemma4.attention.layer_norm_rms_epsilon", 1e-6f),
            fixture::u32("gemma4.rope.dimension_count", 512),
            fixture::u32("gemma4.rope.dimension_count_swa", 256),
            fixture::f32("gemma4.rope.freq_base", 1000000.0f),
            fixture::f32("gemma4.rope.freq_base_swa", 10000.0f),
            fixture::u32("gemma4.expert_count", 128),
            fixture::u32("gemma4.expert_used_count", 8),
            fixture::u32("gemma4.expert_feed_forward_length", 704),
            fixture::u32("gemma4.feed_forward_length", 2112),
            fixture::f32("gemma4.final_logit_softcapping", 30.0f),
            fixture::u32("gemma4.embedding_length_per_layer_input", 0),
            fixture::str_array("tokenizer.ggml.tokens", tokens)};
}

/// The MTP assistant file's metadata (mtp-gemma-4-26B-A4B-it.gguf): 4 blocks, hidden 1024, out 2816, the
/// last layer full-attention, shared KV over the target's last layers.
std::vector<Kv> gemma4_assistant_metadata() {
    return {fixture::str("general.architecture", "gemma4-assistant"),
            fixture::u32("gemma4-assistant.block_count", 4),
            fixture::u32("gemma4-assistant.embedding_length", 1024),
            fixture::u32("gemma4-assistant.embedding_length_out", 2816),
            fixture::u32("gemma4-assistant.feed_forward_length", 8192),
            fixture::u32("gemma4-assistant.attention.head_count", 16),
            fixture::u32s("gemma4-assistant.attention.head_count_kv", {8, 8, 8, 2}),
            fixture::u32("gemma4-assistant.attention.key_length", 512),
            fixture::u32("gemma4-assistant.attention.value_length", 512),
            fixture::u32("gemma4-assistant.attention.key_length_swa", 256),
            fixture::u32("gemma4-assistant.attention.value_length_swa", 256),
            fixture::u32("gemma4-assistant.attention.sliding_window", 1024),
            fixture::bools("gemma4-assistant.attention.sliding_window_pattern", {1, 1, 1, 0}),
            fixture::u32("gemma4-assistant.attention.shared_kv_layers", 4),
            fixture::f32("gemma4-assistant.attention.layer_norm_rms_epsilon", 1e-6f),
            fixture::u32("gemma4-assistant.rope.dimension_count", 512),
            fixture::u32("gemma4-assistant.rope.dimension_count_swa", 256),
            fixture::f32("gemma4-assistant.rope.freq_base", 1000000.0f),
            fixture::f32("gemma4-assistant.rope.freq_base_swa", 10000.0f)};
}

// A tiny gemma4 geometry for the layout tables: small dims so every tensor is a few KB.  Layer 2 is the
// full-attention one (head_dim 16), the rest SWA (head_dim 8).
const int64_t kTinyNEmbd = 64, kTinyLayers = 4, kTinyHeads = 4, kTinyFullHd = 16, kTinySwaHd = 8;

gemma4::Gemma4Geometry tiny_geometry() {
    gemma4::Gemma4Geometry g;
    g.n_embd = kTinyNEmbd;
    g.n_layers = kTinyLayers;
    g.n_head = kTinyHeads;
    g.n_head_kv = {2, 2, 1, 2};
    g.head_dim = {kTinySwaHd, kTinySwaHd, kTinyFullHd, kTinySwaHd};
    g.n_rot = g.head_dim;
    g.is_swa = {true, true, false, true};
    g.rope_base = {1e4, 1e4, 1e6, 1e4};
    g.sliding_window = 1024;
    g.rms_eps = 1e-6;
    g.n_expert = 4;
    g.n_expert_used = 2;
    g.n_ff_dense = 16;
    g.n_ff_exp = 8;
    g.final_logit_softcap = 30;
    g.n_vocab = 16;
    g.n_ctx = 4096;
    return g;
}

/// The metadata of a tiny gemma4 file built from `geo` (the file and the geometry agree).
std::vector<Kv> tiny_metadata(const gemma4::Gemma4Geometry& geo) {
    std::vector<uint64_t> kv(geo.n_head_kv.begin(), geo.n_head_kv.end());
    std::vector<uint8_t> pat;
    for (bool b : geo.is_swa) pat.push_back(b ? 1 : 0);
    std::vector<std::string> tokens;
    for (int64_t i = 0; i < geo.n_vocab; ++i) tokens.push_back("t" + std::to_string(i));
    return {fixture::str("general.architecture", "gemma4"),
            fixture::u32("gemma4.block_count", (uint64_t) geo.n_layers),
            fixture::u32("gemma4.embedding_length", (uint64_t) geo.n_embd),
            fixture::u32("gemma4.context_length", (uint64_t) geo.n_ctx),
            fixture::u32("gemma4.attention.head_count", (uint64_t) geo.n_head),
            fixture::u32s("gemma4.attention.head_count_kv", kv),
            fixture::u32("gemma4.attention.key_length", kTinyFullHd),
            fixture::u32("gemma4.attention.value_length", kTinyFullHd),
            fixture::u32("gemma4.attention.key_length_swa", kTinySwaHd),
            fixture::u32("gemma4.attention.value_length_swa", kTinySwaHd),
            fixture::u32("gemma4.attention.sliding_window", 1024),
            fixture::bools("gemma4.attention.sliding_window_pattern", pat),
            fixture::f32("gemma4.attention.layer_norm_rms_epsilon", 1e-6f),
            fixture::u32("gemma4.rope.dimension_count", kTinyFullHd),
            fixture::u32("gemma4.rope.dimension_count_swa", kTinySwaHd),
            fixture::f32("gemma4.rope.freq_base", 1000000.0f),
            fixture::f32("gemma4.rope.freq_base_swa", 10000.0f),
            fixture::u32("gemma4.expert_count", (uint64_t) geo.n_expert),
            fixture::u32("gemma4.expert_used_count", (uint64_t) geo.n_expert_used),
            fixture::u32("gemma4.expert_feed_forward_length", (uint64_t) geo.n_ff_exp),
            fixture::u32("gemma4.feed_forward_length", (uint64_t) geo.n_ff_dense),
            fixture::f32("gemma4.final_logit_softcapping", 30.0f),
            fixture::u32("gemma4.embedding_length_per_layer_input", 0),
            fixture::str_array("tokenizer.ggml.tokens", tokens)};
}

/// The tensors the layout tables name for `geo`, as F32 fixtures (the optional ones left out: the tied head,
/// no rope_freqs).
std::vector<Tensor> tensors_of(const gemma4::Gemma4Geometry& geo) {
    std::vector<Tensor> ts;
    uint8_t seed = 1;
    auto add = [&](const std::string& name, std::vector<int64_t> shape) {
        std::vector<uint64_t> s(shape.begin(), shape.end());
        ts.push_back({name, s, F32, seed++});
    };
    for (const auto& s : gemma4::gemma4_global_specs()) {
        if (s.optional) continue;
        std::vector<int64_t> d((size_t) s.rank);
        s.dims(geo, -1, d.data());
        add(s.name, d);
    }
    for (int64_t l = 0; l < geo.n_layers; ++l)
        for (const auto& s :
             gemma4::gemma4_layer_specs(geo.is_swa[(size_t) l] ? gemma4::Gemma4LayerClass::kSwa
                                                               : gemma4::Gemma4LayerClass::kFull)) {
            std::vector<int64_t> d((size_t) s.rank);
            s.dims(geo, l, d.data());
            add(gemma4::gemma4_layer_tensor_name(s, l), d);
        }
    return ts;
}

void drop(std::vector<Tensor>& ts, const std::string& name) {
    for (auto it = ts.begin(); it != ts.end(); ++it)
        if (it->name == name) {
            ts.erase(it);
            return;
        }
}

/// Writes `geo`'s file with tensor list `ts`, reads the geometry back from it and runs the layout check.
std::string layout_error(const fs::path& dir, const gemma4::Gemma4Geometry& geo, std::vector<Tensor> ts) {
    const fs::path model = dir / "gemma4-tiny.gguf";
    fixture::write(model, tiny_metadata(geo), ts);
    const strata::GgufFile g(model.string());
    gemma4::Gemma4Geometry parsed;
    if (const std::string e = gemma4::geometry_from_gguf_gemma4(g, parsed); !e.empty()) return "geometry: " + e;
    return gemma4::check_gemma4_layout(g, parsed);
}
}  // namespace

int main() {
    std::printf("gemma4_geometry_test\n");
    TempDir d;
    {
        // the geometry of the real main file's header, read from metadata only
        const fs::path p = d.path / "gemma4-meta.gguf";
        fixture::write(p, gemma4_main_metadata(262144), {});
        const strata::GgufFile g(p.string());
        gemma4::Gemma4Geometry geo;
        const std::string e = gemma4::geometry_from_gguf_gemma4(g, geo);
        check(e.empty(), "the real header's values give a geometry" + (e.empty() ? std::string() : ": " + e));
        check(geo.n_embd == 2816 && geo.n_layers == 30 && geo.n_head == 16 && geo.n_ctx == 262144 &&
                  geo.n_vocab == 262144,
              "hidden 2816, 30 layers, 16 heads, context 262144, vocab 262144");
        check(geo.head_dim[0] == 256 && geo.head_dim[5] == 512 && geo.n_rot[0] == 256 && geo.n_rot[5] == 512,
              "head_dim / n_rot 256 on layer 0 (SWA), 512 on layer 5 (full)");
        check(geo.n_head_kv[0] == 8 && geo.n_head_kv[5] == 2 && geo.is_swa[0] && !geo.is_swa[5] &&
                  !geo.is_swa[11] && !geo.is_swa[17] && !geo.is_swa[23] && !geo.is_swa[29],
              "KV heads 8 / 2; layers 5, 11, 17, 23, 29 the full-attention ones");
        int64_t full = 0;
        for (bool b : geo.is_swa) full += b ? 0 : 1;
        check(full == 5, "5 full-attention layers of 30");
        check(geo.rope_base[0] == 1e4 && geo.rope_base[5] == 1e6, "rope bases 1e4 (SWA) / 1e6 (full)");
        check(geo.sliding_window == 1024 && geo.rms_eps > 0 && geo.rms_eps < 1e-5,
              "sliding window 1024, rms epsilon ~1e-6");
        check(geo.n_expert == 128 && geo.n_expert_used == 8 && geo.n_ff_dense == 2112 && geo.n_ff_exp == 704,
              "128 experts top-8, dense FF 2112, expert FF 704");
        check(geo.final_logit_softcap == 30.0 && !geo.has_rope_freqs,
              "softcap 30; has_rope_freqs stays false (the parser does not read tensors)");

        // a scalar head_count_kv broadcasts to every layer
        std::vector<Kv> kv = gemma4_main_metadata(64);
        for (auto it = kv.begin(); it != kv.end(); ++it)
            if (it->key == "gemma4.attention.head_count_kv") {
                *it = fixture::u32("gemma4.attention.head_count_kv", 8);
                break;
            }
        const fs::path sc = d.path / "gemma4-scalar-kv.gguf";
        fixture::write(sc, kv, {});
        const strata::GgufFile sg(sc.string());
        gemma4::Gemma4Geometry sgeo;
        const std::string se = gemma4::geometry_from_gguf_gemma4(sg, sgeo);
        bool all8 = se.empty();
        for (int64_t h : sgeo.n_head_kv) all8 = all8 && h == 8;
        check(se.empty() && all8, "a scalar head_count_kv broadcasts to every layer" +
                                      (se.empty() ? std::string() : ": " + se));

        // the refusals, each naming the key
        auto refuses = [&](const std::vector<Kv>& m, const std::string& want) {
            const fs::path bp = d.path / "gemma4-bad.gguf";
            fixture::write(bp, m, {});
            const strata::GgufFile bg(bp.string());
            gemma4::Gemma4Geometry bgeo;
            const std::string be = gemma4::geometry_from_gguf_gemma4(bg, bgeo);
            check(!be.empty() && be.find(want) != std::string::npos,
                  "refused, naming " + want + (be.empty() ? std::string() : " (got: " + be + ")"));
        };
        {
            std::vector<Kv> m = gemma4_main_metadata(64);
            for (auto& e : m)
                if (e.key == "gemma4.attention.sliding_window_pattern") e.barr = {1, 1, 1, 1};
            refuses(m, "gemma4.attention.sliding_window_pattern");
        }
        {
            std::vector<Kv> m = gemma4_main_metadata(64);
            for (auto& e : m)
                if (e.key == "gemma4.attention.head_count_kv") e.arr = {8, 8, 8, 2};
            refuses(m, "gemma4.attention.head_count_kv");
        }
        {
            std::vector<Kv> m = gemma4_main_metadata(64);
            for (auto& e : m)
                if (e.key == "gemma4.embedding_length_per_layer_input") e.u = 42;
            refuses(m, "PLE (per-layer inputs) is not supported");
        }
        {
            std::vector<Kv> m = gemma4_main_metadata(64);
            for (auto& e : m)
                if (e.key == "gemma4.attention.value_length") e.u = 256;   // the key head is 512
            refuses(m, "gemma4.attention.key_length = 512");
        }
        {
            std::vector<Kv> m = gemma4_main_metadata(64);
            for (auto it = m.begin(); it != m.end(); ++it)
                if (it->key == "gemma4.block_count") {
                    m.erase(it);
                    break;
                }
            refuses(m, "missing gemma4.block_count");
        }
    }
    {
        // the layout tables on a tiny file: valid, then each refusal
        const gemma4::Gemma4Geometry geo = tiny_geometry();
        check(layout_error(d.path, geo, tensors_of(geo)).empty(),
              "a complete tiny gemma4 file passes its layout (tied head, no rope_freqs)");
        std::vector<Tensor> both = tensors_of(geo);
        both.push_back({"output.weight", {kTinyNEmbd, 16}, F32, 90});
        both.push_back({"rope_freqs.weight", {kTinyFullHd / 2}, F32, 91});
        check(layout_error(d.path, geo, both).empty(),
              "and with the optional output.weight and rope_freqs.weight present");
        std::string e = layout_error(d.path, geo, [&] {
            std::vector<Tensor> ts = tensors_of(geo);
            drop(ts, "blk.0.attn_v.weight");
            return ts;
        }());
        check(e == "missing blk.0.attn_v.weight", "attn_v missing on an SWA layer is refused (" + e + ")");
        e = layout_error(d.path, geo, [&] {
            std::vector<Tensor> ts = tensors_of(geo);
            ts.push_back({"blk.2.attn_v.weight", {kTinyNEmbd, 16}, F32, 92});   // layer 2 is full
            return ts;
        }());
        check(e.find("blk.2.attn_v.weight") != std::string::npos,
              "attn_v present on a full layer is refused (" + e + ")");
        e = layout_error(d.path, geo, [&] {
            std::vector<Tensor> ts = tensors_of(geo);
            drop(ts, "blk.0.ffn_gate_up_exps.weight");
            return ts;
        }());
        check(e == "missing blk.0.ffn_gate_up_exps.weight", "missing fused experts are refused (" + e + ")");
        e = layout_error(d.path, geo, [&] {
            std::vector<Tensor> ts = tensors_of(geo);
            ts.push_back({"blk.0.mystery.weight", {kTinyNEmbd}, F32, 93});
            return ts;
        }());
        check(e == "blk.0.mystery.weight is not in the gemma4 layout",
              "an unknown blk.N.* tensor is refused (" + e + ")");
        e = layout_error(d.path, geo, [&] {
            std::vector<Tensor> ts = tensors_of(geo);
            for (auto& t : ts)
                if (t.name == "blk.1.attn_q.weight") t.shape[1] += 1;
            return ts;
        }());
        check(e.find("blk.1.attn_q.weight") != std::string::npos && e.find("wants") != std::string::npos,
              "a wrong shape is refused, naming the tensor and both shapes (" + e + ")");
        e = layout_error(d.path, geo, [&] {
            std::vector<Tensor> ts = tensors_of(geo);
            for (auto& t : ts)
                if (t.name == "token_embd.weight") t.shape.resize(1);   // rank 1, not 2
            return ts;
        }());
        check(e.find("token_embd.weight") != std::string::npos && e.find("dimensions") != std::string::npos,
              "a wrong rank is refused, naming the tensor (" + e + ")");
        e = layout_error(d.path, geo, [&] {
            std::vector<Tensor> ts = tensors_of(geo);
            for (auto& t : ts)
                if (t.name == "blk.0.attn_norm.weight") t.type = 2;   // Q4_0 (32-element blocks fit [64]), not a norm type
            return ts;
        }());
        check(e.find("blk.0.attn_norm.weight") != std::string::npos && e.find("Q4_0") != std::string::npos,
              "a wrong type is refused, naming the tensor (" + e + ")");
    }
    {
        // has_rope_freqs: a property of the file's tensors, set by the loader - never by the parser
        const gemma4::Gemma4Geometry geo = tiny_geometry();
        std::vector<Tensor> ts = tensors_of(geo);
        ts.push_back({"rope_freqs.weight", {kTinyFullHd / 2}, F32, 94});
        const fs::path with = d.path / "gemma4-rope.gguf";
        fixture::write(with, tiny_metadata(geo), ts);
        const fs::path without = d.path / "gemma4-norope.gguf";
        fixture::write(without, tiny_metadata(geo), tensors_of(geo));
        const strata::GgufFile gw(with.string()), gn(without.string());
        gemma4::Gemma4Geometry p1, p2;
        const bool ok = gemma4::geometry_from_gguf_gemma4(gw, p1).empty() &&
                        gemma4::geometry_from_gguf_gemma4(gn, p2).empty();
        check(ok && gemma4::has_gemma4_rope_freqs(gw) && !gemma4::has_gemma4_rope_freqs(gn) && !p1.has_rope_freqs &&
                  !p2.has_rope_freqs,
              "has_rope_freqs: the parser leaves it false; has_gemma4_rope_freqs reads the file's tensors");
    }
    {
        // the assistant header: recognition only
        const fs::path p = d.path / "gemma4-assistant.gguf";
        fixture::write(p, gemma4_assistant_metadata(), {});
        const strata::GgufFile g(p.string());
        gemma4::Gemma4AssistantGeometry a;
        const std::string e = gemma4::geometry_from_gguf_gemma4_assistant(g, a);
        check(e.empty(), "the assistant header gives a geometry" + (e.empty() ? std::string() : ": " + e));
        check(a.n_layers == 4 && a.n_embd == 1024 && a.n_embd_out == 2816 && a.n_ff == 8192 &&
                  a.shared_kv_layers == 4,
              "4 layers, hidden 1024, out 2816, FF 8192, 4 shared KV layers");
        check(a.n_head_kv == std::vector<int64_t>({8, 8, 8, 2}) && a.is_swa == std::vector<bool>({true, true, true, false}) &&
                  a.head_dim == std::vector<int64_t>({256, 256, 256, 512}) &&
                  a.rope_base == std::vector<double>({1e4, 1e4, 1e4, 1e6}),
              "KV heads [8,8,8,2], head_dim 256/512, rope bases 1e4/1e6 per layer");
    }
    {
        // the real file, when STRATA_GEMMA4_GGUF points at one: the guard, the geometry, the layout and the
        // per-layer shapes the real header carries (the engine loader does the same at runtime)
        const char* env = std::getenv("STRATA_GEMMA4_GGUF");
        if (!env || !*env) {
            std::printf("  real-file check: SKIPPED - set STRATA_GEMMA4_GGUF to a gemma4 main GGUF to run it\n");
        } else if (!fs::exists(env)) {
            std::printf("  real-file check: SKIPPED - %s does not exist\n", env);
        } else {
            const strata::GgufFile g(env);
            const std::string guard = strata::check_architecture_gemma4(g);
            check(guard.empty(), "real file: the architecture guard accepts it" +
                                     (guard.empty() ? std::string() : ": " + guard));
            gemma4::Gemma4Geometry geo;
            const std::string e = gemma4::geometry_from_gguf_gemma4(g, geo);
            check(e.empty(), "real file: geometry" + (e.empty() ? std::string() : ": " + e));
            const std::string le = gemma4::check_gemma4_layout(g, geo);
            check(le.empty(), "real file: layout (" + std::to_string(g.tensors().size()) + " tensors)" +
                                  (le.empty() ? std::string() : ": " + le));
            check(geo.n_layers == 30 && geo.n_embd == 2816 && geo.n_head == 16 && geo.n_vocab == 262144 &&
                      geo.n_ctx == 262144 && geo.n_expert == 128 && geo.n_expert_used == 8 &&
                      geo.n_ff_dense == 2112 && geo.n_ff_exp == 704 && geo.final_logit_softcap == 30.0 &&
                      gemma4::has_gemma4_rope_freqs(g),
                  "real file: the values above, and rope_freqs.weight present");
            auto shape = [&](const char* name) {
                const strata::TensorInfo* t = g.find(name);
                if (!t) return std::string("(absent)");
                std::string s;
                for (uint64_t dd : t->shape) s += (s.empty() ? "" : ", ") + std::to_string(dd);
                return "[" + s + "]";
            };
            auto type = [&](const char* name) {
                const strata::TensorInfo* t = g.find(name);
                return t ? std::string(t->type_name()) : std::string("(absent)");
            };
            check(shape("blk.0.attn_q.weight") == "[2816, 4096]" && shape("blk.0.attn_k.weight") == "[2816, 2048]" &&
                      shape("blk.0.attn_v.weight") == "[2816, 2048]" && shape("blk.0.attn_output.weight") == "[4096, 2816]" &&
                      shape("blk.0.attn_q_norm.weight") == "[256]" && shape("blk.0.attn_k_norm.weight") == "[256]",
                  "real file: SWA layer 0 - q [2816,4096], k/v [2816,2048], o [4096,2816], norms [256]");
            check(shape("blk.5.attn_q.weight") == "[2816, 8192]" && shape("blk.5.attn_k.weight") == "[2816, 1024]" &&
                      shape("blk.5.attn_v.weight") == "(absent)" && shape("blk.5.attn_output.weight") == "[8192, 2816]" &&
                      shape("blk.5.attn_q_norm.weight") == "[512]" && shape("blk.5.attn_k_norm.weight") == "[512]",
                  "real file: full layer 5 - q [2816,8192], k [2816,1024], NO attn_v, o [8192,2816], norms [512]");
            check(shape("blk.0.ffn_gate.weight") == "[2816, 2112]" && shape("blk.0.ffn_up.weight") == "[2816, 2112]" &&
                      shape("blk.0.ffn_down.weight") == "[2112, 2816]" && shape("blk.0.ffn_gate_inp.weight") == "[2816, 128]" &&
                      shape("blk.0.ffn_gate_inp.scale") == "[2816]",
                  "real file: dense branch [2816,2112] / [2112,2816], router [2816,128] + scale [2816]");
            check(shape("blk.0.ffn_gate_up_exps.weight") == "[2816, 1408, 128]" &&
                      shape("blk.0.ffn_down_exps.weight") == "[704, 2816, 128]" &&
                      shape("blk.0.ffn_down_exps.scale") == "[128]" && shape("blk.0.layer_output_scale.weight") == "[1]",
                  "real file: fused experts [2816,1408,128], down [704,2816,128], scale [128], layer scale [1]");
            check(shape("token_embd.weight") == "[2816, 262144]" && shape("output_norm.weight") == "[2816]" &&
                      shape("rope_freqs.weight") == "[256]" && shape("output.weight") == "(absent)",
                  "real file: token_embd [2816,262144], output_norm [2816], rope_freqs [256], tied head");
            check(type("token_embd.weight") == "Q6_K" && type("rope_freqs.weight") == "F32" &&
                      type("blk.0.ffn_gate_up_exps.weight") == "Q4_K" && type("blk.0.ffn_down_exps.weight") == "Q8_0" &&
                      type("blk.3.ffn_down_exps.weight") == "Q5_0" &&
                      type("blk.0.attn_v.weight") == "Q6_K" && type("blk.10.attn_v.weight") == "Q4_K" &&
                      type("blk.0.attn_norm.weight") == "F32" && type("blk.0.ffn_gate_inp.weight") == "F32",
                  "real file: token_embd Q6_K, rope_freqs/norms/router F32, gate_up Q4_K; the mixed down "
                  "projections (layer 0 Q8_0, layer 3 Q5_0) and attn_v (layer 0 Q6_K, layer 10 Q4_K)");
        }
    }
    std::printf(g_fail ? "FAILED (%d)\n" : "ALL PASSED\n", g_fail);
    return g_fail ? 1 : 0;
}
