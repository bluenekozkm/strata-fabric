// src/gemma4/gemma4_engine.cu - strata-gemma4: the engine path for Gemma 4 26B-A4B (GGUF architecture gemma4),
// the same shape as Qwen3.6's (src/qwen35): a library `strata` switches to for a gemma4 model (the family switch)
// and a strata-gemma4 executable around the same entry point.  Built from Strata's kernels like q36_engine.cu:
// the weights straight from the GGUF, the per-layer geometry contract of include/strata/gemma4/geometry.hpp, the
// complete tensor tables of include/strata/gemma4/layout.hpp.
//
// This is the skeleton: the CLI, the load (family check -> geometry -> layout), the geometry line and a stub run
// that reports them.  The forward pass (tasks that replace the stub below), the expert repack and the serve
// protocol come after it.
//
// Memory: the GGUF is mmap'd (strata::GgufModel) and only its metadata and tensor directory are read - the 16.8 GB
// model file is never materialised here; the stub uploads no tensor (the loaders of the forward pass do, with the
// CK macro below, cudaMalloc / cudaMemcpy).
#include "strata/artifact/gguf_reader.hpp"
#include "strata/gemma4/engine.hpp"
#include "strata/gemma4/geometry.hpp"
#include "strata/gemma4/layout.hpp"

#include <cuda_runtime.h>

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

/// The model as the engine holds it: the metadata shard's geometry and the GGUF itself (mmap'd; the tensors stay
/// on disk until the forward pass's loaders need them - the skeleton uploads none).
struct Model {
    std::shared_ptr<strata::GgufModel> file;
    strata::gemma4::Gemma4Geometry g;
};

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

/// --serve's stub (the protocol comes with the forward pass): READY, then one ERR line per request until STOP or EOF.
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

}  // namespace

int strata::gemma4::run(int argc, char** argv) {
    std::string model, tokens, force, dump_full;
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
                         "       (--serve | --tokens IDS [--n N] [--force IDS] [--dump-full-logits F])\n");
            return 2;
        }
    }
    if (model.empty()) { std::fprintf(stderr, "strata-gemma4: --model is required\n"); return 2; }
    if (ctx < 256) { std::fprintf(stderr, "strata-gemma4: bad --max-context\n"); return 2; }
    (void) n_gen;   // the generation the forward pass will run: parsed, unused until then
    (void) force;   // ... the forced tokens likewise
    if (!dump_full.empty())
        std::fprintf(stderr, "strata-gemma4: --dump-full-logits %s: ignored until the forward pass exists\n",
                     dump_full.c_str());

    Model m;
    std::string err;
    try {
        if (!load(model, m, err)) { std::fprintf(stderr, "strata-gemma4: %s\n", err.c_str()); return 1; }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "strata-gemma4: %s\n", e.what());
        return 1;
    }
    std::fprintf(stderr, "strata-gemma4: %s: %zu tensors (layout checked), metadata only (no tensor uploaded yet)\n",
                 model.c_str(), m.file->meta().tensors().size());
    print_geometry(m.g);
    if (serve_mode) return serve(ctx);
    if (tokens.empty()) return 0;   // the load is the run: the geometry line above is the output
    const std::vector<int32_t> ids = parse_ids(tokens.c_str());
    if (ids.empty()) { std::fprintf(stderr, "strata-gemma4: --tokens has no ids\n"); return 2; }
    std::printf("ids:");
    for (int32_t t : ids) std::printf(" %d", t);
    std::printf("\n");
    std::printf("ERR forward pass: not implemented yet\n");
    std::fflush(stdout);
    return 0;
}
