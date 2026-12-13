// tests/core/sfarbic_test.cpp - SA-2: the engine side of the one-file model.sfarbic (tools/sfarbic.py's
// format, include/strata/artifact/sfarbic.hpp).  The fixture is written in-test (a C++ builder below):
// the Python route (tools/sfarbic_fixture.py + tools/sfarbic.py) needs numpy and a full model's worth of
// packing, and what this test checks is the ENGINE's half of the format - the header and sections, the
// index/dense resolution, the expert table and its arena offsets, the native GGUF read through the range
// registry, and the --sfarbic option contract.  No GPU: the CUDA runtime is stubbed (tests/core/cuda_stub),
// so the real loaders (WeightTable::load_sfarbic, FileExpertSource::open_range, ArenaExpertSource::open_range,
// expert_layout_load_text, GgufFile) run against plain memory.
#include "strata/artifact/sfarbic.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/core/native_dense.hpp"
#include "strata/core/weights.hpp"
#include "strata/core/device.hpp"
#include "strata/core/remote_expert_opt.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/hadamard.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/s2_expert_grouped.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <set>
#include <string>
#include <vector>

using namespace strata;
using namespace strata::artifact;

// ---- the CUDA-only host functions the linked loaders reference (never run here: the tests never reach a
// GPU path, they only need the symbols)
namespace strata::kernels {
uint64_t moe_hit_grouped_scratch_bytes(int64_t n_hits, int64_t n_embd, int64_t n_ff) {
    (void) n_hits; (void) n_embd; (void) n_ff;
    return 1ull << 20;
}
void moe_hit_grouped_s2(const uint8_t*, const int32_t*, const int32_t*, int64_t, int64_t, const uint8_t*, void*,
                        float*, void*, const float*) {}
void moe_hit_grouped_s2_cpu_order(const uint8_t*, const int32_t*, const int32_t*, int64_t, int64_t, const uint8_t*,
                                  void*, float*, void*, const float*, float*) {}
void quantize_q8_0_scaled(const float* x, uint8_t* blocks, float* scales, int64_t n, void*) {
    for (int64_t b = 0; b < n / 32; ++b) {
        float m = 0.0f;
        for (int i = 0; i < 32; ++i) m = std::fmax(m, std::fabs(x[b * 32 + i]));
        scales[b] = m / 127.0f;
        for (int i = 0; i < 32; ++i) blocks[b * 34 + 2 + i] = (uint8_t) (int8_t) std::lround(x[b * 32 + i] / (m / 127.0f + 1e-30f));
    }
}
void add_inplace(float* dst, const float* src, int64_t n, void*) {
    for (int64_t i = 0; i < n; ++i) dst[i] += src[i];
}
bool native_mmvq_supported(int) noexcept { return false; }
std::size_t native_mmvq_weight_bytes(int, int, int) { return 0; }
std::size_t native_q8_1_bytes(int n_in, int) { return (std::size_t) (n_in / 32) * 40; }
bool native_q8_0_packed_enabled() { return false; }
bool native_q8_0_packed_eligible(int, int) { return false; }
void native_q8_0_pack_host(const void*, void*, int, int) {}
void native_q8_0_packed_register(const void*, const void*, int, int) {}
void native_q8_0_packed_unregister(const void*) {}
void fused_gr_dequant_q8_0(const uint8_t*, uint16_t*, int64_t, void*) {}
void fused_gr_quantize_q8_0(const uint16_t*, uint8_t*, int64_t, void*) {}
void hadamard_rows(const float*, float*, int64_t, int64_t, int, const float*, void*) {}
const float* hadamard_device_signs(const float* host, int) { return host; }
NativeExpertLayout native_expert_layout(int, int, int64_t, int64_t) { return NativeExpertLayout{}; }
bool native_expert_supported(int, int, int64_t, int64_t) noexcept { return false; }
size_t native_expert_scratch_bytes(int64_t, int64_t) { return 1 << 20; }
void native_expert_grouped(const NativeExpertLayout&, const unsigned long long*, const int32_t*, const int32_t*,
                           const int32_t*, const int32_t*, int64_t, int64_t, const void*, void*, float*, void*,
                           int64_t) {}
void moe_grouped_s2(const unsigned long long*, const int32_t*, const int32_t*, const int32_t*, const int32_t*, int64_t,
                    int64_t, const uint8_t*, const float*, void*, float*, void*) {}
void quantize_q8_1_rows(const float*, int64_t, int64_t, void*, void*) {}
void scatter_rows_f32(const float*, float*, const int32_t*, int64_t, int64_t, void*) {}
}  // namespace strata::kernels

namespace strata::core {
// device.cu / remote_expert_opt.cu are CUDA files (real kernels); the test needs only their host-side symbols
int primary_device() { return 0; }
void RemoteExpertOpt::accumulate(const RemoteExperts&) {}
size_t RemoteExpertOpt::metadata_bytes() { return 0; }
void RemoteExpertOpt::prepare(const RemoteExperts&, void*) const {}
bool RemoteExpertOpt::reduce(RemoteExperts&, const void*, std::string&) { return true; }
}  // namespace strata::core

namespace {

int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

// ---- the fixture builder: a mini sfarbic, written the way tools/sfarbic.py writes one
void put_u32(std::string& s, uint32_t v) { s.append((const char*) &v, 4); }
void put_u64(std::string& s, uint64_t v) { s.append((const char*) &v, 8); }
void put_f32(std::string& s, float v) { s.append((const char*) &v, 4); }
void put_f16(std::string& s, uint16_t v) { s.append((const char*) &v, 2); }
std::string gguf_str(const std::string& s) {
    std::string out;
    put_u64(out, s.size());
    out += s;
    return out;
}
std::string align_to(std::string& s, size_t a) {
    while (s.size() % a) s.push_back('\0');
    return s;
}

// The native GGUF (TAG_NATIVE): v3, four KV keys, one F32 tensor of 64x32.  Its bytes are also written as a
// plain .gguf file, so the same parse is checked off the registry too.
std::string build_gguf() {
    std::string g;
    put_u32(g, 0x46554747u);   // "GGUF"
    put_u32(g, 3);             // version
    put_u64(g, 1);             // n_tensors
    put_u64(g, 4);             // n_kv
    g += gguf_str("general.architecture"); put_u32(g, 8); g += gguf_str("qwen4exp");
    g += gguf_str("general.name"); put_u32(g, 8); g += gguf_str("sfarbic-fixture");
    g += gguf_str("general.alignment"); put_u32(g, 4); put_u32(g, 32);
    g += gguf_str("qwen4exp.layer_count"); put_u32(g, 4); put_u32(g, 2);
    g += gguf_str("blk.0.ffn_gate.weight");
    put_u32(g, 2);             // n_dims
    put_u64(g, 64); put_u64(g, 32);
    put_u32(g, 0);             // F32
    put_u64(g, 0);             // offset within the data section
    align_to(g, 32);
    for (int i = 0; i < 64 * 32; ++i) put_f32(g, (float) i * 0.25f - 8.0f);
    return g;
}

struct Sec {
    uint32_t tag;
    std::string data;
};

// The file itself: the 4096 B header (magic, version, flags, section count, the table at 24, file_size at
// 4024, the fingerprint at 4032), then the sections each starting at a 4096-aligned offset.
std::string build_sfarbic(const std::vector<Sec>& secs, uint32_t flags) {
    std::string file(4096, '\0');
    file.replace(0, 8, "SFARBIC\0", 8);
    std::memcpy(&file[8], &(const uint32_t&){kSfarbicVersion}, 4);
    std::memcpy(&file[12], &(const uint32_t&){flags}, 4);
    std::memcpy(&file[16], &(const uint32_t&){(uint32_t) secs.size()}, 4);
    uint64_t at = 4096;
    for (size_t i = 0; i < secs.size(); ++i) {
        std::memcpy(&file[24 + 24 * i], &(const uint32_t&){secs[i].tag}, 4);
        std::memcpy(&file[24 + 24 * i + 8], &at, 8);
        std::memcpy(&file[24 + 24 * i + 16], &(const uint64_t&){secs[i].data.size()}, 8);
        at += (secs[i].data.size() + 4095) & ~(uint64_t) 4095;
    }
    std::memcpy(&file[kSfarbicFileSizeOff], &at, 8);
    std::memcpy(&file[kSfarbicFingerprintOff], "5f61726269632d", 8);   // "sfarbic-" as the fingerprint's head
    for (size_t i = 8; i < 64; ++i) file[kSfarbicFingerprintOff + i] = "0123456789abcdef"[i % 16];
    for (const Sec& s : secs) {
        file += s.data;
        while (file.size() % 4096) file.push_back('\0');
    }
    return file;
}

struct Fixture {
    std::string dir;
    std::string path, bad_path, had_path, gguf_path;
    std::string index_text, bad_index_text, table_v3, table_v5, hadamard_text, experts;
    std::string dense, dense_bad;
    std::vector<uint8_t> native;
    uint64_t off[7] = {}, size[7] = {};
};

// The index rows (19 fields each): a raw-BF16 row (kind 4), a promoted-BF16 row (kind 1), an F32->F16 row
// (kind 3) and a verbatim row (kind 0), all in the dense arena (file 0), aligned to 64.
std::string build_index() {
    return "# align 64 pool 256 tensors 4\n"
           "blk.0.attn_norm.weight 0 4 0 8 0 8 4 1 0 0 0 0 0 0 0 0 0 0\n"
           "blk.0.ffn_norm.weight 0 1 64 16 64 8 4 1 0 0 0 0 0 0 0 0 0 0\n"
           "blk.1.attn_norm.weight 0 3 128 16 128 8 4 1 0 0 0 0 0 0 0 0 0 0\n"
           "output.weight 0 0 192 8 192 8 4 1 0 0 0 0 0 0 0 0 0 0\n";
}

std::string build_dense() {
    std::string d(256, '\0');
    const uint16_t bf16[4] = {0x3F80, 0xC000, 0x4040, 0x3EAA};   // 1.0, -2.0, 3.0, 1.333...
    std::memcpy(&d[0], bf16, 8);
    const float promoted[4] = {1.0f, -2.0f, 0.25f, 8.0f};
    std::memcpy(&d[64], promoted, 16);
    const float to_f16[4] = {1.5f, -0.75f, 0.125f, 2.0f};
    std::memcpy(&d[128], to_f16, 16);
    const uint8_t raw[8] = {0xDE, 0xAD, 0xBE, 0xEF, 0xCA, 0xFE, 0xBA, 0xBE};
    std::memcpy(&d[192], raw, 8);
    return d;
}

// The experts arena: 2 layers x 4 experts, Q8_0 gate/up and Q8_0 down (native_fmt's own byte count), each
// blob tagged with its (layer, expert) in its first 8 bytes and filled with a pattern after them.
uint64_t blob_bytes;
std::string build_experts(int64_t n_layers, int64_t n_expert) {
    std::string e;
    for (int64_t l = 0; l < n_layers; ++l)
        for (int64_t x = 0; x < n_expert; ++x) {
            const uint64_t tag = (uint64_t) (l * 1000 + x);
            e.append((const char*) &tag, 8);
            for (uint64_t i = 8; i < blob_bytes; ++i) e.push_back((char) ((i * 31 + l * 7 + x * 13) & 0xFF));
        }
    return e;
}

Fixture make_fixture(const std::filesystem::path& dir) {
    Fixture fx;
    fx.dir = dir.string();
    fx.path = (dir / "model.sfarbic").string();
    fx.bad_path = (dir / "bad.sfarbic").string();
    fx.had_path = (dir / "had.sfarbic").string();
    fx.gguf_path = (dir / "plain.gguf").string();
    const std::string native_bytes = build_gguf();
    fx.native.assign(native_bytes.begin(), native_bytes.end());
    fx.index_text = build_index();
    fx.dense = build_dense();
    // the bad file's extra row names file 2 (extra.bin): a sfarbic holds only the dense arena
    fx.bad_index_text = fx.index_text + "blk.1.ffn_gate.weight 2 0 200 8 256 8 4 1 0 0 0 0 0 0 0 0 0 0\n";
    // replace the pool header's count and pool (5 rows, 320 B at align 64)
    fx.bad_index_text.replace(0, fx.index_text.find('\n') + 1, "# align 64 pool 320 tensors 5\n");
    fx.dense_bad = fx.dense;
    fx.dense_bad.resize(264, '\0');
    fx.dense_bad.append(std::string(8, '\xAB'));   // the file-2 row's own bytes sit inside TAG_DENSE's span
    // the expert table: v3 (no Hadamard) and v5 (with), both Q8_0/Q8_0, 2 layers x 4 experts
    fx.table_v3 = "# strata native experts v3 (n_expert 4)\n0 8 8 0 " + std::to_string(blob_bytes) +
                  "\n1 8 8 " + std::to_string(4 * blob_bytes) + " " + std::to_string(blob_bytes) + "\n";
    fx.table_v5 = "# strata native experts v5 (n_expert 4)\n0 8 8 0 " + std::to_string(blob_bytes) +
                  "\n1 8 8 " + std::to_string(4 * blob_bytes) + " " + std::to_string(blob_bytes) + "\n";
    fx.hadamard_text = "# strata hadamard v1 fixture\nblock 128\nlayer 0 1 1 0\nlayer 1 0 0 1\n";
    fx.experts = build_experts(2, 4);

    const std::string hadamard_suffix = [&] {
        std::string s;
        put_u64(s, fx.hadamard_text.size());
        s += fx.hadamard_text;
        return s;
    }();
    const std::vector<Sec> secs = {
        {kSfarbicTagNative, std::string((const char*) fx.native.data(), fx.native.size())},
        {kSfarbicTagIndex, fx.index_text},
        {kSfarbicTagDense, fx.dense},
        {kSfarbicTagExperts, fx.experts},
        {kSfarbicTagTable, fx.table_v3},
    };
    std::string file = build_sfarbic(secs, 0);
    { std::FILE* f = std::fopen(fx.path.c_str(), "wb"); std::fwrite(file.data(), 1, file.size(), f); std::fclose(f); }
    // the bad file: the same, with the file-2 row
    std::string bad_file = build_sfarbic(
        {{kSfarbicTagNative, std::string((const char*) fx.native.data(), fx.native.size())},
         {kSfarbicTagIndex, fx.bad_index_text},
         {kSfarbicTagDense, fx.dense_bad},
         {kSfarbicTagExperts, fx.experts},
         {kSfarbicTagTable, fx.table_v3}},
        0);
    { std::FILE* f = std::fopen(fx.bad_path.c_str(), "wb"); std::fwrite(bad_file.data(), 1, bad_file.size(), f); std::fclose(f); }
    // the Hadamard file: flags bit0, the v5 table and the u64-lengthed hadamard text in TAG_TABLE
    std::string had_file = build_sfarbic(
        {{kSfarbicTagNative, std::string((const char*) fx.native.data(), fx.native.size())},
         {kSfarbicTagIndex, fx.index_text},
         {kSfarbicTagDense, fx.dense},
         {kSfarbicTagExperts, fx.experts},
         {kSfarbicTagTable, fx.table_v5 + hadamard_suffix}},
        kSfarbicFlagHadamard);
    { std::FILE* f = std::fopen(fx.had_path.c_str(), "wb"); std::fwrite(had_file.data(), 1, had_file.size(), f); std::fclose(f); }
    // the same GGUF as a plain file, for the registry's miss path
    { std::FILE* f = std::fopen(fx.gguf_path.c_str(), "wb"); std::fwrite(fx.native.data(), 1, fx.native.size(), f); std::fclose(f); }
    return fx;
}

// ---- 1. the header and the sections
void test_header(Fixture& fx) {
    artifact::SfarbicFile sf;
    std::string err;
    CHECK(sf.open(fx.path, err));
    CHECK(sf.version == kSfarbicVersion);
    CHECK(sf.flags == 0);
    CHECK(sf.sections.size() == 5);
    CHECK(sf.fingerprint.size() == 64);
    for (uint32_t tag : {kSfarbicTagNative, kSfarbicTagIndex, kSfarbicTagDense, kSfarbicTagExperts, kSfarbicTagTable}) {
        const artifact::SfarbicSection* s = sf.find(tag);
        CHECK(s != nullptr);
        if (s == nullptr) continue;
        CHECK(s->tag == tag);
        CHECK((s->off & 4095) == 0);   // the format's rule: every section starts 4096-aligned
        CHECK(s->off + s->size <= sf.file_size);
        fx.off[tag] = s->off;
        fx.size[tag] = s->size;
    }
    CHECK(sf.section_size(kSfarbicTagNative) == fx.native.size());
    CHECK(sf.section_text(kSfarbicTagIndex) == fx.index_text);
    CHECK(std::memcmp(sf.section(kSfarbicTagDense), fx.dense.data(), fx.dense.size()) == 0);
    CHECK(std::memcmp(sf.section(kSfarbicTagExperts), fx.experts.data(), fx.experts.size()) == 0);
    CHECK(sf.section(kSfarbicTagToken) == nullptr);   // absent: the engine has no tokenizer
    // the table's two pieces, without the Hadamard flag
    std::string table, had;
    CHECK(artifact::sfarbic_table_parts(sf, table, had, err));
    CHECK(table == fx.table_v3);
    CHECK(had.empty());
    // a file whose header's file_size disagrees with the file's own size is refused
    {
        std::string broken = fx.path + ".broken";
        std::string bytes;
        { std::FILE* f = std::fopen(fx.path.c_str(), "rb");
          bytes.resize((size_t) std::filesystem::file_size(fx.path));
          std::fread(bytes.data(), 1, bytes.size(), f); std::fclose(f); }
        uint64_t wrong = bytes.size() + 4096;
        std::memcpy(&bytes[artifact::kSfarbicFileSizeOff], &wrong, 8);
        { std::FILE* f = std::fopen(broken.c_str(), "wb"); std::fwrite(bytes.data(), 1, bytes.size(), f); std::fclose(f); }
        artifact::SfarbicFile sf2;
        CHECK(!sf2.open(broken, err));
        CHECK(err.find("the header says") != std::string::npos);
        std::remove(broken.c_str());
    }
    // a bad magic is refused
    {
        std::string broken = fx.path + ".magic";
        std::string bytes;
        { std::FILE* f = std::fopen(fx.path.c_str(), "rb");
          bytes.resize((size_t) std::filesystem::file_size(fx.path));
          std::fread(bytes.data(), 1, bytes.size(), f); std::fclose(f); }
        bytes[3] = 'X';
        { std::FILE* f = std::fopen(broken.c_str(), "wb"); std::fwrite(bytes.data(), 1, bytes.size(), f); std::fclose(f); }
        artifact::SfarbicFile sf2;
        CHECK(!sf2.open(broken, err));
        CHECK(err.find("bad magic") != std::string::npos);
        std::remove(broken.c_str());
    }
    // the Hadamard file: flags bit0, the suffix split out
    artifact::SfarbicFile sfh;
    CHECK(sfh.open(fx.had_path, err));
    CHECK(sfh.flags == kSfarbicFlagHadamard);
    CHECK(artifact::sfarbic_table_parts(sfh, table, had, err));
    CHECK(table == fx.table_v5);
    CHECK(had == fx.hadamard_text);
    sf.close();
    sfh.close();
}

// ---- 2. the index rows and the dense arena: WeightTable::load_sfarbic
void test_index_dense(const Fixture& fx) {
    artifact::SfarbicFile sf;
    std::string err;
    CHECK(sf.open(fx.path, err));
    // the pool size, from the index text alone
    uint64_t pool = 0;
    CHECK(core::WeightTable::pool_bytes_text(fx.index_text, pool, err));
    CHECK(pool == 256);
    // and the compacted size with output.weight skipped
    uint64_t compact = 0;
    const std::set<std::string> skip = {"output.weight"};
    CHECK(core::WeightTable::pool_bytes_text(fx.index_text, compact, err, &skip));
    CHECK(compact == 192);

    std::vector<uint8_t> arena(pool, 0xCD);
    core::WeightTable wt;
    CHECK(wt.load_sfarbic(sf, arena.data(), pool, err));
    CHECK(wt.report().tensors == 4);
    // the raw-BF16 row: copied through, 16 bits an element
    const core::WeightRef* r = wt.find("blk.0.attn_norm.weight");
    CHECK(r != nullptr && r->resident && r->bytes == 8 && r->kind == core::WeightKind::Bf16InF32);
    CHECK(r && std::memcmp(r->data, arena.data() + 0, 8) == 0);
    const uint16_t want_bf16[4] = {0x3F80, 0xC000, 0x4040, 0x3EAA};
    if (r) CHECK(std::memcmp(r->data, want_bf16, 8) == 0);
    // read_bf16_host reads the skipped-or-not bf16 rows back from TAG_DENSE: the raw form's own bits
    std::vector<uint16_t> host;
    CHECK(wt.read_bf16_host("blk.0.attn_norm.weight", host, err));
    CHECK(host == std::vector<uint16_t>(want_bf16, want_bf16 + 4));
    // the promoted row: the high 16 bits of its f32 image, in the arena
    r = wt.find("blk.0.ffn_norm.weight");
    CHECK(r != nullptr && r->kind == core::WeightKind::Bf16InF32 && r->bytes == 8);
    const uint16_t want_promoted[4] = {0x3F80, 0xC000, 0x3E80, 0x4100};
    if (r) CHECK(std::memcmp(r->data, want_promoted, 8) == 0);
    // read_bf16_host on the promoted row: the same bits, extracted from the f32s
    host.clear();
    CHECK(wt.read_bf16_host("blk.0.ffn_norm.weight", host, err));
    CHECK(host == std::vector<uint16_t>(want_promoted, want_promoted + 4));
    // the F32 row: a real f32->f16 conversion
    r = wt.find("blk.1.attn_norm.weight");
    CHECK(r != nullptr && r->kind == core::WeightKind::F16InF32 && r->bytes == 8);
    const float src[4] = {1.5f, -0.75f, 0.125f, 2.0f};
    if (r) {
        const uint16_t* got = (const uint16_t*) r->data;
        for (int i = 0; i < 4; ++i)
            CHECK(got[i] == kernels::f16_from_f32(src[i]));
    }
    // the verbatim row: straight through
    r = wt.find("output.weight");
    CHECK(r != nullptr && r->kind == core::WeightKind::Verbatim && r->bytes == 8);
    const uint8_t want_raw[8] = {0xDE, 0xAD, 0xBE, 0xEF, 0xCA, 0xFE, 0xBA, 0xBE};
    if (r) CHECK(std::memcmp(r->data, want_raw, 8) == 0);

    // the skip set compacts the arena: three rows at the index's alignment, output.weight not resident
    std::vector<uint8_t> arena2(compact, 0xCD);
    core::WeightTable wt2;
    CHECK(wt2.load_sfarbic(sf, arena2.data(), compact, err, &skip));
    r = wt2.find("output.weight");
    CHECK(r != nullptr && !r->resident && r->data == nullptr);
    r = wt2.find("blk.1.attn_norm.weight");
    CHECK(r != nullptr && r->resident && r->data == (const void*) (arena2.data() + 128));

    // a row naming another pack file (file 2 = extra.bin) is refused: a sfarbic holds only the dense arena
    artifact::SfarbicFile sf_bad;
    CHECK(sf_bad.open(fx.bad_path, err));
    core::WeightTable wt_bad;
    std::vector<uint8_t> arena3(320, 0);
    CHECK(!wt_bad.load_sfarbic(sf_bad, arena3.data(), 320, err));
    CHECK(err.find("only the dense arena") != std::string::npos);
    sf.close();
    sf_bad.close();
}

// ---- 3. the expert table and the arena offsets
void test_experts(const Fixture& fx) {
    // the layout from TAG_TABLE's text: v3, two layers, four experts, Q8_0/Q8_0
    std::string err;
    CHECK(kernels::cpu::expert_layout_load_text(fx.table_v3, "", 2, 4, err));
    const auto& lay = kernels::cpu::expert_layout();
    CHECK(lay.native);
    CHECK(lay.n_layers == 2 && lay.n_expert == 4);
    CHECK(lay.total == 8 * blob_bytes);
    CHECK(lay.offset[0] == 0 && lay.offset[1] == 4 * blob_bytes);
    CHECK(lay.bytes[0] == blob_bytes && lay.bytes[1] == blob_bytes);
    CHECK(lay.max_blob == blob_bytes);

    // FileExpertSource over the sfarbic's mapping: the blobs are at the section's ABSOLUTE offsets
    artifact::SfarbicFile sf;
    CHECK(sf.open(fx.path, err));
    {
        core::FileExpertSource src;
        CHECK(src.open_range(sf.base, fx.off[kSfarbicTagExperts], fx.size[kSfarbicTagExperts], fx.path, 2, 4, err));
        CHECK(src.blobs() == 8);
        for (int64_t l = 0; l < 2; ++l)
            for (int64_t x = 0; x < 4; ++x) {
                const uint8_t* b = src.blob(l, x);
                CHECK(b == sf.base + fx.off[kSfarbicTagExperts] + lay.blob_offset(l, x));
                if (b == nullptr) continue;
                const uint64_t tag = (uint64_t) (l * 1000 + x);
                uint64_t got = 0;
                std::memcpy(&got, b, 8);
                CHECK(got == tag);
                CHECK(b[8] == (uint8_t) ((8 * 31 + l * 7 + x * 13) & 0xFF));
            }
        // close() leaves the caller's mapping alone (the sfarbic's own close() still unmaps it)
        src.close();
        const uint8_t* b = sf.base + fx.off[kSfarbicTagExperts] + lay.blob_offset(1, 3);
        uint64_t tag = 0;
        std::memcpy(&tag, b, 8);
        CHECK(tag == 1003);
    }
    // a section that is not exactly the layout's total is refused, with both numbers
    {
        core::FileExpertSource src;
        CHECK(!src.open_range(sf.base, fx.off[kSfarbicTagExperts], fx.size[kSfarbicTagExperts] - 4096, fx.path, 2, 4, err));
        CHECK(err.find("expert section is") != std::string::npos);
    }
    // the arena source over the same range: the section's bytes become the pinned arena, read at absolute offsets
    {
        core::ArenaExpertSource arena;
        CHECK(arena.open_range(fx.path, fx.off[kSfarbicTagExperts], fx.size[kSfarbicTagExperts], 2, 4, 6, err));
        CHECK(arena.blobs() == 8);
        for (int64_t l = 0; l < 2; ++l)
            for (int64_t x = 0; x < 4; ++x) {
                const uint8_t* b = arena.blob(l, x);
                CHECK(b != nullptr);
                if (b == nullptr) continue;
                const uint64_t tag = (uint64_t) (l * 1000 + x);
                uint64_t got = 0;
                std::memcpy(&got, b, 8);
                CHECK(got == tag);
            }
        arena.close();
    }
    // the same, with the section's size wrong: the arena refuses before allocating
    {
        core::ArenaExpertSource arena;
        CHECK(!arena.open_range(fx.path, fx.off[kSfarbicTagExperts], fx.size[kSfarbicTagExperts] + 8, 2, 4, 6, err));
        CHECK(err.find("expert section is") != std::string::npos);
    }
    sf.close();
}

// ---- 4. the native GGUF through the range registry
void test_native_gguf(const Fixture& fx) {
    artifact::SfarbicFile sf;
    std::string err;
    CHECK(sf.open(fx.path, err));
    gguf_ranges::put(fx.path, sf.section(kSfarbicTagNative), sf.section_size(kSfarbicTagNative));
    // the registered range stands in for the file: every path-based GGUF reader reads the section
    {
        GgufFile gf(fx.path);
        CHECK(gf.version() == 3);
        CHECK(gf.file_size() == fx.native.size());
        const MetaValue* arch = gf.get("general.architecture");
        CHECK(arch != nullptr && arch->s == "qwen4exp");
        CHECK(gf.tensors().size() == 1);
        const TensorInfo* t = gf.find("blk.0.ffn_gate.weight");
        CHECK(t != nullptr);
        if (t != nullptr) {
            CHECK(t->shape.size() == 2 && t->shape[0] == 64 && t->shape[1] == 32);
            CHECK(t->type == 0);
            const float* d = (const float*) gf.tensor_data(*t);
            for (int i = 0; i < 64 * 32; ++i)
                CHECK(d[i] == (float) i * 0.25f - 8.0f);
        }
    }
    // the same bytes as a plain file: the registry's miss path opens the file itself
    {
        GgufFile gf(fx.gguf_path);
        CHECK(gf.version() == 3);
        CHECK(gf.tensors().size() == 1);
    }
    // GgufModel over the one "shard" (a sfarbic is a model of one file)
    {
        GgufModel model(gguf_split_paths(fx.path));
        CHECK(model.size() == 1);
        const TensorInfo* t = model.find("blk.0.ffn_gate.weight");
        CHECK(t != nullptr);
    }
    sf.close();
}

// ---- 5. the --sfarbic option contract (generate.cpp's start check, and its refusal of the PLE table)
void test_option_contract() {
    std::string err;
    CHECK(artifact::sfarbic_check_options(false, false, false, err));
    CHECK(!artifact::sfarbic_check_options(true, false, false, err));
    CHECK(err.find("--pack") != std::string::npos);
    CHECK(!artifact::sfarbic_check_options(false, true, false, err));
    CHECK(err.find("--native") != std::string::npos);
    CHECK(!artifact::sfarbic_check_options(false, false, true, err));
    CHECK(err.find("--ple-gguf") != std::string::npos);
    CHECK(err.find("no PLE table") != std::string::npos);
}

// ---- 6. the Hadamard suffix: the v5 table and the rotated layers
void test_hadamard(const Fixture& fx) {
    std::string err;
    CHECK(kernels::cpu::expert_layout_load_text(fx.table_v5, fx.hadamard_text, 2, 4, err));
    const auto& lay = kernels::cpu::expert_layout();
    CHECK(lay.native && lay.version == 5);
    const auto& hs = kernels::cpu::hadamard_spec();
    CHECK(hs.any());
    CHECK(hs.block == 128);
    CHECK(hs.roles.size() == 2);
    CHECK(hs.roles[0] == 3);   // layer 0: gate and up folded (one input)
    CHECK(hs.roles[1] == 4);   // layer 1: down folded
    CHECK(hs.gu(0) && !hs.gu(1) && hs.down(1) && !hs.down(0));
    // and the same file through sfarbic_table_parts feeds the same layout (the engine's path)
    artifact::SfarbicFile sf;
    CHECK(sf.open(fx.had_path, err));
    std::string table, had;
    CHECK(artifact::sfarbic_table_parts(sf, table, had, err));
    CHECK(kernels::cpu::expert_layout_load_text(table, had, 2, 4, err));
    CHECK(kernels::cpu::hadamard_spec().any());
    sf.close();
}

}  // namespace

int main() {
    // the blob size the table and the arena below are built with: native_fmt's own answer for Q8_0/Q8_0
    {
        kernels::cpu::NativeFmt f;
        std::string err;
        if (!kernels::cpu::native_fmt(8, 8, kernels::cpu::H, kernels::cpu::FF, f, err)) {
            std::fprintf(stderr, "native_fmt: %s\n", err.c_str());
            return 1;
        }
        blob_bytes = f.bytes;
    }
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "sfarbic_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    Fixture fx = make_fixture(dir);

    test_header(fx);
    test_index_dense(fx);
    test_experts(fx);
    test_native_gguf(fx);
    test_option_contract();
    test_hadamard(fx);   // last: it overwrites the process-wide expert layout

    std::filesystem::remove_all(dir);
    if (failed) {
        std::fprintf(stderr, "sfarbic_test: %d check(s) failed\n", failed);
        return 1;
    }
    std::printf("sfarbic_test: all checks passed\n");
    return 0;
}
