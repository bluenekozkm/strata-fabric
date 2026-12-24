// tests/gemma4/batch_test.cpp - task 025: the BATCHED-PREFILL kernels against their single-token
// shapes, BITWISE.  The batched prefill (block_forward_batch) runs the prompt in chunks of tokens
// through the same per-layer math as the decode path; the contract this test pins is that a
// batched output equals the per-position output BIT FOR BIT - not merely inside the oracle gate -
// because the engine's greedy tokens must then equal the per-position path's tokens by
// construction (the parity tooling compares gen ids, and a 1-ulp divergence could flip a tie).
//
//   * k_matmul_dequant vs the engine's single-token matvec shape (one warp per output row,
//     warp_dot_typed + wsum_f - the test's own k_matvec_ref is that shape verbatim): every
//     supported quant type, block-aligned and PARTIAL last chunks (the generic per-element
//     fallback), one b-tile and two (n_tok > 32).
//   * dense_ffn_gelu_batch vs dense_ffn_gelu per row (the production Q4_K/Q4_K/Q8_0 mix).
//   * expert_ffn_gelu_ptrs at n_tokens = n vs n_tokens = 1, the pair-indexed tables in
//     (token, routing slot) order.
//   * kv_write_batch vs Gemma4KvCache::write, position by position (the slot mapping).
//   * attn_fwd_f32 at the chunk's contract (kv_start 0, n_kv up to the chunk's last position,
//     ring = rows) vs the per-position decode call (attn_args' kv_start/n_kv) - SWA and full.
//
// Synthetic only: no model, no GGUF.  Needs a HIP device: without one the test exits 77 (ctest
// SKIP_RETURN_CODE 77); a CPU-only configure does not register it at all.
//
//   build: cmake --build build-hip --target gemma4_batch_test
//   run:   ./build-hip/gemma4_batch_test

#include "gemma4_kernels.cuh"

#include "kv_cache.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace gk = gemma4k;

namespace {

// --------------------------------------------------------------------------------------------
// the synthetic blob generators - moe_test.cpp's, the types this test exercises (the f16 scale
// fields from the SUBNORMAL range: the FFN's kQkScale note)
// --------------------------------------------------------------------------------------------
void put_u16_le(std::vector<uint8_t>& b, size_t pos, uint16_t v) {
    b[pos] = (uint8_t)(v & 0xFF);
    b[pos + 1] = (uint8_t)(v >> 8);
}

void put_f32_le(std::vector<uint8_t>& b, size_t pos, float f) {
    union { uint32_t u; float f; } x;
    x.f = f;
    b[pos] = (uint8_t)(x.u & 0xFF);
    b[pos + 1] = (uint8_t)((x.u >> 8) & 0xFF);
    b[pos + 2] = (uint8_t)((x.u >> 16) & 0xFF);
    b[pos + 3] = (uint8_t)((x.u >> 24) & 0xFF);
}

/// g4_f2b's rounding on the host: the cache's bf16 storage is what the writes and the attention
/// see, so the test's expectations round the same way.
uint16_t f2b_host(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

uint16_t subnormal_f16(std::mt19937& rng) {
    const uint32_t man = 16 + rng() % (1024u - 16u);   // |d| ~ 2^-20 .. 2^-14
    const uint32_t sign = rng() & 1u;
    return (uint16_t)((sign << 15) | man);              // exp field 0 = subnormal
}

/// n_rows rows of row_len elements, laid out ROW BY ROW with each row padded to its type's block
/// size (the engine's blob layout: quant_blob_bytes(type, row_len) per row).  The padding
/// elements' bytes are random and never read (the kernels stop at n_in).
std::vector<uint8_t> gen_blob_rows(uint32_t type, int64_t n_rows, int64_t row_len,
                                   std::mt19937& rng) {
    const int64_t blk = type == gk::kTypeQ8_0 || type == gk::kTypeQ5_0 ? 32 : 256;
    const int64_t row_blk = type == gk::kTypeF32 || type == gk::kTypeF16 || type == gk::kTypeBF16
                                ? row_len
                                : ((row_len + blk - 1) / blk) * blk;
    std::vector<uint8_t> b;
    switch (type) {
        case gk::kTypeF32: {
            b.resize((size_t) n_rows * row_len * 4);
            std::normal_distribution<float> nd(0.0f, 0.01f);
            for (int64_t i = 0; i < n_rows * row_len; ++i) put_f32_le(b, (size_t) i * 4, nd(rng));
            break;
        }
        case gk::kTypeBF16: {
            b.resize((size_t) n_rows * row_len * 2);
            for (int64_t i = 0; i < n_rows * row_len; ++i) {
                uint32_t bits = 0;
                for (;;) {
                    bits = rng() & 0xFFFFu;
                    const uint32_t e = (bits >> 7) & 0xFFu;
                    if (e != 0xFFu) break;   // every pattern except Inf/NaN
                }
                put_u16_le(b, (size_t) i * 2, (uint16_t) bits);
            }
            break;
        }
        case gk::kTypeQ8_0: {   // 34 B: fp16 d, 32 int8
            const int64_t nb = n_rows * (row_blk / 32);
            b.resize((size_t) nb * 34);
            for (int64_t i = 0; i < nb; ++i) {
                uint8_t* p = b.data() + (size_t) i * 34;
                put_u16_le(b, (size_t) i * 34, subnormal_f16(rng));
                for (int j = 0; j < 32; ++j) p[2 + j] = (uint8_t)(rng() & 0xFF);
            }
            break;
        }
        case gk::kTypeQ5_0: {   // 22 B: fp16 d, qh[4], qs[16]
            const int64_t nb = n_rows * (row_blk / 32);
            b.resize((size_t) nb * 22);
            for (int64_t i = 0; i < nb; ++i) {
                uint8_t* p = b.data() + (size_t) i * 22;
                put_u16_le(b, (size_t) i * 22, subnormal_f16(rng));
                for (int j = 0; j < 20; ++j) p[2 + j] = (uint8_t)(rng() & 0xFF);
            }
            break;
        }
        case gk::kTypeQ4_K: {   // 144 B: fp16 d, fp16 dmin, scales[12], qs[128]
            const int64_t nb = n_rows * (row_blk / 256);
            b.resize((size_t) nb * 144);
            for (int64_t i = 0; i < nb; ++i) {
                uint8_t* p = b.data() + (size_t) i * 144;
                put_u16_le(b, (size_t) i * 144, subnormal_f16(rng));
                put_u16_le(b, (size_t) i * 144 + 2, subnormal_f16(rng));
                for (int j = 0; j < 140; ++j) p[4 + j] = (uint8_t)(rng() & 0xFF);
            }
            break;
        }
        case gk::kTypeQ6_K: {   // 210 B: ql[128], qh[64], sc[16], fp16 d LAST
            const int64_t nb = n_rows * (row_blk / 256);
            b.resize((size_t) nb * 210);
            for (int64_t i = 0; i < nb; ++i) {
                uint8_t* p = b.data() + (size_t) i * 210;
                for (int j = 0; j < 208; ++j) p[j] = (uint8_t)(rng() & 0xFF);
                put_u16_le(b, (size_t) i * 210 + 208, subnormal_f16(rng));
            }
            break;
        }
        default:
            std::fprintf(stderr, "gen_blob_rows: unsupported type %u\n", type);
            std::exit(2);
    }
    return b;
}

/// The engine's single-token matvec shape (gemma4_engine.cu's k_matvec_dequant, verbatim): one
/// warp per output row, warp_dot_typed + wsum_f.  `stride` is the blob's ROW stride in elements
/// (n_in for the block-aligned rows the engine runs; padded for a partial-chunk test row).  The
/// test compiles as HIP, so it sees the header's device functions.
__global__ void __launch_bounds__(256) k_matvec_ref(const float* __restrict__ x,
                                                    const uint8_t* __restrict__ w, uint32_t type,
                                                    float* __restrict__ y, int n_out, int n_in,
                                                    int64_t stride) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int o = blockIdx.x * 8 + warp; o < n_out; o += gridDim.x * 8) {
        const int64_t off = (int64_t) o * stride;
        const float acc = gk::wsum_f(gk::warp_dot_typed(type, w, off, x, n_in, lane));
        if (lane == 0) y[o] = acc;
    }
}

/// The blob's row stride in elements for one row of row_len elements (the engine's layout:
/// quant_blob_bytes per row, expressed back in elements).
int64_t blob_row_stride(uint32_t type, int64_t row_len) {
    switch (type) {
        case gk::kTypeQ4_K:
        case gk::kTypeQ6_K: return ((row_len + 255) / 256) * 256;
        case gk::kTypeQ8_0:
        case gk::kTypeQ5_0: return ((row_len + 31) / 32) * 32;
        default: return row_len;
    }
}

void ck_dev(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "batch_test: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

/// Download n floats and compare BITWISE against the host copy.
bool bitwise_eq(const float* d, const std::vector<float>& host, int64_t n) {
    std::vector<float> got((size_t) n);
    ck_dev(cudaMemcpy(got.data(), d, (size_t) n * 4, cudaMemcpyDeviceToHost), "download");
    for (int64_t i = 0; i < n; ++i)
        if (std::memcmp(&got[(size_t) i], &host[(size_t) i], 4) != 0) {
            std::fprintf(stderr, "  bitwise diff at %lld: batch %a vs single %a\n", (long long) i,
                         got[(size_t) i], host[(size_t) i]);
            return false;
        }
    return true;
}

}  // namespace

int main() {
    int dev = 0;
    if (cudaGetDeviceCount(&dev) != cudaSuccess || dev == 0) {
        std::printf("no HIP device: SKIP\n");
        return 77;
    }
    std::mt19937 rng(20251223);
    std::normal_distribution<float> nx(0.0f, 1.0f);
    bool ok = true;

    // --------------------------------------------------------------------------------------------
    // 1. k_matmul_dequant vs the single-token matvec shape - every type, aligned and partial
    //    chunks, one and two b-tiles
    // --------------------------------------------------------------------------------------------
    {
        const int n_out = 512;
        struct Case { int n_in; int n_tok; uint32_t type; const char* name; };
        const Case cases[] = {
            {512, 32, gk::kTypeQ4_K, "Q4_K 512x512 B=32"},
            {512, 40, gk::kTypeQ4_K, "Q4_K 512x512 B=40 (two b-tiles)"},
            {640, 32, gk::kTypeQ4_K, "Q4_K 512x640 B=32 (partial last chunk)"},
            {512, 32, gk::kTypeQ6_K, "Q6_K 512x512 B=32"},
            {512, 32, gk::kTypeQ8_0, "Q8_0 512x512 B=32"},
            {512, 32, gk::kTypeQ5_0, "Q5_0 512x512 B=32"},
            {512, 32, gk::kTypeF32, "F32 512x512 B=32"},
            {512, 32, gk::kTypeBF16, "BF16 512x512 B=32"},
        };
        for (const Case& c : cases) {
            std::vector<uint8_t> w = gen_blob_rows(c.type, n_out, c.n_in, rng);
            const int64_t stride = blob_row_stride(c.type, c.n_in);
            std::vector<float> x((size_t) c.n_tok * c.n_in);
            for (float& v : x) v = nx(rng);
            float *dx = nullptr, *dys = nullptr, *dyb = nullptr;
            uint8_t* dw = nullptr;
            ck_dev(cudaMalloc(&dx, (size_t) c.n_tok * c.n_in * 4), "malloc x");
            ck_dev(cudaMalloc(&dw, (size_t) w.size()), "malloc w");
            ck_dev(cudaMalloc(&dys, (size_t) c.n_tok * n_out * 4), "malloc y single");
            ck_dev(cudaMalloc(&dyb, (size_t) c.n_tok * n_out * 4), "malloc y batch");
            ck_dev(cudaMemcpy(dx, x.data(), (size_t) c.n_tok * c.n_in * 4, cudaMemcpyHostToDevice),
                   "upload x");
            ck_dev(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice), "upload w");
            // the single path: the engine's kernel, once per token row
            for (int t = 0; t < c.n_tok; ++t) {
                const int blocks = (n_out + 7) / 8;
                k_matvec_ref<<<(unsigned) blocks, 256>>>(dx + (size_t) t * c.n_in, dw, c.type,
                                                         dys + (size_t) t * n_out, n_out, c.n_in,
                                                         stride);
            }
            ck_dev(cudaDeviceSynchronize(), "single launches");
            // the batch path: ONE launch
            gk::matmul_dequant(dx, dw, c.type, dyb, c.n_tok, n_out, c.n_in, nullptr);
            ck_dev(cudaDeviceSynchronize(), "batch launch");
            std::vector<float> ref((size_t) c.n_tok * n_out);
            ck_dev(cudaMemcpy(ref.data(), dys, ref.size() * 4, cudaMemcpyDeviceToHost),
                   "download single");
            if (!bitwise_eq(dyb, ref, (int64_t) c.n_tok * n_out)) {
                std::fprintf(stderr, "FAIL: matmul_dequant vs matvec, %s\n", c.name);
                ok = false;
            } else {
                std::printf("ok: matmul_dequant == matvec (%s)\n", c.name);
            }
            cudaFree(dx); cudaFree(dw); cudaFree(dys); cudaFree(dyb);
        }
    }

    // --------------------------------------------------------------------------------------------
    // 2. dense_ffn_gelu_batch vs dense_ffn_gelu per row - the production mix (Q4_K gate/up,
    //    Q8_0 down), no scales
    // --------------------------------------------------------------------------------------------
    {
        const int n_embd = 512, n_ff = 704, B = 32;
        std::vector<uint8_t> gate = gen_blob_rows(gk::kTypeQ4_K, n_ff, n_embd, rng);
        std::vector<uint8_t> up = gen_blob_rows(gk::kTypeQ4_K, n_ff, n_embd, rng);
        std::vector<uint8_t> down = gen_blob_rows(gk::kTypeQ8_0, n_embd, n_ff, rng);
        std::vector<float> h((size_t) B * n_embd);
        for (float& v : h) v = nx(rng);
        uint8_t *dg = nullptr, *du = nullptr, *dd = nullptr;
        float* dh = nullptr;
        ck_dev(cudaMalloc(&dg, gate.size()), "malloc gate");
        ck_dev(cudaMalloc(&du, up.size()), "malloc up");
        ck_dev(cudaMalloc(&dd, down.size()), "malloc down");
        ck_dev(cudaMalloc(&dh, h.size() * 4), "malloc h");
        ck_dev(cudaMemcpy(dg, gate.data(), gate.size(), cudaMemcpyHostToDevice), "upload gate");
        ck_dev(cudaMemcpy(du, up.data(), up.size(), cudaMemcpyHostToDevice), "upload up");
        ck_dev(cudaMemcpy(dd, down.data(), down.size(), cudaMemcpyHostToDevice), "upload down");
        ck_dev(cudaMemcpy(dh, h.data(), h.size() * 4, cudaMemcpyHostToDevice), "upload h");
        float *dos = nullptr, *dob = nullptr, *dgb = nullptr, *dub = nullptr, *dab = nullptr;
        ck_dev(cudaMalloc(&dos, (size_t) B * n_embd * 4), "malloc out single");
        ck_dev(cudaMalloc(&dob, (size_t) B * n_embd * 4), "malloc out batch");
        ck_dev(cudaMalloc(&dgb, (size_t) B * n_ff * 4), "malloc gbuf");
        ck_dev(cudaMalloc(&dub, (size_t) B * n_ff * 4), "malloc ubuf");
        ck_dev(cudaMalloc(&dab, (size_t) B * n_ff * 4), "malloc abuf");
        for (int t = 0; t < B; ++t)
            gk::dense_ffn_gelu(dh + (size_t) t * n_embd, dg, gk::kTypeQ4_K, du, gk::kTypeQ4_K, dd,
                               gk::kTypeQ8_0, n_embd, n_ff, dos + (size_t) t * n_embd, nullptr);
        ck_dev(cudaDeviceSynchronize(), "dense single");
        gk::dense_ffn_gelu_batch(dh, dg, gk::kTypeQ4_K, du, gk::kTypeQ4_K, dd, gk::kTypeQ8_0,
                                 n_embd, n_ff, B, dgb, dub, dab, dob, nullptr);
        ck_dev(cudaDeviceSynchronize(), "dense batch");
        std::vector<float> ref((size_t) B * n_embd);
        ck_dev(cudaMemcpy(ref.data(), dos, ref.size() * 4, cudaMemcpyDeviceToHost),
               "download dense single");
        if (!bitwise_eq(dob, ref, (int64_t) B * n_embd)) {
            std::fprintf(stderr, "FAIL: dense_ffn_gelu_batch vs dense_ffn_gelu\n");
            ok = false;
        } else {
            std::printf("ok: dense_ffn_gelu_batch == dense_ffn_gelu (Q4_K/Q4_K/Q8_0, B=32)\n");
        }
        cudaFree(dg); cudaFree(du); cudaFree(dd); cudaFree(dh);
        cudaFree(dos); cudaFree(dob); cudaFree(dgb); cudaFree(dub); cudaFree(dab);
    }

    // --------------------------------------------------------------------------------------------
    // 3. expert_ffn_gelu_ptrs at n_tokens = B vs n_tokens = 1 - the pair-indexed tables
    // --------------------------------------------------------------------------------------------
    {
        const int n_embd = 512, n_ff = 704, k = 8, B = 40, n_expert = 16;
        // one expert's fused gate_up [2*n_ff][n_embd] + down [n_embd][n_ff]
        std::vector<uint8_t> gu_exp = gen_blob_rows(gk::kTypeQ4_K, 2 * n_ff, n_embd, rng);
        std::vector<uint8_t> dn_exp = gen_blob_rows(gk::kTypeQ8_0, n_embd, n_ff, rng);
        std::vector<int32_t> h_ids((size_t) B * k);
        std::vector<float> h_wts((size_t) B * k), h_in((size_t) B * n_embd);
        for (int i = 0; i < B * k; ++i) {
            h_ids[(size_t) i] = (int32_t)(rng() % (uint32_t) n_expert);
            h_wts[(size_t) i] = (float)(rng() % 1000u) / 1000.0f;
        }
        for (float& v : h_in) v = nx(rng);
        uint8_t *dgu = nullptr, *ddn = nullptr, **dgu_ptrs = nullptr, **ddn_ptrs = nullptr;
        ck_dev(cudaMalloc(&dgu, gu_exp.size()), "malloc gu");
        ck_dev(cudaMalloc(&ddn, dn_exp.size()), "malloc dn");
        ck_dev(cudaMalloc((void**) &dgu_ptrs, (size_t) B * k * sizeof(void*)), "malloc gu_ptrs");
        ck_dev(cudaMalloc((void**) &ddn_ptrs, (size_t) B * k * sizeof(void*)), "malloc dn_ptrs");
        ck_dev(cudaMemcpy(dgu, gu_exp.data(), gu_exp.size(), cudaMemcpyHostToDevice), "upload gu");
        ck_dev(cudaMemcpy(ddn, dn_exp.data(), dn_exp.size(), cudaMemcpyHostToDevice), "upload dn");
        // the pointer tables: the addresses of the device blobs
        std::vector<const uint8_t*> dg((size_t) B * k, dgu), dd((size_t) B * k, ddn);
        ck_dev(cudaMemcpy(dgu_ptrs, dg.data(), (size_t) B * k * sizeof(void*),
                          cudaMemcpyHostToDevice), "upload gu_ptrs");
        ck_dev(cudaMemcpy(ddn_ptrs, dd.data(), (size_t) B * k * sizeof(void*),
                          cudaMemcpyHostToDevice), "upload dn_ptrs");
        float *din = nullptr, *dwts = nullptr, *dos = nullptr, *dob = nullptr;
        int32_t* dids = nullptr;
        ck_dev(cudaMalloc(&din, h_in.size() * 4), "malloc in");
        ck_dev(cudaMalloc(&dids, (size_t) B * k * 4), "malloc ids");
        ck_dev(cudaMalloc(&dwts, (size_t) B * k * 4), "malloc wts");
        ck_dev(cudaMalloc(&dos, (size_t) B * n_embd * 4), "malloc out single");
        ck_dev(cudaMalloc(&dob, (size_t) B * n_embd * 4), "malloc out batch");
        ck_dev(cudaMemcpy(din, h_in.data(), h_in.size() * 4, cudaMemcpyHostToDevice), "upload in");
        ck_dev(cudaMemcpy(dids, h_ids.data(), (size_t) B * k * 4, cudaMemcpyHostToDevice),
               "upload ids");
        ck_dev(cudaMemcpy(dwts, h_wts.data(), (size_t) B * k * 4, cudaMemcpyHostToDevice),
               "upload wts");
        // batch: ONE launch, caller-owned act/part
        float *dactb = nullptr, *dpartb = nullptr;
        ck_dev(cudaMalloc(&dactb, (size_t) B * k * n_ff * 4), "malloc act batch");
        ck_dev(cudaMalloc(&dpartb, (size_t) B * k * n_embd * 4), "malloc part batch");
        gk::expert_ffn_gelu_ptrs(din, dgu_ptrs, gk::kTypeQ4_K, ddn_ptrs, gk::kTypeQ8_0, nullptr,
                                 dids, dwts, n_embd, n_ff, k, B, dactb, dpartb, dob, nullptr);
        ck_dev(cudaDeviceSynchronize(), "expert batch");
        // single: one launch per token, n_tokens = 1
        float *dacts = nullptr, *dparts = nullptr;
        ck_dev(cudaMalloc(&dacts, (size_t) k * n_ff * 4), "malloc act single");
        ck_dev(cudaMalloc(&dparts, (size_t) k * n_embd * 4), "malloc part single");
        for (int t = 0; t < B; ++t)
            gk::expert_ffn_gelu_ptrs(din + (size_t) t * n_embd, dgu_ptrs + (size_t) t * k,
                                     gk::kTypeQ4_K, ddn_ptrs + (size_t) t * k, gk::kTypeQ8_0,
                                     nullptr, dids + (size_t) t * k, dwts + (size_t) t * k, n_embd,
                                     n_ff, k, 1, dacts, dparts, dos + (size_t) t * n_embd, nullptr);
        ck_dev(cudaDeviceSynchronize(), "expert single");
        std::vector<float> ref((size_t) B * n_embd);
        ck_dev(cudaMemcpy(ref.data(), dos, ref.size() * 4, cudaMemcpyDeviceToHost),
               "download expert single");
        if (!bitwise_eq(dob, ref, (int64_t) B * n_embd)) {
            std::fprintf(stderr, "FAIL: expert_ffn_gelu_ptrs batch vs single\n");
            ok = false;
        } else {
            std::printf("ok: expert_ffn_gelu_ptrs B=40 == 40x1 (Q4_K/Q8_0, k=8)\n");
        }
        cudaFree(dgu); cudaFree(ddn); cudaFree(dgu_ptrs); cudaFree(ddn_ptrs);
        cudaFree(din); cudaFree(dids); cudaFree(dwts); cudaFree(dos); cudaFree(dob);
        cudaFree(dactb); cudaFree(dpartb); cudaFree(dacts); cudaFree(dparts);
    }

    // --------------------------------------------------------------------------------------------
    // 4. kv_write's slot mapping (pos % rows, SWA ring): ONE batched launch vs the decode path's
    // per-position launches, both against host-computed bf16 rows
    // --------------------------------------------------------------------------------------------
    {
        strata::gemma4::Gemma4Geometry g;
        g.n_layers = 1;
        g.n_head_kv = {2};
        g.head_dim = {64};
        g.is_swa = {true};
        g.sliding_window = 16;
        gk::Gemma4KvCache a, b;
        if (!a.open(g, 64, 4) || !b.open(g, 64, 4)) {
            std::fprintf(stderr, "FAIL: kv cache open\n");
            return 1;
        }
        const int n_rows = 20, width = 2 * 64;
        std::vector<float> ks((size_t) n_rows * width), vs((size_t) n_rows * width);
        std::mt19937 rnd(7);
        std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
        for (float& v : ks) v = ud(rnd);
        for (float& v : vs) v = ud(rnd);
        float *dks = nullptr, *dvs = nullptr;
        int32_t* dpos = nullptr;
        ck_dev(cudaMalloc(&dks, ks.size() * 4), "malloc ks");
        ck_dev(cudaMalloc(&dvs, vs.size() * 4), "malloc vs");
        ck_dev(cudaMalloc(&dpos, (size_t) n_rows * 4), "malloc pos");
        ck_dev(cudaMemcpy(dks, ks.data(), ks.size() * 4, cudaMemcpyHostToDevice), "upload ks");
        ck_dev(cudaMemcpy(dvs, vs.data(), vs.size() * 4, cudaMemcpyHostToDevice), "upload vs");
        std::vector<int32_t> pos(n_rows);
        for (int i = 0; i < n_rows; ++i) pos[(size_t) i] = i;
        ck_dev(cudaMemcpy(dpos, pos.data(), (size_t) n_rows * 4, cudaMemcpyHostToDevice),
               "upload pos");
        // b: ONE batched launch; a: the decode path's position-by-position launches
        gk::kv_write_batch(dks, dvs, (uint16_t*) b.k[0], (uint16_t*) b.v[0], dpos, width, width,
                           (int) b.rows[0], n_rows, nullptr);
        for (int i = 0; i < n_rows; ++i)
            gk::kv_write_batch(dks + (size_t) i * width, dvs + (size_t) i * width,
                               (uint16_t*) a.k[0], (uint16_t*) a.v[0], dpos + i, width, width,
                               (int) a.rows[0], 1, nullptr);
        ck_dev(cudaDeviceSynchronize(), "kv writes");
        std::vector<uint16_t> got_kb((size_t) b.rows[0] * width), got_vb(got_kb.size());
        std::vector<uint16_t> got_ka(got_kb.size()), got_va(got_kb.size());
        ck_dev(cudaMemcpy(got_kb.data(), b.k[0], got_kb.size() * 2, cudaMemcpyDeviceToHost),
               "download kb");
        ck_dev(cudaMemcpy(got_vb.data(), b.v[0], got_vb.size() * 2, cudaMemcpyDeviceToHost),
               "download vb");
        ck_dev(cudaMemcpy(got_ka.data(), a.k[0], got_ka.size() * 2, cudaMemcpyDeviceToHost),
               "download ka");
        ck_dev(cudaMemcpy(got_va.data(), a.v[0], got_va.size() * 2, cudaMemcpyDeviceToHost),
               "download va");
        // the host expectation: slot = pos % rows, the f32 row rounded to bf16 (g4_f2b)
        bool kv_ok = got_ka == got_kb && got_va == got_vb;
        for (int i = 0; i < n_rows && kv_ok; ++i) {
            const size_t slot = (size_t) (pos[(size_t) i] % b.rows[0]);
            for (int d = 0; d < width && kv_ok; ++d) {
                kv_ok &= got_kb[slot * (size_t) width + d] == f2b_host(ks[(size_t) i * width + d]);
                kv_ok &= got_vb[slot * (size_t) width + d] == f2b_host(vs[(size_t) i * width + d]);
            }
        }
        if (!kv_ok) {
            std::fprintf(stderr, "FAIL: kv_write slot mapping (batch vs per-position vs host)\n");
            ok = false;
        } else {
            std::printf("ok: kv_write batch == per-position == host bf16 (SWA ring, %d rows, "
                        "window %d)\n",
                        (int) b.rows[0], (int) g.sliding_window);
        }
        cudaFree(dks); cudaFree(dvs); cudaFree(dpos);
    }

    // --------------------------------------------------------------------------------------------
    // 5. attn_fwd_f32 at the chunk's contract vs the per-position decode call - SWA and full
    // --------------------------------------------------------------------------------------------
    {
        const int window = 16, extra = 4, ring = window + extra;
        const int nh = 2, nkv = 2, hd = 64, width = nkv * hd;
        const int pos0 = 8, n_tok = 8;
        const int n_written = pos0 + n_tok;   // positions 0..15 written, ring holds 20
        std::mt19937 rnd(11);
        std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
        std::vector<float> kc((size_t) ring * width), vc((size_t) ring * width);
        for (float& v : kc) v = ud(rnd);
        for (float& v : vc) v = ud(rnd);
        std::vector<float> q((size_t) n_tok * nh * hd);
        for (float& v : q) v = ud(rnd);
        // the cache stores bf16: both calls read the same rounded rows (kernel-vs-kernel compare)
        std::vector<uint16_t> kcb(kc.size()), vcb(vc.size());
        for (size_t i = 0; i < kc.size(); ++i) kcb[i] = f2b_host(kc[i]);
        for (size_t i = 0; i < vc.size(); ++i) vcb[i] = f2b_host(vc[i]);
        uint16_t *dkc = nullptr, *dvc = nullptr;
        float* dq = nullptr;
        int32_t* dpos = nullptr;
        ck_dev(cudaMalloc(&dkc, kcb.size() * 2), "malloc kc");
        ck_dev(cudaMalloc(&dvc, vcb.size() * 2), "malloc vc");
        ck_dev(cudaMalloc(&dq, q.size() * 4), "malloc q");
        ck_dev(cudaMalloc(&dpos, (size_t) n_tok * 4), "malloc pos");
        ck_dev(cudaMemcpy(dkc, kcb.data(), kcb.size() * 2, cudaMemcpyHostToDevice), "upload kc");
        ck_dev(cudaMemcpy(dvc, vcb.data(), vcb.size() * 2, cudaMemcpyHostToDevice), "upload vc");
        ck_dev(cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice), "upload q");
        std::vector<int32_t> pos((size_t) n_tok);
        for (int t = 0; t < n_tok; ++t) pos[(size_t) t] = pos0 + t;
        ck_dev(cudaMemcpy(dpos, pos.data(), (size_t) n_tok * 4, cudaMemcpyHostToDevice),
               "upload pos");
        float *dob = nullptr, *dos = nullptr;
        ck_dev(cudaMalloc(&dob, (size_t) n_tok * nh * hd * 4), "malloc out batch");
        ck_dev(cudaMalloc(&dos, (size_t) n_tok * nh * hd * 4), "malloc out single");
        // the batch call: kv_start 0, n_kv up to the chunk's last position, ring = rows
        gk::attn_fwd_f32(dq, dkc, dvc, dob, dpos, n_tok * nh, n_written, nh, nkv, hd, window, 0,
                         ring, nullptr);
        ck_dev(cudaDeviceSynchronize(), "attn batch");
        // the reference: the decode path's per-position call (attn_args' shape)
        for (int t = 0; t < n_tok; ++t) {
            const int p = pos0 + t;
            const int kv_start = p - window + 1 > 0 ? p - window + 1 : 0;
            const int n_kv = p + 1 < window ? p + 1 : window;
            gk::attn_fwd_f32(dq + (size_t) t * nh * hd, dkc, dvc, dos + (size_t) t * nh * hd,
                             dpos + t, nh, n_kv, nh, nkv, hd, window, kv_start, ring, nullptr);
        }
        ck_dev(cudaDeviceSynchronize(), "attn single");
        std::vector<float> ref((size_t) n_tok * nh * hd);
        ck_dev(cudaMemcpy(ref.data(), dos, ref.size() * 4, cudaMemcpyDeviceToHost),
               "download attn single");
        if (!bitwise_eq(dob, ref, (int64_t) n_tok * nh * hd)) {
            std::fprintf(stderr, "FAIL: attn_fwd_f32 chunk contract vs per-position (SWA)\n");
            ok = false;
        } else {
            std::printf("ok: attn_fwd_f32 chunk == per-position (SWA window %d, ring %d)\n", window,
                        ring);
        }
        // the full-layer case: window 0, ring 0, the linear cache
        gk::attn_fwd_f32(dq, dkc, dvc, dob, dpos, n_tok * nh, n_written, nh, nkv, hd, 0, 0, 0,
                         nullptr);
        ck_dev(cudaDeviceSynchronize(), "attn batch full");
        for (int t = 0; t < n_tok; ++t)
            gk::attn_fwd_f32(dq + (size_t) t * nh * hd, dkc, dvc, dos + (size_t) t * nh * hd,
                             dpos + t, nh, t + 1 + pos0, nh, nkv, hd, 0, 0, 0, nullptr);
        ck_dev(cudaDeviceSynchronize(), "attn single full");
        ck_dev(cudaMemcpy(ref.data(), dos, ref.size() * 4, cudaMemcpyDeviceToHost),
               "download attn single full");
        if (!bitwise_eq(dob, ref, (int64_t) n_tok * nh * hd)) {
            std::fprintf(stderr, "FAIL: attn_fwd_f32 chunk contract vs per-position (full)\n");
            ok = false;
        } else {
            std::printf("ok: attn_fwd_f32 chunk == per-position (full history)\n");
        }
        cudaFree(dkc); cudaFree(dvc); cudaFree(dq); cudaFree(dpos); cudaFree(dob); cudaFree(dos);
    }

    if (!ok) {
        std::fprintf(stderr, "batch_test: FAILURES\n");
        return 1;
    }
    std::printf("batch_test: all batched-prefill kernels bitwise-equal to the single-token path\n");
    return 0;
}
