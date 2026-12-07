// src/kernels/cuda/lora.cu - see include/strata/kernels/lora.hpp.
#include "strata/kernels/lora.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstring>
#include <vector>

namespace strata::kernels {
namespace {

constexpr int THREADS = 256;
constexpr int NWARP = THREADS / 32;

Lora g_lora;   // the description; its device pointers are the uploading device's
// the tables on every device that holds them (a layer split applies the adapter on several)
constexpr int kDevices = 64;
struct DevTables {
    uint16_t* a = nullptr;
    uint16_t* b = nullptr;
    float* z = nullptr;
};
DevTables g_dev[kDevices];
std::vector<uint16_t> g_a_host, g_b_host;   // the host copies the tables are (re)uploaded from

int cur_device() {
    int d = 0;
    if (cudaGetDevice(&d) != cudaSuccess || d < 0 || d >= kDevices) d = 0;
    return d;
}

bool upload_here(std::string& err) {
    DevTables& t = g_dev[cur_device()];
    if (t.a != nullptr) return true;
    const size_t a_bytes = g_a_host.size() * sizeof(uint16_t), b_bytes = g_b_host.size() * sizeof(uint16_t);
    const size_t z_bytes = (size_t) kWindowMaxT * (size_t) g_lora.rank * sizeof(float);
    if (cudaMalloc(&t.a, a_bytes) != cudaSuccess || cudaMalloc(&t.b, b_bytes) != cudaSuccess ||
        cudaMalloc(&t.z, z_bytes) != cudaSuccess || cudaMemcpy(t.a, g_a_host.data(), a_bytes, cudaMemcpyHostToDevice) !=
            cudaSuccess ||
        cudaMemcpy(t.b, g_b_host.data(), b_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        if (t.a) cudaFree(t.a);
        if (t.b) cudaFree(t.b);
        if (t.z) cudaFree(t.z);
        t = DevTables{};
        err = "lora: the device upload failed";
        return false;
    }
    return true;
}

__device__ __forceinline__ float f16(uint16_t x) { return __half2float(__ushort_as_half(x)); }

// z[r, j] = scale * sum_k mixed[r, k] * A[k, j].  One block per row; A's own order ([j][k], k contiguous)
// makes every j a contiguous dot product of n_embd.  The block reduce is a warp shuffle plus the 8 warp
// partials; rank is small (37 for the shipped adapter), so the j loop is the kernel's whole cost.
__global__ void lora_z_kernel(const float* __restrict__ mixed, int64_t mixed_ld, const uint16_t* __restrict__ a,
                              float* __restrict__ z, int64_t n_embd, int64_t rank, float scale) {
    const int64_t r = blockIdx.x;
    __shared__ float s_red[NWARP];
    const float* m = mixed + (size_t) r * mixed_ld;
    for (int64_t j = 0; j < rank; ++j) {
        const uint16_t* aj = a + (size_t) j * n_embd;
        float acc = 0.0f;
        for (int64_t k = threadIdx.x; k < n_embd; k += THREADS) acc = fmaf(m[k], f16(aj[k]), acc);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
        if ((threadIdx.x & 31) == 0) s_red[threadIdx.x >> 5] = acc;
        __syncthreads();
        if (threadIdx.x < 32) {
            float v = threadIdx.x < NWARP ? s_red[threadIdx.x] : 0.0f;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
            if (threadIdx.x == 0) z[(size_t) r * rank + j] = v * scale;
        }
        __syncthreads();   // s_red is reused by the next j
    }
}

// logits[r, v] += sum_j z[r, j] * B[j, v].  One thread per vocab entry; B's own order ([v][j], j contiguous)
// makes each thread read rank consecutive F16 values.  The whole of B (18 MiB for the shipped adapter) is
// read once per launch, for every row of the window.
__global__ void lora_add_kernel(const float* __restrict__ z, const uint16_t* __restrict__ b,
                                float* __restrict__ logits, int64_t n_vocab, int64_t rank, int64_t logits_ld) {
    const int64_t r = blockIdx.y;
    const int64_t v = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= n_vocab) return;
    const float* zr = z + (size_t) r * rank;
    const uint16_t* bv = b + (size_t) v * rank;
    float acc = 0.0f;
    for (int64_t j = 0; j < rank; ++j) acc = fmaf(zr[j], f16(bv[j]), acc);
    logits[(size_t) r * logits_ld + v] += acc;
}

}  // namespace

const Lora& lora() { return g_lora; }

bool lora_loaded() { return g_lora.loaded(); }

bool lora_upload(const uint16_t* a, const uint16_t* b, int64_t n_embd, int64_t rank, int64_t n_vocab, float scale,
                 std::string& err) {
    if (g_lora.loaded()) {
        err = "lora: an adapter is already loaded (the engine applies one)";
        return false;
    }
    if (a == nullptr || b == nullptr || n_embd < 1 || rank < 1 || n_vocab < 1) {
        err = "lora: bad shapes";
        return false;
    }
    if (!std::isfinite(scale)) {
        err = "lora: the scale is not finite";
        return false;
    }
    g_a_host.assign(a, a + (size_t) n_embd * (size_t) rank);
    g_b_host.assign(b, b + (size_t) rank * (size_t) n_vocab);
    g_lora = Lora{};
    g_lora.n_embd = n_embd;
    g_lora.rank = rank;
    g_lora.n_vocab = n_vocab;
    g_lora.scale = scale;
    int prev = 0;   // a fresh adapter replaces whatever a previous one held on every device
    cudaGetDevice(&prev);
    for (int d = 0; d < kDevices; ++d) {
        if (g_dev[d].a == nullptr) continue;
        cudaSetDevice(d);
        cudaDeviceSynchronize();
        cudaFree(g_dev[d].a);
        cudaFree(g_dev[d].b);
        cudaFree(g_dev[d].z);
        g_dev[d] = DevTables{};
    }
    cudaSetDevice(prev);
    if (!upload_here(err)) return false;
    const DevTables& t = g_dev[cur_device()];
    g_lora.a = t.a;
    g_lora.b = t.b;
    g_lora.z = t.z;
    return true;
}

bool lora_replicate(std::string& err) { return !g_lora.loaded() || upload_here(err); }

bool lora_apply(const float* mixed, float* logits, int T, int64_t mixed_ld, int64_t logits_ld, void* stream,
                std::string& err) {
    if (!g_lora.loaded() || T < 1) return true;
    if (T > kWindowMaxT) {
        err = "lora_apply: more rows than the scratch holds";
        return false;
    }
    const DevTables& t = g_dev[cur_device()];
    if (t.a == nullptr) {
        err = "lora_apply: the adapter is not on this device (lora_replicate)";
        return false;
    }
    const dim3 zg((unsigned) T);
    lora_z_kernel<<<zg, THREADS, 0, (cudaStream_t) stream>>>(mixed, mixed_ld, t.a, t.z, g_lora.n_embd, g_lora.rank,
                                                             g_lora.scale);
    if (cudaPeekAtLastError() != cudaSuccess) {
        err = "lora_apply: the z launch failed";
        return false;
    }
    const dim3 ag((unsigned) ((g_lora.n_vocab + THREADS - 1) / THREADS), (unsigned) T);
    lora_add_kernel<<<ag, THREADS, 0, (cudaStream_t) stream>>>(t.z, t.b, logits, g_lora.n_vocab, g_lora.rank,
                                                               logits_ld);
    if (cudaPeekAtLastError() != cudaSuccess) {
        err = "lora_apply: the add launch failed";
        return false;
    }
    return true;
}

}  // namespace strata::kernels
