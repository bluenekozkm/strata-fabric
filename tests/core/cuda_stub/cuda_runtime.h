// tests/core/cuda_stub/cuda_runtime.h - the CUDA runtime as plain host memory, for the CPU-only tests that
// link the engine's loaders (sfarbic_test).  Every call the loaders make is answered here: pinned host
// allocations become malloc, device copies become memcpy, the device is one 0 with plenty of memory.  The
// GPU paths (kernels, peer tiers, the VRAM cache's fill) are never run by these tests; they only need the
// symbols to resolve and the host-side bookkeeping to behave.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#define CUDART_VERSION 12050
#define CUDART_VERSION_MAJOR 12

typedef int cudaError_t;
enum {
    cudaSuccess = 0,
    cudaErrorMemoryAllocation = 1,
    cudaErrorNotReady = 600,
    cudaErrorPeerAccessAlreadyEnabled = 706,
    cudaErrorInvalidValue = 1,
};

enum cudaMemcpyKind {
    cudaMemcpyHostToHost = 0,
    cudaMemcpyHostToDevice = 1,
    cudaMemcpyDeviceToHost = 2,
    cudaMemcpyDeviceToDevice = 3,
    cudaMemcpyDefault = 4,
};

enum {
    cudaHostAllocDefault = 0,
    cudaHostAllocPortable = 1,
    cudaHostAllocMapped = 2,
    cudaHostAllocWriteCombined = 4,
};

enum {
    cudaHostRegisterDefault = 0,
    cudaHostRegisterPortable = 1,
    cudaHostRegisterMapped = 2,
    cudaHostRegisterReadOnly = 4,
};

enum {
    cudaStreamDefault = 0,
    cudaStreamNonBlocking = 1,
};

enum {
    cudaEventDefault = 0,
    cudaEventBlockingSync = 1,
    cudaEventDisableTiming = 2,
    cudaEventInterprocess = 4,
};

enum {
    cudaDeviceMapHost = 4,
    cudaDeviceScheduleSpin = 1,
    cudaDeviceScheduleBlockingSync = 4,
};

enum cudaDeviceAttribute {
    cudaDevAttrMaxSharedMemoryPerBlockOptin = 97,
    cudaDevAttrMultiProcessorCount = 16,
    cudaDevAttrClockRate = 13,
    cudaDevAttrMemoryClockRate = 36,
    cudaDevAttrGlobalMemoryBusWidth = 37,
    cudaDevAttrComputeCapabilityMajor = 53,
    cudaDevAttrComputeCapabilityMinor = 54,
    cudaDevAttrIntegrated = 13,
    cudaDevAttrMemoryPoolsSupported = 117,
};

enum cudaDriverEntryPointQueryResult {
    cudaDriverEntryPointError = 0,
    cudaDriverEntryPointSuccess = 1,
};

enum cudaDeviceBlockingSync { cudaDeviceBlockingSyncFlag = 0 };

typedef struct CUstream_st* cudaStream_t;
typedef struct CUevent_st* cudaEvent_t;

typedef struct cudaDeviceProp {
    char name[256];
    char gcnArchName[256];   // the HIP builds read this; the stub says neither gfx family
    size_t totalGlobalMem;
    size_t sharedMemPerBlock;
    size_t sharedMemPerBlockOptin;
    size_t sharedMemPerMultiprocessor;
    size_t regsPerBlock;
    size_t memPitch;
    int maxThreadsPerBlock;
    int maxThreadsDim[3];
    int maxGridSize[3];
    int clockRate;
    int memoryClockRate;
    int globalMemoryBusWidth;
    int multiProcessorCount;
    int l2CacheSize;
    int persistingL2CacheMaxSize;
    int major;
    int minor;
    int integrated;
    int canUseHostPointerForRegisteredMem;
    unsigned long long totalConstMem;
    int warpSize;
    int computeMode;
} cudaDeviceProp;

typedef void (*cudaHostFn_t)(void*);

// ---- the runtime, answered with plain memory --------------------------------------------------------

inline cudaError_t cudaHostAlloc(void** p, size_t n, unsigned int flags) {
    (void) flags;
    void* m = std::malloc(n ? n : 1);
    if (m == nullptr) return cudaErrorMemoryAllocation;
    *p = m;
    return cudaSuccess;
}
inline cudaError_t cudaFreeHost(void* p) { std::free(p); return cudaSuccess; }
template <class T> inline cudaError_t cudaMalloc(T** p, size_t n) {
    void* m = std::malloc(n ? n : 1);
    if (m == nullptr) return cudaErrorMemoryAllocation;
    *p = (T*) m;
    return cudaSuccess;
}
inline cudaError_t cudaFree(void* p) { std::free(p); return cudaSuccess; }
inline cudaError_t cudaMemcpy(void* dst, const void* src, size_t n, cudaMemcpyKind) {
    std::memcpy(dst, src, n);
    return cudaSuccess;
}
inline cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t n, cudaMemcpyKind, cudaStream_t) {
    std::memcpy(dst, src, n);
    return cudaSuccess;
}
inline cudaError_t cudaMemcpyPeer(void* dst, int, const void* src, int, size_t n) {
    std::memcpy(dst, src, n);
    return cudaSuccess;
}
inline cudaError_t cudaMemcpyPeerAsync(void* dst, int, const void* src, int, size_t n, cudaStream_t) {
    std::memcpy(dst, src, n);
    return cudaSuccess;
}
inline cudaError_t cudaMemset(void* p, int v, size_t n) { std::memset(p, v, n); return cudaSuccess; }
inline cudaError_t cudaMemsetAsync(void* p, int v, size_t n, cudaStream_t) { std::memset(p, v, n); return cudaSuccess; }
inline cudaError_t cudaMemGetInfo(size_t* free_b, size_t* total_b) {
    *free_b = (size_t) 64 << 30;
    *total_b = (size_t) 64 << 30;
    return cudaSuccess;
}
inline cudaError_t cudaDeviceSynchronize() { return cudaSuccess; }
inline cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaStreamQuery(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s, unsigned int) { *s = (cudaStream_t) 1; return cudaSuccess; }
inline cudaError_t cudaStreamCreate(cudaStream_t* s) { return cudaStreamCreateWithFlags(s, cudaStreamDefault); }
inline cudaError_t cudaStreamDestroy(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned int = 0) { return cudaSuccess; }
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t* e, unsigned int) { *e = (cudaEvent_t) 1; return cudaSuccess; }
inline cudaError_t cudaEventDestroy(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaEventQuery(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaEventSynchronize(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaGetDevice(int* d) { *d = 0; return cudaSuccess; }
inline cudaError_t cudaSetDevice(int) { return cudaSuccess; }
inline cudaError_t cudaGetDeviceCount(int* n) { *n = 1; return cudaSuccess; }
inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp* p, int) {
    std::memset(p, 0, sizeof *p);
    std::snprintf(p->name, sizeof p->name, "strata cpu stub");
    p->totalGlobalMem = (size_t) 64 << 30;
    p->sharedMemPerBlock = 49152;
    p->sharedMemPerBlockOptin = 101376;
    p->regsPerBlock = 65536;
    p->maxThreadsPerBlock = 1024;
    p->multiProcessorCount = 80;
    p->l2CacheSize = 32 << 20;
    p->warpSize = 32;
    p->major = 9;
    p->minor = 0;
    p->integrated = 0;
    return cudaSuccess;
}
inline const char* cudaGetErrorString(cudaError_t) { return "stub"; }
inline const char* cudaGetErrorName(cudaError_t) { return "cudaSuccess"; }
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline void cudaPeekAtLastError() {}
inline cudaError_t cudaHostGetDevicePointer(void** dp, void* p, unsigned int = 0) { *dp = p; return cudaSuccess; }
inline cudaError_t cudaHostRegister(void* p, size_t, unsigned int) { (void) p; return cudaSuccess; }
inline cudaError_t cudaHostUnregister(void*) { return cudaSuccess; }
inline cudaError_t cudaDeviceCanAccessPeer(int* can, int, int) { *can = 0; return cudaSuccess; }
inline cudaError_t cudaDeviceEnablePeerAccess(int, unsigned int = 0) { return cudaErrorPeerAccessAlreadyEnabled; }
inline cudaError_t cudaDeviceDisablePeerAccess(int) { return cudaSuccess; }
inline cudaError_t cudaDeviceGetAttribute(int* v, cudaDeviceAttribute, int) { *v = 1; return cudaSuccess; }
inline cudaError_t cudaLaunchHostFunc(cudaStream_t, cudaHostFn_t fn, void* u) { fn(u); return cudaSuccess; }
inline cudaError_t cudaInitDevice(int, unsigned int, int) { return cudaSuccess; }
inline cudaError_t cudaGetDriverEntryPoint(const char*, void** p, unsigned long long, cudaDriverEntryPointQueryResult* q) {
    // the VMM entry points the VRAM cache and vmm.cpp probe: answered with "not available", so the VMM says no
    // and every path falls back to plain host memory (the tests never need the device heap)
    *p = nullptr;
    *q = cudaDriverEntryPointError;
    return cudaErrorInvalidValue;
}
inline cudaError_t cudaGetDriverEntryPointByVersion(const char*, void** p, int, unsigned long long,
                                                    cudaDriverEntryPointQueryResult* q) {
    return cudaGetDriverEntryPoint("", p, 0, q);
}
enum { cudaEnableDefault = 0 };
