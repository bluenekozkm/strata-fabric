// tests/core/cuda_stub/cuda.h - the driver-API types expert_cache.cpp's VMM probe needs (the functions come
// through the runtime's entry points, which the stub answers with a failing probe: the VRAM cache says no and
// every path falls back, which is what the CPU-only tests run).
#pragma once

#include <cstdint>
#include <cstddef>

typedef int CUresult;
#define CUDA_SUCCESS 0
#define CUDA_ERROR_INVALID_VALUE 1

typedef uint64_t CUdeviceptr;
typedef int CUdevice;
typedef int CUdevice_attribute;
#define CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED 112

typedef unsigned long long CUmemGenericAllocationHandle;

enum CUmemAllocationType { CU_MEM_ALLOCATION_TYPE_INVALID = 0, CU_MEM_ALLOCATION_TYPE_PINNED = 1 };
enum CUmemLocationType { CU_MEM_LOCATION_TYPE_INVALID = 0, CU_MEM_LOCATION_TYPE_DEVICE = 1 };
enum CUmemAccess { CU_MEM_ACCESS_FLAGS_PROT_READWRITE = 3 };
enum CUmemAllocationGranularity_flags {
    CU_MEM_ALLOC_GRANULARITY_RECOMMENDED = 0,
    CU_MEM_ALLOC_GRANULARITY_MINIMUM = 1,
    CU_MEM_ALLOC_GRANULARITY_MAXIMUM = 2,
};

typedef struct {
    int type;
    struct { int type; int id; } location;
    struct { size_t width, height; } win;
    unsigned char compression;
    unsigned char gpuDirectRDMAPrimary;
    unsigned char usage;
    unsigned char reserved[13];
} CUmemAllocationProp;

typedef struct {
    CUdeviceptr ptr;
    size_t bytes;
    struct { int type; int id; } location;
    unsigned int flags;
} CUmemAccessDesc;

#define CUDAAPI

// the driver-API entry points vmm.cpp and expert_cache.cpp resolve through the runtime: declared here so the
// decltype(&...) references compile; the stub's resolver below answers "not available", so every VMM path
// falls back to plain host memory (which is what the CPU-only tests run)
CUresult cuDeviceGetAttribute(int* pi, CUdevice_attribute attrib, CUdevice dev);
CUresult cuMemGetAllocationGranularity(size_t* granularity, const CUmemAllocationProp* prop,
                                       CUmemAllocationGranularity_flags option);
CUresult cuMemAddressReserve(CUdeviceptr* ptr, size_t size, size_t alignment, CUdeviceptr addr,
                             unsigned long long flags);
CUresult cuMemAddressFree(CUdeviceptr ptr, size_t size);
CUresult cuMemCreate(CUmemGenericAllocationHandle* handle, size_t size, const CUmemAllocationProp* prop,
                     unsigned long long flags);
CUresult cuMemRelease(CUmemGenericAllocationHandle handle);
CUresult cuMemMap(CUdeviceptr ptr, size_t size, size_t offset, CUmemGenericAllocationHandle handle,
                  unsigned long long flags);
CUresult cuMemUnmap(CUdeviceptr ptr, size_t size);
CUresult cuMemSetAccess(CUdeviceptr ptr, size_t size, const CUmemAccessDesc* desc, size_t count);
