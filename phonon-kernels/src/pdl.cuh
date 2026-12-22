#pragma once
#include <cuda_runtime.h>

// Thin Programmatic Dependent Launch (PDL) helpers for sm_90+ / sm_120.
__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif
}

template <typename Kernel, typename... Args>
inline cudaError_t launch_pdl(
    Kernel kernel,
    dim3 grid,
    dim3 block,
    size_t smem_bytes,
    cudaStream_t stream,
    Args... args
) {
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;

    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem_bytes;
    cfg.stream = stream;
    cfg.attrs = attr;
    cfg.numAttrs = 1;

    return cudaLaunchKernelEx(&cfg, kernel, args...);
}
