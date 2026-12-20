// Device memory helpers (cudaMalloc / cudaFree / cudaMemcpy / sync).
#include <cuda_runtime.h>
#include <stddef.h>

extern "C" int phonon_cuda_malloc(void** out, size_t bytes) {
    if (out == nullptr) return 1;
    *out = nullptr;
    if (bytes == 0) return 0;
    return static_cast<int>(cudaMalloc(out, bytes));
}

extern "C" int phonon_cuda_free(void* ptr) {
    if (ptr == nullptr) return 0;
    return static_cast<int>(cudaFree(ptr));
}

extern "C" int phonon_cuda_memcpy_h2d(void* dst, const void* src, size_t bytes) {
    if (bytes == 0) return 0;
    if (dst == nullptr || src == nullptr) return 1;
    return static_cast<int>(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice));
}

extern "C" int phonon_cuda_memcpy_d2h(void* dst, const void* src, size_t bytes) {
    if (bytes == 0) return 0;
    if (dst == nullptr || src == nullptr) return 1;
    return static_cast<int>(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost));
}

extern "C" int phonon_cuda_sync() {
    return static_cast<int>(cudaDeviceSynchronize());
}
