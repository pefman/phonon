// Phase-0 gate kernel — proves the toolchain reaches the RTX 5080 (sm_120).
//
// Each element maps  x -> 2x + 1  in place. The Rust test in src/lib.rs
// launches it through `phonon_hello_inplace` and checks every value.
//
// The `<<<>>>` launch stubs nvcc generates are C++ (they reference
// __cxa_guard_abort / __gxx_personality_v0), so build.rs links libstdc++
// alongside cudart when rustc links the archive.

#include <cuda_runtime.h>

namespace {

__global__ void hello_kernel(float* buf, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        buf[i] = 2.0f * buf[i] + 1.0f;
    }
}

}  // namespace

extern "C" int phonon_hello_inplace(float* buf, int n) {
    if (buf == nullptr || n <= 0) {
        return 1;  // cudaErrorInvalidValue
    }

    const size_t bytes = sizeof(float) * static_cast<size_t>(n);

    float* dev = nullptr;
    cudaError_t err = cudaMalloc(&dev, bytes);
    if (err != cudaSuccess) return static_cast<int>(err);

    err = cudaMemcpy(dev, buf, bytes, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) {
        const int block = 256;
        const int grid = (n + block - 1) / block;
        hello_kernel<<<grid, block>>>(dev, n);
        err = cudaGetLastError();
    }
    if (err == cudaSuccess) {
        err = cudaDeviceSynchronize();  // surface async kernel errors
    }
    if (err == cudaSuccess) {
        err = cudaMemcpy(buf, dev, bytes, cudaMemcpyDeviceToHost);
    }

    cudaFree(dev);
    return static_cast<int>(err);
}
