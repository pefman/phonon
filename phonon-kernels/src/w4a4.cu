// W4A4 NVFP4 expert dot-product kernel for sm_120 (phase 2 v0.2.0).
//
// Computes y[n] = (input_scale * scale2) * sum_{g=0..k16-1} (
//     e4m3(act_scales[g]) * e4m3(untiled_w_scales[n, g]) *
//     sum_{i=0..15} e2m1(act_codes[g*16+i]) * e2m1(w_codes[n, g*16+i])
// )
//
// Scale tiling matches phonon-codecs::nvfp4::tile_scales (128x4 grid,
// row-major within tiles, out_cols = ceil(k16/4)*4).

#include <cuda_runtime.h>
#include <stdint.h>
#include <stddef.h>

namespace {

__device__ __forceinline__ float d_e2m1(uint8_t nibble) {
    static constexpr float MAG[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float v = MAG[nibble & 7u];
    return (nibble & 8u) ? -v : v;
}

__device__ __forceinline__ float d_e4m3(uint8_t b) {
    int sign = (b >> 7) & 1;
    int exp = (b >> 3) & 0xF;
    int man = b & 0x7;
    if (exp == 0xF && man == 0x7) {
        return __int_as_float(0x7FC00000); // NaN
    }
    float val;
    if (exp == 0) {
        val = ldexpf(static_cast<float>(man), -9);
    } else {
        val = ldexpf(1.0f + static_cast<float>(man) * 0.125f, exp - 7);
    }
    return sign ? -val : val;
}

// One block per output row n; threads stride over groups g in [0, k16).
__global__ void w4a4_expert_kernel(
    const uint8_t* __restrict__ act_codes,
    const uint8_t* __restrict__ act_scales,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_scales_tiled,
    float* __restrict__ out,
    int n,
    int k16,
    int out_cols,
    float alpha
) {
    const int row = blockIdx.x;
    if (row >= n) return;

    const int k2 = k16 * 8;
    const uint8_t* w_row = w_codes + static_cast<size_t>(row) * k2;
    const uint8_t* ws_row = w_scales_tiled + static_cast<size_t>(row) * out_cols;

    float acc = 0.0f;
    for (int g = threadIdx.x; g < k16; g += blockDim.x) {
        float sa = d_e4m3(act_scales[g]);
        float sw = d_e4m3(ws_row[g]);
        float gdot = 0.0f;
        const int base = g * 8;
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            uint8_t ab = act_codes[base + b];
            uint8_t wb = w_row[base + b];
            gdot += d_e2m1(ab & 0x0Fu) * d_e2m1(wb & 0x0Fu);
            gdot += d_e2m1((ab >> 4) & 0x0Fu) * d_e2m1((wb >> 4) & 0x0Fu);
        }
        acc += gdot * (sa * sw);
    }

    // Block reduction in shared memory (blockDim.x <= 256).
    __shared__ float smem[256];
    smem[threadIdx.x] = acc;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            smem[threadIdx.x] += smem[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        out[row] = smem[0] * alpha;
    }
}

} // namespace

extern "C" int phonon_w4a4_expert_host(
    const uint8_t* act_codes,
    const uint8_t* act_scales,
    const uint8_t* w_codes,
    size_t w_codes_len,
    const uint8_t* w_scales_tiled,
    size_t w_scales_len,
    float* out,
    int n,
    int k16,
    float alpha
) {
    if (!act_codes || !act_scales || !w_codes || !w_scales_tiled || !out || n <= 0 || k16 <= 0) {
        return 1;
    }
    const size_t act_codes_bytes = static_cast<size_t>(k16) * 8;
    const size_t act_scales_bytes = static_cast<size_t>(k16);
    const size_t out_bytes = static_cast<size_t>(n) * sizeof(float);
    const int out_cols = ((k16 + 3) / 4) * 4;

    uint8_t *d_ac = nullptr, *d_as = nullptr, *d_wc = nullptr, *d_ws = nullptr;
    float* d_out = nullptr;
    cudaError_t err = cudaMalloc(&d_ac, act_codes_bytes);
    if (err == cudaSuccess) err = cudaMalloc(&d_as, act_scales_bytes);
    if (err == cudaSuccess) err = cudaMalloc(&d_wc, w_codes_len);
    if (err == cudaSuccess) err = cudaMalloc(&d_ws, w_scales_len);
    if (err == cudaSuccess) err = cudaMalloc(&d_out, out_bytes);

    if (err == cudaSuccess) err = cudaMemcpy(d_ac, act_codes, act_codes_bytes, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = cudaMemcpy(d_as, act_scales, act_scales_bytes, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = cudaMemcpy(d_wc, w_codes, w_codes_len, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = cudaMemcpy(d_ws, w_scales_tiled, w_scales_len, cudaMemcpyHostToDevice);

    if (err == cudaSuccess) {
        int threads = 128;
        if (k16 <= 32) threads = 32;
        else if (k16 <= 64) threads = 64;
        w4a4_expert_kernel<<<n, threads>>>(d_ac, d_as, d_wc, d_ws, d_out, n, k16, out_cols, alpha);
        err = cudaGetLastError();
    }
    if (err == cudaSuccess) err = cudaDeviceSynchronize();
    if (err == cudaSuccess) err = cudaMemcpy(out, d_out, out_bytes, cudaMemcpyDeviceToHost);

    if (d_ac) cudaFree(d_ac);
    if (d_as) cudaFree(d_as);
    if (d_wc) cudaFree(d_wc);
    if (d_ws) cudaFree(d_ws);
    if (d_out) cudaFree(d_out);
    return static_cast<int>(err);
}
