// Dense CUDA kernels for sm_120 (phase 2 task 7).
//
// Hand-written CUDA (no cuBLAS in the hot path, PLAN.md §2 Q1).
// Includes f32 GEMM, resident-VRAM BF16-weight linear projection,
// GemmaRMSNorm (1 + w), and SiLU-mul.

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>
#include <stddef.h>

namespace {

// C[m, n] = A[m, k] @ B[n, k]^T (f32)
__global__ void gemm_f32_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ c,
    int m, int n, int k
) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= m || col >= n) return;
    const float* a_row = a + static_cast<size_t>(row) * k;
    const float* b_row = b + static_cast<size_t>(col) * k;
    float acc = 0.0f;
    for (int i = 0; i < k; ++i) {
        acc += a_row[i] * b_row[i];
    }
    c[static_cast<size_t>(row) * n + col] = acc;
}

// Resident-VRAM BF16-weight linear: C[m, n] = A_f32[m, k] @ B_bf16[n, k]^T
// One block per (row, col) for small M (decode/short prefill), warp/block reduction over K.
__global__ void linear_bf16_w_kernel(
    const float* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    float* __restrict__ c,
    int m, int n, int k
) {
    const int col = blockIdx.x;
    const int row = blockIdx.y;
    if (row >= m || col >= n) return;
    const float* a_row = a + static_cast<size_t>(row) * k;
    const __nv_bfloat16* b_row = b + static_cast<size_t>(col) * k;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < k; i += blockDim.x) {
        acc += a_row[i] * __bfloat162float(b_row[i]);
    }
    __shared__ float smem[256];
    smem[threadIdx.x] = acc;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        c[static_cast<size_t>(row) * n + col] = smem[0];
    }
}

// GemmaRMSNorm: out[r, i] = x[r, i] * rsqrt(mean(x[r]^2) + eps) * (1.0 + w[i])
__global__ void gemma_rmsnorm_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int rows, int dim, float eps
) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const float* xr = x + static_cast<size_t>(row) * dim;
    float* orow = out + static_cast<size_t>(row) * dim;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = xr[i];
        sum_sq += v * v;
    }
    __shared__ float smem[256];
    smem[threadIdx.x] = sum_sq;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
        __syncthreads();
    }
    const float inv_rms = rsqrtf(smem[0] / static_cast<float>(dim) + eps);
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        orow[i] = xr[i] * inv_rms * (1.0f + w[i]);
    }
}

// SiLU(gate) * up
__global__ void silu_mul_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int n
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        float s = g / (1.0f + expf(-g));
        out[i] = s * up[i];
    }
}

} // namespace

extern "C" int phonon_gemm_f32_host(
    const float* a, const float* b, float* c, int m, int n, int k
) {
    if (!a || !b || !c || m <= 0 || n <= 0 || k <= 0) return 1;
    const size_t sa = static_cast<size_t>(m) * k * sizeof(float);
    const size_t sb = static_cast<size_t>(n) * k * sizeof(float);
    const size_t sc = static_cast<size_t>(m) * n * sizeof(float);
    float *da = nullptr, *db = nullptr, *dc = nullptr;
    cudaError_t err = cudaMalloc(&da, sa);
    if (err == cudaSuccess) err = cudaMalloc(&db, sb);
    if (err == cudaSuccess) err = cudaMalloc(&dc, sc);
    if (err == cudaSuccess) err = cudaMemcpy(da, a, sa, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = cudaMemcpy(db, b, sb, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) {
        dim3 block(16, 16);
        dim3 grid((n + 15) / 16, (m + 15) / 16);
        gemm_f32_kernel<<<grid, block>>>(da, db, dc, m, n, k);
        err = cudaGetLastError();
    }
    if (err == cudaSuccess) err = cudaDeviceSynchronize();
    if (err == cudaSuccess) err = cudaMemcpy(c, dc, sc, cudaMemcpyDeviceToHost);
    if (da) cudaFree(da);
    if (db) cudaFree(db);
    if (dc) cudaFree(dc);
    return static_cast<int>(err);
}

extern "C" int phonon_linear_bf16_w_dev(
    const float* a_dev, const void* b_bf16_dev, float* c_dev, int m, int n, int k
) {
    if (!a_dev || !b_bf16_dev || !c_dev || m <= 0 || n <= 0 || k <= 0) return 1;
    int threads = (k >= 256) ? 256 : ((k >= 128) ? 128 : 64);
    dim3 grid(n, m);
    linear_bf16_w_kernel<<<grid, threads>>>(
        a_dev, static_cast<const __nv_bfloat16*>(b_bf16_dev), c_dev, m, n, k
    );
    cudaError_t err = cudaGetLastError();
    if (err == cudaSuccess) err = cudaDeviceSynchronize();
    return static_cast<int>(err);
}

extern "C" int phonon_gemma_rmsnorm_host(
    const float* x, const float* w, float* out, int rows, int dim, float eps
) {
    if (!x || !w || !out || rows <= 0 || dim <= 0) return 1;
    const size_t sx = static_cast<size_t>(rows) * dim * sizeof(float);
    const size_t sw = static_cast<size_t>(dim) * sizeof(float);
    float *dx = nullptr, *dw = nullptr, *dout = nullptr;
    cudaError_t err = cudaMalloc(&dx, sx);
    if (err == cudaSuccess) err = cudaMalloc(&dw, sw);
    if (err == cudaSuccess) err = cudaMalloc(&dout, sx);
    if (err == cudaSuccess) err = cudaMemcpy(dx, x, sx, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = cudaMemcpy(dw, w, sw, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) {
        int threads = (dim >= 256) ? 256 : ((dim >= 64) ? 64 : 32);
        gemma_rmsnorm_kernel<<<rows, threads>>>(dx, dw, dout, rows, dim, eps);
        err = cudaGetLastError();
    }
    if (err == cudaSuccess) err = cudaDeviceSynchronize();
    if (err == cudaSuccess) err = cudaMemcpy(out, dout, sx, cudaMemcpyDeviceToHost);
    if (dx) cudaFree(dx);
    if (dw) cudaFree(dw);
    if (dout) cudaFree(dout);
    return static_cast<int>(err);
}

extern "C" int phonon_silu_mul_host(
    const float* gate, const float* up, float* out, int n
) {
    if (!gate || !up || !out || n <= 0) return 1;
    const size_t sb = static_cast<size_t>(n) * sizeof(float);
    float *dg = nullptr, *du = nullptr, *dout = nullptr;
    cudaError_t err = cudaMalloc(&dg, sb);
    if (err == cudaSuccess) err = cudaMalloc(&du, sb);
    if (err == cudaSuccess) err = cudaMalloc(&dout, sb);
    if (err == cudaSuccess) err = cudaMemcpy(dg, gate, sb, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = cudaMemcpy(du, up, sb, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) {
        const int block = 256;
        const int grid = (n + block - 1) / block;
        silu_mul_kernel<<<grid, block>>>(dg, du, dout, n);
        err = cudaGetLastError();
    }
    if (err == cudaSuccess) err = cudaDeviceSynchronize();
    if (err == cudaSuccess) err = cudaMemcpy(out, dout, sb, cudaMemcpyDeviceToHost);
    if (dg) cudaFree(dg);
    if (du) cudaFree(du);
    if (dout) cudaFree(dout);
    return static_cast<int>(err);
}
