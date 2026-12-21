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

extern "C" int phonon_linear_bf16_w_dev_async(
    const float* a_dev, const void* b_bf16_dev, float* c_dev, int m, int n, int k, void* stream
) {
    if (!a_dev || !b_bf16_dev || !c_dev || m <= 0 || n <= 0 || k <= 0) return 1;
    int threads = (k >= 256) ? 256 : ((k >= 128) ? 128 : 64);
    dim3 grid(n, m);
    linear_bf16_w_kernel<<<grid, threads, 0, static_cast<cudaStream_t>(stream)>>>(
        a_dev, static_cast<const __nv_bfloat16*>(b_bf16_dev), c_dev, m, n, k
    );
    return static_cast<int>(cudaGetLastError());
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


// ---------- Hyper-connection GPU kernels (v0.3.0 Task 7b) ----------
namespace {

__global__ void grouped_gemma_rmsnorm_bf16w_kernel(
    const float* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    float* __restrict__ out,
    int t, int hc_count, int hidden, float eps
) {
    const int row = blockIdx.x; // 0 .. t * hc_count - 1
    if (row >= t * hc_count) return;
    const int tok = row / hc_count;
    const int s = row % hc_count;
    const int hdim = hc_count * hidden;
    const float* xr = x + static_cast<size_t>(tok) * hdim + static_cast<size_t>(s) * hidden;
    const __nv_bfloat16* wr = w + static_cast<size_t>(s) * hidden;
    float* orow = out + static_cast<size_t>(tok) * hdim + static_cast<size_t>(s) * hidden;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        float v = xr[i];
        sum_sq += v * v;
    }
    __shared__ float smem[256];
    smem[threadIdx.x] = sum_sq;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) smem[threadIdx.x] += smem[threadIdx.x + stride];
        __syncthreads();
    }
    const float inv_rms = rsqrtf(smem[0] / static_cast<float>(hidden) + eps);
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        orow[i] = xr[i] * inv_rms * (1.0f + __bfloat162float(wr[i]));
    }
}

// Post-activation mode: 0 = identity, 1 = silu(v * scale), 2 = sigmoid(v * scale), 3 = 2.0 * sigmoid(v * scale)
__global__ void linear_bf16_w_act_kernel(
    const float* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    float* __restrict__ c,
    int m, int n, int k,
    float scale, int act_mode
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
        float v = smem[0] * scale;
        if (act_mode == 1) {
            v = v / (1.0f + expf(-v));
        } else if (act_mode == 2) {
            v = 1.0f / (1.0f + expf(-v));
        } else if (act_mode == 3) {
            v = 2.0f / (1.0f + expf(-v));
        }
        c[static_cast<size_t>(row) * n + col] = v;
    }
}

__global__ void hc_mix_mean_kernel(
    const float* __restrict__ gate_up,
    const float* __restrict__ normed,
    float* __restrict__ mixed,
    int t, int hc_count, int hidden
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = t * hidden;
    if (idx >= total) return;
    const int tok = idx / hidden;
    const int h = idx % hidden;
    const int hdim = hc_count * hidden;
    float sum = 0.0f;
    for (int s = 0; s < hc_count; ++s) {
        const size_t pos = static_cast<size_t>(tok) * hdim + static_cast<size_t>(s) * hidden + h;
        sum += gate_up[pos] * normed[pos];
    }
    mixed[idx] = sum / static_cast<float>(hc_count);
}

__global__ void hc_combine_add_kernel(
    const float* __restrict__ hyper_in,
    const float* __restrict__ block_out,
    const float* __restrict__ inj,
    float* __restrict__ out,
    int t, int hc_count, int hidden
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int hdim = hc_count * hidden;
    const int total = t * hdim;
    if (idx >= total) return;
    const int tok = idx / hdim;
    const int rem = idx % hdim;
    const int s = rem / hidden;
    const int h = rem % hidden;
    out[idx] = hyper_in[idx] + block_out[static_cast<size_t>(tok) * hidden + h] * inj[tok * hc_count + s];
}

} // namespace

extern "C" int phonon_hc_mix_bf16_dev(
    const float* hyper_in_dev,
    const void* hc_norm_bf16_dev,
    const void* mix_down_bf16_dev,
    const void* mix_up_bf16_dev,
    float* normed_dev,
    float* gate_down_dev,
    float* gate_up_dev,
    float* mixed_out_dev,
    int t, int hc_count, int hidden, int lowrank, float eps,
    void* stream
) {
    if (!hyper_in_dev || !hc_norm_bf16_dev || !mix_down_bf16_dev || !mix_up_bf16_dev ||
        !normed_dev || !gate_down_dev || !gate_up_dev || !mixed_out_dev ||
        t <= 0 || hc_count <= 0 || hidden <= 0 || lowrank <= 0) {
        return 1;
    }
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    const int hdim = hc_count * hidden;
    const float inv_hc = 1.0f / static_cast<float>(hc_count);

    grouped_gemma_rmsnorm_bf16w_kernel<<<t * hc_count, 256, 0, st>>>(
        hyper_in_dev,
        static_cast<const __nv_bfloat16*>(hc_norm_bf16_dev),
        normed_dev,
        t, hc_count, hidden, eps
    );
    linear_bf16_w_act_kernel<<<dim3(lowrank, t), 256, 0, st>>>(
        normed_dev,
        static_cast<const __nv_bfloat16*>(mix_down_bf16_dev),
        gate_down_dev,
        t, lowrank, hdim, inv_hc, 1
    );
    const int up_threads = (lowrank >= 256) ? 256 : ((lowrank >= 128) ? 128 : 64);
    linear_bf16_w_act_kernel<<<dim3(hdim, t), up_threads, 0, st>>>(
        gate_down_dev,
        static_cast<const __nv_bfloat16*>(mix_up_bf16_dev),
        gate_up_dev,
        t, hdim, lowrank, 1.0f, 2
    );
    const int mean_total = t * hidden;
    hc_mix_mean_kernel<<<(mean_total + 255) / 256, 256, 0, st>>>(
        gate_up_dev, normed_dev, mixed_out_dev, t, hc_count, hidden
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int phonon_hc_combine_bf16_dev(
    const float* hyper_in_dev,
    const float* normed_dev,
    const float* block_out_dev,
    const void* block_inject_bf16_dev,
    float* inj_dev,
    float* out_dev,
    int t, int hc_count, int hidden,
    void* stream
) {
    if (!hyper_in_dev || !normed_dev || !block_out_dev || !block_inject_bf16_dev ||
        !inj_dev || !out_dev || t <= 0 || hc_count <= 0 || hidden <= 0) {
        return 1;
    }
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    const int hdim = hc_count * hidden;
    const float inv_hc = 1.0f / static_cast<float>(hc_count);

    linear_bf16_w_act_kernel<<<dim3(hc_count, t), 256, 0, st>>>(
        normed_dev,
        static_cast<const __nv_bfloat16*>(block_inject_bf16_dev),
        inj_dev,
        t, hc_count, hdim, inv_hc, 3
    );
    const int total = t * hdim;
    hc_combine_add_kernel<<<(total + 255) / 256, 256, 0, st>>>(
        hyper_in_dev, block_out_dev, inj_dev, out_dev, t, hc_count, hidden
    );
    return static_cast<int>(cudaGetLastError());
}
