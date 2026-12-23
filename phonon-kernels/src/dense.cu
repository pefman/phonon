// Hand-written CUDA kernels for dense linear layers, GemmaRMSNorm, SiLU-mul,
// hyper-connection mix/combine, router topk_softmax, greedy top5, and cuBLAS tensor-core prefill GEMM.

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include "pdl.cuh"

namespace {

// C[m, n] = A[m, k] @ B[n, k]^T (row-major)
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

// Fallback scalar BF16-weight GEMV for k % 8 != 0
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

// High-bandwidth vectorized BF16-weight GEMV for k % 8 == 0.
// 8 warps per CTA (256 threads), 1 warp per output column, 128-bit uint4 BF16 loads,
// zero shared memory and zero __syncthreads().
template <int WARPS = 8>
__global__ void linear_bf16_w_warp_kernel(
    const float* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    float* __restrict__ c,
    int m, int n, int k
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col = blockIdx.x * WARPS + warp_id;
    const int row = blockIdx.y;
    if (row >= m || col >= n) return;

    const float4* a4 = reinterpret_cast<const float4*>(a + static_cast<size_t>(row) * k);
    const uint4* b8 = reinterpret_cast<const uint4*>(b + static_cast<size_t>(col) * k);
    const int k8 = k >> 3;

    pdl_wait();
    float acc = 0.0f;
    for (int i = lane; i < k8; i += 32) {
        uint4 bv = b8[i];
        float4 av0 = a4[2 * i];
        float4 av1 = a4[2 * i + 1];

        const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&bv);
        float2 f0 = __bfloat1622float2(bp[0]);
        float2 f1 = __bfloat1622float2(bp[1]);
        float2 f2 = __bfloat1622float2(bp[2]);
        float2 f3 = __bfloat1622float2(bp[3]);

        acc = __fadd_rn(acc, __fmul_rn(av0.x, f0.x));
        acc = __fadd_rn(acc, __fmul_rn(av0.y, f0.y));
        acc = __fadd_rn(acc, __fmul_rn(av0.z, f1.x));
        acc = __fadd_rn(acc, __fmul_rn(av0.w, f1.y));
        acc = __fadd_rn(acc, __fmul_rn(av1.x, f2.x));
        acc = __fadd_rn(acc, __fmul_rn(av1.y, f2.y));
        acc = __fadd_rn(acc, __fmul_rn(av1.z, f3.x));
        acc = __fadd_rn(acc, __fmul_rn(av1.w, f3.y));
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, offset);
    }
    if (lane == 0) {
        c[static_cast<size_t>(row) * n + col] = acc;
    }
    pdl_trigger();
}

// Multi-row bit-identical BF16-weight GEMV for m in {2, 3, 4}:
// Loads each uint4 weight vector ONCE and accumulates all M_ROWS in the exact
// same lane / K-loop order as linear_bf16_w_warp_kernel (bitwise identical to m == 1).
template <int M_ROWS, int WARPS = 8>
__global__ void linear_bf16_w_warp_multi_kernel(
    const float* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    float* __restrict__ c,
    int n, int k
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col = blockIdx.x * WARPS + warp_id;
    if (col >= n) return;

    const uint4* b8 = reinterpret_cast<const uint4*>(b + static_cast<size_t>(col) * k);
    const int k8 = k >> 3;

    pdl_wait();
    float acc[M_ROWS];
    #pragma unroll
    for (int r = 0; r < M_ROWS; ++r) acc[r] = 0.0f;

    for (int i = lane; i < k8; i += 32) {
        uint4 bv = b8[i];
        const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&bv);
        float2 f0 = __bfloat1622float2(bp[0]);
        float2 f1 = __bfloat1622float2(bp[1]);
        float2 f2 = __bfloat1622float2(bp[2]);
        float2 f3 = __bfloat1622float2(bp[3]);

        #pragma unroll
        for (int r = 0; r < M_ROWS; ++r) {
            const float4* a4 = reinterpret_cast<const float4*>(a + static_cast<size_t>(r) * k);
            float4 av0 = a4[2 * i];
            float4 av1 = a4[2 * i + 1];
            acc[r] = __fadd_rn(acc[r], __fmul_rn(av0.x, f0.x));
            acc[r] = __fadd_rn(acc[r], __fmul_rn(av0.y, f0.y));
            acc[r] = __fadd_rn(acc[r], __fmul_rn(av0.z, f1.x));
            acc[r] = __fadd_rn(acc[r], __fmul_rn(av0.w, f1.y));
            acc[r] = __fadd_rn(acc[r], __fmul_rn(av1.x, f2.x));
            acc[r] = __fadd_rn(acc[r], __fmul_rn(av1.y, f2.y));
            acc[r] = __fadd_rn(acc[r], __fmul_rn(av1.z, f3.x));
            acc[r] = __fadd_rn(acc[r], __fmul_rn(av1.w, f3.y));
        }
    }

    #pragma unroll
    for (int r = 0; r < M_ROWS; ++r) {
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            acc[r] += __shfl_down_sync(0xffffffffu, acc[r], offset);
        }
        if (lane == 0) {
            c[static_cast<size_t>(r) * n + col] = acc[r];
        }
    }
    pdl_trigger();
}

__global__ void f32_to_bf16_kernel(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    size_t n
) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = __float2bfloat16(src[i]);
    }
}

// Lazy cuBLAS handle + BF16 activation scratch for prefill tensor-core GEMM.
struct CublasState {
    cublasHandle_t handle = nullptr;
    __nv_bfloat16* a_bf16 = nullptr;
    size_t a_bf16_cap = 0;
    int exact_prefill = -1; // cached env PHONON_EXACT_PREFILL_GEMM
};

CublasState& get_cublas_state() {
    static CublasState st;
    if (st.exact_prefill < 0) {
        const char* env = getenv("PHONON_EXACT_PREFILL_GEMM");
        st.exact_prefill = (env && env[0] == '1') ? 1 : 0;
    }
    if (!st.handle) {
        cublasCreate(&st.handle);
        cublasSetMathMode(st.handle, CUBLAS_DEFAULT_MATH);
    }
    return st;
}

int launch_linear_bf16_async_impl(
    const float* a_dev,
    const __nv_bfloat16* b_bf16_dev,
    float* c_dev,
    int m, int n, int k,
    cudaStream_t st
) {
    CublasState& cb = get_cublas_state();
    // Use cuBLAS tensor-core BF16->FP32 GEMM for prefill (m >= 8, n >= 8, k >= 64)
    if (m > 16 && n >= 8 && k >= 64 && !cb.exact_prefill && cb.handle) {
        const size_t need = static_cast<size_t>(m) * static_cast<size_t>(k);
        if (need > cb.a_bf16_cap) {
            if (cb.a_bf16) cudaFree(cb.a_bf16);
            size_t alloc_elems = need < (512ULL * 8192ULL) ? (512ULL * 8192ULL) : need;
            cudaError_t cerr = cudaMalloc(&cb.a_bf16, alloc_elems * sizeof(__nv_bfloat16));
            if (cerr != cudaSuccess) {
                cb.a_bf16 = nullptr;
                cb.a_bf16_cap = 0;
                return static_cast<int>(cerr);
            }
            cb.a_bf16_cap = alloc_elems;
        }
        const int blocks = static_cast<int>((need + 255) / 256);
        f32_to_bf16_kernel<<<blocks, 256, 0, st>>>(a_dev, cb.a_bf16, need);
        cudaError_t cerr = cudaGetLastError();
        if (cerr != cudaSuccess) return static_cast<int>(cerr);

        cublasStatus_t stat = cublasSetStream(cb.handle, st);
        if (stat != CUBLAS_STATUS_SUCCESS) return 1000 + static_cast<int>(stat);

        const float alpha = 1.0f;
        const float beta = 0.0f;
        // Row-major C[m,n] = A[m,k] @ B[n,k]^T  <=>  Col-major C_cm[n,m] = B_cm[k,n]^T @ A_cm[k,m]
        stat = cublasGemmEx(
            cb.handle,
            CUBLAS_OP_T,
            CUBLAS_OP_N,
            n, m, k,
            &alpha,
            b_bf16_dev, CUDA_R_16BF, k,
            cb.a_bf16, CUDA_R_16BF, k,
            &beta,
            c_dev, CUDA_R_32F, n,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );
        if (stat != CUBLAS_STATUS_SUCCESS) return 1000 + static_cast<int>(stat);
        return 0;
    }

    static int scalar_gemv = -1; if (scalar_gemv < 0) { const char* e = getenv("PHONON_SCALAR_GEMV"); scalar_gemv = (e && e[0] == '1') ? 1 : 0; }
    if (!scalar_gemv && (k & 7) == 0) {
        if (m >= 2 && m <= 16) {
            int row = 0;
            while (row < m) {
                const int rem = m - row;
                const float* a_row = a_dev + static_cast<size_t>(row) * static_cast<size_t>(k);
                float* c_row = c_dev + static_cast<size_t>(row) * static_cast<size_t>(n);
                const bool small_n = (n <= 512);
                if (rem >= 4) {
                    if (small_n) {
                        launch_pdl(linear_bf16_w_warp_multi_kernel<4, 2>, dim3((n + 1) / 2), dim3(64), 0, st, a_row, b_bf16_dev, c_row, n, k);
                    } else {
                        launch_pdl(linear_bf16_w_warp_multi_kernel<4, 8>, dim3((n + 7) / 8), dim3(256), 0, st, a_row, b_bf16_dev, c_row, n, k);
                    }
                    row += 4;
                } else if (rem == 3) {
                    if (small_n) {
                        launch_pdl(linear_bf16_w_warp_multi_kernel<3, 2>, dim3((n + 1) / 2), dim3(64), 0, st, a_row, b_bf16_dev, c_row, n, k);
                    } else {
                        launch_pdl(linear_bf16_w_warp_multi_kernel<3, 8>, dim3((n + 7) / 8), dim3(256), 0, st, a_row, b_bf16_dev, c_row, n, k);
                    }
                    row += 3;
                } else if (rem == 2) {
                    if (small_n) {
                        launch_pdl(linear_bf16_w_warp_multi_kernel<2, 2>, dim3((n + 1) / 2), dim3(64), 0, st, a_row, b_bf16_dev, c_row, n, k);
                    } else {
                        launch_pdl(linear_bf16_w_warp_multi_kernel<2, 8>, dim3((n + 7) / 8), dim3(256), 0, st, a_row, b_bf16_dev, c_row, n, k);
                    }
                    row += 2;
                } else {
                    if (small_n) {
                        launch_pdl(linear_bf16_w_warp_kernel<2>, dim3((n + 1) / 2, 1), dim3(64), 0, st, a_row, b_bf16_dev, c_row, 1, n, k);
                    } else {
                        launch_pdl(linear_bf16_w_warp_kernel<8>, dim3((n + 7) / 8, 1), dim3(256), 0, st, a_row, b_bf16_dev, c_row, 1, n, k);
                    }
                    row += 1;
                }
                cudaError_t err = cudaGetLastError();
                if (err != cudaSuccess) return static_cast<int>(err);
            }
            return 0;
        }
        if (n <= 512) {
            dim3 grid((n + 1) / 2, m);
            launch_pdl(linear_bf16_w_warp_kernel<2>, grid, dim3(64), 0, st, a_dev, b_bf16_dev, c_dev, m, n, k);
        } else {
            dim3 grid((n + 7) / 8, m);
            launch_pdl(linear_bf16_w_warp_kernel<8>, grid, dim3(256), 0, st, a_dev, b_bf16_dev, c_dev, m, n, k);
        }
        return static_cast<int>(cudaGetLastError());
    }

    int threads = (k >= 256) ? 256 : ((k >= 128) ? 128 : 64);
    dim3 grid(n, m);
    linear_bf16_w_kernel<<<grid, threads, 0, st>>>(a_dev, b_bf16_dev, c_dev, m, n, k);
    return static_cast<int>(cudaGetLastError());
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

// Repeat emb [t, hidden] across hc_count streams -> hidden_out [t, hc_count * hidden]
__global__ void embed_repeat_hc_kernel(
    const float* __restrict__ emb,
    float* __restrict__ hidden_out,
    int t, int hc_count, int hidden
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int hdim = hc_count * hidden;
    const int total = t * hdim;
    if (idx >= total) return;
    const int tok = idx / hdim;
    const int h = idx % hidden;
    hidden_out[idx] = emb[static_cast<size_t>(tok) * hidden + h];
}

// mlp_out[tok, i] += sigmoid(sgate[tok]) * shared_down[tok, i]
__global__ void shared_expert_add_kernel(
    float* __restrict__ mlp_out,
    const float* __restrict__ shared_down,
    const float* __restrict__ shared_gate,
    int t, int hidden
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = t * hidden;
    if (idx >= total) return;
    const int tok = idx / hidden;
    const float g = 1.0f / (1.0f + expf(-shared_gate[tok]));
    mlp_out[idx] += g * shared_down[idx];
}

// Router top-k softmax: 1 block of 256 threads per token, num_experts <= 256.
// Deterministic lower-expert-id tie-breaking matching moe::topk_softmax.
__global__ void router_topk_softmax_kernel(
    const float* __restrict__ logits,
    uint32_t* __restrict__ out_ids,
    float* __restrict__ out_weights,
    int t, int num_experts, int top_k, int norm_topk_prob
) {
    const int tok = blockIdx.x;
    if (tok >= t) return;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const float* row = logits + static_cast<size_t>(tok) * num_experts;

    __shared__ float s_sum[256];
    __shared__ float s_wval[8];
    __shared__ int s_widx[8];
    __shared__ float s_scalar;
    __shared__ int s_best;
    __shared__ uint32_t chosen_id[16];
    __shared__ float chosen_w[16];

    pdl_wait();
    float v = (tid < num_experts) ? row[tid] : -INFINITY;

    // 1. Warp-shuffle block max (2 barriers vs 8)
    float mv = v;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        mv = fmaxf(mv, __shfl_down_sync(0xffffffffu, mv, off));
    }
    if (lane == 0) s_wval[warp_id] = mv;
    __syncthreads();
    if (warp_id == 0) {
        float wv = (lane < 8) ? s_wval[lane] : -INFINITY;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            wv = fmaxf(wv, __shfl_down_sync(0xffffffffu, wv, off));
        }
        if (lane == 0) s_scalar = wv;
    }
    __syncthreads();
    const float max_v = s_scalar;

    // 2. Exact binary-tree sum of exp(v - max_v) (preserves bit-exact FP32 softmax normalization)
    float ex = (tid < num_experts) ? expf(v - max_v) : 0.0f;
    s_sum[tid] = ex;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) {
            s_sum[tid] += s_sum[tid + st];
        }
        __syncthreads();
    }
    const float inv_sum = 1.0f / s_sum[0];
    float my_prob = (tid < num_experts) ? (ex * inv_sum) : -1.0f;

    // 3. Top-k via warp-shuffle argmax (2 barriers/iter vs 8, exact tie-breaking)
    for (int k = 0; k < top_k; ++k) {
        float bv = my_prob;
        int bi = tid;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, bv, off);
            int oi = __shfl_down_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            s_wval[warp_id] = bv;
            s_widx[warp_id] = bi;
        }
        __syncthreads();
        if (warp_id == 0) {
            float wv = (lane < 8) ? s_wval[lane] : -2.0f;
            int wi = (lane < 8) ? s_widx[lane] : 256;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xffffffffu, wv, off);
                int oi = __shfl_down_sync(0xffffffffu, wi, off);
                if (ov > wv || (ov == wv && oi < wi)) {
                    wv = ov;
                    wi = oi;
                }
            }
            if (lane == 0) {
                chosen_id[k] = static_cast<uint32_t>(wi);
                chosen_w[k] = wv;
                s_best = wi;
            }
        }
        __syncthreads();
        if (tid == s_best) my_prob = -1.0f;
    }

    if (tid == 0) {
        float wsum = 0.0f;
        for (int k = 0; k < top_k; ++k) wsum += chosen_w[k];
        float scale = (norm_topk_prob && wsum > 0.0f) ? (1.0f / wsum) : 1.0f;
        uint32_t* id_out = out_ids + static_cast<size_t>(tok) * top_k;
        float* w_out = out_weights + static_cast<size_t>(tok) * top_k;
        for (int k = 0; k < top_k; ++k) {
            id_out[k] = chosen_id[k];
            w_out[k] = chosen_w[k] * scale;
        }
    }
    pdl_trigger();
}

// 2-stage greedy top-5 + exact log_softmax over [vocab_size]
struct Top5Partial {
    float max_val;
    float sum_exp;
    uint32_t ids[5];
    float vals[5];
};

__device__ inline void insert_top5(uint32_t ids[5], float vals[5], uint32_t id, float v) {
    if (v < vals[4] || (v == vals[4] && id > ids[4])) return;
    int pos = 4;
    while (pos > 0 && (v > vals[pos - 1] || (v == vals[pos - 1] && id < ids[pos - 1]))) {
        vals[pos] = vals[pos - 1];
        ids[pos] = ids[pos - 1];
        --pos;
    }
    vals[pos] = v;
    ids[pos] = id;
}

__global__ void argmax_top5_stage1_kernel(
    const float* __restrict__ logits,
    Top5Partial* __restrict__ partials,
    int vocab_size
) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int nblocks = gridDim.x;
    const int stride = nblocks * blockDim.x;

    float lmax = -INFINITY;
    uint32_t lids[5] = {0, 0, 0, 0, 0};
    float lvals[5] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};

    for (int i = bid * blockDim.x + tid; i < vocab_size; i += stride) {
        float v = logits[i];
        if (v > lmax) lmax = v;
        insert_top5(lids, lvals, static_cast<uint32_t>(i), v);
    }

    __shared__ float s_max[256];
    s_max[tid] = lmax;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) s_max[tid] = fmaxf(s_max[tid], s_max[tid + st]);
        __syncthreads();
    }
    const float bmax = s_max[0];

    float lsum = 0.0f;
    for (int i = bid * blockDim.x + tid; i < vocab_size; i += stride) {
        lsum += expf(logits[i] - bmax);
    }
    s_max[tid] = lsum;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) s_max[tid] += s_max[tid + st];
        __syncthreads();
    }

    __shared__ uint32_t s_ids[256][5];
    __shared__ float s_vals[256][5];
    for (int k = 0; k < 5; ++k) {
        s_ids[tid][k] = lids[k];
        s_vals[tid][k] = lvals[k];
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t bids[5] = {0, 0, 0, 0, 0};
        float bvals[5] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
        for (int t = 0; t < 256; ++t) {
            for (int k = 0; k < 5; ++k) {
                if (s_vals[t][k] > -INFINITY) {
                    insert_top5(bids, bvals, s_ids[t][k], s_vals[t][k]);
                }
            }
        }
        partials[bid].max_val = bmax;
        partials[bid].sum_exp = s_max[0];
        for (int k = 0; k < 5; ++k) {
            partials[bid].ids[k] = bids[k];
            partials[bid].vals[k] = bvals[k];
        }
    }
}

__global__ void argmax_top5_stage2_kernel(
    const Top5Partial* __restrict__ partials,
    int nblocks,
    uint32_t* __restrict__ out_ids,
    float* __restrict__ out_lps
) {
    if (threadIdx.x != 0) return;
    float gmax = -INFINITY;
    for (int b = 0; b < nblocks; ++b) {
        gmax = fmaxf(gmax, partials[b].max_val);
    }
    float gsum = 0.0f;
    uint32_t gids[5] = {0, 0, 0, 0, 0};
    float gvals[5] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
    for (int b = 0; b < nblocks; ++b) {
        gsum += partials[b].sum_exp * expf(partials[b].max_val - gmax);
        for (int k = 0; k < 5; ++k) {
            if (partials[b].vals[k] > -INFINITY) {
                insert_top5(gids, gvals, partials[b].ids[k], partials[b].vals[k]);
            }
        }
    }
    const float log_z = gmax + logf(gsum);
    for (int k = 0; k < 5; ++k) {
        out_ids[k] = gids[k];
        out_lps[k] = gvals[k] - log_z;
    }
}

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

// High-occupancy mix_down GEMV + scale + SiLU for small T.
// 2 warps/CTA (64 threads), 1 warp per output row -> 128 CTAs across all 84 SMs (vs 32 CTAs before),
// zero shared memory, zero __syncthreads(), bit-identical 32-lane reduction to linear_bf16_w_act_warp_kernel.
__global__ void hc_mix_down_t1_kernel(
    const float* __restrict__ normed,
    const __nv_bfloat16* __restrict__ mix_down,
    float* __restrict__ gate_down,
    int t, int lowrank, int hdim, float inv_hc
) {
    const int lane = threadIdx.x & 31;
    const int col = blockIdx.x;
    const int tok = blockIdx.y;
    if (tok >= t || col >= lowrank) return;

    const float4* a4 = reinterpret_cast<const float4*>(normed + static_cast<size_t>(tok) * hdim);
    const uint4* b8 = reinterpret_cast<const uint4*>(mix_down + static_cast<size_t>(col) * hdim);
    const int k8 = hdim >> 3;

    float acc = 0.0f;
    #pragma unroll 4
    for (int i = lane; i < k8; i += 32) {
        uint4 bv = b8[i];
        float4 av0 = a4[2 * i];
        float4 av1 = a4[2 * i + 1];
        const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&bv);
        float2 f0 = __bfloat1622float2(bp[0]);
        float2 f1 = __bfloat1622float2(bp[1]);
        float2 f2 = __bfloat1622float2(bp[2]);
        float2 f3 = __bfloat1622float2(bp[3]);
        acc = fmaf(av0.x, f0.x, acc);
        acc = fmaf(av0.y, f0.y, acc);
        acc = fmaf(av0.z, f1.x, acc);
        acc = fmaf(av0.w, f1.y, acc);
        acc = fmaf(av1.x, f2.x, acc);
        acc = fmaf(av1.y, f2.y, acc);
        acc = fmaf(av1.z, f3.x, acc);
        acc = fmaf(av1.w, f3.y, acc);
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, offset);
    }
    if (lane == 0) {
        float v = acc * inv_hc;
        gate_down[static_cast<size_t>(tok) * lowrank + col] = v / (1.0f + expf(-v));
    }
}

// Fused mix_up + sigmoid + hc_mix_mean for hc_count == 4, lowrank % 8 == 0, lowrank <= 1024.
// Eliminates global gate_up traffic and hc_mix_mean_kernel launch; caches gate_down in shared memory.
__global__ void hc_mix_up_mean_4_kernel(
    const float* __restrict__ gate_down,
    const __nv_bfloat16* __restrict__ mix_up,
    const float* __restrict__ normed,
    float* __restrict__ mixed,
    int t, int hidden, int lowrank
) {
    const int tok = blockIdx.y;
    if (tok >= t) return;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int h = blockIdx.x * 8 + warp_id;

    __shared__ float s_gd[1024];
    const float* gd_row = gate_down + static_cast<size_t>(tok) * lowrank;
    for (int i = tid; i < lowrank; i += 256) {
        s_gd[i] = gd_row[i];
    }
    __syncthreads();

    if (h >= hidden) return;

    const float4* g4 = reinterpret_cast<const float4*>(s_gd);
    const int k8 = lowrank >> 3;
    const uint4* b8_0 = reinterpret_cast<const uint4*>(mix_up + static_cast<size_t>(0 * hidden + h) * lowrank);
    const uint4* b8_1 = reinterpret_cast<const uint4*>(mix_up + static_cast<size_t>(1 * hidden + h) * lowrank);
    const uint4* b8_2 = reinterpret_cast<const uint4*>(mix_up + static_cast<size_t>(2 * hidden + h) * lowrank);
    const uint4* b8_3 = reinterpret_cast<const uint4*>(mix_up + static_cast<size_t>(3 * hidden + h) * lowrank);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int i = lane; i < k8; i += 32) {
        float4 gv0 = g4[2 * i];
        float4 gv1 = g4[2 * i + 1];

        #define ACC_UP(B8, ACC) do {             uint4 bv = (B8)[i];             const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&bv);             float2 f0 = __bfloat1622float2(bp[0]);             float2 f1 = __bfloat1622float2(bp[1]);             float2 f2 = __bfloat1622float2(bp[2]);             float2 f3 = __bfloat1622float2(bp[3]);             (ACC) = fmaf(gv0.x, f0.x, (ACC));             (ACC) = fmaf(gv0.y, f0.y, (ACC));             (ACC) = fmaf(gv0.z, f1.x, (ACC));             (ACC) = fmaf(gv0.w, f1.y, (ACC));             (ACC) = fmaf(gv1.x, f2.x, (ACC));             (ACC) = fmaf(gv1.y, f2.y, (ACC));             (ACC) = fmaf(gv1.z, f3.x, (ACC));             (ACC) = fmaf(gv1.w, f3.y, (ACC));         } while (0)

        ACC_UP(b8_0, acc0);
        ACC_UP(b8_1, acc1);
        ACC_UP(b8_2, acc2);
        ACC_UP(b8_3, acc3);
        #undef ACC_UP
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc0 += __shfl_down_sync(0xffffffffu, acc0, offset);
        acc1 += __shfl_down_sync(0xffffffffu, acc1, offset);
        acc2 += __shfl_down_sync(0xffffffffu, acc2, offset);
        acc3 += __shfl_down_sync(0xffffffffu, acc3, offset);
    }

    if (lane == 0) {
        const float* ntok = normed + static_cast<size_t>(tok) * (4 * hidden);
        float g0 = 1.0f / (1.0f + expf(-acc0));
        float g1 = 1.0f / (1.0f + expf(-acc1));
        float g2 = 1.0f / (1.0f + expf(-acc2));
        float g3 = 1.0f / (1.0f + expf(-acc3));
        float sum = 0.0f;
        sum += g0 * ntok[0 * hidden + h];
        sum += g1 * ntok[1 * hidden + h];
        sum += g2 * ntok[2 * hidden + h];
        sum += g3 * ntok[3 * hidden + h];
        mixed[static_cast<size_t>(tok) * hidden + h] = sum / 4.0f;
    }
}

// Post-activation mode: 0 = identity, 1 = silu(v * scale), 2 = sigmoid(v * scale), 3 = 2.0 * sigmoid(v * scale)
__global__ void linear_bf16_w_act_warp_kernel(
    const float* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    float* __restrict__ c,
    int m, int n, int k,
    float scale, int act_mode
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col = blockIdx.x * 8 + warp_id;
    const int row = blockIdx.y;
    if (row >= m || col >= n) return;

    const float4* a4 = reinterpret_cast<const float4*>(a + static_cast<size_t>(row) * k);
    const uint4* b8 = reinterpret_cast<const uint4*>(b + static_cast<size_t>(col) * k);
    const int k8 = k >> 3;

    float acc = 0.0f;
    for (int i = lane; i < k8; i += 32) {
        uint4 bv = b8[i];
        float4 av0 = a4[2 * i];
        float4 av1 = a4[2 * i + 1];
        const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&bv);
        float2 f0 = __bfloat1622float2(bp[0]);
        float2 f1 = __bfloat1622float2(bp[1]);
        float2 f2 = __bfloat1622float2(bp[2]);
        float2 f3 = __bfloat1622float2(bp[3]);
        acc = fmaf(av0.x, f0.x, acc);
        acc = fmaf(av0.y, f0.y, acc);
        acc = fmaf(av0.z, f1.x, acc);
        acc = fmaf(av0.w, f1.y, acc);
        acc = fmaf(av1.x, f2.x, acc);
        acc = fmaf(av1.y, f2.y, acc);
        acc = fmaf(av1.z, f3.x, acc);
        acc = fmaf(av1.w, f3.y, acc);
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, offset);
    }
    if (lane == 0) {
        float v = acc * scale;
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

__global__ void scale_act_inplace_kernel(float* __restrict__ x, int n, float scale, int act_mode) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float v = x[idx] * scale;
    if (act_mode == 1) {
        v = v / (1.0f + expf(-v));
    } else if (act_mode == 2) {
        v = 1.0f / (1.0f + expf(-v));
    } else if (act_mode == 3) {
        v = 2.0f / (1.0f + expf(-v));
    }
    x[idx] = v;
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

__global__ void hc_combine_inj_exact_kernel(
    const float* __restrict__ normed,
    const __nv_bfloat16* __restrict__ b,
    float* __restrict__ inj,
    int t, int hc_count, int hdim, float inv_hc
) {
    const int col = blockIdx.x;
    const int tok = blockIdx.y;
    if (tok >= t || col >= hc_count) return;
    const float4* a4 = reinterpret_cast<const float4*>(normed + static_cast<size_t>(tok) * hdim);
    const uint4* b8 = reinterpret_cast<const uint4*>(b + static_cast<size_t>(col) * hdim);
    __shared__ float sprod[1024];
    float acc = 0.0f;
    for (int base = 0; base < hdim; base += 1024) {
        const int tile_len = (base + 1024 <= hdim) ? 1024 : (hdim - base);
        const int tile_k8 = tile_len >> 3;
        if (threadIdx.x < tile_k8) {
            const int g8 = (base >> 3) + threadIdx.x;
            uint4 bv = b8[g8];
            float4 av0 = a4[2 * g8];
            float4 av1 = a4[2 * g8 + 1];
            const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&bv);
            float2 f0 = __bfloat1622float2(bp[0]);
            float2 f1 = __bfloat1622float2(bp[1]);
            float2 f2 = __bfloat1622float2(bp[2]);
            float2 f3 = __bfloat1622float2(bp[3]);
            const int o = threadIdx.x * 8;
            sprod[o + 0] = __fmul_rn(av0.x, f0.x);
            sprod[o + 1] = __fmul_rn(av0.y, f0.y);
            sprod[o + 2] = __fmul_rn(av0.z, f1.x);
            sprod[o + 3] = __fmul_rn(av0.w, f1.y);
            sprod[o + 4] = __fmul_rn(av1.x, f2.x);
            sprod[o + 5] = __fmul_rn(av1.y, f2.y);
            sprod[o + 6] = __fmul_rn(av1.z, f3.x);
            sprod[o + 7] = __fmul_rn(av1.w, f3.y);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            for (int i = 0; i < tile_len; ++i) {
                acc = __fadd_rn(acc, sprod[i]);
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float v = __fmul_rn(acc, inv_hc);
        inj[tok * hc_count + col] = 2.0f / (1.0f + expf(-v));
    }
}

// Fused single-launch bit-exact hc_combine (+ optional shared_expert_add) for hc_count == 4, hidden % 4 == 0, hdim % 8 == 0.
// Preserves bit-identical left-to-right FP32 summation order for inj[0..3] (passing G2/G3 bit-identically),
// while eliminating 120 kernel launches/tok (fuses shared_expert_add + hc_combine_inj + hc_combine_add),
// eliminating global inj_dev and block_out_dev round-trips, running all 4 stream sums in parallel on warp 0
// with 2048-element tiles (4 barriers instead of 8) and float4-unrolled shared memory loads.
template <bool FUSE_SHARED>
__global__ void hc_combine_fused_4_exact_kernel(
    const float* __restrict__ hyper_in,
    const float* __restrict__ normed,
    const float* __restrict__ block_out,
    const float* __restrict__ shared_down,
    const float* __restrict__ shared_gate,
    const __nv_bfloat16* __restrict__ block_inject,
    float* __restrict__ out,
    int t, int hidden
) {
    const int tok = blockIdx.x;
    if (tok >= t) return;
    const int tid = threadIdx.x; // 256 threads
    const int hdim = 4 * hidden;

    const float4* a4 = reinterpret_cast<const float4*>(normed + static_cast<size_t>(tok) * hdim);
    const uint4* b8_0 = reinterpret_cast<const uint4*>(block_inject + static_cast<size_t>(0) * hdim);
    const uint4* b8_1 = reinterpret_cast<const uint4*>(block_inject + static_cast<size_t>(1) * hdim);
    const uint4* b8_2 = reinterpret_cast<const uint4*>(block_inject + static_cast<size_t>(2) * hdim);
    const uint4* b8_3 = reinterpret_cast<const uint4*>(block_inject + static_cast<size_t>(3) * hdim);

    // 32 KB shared memory: 2048-element tile across all 4 streams (only 4 barriers for hdim == 8192)
    __shared__ float sprod[4][2048];
    __shared__ float s_inj[4];
    __shared__ float s_sgate;

    float my_acc = 0.0f;
    // 256 threads = 4 groups of 64 threads; group c loads stream c (4 uint4s = 32 elems per thread per tile)
    const int load_col = tid >> 6;
    const int load_lane = tid & 63;
    const uint4* my_b8 = (load_col == 0) ? b8_0 : ((load_col == 1) ? b8_1 : ((load_col == 2) ? b8_2 : b8_3));

    for (int base = 0; base < hdim; base += 2048) {
        const int tile_len = (base + 2048 <= hdim) ? 2048 : (hdim - base);
        const int tile_k8 = tile_len >> 3; // up to 256
        #pragma unroll 4
        for (int j = load_lane; j < tile_k8; j += 64) {
            const int g8 = (base >> 3) + j;
            uint4 bv = my_b8[g8];
            float4 av0 = a4[2 * g8];
            float4 av1 = a4[2 * g8 + 1];
            const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&bv);
            float2 f0 = __bfloat1622float2(bp[0]);
            float2 f1 = __bfloat1622float2(bp[1]);
            float2 f2 = __bfloat1622float2(bp[2]);
            float2 f3 = __bfloat1622float2(bp[3]);
            const int o = j * 8;
            sprod[load_col][o + 0] = __fmul_rn(av0.x, f0.x);
            sprod[load_col][o + 1] = __fmul_rn(av0.y, f0.y);
            sprod[load_col][o + 2] = __fmul_rn(av0.z, f1.x);
            sprod[load_col][o + 3] = __fmul_rn(av0.w, f1.y);
            sprod[load_col][o + 4] = __fmul_rn(av1.x, f2.x);
            sprod[load_col][o + 5] = __fmul_rn(av1.y, f2.y);
            sprod[load_col][o + 6] = __fmul_rn(av1.z, f3.x);
            sprod[load_col][o + 7] = __fmul_rn(av1.w, f3.y);
        }
        __syncthreads();
        if (tid < 4) {
            const float4* sp4 = reinterpret_cast<const float4*>(sprod[tid]);
            const int tile_len4 = tile_len >> 2;
            #pragma unroll 8
            for (int i4 = 0; i4 < tile_len4; ++i4) {
                float4 v = sp4[i4];
                my_acc = __fadd_rn(my_acc, v.x);
                my_acc = __fadd_rn(my_acc, v.y);
                my_acc = __fadd_rn(my_acc, v.z);
                my_acc = __fadd_rn(my_acc, v.w);
            }
        }
        __syncthreads();
    }

    if (tid < 4) {
        float v = __fmul_rn(my_acc, 0.25f);
        s_inj[tid] = 2.0f / (1.0f + expf(-v));
    }
    if (FUSE_SHARED && tid == 4) {
        s_sgate = 1.0f / (1.0f + expf(-shared_gate[tok]));
    }
    __syncthreads();

    const float inj0 = s_inj[0];
    const float inj1 = s_inj[1];
    const float inj2 = s_inj[2];
    const float inj3 = s_inj[3];
    const float sg = FUSE_SHARED ? s_sgate : 0.0f;

    const int h4 = hidden >> 2;
    const float4* bo4 = reinterpret_cast<const float4*>(block_out + static_cast<size_t>(tok) * hidden);
    const float4* sd4 = FUSE_SHARED
        ? reinterpret_cast<const float4*>(shared_down + static_cast<size_t>(tok) * hidden)
        : nullptr;
    const float* hi_base = hyper_in + static_cast<size_t>(tok) * hdim;
    float* out_base = out + static_cast<size_t>(tok) * hdim;

    for (int i = tid; i < h4; i += 256) {
        float4 bo = bo4[i];
        if (FUSE_SHARED) {
            float4 sd = sd4[i];
            bo.x += sg * sd.x;
            bo.y += sg * sd.y;
            bo.z += sg * sd.z;
            bo.w += sg * sd.w;
        }
        #define COMBINE_STREAM(S, INJ) do {             const float4* hi4 = reinterpret_cast<const float4*>(hi_base + static_cast<size_t>(S) * hidden);             float4* o4 = reinterpret_cast<float4*>(out_base + static_cast<size_t>(S) * hidden);             float4 hi = hi4[i];             float4 res;             res.x = __fadd_rn(hi.x, __fmul_rn(bo.x, (INJ)));             res.y = __fadd_rn(hi.y, __fmul_rn(bo.y, (INJ)));             res.z = __fadd_rn(hi.z, __fmul_rn(bo.z, (INJ)));             res.w = __fadd_rn(hi.w, __fmul_rn(bo.w, (INJ)));             o4[i] = res;         } while (0)

        COMBINE_STREAM(0, inj0);
        COMBINE_STREAM(1, inj1);
        COMBINE_STREAM(2, inj2);
        COMBINE_STREAM(3, inj3);
        #undef COMBINE_STREAM
    }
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
    out[idx] = __fadd_rn(hyper_in[idx], __fmul_rn(block_out[static_cast<size_t>(tok) * hidden + h], inj[tok * hc_count + s]));
}

// Fused shared-expert gate + up + SiLU*mul + scalar sgate GEMV for small T (k % 8 == 0).
// 4 warps/CTA (128 threads): blocks 0..ceil(inter/4)-1 compute silu(x @ gate^T) * (x @ up^T) -> mid_out;
// last block warp 0 computes x @ sgate_w^T -> sgate_out.
// Collapses 4 separate launches into 1 and increases SM occupancy from 64 -> 129 CTAs on 84 SMs.
__global__ void shared_expert_gate_up_silu_sgate_kernel(
    const float* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate_w,
    const __nv_bfloat16* __restrict__ up_w,
    const __nv_bfloat16* __restrict__ sgate_w,
    float* __restrict__ mid_out,
    float* __restrict__ sgate_out,
    int t, int inter, int k
) {
    const int tok = blockIdx.y;
    if (tok >= t) return;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int inter_blocks = (inter + 3) >> 2;
    const float4* a4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(tok) * k);
    const int k8 = k >> 3;

    if (blockIdx.x < inter_blocks) {
        const int col = blockIdx.x * 4 + warp_id;
        if (col >= inter) return;
        const uint4* g8 = reinterpret_cast<const uint4*>(gate_w + static_cast<size_t>(col) * k);
        const uint4* u8 = reinterpret_cast<const uint4*>(up_w + static_cast<size_t>(col) * k);
        float acc_g = 0.0f;
        float acc_u = 0.0f;
        #pragma unroll 4
        for (int i = lane; i < k8; i += 32) {
            float4 av0 = a4[2 * i];
            float4 av1 = a4[2 * i + 1];
            uint4 gv = g8[i];
            uint4 uv = u8[i];
            const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&gv);
            const __nv_bfloat162* up = reinterpret_cast<const __nv_bfloat162*>(&uv);
            float2 g0 = __bfloat1622float2(gp[0]);
            float2 g1 = __bfloat1622float2(gp[1]);
            float2 g2 = __bfloat1622float2(gp[2]);
            float2 g3 = __bfloat1622float2(gp[3]);
            float2 u0 = __bfloat1622float2(up[0]);
            float2 u1 = __bfloat1622float2(up[1]);
            float2 u2 = __bfloat1622float2(up[2]);
            float2 u3 = __bfloat1622float2(up[3]);
            acc_g = __fadd_rn(acc_g, __fmul_rn(av0.x, g0.x));
            acc_g = __fadd_rn(acc_g, __fmul_rn(av0.y, g0.y));
            acc_g = __fadd_rn(acc_g, __fmul_rn(av0.z, g1.x));
            acc_g = __fadd_rn(acc_g, __fmul_rn(av0.w, g1.y));
            acc_g = __fadd_rn(acc_g, __fmul_rn(av1.x, g2.x));
            acc_g = __fadd_rn(acc_g, __fmul_rn(av1.y, g2.y));
            acc_g = __fadd_rn(acc_g, __fmul_rn(av1.z, g3.x));
            acc_g = __fadd_rn(acc_g, __fmul_rn(av1.w, g3.y));

            acc_u = __fadd_rn(acc_u, __fmul_rn(av0.x, u0.x));
            acc_u = __fadd_rn(acc_u, __fmul_rn(av0.y, u0.y));
            acc_u = __fadd_rn(acc_u, __fmul_rn(av0.z, u1.x));
            acc_u = __fadd_rn(acc_u, __fmul_rn(av0.w, u1.y));
            acc_u = __fadd_rn(acc_u, __fmul_rn(av1.x, u2.x));
            acc_u = __fadd_rn(acc_u, __fmul_rn(av1.y, u2.y));
            acc_u = __fadd_rn(acc_u, __fmul_rn(av1.z, u3.x));
            acc_u = __fadd_rn(acc_u, __fmul_rn(av1.w, u3.y));
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            acc_g += __shfl_down_sync(0xffffffffu, acc_g, offset);
            acc_u += __shfl_down_sync(0xffffffffu, acc_u, offset);
        }
        if (lane == 0) {
            float sg = acc_g / (1.0f + expf(-acc_g));
            mid_out[static_cast<size_t>(tok) * inter + col] = sg * acc_u;
        }
    } else if (warp_id == 0) {
        const uint4* s8 = reinterpret_cast<const uint4*>(sgate_w);
        float acc = 0.0f;
        #pragma unroll 4
        for (int i = lane; i < k8; i += 32) {
            float4 av0 = a4[2 * i];
            float4 av1 = a4[2 * i + 1];
            uint4 sv = s8[i];
            const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(&sv);
            float2 s0 = __bfloat1622float2(sp[0]);
            float2 s1 = __bfloat1622float2(sp[1]);
            float2 s2 = __bfloat1622float2(sp[2]);
            float2 s3 = __bfloat1622float2(sp[3]);
            acc = __fadd_rn(acc, __fmul_rn(av0.x, s0.x));
            acc = __fadd_rn(acc, __fmul_rn(av0.y, s0.y));
            acc = __fadd_rn(acc, __fmul_rn(av0.z, s1.x));
            acc = __fadd_rn(acc, __fmul_rn(av0.w, s1.y));
            acc = __fadd_rn(acc, __fmul_rn(av1.x, s2.x));
            acc = __fadd_rn(acc, __fmul_rn(av1.y, s2.y));
            acc = __fadd_rn(acc, __fmul_rn(av1.z, s3.x));
            acc = __fadd_rn(acc, __fmul_rn(av1.w, s3.y));
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            acc += __shfl_down_sync(0xffffffffu, acc, offset);
        }
        if (lane == 0) {
            sgate_out[tok] = acc;
        }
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
    int rc = launch_linear_bf16_async_impl(
        a_dev, static_cast<const __nv_bfloat16*>(b_bf16_dev), c_dev, m, n, k, nullptr
    );
    if (rc != 0) return rc;
    return static_cast<int>(cudaDeviceSynchronize());
}

extern "C" int phonon_linear_bf16_w_dev_async(
    const float* a_dev, const void* b_bf16_dev, float* c_dev, int m, int n, int k, void* stream
) {
    if (!a_dev || !b_bf16_dev || !c_dev || m <= 0 || n <= 0 || k <= 0) return 1;
    return launch_linear_bf16_async_impl(
        a_dev,
        static_cast<const __nv_bfloat16*>(b_bf16_dev),
        c_dev,
        m, n, k,
        static_cast<cudaStream_t>(stream)
    );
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
        int threads = (dim >= 256) ? 256 : ((dim >= 128) ? 128 : 64);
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
        const int threads = 256;
        const int blocks = (n + threads - 1) / threads;
        silu_mul_kernel<<<blocks, threads>>>(dg, du, dout, n);
        err = cudaGetLastError();
    }
    if (err == cudaSuccess) err = cudaDeviceSynchronize();
    if (err == cudaSuccess) err = cudaMemcpy(out, dout, sb, cudaMemcpyDeviceToHost);
    if (dg) cudaFree(dg);
    if (du) cudaFree(du);
    if (dout) cudaFree(dout);
    return static_cast<int>(err);
}

extern "C" int phonon_silu_mul_dev(
    const float* gate_dev, const float* up_dev, float* out_dev, int n, void* stream
) {
    if (!gate_dev || !up_dev || !out_dev || n <= 0) return 1;
    const int threads = 256;
    const int blocks = (n + threads - 1) / threads;
    silu_mul_kernel<<<blocks, threads, 0, static_cast<cudaStream_t>(stream)>>>(
        gate_dev, up_dev, out_dev, n
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int phonon_embed_repeat_hc_dev(
    const float* emb_dev, float* hidden_dev, int t, int hc_count, int hidden, void* stream
) {
    if (!emb_dev || !hidden_dev || t <= 0 || hc_count <= 0 || hidden <= 0) return 1;
    const int total = t * hc_count * hidden;
    embed_repeat_hc_kernel<<<(total + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        emb_dev, hidden_dev, t, hc_count, hidden
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int phonon_shared_expert_add_dev(
    float* mlp_out_dev, const float* shared_down_dev, const float* shared_gate_dev,
    int t, int hidden, void* stream
) {
    if (!mlp_out_dev || !shared_down_dev || !shared_gate_dev || t <= 0 || hidden <= 0) return 1;
    const int total = t * hidden;
    shared_expert_add_kernel<<<(total + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        mlp_out_dev, shared_down_dev, shared_gate_dev, t, hidden
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int phonon_router_topk_softmax_dev(
    const float* logits_dev,
    uint32_t* out_ids_dev,
    float* out_weights_dev,
    int t, int num_experts, int top_k, int norm_topk_prob,
    void* stream
) {
    if (!logits_dev || !out_ids_dev || !out_weights_dev || t <= 0 ||
        num_experts <= 0 || num_experts > 256 || top_k <= 0 || top_k > 16) {
        return 1;
    }
    launch_pdl(
        router_topk_softmax_kernel, dim3(t), dim3(256), 0, static_cast<cudaStream_t>(stream),
        logits_dev, out_ids_dev, out_weights_dev, t, num_experts, top_k, norm_topk_prob
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int phonon_argmax_top5_dev(
    const float* logits_dev,
    void* scratch_dev,
    uint32_t* out_ids_dev,
    float* out_lps_dev,
    int vocab_size,
    void* stream
) {
    if (!logits_dev || !scratch_dev || !out_ids_dev || !out_lps_dev || vocab_size <= 0) return 1;
    const int nblocks = 64;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    Top5Partial* partials = static_cast<Top5Partial*>(scratch_dev);
    argmax_top5_stage1_kernel<<<nblocks, 256, 0, st>>>(logits_dev, partials, vocab_size);
    argmax_top5_stage2_kernel<<<1, 1, 0, st>>>(partials, nblocks, out_ids_dev, out_lps_dev);
    return static_cast<int>(cudaGetLastError());
}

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
    if (t >= 16 && lowrank >= 8 && hdim >= 64) {
        int rc = launch_linear_bf16_async_impl(
            normed_dev,
            static_cast<const __nv_bfloat16*>(mix_down_bf16_dev),
            gate_down_dev,
            t, lowrank, hdim, st
        );
        if (rc != 0) return rc;
        const int n_down = t * lowrank;
        scale_act_inplace_kernel<<<(n_down + 255) / 256, 256, 0, st>>>(gate_down_dev, n_down, inv_hc, 1);

        rc = launch_linear_bf16_async_impl(
            gate_down_dev,
            static_cast<const __nv_bfloat16*>(mix_up_bf16_dev),
            gate_up_dev,
            t, hdim, lowrank, st
        );
        if (rc != 0) return rc;
        const int n_up = t * hdim;
        scale_act_inplace_kernel<<<(n_up + 255) / 256, 256, 0, st>>>(gate_up_dev, n_up, 1.0f, 2);

        const int mean_total = t * hidden;
        hc_mix_mean_kernel<<<(mean_total + 255) / 256, 256, 0, st>>>(
            gate_up_dev, normed_dev, mixed_out_dev, t, hc_count, hidden
        );
    } else {
        if ((hdim & 7) == 0 && hdim >= 256) {
            hc_mix_down_t1_kernel<<<dim3(lowrank, t), 32, 0, st>>>(
                normed_dev,
                static_cast<const __nv_bfloat16*>(mix_down_bf16_dev),
                gate_down_dev,
                t, lowrank, hdim, inv_hc
            );
        } else if ((hdim & 7) == 0 && hdim >= 64) {
            linear_bf16_w_act_warp_kernel<<<dim3((lowrank + 7) / 8, t), 256, 0, st>>>(
                normed_dev,
                static_cast<const __nv_bfloat16*>(mix_down_bf16_dev),
                gate_down_dev,
                t, lowrank, hdim, inv_hc, 1
            );
        } else {
            linear_bf16_w_act_kernel<<<dim3(lowrank, t), 256, 0, st>>>(
                normed_dev,
                static_cast<const __nv_bfloat16*>(mix_down_bf16_dev),
                gate_down_dev,
                t, lowrank, hdim, inv_hc, 1
            );
        }
        if (hc_count == 4 && (lowrank & 7) == 0 && lowrank <= 1024) {
            hc_mix_up_mean_4_kernel<<<dim3((hidden + 7) / 8, t), 256, 0, st>>>(
                gate_down_dev,
                static_cast<const __nv_bfloat16*>(mix_up_bf16_dev),
                normed_dev,
                mixed_out_dev,
                t, hidden, lowrank
            );
        } else {
            if ((lowrank & 7) == 0 && lowrank >= 64) {
                linear_bf16_w_act_warp_kernel<<<dim3((hdim + 7) / 8, t), 256, 0, st>>>(
                    gate_down_dev,
                    static_cast<const __nv_bfloat16*>(mix_up_bf16_dev),
                    gate_up_dev,
                    t, hdim, lowrank, 1.0f, 2
                );
            } else {
                const int up_threads = (lowrank >= 256) ? 256 : ((lowrank >= 128) ? 128 : 64);
                linear_bf16_w_act_kernel<<<dim3(hdim, t), up_threads, 0, st>>>(
                    gate_down_dev,
                    static_cast<const __nv_bfloat16*>(mix_up_bf16_dev),
                    gate_up_dev,
                    t, hdim, lowrank, 1.0f, 2
                );
            }
            const int mean_total = t * hidden;
            hc_mix_mean_kernel<<<(mean_total + 255) / 256, 256, 0, st>>>(
                gate_up_dev, normed_dev, mixed_out_dev, t, hc_count, hidden
            );
        }
    }
    return static_cast<int>(cudaGetLastError());
}

extern "C" int phonon_hc_mix_bf16_offset_dev(
    const float* hyper_in_dev,
    size_t hyper_in_elem_offset,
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
    if (!hyper_in_dev) return 1;
    return phonon_hc_mix_bf16_dev(
        hyper_in_dev + hyper_in_elem_offset,
        hc_norm_bf16_dev, mix_down_bf16_dev, mix_up_bf16_dev,
        normed_dev, gate_down_dev, gate_up_dev, mixed_out_dev,
        t, hc_count, hidden, lowrank, eps, stream
    );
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
    if (hc_count == 4 && (hidden & 3) == 0 && (hdim & 7) == 0) {
        hc_combine_fused_4_exact_kernel<false><<<t, 256, 0, st>>>(
            hyper_in_dev,
            normed_dev,
            block_out_dev,
            nullptr,
            nullptr,
            static_cast<const __nv_bfloat16*>(block_inject_bf16_dev),
            out_dev,
            t, hidden
        );
        return static_cast<int>(cudaGetLastError());
    }
    const float inv_hc = 1.0f / static_cast<float>(hc_count);
    hc_combine_inj_exact_kernel<<<dim3(hc_count, t), 256, 0, st>>>(
        normed_dev,
        static_cast<const __nv_bfloat16*>(block_inject_bf16_dev),
        inj_dev,
        t, hc_count, hdim, inv_hc
    );
    const int total = t * hdim;
    hc_combine_add_kernel<<<(total + 255) / 256, 256, 0, st>>>(
        hyper_in_dev, block_out_dev, inj_dev, out_dev, t, hc_count, hidden
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int phonon_shared_add_hc_combine_bf16_dev(
    const float* hyper_in_dev,
    const float* normed_dev,
    float* block_out_dev,
    const float* shared_down_dev,
    const float* shared_gate_dev,
    const void* block_inject_bf16_dev,
    float* inj_dev,
    float* out_dev,
    int t, int hc_count, int hidden,
    void* stream
) {
    if (!hyper_in_dev || !normed_dev || !block_out_dev || !shared_down_dev || !shared_gate_dev ||
        !block_inject_bf16_dev || !inj_dev || !out_dev || t <= 0 || hc_count <= 0 || hidden <= 0) {
        return 1;
    }
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    const int hdim = hc_count * hidden;
    if (hc_count == 4 && (hidden & 3) == 0 && (hdim & 7) == 0) {
        hc_combine_fused_4_exact_kernel<true><<<t, 256, 0, st>>>(
            hyper_in_dev,
            normed_dev,
            block_out_dev,
            shared_down_dev,
            shared_gate_dev,
            static_cast<const __nv_bfloat16*>(block_inject_bf16_dev),
            out_dev,
            t, hidden
        );
        return static_cast<int>(cudaGetLastError());
    }
    const int stotal = t * hidden;
    shared_expert_add_kernel<<<(stotal + 255) / 256, 256, 0, st>>>(
        block_out_dev, shared_down_dev, shared_gate_dev, t, hidden
    );
    return phonon_hc_combine_bf16_dev(
        hyper_in_dev, normed_dev, block_out_dev, block_inject_bf16_dev,
        inj_dev, out_dev, t, hc_count, hidden, stream
    );
}

extern "C" int phonon_shared_expert_gate_up_silu_sgate_dev(
    const float* x_dev,
    const void* gate_w_bf16_dev,
    const void* up_w_bf16_dev,
    const void* sgate_w_bf16_dev,
    float* mid_out_dev,
    float* sgate_out_dev,
    int t, int inter, int hidden,
    void* stream
) {
    if (!x_dev || !gate_w_bf16_dev || !up_w_bf16_dev || !sgate_w_bf16_dev ||
        !mid_out_dev || !sgate_out_dev || t <= 0 || inter <= 0 || hidden <= 0 || (hidden & 7) != 0) {
        return 1;
    }
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    dim3 grid((inter + 3) / 4 + 1, t);
    shared_expert_gate_up_silu_sgate_kernel<<<grid, 128, 0, st>>>(
        x_dev,
        static_cast<const __nv_bfloat16*>(gate_w_bf16_dev),
        static_cast<const __nv_bfloat16*>(up_w_bf16_dev),
        static_cast<const __nv_bfloat16*>(sgate_w_bf16_dev),
        mid_out_dev,
        sgate_out_dev,
        t, inter, hidden
    );
    return static_cast<int>(cudaGetLastError());
}

// Add emb [t, hidden] to every HC branch of h [t, hc_count * hidden] in-place.
__global__ void hc_add_broadcast_kernel(
    float* __restrict__ h,
    const float* __restrict__ emb,
    int t, int hc_count, int hidden
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int hdim = hc_count * hidden;
    const int total = t * hdim;
    if (idx >= total) return;
    const int tok = idx / hdim;
    const int col = idx % hidden;
    h[idx] += emb[static_cast<size_t>(tok) * hidden + col];
}

extern "C" int phonon_hc_add_broadcast_dev(
    float* h_dev,
    const float* emb_dev,
    int t, int hc_count, int hidden,
    void* stream
) {
    if (!h_dev || !emb_dev || t <= 0 || hc_count <= 0 || hidden <= 0) return 1;
    const int total = t * hc_count * hidden;
    const int blocks = (total + 255) / 256;
    hc_add_broadcast_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        h_dev, emb_dev, t, hc_count, hidden
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int phonon_gemma_rmsnorm_dev(
    const float* x_dev,
    const float* w_dev,
    float* out_dev,
    int rows, int dim, float eps,
    void* stream
) {
    if (!x_dev || !w_dev || !out_dev || rows <= 0 || dim <= 0) return 1;
    gemma_rmsnorm_kernel<<<rows, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        x_dev, w_dev, out_dev, rows, dim, eps
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int phonon_argmax_top5_row_dev(
    const float* logits_dev,
    size_t logits_row_offset,
    void* scratch_dev,
    unsigned int* out_ids_dev,
    size_t out_offset,
    float* out_lps_dev,
    int vocab_size,
    void* stream
) {
    return phonon_argmax_top5_dev(
        logits_dev + logits_row_offset,
        scratch_dev,
        out_ids_dev + out_offset,
        out_lps_dev + out_offset,
        vocab_size,
        stream
    );
}


__global__ void f32_to_bf16_slice_kernel(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    size_t dst_offset,
    size_t count
) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < count) {
        dst[dst_offset + idx] = __float2bfloat16(src[idx]);
    }
}

__global__ void bf16_to_f32_slice_kernel(
    const __nv_bfloat16* __restrict__ src,
    size_t src_offset,
    float* __restrict__ dst,
    size_t count
) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < count) {
        dst[idx] = __bfloat162float(src[src_offset + idx]);
    }
}

extern "C" int phonon_grouped_gemma_rmsnorm_bf16w_dev(
    const float* hyper_in_dev,
    const void* hc_norm_bf16_dev,
    float* normed_dev,
    int t, int hc_count, int hidden, float eps,
    void* stream
) {
    if (!hyper_in_dev || !hc_norm_bf16_dev || !normed_dev || t <= 0 || hc_count <= 0 || hidden <= 0) {
        return 1;
    }
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    grouped_gemma_rmsnorm_bf16w_kernel<<<t * hc_count, 256, 0, st>>>(
        hyper_in_dev,
        static_cast<const __nv_bfloat16*>(hc_norm_bf16_dev),
        normed_dev,
        t, hc_count, hidden, eps
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int phonon_f32_to_bf16_slice_dev(
    const float* src_f32,
    void* dst_bf16,
    size_t dst_elem_offset,
    size_t count,
    void* stream
) {
    if (count == 0) return 0;
    if (!src_f32 || !dst_bf16) return 1;
    int blocks = static_cast<int>((count + 255) / 256);
    f32_to_bf16_slice_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        src_f32, static_cast<__nv_bfloat16*>(dst_bf16), dst_elem_offset, count
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int phonon_bf16_to_f32_slice_dev(
    const void* src_bf16,
    size_t src_elem_offset,
    float* dst_f32,
    size_t count,
    void* stream
) {
    if (count == 0) return 0;
    if (!src_bf16 || !dst_f32) return 1;
    int blocks = static_cast<int>((count + 255) / 256);
    bf16_to_f32_slice_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(src_bf16), src_elem_offset, dst_f32, count
    );
    return static_cast<int>(cudaGetLastError());
}
