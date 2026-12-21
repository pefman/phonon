// Hand-written CUDA kernels for dense linear layers, GemmaRMSNorm, SiLU-mul,
// hyper-connection mix/combine, router topk_softmax, greedy top5, and cuBLAS tensor-core prefill GEMM.

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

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
__global__ void linear_bf16_w_warp_kernel(
    const float* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    float* __restrict__ c,
    int m, int n, int k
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
    if (m >= 16 && n >= 8 && k >= 64 && !cb.exact_prefill && cb.handle) {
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
        dim3 grid((n + 7) / 8, m);
        linear_bf16_w_warp_kernel<<<grid, 256, 0, st>>>(a_dev, b_bf16_dev, c_dev, m, n, k);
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
    const float* row = logits + static_cast<size_t>(tok) * num_experts;

    __shared__ float s_val[256];
    __shared__ float s_prob[256];
    __shared__ int s_idx[256];

    float v = (tid < num_experts) ? row[tid] : -INFINITY;
    s_val[tid] = v;
    __syncthreads();

    // Block max
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) {
            s_val[tid] = fmaxf(s_val[tid], s_val[tid + st]);
        }
        __syncthreads();
    }
    const float max_v = s_val[0];

    float ex = (tid < num_experts) ? expf(v - max_v) : 0.0f;
    s_prob[tid] = ex;
    s_val[tid] = ex;
    __syncthreads();

    // Block sum
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) {
            s_val[tid] += s_val[tid + st];
        }
        __syncthreads();
    }
    const float inv_sum = 1.0f / s_val[0];
    if (tid < num_experts) {
        s_prob[tid] = ex * inv_sum;
    } else {
        s_prob[tid] = -1.0f;
    }
    __syncthreads();

    __shared__ uint32_t chosen_id[16];
    __shared__ float chosen_w[16];

    for (int k = 0; k < top_k; ++k) {
        s_val[tid] = s_prob[tid];
        s_idx[tid] = tid;
        __syncthreads();

        for (int st = 128; st > 0; st >>= 1) {
            if (tid < st) {
                float a = s_val[tid];
                float b = s_val[tid + st];
                int ia = s_idx[tid];
                int ib = s_idx[tid + st];
                if (b > a || (b == a && ib < ia)) {
                    s_val[tid] = b;
                    s_idx[tid] = ib;
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            int best = s_idx[0];
            chosen_id[k] = static_cast<uint32_t>(best);
            chosen_w[k] = s_val[0];
            s_prob[best] = -1.0f;
        }
        __syncthreads();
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
    // Process in 1024-element tiles: 128 threads load 8 elems each (coalesced uint4/float4),
    // thread 0 accumulates sequentially from shared memory -> bit-identical to CPU, ~3 us/call!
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
    router_topk_softmax_kernel<<<t, 256, 0, static_cast<cudaStream_t>(stream)>>>(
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
    } else {
        if ((hdim & 7) == 0 && hdim >= 64) {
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
    }
    const int mean_total = t * hidden;
    hc_mix_mean_kernel<<<(mean_total + 255) / 256, 256, 0, st>>>(
        gate_up_dev, normed_dev, mixed_out_dev, t, hc_count, hidden
    );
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
