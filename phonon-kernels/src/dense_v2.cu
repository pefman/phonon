// Phonon format v2 dense CUDA kernels for Blackwell (sm_120):
//   - INT8_ROW (codec 260): per-row symmetric int8 + f32 scale
//   - FP8_E4M3_ROW (codec 261): per-row E4M3FN + f32 scale (hyper-connections)
//
// Decode (m <= 16): high-bandwidth 128-bit uint4 vectorized warp GEMV with
// bitwise batch invariance for m in {1, 2, 3, 4} (multi-row tile loads weights
// once and accumulates each row in identical lane / K-loop order).
// Prefill (m > 16): streaming dequant to reusable BF16 scratch + cuBLAS TC GEMM
// (Phase 2), upgradable to native cuBLASLt INT8 TC GEMM in Phase 4.

#include <cublas_v2.h>
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include "pdl.cuh"

namespace {

// ---- Unpack helpers -------------------------------------------------------

__device__ __forceinline__ float4 unpack_i8x4_f32(uint32_t packed) {
    int8_t b0 = static_cast<int8_t>(packed & 0xFFu);
    int8_t b1 = static_cast<int8_t>((packed >> 8) & 0xFFu);
    int8_t b2 = static_cast<int8_t>((packed >> 16) & 0xFFu);
    int8_t b3 = static_cast<int8_t>((packed >> 24) & 0xFFu);
    return make_float4(static_cast<float>(b0), static_cast<float>(b1),
                       static_cast<float>(b2), static_cast<float>(b3));
}

__device__ __forceinline__ float4 unpack_e4m3x4_f32(uint32_t packed) {
    __nv_fp8x2_storage_t lo = static_cast<__nv_fp8x2_storage_t>(packed & 0xFFFFu);
    __nv_fp8x2_storage_t hi = static_cast<__nv_fp8x2_storage_t>((packed >> 16) & 0xFFFFu);
    __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2(lo, __NV_E4M3);
    __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2(hi, __NV_E4M3);
    float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

__device__ __forceinline__ float e4m3_byte_to_f32(uint8_t b) {
    __half_raw h = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(b), __NV_E4M3);
    return __half2float(*reinterpret_cast<const __half*>(&h));
}

// ---- Reusable cuBLAS + scratch state for v2 prefill -----------------------

enum LtPlanKind { LT_INT8_I32 = 0, LT_FP8_F32 = 1, LT_FP8_BF16 = 2 };

struct LtPlanEntry {
    bool valid = false;
    int kind = 0;
    int m_pad = 0;
    int n = 0;
    int k = 0;
    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr;
    cublasLtMatrixLayout_t b_desc = nullptr;
    cublasLtMatrixLayout_t c_desc = nullptr;
    cublasLtMatmulAlgo_t algo{};
};

constexpr int LT_PLAN_CACHE_SIZE = 64;

struct CublasV2State {
    cublasHandle_t handle = nullptr;
    cublasLtHandle_t lt_handle = nullptr;
    bool w8a8_enabled = true;
    bool fp8_hc_enabled = true;
    bool hc_normed_bf16_enabled = true;
    bool last_normed_is_bf16 = false;
    __nv_bfloat16* a_bf16 = nullptr;
    size_t a_bf16_cap = 0;
    __nv_bfloat16* b_bf16 = nullptr;
    size_t b_bf16_cap = 0;
    int8_t* a_i8 = nullptr;
    size_t a_i8_cap = 0;
    float* a_scales = nullptr;
    size_t a_scales_cap = 0;
    int32_t* c_i32 = nullptr;
    size_t c_i32_cap = 0;
    uint8_t* a_fp8 = nullptr;
    size_t a_fp8_cap = 0;
    float* a_fp8_scales = nullptr;
    size_t a_fp8_scales_cap = 0;
    uint8_t* gd_fp8 = nullptr;
    size_t gd_fp8_cap = 0;
    float* gd_scales = nullptr;
    size_t gd_scales_cap = 0;
    float* one_f32 = nullptr;
    void* lt_ws = nullptr;
    size_t lt_ws_bytes = 0;
    LtPlanEntry lt_plans[LT_PLAN_CACHE_SIZE];
    int lt_plan_next = 0;
};

CublasV2State& get_cublas_v2_state() {
    static CublasV2State st;
    if (!st.handle) {
        cublasCreate(&st.handle);
        cublasSetMathMode(st.handle, CUBLAS_DEFAULT_MATH);
        if (getenv("PHONON_NO_FP8_HC") != nullptr) {
            st.fp8_hc_enabled = false;
        }
        if (getenv("PHONON_NO_HC_NORMED_BF16") != nullptr) {
            st.hc_normed_bf16_enabled = false;
        }
        if (getenv("PHONON_NO_W8A8_PREFILL") != nullptr) {
            st.w8a8_enabled = false;
        } else if (cublasLtCreate(&st.lt_handle) == CUBLAS_STATUS_SUCCESS) {
            st.lt_ws_bytes = 32ULL * 1024ULL * 1024ULL;
            if (cudaMalloc(&st.lt_ws, st.lt_ws_bytes) != cudaSuccess) {
                st.lt_ws = nullptr;
                st.lt_ws_bytes = 0;
            }
            if (cudaMalloc(&st.one_f32, sizeof(float)) == cudaSuccess) {
                float one = 1.0f;
                cudaMemcpy(st.one_f32, &one, sizeof(float), cudaMemcpyHostToDevice);
            } else {
                st.one_f32 = nullptr;
            }
        } else {
            st.lt_handle = nullptr;
            st.w8a8_enabled = false;
        }
    }
    return st;
}

const LtPlanEntry* get_or_create_lt_plan(CublasV2State& cb, int kind, int m_pad, int n, int k) {
    if (!cb.lt_handle) return nullptr;
    for (int i = 0; i < LT_PLAN_CACHE_SIZE; ++i) {
        const LtPlanEntry& e = cb.lt_plans[i];
        if (e.valid && e.kind == kind && e.m_pad == m_pad && e.n == n && e.k == k) {
            return &e;
        }
    }
    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr, b_desc = nullptr, c_desc = nullptr;
    cublasOperation_t trans_a = CUBLAS_OP_T;
    cublasOperation_t trans_b = CUBLAS_OP_N;
    cublasStatus_t stat = CUBLAS_STATUS_NOT_SUPPORTED;
    if (kind == LT_INT8_I32) {
        stat = cublasLtMatmulDescCreate(&op_desc, CUBLAS_COMPUTE_32I, CUDA_R_32I);
        if (stat == CUBLAS_STATUS_SUCCESS) {
            cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a));
            cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b));
            stat = cublasLtMatrixLayoutCreate(&a_desc, CUDA_R_8I, k, n, k);
            if (stat == CUBLAS_STATUS_SUCCESS) stat = cublasLtMatrixLayoutCreate(&b_desc, CUDA_R_8I, k, m_pad, k);
            if (stat == CUBLAS_STATUS_SUCCESS) stat = cublasLtMatrixLayoutCreate(&c_desc, CUDA_R_32I, n, m_pad, n);
        }
    } else if (kind == LT_FP8_F32 || kind == LT_FP8_BF16) {
        if (!cb.one_f32) return nullptr;
        stat = cublasLtMatmulDescCreate(&op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        if (stat == CUBLAS_STATUS_SUCCESS) {
            cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a));
            cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b));
            cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &cb.one_f32, sizeof(cb.one_f32));
            cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &cb.one_f32, sizeof(cb.one_f32));
            cudaDataType_t out_ty = (kind == LT_FP8_BF16) ? CUDA_R_16BF : CUDA_R_32F;
            stat = cublasLtMatrixLayoutCreate(&a_desc, CUDA_R_8F_E4M3, k, n, k);
            if (stat == CUBLAS_STATUS_SUCCESS) stat = cublasLtMatrixLayoutCreate(&b_desc, CUDA_R_8F_E4M3, k, m_pad, k);
            if (stat == CUBLAS_STATUS_SUCCESS) stat = cublasLtMatrixLayoutCreate(&c_desc, out_ty, n, m_pad, n);
        }
    }
    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulHeuristicResult_t heur{};
    int returned = 0;
    if (stat == CUBLAS_STATUS_SUCCESS) {
        stat = cublasLtMatmulPreferenceCreate(&pref);
        if (stat == CUBLAS_STATUS_SUCCESS) {
            cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &cb.lt_ws_bytes, sizeof(cb.lt_ws_bytes));
            stat = cublasLtMatmulAlgoGetHeuristic(cb.lt_handle, op_desc, a_desc, b_desc, c_desc, c_desc, pref, 1, &heur, &returned);
        }
    }
    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    if (stat != CUBLAS_STATUS_SUCCESS || returned <= 0) {
        if (c_desc) cublasLtMatrixLayoutDestroy(c_desc);
        if (b_desc) cublasLtMatrixLayoutDestroy(b_desc);
        if (a_desc) cublasLtMatrixLayoutDestroy(a_desc);
        if (op_desc) cublasLtMatmulDescDestroy(op_desc);
        return nullptr;
    }
    int slot = cb.lt_plan_next;
    cb.lt_plan_next = (cb.lt_plan_next + 1) % LT_PLAN_CACHE_SIZE;
    LtPlanEntry& dst = cb.lt_plans[slot];
    if (dst.valid) {
        if (dst.c_desc) cublasLtMatrixLayoutDestroy(dst.c_desc);
        if (dst.b_desc) cublasLtMatrixLayoutDestroy(dst.b_desc);
        if (dst.a_desc) cublasLtMatrixLayoutDestroy(dst.a_desc);
        if (dst.op_desc) cublasLtMatmulDescDestroy(dst.op_desc);
    }
    dst.valid = true;
    dst.kind = kind;
    dst.m_pad = m_pad;
    dst.n = n;
    dst.k = k;
    dst.op_desc = op_desc;
    dst.a_desc = a_desc;
    dst.b_desc = b_desc;
    dst.c_desc = c_desc;
    dst.algo = heur.algo;
    return &dst;
}

template <typename T>
int ensure_scratch_typed(T** ptr, size_t* cap, size_t need, size_t min_cap) {
    if (*cap >= need && *ptr != nullptr) return 0;
    if (*ptr) {
        cudaFree(*ptr);
        *ptr = nullptr;
        *cap = 0;
    }
    size_t alloc = need > min_cap ? need : min_cap;
    cudaError_t err = cudaMalloc(ptr, alloc * sizeof(T));
    if (err != cudaSuccess) return static_cast<int>(err);
    *cap = alloc;
    return 0;
}

// Per-token symmetric INT8 quantization: a_f32 [m, k] -> a_i8 [m_pad, k] + a_scales [m_pad].
// Rows r >= m are zeroed so cuBLASLt INT8 GEMM can run on m_pad = align4(m).
__global__ void quantize_f32_to_i8_row_kernel(
    const float* __restrict__ a,
    int8_t* __restrict__ a_i8,
    float* __restrict__ a_scales,
    int m, int m_pad, int k
) {
    const int row = blockIdx.x;
    if (row >= m_pad) return;
    int8_t* dst = a_i8 + static_cast<size_t>(row) * static_cast<size_t>(k);
    if (row >= m) {
        for (int c = threadIdx.x; c < k; c += blockDim.x) dst[c] = 0;
        if (threadIdx.x == 0) a_scales[row] = 0.0f;
        return;
    }
    const float* src = a + static_cast<size_t>(row) * static_cast<size_t>(k);
    float local_max = 0.0f;
    if ((k & 3) == 0) {
        const float4* s4 = reinterpret_cast<const float4*>(src);
        const int k4 = k >> 2;
        for (int i = threadIdx.x; i < k4; i += blockDim.x) {
            float4 v = s4[i];
            local_max = fmaxf(local_max, fabsf(v.x));
            local_max = fmaxf(local_max, fabsf(v.y));
            local_max = fmaxf(local_max, fabsf(v.z));
            local_max = fmaxf(local_max, fabsf(v.w));
        }
    } else {
        for (int c = threadIdx.x; c < k; c += blockDim.x) {
            local_max = fmaxf(local_max, fabsf(src[c]));
        }
    }
    __shared__ float smem[256];
    smem[threadIdx.x] = local_max;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] = fmaxf(smem[threadIdx.x], smem[threadIdx.x + s]);
        __syncthreads();
    }
    const float sc = fmaxf(smem[0] / 127.0f, 1e-12f);
    const float inv_sc = 1.0f / sc;
    if (threadIdx.x == 0) a_scales[row] = sc;

    if ((k & 3) == 0) {
        const float4* s4 = reinterpret_cast<const float4*>(src);
        uint32_t* d4 = reinterpret_cast<uint32_t*>(dst);
        const int k4 = k >> 2;
        for (int i = threadIdx.x; i < k4; i += blockDim.x) {
            float4 v = s4[i];
            int q0 = __float2int_rn(fminf(fmaxf(v.x * inv_sc, -127.0f), 127.0f));
            int q1 = __float2int_rn(fminf(fmaxf(v.y * inv_sc, -127.0f), 127.0f));
            int q2 = __float2int_rn(fminf(fmaxf(v.z * inv_sc, -127.0f), 127.0f));
            int q3 = __float2int_rn(fminf(fmaxf(v.w * inv_sc, -127.0f), 127.0f));
            uint32_t packed = (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))))
                            | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8)
                            | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16)
                            | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
            d4[i] = packed;
        }
    } else {
        for (int c = threadIdx.x; c < k; c += blockDim.x) {
            int q = __float2int_rn(fminf(fmaxf(src[c] * inv_sc, -127.0f), 127.0f));
            dst[c] = static_cast<int8_t>(q);
        }
    }
}

// Epilogue: c_f32[r, col] = (float)c_i32[r, col] * a_scales[r] * w_scales[col]
__global__ void scale_i32_to_f32_epilogue_kernel(
    const int32_t* __restrict__ c_i32,
    const float* __restrict__ a_scales,
    const float* __restrict__ w_scales,
    float* __restrict__ c_f32,
    int m, int n
) {
    if ((n & 3) == 0) {
        const size_t total4 = (static_cast<size_t>(m) * static_cast<size_t>(n)) >> 2;
        const size_t idx4 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (idx4 >= total4) return;
        const int n4 = n >> 2;
        const int row = static_cast<int>(idx4 / n4);
        const int col4 = static_cast<int>(idx4 % n4);
        const float asc = a_scales[row];
        const int4 iv = reinterpret_cast<const int4*>(c_i32)[idx4];
        const float4 wv = reinterpret_cast<const float4*>(w_scales)[col4];
        float4 out;
        out.x = static_cast<float>(iv.x) * asc * wv.x;
        out.y = static_cast<float>(iv.y) * asc * wv.y;
        out.z = static_cast<float>(iv.z) * asc * wv.z;
        out.w = static_cast<float>(iv.w) * asc * wv.w;
        reinterpret_cast<float4*>(c_f32)[idx4] = out;
    } else {
        const size_t total = static_cast<size_t>(m) * static_cast<size_t>(n);
        const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (idx >= total) return;
        const int row = static_cast<int>(idx / n);
        const int col = static_cast<int>(idx % n);
        c_f32[idx] = static_cast<float>(c_i32[idx]) * a_scales[row] * w_scales[col];
    }
}

int launch_w8a8_int8_lt_prequant(
    CublasV2State& cb,
    const int8_t* codes_dev,
    const float* scales_dev,
    float* c_dev,
    int m, int m_pad, int n, int k,
    cudaStream_t st
) {
    if (!cb.w8a8_enabled || !cb.lt_handle) return -1;
    if ((n & 3) != 0 || (k & 15) != 0 || n < 16 || k < 64) return -1;
    const size_t need_c = static_cast<size_t>(m_pad) * static_cast<size_t>(n);
    if (ensure_scratch_typed(&cb.c_i32, &cb.c_i32_cap, need_c, 2048ULL * 8192ULL) != 0) return -1;
    const LtPlanEntry* plan = get_or_create_lt_plan(cb, LT_INT8_I32, m_pad, n, k);
    if (!plan) return -1;
    const int32_t alpha = 1;
    const int32_t beta = 0;
    cublasStatus_t stat = cublasLtMatmul(
        cb.lt_handle, plan->op_desc,
        &alpha,
        codes_dev, plan->a_desc,
        cb.a_i8, plan->b_desc,
        &beta,
        cb.c_i32, plan->c_desc,
        cb.c_i32, plan->c_desc,
        &plan->algo,
        cb.lt_ws, cb.lt_ws_bytes,
        st
    );
    if (stat != CUBLAS_STATUS_SUCCESS) return -1;
    const size_t total4 = (static_cast<size_t>(m) * static_cast<size_t>(n)) >> 2;
    scale_i32_to_f32_epilogue_kernel<<<static_cast<int>((total4 + 255) / 256), 256, 0, st>>>(
        cb.c_i32, cb.a_scales, scales_dev, c_dev, m, n
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int try_launch_w8a8_int8_lt(
    CublasV2State& cb,
    const float* a_dev,
    const int8_t* codes_dev,
    const float* scales_dev,
    float* c_dev,
    int m, int n, int k,
    cudaStream_t st
) {
    if (!cb.w8a8_enabled || !cb.lt_handle) return -1;
    if ((n & 3) != 0 || (k & 15) != 0 || n < 16 || k < 64) return -1;
    const int m_pad = (m + 3) & ~3;
    const size_t need_a = static_cast<size_t>(m_pad) * static_cast<size_t>(k);
    if (ensure_scratch_typed(&cb.a_i8, &cb.a_i8_cap, need_a, 2048ULL * 8192ULL) != 0) return -1;
    if (ensure_scratch_typed(&cb.a_scales, &cb.a_scales_cap, static_cast<size_t>(m_pad), 4096ULL) != 0) return -1;
    quantize_f32_to_i8_row_kernel<<<m_pad, 256, 0, st>>>(a_dev, cb.a_i8, cb.a_scales, m, m_pad, k);
    if (cudaGetLastError() != cudaSuccess) return -1;
    return launch_w8a8_int8_lt_prequant(cb, codes_dev, scales_dev, c_dev, m, m_pad, n, k, st);
}

__device__ __forceinline__ uint32_t f32x4_to_e4m3x4(float4 v, float inv_sc) {
    __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(make_float2(v.x * inv_sc, v.y * inv_sc), __NV_SATFINITE, __NV_E4M3);
    __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(make_float2(v.z * inv_sc, v.w * inv_sc), __NV_SATFINITE, __NV_E4M3);
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__global__ void quantize_f32_to_fp8_row_kernel(
    const float* __restrict__ a,
    uint8_t* __restrict__ a_fp8,
    float* __restrict__ a_scales,
    int m, int m_pad, int k
) {
    const int row = blockIdx.x;
    if (row >= m_pad) return;
    uint8_t* dst = a_fp8 + static_cast<size_t>(row) * static_cast<size_t>(k);
    if (row >= m) {
        for (int c = threadIdx.x; c < k; c += blockDim.x) dst[c] = 0;
        if (threadIdx.x == 0) a_scales[row] = 0.0f;
        return;
    }
    const float* src = a + static_cast<size_t>(row) * static_cast<size_t>(k);
    float local_max = 0.0f;
    if ((k & 3) == 0) {
        const float4* s4 = reinterpret_cast<const float4*>(src);
        const int k4 = k >> 2;
        for (int i = threadIdx.x; i < k4; i += blockDim.x) {
            float4 v = s4[i];
            local_max = fmaxf(local_max, fabsf(v.x));
            local_max = fmaxf(local_max, fabsf(v.y));
            local_max = fmaxf(local_max, fabsf(v.z));
            local_max = fmaxf(local_max, fabsf(v.w));
        }
    } else {
        for (int c = threadIdx.x; c < k; c += blockDim.x) local_max = fmaxf(local_max, fabsf(src[c]));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_max = fmaxf(local_max, __shfl_down_sync(0xffffffffu, local_max, off));
    __shared__ float smem[8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0x000000ffu, v, off));
        if (lane == 0) smem[0] = fmaxf(v / 448.0f, 1e-12f);
    }
    __syncthreads();
    const float sc = smem[0];
    const float inv_sc = 1.0f / sc;
    if (threadIdx.x == 0) a_scales[row] = sc;
    if ((k & 3) == 0) {
        const float4* s4 = reinterpret_cast<const float4*>(src);
        uint32_t* d4 = reinterpret_cast<uint32_t*>(dst);
        const int k4 = k >> 2;
        for (int i = threadIdx.x; i < k4; i += blockDim.x) {
            d4[i] = f32x4_to_e4m3x4(s4[i], inv_sc);
        }
    } else {
        for (int c = threadIdx.x; c < k; c += blockDim.x) {
            dst[c] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(src[c] * inv_sc, __NV_SATFINITE, __NV_E4M3));
        }
    }
}

__global__ void scale_f32_epilogue_kernel(
    const float* __restrict__ c_raw,
    const float* __restrict__ a_scales,
    const float* __restrict__ w_scales,
    float* __restrict__ c_out,
    int m, int n
) {
    if ((n & 3) == 0) {
        const size_t total4 = (static_cast<size_t>(m) * static_cast<size_t>(n)) >> 2;
        const size_t idx4 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (idx4 >= total4) return;
        const int n4 = n >> 2;
        const int row = static_cast<int>(idx4 / n4);
        const int col4 = static_cast<int>(idx4 % n4);
        const float asc = a_scales[row];
        const float4 rv = reinterpret_cast<const float4*>(c_raw)[idx4];
        const float4 wv = reinterpret_cast<const float4*>(w_scales)[col4];
        reinterpret_cast<float4*>(c_out)[idx4] = make_float4(
            rv.x * asc * wv.x, rv.y * asc * wv.y, rv.z * asc * wv.z, rv.w * asc * wv.w
        );
    } else {
        const size_t total = static_cast<size_t>(m) * static_cast<size_t>(n);
        const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (idx >= total) return;
        const int row = static_cast<int>(idx / n);
        const int col = static_cast<int>(idx % n);
        c_out[idx] = c_raw[idx] * a_scales[row] * w_scales[col];
    }
}

int try_launch_w8a8_fp8_lt(
    CublasV2State& cb,
    const float* a_dev,
    const uint8_t* codes_dev,
    const float* scales_dev,
    float* c_dev,
    int m, int n, int k,
    cudaStream_t st
) {
    if (!cb.w8a8_enabled || !cb.fp8_hc_enabled || !cb.lt_handle) return -1;
    if ((n & 15) != 0 || (k & 15) != 0 || n < 16 || k < 64) return -1;
    const int m_pad = (m + 15) & ~15;
    const LtPlanEntry* plan = get_or_create_lt_plan(cb, LT_FP8_F32, m_pad, n, k);
    if (!plan) return -1;
    const size_t need_a = static_cast<size_t>(m_pad) * static_cast<size_t>(k);
    const size_t need_c = static_cast<size_t>(m_pad) * static_cast<size_t>(n);
    if (ensure_scratch_typed(&cb.a_fp8, &cb.a_fp8_cap, need_a, 2048ULL * 8192ULL) != 0) return -1;
    if (ensure_scratch_typed(&cb.a_fp8_scales, &cb.a_fp8_scales_cap, static_cast<size_t>(m_pad), 4096ULL) != 0) return -1;
    if (ensure_scratch_typed(&cb.c_i32, &cb.c_i32_cap, need_c, 2048ULL * 8192ULL) != 0) return -1;
    quantize_f32_to_fp8_row_kernel<<<m_pad, 256, 0, st>>>(a_dev, cb.a_fp8, cb.a_fp8_scales, m, m_pad, k);
    if (cudaGetLastError() != cudaSuccess) return -1;
    float* c_raw = reinterpret_cast<float*>(cb.c_i32);
    const float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t stat = cublasLtMatmul(
        cb.lt_handle, plan->op_desc,
        &alpha,
        codes_dev, plan->a_desc,
        cb.a_fp8, plan->b_desc,
        &beta,
        c_raw, plan->c_desc,
        c_raw, plan->c_desc,
        &plan->algo,
        cb.lt_ws, cb.lt_ws_bytes,
        st
    );
    if (stat != CUBLAS_STATUS_SUCCESS) return -1;
    const size_t total4 = (static_cast<size_t>(m) * static_cast<size_t>(n)) >> 2;
    scale_f32_epilogue_kernel<<<static_cast<int>((total4 + 255) / 256), 256, 0, st>>>(
        c_raw, cb.a_fp8_scales, scales_dev, c_dev, m, n
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

__global__ void f32_to_bf16_v2_kernel(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    size_t n
) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = __float2bfloat16(src[i]);
    }
}

__global__ void dequant_int8_row_to_bf16_kernel(
    const int8_t* __restrict__ codes,
    const float* __restrict__ scales,
    __nv_bfloat16* __restrict__ out,
    int n, int k
) {
    // 16 elements per thread when k % 16 == 0, else 1 element per thread
    const size_t total = static_cast<size_t>(n) * static_cast<size_t>(k);
    if ((k & 15) == 0) {
        const size_t idx16 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        const size_t total16 = total >> 4;
        if (idx16 >= total16) return;
        const int k16 = k >> 4;
        const int row = static_cast<int>(idx16 / k16);
        const float sc = scales[row];
        const uint4 cv = reinterpret_cast<const uint4*>(codes)[idx16];
        float4 f0 = unpack_i8x4_f32(cv.x);
        float4 f1 = unpack_i8x4_f32(cv.y);
        float4 f2 = unpack_i8x4_f32(cv.z);
        float4 f3 = unpack_i8x4_f32(cv.w);
        __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(out + (idx16 << 4));
        dst[0] = __floats2bfloat162_rn(f0.x * sc, f0.y * sc);
        dst[1] = __floats2bfloat162_rn(f0.z * sc, f0.w * sc);
        dst[2] = __floats2bfloat162_rn(f1.x * sc, f1.y * sc);
        dst[3] = __floats2bfloat162_rn(f1.z * sc, f1.w * sc);
        dst[4] = __floats2bfloat162_rn(f2.x * sc, f2.y * sc);
        dst[5] = __floats2bfloat162_rn(f2.z * sc, f2.w * sc);
        dst[6] = __floats2bfloat162_rn(f3.x * sc, f3.y * sc);
        dst[7] = __floats2bfloat162_rn(f3.z * sc, f3.w * sc);
    } else {
        const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (idx >= total) return;
        const int row = static_cast<int>(idx / k);
        out[idx] = __float2bfloat16(static_cast<float>(codes[idx]) * scales[row]);
    }
}

__global__ void dequant_fp8_row_to_bf16_kernel(
    const uint8_t* __restrict__ codes,
    const float* __restrict__ scales,
    __nv_bfloat16* __restrict__ out,
    int n, int k
) {
    const size_t total = static_cast<size_t>(n) * static_cast<size_t>(k);
    if ((k & 15) == 0) {
        const size_t idx16 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        const size_t total16 = total >> 4;
        if (idx16 >= total16) return;
        const int k16 = k >> 4;
        const int row = static_cast<int>(idx16 / k16);
        const float sc = scales[row];
        const uint4 cv = reinterpret_cast<const uint4*>(codes)[idx16];
        float4 f0 = unpack_e4m3x4_f32(cv.x);
        float4 f1 = unpack_e4m3x4_f32(cv.y);
        float4 f2 = unpack_e4m3x4_f32(cv.z);
        float4 f3 = unpack_e4m3x4_f32(cv.w);
        __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(out + (idx16 << 4));
        dst[0] = __floats2bfloat162_rn(f0.x * sc, f0.y * sc);
        dst[1] = __floats2bfloat162_rn(f0.z * sc, f0.w * sc);
        dst[2] = __floats2bfloat162_rn(f1.x * sc, f1.y * sc);
        dst[3] = __floats2bfloat162_rn(f1.z * sc, f1.w * sc);
        dst[4] = __floats2bfloat162_rn(f2.x * sc, f2.y * sc);
        dst[5] = __floats2bfloat162_rn(f2.z * sc, f2.w * sc);
        dst[6] = __floats2bfloat162_rn(f3.x * sc, f3.y * sc);
        dst[7] = __floats2bfloat162_rn(f3.z * sc, f3.w * sc);
    } else {
        const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (idx >= total) return;
        const int row = static_cast<int>(idx / k);
        out[idx] = __float2bfloat16(e4m3_byte_to_f32(codes[idx]) * scales[row]);
    }
}

// ---- INT8_ROW GEMV (m=1 and multi-row m=2..4 bit-exact) -------------------

__global__ void linear_int8_row_warp_kernel(
    const float* __restrict__ a,
    const int8_t* __restrict__ codes,
    const float* __restrict__ scales,
    float* __restrict__ c,
    int m, int n, int k
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col = blockIdx.x * 8 + warp_id;
    const int row = blockIdx.y;
    if (row >= m || col >= n) return;

    const float4* a4 = reinterpret_cast<const float4*>(a + static_cast<size_t>(row) * k);
    const uint4* b16 = reinterpret_cast<const uint4*>(codes + static_cast<size_t>(col) * k);
    const int k16 = k >> 4;

    uint4 bv_first = (lane < k16) ? b16[lane] : make_uint4(0, 0, 0, 0);
    pdl_wait();
    float acc = 0.0f;
    for (int i = lane; i < k16; i += 32) {
        uint4 bv = (i == lane) ? bv_first : b16[i];
        float4 av0 = a4[4 * i + 0];
        float4 av1 = a4[4 * i + 1];
        float4 av2 = a4[4 * i + 2];
        float4 av3 = a4[4 * i + 3];

        float4 w0 = unpack_i8x4_f32(bv.x);
        float4 w1 = unpack_i8x4_f32(bv.y);
        float4 w2 = unpack_i8x4_f32(bv.z);
        float4 w3 = unpack_i8x4_f32(bv.w);

        acc = fmaf(av0.x, w0.x, acc);
        acc = fmaf(av0.y, w0.y, acc);
        acc = fmaf(av0.z, w0.z, acc);
        acc = fmaf(av0.w, w0.w, acc);
        acc = fmaf(av1.x, w1.x, acc);
        acc = fmaf(av1.y, w1.y, acc);
        acc = fmaf(av1.z, w1.z, acc);
        acc = fmaf(av1.w, w1.w, acc);
        acc = fmaf(av2.x, w2.x, acc);
        acc = fmaf(av2.y, w2.y, acc);
        acc = fmaf(av2.z, w2.z, acc);
        acc = fmaf(av2.w, w2.w, acc);
        acc = fmaf(av3.x, w3.x, acc);
        acc = fmaf(av3.y, w3.y, acc);
        acc = fmaf(av3.z, w3.z, acc);
        acc = fmaf(av3.w, w3.w, acc);
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, offset);
    }
    if (lane == 0) {
        c[static_cast<size_t>(row) * n + col] = acc * scales[col];
    }
    pdl_trigger();
}

// Small-K (K <= 512, m == 1) 2-row-per-warp INT8_ROW GEMV (4 warps/CTA -> 8 cols/CTA):
// Doubles per-thread memory-level parallelism (2 uint4 weight loads in flight before pdl_wait)
// and halves activation L1 bandwidth by reusing a4[0..3] across 2 output rows.
// Exact same FP32 FMA & warp-shuffle order per row as linear_int8_row_warp_kernel.
__global__ void __launch_bounds__(128) linear_int8_row_warp_2row_k512_kernel(
    const float* __restrict__ a,
    const int8_t* __restrict__ codes,
    const float* __restrict__ scales,
    float* __restrict__ c,
    int n, int k
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col0 = blockIdx.x * 8 + warp_id * 2;
    const int col1 = col0 + 1;
    if (col0 >= n) return;

    const int k16 = k >> 4;
    const uint4* b16_0 = reinterpret_cast<const uint4*>(codes + static_cast<size_t>(col0) * k);
    const uint4* b16_1 = reinterpret_cast<const uint4*>(codes + static_cast<size_t>(col1) * k);
    const bool has1 = (col1 < n);

    uint4 bv0 = (lane < k16) ? b16_0[lane] : make_uint4(0, 0, 0, 0);
    uint4 bv1 = (has1 && lane < k16) ? b16_1[lane] : make_uint4(0, 0, 0, 0);
    pdl_wait();

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    if (lane < k16) {
        const float4* a4 = reinterpret_cast<const float4*>(a);
        float4 av0 = a4[4 * lane + 0];
        float4 av1 = a4[4 * lane + 1];
        float4 av2 = a4[4 * lane + 2];
        float4 av3 = a4[4 * lane + 3];

        float4 w0 = unpack_i8x4_f32(bv0.x);
        float4 w1 = unpack_i8x4_f32(bv0.y);
        float4 w2 = unpack_i8x4_f32(bv0.z);
        float4 w3 = unpack_i8x4_f32(bv0.w);
        acc0 = fmaf(av0.x, w0.x, acc0); acc0 = fmaf(av0.y, w0.y, acc0);
        acc0 = fmaf(av0.z, w0.z, acc0); acc0 = fmaf(av0.w, w0.w, acc0);
        acc0 = fmaf(av1.x, w1.x, acc0); acc0 = fmaf(av1.y, w1.y, acc0);
        acc0 = fmaf(av1.z, w1.z, acc0); acc0 = fmaf(av1.w, w1.w, acc0);
        acc0 = fmaf(av2.x, w2.x, acc0); acc0 = fmaf(av2.y, w2.y, acc0);
        acc0 = fmaf(av2.z, w2.z, acc0); acc0 = fmaf(av2.w, w2.w, acc0);
        acc0 = fmaf(av3.x, w3.x, acc0); acc0 = fmaf(av3.y, w3.y, acc0);
        acc0 = fmaf(av3.z, w3.z, acc0); acc0 = fmaf(av3.w, w3.w, acc0);

        if (has1) {
            float4 u0 = unpack_i8x4_f32(bv1.x);
            float4 u1 = unpack_i8x4_f32(bv1.y);
            float4 u2 = unpack_i8x4_f32(bv1.z);
            float4 u3 = unpack_i8x4_f32(bv1.w);
            acc1 = fmaf(av0.x, u0.x, acc1); acc1 = fmaf(av0.y, u0.y, acc1);
            acc1 = fmaf(av0.z, u0.z, acc1); acc1 = fmaf(av0.w, u0.w, acc1);
            acc1 = fmaf(av1.x, u1.x, acc1); acc1 = fmaf(av1.y, u1.y, acc1);
            acc1 = fmaf(av1.z, u1.z, acc1); acc1 = fmaf(av1.w, u1.w, acc1);
            acc1 = fmaf(av2.x, u2.x, acc1); acc1 = fmaf(av2.y, u2.y, acc1);
            acc1 = fmaf(av2.z, u2.z, acc1); acc1 = fmaf(av2.w, u2.w, acc1);
            acc1 = fmaf(av3.x, u3.x, acc1); acc1 = fmaf(av3.y, u3.y, acc1);
            acc1 = fmaf(av3.z, u3.z, acc1); acc1 = fmaf(av3.w, u3.w, acc1);
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc0 += __shfl_down_sync(0xffffffffu, acc0, offset);
        acc1 += __shfl_down_sync(0xffffffffu, acc1, offset);
    }
    if (lane == 0) {
        c[col0] = acc0 * scales[col0];
        if (has1) c[col1] = acc1 * scales[col1];
    }
    pdl_trigger();
}

template <int M_ROWS>
__global__ void linear_int8_row_warp_multi_kernel(
    const float* __restrict__ a,
    const int8_t* __restrict__ codes,
    const float* __restrict__ scales,
    float* __restrict__ c,
    int n, int k
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col = blockIdx.x * 8 + warp_id;
    if (col >= n) return;

    const uint4* b16 = reinterpret_cast<const uint4*>(codes + static_cast<size_t>(col) * k);
    const int k16 = k >> 4;

    uint4 bv_first = (lane < k16) ? b16[lane] : make_uint4(0, 0, 0, 0);
    pdl_wait();
    float acc[M_ROWS];
    #pragma unroll
    for (int r = 0; r < M_ROWS; ++r) acc[r] = 0.0f;

    for (int i = lane; i < k16; i += 32) {
        uint4 bv = (i == lane) ? bv_first : b16[i];
        float4 w0 = unpack_i8x4_f32(bv.x);
        float4 w1 = unpack_i8x4_f32(bv.y);
        float4 w2 = unpack_i8x4_f32(bv.z);
        float4 w3 = unpack_i8x4_f32(bv.w);

        #pragma unroll
        for (int r = 0; r < M_ROWS; ++r) {
            const float4* a4 = reinterpret_cast<const float4*>(a + static_cast<size_t>(r) * k);
            float4 av0 = a4[4 * i + 0];
            float4 av1 = a4[4 * i + 1];
            float4 av2 = a4[4 * i + 2];
            float4 av3 = a4[4 * i + 3];

            acc[r] = fmaf(av0.x, w0.x, acc[r]);
            acc[r] = fmaf(av0.y, w0.y, acc[r]);
            acc[r] = fmaf(av0.z, w0.z, acc[r]);
            acc[r] = fmaf(av0.w, w0.w, acc[r]);
            acc[r] = fmaf(av1.x, w1.x, acc[r]);
            acc[r] = fmaf(av1.y, w1.y, acc[r]);
            acc[r] = fmaf(av1.z, w1.z, acc[r]);
            acc[r] = fmaf(av1.w, w1.w, acc[r]);
            acc[r] = fmaf(av2.x, w2.x, acc[r]);
            acc[r] = fmaf(av2.y, w2.y, acc[r]);
            acc[r] = fmaf(av2.z, w2.z, acc[r]);
            acc[r] = fmaf(av2.w, w2.w, acc[r]);
            acc[r] = fmaf(av3.x, w3.x, acc[r]);
            acc[r] = fmaf(av3.y, w3.y, acc[r]);
            acc[r] = fmaf(av3.z, w3.z, acc[r]);
            acc[r] = fmaf(av3.w, w3.w, acc[r]);
        }
    }

    const float sc = scales[col];
    #pragma unroll
    for (int r = 0; r < M_ROWS; ++r) {
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            acc[r] += __shfl_down_sync(0xffffffffu, acc[r], offset);
        }
        if (lane == 0) {
            c[static_cast<size_t>(r) * n + col] = acc[r] * sc;
        }
    }
    pdl_trigger();
}

// Fused 3- or 4-projection INT8_ROW decode GEMV (horizontal virtual-column dispatch).
// Bit-identical to separate linear_int8_row_warp(_multi)_kernel launches.
template <int M_ROWS>
__global__ void __launch_bounds__(256) linear_int8_row_fused4_warp_kernel(
    const float* __restrict__ a,
    const int8_t* __restrict__ codes0, const float* __restrict__ scales0, float* __restrict__ c0, int n0,
    const int8_t* __restrict__ codes1, const float* __restrict__ scales1, float* __restrict__ c1, int n1,
    const int8_t* __restrict__ codes2, const float* __restrict__ scales2, float* __restrict__ c2, int n2,
    const int8_t* __restrict__ codes3, const float* __restrict__ scales3, float* __restrict__ c3, int n3,
    int k
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gcol = blockIdx.x * 8 + warp_id;

    const int8_t* codes;
    const float* scales;
    float* c_out;
    int col;
    int n_out;
    if (gcol < n0) {
        codes = codes0; scales = scales0; c_out = c0; col = gcol; n_out = n0;
    } else if (gcol < n0 + n1) {
        codes = codes1; scales = scales1; c_out = c1; col = gcol - n0; n_out = n1;
    } else if (gcol < n0 + n1 + n2) {
        codes = codes2; scales = scales2; c_out = c2; col = gcol - n0 - n1; n_out = n2;
    } else if (gcol < n0 + n1 + n2 + n3) {
        codes = codes3; scales = scales3; c_out = c3; col = gcol - n0 - n1 - n2; n_out = n3;
    } else {
        return;
    }

    const uint4* b16 = reinterpret_cast<const uint4*>(codes + static_cast<size_t>(col) * k);
    const int k16 = k >> 4;

    uint4 bv_first = (lane < k16) ? b16[lane] : make_uint4(0, 0, 0, 0);
    pdl_wait();
    float acc[M_ROWS];
    #pragma unroll
    for (int r = 0; r < M_ROWS; ++r) acc[r] = 0.0f;

    for (int i = lane; i < k16; i += 32) {
        uint4 bv = (i == lane) ? bv_first : b16[i];
        float4 w0 = unpack_i8x4_f32(bv.x);
        float4 w1 = unpack_i8x4_f32(bv.y);
        float4 w2 = unpack_i8x4_f32(bv.z);
        float4 w3 = unpack_i8x4_f32(bv.w);

        #pragma unroll
        for (int r = 0; r < M_ROWS; ++r) {
            const float4* a4 = reinterpret_cast<const float4*>(a + static_cast<size_t>(r) * k);
            float4 av0 = a4[4 * i + 0];
            float4 av1 = a4[4 * i + 1];
            float4 av2 = a4[4 * i + 2];
            float4 av3 = a4[4 * i + 3];

            acc[r] = fmaf(av0.x, w0.x, acc[r]);
            acc[r] = fmaf(av0.y, w0.y, acc[r]);
            acc[r] = fmaf(av0.z, w0.z, acc[r]);
            acc[r] = fmaf(av0.w, w0.w, acc[r]);
            acc[r] = fmaf(av1.x, w1.x, acc[r]);
            acc[r] = fmaf(av1.y, w1.y, acc[r]);
            acc[r] = fmaf(av1.z, w1.z, acc[r]);
            acc[r] = fmaf(av1.w, w1.w, acc[r]);
            acc[r] = fmaf(av2.x, w2.x, acc[r]);
            acc[r] = fmaf(av2.y, w2.y, acc[r]);
            acc[r] = fmaf(av2.z, w2.z, acc[r]);
            acc[r] = fmaf(av2.w, w2.w, acc[r]);
            acc[r] = fmaf(av3.x, w3.x, acc[r]);
            acc[r] = fmaf(av3.y, w3.y, acc[r]);
            acc[r] = fmaf(av3.z, w3.z, acc[r]);
            acc[r] = fmaf(av3.w, w3.w, acc[r]);
        }
    }

    const float sc = scales[col];
    #pragma unroll
    for (int r = 0; r < M_ROWS; ++r) {
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            acc[r] += __shfl_down_sync(0xffffffffu, acc[r], offset);
        }
        if (lane == 0) {
            c_out[static_cast<size_t>(r) * n_out + col] = acc[r] * sc;
        }
    }
    pdl_trigger();
}

__global__ void linear_int8_row_scalar_kernel(
    const float* __restrict__ a,
    const int8_t* __restrict__ codes,
    const float* __restrict__ scales,
    float* __restrict__ c,
    int m, int n, int k
) {
    const int col = blockIdx.x;
    const int row = blockIdx.y;
    if (row >= m || col >= n) return;
    const float* a_row = a + static_cast<size_t>(row) * k;
    const int8_t* b_row = codes + static_cast<size_t>(col) * k;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < k; i += blockDim.x) {
        acc = fmaf(a_row[i], static_cast<float>(b_row[i]), acc);
    }
    __shared__ float smem[256];
    smem[threadIdx.x] = acc;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) smem[threadIdx.x] += smem[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        c[static_cast<size_t>(row) * n + col] = smem[0] * scales[col];
    }
}

// ---- FP8_E4M3_ROW GEMV (m=1 and multi-row m=2..4 bit-exact) ---------------

__global__ void linear_fp8_row_warp_kernel(
    const float* __restrict__ a,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ scales,
    float* __restrict__ c,
    int m, int n, int k
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col = blockIdx.x * 8 + warp_id;
    const int row = blockIdx.y;
    if (row >= m || col >= n) return;

    const float4* a4 = reinterpret_cast<const float4*>(a + static_cast<size_t>(row) * k);
    const uint4* b16 = reinterpret_cast<const uint4*>(codes + static_cast<size_t>(col) * k);
    const int k16 = k >> 4;

    float acc = 0.0f;
    for (int i = lane; i < k16; i += 32) {
        uint4 bv = b16[i];
        float4 av0 = a4[4 * i + 0];
        float4 av1 = a4[4 * i + 1];
        float4 av2 = a4[4 * i + 2];
        float4 av3 = a4[4 * i + 3];

        float4 w0 = unpack_e4m3x4_f32(bv.x);
        float4 w1 = unpack_e4m3x4_f32(bv.y);
        float4 w2 = unpack_e4m3x4_f32(bv.z);
        float4 w3 = unpack_e4m3x4_f32(bv.w);

        acc = fmaf(av0.x, w0.x, acc);
        acc = fmaf(av0.y, w0.y, acc);
        acc = fmaf(av0.z, w0.z, acc);
        acc = fmaf(av0.w, w0.w, acc);
        acc = fmaf(av1.x, w1.x, acc);
        acc = fmaf(av1.y, w1.y, acc);
        acc = fmaf(av1.z, w1.z, acc);
        acc = fmaf(av1.w, w1.w, acc);
        acc = fmaf(av2.x, w2.x, acc);
        acc = fmaf(av2.y, w2.y, acc);
        acc = fmaf(av2.z, w2.z, acc);
        acc = fmaf(av2.w, w2.w, acc);
        acc = fmaf(av3.x, w3.x, acc);
        acc = fmaf(av3.y, w3.y, acc);
        acc = fmaf(av3.z, w3.z, acc);
        acc = fmaf(av3.w, w3.w, acc);
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, offset);
    }
    if (lane == 0) {
        c[static_cast<size_t>(row) * n + col] = acc * scales[col];
    }
}

template <int M_ROWS>
__global__ void linear_fp8_row_warp_multi_kernel(
    const float* __restrict__ a,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ scales,
    float* __restrict__ c,
    int n, int k
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col = blockIdx.x * 8 + warp_id;
    if (col >= n) return;

    const uint4* b16 = reinterpret_cast<const uint4*>(codes + static_cast<size_t>(col) * k);
    const int k16 = k >> 4;

    float acc[M_ROWS];
    #pragma unroll
    for (int r = 0; r < M_ROWS; ++r) acc[r] = 0.0f;

    for (int i = lane; i < k16; i += 32) {
        uint4 bv = b16[i];
        float4 w0 = unpack_e4m3x4_f32(bv.x);
        float4 w1 = unpack_e4m3x4_f32(bv.y);
        float4 w2 = unpack_e4m3x4_f32(bv.z);
        float4 w3 = unpack_e4m3x4_f32(bv.w);

        #pragma unroll
        for (int r = 0; r < M_ROWS; ++r) {
            const float4* a4 = reinterpret_cast<const float4*>(a + static_cast<size_t>(r) * k);
            float4 av0 = a4[4 * i + 0];
            float4 av1 = a4[4 * i + 1];
            float4 av2 = a4[4 * i + 2];
            float4 av3 = a4[4 * i + 3];

            acc[r] = fmaf(av0.x, w0.x, acc[r]);
            acc[r] = fmaf(av0.y, w0.y, acc[r]);
            acc[r] = fmaf(av0.z, w0.z, acc[r]);
            acc[r] = fmaf(av0.w, w0.w, acc[r]);
            acc[r] = fmaf(av1.x, w1.x, acc[r]);
            acc[r] = fmaf(av1.y, w1.y, acc[r]);
            acc[r] = fmaf(av1.z, w1.z, acc[r]);
            acc[r] = fmaf(av1.w, w1.w, acc[r]);
            acc[r] = fmaf(av2.x, w2.x, acc[r]);
            acc[r] = fmaf(av2.y, w2.y, acc[r]);
            acc[r] = fmaf(av2.z, w2.z, acc[r]);
            acc[r] = fmaf(av2.w, w2.w, acc[r]);
            acc[r] = fmaf(av3.x, w3.x, acc[r]);
            acc[r] = fmaf(av3.y, w3.y, acc[r]);
            acc[r] = fmaf(av3.z, w3.z, acc[r]);
            acc[r] = fmaf(av3.w, w3.w, acc[r]);
        }
    }

    const float sc = scales[col];
    #pragma unroll
    for (int r = 0; r < M_ROWS; ++r) {
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            acc[r] += __shfl_down_sync(0xffffffffu, acc[r], offset);
        }
        if (lane == 0) {
            c[static_cast<size_t>(r) * n + col] = acc[r] * sc;
        }
    }
}

__global__ void linear_fp8_row_scalar_kernel(
    const float* __restrict__ a,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ scales,
    float* __restrict__ c,
    int m, int n, int k
) {
    const int col = blockIdx.x;
    const int row = blockIdx.y;
    if (row >= m || col >= n) return;
    const float* a_row = a + static_cast<size_t>(row) * k;
    const uint8_t* b_row = codes + static_cast<size_t>(col) * k;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < k; i += blockDim.x) {
        acc = fmaf(a_row[i], e4m3_byte_to_f32(b_row[i]), acc);
    }
    __shared__ float smem[256];
    smem[threadIdx.x] = acc;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) smem[threadIdx.x] += smem[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        c[static_cast<size_t>(row) * n + col] = smem[0] * scales[col];
    }
}

// ---- Prefill W8A16 cuBLAS helpers -----------------------------------------

int ensure_scratch_bf16(__nv_bfloat16** ptr, size_t* cap, size_t need, size_t min_alloc) {
    if (need <= *cap) return 0;
    if (*ptr) cudaFree(*ptr);
    size_t alloc_elems = need < min_alloc ? min_alloc : need;
    cudaError_t cerr = cudaMalloc(ptr, alloc_elems * sizeof(__nv_bfloat16));
    if (cerr != cudaSuccess) {
        *ptr = nullptr;
        *cap = 0;
        return static_cast<int>(cerr);
    }
    *cap = alloc_elems;
    return 0;
}

static bool use_exact_dense_verify();
template <int K_WARPS>
__global__ void linear_int8_row_mma_bf16_kw_kernel(
    const float* __restrict__ a,
    const int8_t* __restrict__ codes,
    const float* __restrict__ scales,
    float* __restrict__ c,
    int m, int n, int k
);

int launch_linear_int8_row_async_impl(
    const float* a_dev,
    const int8_t* codes_dev,
    const float* scales_dev,
    float* c_dev,
    int m, int n, int k,
    cudaStream_t st
) {
    CublasV2State& cb = get_cublas_v2_state();
    if (m > 16 && n >= 8 && k >= 64 && cb.handle) {
        // Phase 4: native cuBLASLt INT8 W8A8 Tensor-Core prefill (no weight dequant).
        if (try_launch_w8a8_int8_lt(cb, a_dev, codes_dev, scales_dev, c_dev, m, n, k, st) == 0) {
            return 0;
        }
        const size_t need_a = static_cast<size_t>(m) * static_cast<size_t>(k);
        const size_t need_b = static_cast<size_t>(n) * static_cast<size_t>(k);
        int rc = ensure_scratch_bf16(&cb.a_bf16, &cb.a_bf16_cap, need_a, 512ULL * 8192ULL);
        if (rc != 0) return rc;
        rc = ensure_scratch_bf16(&cb.b_bf16, &cb.b_bf16_cap, need_b, 8192ULL * 2048ULL);
        if (rc != 0) return rc;

        f32_to_bf16_v2_kernel<<<static_cast<int>((need_a + 255) / 256), 256, 0, st>>>(
            a_dev, cb.a_bf16, need_a
        );
        if ((k & 15) == 0) {
            const size_t total16 = need_b >> 4;
            dequant_int8_row_to_bf16_kernel<<<static_cast<int>((total16 + 255) / 256), 256, 0, st>>>(
                codes_dev, scales_dev, cb.b_bf16, n, k
            );
        } else {
            dequant_int8_row_to_bf16_kernel<<<static_cast<int>((need_b + 255) / 256), 256, 0, st>>>(
                codes_dev, scales_dev, cb.b_bf16, n, k
            );
        }
        cudaError_t cerr = cudaGetLastError();
        if (cerr != cudaSuccess) return static_cast<int>(cerr);

        cublasStatus_t stat = cublasSetStream(cb.handle, st);
        if (stat != CUBLAS_STATUS_SUCCESS) return 1000 + static_cast<int>(stat);
        const float alpha = 1.0f;
        const float beta = 0.0f;
        stat = cublasGemmEx(
            cb.handle, CUBLAS_OP_T, CUBLAS_OP_N,
            n, m, k, &alpha,
            cb.b_bf16, CUDA_R_16BF, k,
            cb.a_bf16, CUDA_R_16BF, k,
            &beta, c_dev, CUDA_R_32F, n,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );
        if (stat != CUBLAS_STATUS_SUCCESS) return 1000 + static_cast<int>(stat);
        return 0;
    }

    if (!use_exact_dense_verify() && m >= 1 && m <= 8 && (k & 63) == 0 && (n & 15) == 0) {
        dim3 grid(n >> 4);
        cudaError_t err;
        if (k >= 4096) {
            err = launch_pdl(
                linear_int8_row_mma_bf16_kw_kernel<8>, grid, dim3(256), 0, st,
                a_dev, codes_dev, scales_dev, c_dev, m, n, k
            );
        } else {
            err = launch_pdl(
                linear_int8_row_mma_bf16_kw_kernel<4>, grid, dim3(128), 0, st,
                a_dev, codes_dev, scales_dev, c_dev, m, n, k
            );
        }
        return static_cast<int>(err);
    }
    if ((k & 15) == 0) {
        if (m >= 2 && m <= 16) {
            int row = 0;
            while (row < m) {
                const int rem = m - row;
                const float* a_row = a_dev + static_cast<size_t>(row) * static_cast<size_t>(k);
                float* c_row = c_dev + static_cast<size_t>(row) * static_cast<size_t>(n);
                cudaError_t err = cudaSuccess;
                if (rem >= 4) {
                    err = launch_pdl(linear_int8_row_warp_multi_kernel<4>, dim3((n + 7) / 8), dim3(256), 0, st, a_row, codes_dev, scales_dev, c_row, n, k);
                    row += 4;
                } else if (rem == 3) {
                    err = launch_pdl(linear_int8_row_warp_multi_kernel<3>, dim3((n + 7) / 8), dim3(256), 0, st, a_row, codes_dev, scales_dev, c_row, n, k);
                    row += 3;
                } else if (rem == 2) {
                    err = launch_pdl(linear_int8_row_warp_multi_kernel<2>, dim3((n + 7) / 8), dim3(256), 0, st, a_row, codes_dev, scales_dev, c_row, n, k);
                    row += 2;
                } else {
                    err = launch_pdl(linear_int8_row_warp_kernel, dim3((n + 7) / 8, 1), dim3(256), 0, st, a_row, codes_dev, scales_dev, c_row, 1, n, k);
                    row += 1;
                }
                if (err != cudaSuccess) return static_cast<int>(err);
            }
            return 0;
        }
        if (m == 1 && k <= 512) {
            dim3 grid((n + 7) / 8);
            return static_cast<int>(launch_pdl(linear_int8_row_warp_2row_k512_kernel, grid, dim3(128), 0, st, a_dev, codes_dev, scales_dev, c_dev, n, k));
        }
        dim3 grid((n + 7) / 8, m);
        return static_cast<int>(launch_pdl(linear_int8_row_warp_kernel, grid, dim3(256), 0, st, a_dev, codes_dev, scales_dev, c_dev, m, n, k));
    }

    int threads = (k >= 256) ? 256 : ((k >= 128) ? 128 : 64);
    dim3 grid(n, m);
    linear_int8_row_scalar_kernel<<<grid, threads, 0, st>>>(a_dev, codes_dev, scales_dev, c_dev, m, n, k);
    return static_cast<int>(cudaGetLastError());
}

int launch_linear_fp8_row_async_impl(
    const float* a_dev,
    const uint8_t* codes_dev,
    const float* scales_dev,
    float* c_dev,
    int m, int n, int k,
    cudaStream_t st
) {
    CublasV2State& cb = get_cublas_v2_state();
    if (m > 16 && n >= 8 && k >= 64 && cb.handle) {
        if (try_launch_w8a8_fp8_lt(cb, a_dev, codes_dev, scales_dev, c_dev, m, n, k, st) == 0) {
            return 0;
        }
        const size_t need_a = static_cast<size_t>(m) * static_cast<size_t>(k);
        const size_t need_b = static_cast<size_t>(n) * static_cast<size_t>(k);
        int rc = ensure_scratch_bf16(&cb.a_bf16, &cb.a_bf16_cap, need_a, 512ULL * 8192ULL);
        if (rc != 0) return rc;
        rc = ensure_scratch_bf16(&cb.b_bf16, &cb.b_bf16_cap, need_b, 8192ULL * 2048ULL);
        if (rc != 0) return rc;

        f32_to_bf16_v2_kernel<<<static_cast<int>((need_a + 255) / 256), 256, 0, st>>>(
            a_dev, cb.a_bf16, need_a
        );
        if ((k & 15) == 0) {
            const size_t total16 = need_b >> 4;
            dequant_fp8_row_to_bf16_kernel<<<static_cast<int>((total16 + 255) / 256), 256, 0, st>>>(
                codes_dev, scales_dev, cb.b_bf16, n, k
            );
        } else {
            dequant_fp8_row_to_bf16_kernel<<<static_cast<int>((need_b + 255) / 256), 256, 0, st>>>(
                codes_dev, scales_dev, cb.b_bf16, n, k
            );
        }
        cudaError_t cerr = cudaGetLastError();
        if (cerr != cudaSuccess) return static_cast<int>(cerr);

        cublasStatus_t stat = cublasSetStream(cb.handle, st);
        if (stat != CUBLAS_STATUS_SUCCESS) return 1000 + static_cast<int>(stat);
        const float alpha = 1.0f;
        const float beta = 0.0f;
        stat = cublasGemmEx(
            cb.handle, CUBLAS_OP_T, CUBLAS_OP_N,
            n, m, k, &alpha,
            cb.b_bf16, CUDA_R_16BF, k,
            cb.a_bf16, CUDA_R_16BF, k,
            &beta, c_dev, CUDA_R_32F, n,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );
        if (stat != CUBLAS_STATUS_SUCCESS) return 1000 + static_cast<int>(stat);
        return 0;
    }

    if ((k & 15) == 0) {
        if (m >= 2 && m <= 16) {
            int row = 0;
            while (row < m) {
                const int rem = m - row;
                const float* a_row = a_dev + static_cast<size_t>(row) * static_cast<size_t>(k);
                float* c_row = c_dev + static_cast<size_t>(row) * static_cast<size_t>(n);
                if (rem >= 4) {
                    linear_fp8_row_warp_multi_kernel<4><<<(n + 7) / 8, 256, 0, st>>>(a_row, codes_dev, scales_dev, c_row, n, k);
                    row += 4;
                } else if (rem == 3) {
                    linear_fp8_row_warp_multi_kernel<3><<<(n + 7) / 8, 256, 0, st>>>(a_row, codes_dev, scales_dev, c_row, n, k);
                    row += 3;
                } else if (rem == 2) {
                    linear_fp8_row_warp_multi_kernel<2><<<(n + 7) / 8, 256, 0, st>>>(a_row, codes_dev, scales_dev, c_row, n, k);
                    row += 2;
                } else {
                    dim3 grid((n + 7) / 8, 1);
                    linear_fp8_row_warp_kernel<<<grid, 256, 0, st>>>(a_row, codes_dev, scales_dev, c_row, 1, n, k);
                    row += 1;
                }
                cudaError_t err = cudaGetLastError();
                if (err != cudaSuccess) return static_cast<int>(err);
            }
            return 0;
        }
        dim3 grid((n + 7) / 8, m);
        linear_fp8_row_warp_kernel<<<grid, 256, 0, st>>>(a_dev, codes_dev, scales_dev, c_dev, m, n, k);
        return static_cast<int>(cudaGetLastError());
    }

    int threads = (k >= 256) ? 256 : ((k >= 128) ? 128 : 64);
    dim3 grid(n, m);
    linear_fp8_row_scalar_kernel<<<grid, threads, 0, st>>>(a_dev, codes_dev, scales_dev, c_dev, m, n, k);
    return static_cast<int>(cudaGetLastError());
}

// ---- HC Mix (FP8_E4M3_ROW) ------------------------------------------------

__global__ void __launch_bounds__(256) grouped_gemma_rmsnorm_bf16w_v2_kernel(
    const float* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    float* __restrict__ out,
    int t, int hc_count, int hidden, float eps
) {
    const int idx = blockIdx.x;
    const int tok = idx / hc_count;
    const int g = idx % hc_count;
    if (tok >= t) return;
    const int base = tok * hc_count * hidden + g * hidden;
    const int w_base = g * hidden;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    if ((hidden & 3) == 0 && hidden <= 2048) {
        const int n4 = hidden >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x + base);
        float4* o4 = reinterpret_cast<float4*>(out + base);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(w + w_base);

        float4 v0 = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 v1 = make_float4(0.f, 0.f, 0.f, 0.f);
        float sum_sq = 0.0f;
        if (tid < n4) {
            v0 = x4[tid];
            sum_sq = fmaf(v0.x, v0.x, sum_sq);
            sum_sq = fmaf(v0.y, v0.y, sum_sq);
            sum_sq = fmaf(v0.z, v0.z, sum_sq);
            sum_sq = fmaf(v0.w, v0.w, sum_sq);
        }
        if (tid + 256 < n4) {
            v1 = x4[tid + 256];
            sum_sq = fmaf(v1.x, v1.x, sum_sq);
            sum_sq = fmaf(v1.y, v1.y, sum_sq);
            sum_sq = fmaf(v1.z, v1.z, sum_sq);
            sum_sq = fmaf(v1.w, v1.w, sum_sq);
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum_sq += __shfl_down_sync(0xffffffffu, sum_sq, off);
        }
        __shared__ float smem[8];
        if (lane == 0) smem[warp] = sum_sq;
        __syncthreads();
        float total = 0.0f;
        if (warp == 0) {
            total = (lane < 8) ? smem[lane] : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                total += __shfl_down_sync(0xffffffffu, total, off);
            }
            if (lane == 0) smem[0] = rsqrtf(total / static_cast<float>(hidden) + eps);
        }
        __syncthreads();
        const float inv_rms = smem[0];

        if (tid < n4) {
            float2 wf0 = __bfloat1622float2(w2[2 * tid + 0]);
            float2 wf1 = __bfloat1622float2(w2[2 * tid + 1]);
            o4[tid] = make_float4(
                v0.x * inv_rms * (1.0f + wf0.x),
                v0.y * inv_rms * (1.0f + wf0.y),
                v0.z * inv_rms * (1.0f + wf1.x),
                v0.w * inv_rms * (1.0f + wf1.y)
            );
        }
        if (tid + 256 < n4) {
            const int j = tid + 256;
            float2 wf0 = __bfloat1622float2(w2[2 * j + 0]);
            float2 wf1 = __bfloat1622float2(w2[2 * j + 1]);
            o4[j] = make_float4(
                v1.x * inv_rms * (1.0f + wf0.x),
                v1.y * inv_rms * (1.0f + wf0.y),
                v1.z * inv_rms * (1.0f + wf1.x),
                v1.w * inv_rms * (1.0f + wf1.y)
            );
        }
        __syncthreads();
        pdl_trigger();
        return;
    }

    float sum_sq = 0.0f;
    for (int i = tid; i < hidden; i += blockDim.x) {
        float v = x[base + i];
        sum_sq += v * v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_sq += __shfl_down_sync(0xffffffffu, sum_sq, off);
    }
    __shared__ float smem[8];
    if (lane == 0) smem[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float total = (lane < 8) ? smem[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            total += __shfl_down_sync(0xffffffffu, total, off);
        }
        if (lane == 0) smem[0] = rsqrtf(total / static_cast<float>(hidden) + eps);
    }
    __syncthreads();
    const float inv_rms = smem[0];
    for (int i = tid; i < hidden; i += blockDim.x) {
        float wi = __bfloat162float(w[w_base + i]);
        out[base + i] = x[base + i] * inv_rms * (1.0f + wi);
    }
    __syncthreads();
    pdl_trigger();
}

__global__ void scale_act_inplace_v2_kernel(float* __restrict__ x, int n, float scale, int act_mode) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i] * scale;
    if (act_mode == 1) {
        v = v / (1.0f + expf(-v)); // SiLU
    } else if (act_mode == 2) {
        v = 1.0f / (1.0f + expf(-v)); // Sigmoid
    }
    x[i] = v;
}

__global__ void hc_mix_mean_v2_kernel(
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
    const float inv_hc = 1.0f / static_cast<float>(hc_count);
    float sum = 0.0f;
    for (int b = 0; b < hc_count; ++b) {
        const size_t pos = static_cast<size_t>(tok) * hdim + b * hidden + h;
        sum += gate_up[pos] * normed[pos];
    }
    mixed[idx] = sum * inv_hc;
}

__global__ void __launch_bounds__(256) grouped_gemma_rmsnorm_bf16w_dual_v2_kernel(
    const float* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    float* __restrict__ out_f32,
    __nv_bfloat16* __restrict__ out_bf16,
    int t, int hc_count, int hidden, float eps
) {
    const int row = blockIdx.x;
    if (row >= t * hc_count) return;
    const int branch = row % hc_count;
    const int tid = threadIdx.x;
    const size_t base = static_cast<size_t>(row) * static_cast<size_t>(hidden);
    const size_t w_base = static_cast<size_t>(branch) * static_cast<size_t>(hidden);

    float sum_sq = 0.0f;
    if ((hidden & 3) == 0) {
        const float4* x4 = reinterpret_cast<const float4*>(x + base);
        const int n4 = hidden >> 2;
        for (int i = tid; i < n4; i += blockDim.x) {
            float4 v = x4[i];
            sum_sq = fmaf(v.x, v.x, sum_sq);
            sum_sq = fmaf(v.y, v.y, sum_sq);
            sum_sq = fmaf(v.z, v.z, sum_sq);
            sum_sq = fmaf(v.w, v.w, sum_sq);
        }
    } else {
        for (int i = tid; i < hidden; i += blockDim.x) {
            float v = x[base + i];
            sum_sq = fmaf(v, v, sum_sq);
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_sq += __shfl_down_sync(0xffffffffu, sum_sq, off);
    }
    __shared__ float smem[8];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) smem[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            v += __shfl_down_sync(0x000000ffu, v, off);
        }
        if (lane == 0) {
            smem[0] = rsqrtf(v / static_cast<float>(hidden) + eps);
        }
    }
    __syncthreads();

    const float inv_rms = smem[0];
    if ((hidden & 3) == 0) {
        const float4* x4 = reinterpret_cast<const float4*>(x + base);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(w + w_base);
        float4* o4 = reinterpret_cast<float4*>(out_f32 + base);
        __nv_bfloat162* ob2 = reinterpret_cast<__nv_bfloat162*>(out_bf16 + base);
        const int n4 = hidden >> 2;
        for (int i = tid; i < n4; i += blockDim.x) {
            float4 v = x4[i];
            float2 wf0 = __bfloat1622float2(w2[2 * i + 0]);
            float2 wf1 = __bfloat1622float2(w2[2 * i + 1]);
            float4 r;
            r.x = v.x * inv_rms * (1.0f + wf0.x);
            r.y = v.y * inv_rms * (1.0f + wf0.y);
            r.z = v.z * inv_rms * (1.0f + wf1.x);
            r.w = v.w * inv_rms * (1.0f + wf1.y);
            o4[i] = r;
            ob2[2 * i + 0] = __floats2bfloat162_rn(r.x, r.y);
            ob2[2 * i + 1] = __floats2bfloat162_rn(r.z, r.w);
        }
    } else {
        for (int i = tid; i < hidden; i += blockDim.x) {
            float r = x[base + i] * inv_rms * (1.0f + __bfloat162float(w[w_base + i]));
            out_f32[base + i] = r;
            out_bf16[base + i] = __float2bfloat16_rn(r);
        }
    }
}

__global__ void hc_mix_mean_sigmoid_bf16_v2_kernel(
    const __nv_bfloat16* __restrict__ gate_up_bf16,
    const float* __restrict__ normed,
    float* __restrict__ mixed,
    int t, int hc_count, int hidden
) {
    if (hc_count == 4 && (hidden & 3) == 0) {
        const int n4 = hidden >> 2;
        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= t * n4) return;
        const int tok = idx / n4;
        const int h4 = idx % n4;
        const size_t base4 = static_cast<size_t>(tok) * (4 * n4) + h4;
        const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(gate_up_bf16);
        const float4* n4p = reinterpret_cast<const float4*>(normed);
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const size_t p4 = base4 + static_cast<size_t>(b) * n4;
            float2 gf0 = __bfloat1622float2(g2[2 * p4 + 0]);
            float2 gf1 = __bfloat1622float2(g2[2 * p4 + 1]);
            float4 nv = n4p[p4];
            acc.x = fmaf(nv.x / (1.0f + expf(-gf0.x)), 1.0f, acc.x);
            acc.y = fmaf(nv.y / (1.0f + expf(-gf0.y)), 1.0f, acc.y);
            acc.z = fmaf(nv.z / (1.0f + expf(-gf1.x)), 1.0f, acc.z);
            acc.w = fmaf(nv.w / (1.0f + expf(-gf1.y)), 1.0f, acc.w);
        }
        acc.x *= 0.25f; acc.y *= 0.25f; acc.z *= 0.25f; acc.w *= 0.25f;
        reinterpret_cast<float4*>(mixed)[idx] = acc;
        return;
    }
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = t * hidden;
    if (idx >= total) return;
    const int tok = idx / hidden;
    const int h = idx % hidden;
    const int hdim = hc_count * hidden;
    const float inv_hc = 1.0f / static_cast<float>(hc_count);
    float sum = 0.0f;
    for (int b = 0; b < hc_count; ++b) {
        const size_t pos = static_cast<size_t>(tok) * hdim + b * hidden + h;
        float g = __bfloat162float(gate_up_bf16[pos]);
        sum += (1.0f / (1.0f + expf(-g))) * normed[pos];
    }
    mixed[idx] = sum * inv_hc;
}

template <bool NORMED_BF16>
__global__ void __launch_bounds__(256) grouped_gemma_rmsnorm_bf16w_fp8_dual_v2_kernel(
    const float* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    float* __restrict__ out_f32,
    uint8_t* __restrict__ out_fp8,
    float* __restrict__ out_scales,
    int t, int m_pad, int hc_count, int hidden, float eps
) {
    const int tok = blockIdx.x;
    if (tok >= m_pad) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int hdim = hc_count * hidden;
    if (tok >= t) {
        uint32_t* d4 = reinterpret_cast<uint32_t*>(out_fp8 + static_cast<size_t>(tok) * hdim);
        const int k4 = hdim >> 2;
        for (int i = tid; i < k4; i += 256) d4[i] = 0u;
        if (tid == 0) out_scales[tok] = 0.0f;
        return;
    }
    __shared__ float smem[8];
    const size_t tok_base = static_cast<size_t>(tok) * hdim;

    if (hc_count == 4 && hidden == 2048) {
        // Register-resident fast path: 2 float4s per thread per branch -> single read of x, zero re-read of out_f32!
        float4 reg0[4], reg1[4];
        float local_amax = 0.0f;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const size_t b_base = tok_base + static_cast<size_t>(b) * 2048;
            const float4* x4 = reinterpret_cast<const float4*>(x + b_base);
            float4 v0 = x4[tid];
            float4 v1 = x4[tid + 256];
            float sq = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, v0.w * v0.w)));
            sq = fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, fmaf(v1.w, v1.w, sq))));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xffffffffu, sq, off);
            if (lane == 0) smem[warp] = sq;
            __syncthreads();
            if (warp == 0) {
                float v = (lane < 8) ? smem[lane] : 0.0f;
                #pragma unroll
                for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0x000000ffu, v, off);
                if (lane == 0) smem[0] = rsqrtf(v * (1.0f / 2048.0f) + eps);
            }
            __syncthreads();
            const float inv_rms = smem[0];
            __syncthreads();
            const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(w + static_cast<size_t>(b) * 2048);
            float2 wf0a = __bfloat1622float2(w2[2 * tid + 0]);
            float2 wf0b = __bfloat1622float2(w2[2 * tid + 1]);
            float2 wf1a = __bfloat1622float2(w2[2 * (tid + 256) + 0]);
            float2 wf1b = __bfloat1622float2(w2[2 * (tid + 256) + 1]);
            float4 r0 = make_float4(
                v0.x * inv_rms * (1.0f + wf0a.x), v0.y * inv_rms * (1.0f + wf0a.y),
                v0.z * inv_rms * (1.0f + wf0b.x), v0.w * inv_rms * (1.0f + wf0b.y));
            float4 r1 = make_float4(
                v1.x * inv_rms * (1.0f + wf1a.x), v1.y * inv_rms * (1.0f + wf1a.y),
                v1.z * inv_rms * (1.0f + wf1b.x), v1.w * inv_rms * (1.0f + wf1b.y));
            if constexpr (NORMED_BF16) {
                __nv_bfloat162* ob2 = reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(out_f32) + b_base);
                ob2[2 * tid + 0] = __floats2bfloat162_rn(r0.x, r0.y);
                ob2[2 * tid + 1] = __floats2bfloat162_rn(r0.z, r0.w);
                ob2[2 * (tid + 256) + 0] = __floats2bfloat162_rn(r1.x, r1.y);
                ob2[2 * (tid + 256) + 1] = __floats2bfloat162_rn(r1.z, r1.w);
            } else {
                float4* o4 = reinterpret_cast<float4*>(out_f32 + b_base);
                o4[tid] = r0;
                o4[tid + 256] = r1;
            }
            reg0[b] = r0;
            reg1[b] = r1;
            local_amax = fmaxf(local_amax, fmaxf(fmaxf(fabsf(r0.x), fabsf(r0.y)), fmaxf(fabsf(r0.z), fabsf(r0.w))));
            local_amax = fmaxf(local_amax, fmaxf(fmaxf(fabsf(r1.x), fabsf(r1.y)), fmaxf(fabsf(r1.z), fabsf(r1.w))));
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) local_amax = fmaxf(local_amax, __shfl_down_sync(0xffffffffu, local_amax, off));
        if (lane == 0) smem[warp] = local_amax;
        __syncthreads();
        if (warp == 0) {
            float v = (lane < 8) ? smem[lane] : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0x000000ffu, v, off));
            if (lane == 0) smem[0] = fmaxf(v / 448.0f, 1e-12f);
        }
        __syncthreads();
        const float sc = smem[0];
        const float inv_sc = 1.0f / sc;
        if (tid == 0) out_scales[tok] = sc;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            uint32_t* d4 = reinterpret_cast<uint32_t*>(out_fp8 + tok_base + static_cast<size_t>(b) * 2048);
            d4[tid] = f32x4_to_e4m3x4(reg0[b], inv_sc);
            d4[tid + 256] = f32x4_to_e4m3x4(reg1[b], inv_sc);
        }
        return;
    }

    // General fallback for any hc_count / hidden (multiple of 4).
    const int n4 = hidden >> 2;
    float local_amax = 0.0f;
    for (int b = 0; b < hc_count; ++b) {
        const size_t b_base = tok_base + static_cast<size_t>(b) * hidden;
        const float4* x4 = reinterpret_cast<const float4*>(x + b_base);
        float sq = 0.0f;
        for (int i = tid; i < n4; i += 256) {
            float4 v = x4[i];
            sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xffffffffu, sq, off);
        if (lane == 0) smem[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float v = (lane < 8) ? smem[lane] : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0x000000ffu, v, off);
            if (lane == 0) smem[0] = rsqrtf(v / static_cast<float>(hidden) + eps);
        }
        __syncthreads();
        const float inv_rms = smem[0];
        __syncthreads();
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(w + static_cast<size_t>(b) * hidden);
        float4* o4 = reinterpret_cast<float4*>(out_f32 + b_base);
        for (int i = tid; i < n4; i += 256) {
            float4 v = x4[i];
            float2 wf0 = __bfloat1622float2(w2[2 * i + 0]);
            float2 wf1 = __bfloat1622float2(w2[2 * i + 1]);
            float4 r = make_float4(
                v.x * inv_rms * (1.0f + wf0.x), v.y * inv_rms * (1.0f + wf0.y),
                v.z * inv_rms * (1.0f + wf1.x), v.w * inv_rms * (1.0f + wf1.y));
            if constexpr (NORMED_BF16) {
                __nv_bfloat162* ob2 = reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(out_f32) + b_base);
                ob2[2 * i + 0] = __floats2bfloat162_rn(r.x, r.y);
                ob2[2 * i + 1] = __floats2bfloat162_rn(r.z, r.w);
            } else {
                o4[i] = r;
            }
            local_amax = fmaxf(local_amax, fmaxf(fmaxf(fabsf(r.x), fabsf(r.y)), fmaxf(fabsf(r.z), fabsf(r.w))));
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_amax = fmaxf(local_amax, __shfl_down_sync(0xffffffffu, local_amax, off));
    if (lane == 0) smem[warp] = local_amax;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0x000000ffu, v, off));
        if (lane == 0) smem[0] = fmaxf(v / 448.0f, 1e-12f);
    }
    __syncthreads();
    const float sc = smem[0];
    const float inv_sc = 1.0f / sc;
    if (tid == 0) out_scales[tok] = sc;
    uint32_t* d4 = reinterpret_cast<uint32_t*>(out_fp8 + tok_base);
    const int k4 = hdim >> 2;
    if constexpr (NORMED_BF16) {
        const __nv_bfloat162* ob2 = reinterpret_cast<const __nv_bfloat162*>(reinterpret_cast<const __nv_bfloat16*>(out_f32) + tok_base);
        for (int i = tid; i < k4; i += 256) {
            float2 f0 = __bfloat1622float2(ob2[2 * i + 0]);
            float2 f1 = __bfloat1622float2(ob2[2 * i + 1]);
            d4[i] = f32x4_to_e4m3x4(make_float4(f0.x, f0.y, f1.x, f1.y), inv_sc);
        }
    } else {
        const float4* o4 = reinterpret_cast<const float4*>(out_f32 + tok_base);
        for (int i = tid; i < k4; i += 256) d4[i] = f32x4_to_e4m3x4(o4[i], inv_sc);
    }
}

__global__ void __launch_bounds__(256) hc_scale_silu_quant_fp8_row_kernel(
    const float* __restrict__ raw_down,
    const float* __restrict__ a_scales,
    const float* __restrict__ md_scales,
    uint8_t* __restrict__ gd_fp8,
    float* __restrict__ gd_scales,
    int t, int m_pad, int lowrank, float inv_hc
) {
    const int tok = blockIdx.x;
    if (tok >= m_pad) return;
    const int tid = threadIdx.x;
    uint8_t* dst = gd_fp8 + static_cast<size_t>(tok) * lowrank;
    if (tok >= t) {
        for (int r = tid; r < lowrank; r += 256) dst[r] = 0;
        if (tid == 0) gd_scales[tok] = 0.0f;
        return;
    }
    const float* src = raw_down + static_cast<size_t>(tok) * lowrank;
    const float asc_hc = a_scales[tok] * inv_hc;
    __shared__ float smem[8];
    const int lane = tid & 31, warp = tid >> 5;
    if (lowrank <= 256) {
        float val = 0.0f;
        if (tid < lowrank) {
            float x = src[tid] * asc_hc * md_scales[tid];
            val = x / (1.0f + expf(-x));
        }
        float amax = fabsf(val);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_down_sync(0xffffffffu, amax, off));
        if (lane == 0) smem[warp] = amax;
        __syncthreads();
        if (warp == 0) {
            float v = (lane < 8) ? smem[lane] : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0x000000ffu, v, off));
            if (lane == 0) smem[0] = fmaxf(v / 448.0f, 1e-12f);
        }
        __syncthreads();
        const float sc = smem[0];
        if (tid == 0) gd_scales[tok] = sc;
        if (tid < lowrank) {
            dst[tid] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(val / sc, __NV_SATFINITE, __NV_E4M3));
        }
    } else {
        float amax = 0.0f;
        for (int r = tid; r < lowrank; r += 256) {
            float x = src[r] * asc_hc * md_scales[r];
            float val = x / (1.0f + expf(-x));
            amax = fmaxf(amax, fabsf(val));
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_down_sync(0xffffffffu, amax, off));
        if (lane == 0) smem[warp] = amax;
        __syncthreads();
        if (warp == 0) {
            float v = (lane < 8) ? smem[lane] : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0x000000ffu, v, off));
            if (lane == 0) smem[0] = fmaxf(v / 448.0f, 1e-12f);
        }
        __syncthreads();
        const float sc = smem[0];
        const float inv_sc = 1.0f / sc;
        if (tid == 0) gd_scales[tok] = sc;
        for (int r = tid; r < lowrank; r += 256) {
            float x = src[r] * asc_hc * md_scales[r];
            float val = x / (1.0f + expf(-x));
            dst[r] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(val * inv_sc, __NV_SATFINITE, __NV_E4M3));
        }
    }
}

template <bool NORMED_BF16>
__global__ void hc_mix_mean_sigmoid_scaled_bf16_v2_kernel(
    const __nv_bfloat16* __restrict__ gate_up_bf16,
    const float* __restrict__ gd_scales,
    const float* __restrict__ mu_scales,
    const float* __restrict__ normed,
    float* __restrict__ mixed,
    int t, int hc_count, int hidden
) {
    if (hc_count == 4 && (hidden & 3) == 0) {
        const int n4 = hidden >> 2;
        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= t * n4) return;
        const int tok = idx / n4;
        const int h4 = idx % n4;
        const float gsc = gd_scales ? gd_scales[tok] : 1.0f;
        const size_t base4 = static_cast<size_t>(tok) * (4 * n4) + h4;
        const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(gate_up_bf16);
        const float4* n4p = reinterpret_cast<const float4*>(normed);
        const float4* s4p = reinterpret_cast<const float4*>(mu_scales);
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const size_t p4 = base4 + static_cast<size_t>(b) * n4;
            float2 gf0 = __bfloat1622float2(g2[2 * p4 + 0]);
            float2 gf1 = __bfloat1622float2(g2[2 * p4 + 1]);
            float4 ws = mu_scales ? s4p[static_cast<size_t>(b) * n4 + h4] : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            float4 nv;
            if constexpr (NORMED_BF16) {
                const __nv_bfloat162* nb2 = reinterpret_cast<const __nv_bfloat162*>(normed);
                float2 nf0 = __bfloat1622float2(nb2[2 * p4 + 0]);
                float2 nf1 = __bfloat1622float2(nb2[2 * p4 + 1]);
                nv = make_float4(nf0.x, nf0.y, nf1.x, nf1.y);
            } else {
                nv = n4p[p4];
            }
            acc.x = fmaf(nv.x / (1.0f + expf(-(gf0.x * gsc * ws.x))), 1.0f, acc.x);
            acc.y = fmaf(nv.y / (1.0f + expf(-(gf0.y * gsc * ws.y))), 1.0f, acc.y);
            acc.z = fmaf(nv.z / (1.0f + expf(-(gf1.x * gsc * ws.z))), 1.0f, acc.z);
            acc.w = fmaf(nv.w / (1.0f + expf(-(gf1.y * gsc * ws.w))), 1.0f, acc.w);
        }
        acc.x *= 0.25f; acc.y *= 0.25f; acc.z *= 0.25f; acc.w *= 0.25f;
        reinterpret_cast<float4*>(mixed)[idx] = acc;
        return;
    }
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = t * hidden;
    if (idx >= total) return;
    const int tok = idx / hidden;
    const int h = idx % hidden;
    const int hdim = hc_count * hidden;
    const float gsc = gd_scales[tok];
    const float inv_hc = 1.0f / static_cast<float>(hc_count);
    float sum = 0.0f;
    for (int b = 0; b < hc_count; ++b) {
        const size_t pos = static_cast<size_t>(tok) * hdim + b * hidden + h;
        float g = __bfloat162float(gate_up_bf16[pos]) * gsc * mu_scales[b * hidden + h];
        sum += (1.0f / (1.0f + expf(-g))) * normed[pos];
    }
    mixed[idx] = sum * inv_hc;
}

template <bool NORMED_BF16>
__global__ void __launch_bounds__(512) hc_compute_inj_4_fp8_kernel(
    const float* __restrict__ normed,
    const uint8_t* __restrict__ inj_codes,
    const float* __restrict__ inj_scales,
    float* __restrict__ s_inj_out,
    int t, int hidden
) {
    const int tok = blockIdx.x;
    if (tok >= t) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int hdim = 4 * hidden;
    const float4* n4 = reinterpret_cast<const float4*>(normed + static_cast<size_t>(tok) * hdim);
    const int k16 = hdim >> 4;

    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
    const uint4* b16_0 = reinterpret_cast<const uint4*>(inj_codes + static_cast<size_t>(0) * hdim);
    const uint4* b16_1 = reinterpret_cast<const uint4*>(inj_codes + static_cast<size_t>(1) * hdim);
    const uint4* b16_2 = reinterpret_cast<const uint4*>(inj_codes + static_cast<size_t>(2) * hdim);
    const uint4* b16_3 = reinterpret_cast<const uint4*>(inj_codes + static_cast<size_t>(3) * hdim);

    for (int i = tid; i < k16; i += 512) {
        float4 nv0, nv1, nv2, nv3;
        if constexpr (NORMED_BF16) {
            const uint4* nb = reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(normed) + static_cast<size_t>(tok) * hdim);
            uint4 b0 = nb[2 * i + 0];
            uint4 b1 = nb[2 * i + 1];
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b0.x));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b0.y));
            float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b0.z));
            float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b0.w));
            nv0 = make_float4(f0.x, f0.y, f1.x, f1.y);
            nv1 = make_float4(f2.x, f2.y, f3.x, f3.y);
            float2 f4 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b1.x));
            float2 f5 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b1.y));
            float2 f6 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b1.z));
            float2 f7 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b1.w));
            nv2 = make_float4(f4.x, f4.y, f5.x, f5.y);
            nv3 = make_float4(f6.x, f6.y, f7.x, f7.y);
        } else {
            nv0 = n4[4 * i + 0];
            nv1 = n4[4 * i + 1];
            nv2 = n4[4 * i + 2];
            nv3 = n4[4 * i + 3];
        }
        #define ACC_INJ_C(B, ACC) do {             uint4 bv = (B)[i];             float4 w0 = unpack_e4m3x4_f32(bv.x);             float4 w1 = unpack_e4m3x4_f32(bv.y);             float4 w2 = unpack_e4m3x4_f32(bv.z);             float4 w3 = unpack_e4m3x4_f32(bv.w);             (ACC) = fmaf(nv0.x, w0.x, (ACC)); (ACC) = fmaf(nv0.y, w0.y, (ACC));             (ACC) = fmaf(nv0.z, w0.z, (ACC)); (ACC) = fmaf(nv0.w, w0.w, (ACC));             (ACC) = fmaf(nv1.x, w1.x, (ACC)); (ACC) = fmaf(nv1.y, w1.y, (ACC));             (ACC) = fmaf(nv1.z, w1.z, (ACC)); (ACC) = fmaf(nv1.w, w1.w, (ACC));             (ACC) = fmaf(nv2.x, w2.x, (ACC)); (ACC) = fmaf(nv2.y, w2.y, (ACC));             (ACC) = fmaf(nv2.z, w2.z, (ACC)); (ACC) = fmaf(nv2.w, w2.w, (ACC));             (ACC) = fmaf(nv3.x, w3.x, (ACC)); (ACC) = fmaf(nv3.y, w3.y, (ACC));             (ACC) = fmaf(nv3.z, w3.z, (ACC)); (ACC) = fmaf(nv3.w, w3.w, (ACC));         } while (0)
        ACC_INJ_C(b16_0, p0);
        ACC_INJ_C(b16_1, p1);
        ACC_INJ_C(b16_2, p2);
        ACC_INJ_C(b16_3, p3);
        #undef ACC_INJ_C
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        p0 += __shfl_down_sync(0xffffffffu, p0, off);
        p1 += __shfl_down_sync(0xffffffffu, p1, off);
        p2 += __shfl_down_sync(0xffffffffu, p2, off);
        p3 += __shfl_down_sync(0xffffffffu, p3, off);
    }

    __shared__ float smem[4][16];
    if (lane == 0) {
        smem[0][warp] = p0;
        smem[1][warp] = p1;
        smem[2][warp] = p2;
        smem[3][warp] = p3;
    }
    __syncthreads();

    if (warp == 0 && lane < 16) {
        float v0 = smem[0][lane], v1 = smem[1][lane], v2 = smem[2][lane], v3 = smem[3][lane];
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            v0 += __shfl_down_sync(0x0000ffffu, v0, off);
            v1 += __shfl_down_sync(0x0000ffffu, v1, off);
            v2 += __shfl_down_sync(0x0000ffffu, v2, off);
            v3 += __shfl_down_sync(0x0000ffffu, v3, off);
        }
        if (lane == 0) {
            float* dst = s_inj_out + static_cast<size_t>(tok) * 4;
            dst[0] = 2.0f / (1.0f + expf(-(v0 * inj_scales[0] * 0.25f)));
            dst[1] = 2.0f / (1.0f + expf(-(v1 * inj_scales[1] * 0.25f)));
            dst[2] = 2.0f / (1.0f + expf(-(v2 * inj_scales[2] * 0.25f)));
            dst[3] = 2.0f / (1.0f + expf(-(v3 * inj_scales[3] * 0.25f)));
        }
    }
}

__global__ void __launch_bounds__(256) hc_combine_precomp_inj_fixed_4_inplace_kernel(
    float* __restrict__ hyper_io,
    const int32_t* __restrict__ moe_fixed,
    const float* __restrict__ s_inj,
    int t, int hidden
) {
    const int tok = blockIdx.x;
    if (tok >= t) return;
    const int tid = threadIdx.x;
    const float4 inj = reinterpret_cast<const float4*>(s_inj)[tok];
    const float inv_fx = 1.0f / 262144.0f;
    const size_t hbase = static_cast<size_t>(tok) * (4 * static_cast<size_t>(hidden));
    const size_t bbase = static_cast<size_t>(tok) * static_cast<size_t>(hidden);
    if ((hidden & 3) == 0) {
        const int n4 = hidden >> 2;
        const int4* m4 = reinterpret_cast<const int4*>(moe_fixed + bbase);
        float4* h0 = reinterpret_cast<float4*>(hyper_io + hbase + 0 * hidden);
        float4* h1 = reinterpret_cast<float4*>(hyper_io + hbase + 1 * hidden);
        float4* h2 = reinterpret_cast<float4*>(hyper_io + hbase + 2 * hidden);
        float4* h3 = reinterpret_cast<float4*>(hyper_io + hbase + 3 * hidden);
        for (int h = tid; h < n4; h += 256) {
            int4 mv = m4[h];
            float4 bo = make_float4(mv.x * inv_fx, mv.y * inv_fx, mv.z * inv_fx, mv.w * inv_fx);
            float4 x0 = h0[h], x1 = h1[h], x2 = h2[h], x3 = h3[h];
            h0[h] = make_float4(fmaf(inj.x, bo.x, x0.x), fmaf(inj.x, bo.y, x0.y), fmaf(inj.x, bo.z, x0.z), fmaf(inj.x, bo.w, x0.w));
            h1[h] = make_float4(fmaf(inj.y, bo.x, x1.x), fmaf(inj.y, bo.y, x1.y), fmaf(inj.y, bo.z, x1.z), fmaf(inj.y, bo.w, x1.w));
            h2[h] = make_float4(fmaf(inj.z, bo.x, x2.x), fmaf(inj.z, bo.y, x2.y), fmaf(inj.z, bo.z, x2.z), fmaf(inj.z, bo.w, x2.w));
            h3[h] = make_float4(fmaf(inj.w, bo.x, x3.x), fmaf(inj.w, bo.y, x3.y), fmaf(inj.w, bo.z, x3.z), fmaf(inj.w, bo.w, x3.w));
        }
    } else {
        for (int h = tid; h < hidden; h += 256) {
            float bo = static_cast<float>(moe_fixed[bbase + h]) * inv_fx;
            hyper_io[hbase + 0 * hidden + h] = fmaf(inj.x, bo, hyper_io[hbase + 0 * hidden + h]);
            hyper_io[hbase + 1 * hidden + h] = fmaf(inj.y, bo, hyper_io[hbase + 1 * hidden + h]);
            hyper_io[hbase + 2 * hidden + h] = fmaf(inj.z, bo, hyper_io[hbase + 2 * hidden + h]);
            hyper_io[hbase + 3 * hidden + h] = fmaf(inj.w, bo, hyper_io[hbase + 3 * hidden + h]);
        }
    }
}

// High-occupancy 4-warp/CTA FP8 mix_down kernel for T in {1, 2, 3, 4}.
// Reads the [lowrank, hdim] FP8 weights ONCE across all TN tokens,
// splits K across 128 threads (1,024 active warps for lowrank=256), and
// preserves identical reduction order across TN=1..4.
template <int TN>
__global__ void __launch_bounds__(128) hc_mix_down_fp8_multi_kernel(
    const float* __restrict__ normed,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ scales,
    float* __restrict__ gate_down,
    int lowrank, int hdim, float inv_hc
) {
    const int col = blockIdx.x;
    if (col >= lowrank) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const uint4* b16 = reinterpret_cast<const uint4*>(codes + static_cast<size_t>(col) * hdim);
    const int k16 = hdim >> 4;
    const float scale = scales[col] * inv_hc;

    // Stage first weight load before waiting on preceding RMSNorm via PDL.
    uint4 bv_first = (tid < k16) ? b16[tid] : make_uint4(0, 0, 0, 0);
    pdl_wait();

    float acc[TN];
    #pragma unroll
    for (int j = 0; j < TN; ++j) acc[j] = 0.0f;

    for (int i = tid; i < k16; i += 128) {
        uint4 bv = (i == tid) ? bv_first : b16[i];
        float4 w0 = unpack_e4m3x4_f32(bv.x);
        float4 w1 = unpack_e4m3x4_f32(bv.y);
        float4 w2 = unpack_e4m3x4_f32(bv.z);
        float4 w3 = unpack_e4m3x4_f32(bv.w);

        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            const float4* a4 = reinterpret_cast<const float4*>(normed + static_cast<size_t>(j) * hdim);
            float4 av0 = a4[4 * i + 0];
            float4 av1 = a4[4 * i + 1];
            float4 av2 = a4[4 * i + 2];
            float4 av3 = a4[4 * i + 3];
            float a = acc[j];
            a = fmaf(av0.x, w0.x, a); a = fmaf(av0.y, w0.y, a);
            a = fmaf(av0.z, w0.z, a); a = fmaf(av0.w, w0.w, a);
            a = fmaf(av1.x, w1.x, a); a = fmaf(av1.y, w1.y, a);
            a = fmaf(av1.z, w1.z, a); a = fmaf(av1.w, w1.w, a);
            a = fmaf(av2.x, w2.x, a); a = fmaf(av2.y, w2.y, a);
            a = fmaf(av2.z, w2.z, a); a = fmaf(av2.w, w2.w, a);
            a = fmaf(av3.x, w3.x, a); a = fmaf(av3.y, w3.y, a);
            a = fmaf(av3.z, w3.z, a); a = fmaf(av3.w, w3.w, a);
            acc[j] = a;
        }
    }

    __shared__ float smem[TN][4];
    #pragma unroll
    for (int j = 0; j < TN; ++j) {
        float a = acc[j];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            a += __shfl_down_sync(0xffffffffu, a, off);
        }
        if (lane == 0) smem[j][warp] = a;
    }
    __syncthreads();

    if (warp == 0 && lane < TN) {
        float total = smem[lane][0] + smem[lane][1] + smem[lane][2] + smem[lane][3];
        float v = total * scale;
        gate_down[static_cast<size_t>(lane) * lowrank + col] = v / (1.0f + expf(-v));
    }
    pdl_trigger();
}

// High-occupancy 4-warp/CTA FP8 mix_up + mean kernel for hc_count=4, T in {1, 2, 3, 4}.
// Uses 8-byte (uint2, 8 FP8 elements) loads per lane so all 32 lanes are active for
// lowrank=256 (32 * 8 = 256 -> 100% lane utilization) and reads weights ONCE across TN tokens.
template <int TN, int MAX_LR>
__global__ void __launch_bounds__(128) hc_mix_up_mean_4_fp8_multi_kernel(
    const float* __restrict__ gate_down,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ scales,
    const float* __restrict__ normed,
    float* __restrict__ mixed,
    int hidden, int lowrank
) {
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int h = blockIdx.x * 4 + warp_id;

    // Preload weights for first K-step before PDL wait on gate_down.
    const int k8 = lowrank >> 3;
    uint2 w_pre0 = make_uint2(0, 0), w_pre1 = make_uint2(0, 0);
    uint2 w_pre2 = make_uint2(0, 0), w_pre3 = make_uint2(0, 0);
    const uint2* b8_0 = nullptr;
    const uint2* b8_1 = nullptr;
    const uint2* b8_2 = nullptr;
    const uint2* b8_3 = nullptr;
    if (h < hidden) {
        b8_0 = reinterpret_cast<const uint2*>(codes + static_cast<size_t>(0 * hidden + h) * lowrank);
        b8_1 = reinterpret_cast<const uint2*>(codes + static_cast<size_t>(1 * hidden + h) * lowrank);
        b8_2 = reinterpret_cast<const uint2*>(codes + static_cast<size_t>(2 * hidden + h) * lowrank);
        b8_3 = reinterpret_cast<const uint2*>(codes + static_cast<size_t>(3 * hidden + h) * lowrank);
        if (lane < k8) {
            w_pre0 = b8_0[lane];
            w_pre1 = b8_1[lane];
            w_pre2 = b8_2[lane];
            w_pre3 = b8_3[lane];
        }
    }

    pdl_wait();

    __shared__ float s_gd[TN][MAX_LR];
    const int total_gd = TN * lowrank;
    for (int idx = tid; idx < total_gd; idx += 128) {
        int j = idx / lowrank;
        int c = idx % lowrank;
        s_gd[j][c] = gate_down[idx];
    }
    __syncthreads();

    if (h >= hidden) return;

    float acc0[TN], acc1[TN], acc2[TN], acc3[TN];
    #pragma unroll
    for (int j = 0; j < TN; ++j) {
        acc0[j] = 0.0f; acc1[j] = 0.0f; acc2[j] = 0.0f; acc3[j] = 0.0f;
    }

    for (int i = lane; i < k8; i += 32) {
        uint2 bv0 = (i == lane) ? w_pre0 : b8_0[i];
        uint2 bv1 = (i == lane) ? w_pre1 : b8_1[i];
        uint2 bv2 = (i == lane) ? w_pre2 : b8_2[i];
        uint2 bv3 = (i == lane) ? w_pre3 : b8_3[i];

        float4 w0a = unpack_e4m3x4_f32(bv0.x), w0b = unpack_e4m3x4_f32(bv0.y);
        float4 w1a = unpack_e4m3x4_f32(bv1.x), w1b = unpack_e4m3x4_f32(bv1.y);
        float4 w2a = unpack_e4m3x4_f32(bv2.x), w2b = unpack_e4m3x4_f32(bv2.y);
        float4 w3a = unpack_e4m3x4_f32(bv3.x), w3b = unpack_e4m3x4_f32(bv3.y);

        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            const float4* g4 = reinterpret_cast<const float4*>(s_gd[j]);
            float4 ga = g4[2 * i + 0];
            float4 gb = g4[2 * i + 1];

            #define FMA8(ACC, WA, WB) do { \
                (ACC) = fmaf(ga.x, (WA).x, (ACC)); (ACC) = fmaf(ga.y, (WA).y, (ACC)); \
                (ACC) = fmaf(ga.z, (WA).z, (ACC)); (ACC) = fmaf(ga.w, (WA).w, (ACC)); \
                (ACC) = fmaf(gb.x, (WB).x, (ACC)); (ACC) = fmaf(gb.y, (WB).y, (ACC)); \
                (ACC) = fmaf(gb.z, (WB).z, (ACC)); (ACC) = fmaf(gb.w, (WB).w, (ACC)); \
            } while (0)
            FMA8(acc0[j], w0a, w0b);
            FMA8(acc1[j], w1a, w1b);
            FMA8(acc2[j], w2a, w2b);
            FMA8(acc3[j], w3a, w3b);
            #undef FMA8
        }
    }

    const float sc0 = scales[0 * hidden + h];
    const float sc1 = scales[1 * hidden + h];
    const float sc2 = scales[2 * hidden + h];
    const float sc3 = scales[3 * hidden + h];

    #pragma unroll
    for (int j = 0; j < TN; ++j) {
        float a0 = acc0[j], a1 = acc1[j], a2 = acc2[j], a3 = acc3[j];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            a0 += __shfl_down_sync(0xffffffffu, a0, off);
            a1 += __shfl_down_sync(0xffffffffu, a1, off);
            a2 += __shfl_down_sync(0xffffffffu, a2, off);
            a3 += __shfl_down_sync(0xffffffffu, a3, off);
        }
        if (lane == 0) {
            float g0 = 1.0f / (1.0f + expf(-(a0 * sc0)));
            float g1 = 1.0f / (1.0f + expf(-(a1 * sc1)));
            float g2 = 1.0f / (1.0f + expf(-(a2 * sc2)));
            float g3 = 1.0f / (1.0f + expf(-(a3 * sc3)));
            const size_t nbase = static_cast<size_t>(j) * 4 * hidden;
            float sum = g0 * normed[nbase + 0 * hidden + h]
                      + g1 * normed[nbase + 1 * hidden + h]
                      + g2 * normed[nbase + 2 * hidden + h]
                      + g3 * normed[nbase + 3 * hidden + h];
            mixed[static_cast<size_t>(j) * hidden + h] = sum * 0.25f;
        }
    }
    pdl_trigger();
}

__device__ __forceinline__ uint4 ld_global_cs_u4_v2(const void* ptr) {
    uint4 r;
    asm volatile(
        "ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
        : "l"(ptr));
    return r;
}

// 2-row-per-warp (8 rows/CTA) 128-bit uint4 streaming FP8 mix_up + mean kernel for
// hc_count=4, lowrank <= 256, (lowrank & 15) == 0, T in {1..4}.
// 16 lanes per row x 16 FP8/lane = 256 -> full 128B coalesced weight transactions + PDL.
template <int TN>
__global__ void __launch_bounds__(128) hc_mix_up_mean_4_fp8_u4_2row_kernel(
    const float* __restrict__ gate_down,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ scales,
    const float* __restrict__ normed,
    float* __restrict__ mixed,
    int hidden, int lowrank
) {
    const int tid = threadIdx.x;
    const int half_warp = tid >> 4; // 0..7 (8 rows per CTA)
    const int hlane = tid & 15;     // 0..15
    const int h = blockIdx.x * 8 + half_warp;
    const int k16 = lowrank >> 4;

    uint4 w_pre0 = make_uint4(0, 0, 0, 0), w_pre1 = make_uint4(0, 0, 0, 0);
    uint4 w_pre2 = make_uint4(0, 0, 0, 0), w_pre3 = make_uint4(0, 0, 0, 0);
    const uint4* b16_0 = nullptr;
    const uint4* b16_1 = nullptr;
    const uint4* b16_2 = nullptr;
    const uint4* b16_3 = nullptr;
    if (h < hidden) {
        b16_0 = reinterpret_cast<const uint4*>(codes + static_cast<size_t>(0 * hidden + h) * lowrank);
        b16_1 = reinterpret_cast<const uint4*>(codes + static_cast<size_t>(1 * hidden + h) * lowrank);
        b16_2 = reinterpret_cast<const uint4*>(codes + static_cast<size_t>(2 * hidden + h) * lowrank);
        b16_3 = reinterpret_cast<const uint4*>(codes + static_cast<size_t>(3 * hidden + h) * lowrank);
        if (hlane < k16) {
            w_pre0 = ld_global_cs_u4_v2(&b16_0[hlane]);
            w_pre1 = ld_global_cs_u4_v2(&b16_1[hlane]);
            w_pre2 = ld_global_cs_u4_v2(&b16_2[hlane]);
            w_pre3 = ld_global_cs_u4_v2(&b16_3[hlane]);
        }
    }

    pdl_wait();

    __shared__ float s_gd[TN][256];
    const int total_gd = TN * lowrank;
    for (int idx = tid; idx < total_gd; idx += 128) {
        int j = idx / lowrank;
        int c = idx % lowrank;
        s_gd[j][c] = gate_down[idx];
    }
    __syncthreads();

    if (h < hidden) {
        float acc0[TN], acc1[TN], acc2[TN], acc3[TN];
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            acc0[j] = 0.0f; acc1[j] = 0.0f; acc2[j] = 0.0f; acc3[j] = 0.0f;
        }

        if (hlane < k16) {
            float4 w0a = unpack_e4m3x4_f32(w_pre0.x), w0b = unpack_e4m3x4_f32(w_pre0.y);
            float4 w0c = unpack_e4m3x4_f32(w_pre0.z), w0d = unpack_e4m3x4_f32(w_pre0.w);
            float4 w1a = unpack_e4m3x4_f32(w_pre1.x), w1b = unpack_e4m3x4_f32(w_pre1.y);
            float4 w1c = unpack_e4m3x4_f32(w_pre1.z), w1d = unpack_e4m3x4_f32(w_pre1.w);
            float4 w2a = unpack_e4m3x4_f32(w_pre2.x), w2b = unpack_e4m3x4_f32(w_pre2.y);
            float4 w2c = unpack_e4m3x4_f32(w_pre2.z), w2d = unpack_e4m3x4_f32(w_pre2.w);
            float4 w3a = unpack_e4m3x4_f32(w_pre3.x), w3b = unpack_e4m3x4_f32(w_pre3.y);
            float4 w3c = unpack_e4m3x4_f32(w_pre3.z), w3d = unpack_e4m3x4_f32(w_pre3.w);

            #pragma unroll
            for (int j = 0; j < TN; ++j) {
                const float4* g4 = reinterpret_cast<const float4*>(s_gd[j]);
                float4 ga = g4[4 * hlane + 0];
                float4 gb = g4[4 * hlane + 1];
                float4 gc = g4[4 * hlane + 2];
                float4 gd = g4[4 * hlane + 3];

                #define FMA16(ACC, WA, WB, WC, WD) do { \
                    (ACC) = fmaf(ga.x, (WA).x, (ACC)); (ACC) = fmaf(ga.y, (WA).y, (ACC)); \
                    (ACC) = fmaf(ga.z, (WA).z, (ACC)); (ACC) = fmaf(ga.w, (WA).w, (ACC)); \
                    (ACC) = fmaf(gb.x, (WB).x, (ACC)); (ACC) = fmaf(gb.y, (WB).y, (ACC)); \
                    (ACC) = fmaf(gb.z, (WB).z, (ACC)); (ACC) = fmaf(gb.w, (WB).w, (ACC)); \
                    (ACC) = fmaf(gc.x, (WC).x, (ACC)); (ACC) = fmaf(gc.y, (WC).y, (ACC)); \
                    (ACC) = fmaf(gc.z, (WC).z, (ACC)); (ACC) = fmaf(gc.w, (WC).w, (ACC)); \
                    (ACC) = fmaf(gd.x, (WD).x, (ACC)); (ACC) = fmaf(gd.y, (WD).y, (ACC)); \
                    (ACC) = fmaf(gd.z, (WD).z, (ACC)); (ACC) = fmaf(gd.w, (WD).w, (ACC)); \
                } while (0)
                FMA16(acc0[j], w0a, w0b, w0c, w0d);
                FMA16(acc1[j], w1a, w1b, w1c, w1d);
                FMA16(acc2[j], w2a, w2b, w2c, w2d);
                FMA16(acc3[j], w3a, w3b, w3c, w3d);
                #undef FMA16
            }
        }

        const float sc0 = scales[0 * hidden + h];
        const float sc1 = scales[1 * hidden + h];
        const float sc2 = scales[2 * hidden + h];
        const float sc3 = scales[3 * hidden + h];
        const unsigned half_mask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;

        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            float a0 = acc0[j], a1 = acc1[j], a2 = acc2[j], a3 = acc3[j];
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                a0 += __shfl_down_sync(half_mask, a0, off);
                a1 += __shfl_down_sync(half_mask, a1, off);
                a2 += __shfl_down_sync(half_mask, a2, off);
                a3 += __shfl_down_sync(half_mask, a3, off);
            }
            if (hlane == 0) {
                float g0 = 1.0f / (1.0f + expf(-(a0 * sc0)));
                float g1 = 1.0f / (1.0f + expf(-(a1 * sc1)));
                float g2 = 1.0f / (1.0f + expf(-(a2 * sc2)));
                float g3 = 1.0f / (1.0f + expf(-(a3 * sc3)));
                const size_t nbase = static_cast<size_t>(j) * 4 * hidden;
                float sum = g0 * normed[nbase + 0 * hidden + h]
                          + g1 * normed[nbase + 1 * hidden + h]
                          + g2 * normed[nbase + 2 * hidden + h]
                          + g3 * normed[nbase + 3 * hidden + h];
                mixed[static_cast<size_t>(j) * hidden + h] = sum * 0.25f;
            }
        }
    }
    pdl_trigger();
}

// ---- HC Combine (FP8_E4M3_ROW) --------------------------------------------


template <bool IN_NORMED_BF16, bool OUT_NORMED_BF16>
__global__ void __launch_bounds__(512) hc_combine_mix_rmsnorm_fp8_inj_4_kernel(
    float* __restrict__ hyper_io,
    float* __restrict__ normed_io,
    const float* __restrict__ block_out,
    const uint8_t* __restrict__ attn_inj_codes,
    const float* __restrict__ attn_inj_scales,
    const __nv_bfloat16* __restrict__ next_hc_norm_w,
    uint8_t* __restrict__ out_fp8,
    float* __restrict__ out_scales,
    const uint8_t* __restrict__ mlp_inj_codes,
    const float* __restrict__ mlp_inj_scales,
    float* __restrict__ mlp_inj_out,
    int t, int m_pad, float eps
) {
    const int tok = blockIdx.x;
    if (tok >= m_pad) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    constexpr int hidden = 2048;
    constexpr int hdim = 4 * hidden;

    if (tok >= t) {
        uint32_t* d4 = reinterpret_cast<uint32_t*>(out_fp8 + static_cast<size_t>(tok) * hdim);
        constexpr int k4 = hdim >> 2;
        for (int i = tid; i < k4; i += 512) d4[i] = 0u;
        if (tid == 0) out_scales[tok] = 0.0f;
        return;
    }

    // Pass 1: compute attention inject gates s_inj[0..3] from old normed_io.
    const float4* n4 = reinterpret_cast<const float4*>(normed_io + static_cast<size_t>(tok) * hdim);
    constexpr int k16 = hdim >> 4; // 512 -> 1 iteration per thread
    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
    const uint4* b16_0 = reinterpret_cast<const uint4*>(attn_inj_codes + static_cast<size_t>(0) * hdim);
    const uint4* b16_1 = reinterpret_cast<const uint4*>(attn_inj_codes + static_cast<size_t>(1) * hdim);
    const uint4* b16_2 = reinterpret_cast<const uint4*>(attn_inj_codes + static_cast<size_t>(2) * hdim);
    const uint4* b16_3 = reinterpret_cast<const uint4*>(attn_inj_codes + static_cast<size_t>(3) * hdim);

    {
        const int i = tid;
        float4 nv0, nv1, nv2, nv3;
        if constexpr (IN_NORMED_BF16) {
            const uint4* nb = reinterpret_cast<const uint4*>(
                reinterpret_cast<const __nv_bfloat16*>(normed_io) + static_cast<size_t>(tok) * hdim);
            uint4 b0 = nb[2 * i + 0];
            uint4 b1 = nb[2 * i + 1];
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b0.x));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b0.y));
            float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b0.z));
            float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b0.w));
            nv0 = make_float4(f0.x, f0.y, f1.x, f1.y);
            nv1 = make_float4(f2.x, f2.y, f3.x, f3.y);
            float2 f4 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b1.x));
            float2 f5 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b1.y));
            float2 f6 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b1.z));
            float2 f7 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b1.w));
            nv2 = make_float4(f4.x, f4.y, f5.x, f5.y);
            nv3 = make_float4(f6.x, f6.y, f7.x, f7.y);
        } else {
            nv0 = n4[4 * i + 0];
            nv1 = n4[4 * i + 1];
            nv2 = n4[4 * i + 2];
            nv3 = n4[4 * i + 3];
        }
        #define ACC_INJ_F(B, ACC) do { \
            uint4 bv = (B)[i]; \
            float4 w0 = unpack_e4m3x4_f32(bv.x); \
            float4 w1 = unpack_e4m3x4_f32(bv.y); \
            float4 w2 = unpack_e4m3x4_f32(bv.z); \
            float4 w3 = unpack_e4m3x4_f32(bv.w); \
            (ACC) = fmaf(nv0.x, w0.x, (ACC)); (ACC) = fmaf(nv0.y, w0.y, (ACC)); \
            (ACC) = fmaf(nv0.z, w0.z, (ACC)); (ACC) = fmaf(nv0.w, w0.w, (ACC)); \
            (ACC) = fmaf(nv1.x, w1.x, (ACC)); (ACC) = fmaf(nv1.y, w1.y, (ACC)); \
            (ACC) = fmaf(nv1.z, w1.z, (ACC)); (ACC) = fmaf(nv1.w, w1.w, (ACC)); \
            (ACC) = fmaf(nv2.x, w2.x, (ACC)); (ACC) = fmaf(nv2.y, w2.y, (ACC)); \
            (ACC) = fmaf(nv2.z, w2.z, (ACC)); (ACC) = fmaf(nv2.w, w2.w, (ACC)); \
            (ACC) = fmaf(nv3.x, w3.x, (ACC)); (ACC) = fmaf(nv3.y, w3.y, (ACC)); \
            (ACC) = fmaf(nv3.z, w3.z, (ACC)); (ACC) = fmaf(nv3.w, w3.w, (ACC)); \
        } while (0)
        ACC_INJ_F(b16_0, p0);
        ACC_INJ_F(b16_1, p1);
        ACC_INJ_F(b16_2, p2);
        ACC_INJ_F(b16_3, p3);
        #undef ACC_INJ_F
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        p0 += __shfl_down_sync(0xffffffffu, p0, off);
        p1 += __shfl_down_sync(0xffffffffu, p1, off);
        p2 += __shfl_down_sync(0xffffffffu, p2, off);
        p3 += __shfl_down_sync(0xffffffffu, p3, off);
    }

    __shared__ float smem[4][16];
    if (lane == 0) {
        smem[0][warp] = p0;
        smem[1][warp] = p1;
        smem[2][warp] = p2;
        smem[3][warp] = p3;
    }
    __syncthreads();

    __shared__ float s_vec[4];
    if (warp == 0 && lane < 16) {
        float v0 = smem[0][lane], v1 = smem[1][lane], v2 = smem[2][lane], v3 = smem[3][lane];
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            v0 += __shfl_down_sync(0x0000ffffu, v0, off);
            v1 += __shfl_down_sync(0x0000ffffu, v1, off);
            v2 += __shfl_down_sync(0x0000ffffu, v2, off);
            v3 += __shfl_down_sync(0x0000ffffu, v3, off);
        }
        if (lane == 0) {
            s_vec[0] = 2.0f / (1.0f + expf(-(v0 * attn_inj_scales[0] * 0.25f)));
            s_vec[1] = 2.0f / (1.0f + expf(-(v1 * attn_inj_scales[1] * 0.25f)));
            s_vec[2] = 2.0f / (1.0f + expf(-(v2 * attn_inj_scales[2] * 0.25f)));
            s_vec[3] = 2.0f / (1.0f + expf(-(v3 * attn_inj_scales[3] * 0.25f)));
        }
    }
    __syncthreads();

    // Pass 2: update hyper_io in-place AND keep all 4 float4 branches in registers!
    const float i0 = s_vec[0], i1 = s_vec[1], i2 = s_vec[2], i3 = s_vec[3];
    const size_t hbase = static_cast<size_t>(tok) * hdim;
    const size_t bbase = static_cast<size_t>(tok) * hidden;
    const float4 bo = reinterpret_cast<const float4*>(block_out + bbase)[tid];

    float4* h0 = reinterpret_cast<float4*>(hyper_io + hbase + 0 * hidden);
    float4* h1 = reinterpret_cast<float4*>(hyper_io + hbase + 1 * hidden);
    float4* h2 = reinterpret_cast<float4*>(hyper_io + hbase + 2 * hidden);
    float4* h3 = reinterpret_cast<float4*>(hyper_io + hbase + 3 * hidden);

    float4 x0 = h0[tid], x1 = h1[tid], x2 = h2[tid], x3 = h3[tid];
    float4 o0 = make_float4(fmaf(i0, bo.x, x0.x), fmaf(i0, bo.y, x0.y), fmaf(i0, bo.z, x0.z), fmaf(i0, bo.w, x0.w));
    float4 o1 = make_float4(fmaf(i1, bo.x, x1.x), fmaf(i1, bo.y, x1.y), fmaf(i1, bo.z, x1.z), fmaf(i1, bo.w, x1.w));
    float4 o2 = make_float4(fmaf(i2, bo.x, x2.x), fmaf(i2, bo.y, x2.y), fmaf(i2, bo.z, x2.z), fmaf(i2, bo.w, x2.w));
    float4 o3 = make_float4(fmaf(i3, bo.x, x3.x), fmaf(i3, bo.y, x3.y), fmaf(i3, bo.z, x3.z), fmaf(i3, bo.w, x3.w));
    h0[tid] = o0;
    h1[tid] = o1;
    h2[tid] = o2;
    h3[tid] = o3;

    // Pass 3: fused grouped Gemma RMSNorm in registers (zero re-read of hyper_io!).
    float sq0 = fmaf(o0.x, o0.x, fmaf(o0.y, o0.y, fmaf(o0.z, o0.z, o0.w * o0.w)));
    float sq1 = fmaf(o1.x, o1.x, fmaf(o1.y, o1.y, fmaf(o1.z, o1.z, o1.w * o1.w)));
    float sq2 = fmaf(o2.x, o2.x, fmaf(o2.y, o2.y, fmaf(o2.z, o2.z, o2.w * o2.w)));
    float sq3 = fmaf(o3.x, o3.x, fmaf(o3.y, o3.y, fmaf(o3.z, o3.z, o3.w * o3.w)));

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq0 += __shfl_down_sync(0xffffffffu, sq0, off);
        sq1 += __shfl_down_sync(0xffffffffu, sq1, off);
        sq2 += __shfl_down_sync(0xffffffffu, sq2, off);
        sq3 += __shfl_down_sync(0xffffffffu, sq3, off);
    }
    if (lane == 0) {
        smem[0][warp] = sq0;
        smem[1][warp] = sq1;
        smem[2][warp] = sq2;
        smem[3][warp] = sq3;
    }
    __syncthreads();

    if (warp == 0 && lane < 16) {
        float v0 = smem[0][lane], v1 = smem[1][lane], v2 = smem[2][lane], v3 = smem[3][lane];
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            v0 += __shfl_down_sync(0x0000ffffu, v0, off);
            v1 += __shfl_down_sync(0x0000ffffu, v1, off);
            v2 += __shfl_down_sync(0x0000ffffu, v2, off);
            v3 += __shfl_down_sync(0x0000ffffu, v3, off);
        }
        if (lane == 0) {
            s_vec[0] = rsqrtf(v0 * (1.0f / 2048.0f) + eps);
            s_vec[1] = rsqrtf(v1 * (1.0f / 2048.0f) + eps);
            s_vec[2] = rsqrtf(v2 * (1.0f / 2048.0f) + eps);
            s_vec[3] = rsqrtf(v3 * (1.0f / 2048.0f) + eps);
        }
    }
    __syncthreads();

    float4 regs[4] = {o0, o1, o2, o3};
    float4 nrm[4];
    float local_amax = 0.0f;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const float ir = s_vec[b];
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(next_hc_norm_w + static_cast<size_t>(b) * hidden);
        float2 wa = __bfloat1622float2(w2[2 * tid + 0]);
        float2 wb = __bfloat1622float2(w2[2 * tid + 1]);
        float4 r = make_float4(
            regs[b].x * ir * (1.0f + wa.x),
            regs[b].y * ir * (1.0f + wa.y),
            regs[b].z * ir * (1.0f + wb.x),
            regs[b].w * ir * (1.0f + wb.y));
        const size_t b_off = hbase + static_cast<size_t>(b) * hidden;
        if constexpr (OUT_NORMED_BF16) {
            __nv_bfloat162* ob2 = reinterpret_cast<__nv_bfloat162*>(
                reinterpret_cast<__nv_bfloat16*>(normed_io) + b_off);
            __nv_bfloat162 bf0 = __floats2bfloat162_rn(r.x, r.y);
            __nv_bfloat162 bf1 = __floats2bfloat162_rn(r.z, r.w);
            ob2[2 * tid + 0] = bf0;
            ob2[2 * tid + 1] = bf1;
            float2 fa = __bfloat1622float2(bf0);
            float2 fb = __bfloat1622float2(bf1);
            nrm[b] = make_float4(fa.x, fa.y, fb.x, fb.y);
        } else {
            reinterpret_cast<float4*>(normed_io + b_off)[tid] = r;
            nrm[b] = r;
        }
        regs[b] = r;
        local_amax = fmaxf(local_amax, fmaxf(fmaxf(fabsf(r.x), fabsf(r.y)), fmaxf(fabsf(r.z), fabsf(r.w))));
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_amax = fmaxf(local_amax, __shfl_down_sync(0xffffffffu, local_amax, off));
    }
    if (lane == 0) smem[0][warp] = local_amax;
    __syncthreads();
    if (warp == 0 && lane < 16) {
        float v = smem[0][lane];
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            v = fmaxf(v, __shfl_down_sync(0x0000ffffu, v, off));
        }
        if (lane == 0) s_vec[0] = fmaxf(v / 448.0f, 1e-12f);
    }
    __syncthreads();

    const float sc = s_vec[0];
    const float inv_sc = 1.0f / sc;
    if (tid == 0) out_scales[tok] = sc;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        uint32_t* d4 = reinterpret_cast<uint32_t*>(out_fp8 + hbase + static_cast<size_t>(b) * hidden);
        d4[tid] = f32x4_to_e4m3x4(regs[b], inv_sc);
    }

    // Pass 4 (optional): fused MLP inject gate computation in registers (zero re-read of normed_io!).
    if (mlp_inj_codes != nullptr) {
        float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const size_t col4 = static_cast<size_t>(b) * hidden + static_cast<size_t>(tid) * 4;
            const float4 nr = nrm[b];
            #define ACC_MLP_INJ(J, Q) do { \
                uint32_t bv = *reinterpret_cast<const uint32_t*>(mlp_inj_codes + static_cast<size_t>(J) * hdim + col4); \
                float4 wv = unpack_e4m3x4_f32(bv); \
                (Q) = fmaf(nr.x, wv.x, (Q)); (Q) = fmaf(nr.y, wv.y, (Q)); \
                (Q) = fmaf(nr.z, wv.z, (Q)); (Q) = fmaf(nr.w, wv.w, (Q)); \
            } while (0)
            ACC_MLP_INJ(0, q0);
            ACC_MLP_INJ(1, q1);
            ACC_MLP_INJ(2, q2);
            ACC_MLP_INJ(3, q3);
            #undef ACC_MLP_INJ
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            q0 += __shfl_down_sync(0xffffffffu, q0, off);
            q1 += __shfl_down_sync(0xffffffffu, q1, off);
            q2 += __shfl_down_sync(0xffffffffu, q2, off);
            q3 += __shfl_down_sync(0xffffffffu, q3, off);
        }
        if (lane == 0) {
            smem[0][warp] = q0;
            smem[1][warp] = q1;
            smem[2][warp] = q2;
            smem[3][warp] = q3;
        }
        __syncthreads();
        if (warp == 0 && lane < 16) {
            float v0 = smem[0][lane], v1 = smem[1][lane], v2 = smem[2][lane], v3 = smem[3][lane];
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                v0 += __shfl_down_sync(0x0000ffffu, v0, off);
                v1 += __shfl_down_sync(0x0000ffffu, v1, off);
                v2 += __shfl_down_sync(0x0000ffffu, v2, off);
                v3 += __shfl_down_sync(0x0000ffffu, v3, off);
            }
            if (lane == 0) {
                float* dst = mlp_inj_out + static_cast<size_t>(tok) * 4;
                dst[0] = 2.0f / (1.0f + expf(-(v0 * mlp_inj_scales[0] * 0.25f)));
                dst[1] = 2.0f / (1.0f + expf(-(v1 * mlp_inj_scales[1] * 0.25f)));
                dst[2] = 2.0f / (1.0f + expf(-(v2 * mlp_inj_scales[2] * 0.25f)));
                dst[3] = 2.0f / (1.0f + expf(-(v3 * mlp_inj_scales[3] * 0.25f)));
            }
        }
    }
}

template <bool ADD_SHARED, bool NORMED_BF16 = false>
__global__ void __launch_bounds__(512) hc_combine_fused_4_fp8_kernel(
    const float* __restrict__ hyper_in,
    const float* __restrict__ normed,
    const float* __restrict__ block_out,
    const float* __restrict__ shared_down,
    const float* __restrict__ shared_gate,
    const uint8_t* __restrict__ inj_codes,
    const float* __restrict__ inj_scales,
    float* __restrict__ out,
    int t, int hidden
) {
    const int tok = blockIdx.x;
    if (tok >= t) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int hdim = 4 * hidden;
    const float4* n4 = reinterpret_cast<const float4*>(normed + static_cast<size_t>(tok) * hdim);
    const int k16 = hdim >> 4;

    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
    const uint4* b16_0 = reinterpret_cast<const uint4*>(inj_codes + static_cast<size_t>(0) * hdim);
    const uint4* b16_1 = reinterpret_cast<const uint4*>(inj_codes + static_cast<size_t>(1) * hdim);
    const uint4* b16_2 = reinterpret_cast<const uint4*>(inj_codes + static_cast<size_t>(2) * hdim);
    const uint4* b16_3 = reinterpret_cast<const uint4*>(inj_codes + static_cast<size_t>(3) * hdim);

    for (int i = tid; i < k16; i += 512) {
        float4 nv0, nv1, nv2, nv3;
        if constexpr (NORMED_BF16) {
            const uint4* nb = reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(normed) + static_cast<size_t>(tok) * hdim);
            uint4 b0 = nb[2 * i + 0];
            uint4 b1 = nb[2 * i + 1];
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b0.x));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b0.y));
            float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b0.z));
            float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b0.w));
            nv0 = make_float4(f0.x, f0.y, f1.x, f1.y);
            nv1 = make_float4(f2.x, f2.y, f3.x, f3.y);
            float2 f4 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b1.x));
            float2 f5 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b1.y));
            float2 f6 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b1.z));
            float2 f7 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b1.w));
            nv2 = make_float4(f4.x, f4.y, f5.x, f5.y);
            nv3 = make_float4(f6.x, f6.y, f7.x, f7.y);
        } else {
            nv0 = n4[4 * i + 0];
            nv1 = n4[4 * i + 1];
            nv2 = n4[4 * i + 2];
            nv3 = n4[4 * i + 3];
        }
        #define ACC_INJ(B, ACC) do { \
            uint4 bv = (B)[i]; \
            float4 w0 = unpack_e4m3x4_f32(bv.x); \
            float4 w1 = unpack_e4m3x4_f32(bv.y); \
            float4 w2 = unpack_e4m3x4_f32(bv.z); \
            float4 w3 = unpack_e4m3x4_f32(bv.w); \
            (ACC) = fmaf(nv0.x, w0.x, (ACC)); (ACC) = fmaf(nv0.y, w0.y, (ACC)); \
            (ACC) = fmaf(nv0.z, w0.z, (ACC)); (ACC) = fmaf(nv0.w, w0.w, (ACC)); \
            (ACC) = fmaf(nv1.x, w1.x, (ACC)); (ACC) = fmaf(nv1.y, w1.y, (ACC)); \
            (ACC) = fmaf(nv1.z, w1.z, (ACC)); (ACC) = fmaf(nv1.w, w1.w, (ACC)); \
            (ACC) = fmaf(nv2.x, w2.x, (ACC)); (ACC) = fmaf(nv2.y, w2.y, (ACC)); \
            (ACC) = fmaf(nv2.z, w2.z, (ACC)); (ACC) = fmaf(nv2.w, w2.w, (ACC)); \
            (ACC) = fmaf(nv3.x, w3.x, (ACC)); (ACC) = fmaf(nv3.y, w3.y, (ACC)); \
            (ACC) = fmaf(nv3.z, w3.z, (ACC)); (ACC) = fmaf(nv3.w, w3.w, (ACC)); \
        } while (0)
        ACC_INJ(b16_0, p0);
        ACC_INJ(b16_1, p1);
        ACC_INJ(b16_2, p2);
        ACC_INJ(b16_3, p3);
        #undef ACC_INJ
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        p0 += __shfl_down_sync(0xffffffffu, p0, off);
        p1 += __shfl_down_sync(0xffffffffu, p1, off);
        p2 += __shfl_down_sync(0xffffffffu, p2, off);
        p3 += __shfl_down_sync(0xffffffffu, p3, off);
    }

    __shared__ float smem[4][16];
    if (lane == 0) {
        smem[0][warp] = p0;
        smem[1][warp] = p1;
        smem[2][warp] = p2;
        smem[3][warp] = p3;
    }
    __syncthreads();

    __shared__ float s_inj[4];
    if (warp == 0 && lane < 16) {
        float v0 = smem[0][lane], v1 = smem[1][lane], v2 = smem[2][lane], v3 = smem[3][lane];
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            v0 += __shfl_down_sync(0x0000ffffu, v0, off);
            v1 += __shfl_down_sync(0x0000ffffu, v1, off);
            v2 += __shfl_down_sync(0x0000ffffu, v2, off);
            v3 += __shfl_down_sync(0x0000ffffu, v3, off);
        }
        if (lane == 0) {
            s_inj[0] = 2.0f / (1.0f + expf(-(v0 * inj_scales[0] * 0.25f)));
            s_inj[1] = 2.0f / (1.0f + expf(-(v1 * inj_scales[1] * 0.25f)));
            s_inj[2] = 2.0f / (1.0f + expf(-(v2 * inj_scales[2] * 0.25f)));
            s_inj[3] = 2.0f / (1.0f + expf(-(v3 * inj_scales[3] * 0.25f)));
        }
    }
    __syncthreads();

    const float i0 = s_inj[0], i1 = s_inj[1], i2 = s_inj[2], i3 = s_inj[3];
    const float sg = ADD_SHARED ? (1.0f / (1.0f + expf(-shared_gate[tok]))) : 0.0f;
    const size_t hbase = static_cast<size_t>(tok) * hdim;
    const size_t bbase = static_cast<size_t>(tok) * hidden;

    if ((hidden & 3) == 0) {
        const int n4 = hidden >> 2;
        const float4* bo4 = reinterpret_cast<const float4*>(block_out + bbase);
        const float4* sd4 = ADD_SHARED ? reinterpret_cast<const float4*>(shared_down + bbase) : nullptr;
        const float4* hi0 = reinterpret_cast<const float4*>(hyper_in + hbase + 0 * hidden);
        const float4* hi1 = reinterpret_cast<const float4*>(hyper_in + hbase + 1 * hidden);
        const float4* hi2 = reinterpret_cast<const float4*>(hyper_in + hbase + 2 * hidden);
        const float4* hi3 = reinterpret_cast<const float4*>(hyper_in + hbase + 3 * hidden);
        float4* o0 = reinterpret_cast<float4*>(out + hbase + 0 * hidden);
        float4* o1 = reinterpret_cast<float4*>(out + hbase + 1 * hidden);
        float4* o2 = reinterpret_cast<float4*>(out + hbase + 2 * hidden);
        float4* o3 = reinterpret_cast<float4*>(out + hbase + 3 * hidden);
        for (int h = tid; h < n4; h += 512) {
            float4 bo = bo4[h];
            if (ADD_SHARED) {
                float4 sd = sd4[h];
                bo.x = fmaf(sg, sd.x, bo.x);
                bo.y = fmaf(sg, sd.y, bo.y);
                bo.z = fmaf(sg, sd.z, bo.z);
                bo.w = fmaf(sg, sd.w, bo.w);
            }
            float4 x0 = hi0[h], x1 = hi1[h], x2 = hi2[h], x3 = hi3[h];
            o0[h] = make_float4(fmaf(i0, bo.x, x0.x), fmaf(i0, bo.y, x0.y), fmaf(i0, bo.z, x0.z), fmaf(i0, bo.w, x0.w));
            o1[h] = make_float4(fmaf(i1, bo.x, x1.x), fmaf(i1, bo.y, x1.y), fmaf(i1, bo.z, x1.z), fmaf(i1, bo.w, x1.w));
            o2[h] = make_float4(fmaf(i2, bo.x, x2.x), fmaf(i2, bo.y, x2.y), fmaf(i2, bo.z, x2.z), fmaf(i2, bo.w, x2.w));
            o3[h] = make_float4(fmaf(i3, bo.x, x3.x), fmaf(i3, bo.y, x3.y), fmaf(i3, bo.z, x3.z), fmaf(i3, bo.w, x3.w));
        }
    } else {
        for (int h = tid; h < hidden; h += 512) {
            float bo = block_out[bbase + h];
            if (ADD_SHARED) {
                bo += sg * shared_down[bbase + h];
            }
            out[hbase + 0 * hidden + h] = hyper_in[hbase + 0 * hidden + h] + i0 * bo;
            out[hbase + 1 * hidden + h] = hyper_in[hbase + 1 * hidden + h] + i1 * bo;
            out[hbase + 2 * hidden + h] = hyper_in[hbase + 2 * hidden + h] + i2 * bo;
            out[hbase + 3 * hidden + h] = hyper_in[hbase + 3 * hidden + h] + i3 * bo;
        }
    }
}

// ---- Fused Shared Expert Gate/Up/SiLU + SGate (INT8_ROW) ------------------

template <int M_ROWS, int WARPS = 4>
__global__ void __launch_bounds__(WARPS * 32) shared_expert_gate_up_silu_sgate_int8_row_multi_kernel(
    const float* __restrict__ x,
    const int8_t* __restrict__ gate_codes,
    const float* __restrict__ gate_scales,
    const int8_t* __restrict__ up_codes,
    const float* __restrict__ up_scales,
    const int8_t* __restrict__ sgate_codes,
    const float* __restrict__ sgate_scales,
    float* __restrict__ mid_out,
    float* __restrict__ sgate_out,
    int inter, int hidden
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int k16 = hidden >> 4;

    if (blockIdx.x < (inter + WARPS - 1) / WARPS) {
        const int col = blockIdx.x * WARPS + warp_id;
        if (col >= inter) return;
        const uint4* g16 = reinterpret_cast<const uint4*>(gate_codes + static_cast<size_t>(col) * hidden);
        const uint4* u16 = reinterpret_cast<const uint4*>(up_codes + static_cast<size_t>(col) * hidden);
        uint4 gv_first = (lane < k16) ? ld_global_cs_u4_v2(g16 + lane) : make_uint4(0, 0, 0, 0);
        uint4 uv_first = (lane < k16) ? ld_global_cs_u4_v2(u16 + lane) : make_uint4(0, 0, 0, 0);
        pdl_wait();

        float acc_g[M_ROWS];
        float acc_u[M_ROWS];
        #pragma unroll
        for (int r = 0; r < M_ROWS; ++r) { acc_g[r] = 0.0f; acc_u[r] = 0.0f; }

        #pragma unroll 2
        for (int i = lane; i < k16; i += 32) {
            uint4 gv = (i == lane) ? gv_first : ld_global_cs_u4_v2(g16 + i);
            float4 g0 = unpack_i8x4_f32(gv.x);
            float4 g1 = unpack_i8x4_f32(gv.y);
            float4 g2 = unpack_i8x4_f32(gv.z);
            float4 g3 = unpack_i8x4_f32(gv.w);

            uint4 uv = (i == lane) ? uv_first : ld_global_cs_u4_v2(u16 + i);
            float4 u0 = unpack_i8x4_f32(uv.x);
            float4 u1 = unpack_i8x4_f32(uv.y);
            float4 u2 = unpack_i8x4_f32(uv.z);
            float4 u3 = unpack_i8x4_f32(uv.w);

            #pragma unroll
            for (int r = 0; r < M_ROWS; ++r) {
                const float4* a4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(r) * hidden);
                float4 av0 = a4[4 * i + 0];
                float4 av1 = a4[4 * i + 1];
                float4 av2 = a4[4 * i + 2];
                float4 av3 = a4[4 * i + 3];

                acc_g[r] = fmaf(av0.x, g0.x, acc_g[r]); acc_g[r] = fmaf(av0.y, g0.y, acc_g[r]);
                acc_g[r] = fmaf(av0.z, g0.z, acc_g[r]); acc_g[r] = fmaf(av0.w, g0.w, acc_g[r]);
                acc_g[r] = fmaf(av1.x, g1.x, acc_g[r]); acc_g[r] = fmaf(av1.y, g1.y, acc_g[r]);
                acc_g[r] = fmaf(av1.z, g1.z, acc_g[r]); acc_g[r] = fmaf(av1.w, g1.w, acc_g[r]);
                acc_g[r] = fmaf(av2.x, g2.x, acc_g[r]); acc_g[r] = fmaf(av2.y, g2.y, acc_g[r]);
                acc_g[r] = fmaf(av2.z, g2.z, acc_g[r]); acc_g[r] = fmaf(av2.w, g2.w, acc_g[r]);
                acc_g[r] = fmaf(av3.x, g3.x, acc_g[r]); acc_g[r] = fmaf(av3.y, g3.y, acc_g[r]);
                acc_g[r] = fmaf(av3.z, g3.z, acc_g[r]); acc_g[r] = fmaf(av3.w, g3.w, acc_g[r]);

                acc_u[r] = fmaf(av0.x, u0.x, acc_u[r]); acc_u[r] = fmaf(av0.y, u0.y, acc_u[r]);
                acc_u[r] = fmaf(av0.z, u0.z, acc_u[r]); acc_u[r] = fmaf(av0.w, u0.w, acc_u[r]);
                acc_u[r] = fmaf(av1.x, u1.x, acc_u[r]); acc_u[r] = fmaf(av1.y, u1.y, acc_u[r]);
                acc_u[r] = fmaf(av1.z, u1.z, acc_u[r]); acc_u[r] = fmaf(av1.w, u1.w, acc_u[r]);
                acc_u[r] = fmaf(av2.x, u2.x, acc_u[r]); acc_u[r] = fmaf(av2.y, u2.y, acc_u[r]);
                acc_u[r] = fmaf(av2.z, u2.z, acc_u[r]); acc_u[r] = fmaf(av2.w, u2.w, acc_u[r]);
                acc_u[r] = fmaf(av3.x, u3.x, acc_u[r]); acc_u[r] = fmaf(av3.y, u3.y, acc_u[r]);
                acc_u[r] = fmaf(av3.z, u3.z, acc_u[r]); acc_u[r] = fmaf(av3.w, u3.w, acc_u[r]);
            }
        }
        const float g_sc = gate_scales[col];
        const float u_sc = up_scales[col];
        #pragma unroll
        for (int r = 0; r < M_ROWS; ++r) {
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                acc_g[r] += __shfl_down_sync(0xffffffffu, acc_g[r], offset);
                acc_u[r] += __shfl_down_sync(0xffffffffu, acc_u[r], offset);
            }
            if (lane == 0) {
                float gv = acc_g[r] * g_sc;
                float uv = acc_u[r] * u_sc;
                float sg = gv / (1.0f + expf(-gv));
                mid_out[static_cast<size_t>(r) * inter + col] = sg * uv;
            }
        }
    } else if (warp_id == 0) {
        const uint4* s16 = reinterpret_cast<const uint4*>(sgate_codes);
        uint4 sv_first = (lane < k16) ? s16[lane] : make_uint4(0, 0, 0, 0);
        pdl_wait();
        float acc[M_ROWS];
        #pragma unroll
        for (int r = 0; r < M_ROWS; ++r) acc[r] = 0.0f;

        #pragma unroll 4
        for (int i = lane; i < k16; i += 32) {
            uint4 sv = (i == lane) ? sv_first : s16[i];
            float4 s0 = unpack_i8x4_f32(sv.x);
            float4 s1 = unpack_i8x4_f32(sv.y);
            float4 s2 = unpack_i8x4_f32(sv.z);
            float4 s3 = unpack_i8x4_f32(sv.w);
            #pragma unroll
            for (int r = 0; r < M_ROWS; ++r) {
                const float4* a4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(r) * hidden);
                float4 av0 = a4[4 * i + 0];
                float4 av1 = a4[4 * i + 1];
                float4 av2 = a4[4 * i + 2];
                float4 av3 = a4[4 * i + 3];
                acc[r] = fmaf(av0.x, s0.x, acc[r]); acc[r] = fmaf(av0.y, s0.y, acc[r]);
                acc[r] = fmaf(av0.z, s0.z, acc[r]); acc[r] = fmaf(av0.w, s0.w, acc[r]);
                acc[r] = fmaf(av1.x, s1.x, acc[r]); acc[r] = fmaf(av1.y, s1.y, acc[r]);
                acc[r] = fmaf(av1.z, s1.z, acc[r]); acc[r] = fmaf(av1.w, s1.w, acc[r]);
                acc[r] = fmaf(av2.x, s2.x, acc[r]); acc[r] = fmaf(av2.y, s2.y, acc[r]);
                acc[r] = fmaf(av2.z, s2.z, acc[r]); acc[r] = fmaf(av2.w, s2.w, acc[r]);
                acc[r] = fmaf(av3.x, s3.x, acc[r]); acc[r] = fmaf(av3.y, s3.y, acc[r]);
                acc[r] = fmaf(av3.z, s3.z, acc[r]); acc[r] = fmaf(av3.w, s3.w, acc[r]);
            }
        }
        const float s_sc = sgate_scales[0];
        #pragma unroll
        for (int r = 0; r < M_ROWS; ++r) {
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                acc[r] += __shfl_down_sync(0xffffffffu, acc[r], offset);
            }
            if (lane == 0) {
                sgate_out[r] = acc[r] * s_sc;
            }
        }
    }
    pdl_trigger();
}


// ---- W7: Fused INT8_ROW lm_head + argmax_top5 (T=1..4) --------------------

struct LmHeadTop5Partial {
    float max_val;
    float sum_exp;
    uint32_t ids[5];
    float vals[5];
};

__device__ __forceinline__ void lm_insert_top5(
    uint32_t ids[5], float vals[5], uint32_t id, float v
) {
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

template <int M_ROWS>
__global__ void __launch_bounds__(256) linear_int8_row_lm_head_argmax_stage1_kernel(
    const float* __restrict__ a,
    const int8_t* __restrict__ codes,
    const float* __restrict__ scales,
    LmHeadTop5Partial* __restrict__ partials,
    int vocab_size,
    int k
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int bid = blockIdx.x;
    const int nblocks = gridDim.x;
    const int k16 = k >> 4;

    pdl_wait();

    float w_max[M_ROWS];
    float w_sum[M_ROWS];
    uint32_t w_ids[M_ROWS][5];
    float w_vals[M_ROWS][5];
    #pragma unroll
    for (int r = 0; r < M_ROWS; ++r) {
        w_max[r] = -INFINITY;
        w_sum[r] = 0.0f;
        #pragma unroll
        for (int j = 0; j < 5; ++j) {
            w_ids[r][j] = 0;
            w_vals[r][j] = -INFINITY;
        }
    }

    const int stride = nblocks * 8;
    for (int col = bid * 8 + warp_id; col < vocab_size; col += stride) {
        const uint4* b16 = reinterpret_cast<const uint4*>(codes + static_cast<size_t>(col) * k);
        float acc[M_ROWS];
        #pragma unroll
        for (int r = 0; r < M_ROWS; ++r) acc[r] = 0.0f;

        for (int i = lane; i < k16; i += 32) {
            uint4 bv = b16[i];
            float4 w0 = unpack_i8x4_f32(bv.x);
            float4 w1 = unpack_i8x4_f32(bv.y);
            float4 w2 = unpack_i8x4_f32(bv.z);
            float4 w3 = unpack_i8x4_f32(bv.w);

            #pragma unroll
            for (int r = 0; r < M_ROWS; ++r) {
                const float4* a4 = reinterpret_cast<const float4*>(a + static_cast<size_t>(r) * k);
                float4 av0 = a4[4 * i + 0];
                float4 av1 = a4[4 * i + 1];
                float4 av2 = a4[4 * i + 2];
                float4 av3 = a4[4 * i + 3];

                acc[r] = fmaf(av0.x, w0.x, acc[r]);
                acc[r] = fmaf(av0.y, w0.y, acc[r]);
                acc[r] = fmaf(av0.z, w0.z, acc[r]);
                acc[r] = fmaf(av0.w, w0.w, acc[r]);
                acc[r] = fmaf(av1.x, w1.x, acc[r]);
                acc[r] = fmaf(av1.y, w1.y, acc[r]);
                acc[r] = fmaf(av1.z, w1.z, acc[r]);
                acc[r] = fmaf(av1.w, w1.w, acc[r]);
                acc[r] = fmaf(av2.x, w2.x, acc[r]);
                acc[r] = fmaf(av2.y, w2.y, acc[r]);
                acc[r] = fmaf(av2.z, w2.z, acc[r]);
                acc[r] = fmaf(av2.w, w2.w, acc[r]);
                acc[r] = fmaf(av3.x, w3.x, acc[r]);
                acc[r] = fmaf(av3.y, w3.y, acc[r]);
                acc[r] = fmaf(av3.z, w3.z, acc[r]);
                acc[r] = fmaf(av3.w, w3.w, acc[r]);
            }
        }

        const float sc = scales[col];
        #pragma unroll
        for (int r = 0; r < M_ROWS; ++r) {
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                acc[r] += __shfl_down_sync(0xffffffffu, acc[r], offset);
            }
            if (lane == 0) {
                const float v = acc[r] * sc;
                if (v > w_max[r]) {
                    w_sum[r] = (w_max[r] == -INFINITY) ? 1.0f : (w_sum[r] * expf(w_max[r] - v) + 1.0f);
                    w_max[r] = v;
                } else {
                    w_sum[r] += expf(v - w_max[r]);
                }
                lm_insert_top5(w_ids[r], w_vals[r], static_cast<uint32_t>(col), v);
            }
        }
    }

    __shared__ float s_max[M_ROWS][8];
    __shared__ float s_sum[M_ROWS][8];
    __shared__ uint32_t s_ids[M_ROWS][8][5];
    __shared__ float s_vals[M_ROWS][8][5];

    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < M_ROWS; ++r) {
            s_max[r][warp_id] = w_max[r];
            s_sum[r][warp_id] = w_sum[r];
            #pragma unroll
            for (int j = 0; j < 5; ++j) {
                s_ids[r][warp_id][j] = w_ids[r][j];
                s_vals[r][warp_id][j] = w_vals[r][j];
            }
        }
    }
    __syncthreads();

    if (threadIdx.x < M_ROWS) {
        const int r = threadIdx.x;
        float bmax = -INFINITY;
        for (int w = 0; w < 8; ++w) bmax = fmaxf(bmax, s_max[r][w]);
        float bsum = 0.0f;
        uint32_t bids[5] = {0, 0, 0, 0, 0};
        float bvals[5] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
        for (int w = 0; w < 8; ++w) {
            if (s_max[r][w] > -INFINITY) {
                bsum += s_sum[r][w] * expf(s_max[r][w] - bmax);
            }
            for (int j = 0; j < 5; ++j) {
                if (s_vals[r][w][j] > -INFINITY) {
                    lm_insert_top5(bids, bvals, s_ids[r][w][j], s_vals[r][w][j]);
                }
            }
        }
        LmHeadTop5Partial& dst = partials[r * nblocks + bid];
        dst.max_val = bmax;
        dst.sum_exp = bsum;
        for (int j = 0; j < 5; ++j) {
            dst.ids[j] = bids[j];
            dst.vals[j] = bvals[j];
        }
    }
    pdl_trigger();
}


// ============================================================================
// BF16 Tensor-Core MMA (m16n8k16) INT8_ROW kernels for M=1..8 decode/verify.
// Every int8_t in [-128, 127] is exactly representable in BF16 (0 weight error).
// M=1..8 execute the exact same MMA tile, guaranteeing M=2..8 is bit-identical
// to M=1 (preserving exact DFlash speculative-decoding identity).
// ============================================================================

__device__ __forceinline__ uint4 ld_global_cs_u4_mma(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ void transpose_4x4_quad_mma(
    uint4 q, int lane_t,
    uint32_t& out0, uint32_t& out1, uint32_t& out2, uint32_t& out3
) {
    const uint32_t send1a = (lane_t & 1) ? q.x : q.y;
    const uint32_t send1b = (lane_t & 1) ? q.z : q.w;
    const uint32_t recv1a = __shfl_xor_sync(0xffffffffu, send1a, 1);
    const uint32_t recv1b = __shfl_xor_sync(0xffffffffu, send1b, 1);
    const uint32_t t0 = (lane_t & 1) ? recv1a : q.x;
    const uint32_t t1 = (lane_t & 1) ? q.y : recv1a;
    const uint32_t t2 = (lane_t & 1) ? recv1b : q.z;
    const uint32_t t3 = (lane_t & 1) ? q.w : recv1b;

    const uint32_t send2a = (lane_t & 2) ? t0 : t2;
    const uint32_t send2b = (lane_t & 2) ? t1 : t3;
    const uint32_t recv2a = __shfl_xor_sync(0xffffffffu, send2a, 2);
    const uint32_t recv2b = __shfl_xor_sync(0xffffffffu, send2b, 2);
    out0 = (lane_t & 2) ? recv2a : t0;
    out1 = (lane_t & 2) ? recv2b : t1;
    out2 = (lane_t & 2) ? t2 : recv2a;
    out3 = (lane_t & 2) ? t3 : recv2b;
}

__device__ __forceinline__ void unpack_i8x4_to_bf16x2_pair(
    uint32_t w4, uint32_t& lo, uint32_t& hi
) {
    const float f0 = static_cast<float>(static_cast<int8_t>(w4 & 0xffu));
    const float f1 = static_cast<float>(static_cast<int8_t>((w4 >> 8) & 0xffu));
    const float f2 = static_cast<float>(static_cast<int8_t>((w4 >> 16) & 0xffu));
    const float f3 = static_cast<float>(static_cast<int8_t>((w4 >> 24) & 0xffu));
    __nv_bfloat162 v0 = __floats2bfloat162_rn(f0, f1);
    __nv_bfloat162 v1 = __floats2bfloat162_rn(f2, f3);
    memcpy(&lo, &v0, 4);
    memcpy(&hi, &v1, 4);
}

__device__ __forceinline__ void mma_m16n8k16_bf16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// K_WARPS-way K-split BF16 MMA (m16n8k16) for INT8_ROW M=1..8.
// Each CTA computes 16 output cols x up to 8 token rows.
// BK_TILE = K_WARPS * 64 (256 for K_WARPS=4, 512 for K_WARPS=8).
// All K_WARPS warps cooperatively load s_a[0..m-1][BK_TILE] once per tile;
// warp w processes K-slice [w*64 .. w*64+63] (1 streaming uint4 load + 4 MMAs).
// Deterministic warp-0 reduction over w=0..K_WARPS-1 guarantees M=2..8 is bit-identical to M=1.
template <int K_WARPS>
__device__ __forceinline__ void int8_row_mma_bf16_kw_body(
    const float* __restrict__ a,
    const int8_t* __restrict__ row0_ptr,
    const int8_t* __restrict__ row1_ptr,
    int m, int k, int tid, int warp_id, int lane,
    float& out_d0, float& out_d1, float& out_d2, float& out_d3
) {
    constexpr int BK_TILE = K_WARPS * 64;
    constexpr int NTHREADS = K_WARPS * 32;
    const int group_id = lane >> 2;
    const int lane_t = lane & 3;

    __shared__ union {
        alignas(16) __nv_bfloat16 s_a[8][BK_TILE];
        float s_red[K_WARPS][32][4];
    } smem;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    for (int k_tile = 0; k_tile < k; k_tile += BK_TILE) {
        const int rem_k = k - k_tile;
        const int tile_len = (rem_k >= BK_TILE) ? BK_TILE : rem_k;

        // Cooperative load of s_a[0..m-1][0..tile_len-1]
        // Total float2 elements per row = tile_len / 2 (128 for BK=256, 256 for BK=512).
        // With NTHREADS (128 for K_WARPS=4, 256 for K_WARPS=8): literally 1 float2 per thread per row!
        for (int r = 0; r < m; ++r) {
            const int c = tid * 2;
            if (c < tile_len) {
                const float2 fv = *reinterpret_cast<const float2*>(a + static_cast<size_t>(r) * k + k_tile + c);
                *reinterpret_cast<__nv_bfloat162*>(&smem.s_a[r][c]) = __floats2bfloat162_rn(fv.x, fv.y);
            }
        }
        __syncthreads();

        const int ks = warp_id * 64;
        if (ks < tile_len) {
            const int kb = k_tile + ks;
            uint4 q0 = ld_global_cs_u4_mma(row0_ptr + kb + lane_t * 16);
            uint4 q1 = ld_global_cs_u4_mma(row1_ptr + kb + lane_t * 16);
            uint32_t w0_0, w0_1, w0_2, w0_3;
            uint32_t w1_0, w1_1, w1_2, w1_3;
            transpose_4x4_quad_mma(q0, lane_t, w0_0, w0_1, w0_2, w0_3);
            transpose_4x4_quad_mma(q1, lane_t, w1_0, w1_1, w1_2, w1_3);

            uint32_t a0, a1, a2, a3;
            uint2 ab;
            const bool active_row = (group_id < m);

            unpack_i8x4_to_bf16x2_pair(w0_0, a0, a2);
            unpack_i8x4_to_bf16x2_pair(w1_0, a1, a3);
            ab = active_row ? *reinterpret_cast<const uint2*>(&smem.s_a[group_id][ks + 0 + lane_t * 4]) : make_uint2(0u, 0u);
            mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0, a1, a2, a3, ab.x, ab.y);

            unpack_i8x4_to_bf16x2_pair(w0_1, a0, a2);
            unpack_i8x4_to_bf16x2_pair(w1_1, a1, a3);
            ab = active_row ? *reinterpret_cast<const uint2*>(&smem.s_a[group_id][ks + 16 + lane_t * 4]) : make_uint2(0u, 0u);
            mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0, a1, a2, a3, ab.x, ab.y);

            unpack_i8x4_to_bf16x2_pair(w0_2, a0, a2);
            unpack_i8x4_to_bf16x2_pair(w1_2, a1, a3);
            ab = active_row ? *reinterpret_cast<const uint2*>(&smem.s_a[group_id][ks + 32 + lane_t * 4]) : make_uint2(0u, 0u);
            mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0, a1, a2, a3, ab.x, ab.y);

            unpack_i8x4_to_bf16x2_pair(w0_3, a0, a2);
            unpack_i8x4_to_bf16x2_pair(w1_3, a1, a3);
            ab = active_row ? *reinterpret_cast<const uint2*>(&smem.s_a[group_id][ks + 48 + lane_t * 4]) : make_uint2(0u, 0u);
            mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0, a1, a2, a3, ab.x, ab.y);
        }
        __syncthreads();
    }

    // Reduce partial accumulators across K_WARPS into warp 0
    smem.s_red[warp_id][lane][0] = d0;
    smem.s_red[warp_id][lane][1] = d1;
    smem.s_red[warp_id][lane][2] = d2;
    smem.s_red[warp_id][lane][3] = d3;
    __syncthreads();

    if (warp_id == 0) {
        float s0 = smem.s_red[0][lane][0];
        float s1 = smem.s_red[0][lane][1];
        float s2 = smem.s_red[0][lane][2];
        float s3 = smem.s_red[0][lane][3];
        #pragma unroll
        for (int w = 1; w < K_WARPS; ++w) {
            s0 += smem.s_red[w][lane][0];
            s1 += smem.s_red[w][lane][1];
            s2 += smem.s_red[w][lane][2];
            s3 += smem.s_red[w][lane][3];
        }
        out_d0 = s0; out_d1 = s1; out_d2 = s2; out_d3 = s3;
    }
}

template <int K_WARPS>
__global__ void __launch_bounds__(K_WARPS * 32) linear_int8_row_mma_bf16_kw_kernel(
    const float* __restrict__ a,
    const int8_t* __restrict__ codes,
    const float* __restrict__ scales,
    float* __restrict__ c,
    int m, int n, int k
) {
    const int n_base = blockIdx.x * 16;
    if (n_base >= n) return;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int lane_t = lane & 3;

    pdl_wait();

    const int8_t* row0 = codes + static_cast<size_t>(n_base + group_id) * k;
    const int8_t* row1 = codes + static_cast<size_t>(n_base + group_id + 8) * k;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    int8_row_mma_bf16_kw_body<K_WARPS>(a, row0, row1, m, k, tid, warp_id, lane, d0, d1, d2, d3);

    if (warp_id == 0) {
        const float sc0 = scales[n_base + group_id];
        const float sc1 = scales[n_base + group_id + 8];
        const int r0 = lane_t * 2;
        const int r1 = r0 + 1;
        if (r0 < m) {
            c[static_cast<size_t>(r0) * n + n_base + group_id]     = d0 * sc0;
            c[static_cast<size_t>(r0) * n + n_base + group_id + 8] = d2 * sc1;
        }
        if (r1 < m) {
            c[static_cast<size_t>(r1) * n + n_base + group_id]     = d1 * sc0;
            c[static_cast<size_t>(r1) * n + n_base + group_id + 8] = d3 * sc1;
        }
    }
    pdl_trigger();
}

template <int K_WARPS>
__global__ void __launch_bounds__(K_WARPS * 32) linear_int8_row_fused4_mma_bf16_kw_kernel(
    const float* __restrict__ a,
    const int8_t* __restrict__ codes0, const float* __restrict__ scales0, float* __restrict__ c0, int n0,
    const int8_t* __restrict__ codes1, const float* __restrict__ scales1, float* __restrict__ c1, int n1,
    const int8_t* __restrict__ codes2, const float* __restrict__ scales2, float* __restrict__ c2, int n2,
    const int8_t* __restrict__ codes3, const float* __restrict__ scales3, float* __restrict__ c3, int n3,
    int m, int k
) {
    const int g_base = blockIdx.x * 16;
    const int8_t* codes;
    const float* scales;
    float* c_out;
    int n_base;
    int n_out;
    if (g_base < n0) {
        codes = codes0; scales = scales0; c_out = c0; n_base = g_base; n_out = n0;
    } else if (g_base < n0 + n1) {
        codes = codes1; scales = scales1; c_out = c1; n_base = g_base - n0; n_out = n1;
    } else if (g_base < n0 + n1 + n2) {
        codes = codes2; scales = scales2; c_out = c2; n_base = g_base - n0 - n1; n_out = n2;
    } else if (g_base < n0 + n1 + n2 + n3) {
        codes = codes3; scales = scales3; c_out = c3; n_base = g_base - n0 - n1 - n2; n_out = n3;
    } else {
        return;
    }

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int lane_t = lane & 3;

    pdl_wait();

    const int8_t* row0 = codes + static_cast<size_t>(n_base + group_id) * k;
    const int8_t* row1 = codes + static_cast<size_t>(n_base + group_id + 8) * k;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    int8_row_mma_bf16_kw_body<K_WARPS>(a, row0, row1, m, k, tid, warp_id, lane, d0, d1, d2, d3);

    if (warp_id == 0) {
        const float sc0 = scales[n_base + group_id];
        const float sc1 = scales[n_base + group_id + 8];
        const int r0 = lane_t * 2;
        const int r1 = r0 + 1;
        if (r0 < m) {
            c_out[static_cast<size_t>(r0) * n_out + n_base + group_id]     = d0 * sc0;
            c_out[static_cast<size_t>(r0) * n_out + n_base + group_id + 8] = d2 * sc1;
        }
        if (r1 < m) {
            c_out[static_cast<size_t>(r1) * n_out + n_base + group_id]     = d1 * sc0;
            c_out[static_cast<size_t>(r1) * n_out + n_base + group_id + 8] = d3 * sc1;
        }
    }
    pdl_trigger();
}


// Static zero-stack top-5 insert (compare-swap network, 0B local stack!)
__device__ __forceinline__ void lm_insert_top5_reg(
    uint32_t& id0, uint32_t& id1, uint32_t& id2, uint32_t& id3, uint32_t& id4,
    float& v0, float& v1, float& v2, float& v3, float& v4,
    uint32_t id, float val
) {
    if (val > v4 || (val == v4 && id < id4)) {
        v4 = val; id4 = id;
        if (v4 > v3 || (v4 == v3 && id4 < id3)) { float tv = v3; v3 = v4; v4 = tv; uint32_t ti = id3; id3 = id4; id4 = ti; }
        if (v3 > v2 || (v3 == v2 && id3 < id2)) { float tv = v2; v2 = v3; v3 = tv; uint32_t ti = id2; id2 = id3; id3 = ti; }
        if (v2 > v1 || (v2 == v1 && id2 < id1)) { float tv = v1; v1 = v2; v2 = tv; uint32_t ti = id1; id1 = id2; id2 = ti; }
        if (v1 > v0 || (v1 == v0 && id1 < id0)) { float tv = v0; v0 = v1; v1 = tv; uint32_t ti = id0; id0 = id1; id1 = ti; }
    }
}

// LM head stage 1 using BF16 MMA (M=1..8, K == 2048 or any K <= 2048 && K % 64 == 0, vocab_size % 16 == 0).
// 4 warps/CTA (128 threads), 32 KB SMEM s_a[8][2048] loaded ONCE per CTA!
// Each thread holds 2 token rows (r0 = lane_t*2, r1 = lane_t*2+1) and 2 vocab cols per step!
__global__ void __launch_bounds__(128, 2) linear_int8_row_lm_head_argmax_mma_bf16_stage1_kernel(
    const float* __restrict__ a,
    const int8_t* __restrict__ codes,
    const float* __restrict__ scales,
    LmHeadTop5Partial* __restrict__ partials,
    int m, int vocab_size, int k
) {
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;   // 0..3
    const int lane = tid & 31;
    const int group_id = lane >> 2; // 0..7
    const int lane_t = lane & 3;    // 0..3
    const int bid = blockIdx.x;
    const int nblocks = gridDim.x;

    __shared__ alignas(16) __nv_bfloat16 s_a[8][2048];
    __shared__ LmHeadTop5Partial s_part[4][8]; // [warp][row]

    pdl_wait();

    // Load all [m, k] activations into s_a[8][k] ONCE per CTA!
    for (int r = 0; r < 8; ++r) {
        if (r < m) {
            const float* row_p = a + static_cast<size_t>(r) * k;
            for (int c = tid * 4; c < k; c += 128 * 4) {
                const float4 v = *reinterpret_cast<const float4*>(row_p + c);
                __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(&s_a[r][c]);
                dst2[0] = __floats2bfloat162_rn(v.x, v.y);
                dst2[1] = __floats2bfloat162_rn(v.z, v.w);
            }
        } else {
            for (int c = tid * 8; c < k; c += 128 * 8) {
                *reinterpret_cast<uint4*>(&s_a[r][c]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }
    __syncthreads();

    // Each thread tracks top-5 + online softmax stats for its 2 assigned tokens: r0 = lane_t*2, r1 = lane_t*2+1
    float mx0 = -INFINITY, sm0 = 0.0f;
    uint32_t i00 = 0, i01 = 0, i02 = 0, i03 = 0, i04 = 0;
    float    v00 = -INFINITY, v01 = -INFINITY, v02 = -INFINITY, v03 = -INFINITY, v04 = -INFINITY;

    float mx1 = -INFINITY, sm1 = 0.0f;
    uint32_t i10 = 0, i11 = 0, i12 = 0, i13 = 0, i14 = 0;
    float    v10 = -INFINITY, v11 = -INFINITY, v12 = -INFINITY, v13 = -INFINITY, v14 = -INFINITY;

    const int r0 = lane_t * 2;
    const int r1 = r0 + 1;
    const int stride = nblocks * 64;

    for (int n_base = bid * 64 + warp_id * 16; n_base < vocab_size; n_base += stride) {
        const int col0 = n_base + group_id;
        const int col1 = col0 + 8;
        const int8_t* row0_ptr = codes + static_cast<size_t>(col0) * k;
        const int8_t* row1_ptr = codes + static_cast<size_t>(col1) * k;

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll 4
        for (int kb = 0; kb < k; kb += 64) {
            uint4 q0 = ld_global_cs_u4_mma(row0_ptr + kb + lane_t * 16);
            uint4 q1 = ld_global_cs_u4_mma(row1_ptr + kb + lane_t * 16);
            uint32_t w0_0, w0_1, w0_2, w0_3;
            uint32_t w1_0, w1_1, w1_2, w1_3;
            transpose_4x4_quad_mma(q0, lane_t, w0_0, w0_1, w0_2, w0_3);
            transpose_4x4_quad_mma(q1, lane_t, w1_0, w1_1, w1_2, w1_3);

            uint32_t a0, a1, a2, a3;
            uint2 ab;

            unpack_i8x4_to_bf16x2_pair(w0_0, a0, a2);
            unpack_i8x4_to_bf16x2_pair(w1_0, a1, a3);
            ab = *reinterpret_cast<const uint2*>(&s_a[group_id][kb + 0 + lane_t * 4]);
            mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0, a1, a2, a3, ab.x, ab.y);

            unpack_i8x4_to_bf16x2_pair(w0_1, a0, a2);
            unpack_i8x4_to_bf16x2_pair(w1_1, a1, a3);
            ab = *reinterpret_cast<const uint2*>(&s_a[group_id][kb + 16 + lane_t * 4]);
            mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0, a1, a2, a3, ab.x, ab.y);

            unpack_i8x4_to_bf16x2_pair(w0_2, a0, a2);
            unpack_i8x4_to_bf16x2_pair(w1_2, a1, a3);
            ab = *reinterpret_cast<const uint2*>(&s_a[group_id][kb + 32 + lane_t * 4]);
            mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0, a1, a2, a3, ab.x, ab.y);

            unpack_i8x4_to_bf16x2_pair(w0_3, a0, a2);
            unpack_i8x4_to_bf16x2_pair(w1_3, a1, a3);
            ab = *reinterpret_cast<const uint2*>(&s_a[group_id][kb + 48 + lane_t * 4]);
            mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0, a1, a2, a3, ab.x, ab.y);
        }

        const float sc0 = scales[col0];
        const float sc1 = scales[col1];
        if (r0 < m) {
            const float x0 = d0 * sc0;
            const float x2 = d2 * sc1;
            if (x0 > mx0) { sm0 = (mx0 == -INFINITY) ? 1.0f : (sm0 * expf(mx0 - x0) + 1.0f); mx0 = x0; }
            else { sm0 += expf(x0 - mx0); }
            lm_insert_top5_reg(i00, i01, i02, i03, i04, v00, v01, v02, v03, v04, static_cast<uint32_t>(col0), x0);

            if (x2 > mx0) { sm0 = sm0 * expf(mx0 - x2) + 1.0f; mx0 = x2; }
            else { sm0 += expf(x2 - mx0); }
            lm_insert_top5_reg(i00, i01, i02, i03, i04, v00, v01, v02, v03, v04, static_cast<uint32_t>(col1), x2);
        }
        if (r1 < m) {
            const float x1 = d1 * sc0;
            const float x3 = d3 * sc1;
            if (x1 > mx1) { sm1 = (mx1 == -INFINITY) ? 1.0f : (sm1 * expf(mx1 - x1) + 1.0f); mx1 = x1; }
            else { sm1 += expf(x1 - mx1); }
            lm_insert_top5_reg(i10, i11, i12, i13, i14, v10, v11, v12, v13, v14, static_cast<uint32_t>(col0), x1);

            if (x3 > mx1) { sm1 = sm1 * expf(mx1 - x3) + 1.0f; mx1 = x3; }
            else { sm1 += expf(x3 - mx1); }
            lm_insert_top5_reg(i10, i11, i12, i13, i14, v10, v11, v12, v13, v14, static_cast<uint32_t>(col1), x3);
        }
    }

    // Reduce across group_id = 0..7 within each warp (stride 4 in lane) for r0 and r1
    auto warp_reduce_token = [&](
        int tok, float mx, float sm,
        uint32_t id0, uint32_t id1, uint32_t id2, uint32_t id3, uint32_t id4,
        float vl0, float vl1, float vl2, float vl3, float vl4
    ) {
        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            const float omx = __shfl_down_sync(0xffffffffu, mx, off);
            const float osm = __shfl_down_sync(0xffffffffu, sm, off);
            if (omx > mx) {
                sm = (mx == -INFINITY) ? osm : (sm * expf(mx - omx) + osm);
                mx = omx;
            } else if (omx > -INFINITY) {
                sm += osm * expf(omx - mx);
            }
            const uint32_t oid0 = __shfl_down_sync(0xffffffffu, id0, off);
            const float    ovl0 = __shfl_down_sync(0xffffffffu, vl0, off);
            const uint32_t oid1 = __shfl_down_sync(0xffffffffu, id1, off);
            const float    ovl1 = __shfl_down_sync(0xffffffffu, vl1, off);
            const uint32_t oid2 = __shfl_down_sync(0xffffffffu, id2, off);
            const float    ovl2 = __shfl_down_sync(0xffffffffu, vl2, off);
            const uint32_t oid3 = __shfl_down_sync(0xffffffffu, id3, off);
            const float    ovl3 = __shfl_down_sync(0xffffffffu, vl3, off);
            const uint32_t oid4 = __shfl_down_sync(0xffffffffu, id4, off);
            const float    ovl4 = __shfl_down_sync(0xffffffffu, vl4, off);
            if (ovl0 > -INFINITY) lm_insert_top5_reg(id0, id1, id2, id3, id4, vl0, vl1, vl2, vl3, vl4, oid0, ovl0);
            if (ovl1 > -INFINITY) lm_insert_top5_reg(id0, id1, id2, id3, id4, vl0, vl1, vl2, vl3, vl4, oid1, ovl1);
            if (ovl2 > -INFINITY) lm_insert_top5_reg(id0, id1, id2, id3, id4, vl0, vl1, vl2, vl3, vl4, oid2, ovl2);
            if (ovl3 > -INFINITY) lm_insert_top5_reg(id0, id1, id2, id3, id4, vl0, vl1, vl2, vl3, vl4, oid3, ovl3);
            if (ovl4 > -INFINITY) lm_insert_top5_reg(id0, id1, id2, id3, id4, vl0, vl1, vl2, vl3, vl4, oid4, ovl4);
        }
        if (group_id == 0 && tok < m) {
            LmHeadTop5Partial p;
            p.max_val = mx;
            p.sum_exp = sm;
            p.ids[0] = id0; p.ids[1] = id1; p.ids[2] = id2; p.ids[3] = id3; p.ids[4] = id4;
            p.vals[0] = vl0; p.vals[1] = vl1; p.vals[2] = vl2; p.vals[3] = vl3; p.vals[4] = vl4;
            s_part[warp_id][tok] = p;
        }
    };

    warp_reduce_token(r0, mx0, sm0, i00, i01, i02, i03, i04, v00, v01, v02, v03, v04);
    warp_reduce_token(r1, mx1, sm1, i10, i11, i12, i13, i14, v10, v11, v12, v13, v14);
    __syncthreads();

    // Merge 4 warps per token row (threads 0..m-1)
    if (tid < m) {
        LmHeadTop5Partial acc = s_part[0][tid];
        for (int w = 1; w < 4; ++w) {
            const LmHeadTop5Partial& o = s_part[w][tid];
            if (o.max_val > acc.max_val) {
                acc.sum_exp = (acc.max_val == -INFINITY) ? o.sum_exp : (acc.sum_exp * expf(acc.max_val - o.max_val) + o.sum_exp);
                acc.max_val = o.max_val;
            } else if (o.max_val > -INFINITY) {
                acc.sum_exp += o.sum_exp * expf(o.max_val - acc.max_val);
            }
            for (int j = 0; j < 5; ++j) {
                if (o.vals[j] > -INFINITY) {
                    lm_insert_top5_reg(
                        acc.ids[0], acc.ids[1], acc.ids[2], acc.ids[3], acc.ids[4],
                        acc.vals[0], acc.vals[1], acc.vals[2], acc.vals[3], acc.vals[4],
                        o.ids[j], o.vals[j]
                    );
                }
            }
        }
        partials[static_cast<size_t>(tid) * nblocks + bid] = acc;
    }
    pdl_trigger();
}

static bool use_exact_dense_verify() {
    static int cached = -1;
    if (cached < 0) {
        const char* env = getenv("PHONON_EXACT_DENSE");
        cached = (env && env[0] == '1') ? 1 : 0;
    }
    return cached == 1;
}


__global__ void linear_int8_row_lm_head_argmax_stage2_kernel(
    const LmHeadTop5Partial* __restrict__ partials,
    int nblocks,
    uint32_t* __restrict__ out_ids,
    float* __restrict__ out_lps
) {
    if (threadIdx.x != 0) return;
    pdl_wait();
    const int r = blockIdx.x;
    const LmHeadTop5Partial* row_p = partials + r * nblocks;
    float gmax = -INFINITY;
    for (int b = 0; b < nblocks; ++b) {
        gmax = fmaxf(gmax, row_p[b].max_val);
    }
    float gsum = 0.0f;
    uint32_t gids[5] = {0, 0, 0, 0, 0};
    float gvals[5] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
    for (int b = 0; b < nblocks; ++b) {
        if (row_p[b].max_val > -INFINITY) {
            gsum += row_p[b].sum_exp * expf(row_p[b].max_val - gmax);
        }
        for (int j = 0; j < 5; ++j) {
            if (row_p[b].vals[j] > -INFINITY) {
                lm_insert_top5(gids, gvals, row_p[b].ids[j], row_p[b].vals[j]);
            }
        }
    }
    const float log_z = gmax + logf(gsum);
    for (int j = 0; j < 5; ++j) {
        out_ids[r * 5 + j] = gids[j];
        out_lps[r * 5 + j] = gvals[j] - log_z;
    }
    pdl_trigger();
}

} // namespace

// ---- extern "C" API -------------------------------------------------------

extern "C" int phonon_linear_int8_row_dev_async(
    const float* a_dev,
    const void* weight_blob_dev,
    size_t scales_byte_offset,
    float* c_dev,
    int m, int n, int k,
    void* stream
) {
    if (!a_dev || !weight_blob_dev || !c_dev || m <= 0 || n <= 0 || k <= 0) return 1;
    const int8_t* codes = static_cast<const int8_t*>(weight_blob_dev);
    const float* scales = reinterpret_cast<const float*>(
        static_cast<const uint8_t*>(weight_blob_dev) + scales_byte_offset
    );
    return launch_linear_int8_row_async_impl(
        a_dev, codes, scales, c_dev, m, n, k, static_cast<cudaStream_t>(stream)
    );
}

extern "C" int phonon_linear_fp8_row_dev_async(
    const float* a_dev,
    const void* weight_blob_dev,
    size_t scales_byte_offset,
    float* c_dev,
    int m, int n, int k,
    void* stream
) {
    if (!a_dev || !weight_blob_dev || !c_dev || m <= 0 || n <= 0 || k <= 0) return 1;
    const uint8_t* codes = static_cast<const uint8_t*>(weight_blob_dev);
    const float* scales = reinterpret_cast<const float*>(
        codes + scales_byte_offset
    );
    return launch_linear_fp8_row_async_impl(
        a_dev, codes, scales, c_dev, m, n, k, static_cast<cudaStream_t>(stream)
    );
}

extern "C" int phonon_hc_mix_fp8_row_dev(
    const float* hyper_in_dev,
    const void* hc_norm_bf16_dev,
    const void* mix_down_blob_dev,
    size_t mix_down_scales_off,
    const void* mix_up_blob_dev,
    size_t mix_up_scales_off,
    float* normed_dev,
    float* gate_down_dev,
    float* gate_up_dev,
    float* mixed_out_dev,
    int t, int hc_count, int hidden, int lowrank, float eps,
    void* stream
) {
    if (!hyper_in_dev || !hc_norm_bf16_dev || !mix_down_blob_dev || !mix_up_blob_dev ||
        !normed_dev || !gate_down_dev || !gate_up_dev || !mixed_out_dev ||
        t <= 0 || hc_count <= 0 || hidden <= 0 || lowrank <= 0) {
        return 1;
    }
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    const int hdim = hc_count * hidden;
    const float inv_hc = 1.0f / static_cast<float>(hc_count);
    const uint8_t* md_codes = static_cast<const uint8_t*>(mix_down_blob_dev);
    const float* md_scales = reinterpret_cast<const float*>(md_codes + mix_down_scales_off);
    const uint8_t* mu_codes = static_cast<const uint8_t*>(mix_up_blob_dev);
    const float* mu_scales = reinterpret_cast<const float*>(mu_codes + mix_up_scales_off);

    CublasV2State& cb = get_cublas_v2_state();
    cb.last_normed_is_bf16 = false;
    if (t > 16 && cb.fp8_hc_enabled && cb.w8a8_enabled && cb.lt_handle &&
        hc_count == 4 && (hidden & 3) == 0 && (hdim & 15) == 0 && (lowrank & 15) == 0 && lowrank >= 16) {
        const int m_pad = (t + 15) & ~15;
        const LtPlanEntry* plan_down = get_or_create_lt_plan(cb, LT_FP8_F32, m_pad, lowrank, hdim);
        const LtPlanEntry* plan_up = plan_down ? get_or_create_lt_plan(cb, LT_FP8_BF16, m_pad, hdim, lowrank) : nullptr;
        if (plan_down && plan_up &&
            ensure_scratch_typed(&cb.a_fp8, &cb.a_fp8_cap, static_cast<size_t>(m_pad) * hdim, 2048ULL * 8192ULL) == 0 &&
            ensure_scratch_typed(&cb.a_fp8_scales, &cb.a_fp8_scales_cap, static_cast<size_t>(m_pad), 4096ULL) == 0 &&
            ensure_scratch_typed(&cb.c_i32, &cb.c_i32_cap, static_cast<size_t>(m_pad) * lowrank, 2048ULL * 8192ULL) == 0 &&
            ensure_scratch_typed(&cb.gd_fp8, &cb.gd_fp8_cap, static_cast<size_t>(m_pad) * lowrank, 2048ULL * 256ULL) == 0 &&
            ensure_scratch_typed(&cb.gd_scales, &cb.gd_scales_cap, static_cast<size_t>(m_pad), 4096ULL) == 0) {
            const bool use_bf16_normed = cb.hc_normed_bf16_enabled;
            cb.last_normed_is_bf16 = use_bf16_normed;
            if (use_bf16_normed) {
                grouped_gemma_rmsnorm_bf16w_fp8_dual_v2_kernel<true><<<m_pad, 256, 0, st>>>(
                    hyper_in_dev, static_cast<const __nv_bfloat16*>(hc_norm_bf16_dev),
                    normed_dev, cb.a_fp8, cb.a_fp8_scales, t, m_pad, hc_count, hidden, eps
                );
            } else {
                grouped_gemma_rmsnorm_bf16w_fp8_dual_v2_kernel<false><<<m_pad, 256, 0, st>>>(
                    hyper_in_dev, static_cast<const __nv_bfloat16*>(hc_norm_bf16_dev),
                    normed_dev, cb.a_fp8, cb.a_fp8_scales, t, m_pad, hc_count, hidden, eps
                );
            }
            float* raw_down = reinterpret_cast<float*>(cb.c_i32);
            const float alpha = 1.0f, beta = 0.0f;
            cublasStatus_t stat = cublasLtMatmul(
                cb.lt_handle, plan_down->op_desc, &alpha,
                md_codes, plan_down->a_desc, cb.a_fp8, plan_down->b_desc,
                &beta, raw_down, plan_down->c_desc, raw_down, plan_down->c_desc,
                &plan_down->algo, cb.lt_ws, cb.lt_ws_bytes, st
            );
            if (stat != CUBLAS_STATUS_SUCCESS) return 1000 + static_cast<int>(stat);
            __nv_bfloat16* gate_up_bf16 = reinterpret_cast<__nv_bfloat16*>(gate_up_dev);
            const int mean_threads = t * (hidden >> 2);
            hc_scale_silu_quant_fp8_row_kernel<<<m_pad, 256, 0, st>>>(
                raw_down, cb.a_fp8_scales, md_scales, cb.gd_fp8, cb.gd_scales, t, m_pad, lowrank, inv_hc
            );
            stat = cublasLtMatmul(
                cb.lt_handle, plan_up->op_desc, &alpha,
                mu_codes, plan_up->a_desc, cb.gd_fp8, plan_up->b_desc,
                &beta, gate_up_bf16, plan_up->c_desc, gate_up_bf16, plan_up->c_desc,
                &plan_up->algo, cb.lt_ws, cb.lt_ws_bytes, st
            );
            if (stat != CUBLAS_STATUS_SUCCESS) return 1000 + static_cast<int>(stat);
            if (use_bf16_normed) {
                hc_mix_mean_sigmoid_scaled_bf16_v2_kernel<true><<<(mean_threads + 255) / 256, 256, 0, st>>>(
                    gate_up_bf16, cb.gd_scales, mu_scales, normed_dev, mixed_out_dev, t, hc_count, hidden
                );
            } else {
                hc_mix_mean_sigmoid_scaled_bf16_v2_kernel<false><<<(mean_threads + 255) / 256, 256, 0, st>>>(
                    gate_up_bf16, cb.gd_scales, mu_scales, normed_dev, mixed_out_dev, t, hc_count, hidden
                );
            }
            return static_cast<int>(cudaGetLastError());
        }
    }
    if (t > 16 && lowrank >= 8 && hdim >= 64 && cb.handle) {
        // Fused prefill path: dual rmsnorm writes both normed_f32 and cb.a_bf16,
        // gate_up is written directly as BF16, and sigmoid is fused into hc_mix_mean.
        const size_t need_a1 = static_cast<size_t>(t) * static_cast<size_t>(hdim);
        const size_t need_b = static_cast<size_t>(lowrank) * static_cast<size_t>(hdim);
        int rc = ensure_scratch_bf16(&cb.a_bf16, &cb.a_bf16_cap, need_a1, 512ULL * 8192ULL);
        if (rc != 0) return rc;
        rc = ensure_scratch_bf16(&cb.b_bf16, &cb.b_bf16_cap, need_b, 8192ULL * 2048ULL);
        if (rc != 0) return rc;

        grouped_gemma_rmsnorm_bf16w_dual_v2_kernel<<<t * hc_count, 256, 0, st>>>(
            hyper_in_dev,
            static_cast<const __nv_bfloat16*>(hc_norm_bf16_dev),
            normed_dev,
            cb.a_bf16,
            t, hc_count, hidden, eps
        );
        if ((hdim & 15) == 0) {
            dequant_fp8_row_to_bf16_kernel<<<static_cast<int>(((need_b >> 4) + 255) / 256), 256, 0, st>>>(
                md_codes, md_scales, cb.b_bf16, lowrank, hdim
            );
        } else {
            dequant_fp8_row_to_bf16_kernel<<<static_cast<int>((need_b + 255) / 256), 256, 0, st>>>(
                md_codes, md_scales, cb.b_bf16, lowrank, hdim
            );
        }
        cublasStatus_t stat = cublasSetStream(cb.handle, st);
        if (stat != CUBLAS_STATUS_SUCCESS) return 1000 + static_cast<int>(stat);
        const float alpha = 1.0f, beta = 0.0f;
        stat = cublasGemmEx(
            cb.handle, CUBLAS_OP_T, CUBLAS_OP_N,
            lowrank, t, hdim, &alpha,
            cb.b_bf16, CUDA_R_16BF, hdim,
            cb.a_bf16, CUDA_R_16BF, hdim,
            &beta, gate_down_dev, CUDA_R_32F, lowrank,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );
        if (stat != CUBLAS_STATUS_SUCCESS) return 1000 + static_cast<int>(stat);

        const int n_down = t * lowrank;
        scale_act_inplace_v2_kernel<<<(n_down + 255) / 256, 256, 0, st>>>(gate_down_dev, n_down, inv_hc, 1);
        f32_to_bf16_v2_kernel<<<(n_down + 255) / 256, 256, 0, st>>>(gate_down_dev, cb.a_bf16, static_cast<size_t>(n_down));
        if ((lowrank & 15) == 0) {
            dequant_fp8_row_to_bf16_kernel<<<static_cast<int>(((need_b >> 4) + 255) / 256), 256, 0, st>>>(
                mu_codes, mu_scales, cb.b_bf16, hdim, lowrank
            );
        } else {
            dequant_fp8_row_to_bf16_kernel<<<static_cast<int>((need_b + 255) / 256), 256, 0, st>>>(
                mu_codes, mu_scales, cb.b_bf16, hdim, lowrank
            );
        }
        __nv_bfloat16* gate_up_bf16 = reinterpret_cast<__nv_bfloat16*>(gate_up_dev);
        stat = cublasGemmEx(
            cb.handle, CUBLAS_OP_T, CUBLAS_OP_N,
            hdim, t, lowrank, &alpha,
            cb.b_bf16, CUDA_R_16BF, lowrank,
            cb.a_bf16, CUDA_R_16BF, lowrank,
            &beta, gate_up_bf16, CUDA_R_16BF, hdim,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );
        if (stat != CUBLAS_STATUS_SUCCESS) return 1000 + static_cast<int>(stat);

        const int mean_threads = (hc_count == 4 && (hidden & 3) == 0) ? (t * (hidden >> 2)) : (t * hidden);
        hc_mix_mean_sigmoid_bf16_v2_kernel<<<(mean_threads + 255) / 256, 256, 0, st>>>(
            gate_up_bf16, normed_dev, mixed_out_dev, t, hc_count, hidden
        );
        return static_cast<int>(cudaGetLastError());
    }

    grouped_gemma_rmsnorm_bf16w_v2_kernel<<<t * hc_count, 256, 0, st>>>(
        hyper_in_dev,
        static_cast<const __nv_bfloat16*>(hc_norm_bf16_dev),
        normed_dev,
        t, hc_count, hidden, eps
    );

    if (t >= 16 && lowrank >= 8 && hdim >= 64) {
        int rc = launch_linear_fp8_row_async_impl(
            normed_dev, md_codes, md_scales, gate_down_dev, t, lowrank, hdim, st
        );
        if (rc != 0) return rc;
        const int n_down = t * lowrank;
        scale_act_inplace_v2_kernel<<<(n_down + 255) / 256, 256, 0, st>>>(gate_down_dev, n_down, inv_hc, 1);

        rc = launch_linear_fp8_row_async_impl(
            gate_down_dev, mu_codes, mu_scales, gate_up_dev, t, hdim, lowrank, st
        );
        if (rc != 0) return rc;
        const int n_up = t * hdim;
        scale_act_inplace_v2_kernel<<<(n_up + 255) / 256, 256, 0, st>>>(gate_up_dev, n_up, 1.0f, 2);

        const int mean_total = t * hidden;
        hc_mix_mean_v2_kernel<<<(mean_total + 255) / 256, 256, 0, st>>>(
            gate_up_dev, normed_dev, mixed_out_dev, t, hc_count, hidden
        );
    } else if ((hdim & 15) == 0 && hdim >= 256 && hc_count == 4 && (lowrank & 7) == 0 && lowrank <= 1024) {
        // Process T in chunks of up to 4 tokens with high-occupancy PDL-chained kernels.
        int off = 0;
        while (off < t) {
            int tn = t - off;
            if (tn > 4) tn = 4;
            const float* n_ptr = normed_dev + static_cast<size_t>(off) * hdim;
            float* gd_ptr = gate_down_dev + static_cast<size_t>(off) * lowrank;
            float* mx_ptr = mixed_out_dev + static_cast<size_t>(off) * hidden;
            dim3 g_down(lowrank, 1);
            dim3 g_up((hidden + 3) / 4, 1);
            switch (tn) {
                case 1:
                    launch_pdl(hc_mix_down_fp8_multi_kernel<1>, g_down, dim3(128), 0, st,
                               n_ptr, md_codes, md_scales, gd_ptr, lowrank, hdim, inv_hc);
                    if (lowrank <= 256 && (lowrank & 15) == 0) {
                        dim3 g_up8((hidden + 7) / 8);
                        launch_pdl(hc_mix_up_mean_4_fp8_u4_2row_kernel<1>, g_up8, dim3(128), 0, st,
                                   gd_ptr, mu_codes, mu_scales, n_ptr, mx_ptr, hidden, lowrank);
                    } else if (lowrank <= 256) {
                        launch_pdl(hc_mix_up_mean_4_fp8_multi_kernel<1, 256>, g_up, dim3(128), 0, st,
                                   gd_ptr, mu_codes, mu_scales, n_ptr, mx_ptr, hidden, lowrank);
                    } else {
                        launch_pdl(hc_mix_up_mean_4_fp8_multi_kernel<1, 1024>, g_up, dim3(128), 0, st,
                                   gd_ptr, mu_codes, mu_scales, n_ptr, mx_ptr, hidden, lowrank);
                    }
                    break;
                case 2:
                    launch_pdl(hc_mix_down_fp8_multi_kernel<2>, g_down, dim3(128), 0, st,
                               n_ptr, md_codes, md_scales, gd_ptr, lowrank, hdim, inv_hc);
                    if (lowrank <= 256 && (lowrank & 15) == 0) {
                        dim3 g_up8((hidden + 7) / 8);
                        launch_pdl(hc_mix_up_mean_4_fp8_u4_2row_kernel<2>, g_up8, dim3(128), 0, st,
                                   gd_ptr, mu_codes, mu_scales, n_ptr, mx_ptr, hidden, lowrank);
                    } else if (lowrank <= 256) {
                        launch_pdl(hc_mix_up_mean_4_fp8_multi_kernel<2, 256>, g_up, dim3(128), 0, st,
                                   gd_ptr, mu_codes, mu_scales, n_ptr, mx_ptr, hidden, lowrank);
                    } else {
                        launch_pdl(hc_mix_up_mean_4_fp8_multi_kernel<2, 1024>, g_up, dim3(128), 0, st,
                                   gd_ptr, mu_codes, mu_scales, n_ptr, mx_ptr, hidden, lowrank);
                    }
                    break;
                case 3:
                    launch_pdl(hc_mix_down_fp8_multi_kernel<3>, g_down, dim3(128), 0, st,
                               n_ptr, md_codes, md_scales, gd_ptr, lowrank, hdim, inv_hc);
                    if (lowrank <= 256 && (lowrank & 15) == 0) {
                        dim3 g_up8((hidden + 7) / 8);
                        launch_pdl(hc_mix_up_mean_4_fp8_u4_2row_kernel<3>, g_up8, dim3(128), 0, st,
                                   gd_ptr, mu_codes, mu_scales, n_ptr, mx_ptr, hidden, lowrank);
                    } else if (lowrank <= 256) {
                        launch_pdl(hc_mix_up_mean_4_fp8_multi_kernel<3, 256>, g_up, dim3(128), 0, st,
                                   gd_ptr, mu_codes, mu_scales, n_ptr, mx_ptr, hidden, lowrank);
                    } else {
                        launch_pdl(hc_mix_up_mean_4_fp8_multi_kernel<3, 1024>, g_up, dim3(128), 0, st,
                                   gd_ptr, mu_codes, mu_scales, n_ptr, mx_ptr, hidden, lowrank);
                    }
                    break;
                default:
                    launch_pdl(hc_mix_down_fp8_multi_kernel<4>, g_down, dim3(128), 0, st,
                               n_ptr, md_codes, md_scales, gd_ptr, lowrank, hdim, inv_hc);
                    if (lowrank <= 256 && (lowrank & 15) == 0) {
                        dim3 g_up8((hidden + 7) / 8);
                        launch_pdl(hc_mix_up_mean_4_fp8_u4_2row_kernel<4>, g_up8, dim3(128), 0, st,
                                   gd_ptr, mu_codes, mu_scales, n_ptr, mx_ptr, hidden, lowrank);
                    } else if (lowrank <= 256) {
                        launch_pdl(hc_mix_up_mean_4_fp8_multi_kernel<4, 256>, g_up, dim3(128), 0, st,
                                   gd_ptr, mu_codes, mu_scales, n_ptr, mx_ptr, hidden, lowrank);
                    } else {
                        launch_pdl(hc_mix_up_mean_4_fp8_multi_kernel<4, 1024>, g_up, dim3(128), 0, st,
                                   gd_ptr, mu_codes, mu_scales, n_ptr, mx_ptr, hidden, lowrank);
                    }
                    break;
            }
            off += tn;
        }
    } else {
        int rc = launch_linear_fp8_row_async_impl(
            normed_dev, md_codes, md_scales, gate_down_dev, t, lowrank, hdim, st
        );
        if (rc != 0) return rc;
        const int n_down = t * lowrank;
        scale_act_inplace_v2_kernel<<<(n_down + 255) / 256, 256, 0, st>>>(gate_down_dev, n_down, inv_hc, 1);

        rc = launch_linear_fp8_row_async_impl(
            gate_down_dev, mu_codes, mu_scales, gate_up_dev, t, hdim, lowrank, st
        );
        if (rc != 0) return rc;
        const int n_up = t * hdim;
        scale_act_inplace_v2_kernel<<<(n_up + 255) / 256, 256, 0, st>>>(gate_up_dev, n_up, 1.0f, 2);
        const int mean_total = t * hidden;
        hc_mix_mean_v2_kernel<<<(mean_total + 255) / 256, 256, 0, st>>>(
            gate_up_dev, normed_dev, mixed_out_dev, t, hc_count, hidden
        );
    }
    return static_cast<int>(cudaGetLastError());
}

extern "C" int phonon_hc_mix_fp8_row_offset_dev(
    const float* hyper_in_dev,
    size_t hyper_in_elem_offset,
    const void* hc_norm_bf16_dev,
    const void* mix_down_blob_dev,
    size_t mix_down_scales_off,
    const void* mix_up_blob_dev,
    size_t mix_up_scales_off,
    float* normed_dev,
    float* gate_down_dev,
    float* gate_up_dev,
    float* mixed_out_dev,
    int t, int hc_count, int hidden, int lowrank, float eps,
    void* stream
) {
    if (!hyper_in_dev) return 1;
    return phonon_hc_mix_fp8_row_dev(
        hyper_in_dev + hyper_in_elem_offset,
        hc_norm_bf16_dev,
        mix_down_blob_dev, mix_down_scales_off,
        mix_up_blob_dev, mix_up_scales_off,
        normed_dev, gate_down_dev, gate_up_dev, mixed_out_dev,
        t, hc_count, hidden, lowrank, eps, stream
    );
}

extern "C" int phonon_hc_combine_fp8_row_dev(
    const float* hyper_in_dev,
    const float* normed_dev,
    const float* block_out_dev,
    const void* block_inject_blob_dev,
    size_t block_inject_scales_off,
    float* out_dev,
    int t, int hc_count, int hidden,
    void* stream
) {
    if (!hyper_in_dev || !normed_dev || !block_out_dev || !block_inject_blob_dev ||
        !out_dev || t <= 0 || hc_count != 4 || hidden <= 0 || ((4 * hidden) & 15) != 0) {
        return 1;
    }
    const uint8_t* codes = static_cast<const uint8_t*>(block_inject_blob_dev);
    const float* scales = reinterpret_cast<const float*>(codes + block_inject_scales_off);
    if (t > 16 && get_cublas_v2_state().last_normed_is_bf16) {
        hc_combine_fused_4_fp8_kernel<false, true><<<t, 512, 0, static_cast<cudaStream_t>(stream)>>>(
            hyper_in_dev, normed_dev, block_out_dev, nullptr, nullptr, codes, scales, out_dev, t, hidden
        );
    } else {
        hc_combine_fused_4_fp8_kernel<false, false><<<t, 512, 0, static_cast<cudaStream_t>(stream)>>>(
            hyper_in_dev, normed_dev, block_out_dev, nullptr, nullptr, codes, scales, out_dev, t, hidden
        );
    }
    return static_cast<int>(cudaGetLastError());
}

extern "C" int phonon_shared_add_hc_combine_fp8_row_dev(
    const float* hyper_in_dev,
    const float* normed_dev,
    const float* block_out_dev,
    const float* shared_down_dev,
    const float* shared_gate_dev,
    const void* block_inject_blob_dev,
    size_t block_inject_scales_off,
    float* out_dev,
    int t, int hc_count, int hidden,
    void* stream
) {
    if (!hyper_in_dev || !normed_dev || !block_out_dev || !shared_down_dev || !shared_gate_dev ||
        !block_inject_blob_dev || !out_dev || t <= 0 || hc_count != 4 || hidden <= 0 || ((4 * hidden) & 15) != 0) {
        return 1;
    }
    const uint8_t* codes = static_cast<const uint8_t*>(block_inject_blob_dev);
    const float* scales = reinterpret_cast<const float*>(codes + block_inject_scales_off);
    if (t > 16 && get_cublas_v2_state().last_normed_is_bf16) {
        hc_combine_fused_4_fp8_kernel<true, true><<<t, 512, 0, static_cast<cudaStream_t>(stream)>>>(
            hyper_in_dev, normed_dev, block_out_dev, shared_down_dev, shared_gate_dev,
            codes, scales, out_dev, t, hidden
        );
    } else {
        hc_combine_fused_4_fp8_kernel<true, false><<<t, 512, 0, static_cast<cudaStream_t>(stream)>>>(
            hyper_in_dev, normed_dev, block_out_dev, shared_down_dev, shared_gate_dev,
            codes, scales, out_dev, t, hidden
        );
    }
    return static_cast<int>(cudaGetLastError());
}

extern "C" int phonon_hc_combine_fp8_row_offset_inplace_dev(
    float* hyper_io_dev,
    size_t hyper_elem_offset,
    const float* normed_dev,
    const float* block_out_dev,
    const void* inject_blob_dev,
    size_t inject_scales_off,
    int t, int hc_count, int hidden,
    void* stream
) {
    if (!hyper_io_dev || !normed_dev || !block_out_dev || !inject_blob_dev ||
        t <= 0 || hc_count != 4 || hidden <= 0 || ((4 * hidden) & 15) != 0) {
        return 1;
    }
    const uint8_t* codes = static_cast<const uint8_t*>(inject_blob_dev);
    const float* scales = reinterpret_cast<const float*>(codes + inject_scales_off);
    float* h_ptr = hyper_io_dev + hyper_elem_offset;
    if (t > 16 && get_cublas_v2_state().last_normed_is_bf16) {
        hc_combine_fused_4_fp8_kernel<false, true><<<t, 512, 0, static_cast<cudaStream_t>(stream)>>>(
            h_ptr, normed_dev, block_out_dev, nullptr, nullptr, codes, scales, h_ptr, t, hidden
        );
    } else {
        hc_combine_fused_4_fp8_kernel<false, false><<<t, 512, 0, static_cast<cudaStream_t>(stream)>>>(
            h_ptr, normed_dev, block_out_dev, nullptr, nullptr, codes, scales, h_ptr, t, hidden
        );
    }
    return static_cast<int>(cudaGetLastError());
}

extern "C" int phonon_hc_compute_inj_fp8_row_dev(
    const float* normed_dev,
    const void* inject_blob_dev,
    size_t inject_scales_off,
    float* s_inj_out_dev,
    size_t out_tok_offset,
    int t, int hc_count, int hidden,
    void* stream
) {
    if (!normed_dev || !inject_blob_dev || !s_inj_out_dev ||
        t <= 0 || hc_count != 4 || hidden <= 0 || ((4 * hidden) & 15) != 0) {
        return 1;
    }
    const uint8_t* codes = static_cast<const uint8_t*>(inject_blob_dev);
    const float* scales = reinterpret_cast<const float*>(codes + inject_scales_off);
    if (t > 16 && get_cublas_v2_state().last_normed_is_bf16) {
        hc_compute_inj_4_fp8_kernel<true><<<t, 512, 0, static_cast<cudaStream_t>(stream)>>>(
            normed_dev, codes, scales, s_inj_out_dev + out_tok_offset * 4, t, hidden
        );
    } else {
        hc_compute_inj_4_fp8_kernel<false><<<t, 512, 0, static_cast<cudaStream_t>(stream)>>>(
            normed_dev, codes, scales, s_inj_out_dev + out_tok_offset * 4, t, hidden
        );
    }
    return static_cast<int>(cudaGetLastError());
}


extern "C" int phonon_hc_combine_and_mix_fp8_row_offset_dev(
    float* hyper_io_dev,
    size_t hyper_elem_offset,
    float* normed_io_dev,
    const float* block_out_dev,
    const void* attn_inject_blob_dev,
    size_t attn_inject_scales_off,
    const void* next_hc_norm_bf16_dev,
    const void* mix_down_blob_dev,
    size_t mix_down_scales_off,
    const void* mix_up_blob_dev,
    size_t mix_up_scales_off,
    float* gate_down_dev,
    float* gate_up_dev,
    float* mixed_out_dev,
    const void* mlp_inject_blob_dev,
    size_t mlp_inject_scales_off,
    float* mlp_inj_out_dev,
    size_t mlp_inj_tok_offset,
    int t, int hc_count, int hidden, int lowrank, float eps,
    void* stream
) {
    if (!hyper_io_dev || !normed_io_dev || !block_out_dev || !attn_inject_blob_dev ||
        !next_hc_norm_bf16_dev || !mix_down_blob_dev || !mix_up_blob_dev ||
        !gate_down_dev || !gate_up_dev || !mixed_out_dev ||
        t <= 0 || hc_count <= 0 || hidden <= 0 || lowrank <= 0) {
        return 1;
    }
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    const int hdim = hc_count * hidden;
    const float inv_hc = 1.0f / static_cast<float>(hc_count);
    const uint8_t* attn_codes = static_cast<const uint8_t*>(attn_inject_blob_dev);
    const float* attn_scales = reinterpret_cast<const float*>(attn_codes + attn_inject_scales_off);
    const uint8_t* md_codes = static_cast<const uint8_t*>(mix_down_blob_dev);
    const float* md_scales = reinterpret_cast<const float*>(md_codes + mix_down_scales_off);
    const uint8_t* mu_codes = static_cast<const uint8_t*>(mix_up_blob_dev);
    const float* mu_scales = reinterpret_cast<const float*>(mu_codes + mix_up_scales_off);
    const uint8_t* mlp_codes = mlp_inject_blob_dev ? static_cast<const uint8_t*>(mlp_inject_blob_dev) : nullptr;
    const float* mlp_scales = mlp_codes ? reinterpret_cast<const float*>(mlp_codes + mlp_inject_scales_off) : nullptr;
    float* mlp_out_ptr = (mlp_codes && mlp_inj_out_dev) ? (mlp_inj_out_dev + mlp_inj_tok_offset * 4) : nullptr;

    CublasV2State& cb = get_cublas_v2_state();
    if (t > 16 && hc_count == 4 && hidden == 2048 && cb.fp8_hc_enabled && cb.w8a8_enabled && cb.lt_handle &&
        (lowrank & 15) == 0 && lowrank >= 16) {
        const int m_pad = (t + 15) & ~15;
        const LtPlanEntry* plan_down = get_or_create_lt_plan(cb, LT_FP8_F32, m_pad, lowrank, hdim);
        const LtPlanEntry* plan_up = plan_down ? get_or_create_lt_plan(cb, LT_FP8_BF16, m_pad, hdim, lowrank) : nullptr;
        if (plan_down && plan_up &&
            ensure_scratch_typed(&cb.a_fp8, &cb.a_fp8_cap, static_cast<size_t>(m_pad) * hdim, 2048ULL * 8192ULL) == 0 &&
            ensure_scratch_typed(&cb.a_fp8_scales, &cb.a_fp8_scales_cap, static_cast<size_t>(m_pad), 4096ULL) == 0 &&
            ensure_scratch_typed(&cb.c_i32, &cb.c_i32_cap, static_cast<size_t>(m_pad) * lowrank, 2048ULL * 8192ULL) == 0 &&
            ensure_scratch_typed(&cb.gd_fp8, &cb.gd_fp8_cap, static_cast<size_t>(m_pad) * lowrank, 2048ULL * 256ULL) == 0 &&
            ensure_scratch_typed(&cb.gd_scales, &cb.gd_scales_cap, static_cast<size_t>(m_pad), 4096ULL) == 0) {
            const bool in_bf16 = cb.last_normed_is_bf16;
            const bool out_bf16 = cb.hc_normed_bf16_enabled;
            cb.last_normed_is_bf16 = out_bf16;
            float* h_ptr = hyper_io_dev + hyper_elem_offset;
            const __nv_bfloat16* nw = static_cast<const __nv_bfloat16*>(next_hc_norm_bf16_dev);
            if (in_bf16 && out_bf16) {
                hc_combine_mix_rmsnorm_fp8_inj_4_kernel<true, true><<<m_pad, 512, 0, st>>>(
                    h_ptr, normed_io_dev, block_out_dev, attn_codes, attn_scales, nw,
                    cb.a_fp8, cb.a_fp8_scales, mlp_codes, mlp_scales, mlp_out_ptr, t, m_pad, eps);
            } else if (in_bf16 && !out_bf16) {
                hc_combine_mix_rmsnorm_fp8_inj_4_kernel<true, false><<<m_pad, 512, 0, st>>>(
                    h_ptr, normed_io_dev, block_out_dev, attn_codes, attn_scales, nw,
                    cb.a_fp8, cb.a_fp8_scales, mlp_codes, mlp_scales, mlp_out_ptr, t, m_pad, eps);
            } else if (!in_bf16 && out_bf16) {
                hc_combine_mix_rmsnorm_fp8_inj_4_kernel<false, true><<<m_pad, 512, 0, st>>>(
                    h_ptr, normed_io_dev, block_out_dev, attn_codes, attn_scales, nw,
                    cb.a_fp8, cb.a_fp8_scales, mlp_codes, mlp_scales, mlp_out_ptr, t, m_pad, eps);
            } else {
                hc_combine_mix_rmsnorm_fp8_inj_4_kernel<false, false><<<m_pad, 512, 0, st>>>(
                    h_ptr, normed_io_dev, block_out_dev, attn_codes, attn_scales, nw,
                    cb.a_fp8, cb.a_fp8_scales, mlp_codes, mlp_scales, mlp_out_ptr, t, m_pad, eps);
            }
            float* raw_down = reinterpret_cast<float*>(cb.c_i32);
            const float alpha = 1.0f, beta = 0.0f;
            cublasStatus_t stat = cublasLtMatmul(
                cb.lt_handle, plan_down->op_desc, &alpha,
                md_codes, plan_down->a_desc, cb.a_fp8, plan_down->b_desc,
                &beta, raw_down, plan_down->c_desc, raw_down, plan_down->c_desc,
                &plan_down->algo, cb.lt_ws, cb.lt_ws_bytes, st
            );
            if (stat != CUBLAS_STATUS_SUCCESS) return 1000 + static_cast<int>(stat);
            __nv_bfloat16* gate_up_bf16 = reinterpret_cast<__nv_bfloat16*>(gate_up_dev);
            const int mean_threads = t * (hidden >> 2);
            hc_scale_silu_quant_fp8_row_kernel<<<m_pad, 256, 0, st>>>(
                raw_down, cb.a_fp8_scales, md_scales, cb.gd_fp8, cb.gd_scales, t, m_pad, lowrank, inv_hc
            );
            stat = cublasLtMatmul(
                cb.lt_handle, plan_up->op_desc, &alpha,
                mu_codes, plan_up->a_desc, cb.gd_fp8, plan_up->b_desc,
                &beta, gate_up_bf16, plan_up->c_desc, gate_up_bf16, plan_up->c_desc,
                &plan_up->algo, cb.lt_ws, cb.lt_ws_bytes, st
            );
            if (stat != CUBLAS_STATUS_SUCCESS) return 1000 + static_cast<int>(stat);
            if (out_bf16) {
                hc_mix_mean_sigmoid_scaled_bf16_v2_kernel<true><<<(mean_threads + 255) / 256, 256, 0, st>>>(
                    gate_up_bf16, cb.gd_scales, mu_scales, normed_io_dev, mixed_out_dev, t, hc_count, hidden
                );
            } else {
                hc_mix_mean_sigmoid_scaled_bf16_v2_kernel<false><<<(mean_threads + 255) / 256, 256, 0, st>>>(
                    gate_up_bf16, cb.gd_scales, mu_scales, normed_io_dev, mixed_out_dev, t, hc_count, hidden
                );
            }
            return static_cast<int>(cudaGetLastError());
        }
    }
    int rc = phonon_hc_combine_fp8_row_offset_inplace_dev(
        hyper_io_dev, hyper_elem_offset, normed_io_dev, block_out_dev,
        attn_inject_blob_dev, attn_inject_scales_off, t, hc_count, hidden, stream);
    if (rc != 0) return rc;
    rc = phonon_hc_mix_fp8_row_offset_dev(
        hyper_io_dev, hyper_elem_offset, next_hc_norm_bf16_dev,
        mix_down_blob_dev, mix_down_scales_off, mix_up_blob_dev, mix_up_scales_off,
        normed_io_dev, gate_down_dev, gate_up_dev, mixed_out_dev,
        t, hc_count, hidden, lowrank, eps, stream);
    if (rc != 0) return rc;
    if (mlp_inject_blob_dev && mlp_inj_out_dev) {
        rc = phonon_hc_compute_inj_fp8_row_dev(
            normed_io_dev, mlp_inject_blob_dev, mlp_inject_scales_off,
            mlp_inj_out_dev, mlp_inj_tok_offset, t, hc_count, hidden, stream);
    }
    return rc;
}

extern "C" int phonon_hc_combine_precomp_inj_fixed_inplace_dev(
    float* hyper_io_dev,
    const float* moe_fixed_dev,
    const float* s_inj_dev,
    int t, int hc_count, int hidden,
    void* stream
) {
    if (!hyper_io_dev || !moe_fixed_dev || !s_inj_dev ||
        t <= 0 || hc_count != 4 || hidden <= 0) {
        return 1;
    }
    hc_combine_precomp_inj_fixed_4_inplace_kernel<<<t, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        hyper_io_dev,
        reinterpret_cast<const int32_t*>(moe_fixed_dev),
        s_inj_dev,
        t, hidden
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int phonon_shared_expert_gate_up_silu_sgate_int8_row_dev(
    const float* x_dev,
    const void* gate_blob_dev, size_t gate_scales_off,
    const void* up_blob_dev, size_t up_scales_off,
    const void* sgate_blob_dev, size_t sgate_scales_off,
    float* mid_out_dev,
    float* sgate_out_dev,
    int t, int inter, int hidden,
    void* stream
) {
    if (!x_dev || !gate_blob_dev || !up_blob_dev || !sgate_blob_dev ||
        !mid_out_dev || !sgate_out_dev || t <= 0 || inter <= 0 || hidden <= 0 || (hidden & 15) != 0) {
        return 1;
    }
    const int8_t* g_codes = static_cast<const int8_t*>(gate_blob_dev);
    const float* g_scales = reinterpret_cast<const float*>(static_cast<const uint8_t*>(gate_blob_dev) + gate_scales_off);
    const int8_t* u_codes = static_cast<const int8_t*>(up_blob_dev);
    const float* u_scales = reinterpret_cast<const float*>(static_cast<const uint8_t*>(up_blob_dev) + up_scales_off);
    const int8_t* s_codes = static_cast<const int8_t*>(sgate_blob_dev);
    const float* s_scales = reinterpret_cast<const float*>(static_cast<const uint8_t*>(sgate_blob_dev) + sgate_scales_off);
    cudaStream_t st = static_cast<cudaStream_t>(stream);

    dim3 grid_w4((inter + 3) / 4 + 1);
    dim3 grid_w1(inter + 1);
    int row = 0;
    while (row < t) {
        const int rem = t - row;
        const float* x_row = x_dev + static_cast<size_t>(row) * static_cast<size_t>(hidden);
        float* mid_row = mid_out_dev + static_cast<size_t>(row) * static_cast<size_t>(inter);
        float* sg_row = sgate_out_dev + row;
        cudaError_t err = cudaSuccess;
        if (rem >= 4) {
            err = launch_pdl(shared_expert_gate_up_silu_sgate_int8_row_multi_kernel<4, 1>, grid_w1, dim3(32), 0, st,
                x_row, g_codes, g_scales, u_codes, u_scales, s_codes, s_scales, mid_row, sg_row, inter, hidden);
            row += 4;
        } else if (rem == 3) {
            err = launch_pdl(shared_expert_gate_up_silu_sgate_int8_row_multi_kernel<3, 1>, grid_w1, dim3(32), 0, st,
                x_row, g_codes, g_scales, u_codes, u_scales, s_codes, s_scales, mid_row, sg_row, inter, hidden);
            row += 3;
        } else if (rem == 2) {
            err = launch_pdl(shared_expert_gate_up_silu_sgate_int8_row_multi_kernel<2, 1>, grid_w1, dim3(32), 0, st,
                x_row, g_codes, g_scales, u_codes, u_scales, s_codes, s_scales, mid_row, sg_row, inter, hidden);
            row += 2;
        } else {
            err = launch_pdl(shared_expert_gate_up_silu_sgate_int8_row_multi_kernel<1, 4>, grid_w4, dim3(128), 0, st,
                x_row, g_codes, g_scales, u_codes, u_scales, s_codes, s_scales, mid_row, sg_row, inter, hidden);
            row += 1;
        }
        if (err != cudaSuccess) return static_cast<int>(err);
    }
    return 0;
}

extern "C" int phonon_linear_int8_row_fused4_dev_async(
    const float* a_dev,
    const void* w0_blob_dev, size_t w0_scales_off, float* c0_dev, int n0,
    const void* w1_blob_dev, size_t w1_scales_off, float* c1_dev, int n1,
    const void* w2_blob_dev, size_t w2_scales_off, float* c2_dev, int n2,
    const void* w3_blob_dev, size_t w3_scales_off, float* c3_dev, int n3,
    int m, int k,
    void* stream
) {
    if (!a_dev || !w0_blob_dev || !c0_dev || !w1_blob_dev || !c1_dev || !w2_blob_dev || !c2_dev ||
        n0 <= 0 || n1 <= 0 || n2 <= 0 || n3 < 0 || m <= 0 || k <= 0 || (k & 15) != 0) {
        return 1;
    }
    if (n3 > 0 && (!w3_blob_dev || !c3_dev)) return 1;

    const int8_t* codes0 = static_cast<const int8_t*>(w0_blob_dev);
    const float* scales0 = reinterpret_cast<const float*>(static_cast<const uint8_t*>(w0_blob_dev) + w0_scales_off);
    const int8_t* codes1 = static_cast<const int8_t*>(w1_blob_dev);
    const float* scales1 = reinterpret_cast<const float*>(static_cast<const uint8_t*>(w1_blob_dev) + w1_scales_off);
    const int8_t* codes2 = static_cast<const int8_t*>(w2_blob_dev);
    const float* scales2 = reinterpret_cast<const float*>(static_cast<const uint8_t*>(w2_blob_dev) + w2_scales_off);
    const int8_t* codes3 = n3 > 0 ? static_cast<const int8_t*>(w3_blob_dev) : nullptr;
    const float* scales3 = n3 > 0 ? reinterpret_cast<const float*>(static_cast<const uint8_t*>(w3_blob_dev) + w3_scales_off) : nullptr;

    cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (m > 16) {
        CublasV2State& cb = get_cublas_v2_state();
        if (cb.w8a8_enabled && cb.lt_handle && k >= 64) {
            const int m_pad = (m + 3) & ~3;
            const size_t need_a = static_cast<size_t>(m_pad) * static_cast<size_t>(k);
            if (ensure_scratch_typed(&cb.a_i8, &cb.a_i8_cap, need_a, 2048ULL * 8192ULL) == 0 &&
                ensure_scratch_typed(&cb.a_scales, &cb.a_scales_cap, static_cast<size_t>(m_pad), 4096ULL) == 0) {
                quantize_f32_to_i8_row_kernel<<<m_pad, 256, 0, st>>>(a_dev, cb.a_i8, cb.a_scales, m, m_pad, k);
                if (cudaGetLastError() == cudaSuccess) {
                    auto run_one = [&](const int8_t* c_ptr, const float* s_ptr, float* out_ptr, int ni) -> int {
                        if (launch_w8a8_int8_lt_prequant(cb, c_ptr, s_ptr, out_ptr, m, m_pad, ni, k, st) == 0) return 0;
                        return launch_linear_int8_row_async_impl(a_dev, c_ptr, s_ptr, out_ptr, m, ni, k, st);
                    };
                    int rc = run_one(codes0, scales0, c0_dev, n0);
                    if (rc != 0) return rc;
                    rc = run_one(codes1, scales1, c1_dev, n1);
                    if (rc != 0) return rc;
                    rc = run_one(codes2, scales2, c2_dev, n2);
                    if (rc != 0) return rc;
                    if (n3 > 0) {
                        rc = run_one(codes3, scales3, c3_dev, n3);
                        if (rc != 0) return rc;
                    }
                    return 0;
                }
            }
        }
        int rc = launch_linear_int8_row_async_impl(a_dev, codes0, scales0, c0_dev, m, n0, k, st);
        if (rc != 0) return rc;
        rc = launch_linear_int8_row_async_impl(a_dev, codes1, scales1, c1_dev, m, n1, k, st);
        if (rc != 0) return rc;
        rc = launch_linear_int8_row_async_impl(a_dev, codes2, scales2, c2_dev, m, n2, k, st);
        if (rc != 0) return rc;
        if (n3 > 0) {
            rc = launch_linear_int8_row_async_impl(a_dev, codes3, scales3, c3_dev, m, n3, k, st);
            if (rc != 0) return rc;
        }
        return 0;
    }
    const int total_n = n0 + n1 + n2 + n3;
    if (!use_exact_dense_verify() && m >= 1 && m <= 8 && (k & 63) == 0 &&
        (n0 & 15) == 0 && (n1 & 15) == 0 && (n2 & 15) == 0 && (n3 & 15) == 0) {
        dim3 grid(total_n >> 4);
        cudaError_t err;
        if (k >= 4096) {
            err = launch_pdl(
                linear_int8_row_fused4_mma_bf16_kw_kernel<8>, grid, dim3(256), 0, st,
                a_dev, codes0, scales0, c0_dev, n0, codes1, scales1, c1_dev, n1,
                codes2, scales2, c2_dev, n2, codes3, scales3, c3_dev, n3, m, k
            );
        } else {
            err = launch_pdl(
                linear_int8_row_fused4_mma_bf16_kw_kernel<4>, grid, dim3(128), 0, st,
                a_dev, codes0, scales0, c0_dev, n0, codes1, scales1, c1_dev, n1,
                codes2, scales2, c2_dev, n2, codes3, scales3, c3_dev, n3, m, k
            );
        }
        return static_cast<int>(err);
    }
    dim3 grid((total_n + 7) / 8);

    int row = 0;
    while (row < m) {
        const int rem = m - row;
        const float* a_row = a_dev + static_cast<size_t>(row) * static_cast<size_t>(k);
        float* r0 = c0_dev + static_cast<size_t>(row) * static_cast<size_t>(n0);
        float* r1 = c1_dev + static_cast<size_t>(row) * static_cast<size_t>(n1);
        float* r2 = c2_dev + static_cast<size_t>(row) * static_cast<size_t>(n2);
        float* r3 = n3 > 0 ? (c3_dev + static_cast<size_t>(row) * static_cast<size_t>(n3)) : nullptr;
        cudaError_t err = cudaSuccess;
        if (rem >= 4) {
            err = launch_pdl(linear_int8_row_fused4_warp_kernel<4>, grid, dim3(256), 0, st,
                a_row, codes0, scales0, r0, n0, codes1, scales1, r1, n1, codes2, scales2, r2, n2, codes3, scales3, r3, n3, k);
            row += 4;
        } else if (rem == 3) {
            err = launch_pdl(linear_int8_row_fused4_warp_kernel<3>, grid, dim3(256), 0, st,
                a_row, codes0, scales0, r0, n0, codes1, scales1, r1, n1, codes2, scales2, r2, n2, codes3, scales3, r3, n3, k);
            row += 3;
        } else if (rem == 2) {
            err = launch_pdl(linear_int8_row_fused4_warp_kernel<2>, grid, dim3(256), 0, st,
                a_row, codes0, scales0, r0, n0, codes1, scales1, r1, n1, codes2, scales2, r2, n2, codes3, scales3, r3, n3, k);
            row += 2;
        } else {
            err = launch_pdl(linear_int8_row_fused4_warp_kernel<1>, grid, dim3(256), 0, st,
                a_row, codes0, scales0, r0, n0, codes1, scales1, r1, n1, codes2, scales2, r2, n2, codes3, scales3, r3, n3, k);
            row += 1;
        }
        if (err != cudaSuccess) return static_cast<int>(err);
    }
    return 0;
}

extern "C" int phonon_lm_head_int8_row_argmax_top5_dev(
    const float* a_dev,
    const void* weight_blob_dev,
    size_t scales_byte_offset,
    void* scratch_dev,
    uint32_t* out_ids_dev,
    float* out_lps_dev,
    int m, int vocab_size, int k,
    void* stream
) {
    if (!a_dev || !weight_blob_dev || !scratch_dev || !out_ids_dev || !out_lps_dev ||
        m <= 0 || m > 8 || vocab_size <= 0 || k <= 0 || (k & 15) != 0) {
        return 1;
    }
    const int8_t* codes = static_cast<const int8_t*>(weight_blob_dev);
    const float* scales = reinterpret_cast<const float*>(
        static_cast<const uint8_t*>(weight_blob_dev) + scales_byte_offset
    );
    LmHeadTop5Partial* partials = static_cast<LmHeadTop5Partial*>(scratch_dev);
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (!use_exact_dense_verify() && m >= 1 && m <= 8 && k <= 2048 && (k & 63) == 0 && (vocab_size & 15) == 0) {
        const int nblocks = 252;
        cudaError_t err = launch_pdl(
            linear_int8_row_lm_head_argmax_mma_bf16_stage1_kernel, dim3(nblocks), dim3(128), 0, st,
            a_dev, codes, scales, partials, m, vocab_size, k
        );
        if (err != cudaSuccess) return static_cast<int>(err);
        err = launch_pdl(
            linear_int8_row_lm_head_argmax_stage2_kernel, dim3(m), dim3(1), 0, st,
            partials, nblocks, out_ids_dev, out_lps_dev
        );
        return static_cast<int>(err);
    }
    const int nblocks = 256;
    int row = 0;
    while (row < m) {
        const int chunk = (m - row) >= 4 ? 4 : (m - row);
        const float* a_row = a_dev + static_cast<size_t>(row) * static_cast<size_t>(k);
        cudaError_t err = cudaSuccess;
        if (chunk == 4) {
            err = launch_pdl(linear_int8_row_lm_head_argmax_stage1_kernel<4>, dim3(nblocks), dim3(256), 0, st,
                a_row, codes, scales, partials, vocab_size, k);
        } else if (chunk == 3) {
            err = launch_pdl(linear_int8_row_lm_head_argmax_stage1_kernel<3>, dim3(nblocks), dim3(256), 0, st,
                a_row, codes, scales, partials, vocab_size, k);
        } else if (chunk == 2) {
            err = launch_pdl(linear_int8_row_lm_head_argmax_stage1_kernel<2>, dim3(nblocks), dim3(256), 0, st,
                a_row, codes, scales, partials, vocab_size, k);
        } else {
            err = launch_pdl(linear_int8_row_lm_head_argmax_stage1_kernel<1>, dim3(nblocks), dim3(256), 0, st,
                a_row, codes, scales, partials, vocab_size, k);
        }
        if (err != cudaSuccess) return static_cast<int>(err);
        err = launch_pdl(linear_int8_row_lm_head_argmax_stage2_kernel, dim3(chunk), dim3(1), 0, st,
            partials, nblocks, out_ids_dev + row * 5, out_lps_dev + row * 5);
        if (err != cudaSuccess) return static_cast<int>(err);
        row += chunk;
    }
    return 0;
}
