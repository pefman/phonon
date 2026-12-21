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

struct CublasV2State {
    cublasHandle_t handle = nullptr;
    cublasLtHandle_t lt_handle = nullptr;
    bool w8a8_enabled = true;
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
    void* lt_ws = nullptr;
    size_t lt_ws_bytes = 0;
};

CublasV2State& get_cublas_v2_state() {
    static CublasV2State st;
    if (!st.handle) {
        cublasCreate(&st.handle);
        cublasSetMathMode(st.handle, CUBLAS_DEFAULT_MATH);
        if (getenv("PHONON_NO_W8A8_PREFILL") != nullptr) {
            st.w8a8_enabled = false;
        } else if (cublasLtCreate(&st.lt_handle) == CUBLAS_STATUS_SUCCESS) {
            st.lt_ws_bytes = 32ULL * 1024ULL * 1024ULL;
            if (cudaMalloc(&st.lt_ws, st.lt_ws_bytes) != cudaSuccess) {
                st.lt_ws = nullptr;
                st.lt_ws_bytes = 0;
            }
        } else {
            st.lt_handle = nullptr;
            st.w8a8_enabled = false;
        }
    }
    return st;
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
    const size_t need_c = static_cast<size_t>(m_pad) * static_cast<size_t>(n);
    if (ensure_scratch_typed(&cb.a_i8, &cb.a_i8_cap, need_a, 2048ULL * 8192ULL) != 0) return -1;
    if (ensure_scratch_typed(&cb.a_scales, &cb.a_scales_cap, static_cast<size_t>(m_pad), 4096ULL) != 0) return -1;
    if (ensure_scratch_typed(&cb.c_i32, &cb.c_i32_cap, need_c, 2048ULL * 8192ULL) != 0) return -1;

    quantize_f32_to_i8_row_kernel<<<m_pad, 256, 0, st>>>(a_dev, cb.a_i8, cb.a_scales, m, m_pad, k);
    if (cudaGetLastError() != cudaSuccess) return -1;

    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr, b_desc = nullptr, c_desc = nullptr;
    cublasOperation_t trans_a = CUBLAS_OP_T;
    cublasOperation_t trans_b = CUBLAS_OP_N;
    cublasStatus_t stat = cublasLtMatmulDescCreate(&op_desc, CUBLAS_COMPUTE_32I, CUDA_R_32I);
    if (stat != CUBLAS_STATUS_SUCCESS) return -1;
    cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a));
    cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b));

    // Col-major: A = codes [k, n] (OP_T -> [n, k]), B = a_i8 [k, m_pad] (OP_N), C = c_i32 [n, m_pad]
    stat = cublasLtMatrixLayoutCreate(&a_desc, CUDA_R_8I, k, n, k);
    if (stat == CUBLAS_STATUS_SUCCESS) stat = cublasLtMatrixLayoutCreate(&b_desc, CUDA_R_8I, k, m_pad, k);
    if (stat == CUBLAS_STATUS_SUCCESS) stat = cublasLtMatrixLayoutCreate(&c_desc, CUDA_R_32I, n, m_pad, n);

    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulHeuristicResult_t heur{};
    int returned = 0;
    if (stat == CUBLAS_STATUS_SUCCESS) {
        stat = cublasLtMatmulPreferenceCreate(&pref);
        if (stat == CUBLAS_STATUS_SUCCESS) {
            cublasLtMatmulPreferenceSetAttribute(
                pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                &cb.lt_ws_bytes, sizeof(cb.lt_ws_bytes)
            );
            stat = cublasLtMatmulAlgoGetHeuristic(
                cb.lt_handle, op_desc, a_desc, b_desc, c_desc, c_desc,
                pref, 1, &heur, &returned
            );
        }
    }

    int rc = -1;
    if (stat == CUBLAS_STATUS_SUCCESS && returned > 0) {
        const int32_t alpha = 1;
        const int32_t beta = 0;
        stat = cublasLtMatmul(
            cb.lt_handle, op_desc,
            &alpha,
            codes_dev, a_desc,
            cb.a_i8, b_desc,
            &beta,
            cb.c_i32, c_desc,
            cb.c_i32, c_desc,
            &heur.algo,
            cb.lt_ws, cb.lt_ws_bytes,
            st
        );
        if (stat == CUBLAS_STATUS_SUCCESS) {
            const size_t total4 = (static_cast<size_t>(m) * static_cast<size_t>(n)) >> 2;
            scale_i32_to_f32_epilogue_kernel<<<static_cast<int>((total4 + 255) / 256), 256, 0, st>>>(
                cb.c_i32, cb.a_scales, scales_dev, c_dev, m, n
            );
            if (cudaGetLastError() == cudaSuccess) {
                rc = 0;
            }
        }
    }

    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    if (c_desc) cublasLtMatrixLayoutDestroy(c_desc);
    if (b_desc) cublasLtMatrixLayoutDestroy(b_desc);
    if (a_desc) cublasLtMatrixLayoutDestroy(a_desc);
    if (op_desc) cublasLtMatmulDescDestroy(op_desc);
    return rc;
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

    float acc = 0.0f;
    for (int i = lane; i < k16; i += 32) {
        uint4 bv = b16[i];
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
            c[static_cast<size_t>(r) * n + col] = acc[r] * sc;
        }
    }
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

    if ((k & 15) == 0) {
        if (m >= 2 && m <= 16) {
            int row = 0;
            while (row < m) {
                const int rem = m - row;
                const float* a_row = a_dev + static_cast<size_t>(row) * static_cast<size_t>(k);
                float* c_row = c_dev + static_cast<size_t>(row) * static_cast<size_t>(n);
                if (rem >= 4) {
                    linear_int8_row_warp_multi_kernel<4><<<(n + 7) / 8, 256, 0, st>>>(a_row, codes_dev, scales_dev, c_row, n, k);
                    row += 4;
                } else if (rem == 3) {
                    linear_int8_row_warp_multi_kernel<3><<<(n + 7) / 8, 256, 0, st>>>(a_row, codes_dev, scales_dev, c_row, n, k);
                    row += 3;
                } else if (rem == 2) {
                    linear_int8_row_warp_multi_kernel<2><<<(n + 7) / 8, 256, 0, st>>>(a_row, codes_dev, scales_dev, c_row, n, k);
                    row += 2;
                } else {
                    dim3 grid((n + 7) / 8, 1);
                    linear_int8_row_warp_kernel<<<grid, 256, 0, st>>>(a_row, codes_dev, scales_dev, c_row, 1, n, k);
                    row += 1;
                }
                cudaError_t err = cudaGetLastError();
                if (err != cudaSuccess) return static_cast<int>(err);
            }
            return 0;
        }
        dim3 grid((n + 7) / 8, m);
        linear_int8_row_warp_kernel<<<grid, 256, 0, st>>>(a_dev, codes_dev, scales_dev, c_dev, m, n, k);
        return static_cast<int>(cudaGetLastError());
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

__global__ void grouped_gemma_rmsnorm_bf16w_v2_kernel(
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

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        float v = x[base + i];
        sum_sq += v * v;
    }
    __shared__ float smem[256];
    smem[threadIdx.x] = sum_sq;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
        __syncthreads();
    }
    const float inv_rms = rsqrtf(smem[0] / static_cast<float>(hidden) + eps);
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        float wi = __bfloat162float(w[w_base + i]);
        out[base + i] = x[base + i] * inv_rms * (1.0f + wi);
    }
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

__global__ void hc_mix_down_fp8_t1_kernel(
    const float* __restrict__ normed,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ scales,
    float* __restrict__ gate_down,
    int t, int lowrank, int hdim, float inv_hc
) {
    const int lane = threadIdx.x & 31;
    const int col = blockIdx.x;
    const int tok = blockIdx.y;
    if (tok >= t || col >= lowrank) return;

    const float4* a4 = reinterpret_cast<const float4*>(normed + static_cast<size_t>(tok) * hdim);
    const uint4* b16 = reinterpret_cast<const uint4*>(codes + static_cast<size_t>(col) * hdim);
    const int k16 = hdim >> 4;

    float acc = 0.0f;
    #pragma unroll 4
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
        float v = acc * scales[col] * inv_hc;
        gate_down[static_cast<size_t>(tok) * lowrank + col] = v / (1.0f + expf(-v));
    }
}

__global__ void hc_mix_up_mean_4_fp8_kernel(
    const float* __restrict__ gate_down,
    const uint8_t* __restrict__ codes,
    const float* __restrict__ scales,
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
    const int k16 = lowrank >> 4;
    const uint4* b16_0 = reinterpret_cast<const uint4*>(codes + static_cast<size_t>(0 * hidden + h) * lowrank);
    const uint4* b16_1 = reinterpret_cast<const uint4*>(codes + static_cast<size_t>(1 * hidden + h) * lowrank);
    const uint4* b16_2 = reinterpret_cast<const uint4*>(codes + static_cast<size_t>(2 * hidden + h) * lowrank);
    const uint4* b16_3 = reinterpret_cast<const uint4*>(codes + static_cast<size_t>(3 * hidden + h) * lowrank);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int i = lane; i < k16; i += 32) {
        float4 gv0 = g4[4 * i + 0];
        float4 gv1 = g4[4 * i + 1];
        float4 gv2 = g4[4 * i + 2];
        float4 gv3 = g4[4 * i + 3];

        #define ACC_BRANCH(B, ACC) do {             uint4 bv = (B)[i];             float4 w0 = unpack_e4m3x4_f32(bv.x);             float4 w1 = unpack_e4m3x4_f32(bv.y);             float4 w2 = unpack_e4m3x4_f32(bv.z);             float4 w3 = unpack_e4m3x4_f32(bv.w);             (ACC) = fmaf(gv0.x, w0.x, (ACC)); (ACC) = fmaf(gv0.y, w0.y, (ACC));             (ACC) = fmaf(gv0.z, w0.z, (ACC)); (ACC) = fmaf(gv0.w, w0.w, (ACC));             (ACC) = fmaf(gv1.x, w1.x, (ACC)); (ACC) = fmaf(gv1.y, w1.y, (ACC));             (ACC) = fmaf(gv1.z, w1.z, (ACC)); (ACC) = fmaf(gv1.w, w1.w, (ACC));             (ACC) = fmaf(gv2.x, w2.x, (ACC)); (ACC) = fmaf(gv2.y, w2.y, (ACC));             (ACC) = fmaf(gv2.z, w2.z, (ACC)); (ACC) = fmaf(gv2.w, w2.w, (ACC));             (ACC) = fmaf(gv3.x, w3.x, (ACC)); (ACC) = fmaf(gv3.y, w3.y, (ACC));             (ACC) = fmaf(gv3.z, w3.z, (ACC)); (ACC) = fmaf(gv3.w, w3.w, (ACC));         } while (0)
        ACC_BRANCH(b16_0, acc0);
        ACC_BRANCH(b16_1, acc1);
        ACC_BRANCH(b16_2, acc2);
        ACC_BRANCH(b16_3, acc3);
        #undef ACC_BRANCH
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc0 += __shfl_down_sync(0xffffffffu, acc0, offset);
        acc1 += __shfl_down_sync(0xffffffffu, acc1, offset);
        acc2 += __shfl_down_sync(0xffffffffu, acc2, offset);
        acc3 += __shfl_down_sync(0xffffffffu, acc3, offset);
    }

    if (lane == 0) {
        float g0 = 1.0f / (1.0f + expf(-(acc0 * scales[0 * hidden + h])));
        float g1 = 1.0f / (1.0f + expf(-(acc1 * scales[1 * hidden + h])));
        float g2 = 1.0f / (1.0f + expf(-(acc2 * scales[2 * hidden + h])));
        float g3 = 1.0f / (1.0f + expf(-(acc3 * scales[3 * hidden + h])));
        const size_t nbase = static_cast<size_t>(tok) * 4 * hidden;
        float sum = g0 * normed[nbase + 0 * hidden + h]
                  + g1 * normed[nbase + 1 * hidden + h]
                  + g2 * normed[nbase + 2 * hidden + h]
                  + g3 * normed[nbase + 3 * hidden + h];
        mixed[static_cast<size_t>(tok) * hidden + h] = sum * 0.25f;
    }
}

// ---- HC Combine (FP8_E4M3_ROW) --------------------------------------------

template <bool ADD_SHARED>
__global__ void hc_combine_fused_4_fp8_kernel(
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
    const int hdim = 4 * hidden;
    const float4* n4 = reinterpret_cast<const float4*>(normed + static_cast<size_t>(tok) * hdim);
    const int k16 = hdim >> 4;

    float partial[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = tid; i < k16; i += 256) {
        float4 nv0 = n4[4 * i + 0];
        float4 nv1 = n4[4 * i + 1];
        float4 nv2 = n4[4 * i + 2];
        float4 nv3 = n4[4 * i + 3];
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const uint4* b16 = reinterpret_cast<const uint4*>(inj_codes + static_cast<size_t>(b) * hdim);
            uint4 bv = b16[i];
            float4 w0 = unpack_e4m3x4_f32(bv.x);
            float4 w1 = unpack_e4m3x4_f32(bv.y);
            float4 w2 = unpack_e4m3x4_f32(bv.z);
            float4 w3 = unpack_e4m3x4_f32(bv.w);
            partial[b] = fmaf(nv0.x, w0.x, partial[b]);
            partial[b] = fmaf(nv0.y, w0.y, partial[b]);
            partial[b] = fmaf(nv0.z, w0.z, partial[b]);
            partial[b] = fmaf(nv0.w, w0.w, partial[b]);
            partial[b] = fmaf(nv1.x, w1.x, partial[b]);
            partial[b] = fmaf(nv1.y, w1.y, partial[b]);
            partial[b] = fmaf(nv1.z, w1.z, partial[b]);
            partial[b] = fmaf(nv1.w, w1.w, partial[b]);
            partial[b] = fmaf(nv2.x, w2.x, partial[b]);
            partial[b] = fmaf(nv2.y, w2.y, partial[b]);
            partial[b] = fmaf(nv2.z, w2.z, partial[b]);
            partial[b] = fmaf(nv2.w, w2.w, partial[b]);
            partial[b] = fmaf(nv3.x, w3.x, partial[b]);
            partial[b] = fmaf(nv3.y, w3.y, partial[b]);
            partial[b] = fmaf(nv3.z, w3.z, partial[b]);
            partial[b] = fmaf(nv3.w, w3.w, partial[b]);
        }
    }

    __shared__ float smem[4][256];
    #pragma unroll
    for (int b = 0; b < 4; ++b) smem[b][tid] = partial[b];
    __syncthreads();

    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            #pragma unroll
            for (int b = 0; b < 4; ++b) smem[b][tid] += smem[b][tid + s];
        }
        __syncthreads();
    }

    __shared__ float s_inj[4];
    if (tid < 4) {
        float v = smem[tid][0] * inj_scales[tid] * 0.25f;
        s_inj[tid] = 2.0f / (1.0f + expf(-v));
    }
    __syncthreads();

    const float i0 = s_inj[0], i1 = s_inj[1], i2 = s_inj[2], i3 = s_inj[3];
    const float sg = ADD_SHARED ? (1.0f / (1.0f + expf(-shared_gate[tok]))) : 0.0f;
    const size_t hbase = static_cast<size_t>(tok) * hdim;
    const size_t bbase = static_cast<size_t>(tok) * hidden;

    for (int h = tid; h < hidden; h += 256) {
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

// ---- Fused Shared Expert Gate/Up/SiLU + SGate (INT8_ROW) ------------------

__global__ void shared_expert_gate_up_silu_sgate_int8_row_kernel(
    const float* __restrict__ x,
    const int8_t* __restrict__ gate_codes,
    const float* __restrict__ gate_scales,
    const int8_t* __restrict__ up_codes,
    const float* __restrict__ up_scales,
    const int8_t* __restrict__ sgate_codes,
    const float* __restrict__ sgate_scales,
    float* __restrict__ mid_out,
    float* __restrict__ sgate_out,
    int t, int inter, int hidden
) {
    const int tok = blockIdx.y;
    if (tok >= t) return;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int k16 = hidden >> 4;
    const float4* a4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(tok) * hidden);

    if (blockIdx.x < (inter + 3) / 4) {
        const int col = blockIdx.x * 4 + warp_id;
        if (col >= inter) return;
        const uint4* g16 = reinterpret_cast<const uint4*>(gate_codes + static_cast<size_t>(col) * hidden);
        const uint4* u16 = reinterpret_cast<const uint4*>(up_codes + static_cast<size_t>(col) * hidden);

        float acc_g = 0.0f;
        float acc_u = 0.0f;
        #pragma unroll 4
        for (int i = lane; i < k16; i += 32) {
            float4 av0 = a4[4 * i + 0];
            float4 av1 = a4[4 * i + 1];
            float4 av2 = a4[4 * i + 2];
            float4 av3 = a4[4 * i + 3];

            uint4 gv = g16[i];
            float4 g0 = unpack_i8x4_f32(gv.x);
            float4 g1 = unpack_i8x4_f32(gv.y);
            float4 g2 = unpack_i8x4_f32(gv.z);
            float4 g3 = unpack_i8x4_f32(gv.w);
            acc_g = fmaf(av0.x, g0.x, acc_g); acc_g = fmaf(av0.y, g0.y, acc_g);
            acc_g = fmaf(av0.z, g0.z, acc_g); acc_g = fmaf(av0.w, g0.w, acc_g);
            acc_g = fmaf(av1.x, g1.x, acc_g); acc_g = fmaf(av1.y, g1.y, acc_g);
            acc_g = fmaf(av1.z, g1.z, acc_g); acc_g = fmaf(av1.w, g1.w, acc_g);
            acc_g = fmaf(av2.x, g2.x, acc_g); acc_g = fmaf(av2.y, g2.y, acc_g);
            acc_g = fmaf(av2.z, g2.z, acc_g); acc_g = fmaf(av2.w, g2.w, acc_g);
            acc_g = fmaf(av3.x, g3.x, acc_g); acc_g = fmaf(av3.y, g3.y, acc_g);
            acc_g = fmaf(av3.z, g3.z, acc_g); acc_g = fmaf(av3.w, g3.w, acc_g);

            uint4 uv = u16[i];
            float4 u0 = unpack_i8x4_f32(uv.x);
            float4 u1 = unpack_i8x4_f32(uv.y);
            float4 u2 = unpack_i8x4_f32(uv.z);
            float4 u3 = unpack_i8x4_f32(uv.w);
            acc_u = fmaf(av0.x, u0.x, acc_u); acc_u = fmaf(av0.y, u0.y, acc_u);
            acc_u = fmaf(av0.z, u0.z, acc_u); acc_u = fmaf(av0.w, u0.w, acc_u);
            acc_u = fmaf(av1.x, u1.x, acc_u); acc_u = fmaf(av1.y, u1.y, acc_u);
            acc_u = fmaf(av1.z, u1.z, acc_u); acc_u = fmaf(av1.w, u1.w, acc_u);
            acc_u = fmaf(av2.x, u2.x, acc_u); acc_u = fmaf(av2.y, u2.y, acc_u);
            acc_u = fmaf(av2.z, u2.z, acc_u); acc_u = fmaf(av2.w, u2.w, acc_u);
            acc_u = fmaf(av3.x, u3.x, acc_u); acc_u = fmaf(av3.y, u3.y, acc_u);
            acc_u = fmaf(av3.z, u3.z, acc_u); acc_u = fmaf(av3.w, u3.w, acc_u);
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            acc_g += __shfl_down_sync(0xffffffffu, acc_g, offset);
            acc_u += __shfl_down_sync(0xffffffffu, acc_u, offset);
        }
        if (lane == 0) {
            float gv = acc_g * gate_scales[col];
            float uv = acc_u * up_scales[col];
            float sg = gv / (1.0f + expf(-gv));
            mid_out[static_cast<size_t>(tok) * inter + col] = sg * uv;
        }
    } else if (warp_id == 0) {
        const uint4* s16 = reinterpret_cast<const uint4*>(sgate_codes);
        float acc = 0.0f;
        #pragma unroll 4
        for (int i = lane; i < k16; i += 32) {
            float4 av0 = a4[4 * i + 0];
            float4 av1 = a4[4 * i + 1];
            float4 av2 = a4[4 * i + 2];
            float4 av3 = a4[4 * i + 3];
            uint4 sv = s16[i];
            float4 s0 = unpack_i8x4_f32(sv.x);
            float4 s1 = unpack_i8x4_f32(sv.y);
            float4 s2 = unpack_i8x4_f32(sv.z);
            float4 s3 = unpack_i8x4_f32(sv.w);
            acc = fmaf(av0.x, s0.x, acc); acc = fmaf(av0.y, s0.y, acc);
            acc = fmaf(av0.z, s0.z, acc); acc = fmaf(av0.w, s0.w, acc);
            acc = fmaf(av1.x, s1.x, acc); acc = fmaf(av1.y, s1.y, acc);
            acc = fmaf(av1.z, s1.z, acc); acc = fmaf(av1.w, s1.w, acc);
            acc = fmaf(av2.x, s2.x, acc); acc = fmaf(av2.y, s2.y, acc);
            acc = fmaf(av2.z, s2.z, acc); acc = fmaf(av2.w, s2.w, acc);
            acc = fmaf(av3.x, s3.x, acc); acc = fmaf(av3.y, s3.y, acc);
            acc = fmaf(av3.z, s3.z, acc); acc = fmaf(av3.w, s3.w, acc);
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            acc += __shfl_down_sync(0xffffffffu, acc, offset);
        }
        if (lane == 0) {
            sgate_out[tok] = acc * sgate_scales[0];
        }
    }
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
    } else {
        if ((hdim & 15) == 0 && hdim >= 256) {
            hc_mix_down_fp8_t1_kernel<<<dim3(lowrank, t), 32, 0, st>>>(
                normed_dev, md_codes, md_scales, gate_down_dev, t, lowrank, hdim, inv_hc
            );
        } else {
            int rc = launch_linear_fp8_row_async_impl(
                normed_dev, md_codes, md_scales, gate_down_dev, t, lowrank, hdim, st
            );
            if (rc != 0) return rc;
            const int n_down = t * lowrank;
            scale_act_inplace_v2_kernel<<<(n_down + 255) / 256, 256, 0, st>>>(gate_down_dev, n_down, inv_hc, 1);
        }
        if (hc_count == 4 && (lowrank & 15) == 0 && lowrank <= 1024) {
            hc_mix_up_mean_4_fp8_kernel<<<dim3((hidden + 7) / 8, t), 256, 0, st>>>(
                gate_down_dev, mu_codes, mu_scales, normed_dev, mixed_out_dev, t, hidden, lowrank
            );
        } else {
            int rc = launch_linear_fp8_row_async_impl(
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
    hc_combine_fused_4_fp8_kernel<false><<<t, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        hyper_in_dev, normed_dev, block_out_dev, nullptr, nullptr, codes, scales, out_dev, t, hidden
    );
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
    hc_combine_fused_4_fp8_kernel<true><<<t, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        hyper_in_dev, normed_dev, block_out_dev, shared_down_dev, shared_gate_dev,
        codes, scales, out_dev, t, hidden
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
    dim3 grid((inter + 3) / 4 + 1, t);
    shared_expert_gate_up_silu_sgate_int8_row_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        x_dev, g_codes, g_scales, u_codes, u_scales, s_codes, s_scales,
        mid_out_dev, sgate_out_dev, t, inter, hidden
    );
    return static_cast<int>(cudaGetLastError());
}
