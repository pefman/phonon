// Blackwell sm_120a NVFP4 block-scaled MMA grouped MoE kernels (v0.3.0).
//
// Compiled with -gencode arch=compute_120a,code=sm_120a.
// Hand-written CUDA (PLAN.md §2 Q1) — no cuBLAS/CUTLASS/FlashInfer.
//
// Instruction used:
//   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3
//
// Operand orientation:
//   A = Weight W [N, K] row-major (m = 16 rows of N per warp MMA)
//   B = Activation X^T [K, M_e] col-major = X [M_e, K] row-major (n = 8 tokens per warp MMA)
//   D = Y^T [N, M_e] in FP32 accumulators, scaled by alpha and stored as Y [M_e, N].
// This gives 100% A-row utilization even at batch-1 decode (M_e = 1).

#include <cuda_runtime.h>
#include <cuda_fp8.h>
#include <math.h>
#include <stdint.h>
#include "pdl.cuh"
#include <stddef.h>

namespace {

struct Nvfp4GroupDesc {
    const uint8_t* w_codes;   // [N, k16 * 8] row-major
    const uint8_t* w_scales;  // [ceil(N/128)*128, out_cols] row-major E4M3FN
    uint32_t x_offset;        // starting pair index in act_codes/act_scales/out
    uint32_t m_e;             // number of tokens routed to this expert
    float alpha;              // act_input_scale * w_scale2
    uint32_t _pad;
};

struct Nvfp4TileWork {
    uint16_t group_idx;
    uint16_t n_tile;          // tile index along N (step BM_N = 64)
    uint16_t m_tile;          // tile index along M_e (step BN_M = 8)
    uint16_t _pad;
};

__device__ __forceinline__ float d_e4m3_to_f32(uint8_t b) {
    int sign = (b >> 7) & 1;
    int exp = (b >> 3) & 0xF;
    int man = b & 0x7;
    if (exp == 0xF && man == 0x7) {
        return __int_as_float(0x7FC00000);
    }
    float val;
    if (exp == 0) {
        val = ldexpf(static_cast<float>(man), -9);
    } else {
        val = ldexpf(1.0f + static_cast<float>(man) * 0.125f, exp - 7);
    }
    return sign ? -val : val;
}

__device__ __forceinline__ uint8_t d_f32_to_e4m3(float x) {
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ uint8_t d_f32x2_to_e2m1x2(float v0, float v1) {
    uint32_t packed;
    asm volatile(
        "{\n"
        ".reg .b8 byte0;\n"
        "cvt.rn.satfinite.e2m1x2.f32 byte0, %2, %1;\n"
        "cvt.u32.u8 %0, byte0;\n"
        "}\n"
        : "=r"(packed)
        : "f"(v0), "f"(v1));
    return static_cast<uint8_t>(packed & 0xFFu);
}

__device__ __forceinline__ void mma_m16n8k64_nvfp4(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb
) {
    const uint16_t bid = 0;
    const uint16_t tid = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3}, "
        "{%10}, {%11, %12}, "
        "{%13}, {%14, %15};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(sfa), "h"(bid), "h"(tid),
          "r"(sfb), "h"(bid), "h"(tid)
    );
}

// Single-tile [16, 64] x [8, 64]^T -> [8, 16] (stored as out[m * 16 + n]) verification kernel.
__global__ void nvfp4_mma_tile_test_kernel(
    const uint8_t* __restrict__ w_codes,   // [16, 32]
    const uint8_t* __restrict__ w_scales,  // [16, 4]
    const uint8_t* __restrict__ x_codes,   // [8, 32]
    const uint8_t* __restrict__ x_scales,  // [8, 4]
    float* __restrict__ out,               // [8, 16] (token-major: out[m * 16 + n])
    float alpha
) {
    const int lane = threadIdx.x & 31;
    const int group_id = lane >> 2;  // 0..7
    const int tid = lane & 3;        // 0..3

    const uint32_t* w32 = reinterpret_cast<const uint32_t*>(w_codes);
    const uint32_t* x32 = reinterpret_cast<const uint32_t*>(x_codes);
    const uint32_t* ws32 = reinterpret_cast<const uint32_t*>(w_scales);
    const uint32_t* xs32 = reinterpret_cast<const uint32_t*>(x_scales);

    // Row stride in uint32_t is 32 bytes / 4 = 8 uint32_ts.
    uint32_t a0 = w32[group_id * 8 + tid];
    uint32_t a1 = w32[(group_id + 8) * 8 + tid];
    uint32_t a2 = w32[group_id * 8 + 4 + tid];
    uint32_t a3 = w32[(group_id + 8) * 8 + 4 + tid];

    uint32_t b0 = x32[group_id * 8 + tid];
    uint32_t b1 = x32[group_id * 8 + 4 + tid];

    // SFALayout: m = group_id + (lane & 1) * 8, 4 bytes packed in uint32_t.
    uint32_t sfa = ws32[group_id + (lane & 1) * 8];
    // SFBLayout: n = group_id, 4 bytes packed in uint32_t.
    uint32_t sfb = xs32[group_id];

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    mma_m16n8k64_nvfp4(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa, sfb);

    const int n0 = group_id;
    const int n1 = group_id + 8;
    const int m0 = tid * 2;
    const int m1 = tid * 2 + 1;
    out[m0 * 16 + n0] = d0 * alpha;
    out[m1 * 16 + n0] = d1 * alpha;
    out[m0 * 16 + n1] = d2 * alpha;
    out[m1 * 16 + n1] = d3 * alpha;
}

// Grouped NVFP4 MMA GEMM:
// CTA tile: BM_N = 64 output rows (4 warps x 16 rows), BN_M = 8 tokens, BK = 64.
// 128 threads/CTA (4 warps).
// Shared memory per CTA:
//   s_w_codes[64][32]  = 2048 B
//   s_w_scales[64][4]  =  256 B
//   s_x_codes[8][32]   =  256 B
//   s_x_scales[8][4]   =   32 B
// Total = 2,592 B per stage (2 stages = 5,184 B/CTA).
__global__ void __launch_bounds__(128) nvfp4_grouped_gemm_sm120a_kernel(
    const uint8_t* __restrict__ act_codes,   // [total_pairs, k16 * 8]
    const uint8_t* __restrict__ act_scales,  // [total_pairs, k16]
    const Nvfp4GroupDesc* __restrict__ groups,
    const Nvfp4TileWork* __restrict__ tiles,
    int num_tiles,
    float* __restrict__ out,                 // [total_pairs, n]
    int n,
    int k16,
    int out_cols
) {
    const int tile_idx = blockIdx.x;
    if (tile_idx >= num_tiles) return;

    const Nvfp4TileWork work = tiles[tile_idx];
    const Nvfp4GroupDesc desc = groups[work.group_idx];

    const int n_base = static_cast<int>(work.n_tile) * 64;
    const int m_base = static_cast<int>(work.m_tile) * 8;
    const int m_valid = min(8, static_cast<int>(desc.m_e) - m_base);
    if (m_valid <= 0) return;

    const int tid = threadIdx.x;     // 0..127
    const int warp_id = tid >> 5;    // 0..3
    const int lane = tid & 31;       // 0..31
    const int group_id = lane >> 2;  // 0..7
    const int lane_t = lane & 3;     // 0..3

    const int k2 = k16 * 8;          // bytes per row of codes
    const int k_tiles = (k16 + 3) / 4; // number of k=64 steps

    __shared__ alignas(16) uint8_t s_w_codes[64][32];
    __shared__ alignas(16) uint8_t s_w_scales[64][4];
    __shared__ alignas(16) uint8_t s_x_codes[8][32];
    __shared__ alignas(16) uint8_t s_x_scales[8][4];

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    for (int kt = 0; kt < k_tiles; ++kt) {
        const int g_base = kt * 4;
        const int byte_base = kt * 32;
        const int valid_groups = min(4, k16 - g_base);
        const int valid_bytes = valid_groups * 8;

        // 1. Load W codes [64, 32] = 128 x 16B (1 uint4 per thread).
        {
            const int r = tid >> 1;          // 0..63
            const int half = tid & 1;        // 0 or 1 (16 bytes each)
            const int global_n = n_base + r;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (global_n < n) {
                const uint8_t* src = desc.w_codes + static_cast<size_t>(global_n) * k2 + byte_base + half * 16;
                if (half * 16 + 16 <= valid_bytes && ((reinterpret_cast<uintptr_t>(src) & 15u) == 0)) {
                    v = *reinterpret_cast<const uint4*>(src);
                } else if (half * 16 < valid_bytes) {
                    uint8_t tmp[16] = {0};
                    int rem = valid_bytes - half * 16;
                    for (int i = 0; i < rem; ++i) tmp[i] = src[i];
                    v = *reinterpret_cast<const uint4*>(tmp);
                }
            }
            *reinterpret_cast<uint4*>(&s_w_codes[r][half * 16]) = v;
        }

        // 2. Load W scales [64, 4] (first 64 threads, 1 uint32_t each).
        if (tid < 64) {
            const int global_n = n_base + tid;
            uint32_t sv = 0;
            if (global_n < n) {
                const uint8_t* src = desc.w_scales + static_cast<size_t>(global_n) * out_cols + g_base;
                if (valid_groups == 4 && ((reinterpret_cast<uintptr_t>(src) & 3u) == 0)) {
                    sv = *reinterpret_cast<const uint32_t*>(src);
                } else {
                    uint8_t tmp[4] = {0, 0, 0, 0};
                    for (int i = 0; i < valid_groups; ++i) tmp[i] = src[i];
                    sv = *reinterpret_cast<const uint32_t*>(tmp);
                }
            }
            *reinterpret_cast<uint32_t*>(&s_w_scales[tid][0]) = sv;
        }

        // 3. Load X codes [8, 32] (threads 64..79, 16B each).
        if (tid >= 64 && tid < 80) {
            const int idx = tid - 64;
            const int m = idx >> 1;          // 0..7
            const int half = idx & 1;        // 0 or 1
            uint4 v = make_uint4(0, 0, 0, 0);
            if (m < m_valid) {
                const size_t pair_idx = static_cast<size_t>(desc.x_offset) + m_base + m;
                const uint8_t* src = act_codes + pair_idx * k2 + byte_base + half * 16;
                if (half * 16 + 16 <= valid_bytes && ((reinterpret_cast<uintptr_t>(src) & 15u) == 0)) {
                    v = *reinterpret_cast<const uint4*>(src);
                } else if (half * 16 < valid_bytes) {
                    uint8_t tmp[16] = {0};
                    int rem = valid_bytes - half * 16;
                    for (int i = 0; i < rem; ++i) tmp[i] = src[i];
                    v = *reinterpret_cast<const uint4*>(tmp);
                }
            }
            *reinterpret_cast<uint4*>(&s_x_codes[m][half * 16]) = v;
        }

        // 4. Load X scales [8, 4] (threads 80..87, 4B each).
        if (tid >= 80 && tid < 88) {
            const int m = tid - 80;
            uint32_t sv = 0;
            if (m < m_valid) {
                const size_t pair_idx = static_cast<size_t>(desc.x_offset) + m_base + m;
                const uint8_t* src = act_scales + pair_idx * k16 + g_base;
                if (valid_groups == 4 && ((reinterpret_cast<uintptr_t>(src) & 3u) == 0)) {
                    sv = *reinterpret_cast<const uint32_t*>(src);
                } else {
                    uint8_t tmp[4] = {0, 0, 0, 0};
                    for (int i = 0; i < valid_groups; ++i) tmp[i] = src[i];
                    sv = *reinterpret_cast<const uint32_t*>(tmp);
                }
            }
            *reinterpret_cast<uint32_t*>(&s_x_scales[m][0]) = sv;
        }

        __syncthreads();

        // Warp MMA: warp_id owns rows [warp_id*16 .. warp_id*16 + 15] of s_w_codes.
        const int wr0 = warp_id * 16 + group_id;
        const int wr1 = wr0 + 8;
        const uint32_t* w0_ptr = reinterpret_cast<const uint32_t*>(&s_w_codes[wr0][0]);
        const uint32_t* w1_ptr = reinterpret_cast<const uint32_t*>(&s_w_codes[wr1][0]);
        const uint32_t* x_ptr  = reinterpret_cast<const uint32_t*>(&s_x_codes[group_id][0]);

        uint32_t a0 = w0_ptr[lane_t];
        uint32_t a1 = w1_ptr[lane_t];
        uint32_t a2 = w0_ptr[4 + lane_t];
        uint32_t a3 = w1_ptr[4 + lane_t];

        uint32_t b0 = x_ptr[lane_t];
        uint32_t b1 = x_ptr[4 + lane_t];

        const int sf_row = warp_id * 16 + group_id + (lane & 1) * 8;
        uint32_t sfa = *reinterpret_cast<const uint32_t*>(&s_w_scales[sf_row][0]);
        uint32_t sfb = *reinterpret_cast<const uint32_t*>(&s_x_scales[group_id][0]);

        mma_m16n8k64_nvfp4(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa, sfb);

        __syncthreads();
    }

    // Epilogue: apply alpha and store valid (m, n) elements to out[pair_idx * n + global_n].
    const float alpha = desc.alpha;
    const int n0 = n_base + warp_id * 16 + group_id;
    const int n1 = n0 + 8;
    const int m0 = lane_t * 2;
    const int m1 = lane_t * 2 + 1;

    if (m0 < m_valid) {
        const size_t p0 = static_cast<size_t>(desc.x_offset) + m_base + m0;
        if (n0 < n) out[p0 * n + n0] = d0 * alpha;
        if (n1 < n) out[p0 * n + n1] = d2 * alpha;
    }
    if (m1 < m_valid) {
        const size_t p1 = static_cast<size_t>(desc.x_offset) + m_base + m1;
        if (n0 < n) out[p1 * n + n0] = d1 * alpha;
        if (n1 < n) out[p1 * n + n1] = d3 * alpha;
    }
}

// Dynamic NVFP4 activation quantization for grouped pairs (1 thread per 16-element group).
// Matches phonon-engine/src/experts.rs::quantize_activation exactly.
__global__ void nvfp4_quant_grouped_act_kernel(
    const float* __restrict__ x_tok,             // [num_tokens, k16 * 16]
    const uint32_t* __restrict__ pair_tok_idx,   // [num_pairs] -> token index
    const float* __restrict__ pair_input_scale,  // [num_pairs] -> input_scale
    uint8_t* __restrict__ act_codes,             // [num_pairs, k16 * 8]
    uint8_t* __restrict__ act_scales,            // [num_pairs, k16]
    int num_pairs,
    int k16
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total_groups = num_pairs * k16;
    if (idx >= total_groups) return;

    const int pair = idx / k16;
    const int g = idx % k16;
    const uint32_t tok = pair_tok_idx[pair];
    const float input_scale = pair_input_scale[pair];
    const float global_scale = (input_scale > 0.0f) ? (1.0f / input_scale) : 1.0f;

    const float4* src4 = reinterpret_cast<const float4*>(x_tok + (static_cast<size_t>(tok) * k16 + g) * 16);
    float4 v0 = src4[0], v1 = src4[1], v2 = src4[2], v3 = src4[3];
    float vals[16] = {
        v0.x, v0.y, v0.z, v0.w,
        v1.x, v1.y, v1.z, v1.w,
        v2.x, v2.y, v2.z, v2.w,
        v3.x, v3.y, v3.z, v3.w
    };
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        amax = fmaxf(amax, fabsf(vals[i]));
    }

    float s_f = fminf(fmaxf(global_scale * (amax / 6.0f), -448.0f), 448.0f);
    uint8_t s_byte = d_f32_to_e4m3(s_f);
    act_scales[static_cast<size_t>(pair) * k16 + g] = s_byte;

    float s_val = d_e4m3_to_f32(s_byte);
    float denom = s_val * input_scale;
    float inv = (denom != 0.0f) ? (1.0f / denom) : 0.0f;

    uint8_t packed[8];
    #pragma unroll
    for (int b = 0; b < 8; ++b) {
        float a = fminf(fmaxf(vals[2 * b] * inv, -6.0f), 6.0f);
        float c = fminf(fmaxf(vals[2 * b + 1] * inv, -6.0f), 6.0f);
        packed[b] = d_f32x2_to_e2m1x2(a, c);
    }
    uint2 out8;
    out8.x = static_cast<uint32_t>(packed[0])
           | (static_cast<uint32_t>(packed[1]) << 8)
           | (static_cast<uint32_t>(packed[2]) << 16)
           | (static_cast<uint32_t>(packed[3]) << 24);
    out8.y = static_cast<uint32_t>(packed[4])
           | (static_cast<uint32_t>(packed[5]) << 8)
           | (static_cast<uint32_t>(packed[6]) << 16)
           | (static_cast<uint32_t>(packed[7]) << 24);
    *reinterpret_cast<uint2*>(act_codes + (static_cast<size_t>(pair) * k16 + g) * 8) = out8;
}

// Fused SiLU(gate) * up + dynamic NVFP4 quantization (1 thread per 16-element group).
__global__ void nvfp4_silu_mul_quant_kernel(
    const float* __restrict__ gate,              // [num_pairs, k16 * 16]
    const float* __restrict__ up,                // [num_pairs, k16 * 16]
    const float* __restrict__ pair_input_scale,  // [num_pairs] -> down.input_scale
    uint8_t* __restrict__ mid_codes,             // [num_pairs, k16 * 8]
    uint8_t* __restrict__ mid_scales,            // [num_pairs, k16]
    int num_pairs,
    int k16
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total_groups = num_pairs * k16;
    if (idx >= total_groups) return;

    const int pair = idx / k16;
    const int g = idx % k16;
    const float input_scale = pair_input_scale[pair];
    const float global_scale = (input_scale > 0.0f) ? (1.0f / input_scale) : 1.0f;

    const size_t base = (static_cast<size_t>(pair) * k16 + g) * 16;
    float vals[16];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        float gv = gate[base + i];
        float s = gv / (1.0f + expf(-gv));
        float v = s * up[base + i];
        vals[i] = v;
        float av = fabsf(v);
        if (av > amax) amax = av;
    }

    float s_f = fminf(fmaxf(global_scale * (amax / 6.0f), -448.0f), 448.0f);
    uint8_t s_byte = d_f32_to_e4m3(s_f);
    mid_scales[static_cast<size_t>(pair) * k16 + g] = s_byte;

    float s_val = d_e4m3_to_f32(s_byte);
    float denom = s_val * input_scale;
    float inv = (denom != 0.0f) ? (1.0f / denom) : 0.0f;

    uint8_t* dst = mid_codes + (static_cast<size_t>(pair) * k16 + g) * 8;
    #pragma unroll
    for (int b = 0; b < 8; ++b) {
        float v0 = fminf(fmaxf(vals[2 * b] * inv, -6.0f), 6.0f);
        float v1 = fminf(fmaxf(vals[2 * b + 1] * inv, -6.0f), 6.0f);
        dst[b] = d_f32x2_to_e2m1x2(v0, v1);
    }
}

// Deterministic per-token weighted reduction over top_k routed slots (zero atomics).
__global__ void moe_weighted_reduce_kernel(
    const float* __restrict__ down_out,          // [num_pairs, hidden]
    const uint32_t* __restrict__ tok_pair_slots, // [num_tokens, top_k]
    const float* __restrict__ tok_weights,       // [num_tokens, top_k]
    float* __restrict__ mlp_out,                 // [num_tokens, hidden]
    int num_tokens,
    int top_k,
    int hidden
) {
    pdl_wait();
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if ((hidden & 3) == 0) {
        const int h4 = hidden >> 2;
        const int total4 = num_tokens * h4;
        if (idx >= total4) return;
        const int tok = idx / h4;
        const int h = idx % h4;
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const int slot_base = tok * top_k;
        for (int s = 0; s < top_k; ++s) {
            const uint32_t pair = tok_pair_slots[slot_base + s];
            const float w = tok_weights[slot_base + s];
            const float4 v = reinterpret_cast<const float4*>(down_out + static_cast<size_t>(pair) * hidden)[h];
            acc.x = fmaf(w, v.x, acc.x);
            acc.y = fmaf(w, v.y, acc.y);
            acc.z = fmaf(w, v.z, acc.z);
            acc.w = fmaf(w, v.w, acc.w);
        }
        reinterpret_cast<float4*>(mlp_out + static_cast<size_t>(tok) * hidden)[h] = acc;
        return;
    }
    const int total = num_tokens * hidden;
    if (idx >= total) return;

    const int tok = idx / hidden;
    const int h = idx % hidden;
    float acc = 0.0f;
    const int slot_base = tok * top_k;
    for (int s = 0; s < top_k; ++s) {
        const uint32_t pair = tok_pair_slots[slot_base + s];
        const float w = tok_weights[slot_base + s];
        acc += w * down_out[static_cast<size_t>(pair) * hidden + h];
    }
    mlp_out[static_cast<size_t>(tok) * hidden + h] = acc;
}

} // namespace

extern "C" int phonon_nvfp4_mma_tile_test_host(
    const uint8_t* w_codes,
    const uint8_t* w_scales,
    const uint8_t* x_codes,
    const uint8_t* x_scales,
    float* out,
    float alpha
) {
    if (!w_codes || !w_scales || !x_codes || !x_scales || !out) return 1;
    uint8_t *d_wc = nullptr, *d_ws = nullptr, *d_xc = nullptr, *d_xs = nullptr;
    float* d_out = nullptr;
    cudaError_t err = cudaMalloc(&d_wc, 16 * 32);
    if (err == cudaSuccess) err = cudaMalloc(&d_ws, 16 * 4);
    if (err == cudaSuccess) err = cudaMalloc(&d_xc, 8 * 32);
    if (err == cudaSuccess) err = cudaMalloc(&d_xs, 8 * 4);
    if (err == cudaSuccess) err = cudaMalloc(&d_out, 8 * 16 * sizeof(float));

    if (err == cudaSuccess) err = cudaMemcpy(d_wc, w_codes, 16 * 32, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = cudaMemcpy(d_ws, w_scales, 16 * 4, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = cudaMemcpy(d_xc, x_codes, 8 * 32, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = cudaMemcpy(d_xs, x_scales, 8 * 4, cudaMemcpyHostToDevice);

    if (err == cudaSuccess) {
        nvfp4_mma_tile_test_kernel<<<1, 32>>>(d_wc, d_ws, d_xc, d_xs, d_out, alpha);
        err = cudaGetLastError();
    }
    if (err == cudaSuccess) err = cudaDeviceSynchronize();
    if (err == cudaSuccess) err = cudaMemcpy(out, d_out, 8 * 16 * sizeof(float), cudaMemcpyDeviceToHost);

    if (d_wc) cudaFree(d_wc);
    if (d_ws) cudaFree(d_ws);
    if (d_xc) cudaFree(d_xc);
    if (d_xs) cudaFree(d_xs);
    if (d_out) cudaFree(d_out);
    return static_cast<int>(err);
}

extern "C" int phonon_nvfp4_grouped_gemm_dev(
    const uint8_t* act_codes_dev,
    const uint8_t* act_scales_dev,
    const void* groups_dev,
    const void* tiles_dev,
    int num_tiles,
    float* out_dev,
    int n,
    int k16,
    int out_cols,
    void* stream
) {
    if (num_tiles <= 0) return 0;
    if (!act_codes_dev || !act_scales_dev || !groups_dev || !tiles_dev || !out_dev || n <= 0 || k16 <= 0) {
        return 1;
    }
    nvfp4_grouped_gemm_sm120a_kernel<<<num_tiles, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        act_codes_dev,
        act_scales_dev,
        static_cast<const Nvfp4GroupDesc*>(groups_dev),
        static_cast<const Nvfp4TileWork*>(tiles_dev),
        num_tiles,
        out_dev,
        n,
        k16,
        out_cols
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int phonon_nvfp4_quant_grouped_act_dev(
    const float* x_tok_dev,
    const uint32_t* pair_tok_idx_dev,
    const float* pair_input_scale_dev,
    uint8_t* act_codes_dev,
    uint8_t* act_scales_dev,
    int num_pairs,
    int k16,
    void* stream
) {
    if (num_pairs <= 0) return 0;
    if (!x_tok_dev || !pair_tok_idx_dev || !pair_input_scale_dev || !act_codes_dev || !act_scales_dev || k16 <= 0) {
        return 1;
    }
    const int total = num_pairs * k16;
    const int block = 256;
    const int grid = (total + block - 1) / block;
    nvfp4_quant_grouped_act_kernel<<<grid, block, 0, static_cast<cudaStream_t>(stream)>>>(
        x_tok_dev, pair_tok_idx_dev, pair_input_scale_dev, act_codes_dev, act_scales_dev, num_pairs, k16
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int phonon_nvfp4_silu_mul_quant_dev(
    const float* gate_dev,
    const float* up_dev,
    const float* pair_input_scale_dev,
    uint8_t* mid_codes_dev,
    uint8_t* mid_scales_dev,
    int num_pairs,
    int k16,
    void* stream
) {
    if (num_pairs <= 0) return 0;
    if (!gate_dev || !up_dev || !pair_input_scale_dev || !mid_codes_dev || !mid_scales_dev || k16 <= 0) {
        return 1;
    }
    const int total = num_pairs * k16;
    const int block = 256;
    const int grid = (total + block - 1) / block;
    nvfp4_silu_mul_quant_kernel<<<grid, block, 0, static_cast<cudaStream_t>(stream)>>>(
        gate_dev, up_dev, pair_input_scale_dev, mid_codes_dev, mid_scales_dev, num_pairs, k16
    );
    return static_cast<int>(cudaGetLastError());
}


extern "C" int phonon_nvfp4_silu_mul_quant_range_dev(
    const float* gate_dev,
    const float* up_dev,
    const float* pair_input_scale_dev,
    uint8_t* mid_codes_dev,
    uint8_t* mid_scales_dev,
    int pair_offset,
    int num_pairs,
    int k16,
    void* stream
) {
    if (num_pairs <= 0) return 0;
    if (!gate_dev || !up_dev || !pair_input_scale_dev || !mid_codes_dev || !mid_scales_dev || pair_offset < 0 || k16 <= 0) {
        return 1;
    }
    const size_t off_f32 = static_cast<size_t>(pair_offset) * static_cast<size_t>(k16) * 16ULL;
    const size_t off_c = static_cast<size_t>(pair_offset) * static_cast<size_t>(k16) * 8ULL;
    const size_t off_s = static_cast<size_t>(pair_offset) * static_cast<size_t>(k16);
    const int total = num_pairs * k16;
    const int block = 256;
    const int grid = (total + block - 1) / block;
    nvfp4_silu_mul_quant_kernel<<<grid, block, 0, static_cast<cudaStream_t>(stream)>>>(
        gate_dev + off_f32,
        up_dev + off_f32,
        pair_input_scale_dev + pair_offset,
        mid_codes_dev + off_c,
        mid_scales_dev + off_s,
        num_pairs,
        k16
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int phonon_moe_weighted_reduce_dev(
    const float* down_out_dev,
    const uint32_t* tok_pair_slots_dev,
    const float* tok_weights_dev,
    float* mlp_out_dev,
    int num_tokens,
    int top_k,
    int hidden,
    void* stream
) {
    if (num_tokens <= 0) return 0;
    if (!down_out_dev || !tok_pair_slots_dev || !tok_weights_dev || !mlp_out_dev || top_k <= 0 || hidden <= 0) {
        return 1;
    }
    const int total = ((hidden & 3) == 0) ? (num_tokens * (hidden >> 2)) : (num_tokens * hidden);
    const int block = 256;
    const int grid = (total + block - 1) / block;
    launch_pdl(moe_weighted_reduce_kernel, dim3(grid), dim3(block), 0, static_cast<cudaStream_t>(stream),
        down_out_dev, tok_pair_slots_dev, tok_weights_dev, mlp_out_dev, num_tokens, top_k, hidden
    );
    return static_cast<int>(cudaGetLastError());
}

// ============================================================================
// P4: Fused gate+up+SiLU+NVFP4-quant & high-occupancy decode / BM=32 prefill
// ============================================================================

namespace {

struct Nvfp4GateUpDesc {
    const uint8_t* gate_codes;   // [N, k16 * 8] row-major
    const uint8_t* gate_scales;  // [ceil(N/128)*128, out_cols]
    const uint8_t* up_codes;     // [N, k16 * 8] row-major
    const uint8_t* up_scales;    // [ceil(N/128)*128, out_cols]
    uint32_t x_offset;
    uint32_t m_e;
    float alpha_gate;
    float alpha_up;
};

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :
        : "r"(smem_addr), "l"(gmem_ptr)
    );
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

__device__ __forceinline__ void cp_async_wait_all() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

__device__ __forceinline__ void quantize_silu_mul_16(
    const float* g16,
    const float* u16,
    float input_scale,
    uint8_t* dst_codes8,
    uint8_t* dst_scale1
) {
    const float global_scale = (input_scale > 0.0f) ? (1.0f / input_scale) : 1.0f;
    float vals[16];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        float gv = g16[i];
        float s = gv / (1.0f + expf(-gv));
        float v = s * u16[i];
        vals[i] = v;
        float av = fabsf(v);
        if (av > amax) amax = av;
    }
    float s_f = fminf(fmaxf(global_scale * (amax / 6.0f), -448.0f), 448.0f);
    uint8_t s_byte = d_f32_to_e4m3(s_f);
    *dst_scale1 = s_byte;

    float s_val = d_e4m3_to_f32(s_byte);
    float denom = s_val * input_scale;
    float inv = (denom != 0.0f) ? (1.0f / denom) : 0.0f;

    #pragma unroll
    for (int b = 0; b < 8; ++b) {
        float v0 = fminf(fmaxf(vals[2 * b] * inv, -6.0f), 6.0f);
        float v1 = fminf(fmaxf(vals[2 * b + 1] * inv, -6.0f), 6.0f);
        dst_codes8[b] = d_f32x2_to_e2m1x2(v0, v1);
    }
}

__device__ __forceinline__ uint4 ld_global_cs_u4(const void* ptr) {
    uint4 r;
    asm volatile(
        "ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
        : "l"(ptr));
    return r;
}

// 16-lane half-warp parallel SiLU*mul + NVFP4 quant (zero per-thread register arrays).
// Caller guarantees all 16 lanes in the half-warp (tid & 16) are uniformly active.
__device__ __forceinline__ void quantize_silu_mul_16_warp(
    float gv,
    float uv,
    float input_scale,
    int col16,
    unsigned half_mask,
    uint8_t* dst_codes8,
    uint8_t* dst_scale1
) {
    const float v = (gv / (1.0f + expf(-gv))) * uv;
    float amax = fabsf(v);
    amax = fmaxf(amax, __shfl_xor_sync(half_mask, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(half_mask, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(half_mask, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(half_mask, amax, 8));

    const float global_scale = (input_scale > 0.0f) ? (1.0f / input_scale) : 1.0f;
    const float s_f = fminf(fmaxf(global_scale * (amax / 6.0f), -448.0f), 448.0f);
    const uint8_t s_byte = d_f32_to_e4m3(s_f);
    if (col16 == 0) *dst_scale1 = s_byte;

    const float denom = d_e4m3_to_f32(s_byte) * input_scale;
    const float inv = (denom != 0.0f) ? (1.0f / denom) : 0.0f;
    const float qv = fminf(fmaxf(v * inv, -6.0f), 6.0f);
    const float qv_odd = __shfl_down_sync(half_mask, qv, 1);
    if ((col16 & 1) == 0) {
        dst_codes8[col16 >> 1] = d_f32x2_to_e2m1x2(qv, qv_odd);
    }
}

// 4x4 uint32 transpose across a 4-lane quad (lane_t = lane & 3) in 4 SHFL.XOR ops.
// Input: lane_t holds 16 contiguous bytes from row lane_t of a 2-k_tile (64B) block:
//   lane 0: kt0[0..3], lane 1: kt0[4..7], lane 2: kt1[0..3], lane 3: kt1[4..7].
// Output: every lane_t receives {kt0[lane_t], kt0[4+lane_t], kt1[lane_t], kt1[4+lane_t]}.
__device__ __forceinline__ void transpose_4x4_quad(
    uint4 q, int lane_t,
    uint32_t& out0, uint32_t& out1, uint32_t& out2, uint32_t& out3
) {
    // Stage 1: swap across lane_t ^ 1
    const uint32_t send1a = (lane_t & 1) ? q.x : q.y;
    const uint32_t send1b = (lane_t & 1) ? q.z : q.w;
    const uint32_t recv1a = __shfl_xor_sync(0xffffffffu, send1a, 1);
    const uint32_t recv1b = __shfl_xor_sync(0xffffffffu, send1b, 1);
    uint32_t t0 = (lane_t & 1) ? recv1a : q.x;
    uint32_t t1 = (lane_t & 1) ? q.y : recv1a;
    uint32_t t2 = (lane_t & 1) ? recv1b : q.z;
    uint32_t t3 = (lane_t & 1) ? q.w : recv1b;

    // Stage 2: swap across lane_t ^ 2
    const uint32_t send2a = (lane_t & 2) ? t0 : t2;
    const uint32_t send2b = (lane_t & 2) ? t1 : t3;
    const uint32_t recv2a = __shfl_xor_sync(0xffffffffu, send2a, 2);
    const uint32_t recv2b = __shfl_xor_sync(0xffffffffu, send2b, 2);
    out0 = (lane_t & 2) ? recv2a : t0;
    out1 = (lane_t & 2) ? recv2b : t1;
    out2 = (lane_t & 2) ? t2 : recv2a;
    out3 = (lane_t & 2) ? t3 : recv2b;
}

// Decode (m_valid <= 8): Fused gate + up + SiLU*mul + NVFP4 quant.
// 128 threads (4 warps/CTA, Split-K=2 inside CTA) with 128-bit uint4 weight loads + PDL.
// Warps 0..1 = gate (K-halves 0,1), Warps 2..3 = up (K-halves 0,1).
// For inter=512, 8 experts -> 256 CTAs (1,024 warps = 12 warps/SM on 84 SMs, 6/SM on 170 SMs).
__global__ void __launch_bounds__(128) nvfp4_fused_gate_up_silu_quant_decode_kernel(
    const uint8_t* __restrict__ act_gate_codes,
    const uint8_t* __restrict__ act_gate_scales,
    const uint8_t* __restrict__ act_up_codes,
    const uint8_t* __restrict__ act_up_scales,
    const Nvfp4GateUpDesc* __restrict__ groups,
    const Nvfp4TileWork* __restrict__ tiles,
    int num_tiles,
    const float* __restrict__ pair_down_scale,
    uint8_t* __restrict__ mid_codes,
    uint8_t* __restrict__ mid_scales,
    int inter,
    int k16_in,
    int out_cols_in
) {
    const int tile_idx = blockIdx.x;
    if (tile_idx >= num_tiles) return;

    Nvfp4TileWork work;
    if (tiles != nullptr) {
        work = tiles[tile_idx];
    } else {
        const int n_tiles_per_group = (inter + 15) >> 4;
        const int gi = tile_idx / n_tiles_per_group;
        work.group_idx = static_cast<uint16_t>(gi);
        work.m_tile = 0;
        work.n_tile = static_cast<uint16_t>(tile_idx - gi * n_tiles_per_group);
        work._pad = 0;
    }
    const Nvfp4GateUpDesc desc = groups[work.group_idx];

    const int n_base = static_cast<int>(work.n_tile) * 16;
    const int m_base = static_cast<int>(work.m_tile) * 8;
    const int m_valid = min(8, static_cast<int>(desc.m_e) - m_base);
    if (m_valid <= 0) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;   // 0,1 = gate (k_split 0,1); 2,3 = up (k_split 0,1)
    const int is_up = warp_id >> 1;
    const int k_split = warp_id & 1;
    const int lane = tid & 31;
    const int group_id = lane >> 2; // 0..7
    const int lane_t = lane & 3;    // 0..3

    const uint8_t* w_codes = (is_up == 0) ? desc.gate_codes : desc.up_codes;
    const uint8_t* w_scales = (is_up == 0) ? desc.gate_scales : desc.up_scales;
    const uint8_t* act_c = (is_up == 0) ? act_gate_codes : act_up_codes;
    const uint8_t* act_s = (is_up == 0) ? act_gate_scales : act_up_scales;

    const int k2 = k16_in * 8;
    const int k_tiles = k16_in >> 2;
    const int k_half = k_tiles >> 1;
    const int kt_begin = (k_split == 0) ? 0 : k_half;
    const int kt_end = (k_split == 0) ? k_half : k_tiles;

    const uint8_t* w0_base = w_codes + static_cast<size_t>(n_base + group_id) * k2;
    const uint8_t* w1_base = w_codes + static_cast<size_t>(n_base + group_id + 8) * k2;
    const uint8_t* ws_base = w_scales + static_cast<size_t>(n_base + group_id + (lane & 1) * 8) * out_cols_in;

    const bool x_valid = (group_id < m_valid);
    const size_t x_pair = static_cast<size_t>(desc.x_offset) + m_base + (x_valid ? group_id : 0);
    const uint8_t* x_base = act_c + x_pair * k2;
    const uint8_t* xs_base = act_s + x_pair * k16_in;

    const bool can_vec128 = ((k2 & 15) == 0) && (((kt_end - kt_begin) & 1) == 0) && (kt_begin < kt_end);

    // Stage first streaming weight + scale tile before PDL wait on act_quant.
    uint4 w0_pre = make_uint4(0, 0, 0, 0), w1_pre = make_uint4(0, 0, 0, 0);
    if (can_vec128) {
        w0_pre = ld_global_cs_u4(w0_base + kt_begin * 32 + lane_t * 16);
        w1_pre = ld_global_cs_u4(w1_base + kt_begin * 32 + lane_t * 16);
    }

    pdl_wait();

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    if (can_vec128) {
        #pragma unroll 4
        for (int kt = kt_begin; kt < kt_end; kt += 2) {
            uint4 q0 = (kt == kt_begin) ? w0_pre : ld_global_cs_u4(w0_base + kt * 32 + lane_t * 16);
            uint4 q1 = (kt == kt_begin) ? w1_pre : ld_global_cs_u4(w1_base + kt * 32 + lane_t * 16);
            uint32_t sfa0 = *reinterpret_cast<const uint32_t*>(ws_base + kt * 4);
            uint32_t sfa1 = *reinterpret_cast<const uint32_t*>(ws_base + (kt + 1) * 4);

            uint32_t a0_0, a2_0, a0_1, a2_1;
            uint32_t a1_0, a3_0, a1_1, a3_1;
            transpose_4x4_quad(q0, lane_t, a0_0, a2_0, a0_1, a2_1);
            transpose_4x4_quad(q1, lane_t, a1_0, a3_0, a1_1, a3_1);

            uint32_t b0_0 = 0, b1_0 = 0, sfb0 = 0;
            uint32_t b0_1 = 0, b1_1 = 0, sfb1 = 0;
            if (x_valid) {
                const uint32_t* xp0 = reinterpret_cast<const uint32_t*>(x_base + kt * 32);
                const uint32_t* xp1 = reinterpret_cast<const uint32_t*>(x_base + (kt + 1) * 32);
                b0_0 = xp0[lane_t]; b1_0 = xp0[4 + lane_t];
                b0_1 = xp1[lane_t]; b1_1 = xp1[4 + lane_t];
                sfb0 = *reinterpret_cast<const uint32_t*>(xs_base + kt * 4);
                sfb1 = *reinterpret_cast<const uint32_t*>(xs_base + (kt + 1) * 4);
            }
            mma_m16n8k64_nvfp4(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, b0_0, b1_0, sfa0, sfb0);
            mma_m16n8k64_nvfp4(d0, d1, d2, d3, a0_1, a1_1, a2_1, a3_1, b0_1, b1_1, sfa1, sfb1);
        }
    } else {
        #pragma unroll 4
        for (int kt = kt_begin; kt < kt_end; ++kt) {
            const uint32_t* w0p = reinterpret_cast<const uint32_t*>(w0_base + kt * 32);
            const uint32_t* w1p = reinterpret_cast<const uint32_t*>(w1_base + kt * 32);
            uint32_t a0 = w0p[lane_t];
            uint32_t a1 = w1p[lane_t];
            uint32_t a2 = w0p[4 + lane_t];
            uint32_t a3 = w1p[4 + lane_t];
            uint32_t sfa = *reinterpret_cast<const uint32_t*>(ws_base + kt * 4);

            uint32_t b0 = 0, b1 = 0, sfb = 0;
            if (x_valid) {
                const uint32_t* xp = reinterpret_cast<const uint32_t*>(x_base + kt * 32);
                b0 = xp[lane_t];
                b1 = xp[4 + lane_t];
                sfb = *reinterpret_cast<const uint32_t*>(xs_base + kt * 4);
            }
            mma_m16n8k64_nvfp4(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa, sfb);
        }
    }

    __shared__ float s_gate[2][8][16];
    __shared__ float s_up[2][8][16];

    float (*s_dst)[16] = (is_up == 0) ? s_gate[k_split] : s_up[k_split];
    const int m0 = lane_t * 2;
    const int m1 = m0 + 1;
    if (m0 < m_valid) {
        s_dst[m0][group_id] = d0;
        s_dst[m0][group_id + 8] = d2;
    }
    if (m1 < m_valid) {
        s_dst[m1][group_id] = d1;
        s_dst[m1][group_id + 8] = d3;
    }

    __syncthreads();

    {
        const int row = tid >> 4;
        const int col = tid & 15;
        if (row < m_valid) {
            const float gv = (s_gate[0][row][col] + s_gate[1][row][col]) * desc.alpha_gate;
            const float uv = (s_up[0][row][col] + s_up[1][row][col]) * desc.alpha_up;
            const size_t p = static_cast<size_t>(desc.x_offset) + m_base + row;
            const int k16_mid = inter >> 4;
            const int g = static_cast<int>(work.n_tile);
            const unsigned half_mask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
            quantize_silu_mul_16_warp(
                gv,
                uv,
                pair_down_scale[p],
                col,
                half_mask,
                mid_codes + (p * k16_mid + g) * 8,
                mid_scales + (p * k16_mid + g)
            );
        }
    }
    __syncthreads();
    pdl_trigger();
}

// Decode (m_valid <= 8): Direct-register grouped NVFP4 GEMM (BM_N = 32, BN_M = 8, 2 warps/CTA).
// 128-bit uint4 weight loads + zero smem + zero __syncthreads() + PDL.
// For down (N=2048, 8 experts) -> 512 CTAs (1,024 warps = 12/SM on 5080, 6/SM on 5090).
__global__ void __launch_bounds__(64) nvfp4_grouped_gemm_decode_direct_kernel(
    const uint8_t* __restrict__ act_codes,
    const uint8_t* __restrict__ act_scales,
    const Nvfp4GroupDesc* __restrict__ groups,
    const Nvfp4TileWork* __restrict__ tiles,
    int num_tiles,
    float* __restrict__ out,
    int n,
    int k16,
    int out_cols
) {
    const int tile_idx = blockIdx.x;
    if (tile_idx >= num_tiles) return;

    Nvfp4TileWork work;
    if (tiles != nullptr) {
        work = tiles[tile_idx];
    } else {
        const int n_tiles_per_group = (n + 31) >> 5;
        const int gi = tile_idx / n_tiles_per_group;
        work.group_idx = static_cast<uint16_t>(gi);
        work.m_tile = 0;
        work.n_tile = static_cast<uint16_t>(tile_idx - gi * n_tiles_per_group);
        work._pad = 0;
    }
    const Nvfp4GroupDesc desc = groups[work.group_idx];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;   // 0..1
    const int lane = tid & 31;
    const int group_id = lane >> 2; // 0..7
    const int lane_t = lane & 3;    // 0..3

    const int n_base = static_cast<int>(work.n_tile) * 32 + warp_id * 16;
    const bool n_active = (n_base < n);
    const int m_base = static_cast<int>(work.m_tile) * 8;
    const int m_valid = min(8, static_cast<int>(desc.m_e) - m_base);
    if (m_valid <= 0) return;

    const int k2 = k16 * 8;
    const int k_tiles = k16 >> 2;

    const uint8_t* w0_base = desc.w_codes + static_cast<size_t>(n_base + group_id) * k2;
    const uint8_t* w1_base = desc.w_codes + static_cast<size_t>(n_base + group_id + 8) * k2;
    const uint8_t* ws_base = desc.w_scales + static_cast<size_t>(n_base + group_id + (lane & 1) * 8) * out_cols;

    const bool x_valid = (group_id < m_valid);
    const size_t x_pair = static_cast<size_t>(desc.x_offset) + m_base + (x_valid ? group_id : 0);
    const uint8_t* x_base = act_codes + x_pair * k2;
    const uint8_t* xs_base = act_scales + x_pair * k16;

    const bool can_vec128 = n_active && ((k2 & 15) == 0) && ((k_tiles & 1) == 0) && (k_tiles > 0);

    uint4 q0_cur = make_uint4(0, 0, 0, 0), q1_cur = make_uint4(0, 0, 0, 0);
    if (can_vec128) {
        q0_cur = ld_global_cs_u4(w0_base + lane_t * 16);
        q1_cur = ld_global_cs_u4(w1_base + lane_t * 16);
    }

    pdl_wait();

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    if (can_vec128) {
        #pragma unroll
        for (int kt = 0; kt < k_tiles; kt += 2) {
            uint4 q0_nxt, q1_nxt;
            if (kt + 2 < k_tiles) {
                q0_nxt = ld_global_cs_u4(w0_base + (kt + 2) * 32 + lane_t * 16);
                q1_nxt = ld_global_cs_u4(w1_base + (kt + 2) * 32 + lane_t * 16);
            }
            const uint32_t sfa0 = *reinterpret_cast<const uint32_t*>(ws_base + kt * 4);
            const uint32_t sfa1 = *reinterpret_cast<const uint32_t*>(ws_base + (kt + 1) * 4);

            uint32_t a0_0, a2_0, a0_1, a2_1;
            uint32_t a1_0, a3_0, a1_1, a3_1;
            transpose_4x4_quad(q0_cur, lane_t, a0_0, a2_0, a0_1, a2_1);
            transpose_4x4_quad(q1_cur, lane_t, a1_0, a3_0, a1_1, a3_1);

            uint32_t b0_0 = 0, b1_0 = 0, sfb0 = 0;
            uint32_t b0_1 = 0, b1_1 = 0, sfb1 = 0;
            if (x_valid) {
                const uint32_t* xp0 = reinterpret_cast<const uint32_t*>(x_base + kt * 32);
                const uint32_t* xp1 = reinterpret_cast<const uint32_t*>(x_base + (kt + 1) * 32);
                b0_0 = xp0[lane_t]; b1_0 = xp0[4 + lane_t];
                b0_1 = xp1[lane_t]; b1_1 = xp1[4 + lane_t];
                sfb0 = *reinterpret_cast<const uint32_t*>(xs_base + kt * 4);
                sfb1 = *reinterpret_cast<const uint32_t*>(xs_base + (kt + 1) * 4);
            }
            mma_m16n8k64_nvfp4(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, b0_0, b1_0, sfa0, sfb0);
            mma_m16n8k64_nvfp4(d0, d1, d2, d3, a0_1, a1_1, a2_1, a3_1, b0_1, b1_1, sfa1, sfb1);

            q0_cur = q0_nxt;
            q1_cur = q1_nxt;
        }
    } else if (n_active) {
        #pragma unroll 4
        for (int kt = 0; kt < k_tiles; ++kt) {
            const uint32_t* w0p = reinterpret_cast<const uint32_t*>(w0_base + kt * 32);
            const uint32_t* w1p = reinterpret_cast<const uint32_t*>(w1_base + kt * 32);
            uint32_t a0 = w0p[lane_t];
            uint32_t a1 = w1p[lane_t];
            uint32_t a2 = w0p[4 + lane_t];
            uint32_t a3 = w1p[4 + lane_t];
            uint32_t sfa = *reinterpret_cast<const uint32_t*>(ws_base + kt * 4);

            uint32_t b0 = 0, b1 = 0, sfb = 0;
            if (x_valid) {
                const uint32_t* xp = reinterpret_cast<const uint32_t*>(x_base + kt * 32);
                b0 = xp[lane_t];
                b1 = xp[4 + lane_t];
                sfb = *reinterpret_cast<const uint32_t*>(xs_base + kt * 4);
            }
            mma_m16n8k64_nvfp4(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa, sfb);
        }
    }

    if (n_active) {
        const float alpha = desc.alpha;
        const int n0 = n_base + group_id;
        const int n1 = n0 + 8;
        const int m0 = lane_t * 2;
        const int m1 = m0 + 1;
        if (m0 < m_valid) {
            const size_t p0 = static_cast<size_t>(desc.x_offset) + m_base + m0;
            if (n0 < n) out[p0 * n + n0] = d0 * alpha;
            if (n1 < n) out[p0 * n + n1] = d2 * alpha;
        }
        if (m1 < m_valid) {
            const size_t p1 = static_cast<size_t>(desc.x_offset) + m_base + m1;
            if (n0 < n) out[p1 * n + n0] = d1 * alpha;
            if (n1 < n) out[p1 * n + n1] = d3 * alpha;
        }
    }
    __syncthreads();
    pdl_trigger();
}


__device__ __forceinline__ void cp_async_wait_group_1() {
    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
}

// Prefill large-tile (BM_N = 64 gate + 64 up, BN_M = 64, BK = 128, 8 warps/CTA, 3-stage cp.async):
// Fused gate + up + SiLU*mul + NVFP4 quant for Blackwell sm_120a.
// Warps 0..3 compute gate (64 rows x 64 tokens), warps 4..7 compute up (64 rows x 64 tokens).
__global__ void __launch_bounds__(256, 2) nvfp4_fused_gate_up_silu_quant_prefill_64x64_kernel(
    const uint8_t* __restrict__ act_codes,
    const uint8_t* __restrict__ act_scales,
    const Nvfp4GateUpDesc* __restrict__ groups,
    const Nvfp4TileWork* __restrict__ tiles,
    int num_tiles,
    const float* __restrict__ pair_down_scale,
    uint8_t* __restrict__ mid_codes,
    uint8_t* __restrict__ mid_scales,
    int inter,
    int k16_in,
    int out_cols_in
) {
    const int tile_idx = blockIdx.x;
    if (tile_idx >= num_tiles) return;

    const Nvfp4TileWork work = tiles[tile_idx];
    const Nvfp4GateUpDesc desc = groups[work.group_idx];

    const int n_base = static_cast<int>(work.n_tile) * 64;
    const int m_base = static_cast<int>(work.m_tile) * 64;
    const int m_valid = min(64, static_cast<int>(desc.m_e) - m_base);
    if (m_valid <= 0) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;   // 0..3 = gate; 4..7 = up
    const int lane = tid & 31;
    const int group_id = lane >> 2; // 0..7
    const int lane_t = lane & 3;    // 0..3

    const int k2 = k16_in * 8;
    const int k_tiles = k16_in >> 3; // BK = 128 = 8 * 16

    union Smem {
        struct {
            alignas(16) uint8_t w_gate[3][64][64];
            alignas(16) uint8_t w_up[3][64][64];
            alignas(16) uint8_t x[3][64][64];
            alignas(4) uint8_t ws_gate[3][64][8];
            alignas(4) uint8_t ws_up[3][64][8];
            alignas(4) uint8_t xs[3][64][8];
        } kloop;
        struct {
            float gate[64][64];
            float up[64][64];
        } epi;
    };
    __shared__ Smem smem;

    auto load_stage = [&](int kt, int st) {
        const int byte_base = kt * 64;
        const int g_base = kt * 8;
        const int r = tid >> 2;   // 0..63
        const int q = tid & 3;    // 0..3 (16B chunk)

        // 1. W_gate [64, 64] and W_up [64, 64] (1 cp.async each per thread)
        cp_async_cg_16(
            &smem.kloop.w_gate[st][r][q * 16],
            desc.gate_codes + static_cast<size_t>(n_base + r) * k2 + byte_base + q * 16);
        cp_async_cg_16(
            &smem.kloop.w_up[st][r][q * 16],
            desc.up_codes + static_cast<size_t>(n_base + r) * k2 + byte_base + q * 16);

        // 2. X [64, 64]
        if (r < m_valid) {
            const size_t p = static_cast<size_t>(desc.x_offset) + m_base + r;
            cp_async_cg_16(
                &smem.kloop.x[st][r][q * 16],
                act_codes + p * k2 + byte_base + q * 16);
        } else {
            *reinterpret_cast<uint4*>(&smem.kloop.x[st][r][q * 16]) = make_uint4(0, 0, 0, 0);
        }

        // 3. Scales (8B per row = 2x uint32_t)
        if (tid < 64) {
            const uint32_t* src = reinterpret_cast<const uint32_t*>(
                desc.gate_scales + static_cast<size_t>(n_base + tid) * out_cols_in + g_base);
            uint32_t* dst = reinterpret_cast<uint32_t*>(&smem.kloop.ws_gate[st][tid][0]);
            dst[0] = src[0];
            dst[1] = src[1];
        } else if (tid < 128) {
            const int sr = tid - 64;
            const uint32_t* src = reinterpret_cast<const uint32_t*>(
                desc.up_scales + static_cast<size_t>(n_base + sr) * out_cols_in + g_base);
            uint32_t* dst = reinterpret_cast<uint32_t*>(&smem.kloop.ws_up[st][sr][0]);
            dst[0] = src[0];
            dst[1] = src[1];
        } else if (tid < 192) {
            const int m = tid - 128;
            uint32_t s0 = 0, s1 = 0;
            if (m < m_valid) {
                const size_t p = static_cast<size_t>(desc.x_offset) + m_base + m;
                const uint32_t* src = reinterpret_cast<const uint32_t*>(
                    act_scales + p * k16_in + g_base);
                s0 = src[0];
                s1 = src[1];
            }
            uint32_t* dst = reinterpret_cast<uint32_t*>(&smem.kloop.xs[st][m][0]);
            dst[0] = s0;
            dst[1] = s1;
        }
        cp_async_commit();
    };

    float d0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float d1[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float d2[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float d3[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    const bool is_up = (warp_id >= 4);
    const int w_sub = warp_id & 3; // 0..3 (16 rows each)
    const int w_row0 = w_sub * 16 + group_id;
    const int w_row1 = w_row0 + 8;
    const int sf_row = w_sub * 16 + group_id + (lane & 1) * 8;

    const int preload = min(2, k_tiles);
    for (int p = 0; p < preload; ++p) {
        load_stage(p, p);
    }

    int cur = 0;
    for (int kt = 0; kt < k_tiles; ++kt) {
        if (kt + 1 < k_tiles) {
            cp_async_wait_group_1();
        } else {
            cp_async_wait_all();
        }
        __syncthreads();

        if (kt + 2 < k_tiles) {
            int nxt_st = cur + 2;
            if (nxt_st >= 3) nxt_st -= 3;
            load_stage(kt + 2, nxt_st);
        }

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const uint32_t* w0_ptr = reinterpret_cast<const uint32_t*>(
                is_up ? &smem.kloop.w_up[cur][w_row0][ks * 32]
                      : &smem.kloop.w_gate[cur][w_row0][ks * 32]);
            const uint32_t* w1_ptr = reinterpret_cast<const uint32_t*>(
                is_up ? &smem.kloop.w_up[cur][w_row1][ks * 32]
                      : &smem.kloop.w_gate[cur][w_row1][ks * 32]);
            uint32_t a0 = w0_ptr[lane_t];
            uint32_t a1 = w1_ptr[lane_t];
            uint32_t a2 = w0_ptr[4 + lane_t];
            uint32_t a3 = w1_ptr[4 + lane_t];
            uint32_t sfa = *reinterpret_cast<const uint32_t*>(
                is_up ? &smem.kloop.ws_up[cur][sf_row][ks * 4]
                      : &smem.kloop.ws_gate[cur][sf_row][ks * 4]);

            #pragma unroll
            for (int ms = 0; ms < 8; ++ms) {
                const int xm = ms * 8 + group_id;
                const uint32_t* x_ptr = reinterpret_cast<const uint32_t*>(
                    &smem.kloop.x[cur][xm][ks * 32]);
                uint32_t b0 = x_ptr[lane_t];
                uint32_t b1 = x_ptr[4 + lane_t];
                uint32_t sfb = *reinterpret_cast<const uint32_t*>(
                    &smem.kloop.xs[cur][xm][ks * 4]);
                mma_m16n8k64_nvfp4(
                    d0[ms], d1[ms], d2[ms], d3[ms],
                    a0, a1, a2, a3, b0, b1, sfa, sfb);
            }
        }

        cur = (cur == 2) ? 0 : (cur + 1);
    }

    __syncthreads();

    const float alpha = is_up ? desc.alpha_up : desc.alpha_gate;
    float (*s_dst)[64] = is_up ? smem.epi.up : smem.epi.gate;
    const int n0 = w_sub * 16 + group_id;
    const int n1 = n0 + 8;
    #pragma unroll
    for (int ms = 0; ms < 8; ++ms) {
        const int m0 = ms * 8 + lane_t * 2;
        const int m1 = m0 + 1;
        if (m0 < m_valid) {
            s_dst[m0][n0] = d0[ms] * alpha;
            s_dst[m0][n1] = d2[ms] * alpha;
        }
        if (m1 < m_valid) {
            s_dst[m1][n0] = d1[ms] * alpha;
            s_dst[m1][n1] = d3[ms] * alpha;
        }
    }

    __syncthreads();

    // All 256 threads participate: 64 tokens x 4 blocks of 16.
    const int m = tid >> 2;   // 0..63
    const int blk = tid & 3;  // 0..3
    if (m < m_valid) {
        const size_t p = static_cast<size_t>(desc.x_offset) + m_base + m;
        const int k16_mid = inter >> 4;
        const int g = static_cast<int>(work.n_tile) * 4 + blk;
        quantize_silu_mul_16(
            &smem.epi.gate[m][blk * 16],
            &smem.epi.up[m][blk * 16],
            pair_down_scale[p],
            mid_codes + (p * k16_mid + g) * 8,
            mid_scales + (p * k16_mid + g)
        );
    }
}

// Prefill large-tile (BM_N = 128, BN_M = 64, BK = 128, 8 warps/CTA, 3-stage cp.async):
// Grouped NVFP4 GEMM for down_proj on Blackwell sm_120a.
__global__ void __launch_bounds__(256, 2) nvfp4_grouped_gemm_prefill_128x64_kernel(
    const uint8_t* __restrict__ act_codes,
    const uint8_t* __restrict__ act_scales,
    const Nvfp4GroupDesc* __restrict__ groups,
    const Nvfp4TileWork* __restrict__ tiles,
    int num_tiles,
    float* __restrict__ out,
    int n,
    int k16,
    int out_cols
) {
    const int tile_idx = blockIdx.x;
    if (tile_idx >= num_tiles) return;

    const Nvfp4TileWork work = tiles[tile_idx];
    const Nvfp4GroupDesc desc = groups[work.group_idx];

    const int n_base = static_cast<int>(work.n_tile) * 128;
    const int m_base = static_cast<int>(work.m_tile) * 64;
    const int m_valid = min(64, static_cast<int>(desc.m_e) - m_base);
    if (m_valid <= 0) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;   // 0..7
    const int lane = tid & 31;
    const int group_id = lane >> 2; // 0..7
    const int lane_t = lane & 3;    // 0..3

    const int k2 = k16 * 8;
    const int k_tiles = k16 >> 3; // BK = 128

    __shared__ alignas(16) uint8_t s_w[3][128][64];
    __shared__ alignas(16) uint8_t s_x[3][64][64];
    __shared__ alignas(4) uint8_t s_ws[3][128][8];
    __shared__ alignas(4) uint8_t s_xs[3][64][8];

    auto load_stage = [&](int kt, int st) {
        const int byte_base = kt * 64;
        const int g_base = kt * 8;
        const int r0 = tid >> 2;  // 0..63
        const int q = tid & 3;    // 0..3

        // 1. W codes [128, 64] = 512 x 16B (2 cp.async per thread)
        #pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            const int r = iter * 64 + r0;
            const int global_n = n_base + r;
            if (global_n < n) {
                cp_async_cg_16(
                    &s_w[st][r][q * 16],
                    desc.w_codes + static_cast<size_t>(global_n) * k2 + byte_base + q * 16);
            } else {
                *reinterpret_cast<uint4*>(&s_w[st][r][q * 16]) = make_uint4(0, 0, 0, 0);
            }
        }

        // 2. X codes [64, 64] = 256 x 16B (1 cp.async per thread)
        if (r0 < m_valid) {
            const size_t p = static_cast<size_t>(desc.x_offset) + m_base + r0;
            cp_async_cg_16(
                &s_x[st][r0][q * 16],
                act_codes + p * k2 + byte_base + q * 16);
        } else {
            *reinterpret_cast<uint4*>(&s_x[st][r0][q * 16]) = make_uint4(0, 0, 0, 0);
        }

        // 3. W scales [128, 8] (threads 0..127) and X scales [64, 8] (threads 128..191)
        if (tid < 128) {
            const int global_n = n_base + tid;
            uint32_t s0 = 0, s1 = 0;
            if (global_n < n) {
                const uint32_t* src = reinterpret_cast<const uint32_t*>(
                    desc.w_scales + static_cast<size_t>(global_n) * out_cols + g_base);
                s0 = src[0];
                s1 = src[1];
            }
            uint32_t* dst = reinterpret_cast<uint32_t*>(&s_ws[st][tid][0]);
            dst[0] = s0;
            dst[1] = s1;
        } else if (tid < 192) {
            const int m = tid - 128;
            uint32_t s0 = 0, s1 = 0;
            if (m < m_valid) {
                const size_t p = static_cast<size_t>(desc.x_offset) + m_base + m;
                const uint32_t* src = reinterpret_cast<const uint32_t*>(
                    act_scales + p * k16 + g_base);
                s0 = src[0];
                s1 = src[1];
            }
            uint32_t* dst = reinterpret_cast<uint32_t*>(&s_xs[st][m][0]);
            dst[0] = s0;
            dst[1] = s1;
        }
        cp_async_commit();
    };

    float d0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float d1[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float d2[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float d3[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int w_row0 = warp_id * 16 + group_id;
    const int w_row1 = w_row0 + 8;
    const int sf_row = warp_id * 16 + group_id + (lane & 1) * 8;

    const int preload = min(2, k_tiles);
    for (int p = 0; p < preload; ++p) {
        load_stage(p, p);
    }

    int cur = 0;
    for (int kt = 0; kt < k_tiles; ++kt) {
        if (kt + 1 < k_tiles) {
            cp_async_wait_group_1();
        } else {
            cp_async_wait_all();
        }
        __syncthreads();

        if (kt + 2 < k_tiles) {
            int nxt_st = cur + 2;
            if (nxt_st >= 3) nxt_st -= 3;
            load_stage(kt + 2, nxt_st);
        }

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const uint32_t* w0_ptr = reinterpret_cast<const uint32_t*>(&s_w[cur][w_row0][ks * 32]);
            const uint32_t* w1_ptr = reinterpret_cast<const uint32_t*>(&s_w[cur][w_row1][ks * 32]);
            uint32_t a0 = w0_ptr[lane_t];
            uint32_t a1 = w1_ptr[lane_t];
            uint32_t a2 = w0_ptr[4 + lane_t];
            uint32_t a3 = w1_ptr[4 + lane_t];
            uint32_t sfa = *reinterpret_cast<const uint32_t*>(&s_ws[cur][sf_row][ks * 4]);

            #pragma unroll
            for (int ms = 0; ms < 8; ++ms) {
                const int xm = ms * 8 + group_id;
                const uint32_t* x_ptr = reinterpret_cast<const uint32_t*>(&s_x[cur][xm][ks * 32]);
                uint32_t b0 = x_ptr[lane_t];
                uint32_t b1 = x_ptr[4 + lane_t];
                uint32_t sfb = *reinterpret_cast<const uint32_t*>(&s_xs[cur][xm][ks * 4]);
                mma_m16n8k64_nvfp4(
                    d0[ms], d1[ms], d2[ms], d3[ms],
                    a0, a1, a2, a3, b0, b1, sfa, sfb);
            }
        }

        cur = (cur == 2) ? 0 : (cur + 1);
    }

    const float alpha = desc.alpha;
    const int n0 = n_base + warp_id * 16 + group_id;
    const int n1 = n0 + 8;
    #pragma unroll
    for (int ms = 0; ms < 8; ++ms) {
        const int m0 = ms * 8 + lane_t * 2;
        const int m1 = m0 + 1;
        if (m0 < m_valid) {
            const size_t p0 = static_cast<size_t>(desc.x_offset) + m_base + m0;
            if (n0 < n) out[p0 * n + n0] = d0[ms] * alpha;
            if (n1 < n) out[p0 * n + n1] = d2[ms] * alpha;
        }
        if (m1 < m_valid) {
            const size_t p1 = static_cast<size_t>(desc.x_offset) + m_base + m1;
            if (n0 < n) out[p1 * n + n0] = d1[ms] * alpha;
            if (n1 < n) out[p1 * n + n1] = d3[ms] * alpha;
        }
    }
}

// Prefill (BM_N = 32, BN_M = 32, 4 warps/CTA, 2-stage cp.async double-buffered):
// Fused gate + up + SiLU*mul + NVFP4 quant when act_gate == act_up.
// Warps 0..1 compute gate (32 rows x 32 tokens), warps 2..3 compute up (32 rows x 32 tokens).
__global__ void __launch_bounds__(128) nvfp4_fused_gate_up_silu_quant_prefill_kernel(
    const uint8_t* __restrict__ act_codes,
    const uint8_t* __restrict__ act_scales,
    const Nvfp4GateUpDesc* __restrict__ groups,
    const Nvfp4TileWork* __restrict__ tiles,
    int num_tiles,
    const float* __restrict__ pair_down_scale,
    uint8_t* __restrict__ mid_codes,
    uint8_t* __restrict__ mid_scales,
    int inter,
    int k16_in,
    int out_cols_in
) {
    const int tile_idx = blockIdx.x;
    if (tile_idx >= num_tiles) return;

    const Nvfp4TileWork work = tiles[tile_idx];
    const Nvfp4GateUpDesc desc = groups[work.group_idx];

    const int n_base = static_cast<int>(work.n_tile) * 32;
    const int m_base = static_cast<int>(work.m_tile) * 32;
    const int m_valid = min(32, static_cast<int>(desc.m_e) - m_base);
    if (m_valid <= 0) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;   // 0,1 = gate; 2,3 = up
    const int lane = tid & 31;
    const int group_id = lane >> 2; // 0..7
    const int lane_t = lane & 3;    // 0..3

    const int k2 = k16_in * 8;
    const int k_tiles = k16_in >> 2;

    union Smem {
        struct {
            alignas(16) uint8_t w_gate[2][32][32];
            alignas(16) uint8_t w_up[2][32][32];
            alignas(16) uint8_t x[2][32][32];
            alignas(4) uint8_t ws_gate[2][32][4];
            alignas(4) uint8_t ws_up[2][32][4];
            alignas(4) uint8_t xs[2][32][4];
        } kloop;
        struct {
            float gate[32][32];
            float up[32][32];
        } epi;
    };
    __shared__ Smem smem;

    auto load_stage = [&](int kt, int st) {
        const int byte_base = kt * 32;
        const int g_base = kt * 4;
        // 1. W_gate (threads 0..63) and W_up (threads 64..127), 16B each via cp.async
        if (tid < 64) {
            const int r = tid >> 1;
            const int half = tid & 1;
            const uint8_t* src = desc.gate_codes + static_cast<size_t>(n_base + r) * k2 + byte_base + half * 16;
            cp_async_cg_16(&smem.kloop.w_gate[st][r][half * 16], src);
        } else {
            const int t2 = tid - 64;
            const int r = t2 >> 1;
            const int half = t2 & 1;
            const uint8_t* src = desc.up_codes + static_cast<size_t>(n_base + r) * k2 + byte_base + half * 16;
            cp_async_cg_16(&smem.kloop.w_up[st][r][half * 16], src);
        }
        // 2. X codes (threads 0..63, 16B each)
        if (tid < 64) {
            const int m = tid >> 1;
            const int half = tid & 1;
            if (m < m_valid) {
                const size_t p = static_cast<size_t>(desc.x_offset) + m_base + m;
                const uint8_t* src = act_codes + p * k2 + byte_base + half * 16;
                cp_async_cg_16(&smem.kloop.x[st][m][half * 16], src);
            } else {
                *reinterpret_cast<uint4*>(&smem.kloop.x[st][m][half * 16]) = make_uint4(0, 0, 0, 0);
            }
        }
        // 3. Scales (96 threads: 0..31 ws_gate, 32..63 ws_up, 64..95 xs)
        if (tid < 32) {
            const uint8_t* src = desc.gate_scales + static_cast<size_t>(n_base + tid) * out_cols_in + g_base;
            *reinterpret_cast<uint32_t*>(&smem.kloop.ws_gate[st][tid][0]) = *reinterpret_cast<const uint32_t*>(src);
        } else if (tid < 64) {
            const int r = tid - 32;
            const uint8_t* src = desc.up_scales + static_cast<size_t>(n_base + r) * out_cols_in + g_base;
            *reinterpret_cast<uint32_t*>(&smem.kloop.ws_up[st][r][0]) = *reinterpret_cast<const uint32_t*>(src);
        } else if (tid < 96) {
            const int m = tid - 64;
            uint32_t sv = 0;
            if (m < m_valid) {
                const size_t p = static_cast<size_t>(desc.x_offset) + m_base + m;
                sv = *reinterpret_cast<const uint32_t*>(act_scales + p * k16_in + g_base);
            }
            *reinterpret_cast<uint32_t*>(&smem.kloop.xs[st][m][0]) = sv;
        }
        cp_async_commit();
    };

    float d0[4] = {0, 0, 0, 0};
    float d1[4] = {0, 0, 0, 0};
    float d2[4] = {0, 0, 0, 0};
    float d3[4] = {0, 0, 0, 0};

    const bool is_up = (warp_id >= 2);
    const int w_sub = warp_id & 1; // 0 or 1 (16 rows each)
    const int w_row0 = w_sub * 16 + group_id;
    const int w_row1 = w_row0 + 8;
    const int sf_row = w_sub * 16 + group_id + (lane & 1) * 8;

    load_stage(0, 0);
    cp_async_wait_all();
    __syncthreads();

    for (int kt = 0; kt < k_tiles; ++kt) {
        const int cur = kt & 1;
        const int nxt = cur ^ 1;
        if (kt + 1 < k_tiles) {
            load_stage(kt + 1, nxt);
        }

        const uint32_t* w0_ptr = reinterpret_cast<const uint32_t*>(
            is_up ? smem.kloop.w_up[cur][w_row0] : smem.kloop.w_gate[cur][w_row0]);
        const uint32_t* w1_ptr = reinterpret_cast<const uint32_t*>(
            is_up ? smem.kloop.w_up[cur][w_row1] : smem.kloop.w_gate[cur][w_row1]);
        uint32_t a0 = w0_ptr[lane_t];
        uint32_t a1 = w1_ptr[lane_t];
        uint32_t a2 = w0_ptr[4 + lane_t];
        uint32_t a3 = w1_ptr[4 + lane_t];
        uint32_t sfa = *reinterpret_cast<const uint32_t*>(
            is_up ? smem.kloop.ws_up[cur][sf_row] : smem.kloop.ws_gate[cur][sf_row]);

        #pragma unroll
        for (int ms = 0; ms < 4; ++ms) {
            const int xm = ms * 8 + group_id;
            const uint32_t* x_ptr = reinterpret_cast<const uint32_t*>(smem.kloop.x[cur][xm]);
            uint32_t b0 = x_ptr[lane_t];
            uint32_t b1 = x_ptr[4 + lane_t];
            uint32_t sfb = *reinterpret_cast<const uint32_t*>(smem.kloop.xs[cur][xm]);
            mma_m16n8k64_nvfp4(d0[ms], d1[ms], d2[ms], d3[ms], a0, a1, a2, a3, b0, b1, sfa, sfb);
        }

        if (kt + 1 < k_tiles) {
            cp_async_wait_all();
            __syncthreads();
        }
    }

    __syncthreads(); // Ensure K-loop smem reads complete before reusing smem.epi

    const float alpha = is_up ? desc.alpha_up : desc.alpha_gate;
    float (*s_dst)[32] = is_up ? smem.epi.up : smem.epi.gate;
    const int n0 = w_sub * 16 + group_id;
    const int n1 = n0 + 8;
    #pragma unroll
    for (int ms = 0; ms < 4; ++ms) {
        const int m0 = ms * 8 + lane_t * 2;
        const int m1 = m0 + 1;
        if (m0 < m_valid) {
            s_dst[m0][n0] = d0[ms] * alpha;
            s_dst[m0][n1] = d2[ms] * alpha;
        }
        if (m1 < m_valid) {
            s_dst[m1][n0] = d1[ms] * alpha;
            s_dst[m1][n1] = d3[ms] * alpha;
        }
    }

    __syncthreads();

    if (tid < 64) {
        const int m = tid >> 1;   // 0..31
        const int blk = tid & 1;  // 0 or 1 (16-elem block)
        if (m < m_valid) {
            const size_t p = static_cast<size_t>(desc.x_offset) + m_base + m;
            const int k16_mid = inter >> 4;
            const int g = static_cast<int>(work.n_tile) * 2 + blk;
            quantize_silu_mul_16(
                &smem.epi.gate[m][blk * 16],
                &smem.epi.up[m][blk * 16],
                pair_down_scale[p],
                mid_codes + (p * k16_mid + g) * 8,
                mid_scales + (p * k16_mid + g)
            );
        }
    }
}

// Prefill (BM_N = 64, BN_M = 32, 4 warps/CTA, 2-stage cp.async double-buffered):
// Grouped NVFP4 GEMM (4x weight reuse vs BN_M = 8). Used for down_proj (and fallback gate/up).
__global__ void __launch_bounds__(128) nvfp4_grouped_gemm_prefill_bm32_kernel(
    const uint8_t* __restrict__ act_codes,
    const uint8_t* __restrict__ act_scales,
    const Nvfp4GroupDesc* __restrict__ groups,
    const Nvfp4TileWork* __restrict__ tiles,
    int num_tiles,
    float* __restrict__ out,
    int n,
    int k16,
    int out_cols
) {
    const int tile_idx = blockIdx.x;
    if (tile_idx >= num_tiles) return;

    const Nvfp4TileWork work = tiles[tile_idx];
    const Nvfp4GroupDesc desc = groups[work.group_idx];

    const int n_base = static_cast<int>(work.n_tile) * 64;
    const int m_base = static_cast<int>(work.m_tile) * 32;
    const int m_valid = min(32, static_cast<int>(desc.m_e) - m_base);
    if (m_valid <= 0) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;   // 0..3
    const int lane = tid & 31;
    const int group_id = lane >> 2; // 0..7
    const int lane_t = lane & 3;    // 0..3

    const int k2 = k16 * 8;
    const int k_tiles = k16 >> 2;

    __shared__ alignas(16) uint8_t s_w[2][64][32];
    __shared__ alignas(16) uint8_t s_x[2][32][32];
    __shared__ alignas(4) uint8_t s_ws[2][64][4];
    __shared__ alignas(4) uint8_t s_xs[2][32][4];

    auto load_stage = [&](int kt, int st) {
        const int byte_base = kt * 32;
        const int g_base = kt * 4;
        // 1. W codes [64, 32] = 128 x 16B (1 cp.async per thread)
        {
            const int r = tid >> 1;
            const int half = tid & 1;
            const int global_n = n_base + r;
            if (global_n < n) {
                const uint8_t* src = desc.w_codes + static_cast<size_t>(global_n) * k2 + byte_base + half * 16;
                cp_async_cg_16(&s_w[st][r][half * 16], src);
            } else {
                *reinterpret_cast<uint4*>(&s_w[st][r][half * 16]) = make_uint4(0, 0, 0, 0);
            }
        }
        // 2. X codes [32, 32] = 64 x 16B (threads 0..63)
        if (tid < 64) {
            const int m = tid >> 1;
            const int half = tid & 1;
            if (m < m_valid) {
                const size_t p = static_cast<size_t>(desc.x_offset) + m_base + m;
                const uint8_t* src = act_codes + p * k2 + byte_base + half * 16;
                cp_async_cg_16(&s_x[st][m][half * 16], src);
            } else {
                *reinterpret_cast<uint4*>(&s_x[st][m][half * 16]) = make_uint4(0, 0, 0, 0);
            }
        }
        // 3. W scales [64, 4] (threads 0..63) and X scales [32, 4] (threads 64..95)
        if (tid < 64) {
            const int global_n = n_base + tid;
            uint32_t sv = 0;
            if (global_n < n) {
                sv = *reinterpret_cast<const uint32_t*>(
                    desc.w_scales + static_cast<size_t>(global_n) * out_cols + g_base);
            }
            *reinterpret_cast<uint32_t*>(&s_ws[st][tid][0]) = sv;
        } else if (tid < 96) {
            const int m = tid - 64;
            uint32_t sv = 0;
            if (m < m_valid) {
                const size_t p = static_cast<size_t>(desc.x_offset) + m_base + m;
                sv = *reinterpret_cast<const uint32_t*>(act_scales + p * k16 + g_base);
            }
            *reinterpret_cast<uint32_t*>(&s_xs[st][m][0]) = sv;
        }
        cp_async_commit();
    };

    float d0[4] = {0, 0, 0, 0};
    float d1[4] = {0, 0, 0, 0};
    float d2[4] = {0, 0, 0, 0};
    float d3[4] = {0, 0, 0, 0};

    const int w_row0 = warp_id * 16 + group_id;
    const int w_row1 = w_row0 + 8;
    const int sf_row = warp_id * 16 + group_id + (lane & 1) * 8;

    load_stage(0, 0);
    cp_async_wait_all();
    __syncthreads();

    for (int kt = 0; kt < k_tiles; ++kt) {
        const int cur = kt & 1;
        const int nxt = cur ^ 1;
        if (kt + 1 < k_tiles) {
            load_stage(kt + 1, nxt);
        }

        const uint32_t* w0_ptr = reinterpret_cast<const uint32_t*>(s_w[cur][w_row0]);
        const uint32_t* w1_ptr = reinterpret_cast<const uint32_t*>(s_w[cur][w_row1]);
        uint32_t a0 = w0_ptr[lane_t];
        uint32_t a1 = w1_ptr[lane_t];
        uint32_t a2 = w0_ptr[4 + lane_t];
        uint32_t a3 = w1_ptr[4 + lane_t];
        uint32_t sfa = *reinterpret_cast<const uint32_t*>(s_ws[cur][sf_row]);

        #pragma unroll
        for (int ms = 0; ms < 4; ++ms) {
            const int xm = ms * 8 + group_id;
            const uint32_t* x_ptr = reinterpret_cast<const uint32_t*>(s_x[cur][xm]);
            uint32_t b0 = x_ptr[lane_t];
            uint32_t b1 = x_ptr[4 + lane_t];
            uint32_t sfb = *reinterpret_cast<const uint32_t*>(s_xs[cur][xm]);
            mma_m16n8k64_nvfp4(d0[ms], d1[ms], d2[ms], d3[ms], a0, a1, a2, a3, b0, b1, sfa, sfb);
        }

        if (kt + 1 < k_tiles) {
            cp_async_wait_all();
            __syncthreads();
        }
    }

    const float alpha = desc.alpha;
    const int n0 = n_base + warp_id * 16 + group_id;
    const int n1 = n0 + 8;
    #pragma unroll
    for (int ms = 0; ms < 4; ++ms) {
        const int m0 = ms * 8 + lane_t * 2;
        const int m1 = m0 + 1;
        if (m0 < m_valid) {
            const size_t p0 = static_cast<size_t>(desc.x_offset) + m_base + m0;
            if (n0 < n) out[p0 * n + n0] = d0[ms] * alpha;
            if (n1 < n) out[p0 * n + n1] = d2[ms] * alpha;
        }
        if (m1 < m_valid) {
            const size_t p1 = static_cast<size_t>(desc.x_offset) + m_base + m1;
            if (n0 < n) out[p1 * n + n0] = d1[ms] * alpha;
            if (n1 < n) out[p1 * n + n1] = d3[ms] * alpha;
        }
    }
}

} // namespace

extern "C" int phonon_nvfp4_fused_gate_up_silu_quant_decode_dev(
    const uint8_t* act_gate_codes_dev,
    const uint8_t* act_gate_scales_dev,
    const uint8_t* act_up_codes_dev,
    const uint8_t* act_up_scales_dev,
    const void* groups_dev,
    const void* tiles_dev,
    int num_tiles,
    const float* pair_down_scale_dev,
    uint8_t* mid_codes_dev,
    uint8_t* mid_scales_dev,
    int inter,
    int k16_in,
    int out_cols_in,
    void* stream
) {
    if (num_tiles <= 0) return 0;
    launch_pdl(
        nvfp4_fused_gate_up_silu_quant_decode_kernel,
        dim3(num_tiles),
        dim3(128),
        0,
        static_cast<cudaStream_t>(stream),
        act_gate_codes_dev,
        act_gate_scales_dev,
        act_up_codes_dev,
        act_up_scales_dev,
        static_cast<const Nvfp4GateUpDesc*>(groups_dev),
        static_cast<const Nvfp4TileWork*>(tiles_dev),
        num_tiles,
        pair_down_scale_dev,
        mid_codes_dev,
        mid_scales_dev,
        inter,
        k16_in,
        out_cols_in
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int phonon_nvfp4_grouped_gemm_decode_direct_dev(
    const uint8_t* act_codes_dev,
    const uint8_t* act_scales_dev,
    const void* groups_dev,
    const void* tiles_dev,
    int num_tiles,
    float* out_dev,
    int n,
    int k16,
    int out_cols,
    void* stream
) {
    if (num_tiles <= 0) return 0;
    launch_pdl(
        nvfp4_grouped_gemm_decode_direct_kernel,
        dim3(num_tiles),
        dim3(64),
        0,
        static_cast<cudaStream_t>(stream),
        act_codes_dev,
        act_scales_dev,
        static_cast<const Nvfp4GroupDesc*>(groups_dev),
        static_cast<const Nvfp4TileWork*>(tiles_dev),
        num_tiles,
        out_dev,
        n,
        k16,
        out_cols
    );
    return static_cast<int>(cudaGetLastError());
}


extern "C" int phonon_nvfp4_fused_gate_up_silu_quant_prefill_64x64_dev(
    const uint8_t* act_codes_dev,
    const uint8_t* act_scales_dev,
    const void* groups_dev,
    const void* tiles_dev,
    int num_tiles,
    const float* pair_down_scale_dev,
    uint8_t* mid_codes_dev,
    uint8_t* mid_scales_dev,
    int inter,
    int k16_in,
    int out_cols_in,
    void* stream
) {
    if (num_tiles <= 0) return 0;
    nvfp4_fused_gate_up_silu_quant_prefill_64x64_kernel<<<num_tiles, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        act_codes_dev,
        act_scales_dev,
        static_cast<const Nvfp4GateUpDesc*>(groups_dev),
        static_cast<const Nvfp4TileWork*>(tiles_dev),
        num_tiles,
        pair_down_scale_dev,
        mid_codes_dev,
        mid_scales_dev,
        inter,
        k16_in,
        out_cols_in
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int phonon_nvfp4_grouped_gemm_prefill_128x64_dev(
    const uint8_t* act_codes_dev,
    const uint8_t* act_scales_dev,
    const void* groups_dev,
    const void* tiles_dev,
    int num_tiles,
    float* out_dev,
    int n,
    int k16,
    int out_cols,
    void* stream
) {
    if (num_tiles <= 0) return 0;
    nvfp4_grouped_gemm_prefill_128x64_kernel<<<num_tiles, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        act_codes_dev,
        act_scales_dev,
        static_cast<const Nvfp4GroupDesc*>(groups_dev),
        static_cast<const Nvfp4TileWork*>(tiles_dev),
        num_tiles,
        out_dev,
        n,
        k16,
        out_cols
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int phonon_nvfp4_fused_gate_up_silu_quant_prefill_dev(
    const uint8_t* act_codes_dev,
    const uint8_t* act_scales_dev,
    const void* groups_dev,
    const void* tiles_dev,
    int num_tiles,
    const float* pair_down_scale_dev,
    uint8_t* mid_codes_dev,
    uint8_t* mid_scales_dev,
    int inter,
    int k16_in,
    int out_cols_in,
    void* stream
) {
    if (num_tiles <= 0) return 0;
    nvfp4_fused_gate_up_silu_quant_prefill_kernel<<<num_tiles, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        act_codes_dev,
        act_scales_dev,
        static_cast<const Nvfp4GateUpDesc*>(groups_dev),
        static_cast<const Nvfp4TileWork*>(tiles_dev),
        num_tiles,
        pair_down_scale_dev,
        mid_codes_dev,
        mid_scales_dev,
        inter,
        k16_in,
        out_cols_in
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int phonon_nvfp4_grouped_gemm_prefill_bm32_dev(
    const uint8_t* act_codes_dev,
    const uint8_t* act_scales_dev,
    const void* groups_dev,
    const void* tiles_dev,
    int num_tiles,
    float* out_dev,
    int n,
    int k16,
    int out_cols,
    void* stream
) {
    if (num_tiles <= 0) return 0;
    nvfp4_grouped_gemm_prefill_bm32_kernel<<<num_tiles, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        act_codes_dev,
        act_scales_dev,
        static_cast<const Nvfp4GroupDesc*>(groups_dev),
        static_cast<const Nvfp4TileWork*>(tiles_dev),
        num_tiles,
        out_dev,
        n,
        k16,
        out_cols
    );
    return static_cast<int>(cudaGetLastError());
}

// ============================================================================
// Device-side MoE decode planner + indirect decode kernels (T <= 8, 0 syncs)
// ============================================================================

struct Nvfp4ExpertMeta {
    float gate_in_scale;
    float gate_alpha;
    float up_in_scale;
    float up_alpha;
    float down_in_scale;
    float down_alpha;
};

struct Nvfp4SlotOffsets {
    uint32_t gate_codes_off;
    uint32_t gate_scales_off;
    uint32_t up_codes_off;
    uint32_t up_scales_off;
    uint32_t down_codes_off;
    uint32_t down_scales_off;
};

namespace {

__global__ void moe_plan_decode_kernel(
    const uint32_t* __restrict__ routed_ids,         // [num_tokens, top_k]
    const uint64_t* __restrict__ expert_ptrs,        // [num_experts] (0 = off-GPU / skipped)
    const Nvfp4ExpertMeta* __restrict__ expert_meta, // [num_experts]
    Nvfp4SlotOffsets offs,
    uint32_t* __restrict__ hit_counts,               // optional [num_experts]
    uint32_t* __restrict__ num_groups_out,           // [1]
    uint32_t* __restrict__ num_pairs_out,            // [1]
    Nvfp4GateUpDesc* __restrict__ gate_up_descs,     // [max_pairs]
    Nvfp4GroupDesc* __restrict__ down_descs,         // [max_pairs]
    uint32_t* __restrict__ pair_tok_idx,             // [max_pairs]
    float* __restrict__ pair_gate_in_scale,          // [max_pairs]
    float* __restrict__ pair_up_in_scale,            // [max_pairs]
    float* __restrict__ pair_down_in_scale,          // [max_pairs]
    uint32_t* __restrict__ tok_pair_slots,           // [num_tokens * top_k]
    int num_tokens,
    int top_k,
    int num_experts
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;

    const int total_pairs = num_tokens * top_k;
    int group_eid[64];
    int group_count[64];
    int pair_group[64];
    int pair_pos_in_group[64];
    int n_groups = 0;

    for (int p = 0; p < total_pairs; ++p) {
        const uint32_t eid = routed_ids[p];
        if (hit_counts != nullptr && eid < static_cast<uint32_t>(num_experts)) {
            atomicAdd(&hit_counts[eid], 1u);
        }
        const uint64_t base_u64 = (eid < static_cast<uint32_t>(num_experts)) ? expert_ptrs[eid] : 0ull;
        if (base_u64 == 0ull) {
            pair_group[p] = -1;
            tok_pair_slots[p] = 0xFFFFFFFFu;
            continue;
        }
        int g = -1;
        for (int i = 0; i < n_groups; ++i) {
            if (group_eid[i] == static_cast<int>(eid)) {
                g = i;
                break;
            }
        }
        if (g < 0) {
            g = n_groups++;
            group_eid[g] = static_cast<int>(eid);
            group_count[g] = 0;
        }
        pair_group[p] = g;
        pair_pos_in_group[p] = group_count[g]++;
    }

    int group_off[64];
    int cur = 0;
    for (int g = 0; g < n_groups; ++g) {
        group_off[g] = cur;
        const int eid = group_eid[g];
        const uint8_t* base = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(expert_ptrs[eid]));
        const Nvfp4ExpertMeta m = expert_meta[eid];

        Nvfp4GateUpDesc gd;
        gd.gate_codes  = base + offs.gate_codes_off;
        gd.gate_scales = base + offs.gate_scales_off;
        gd.up_codes    = base + offs.up_codes_off;
        gd.up_scales   = base + offs.up_scales_off;
        gd.x_offset    = static_cast<uint32_t>(cur);
        gd.m_e         = static_cast<uint32_t>(group_count[g]);
        gd.alpha_gate  = m.gate_alpha;
        gd.alpha_up    = m.up_alpha;
        gate_up_descs[g] = gd;

        Nvfp4GroupDesc dd;
        dd.w_codes  = base + offs.down_codes_off;
        dd.w_scales = base + offs.down_scales_off;
        dd.x_offset = static_cast<uint32_t>(cur);
        dd.m_e      = static_cast<uint32_t>(group_count[g]);
        dd.alpha    = m.down_alpha;
        dd._pad     = 0;
        down_descs[g] = dd;

        cur += group_count[g];
    }

    for (int p = 0; p < total_pairs; ++p) {
        const int g = pair_group[p];
        if (g < 0) continue;
        const int dst = group_off[g] + pair_pos_in_group[p];
        const int tok = p / top_k;
        const int eid = group_eid[g];
        const Nvfp4ExpertMeta m = expert_meta[eid];
        pair_tok_idx[dst] = static_cast<uint32_t>(tok);
        pair_gate_in_scale[dst] = m.gate_in_scale;
        pair_up_in_scale[dst]   = m.up_in_scale;
        pair_down_in_scale[dst] = m.down_in_scale;
        tok_pair_slots[p] = static_cast<uint32_t>(dst);
    }

    *num_groups_out = static_cast<uint32_t>(n_groups);
    *num_pairs_out  = static_cast<uint32_t>(cur);
}

__global__ void nvfp4_quant_grouped_act_pair_indirect_kernel(
    const float* __restrict__ x_tok,
    const uint32_t* __restrict__ pair_tok_idx,
    const float* __restrict__ pair_gate_in_scale,
    const float* __restrict__ pair_up_in_scale,
    const uint32_t* __restrict__ num_pairs_dev,
    uint8_t* __restrict__ gate_codes,
    uint8_t* __restrict__ gate_scales,
    uint8_t* __restrict__ up_codes,
    uint8_t* __restrict__ up_scales,
    int k16
) {
    const int num_pairs = static_cast<int>(*num_pairs_dev);
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total_groups = num_pairs * k16;
    if (idx >= total_groups) return;

    const int pair = idx / k16;
    const int g = idx % k16;
    const uint32_t tok = pair_tok_idx[pair];

    const float4* src4 = reinterpret_cast<const float4*>(x_tok + (static_cast<size_t>(tok) * k16 + g) * 16);
    float4 v0 = src4[0], v1 = src4[1], v2 = src4[2], v3 = src4[3];
    float vals[16] = {
        v0.x, v0.y, v0.z, v0.w,
        v1.x, v1.y, v1.z, v1.w,
        v2.x, v2.y, v2.z, v2.w,
        v3.x, v3.y, v3.z, v3.w
    };
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        amax = fmaxf(amax, fabsf(vals[i]));
    }

    const size_t dst_off = static_cast<size_t>(pair) * k16 + g;

    // Gate quantization
    const float g_in_scale = pair_gate_in_scale[pair];
    const float g_gs = (g_in_scale > 0.0f) ? (1.0f / g_in_scale) : 1.0f;
    const uint8_t gs_byte = d_f32_to_e4m3(fminf(fmaxf(g_gs * (amax / 6.0f), -448.0f), 448.0f));
    gate_scales[dst_off] = gs_byte;
    const float g_denom = d_e4m3_to_f32(gs_byte) * g_in_scale;
    const float g_inv = (g_denom != 0.0f) ? (1.0f / g_denom) : 0.0f;

    uint8_t gp[8];
    #pragma unroll
    for (int b = 0; b < 8; ++b) {
        gp[b] = d_f32x2_to_e2m1x2(
            fminf(fmaxf(vals[2 * b] * g_inv, -6.0f), 6.0f),
            fminf(fmaxf(vals[2 * b + 1] * g_inv, -6.0f), 6.0f)
        );
    }
    uint2 gout8;
    gout8.x = static_cast<uint32_t>(gp[0]) | (static_cast<uint32_t>(gp[1]) << 8)
            | (static_cast<uint32_t>(gp[2]) << 16) | (static_cast<uint32_t>(gp[3]) << 24);
    gout8.y = static_cast<uint32_t>(gp[4]) | (static_cast<uint32_t>(gp[5]) << 8)
            | (static_cast<uint32_t>(gp[6]) << 16) | (static_cast<uint32_t>(gp[7]) << 24);
    *reinterpret_cast<uint2*>(gate_codes + dst_off * 8) = gout8;

    // Up quantization (skip redundant write when caller aliases up_codes == gate_codes)
    if (up_codes != nullptr && up_codes != gate_codes) {
    const float u_in_scale = pair_up_in_scale[pair];
    if (u_in_scale == g_in_scale) {
        up_scales[dst_off] = gs_byte;
        *reinterpret_cast<uint2*>(up_codes + dst_off * 8) = gout8;
    } else {
        const float u_gs = (u_in_scale > 0.0f) ? (1.0f / u_in_scale) : 1.0f;
        const uint8_t us_byte = d_f32_to_e4m3(fminf(fmaxf(u_gs * (amax / 6.0f), -448.0f), 448.0f));
        up_scales[dst_off] = us_byte;
        const float u_denom = d_e4m3_to_f32(us_byte) * u_in_scale;
        const float u_inv = (u_denom != 0.0f) ? (1.0f / u_denom) : 0.0f;

        uint8_t up[8];
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            up[b] = d_f32x2_to_e2m1x2(
                fminf(fmaxf(vals[2 * b] * u_inv, -6.0f), 6.0f),
                fminf(fmaxf(vals[2 * b + 1] * u_inv, -6.0f), 6.0f)
            );
        }
        uint2 uout8;
        uout8.x = static_cast<uint32_t>(up[0]) | (static_cast<uint32_t>(up[1]) << 8)
                | (static_cast<uint32_t>(up[2]) << 16) | (static_cast<uint32_t>(up[3]) << 24);
        uout8.y = static_cast<uint32_t>(up[4]) | (static_cast<uint32_t>(up[5]) << 8)
                | (static_cast<uint32_t>(up[6]) << 16) | (static_cast<uint32_t>(up[7]) << 24);
        *reinterpret_cast<uint2*>(up_codes + dst_off * 8) = uout8;
    }
    }
    pdl_trigger();
}

__global__ void __launch_bounds__(128) nvfp4_fused_gate_up_silu_quant_decode_indirect_kernel(
    const uint8_t* __restrict__ act_gate_codes,
    const uint8_t* __restrict__ act_gate_scales,
    const uint8_t* __restrict__ act_up_codes,
    const uint8_t* __restrict__ act_up_scales,
    const Nvfp4GateUpDesc* __restrict__ groups,
    const uint32_t* __restrict__ num_groups_dev,
    const float* __restrict__ pair_down_scale,
    uint8_t* __restrict__ mid_codes,
    uint8_t* __restrict__ mid_scales,
    int inter,
    int k16_in,
    int out_cols_in,
    int n_tiles
) {
    const int g_idx = blockIdx.x / n_tiles;
    if (g_idx >= static_cast<int>(*num_groups_dev)) return;
    const int n_tile = blockIdx.x % n_tiles;

    const Nvfp4GateUpDesc desc = groups[g_idx];
    const int n_base = n_tile * 16;
    const int m_valid = min(8, static_cast<int>(desc.m_e));
    if (m_valid <= 0) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int is_up = warp_id >> 1;
    const int k_split = warp_id & 1;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int lane_t = lane & 3;

    const uint8_t* w_codes = (is_up == 0) ? desc.gate_codes : desc.up_codes;
    const uint8_t* w_scales = (is_up == 0) ? desc.gate_scales : desc.up_scales;
    const uint8_t* act_c = (is_up == 0) ? act_gate_codes : act_up_codes;
    const uint8_t* act_s = (is_up == 0) ? act_gate_scales : act_up_scales;

    const int k2 = k16_in * 8;
    const int k_tiles = k16_in >> 2;
    const int k_half = k_tiles >> 1;
    const int kt_begin = (k_split == 0) ? 0 : k_half;
    const int kt_end = (k_split == 0) ? k_half : k_tiles;

    const uint8_t* w0_base = w_codes + static_cast<size_t>(n_base + group_id) * k2;
    const uint8_t* w1_base = w_codes + static_cast<size_t>(n_base + group_id + 8) * k2;
    const uint8_t* ws_base = w_scales + static_cast<size_t>(n_base + group_id + (lane & 1) * 8) * out_cols_in;

    const bool x_valid = (group_id < m_valid);
    const size_t x_pair = static_cast<size_t>(desc.x_offset) + (x_valid ? group_id : 0);
    const uint8_t* x_base = act_c + x_pair * k2;
    const uint8_t* xs_base = act_s + x_pair * k16_in;

    const bool can_vec128 = ((k2 & 15) == 0) && (((kt_end - kt_begin) & 1) == 0) && (kt_begin < kt_end);

    uint4 w0_pre = make_uint4(0, 0, 0, 0), w1_pre = make_uint4(0, 0, 0, 0);
    if (can_vec128) {
        w0_pre = ld_global_cs_u4(w0_base + kt_begin * 32 + lane_t * 16);
        w1_pre = ld_global_cs_u4(w1_base + kt_begin * 32 + lane_t * 16);
    }

    pdl_wait();

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    if (can_vec128) {
        #pragma unroll 4
        for (int kt = kt_begin; kt < kt_end; kt += 2) {
            const uint4 w0q = (kt == kt_begin) ? w0_pre : ld_global_cs_u4(w0_base + kt * 32 + lane_t * 16);
            const uint4 w1q = (kt == kt_begin) ? w1_pre : ld_global_cs_u4(w1_base + kt * 32 + lane_t * 16);
            const uint32_t sfa_0 = *reinterpret_cast<const uint32_t*>(ws_base + kt * 4);
            const uint32_t sfa_1 = *reinterpret_cast<const uint32_t*>(ws_base + (kt + 1) * 4);
            uint32_t a0_0, a2_0, a0_1, a2_1;
            uint32_t a1_0, a3_0, a1_1, a3_1;
            transpose_4x4_quad(w0q, lane_t, a0_0, a2_0, a0_1, a2_1);
            transpose_4x4_quad(w1q, lane_t, a1_0, a3_0, a1_1, a3_1);

            uint32_t b0_0 = 0u, b1_0 = 0u, sfb_0 = 0u;
            uint32_t b0_1 = 0u, b1_1 = 0u, sfb_1 = 0u;
            if (x_valid) {
                const uint32_t* xp0 = reinterpret_cast<const uint32_t*>(x_base + kt * 32);
                const uint32_t* xp1 = reinterpret_cast<const uint32_t*>(x_base + (kt + 1) * 32);
                b0_0 = xp0[lane_t]; b1_0 = xp0[4 + lane_t];
                b0_1 = xp1[lane_t]; b1_1 = xp1[4 + lane_t];
                sfb_0 = *reinterpret_cast<const uint32_t*>(xs_base + kt * 4);
                sfb_1 = *reinterpret_cast<const uint32_t*>(xs_base + (kt + 1) * 4);
            }
            mma_m16n8k64_nvfp4(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, b0_0, b1_0, sfa_0, sfb_0);
            mma_m16n8k64_nvfp4(d0, d1, d2, d3, a0_1, a1_1, a2_1, a3_1, b0_1, b1_1, sfa_1, sfb_1);
        }
    } else {
        for (int kt = kt_begin; kt < kt_end; ++kt) {
            const uint32_t* w0_32 = reinterpret_cast<const uint32_t*>(w0_base + kt * 32);
            const uint32_t* w1_32 = reinterpret_cast<const uint32_t*>(w1_base + kt * 32);
            const uint32_t a0 = w0_32[lane_t];
            const uint32_t a1 = w1_32[lane_t];
            const uint32_t a2 = w0_32[4 + lane_t];
            const uint32_t a3 = w1_32[4 + lane_t];
            const uint32_t sfa = *reinterpret_cast<const uint32_t*>(ws_base + kt * 4);

            uint32_t b0 = 0u, b1 = 0u, sfb = 0u;
            if (x_valid) {
                const uint32_t* x32 = reinterpret_cast<const uint32_t*>(x_base + kt * 32);
                b0 = x32[lane_t];
                b1 = x32[4 + lane_t];
                sfb = *reinterpret_cast<const uint32_t*>(xs_base + kt * 4);
            }
            mma_m16n8k64_nvfp4(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa, sfb);
        }
    }



    __shared__ float smem[2][2][8][16];
    const int n0 = group_id;
    const int n1 = group_id + 8;
    const int m0 = lane_t * 2;
    const int m1 = m0 + 1;
    if (m0 < m_valid) {
        smem[is_up][k_split][m0][n0] = d0;
        smem[is_up][k_split][m0][n1] = d2;
    }
    if (m1 < m_valid) {
        smem[is_up][k_split][m1][n0] = d1;
        smem[is_up][k_split][m1][n1] = d3;
    }
    __syncthreads();

    {
        const int row = tid >> 4;
        const int col = tid & 15;
        if (row < m_valid) {
            const float gv = (smem[0][0][row][col] + smem[0][1][row][col]) * desc.alpha_gate;
            const float uv = (smem[1][0][row][col] + smem[1][1][row][col]) * desc.alpha_up;
            const size_t pair_idx = static_cast<size_t>(desc.x_offset) + row;
            const int k16_mid = inter >> 4;
            const size_t grp_off = pair_idx * k16_mid + n_tile;
            const unsigned half_mask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
            quantize_silu_mul_16_warp(
                gv, uv,
                pair_down_scale[pair_idx],
                col,
                half_mask,
                mid_codes + grp_off * 8,
                mid_scales + grp_off
            );
        }
    }
    __syncthreads();
    pdl_trigger();
}

__global__ void __launch_bounds__(64) nvfp4_grouped_gemm_decode_direct_indirect_kernel(
    const uint8_t* __restrict__ act_codes,
    const uint8_t* __restrict__ act_scales,
    const Nvfp4GroupDesc* __restrict__ groups,
    const uint32_t* __restrict__ num_groups_dev,
    float* __restrict__ out,
    int n,
    int k16,
    int out_cols,
    int n_tiles
) {
    const int g_idx = blockIdx.x / n_tiles;
    if (g_idx >= static_cast<int>(*num_groups_dev)) return;
    const int n_tile = blockIdx.x % n_tiles;

    const Nvfp4GroupDesc desc = groups[g_idx];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int lane_t = lane & 3;

    const int n_base = n_tile * 32 + warp_id * 16;
    const bool n_active = (n_base < n);
    const int m_valid = min(8, static_cast<int>(desc.m_e));
    if (m_valid <= 0) return;

    const int k2 = k16 * 8;
    const int k_tiles = k16 >> 2;

    const uint8_t* w0_base = desc.w_codes + static_cast<size_t>(n_base + group_id) * k2;
    const uint8_t* w1_base = desc.w_codes + static_cast<size_t>(n_base + group_id + 8) * k2;
    const uint8_t* ws_base = desc.w_scales + static_cast<size_t>(n_base + group_id + (lane & 1) * 8) * out_cols;

    const bool x_valid = (group_id < m_valid);
    const size_t x_pair = static_cast<size_t>(desc.x_offset) + (x_valid ? group_id : 0);
    const uint8_t* x_base = act_codes + x_pair * k2;
    const uint8_t* xs_base = act_scales + x_pair * k16;

    const bool can_vec128 = n_active && ((k2 & 15) == 0) && ((k_tiles & 1) == 0) && (k_tiles > 0);

    uint4 q0_cur = make_uint4(0, 0, 0, 0), q1_cur = make_uint4(0, 0, 0, 0);
    if (can_vec128) {
        q0_cur = ld_global_cs_u4(w0_base + lane_t * 16);
        q1_cur = ld_global_cs_u4(w1_base + lane_t * 16);
    }

    pdl_wait();

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    if (can_vec128) {
        #pragma unroll
        for (int kt = 0; kt < k_tiles; kt += 2) {
            uint4 q0_nxt, q1_nxt;
            if (kt + 2 < k_tiles) {
                q0_nxt = ld_global_cs_u4(w0_base + (kt + 2) * 32 + lane_t * 16);
                q1_nxt = ld_global_cs_u4(w1_base + (kt + 2) * 32 + lane_t * 16);
            }
            const uint32_t sfa0 = *reinterpret_cast<const uint32_t*>(ws_base + kt * 4);
            const uint32_t sfa1 = *reinterpret_cast<const uint32_t*>(ws_base + (kt + 1) * 4);

            uint32_t a0_0, a2_0, a0_1, a2_1;
            uint32_t a1_0, a3_0, a1_1, a3_1;
            transpose_4x4_quad(q0_cur, lane_t, a0_0, a2_0, a0_1, a2_1);
            transpose_4x4_quad(q1_cur, lane_t, a1_0, a3_0, a1_1, a3_1);

            uint32_t b0_0 = 0u, b1_0 = 0u, sfb_0 = 0u;
            uint32_t b0_1 = 0u, b1_1 = 0u, sfb_1 = 0u;
            if (x_valid) {
                const uint32_t* xp0 = reinterpret_cast<const uint32_t*>(x_base + kt * 32);
                const uint32_t* xp1 = reinterpret_cast<const uint32_t*>(x_base + (kt + 1) * 32);
                b0_0 = xp0[lane_t]; b1_0 = xp0[4 + lane_t];
                b0_1 = xp1[lane_t]; b1_1 = xp1[4 + lane_t];
                sfb_0 = *reinterpret_cast<const uint32_t*>(xs_base + kt * 4);
                sfb_1 = *reinterpret_cast<const uint32_t*>(xs_base + (kt + 1) * 4);
            }
            mma_m16n8k64_nvfp4(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, b0_0, b1_0, sfa0, sfb_0);
            mma_m16n8k64_nvfp4(d0, d1, d2, d3, a0_1, a1_1, a2_1, a3_1, b0_1, b1_1, sfa1, sfb_1);

            q0_cur = q0_nxt;
            q1_cur = q1_nxt;
        }
    } else if (n_active) {
        for (int kt = 0; kt < k_tiles; ++kt) {
            const uint32_t* w0_32 = reinterpret_cast<const uint32_t*>(w0_base + kt * 32);
            const uint32_t* w1_32 = reinterpret_cast<const uint32_t*>(w1_base + kt * 32);
            const uint32_t a0 = w0_32[lane_t];
            const uint32_t a1 = w1_32[lane_t];
            const uint32_t a2 = w0_32[4 + lane_t];
            const uint32_t a3 = w1_32[4 + lane_t];
            const uint32_t sfa = *reinterpret_cast<const uint32_t*>(ws_base + kt * 4);

            uint32_t b0 = 0u, b1 = 0u, sfb = 0u;
            if (x_valid) {
                const uint32_t* x32 = reinterpret_cast<const uint32_t*>(x_base + kt * 32);
                b0 = x32[lane_t];
                b1 = x32[4 + lane_t];
                sfb = *reinterpret_cast<const uint32_t*>(xs_base + kt * 4);
            }
            mma_m16n8k64_nvfp4(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa, sfb);
        }
    }

    if (n_active) {
        const float alpha = desc.alpha;
        const int n0 = n_base + group_id;
        const int n1 = n_base + group_id + 8;
        const int m0 = lane_t * 2;
        const int m1 = m0 + 1;
        if (m0 < m_valid) {
            const size_t pair_idx = static_cast<size_t>(desc.x_offset) + m0;
            if (n0 < n) out[pair_idx * n + n0] = d0 * alpha;
            if (n1 < n) out[pair_idx * n + n1] = d2 * alpha;
        }
        if (m1 < m_valid) {
            const size_t pair_idx = static_cast<size_t>(desc.x_offset) + m1;
            if (n0 < n) out[pair_idx * n + n0] = d1 * alpha;
            if (n1 < n) out[pair_idx * n + n1] = d3 * alpha;
        }
    }
    __syncthreads();
    pdl_trigger();
}

__global__ void moe_weighted_reduce_indirect_kernel(
    const float* __restrict__ down_out,
    const uint32_t* __restrict__ tok_pair_slots,
    const float* __restrict__ tok_weights,
    const float* __restrict__ cpu_y_miss, // optional [num_tokens, hidden]
    float* __restrict__ mlp_out,
    int num_tokens,
    int top_k,
    int hidden
) {
    pdl_wait();
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if ((hidden & 3) == 0) {
        const int h4 = hidden >> 2;
        const int total4 = num_tokens * h4;
        if (idx >= total4) return;
        const int tok = idx / h4;
        const int h = idx % h4;
        float4 acc = (cpu_y_miss != nullptr)
            ? reinterpret_cast<const float4*>(cpu_y_miss + static_cast<size_t>(tok) * hidden)[h]
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const int slot_base = tok * top_k;
        for (int s = 0; s < top_k; ++s) {
            const uint32_t pair = tok_pair_slots[slot_base + s];
            if (pair == 0xFFFFFFFFu) continue;
            const float w = tok_weights[slot_base + s];
            const float4 v = reinterpret_cast<const float4*>(down_out + static_cast<size_t>(pair) * hidden)[h];
            acc.x = fmaf(w, v.x, acc.x);
            acc.y = fmaf(w, v.y, acc.y);
            acc.z = fmaf(w, v.z, acc.z);
            acc.w = fmaf(w, v.w, acc.w);
        }
        reinterpret_cast<float4*>(mlp_out + static_cast<size_t>(tok) * hidden)[h] = acc;
        return;
    }
    const int total = num_tokens * hidden;
    if (idx >= total) return;
    const int tok = idx / hidden;
    const int h = idx % hidden;
    float acc = (cpu_y_miss != nullptr) ? cpu_y_miss[static_cast<size_t>(tok) * hidden + h] : 0.0f;
    const int slot_base = tok * top_k;
    for (int s = 0; s < top_k; ++s) {
        const uint32_t pair = tok_pair_slots[slot_base + s];
        if (pair == 0xFFFFFFFFu) continue;
        const float w = tok_weights[slot_base + s];
        acc += w * down_out[static_cast<size_t>(pair) * hidden + h];
    }
    mlp_out[static_cast<size_t>(tok) * hidden + h] = acc;
}

} // namespace

extern "C" int phonon_moe_plan_decode_dev(
    const uint32_t* routed_ids,
    const uint64_t* expert_ptrs,
    const void* expert_meta,
    const Nvfp4SlotOffsets* offs,
    uint32_t* hit_counts,
    uint32_t* num_groups_out,
    uint32_t* num_pairs_out,
    void* gate_up_descs,
    void* down_descs,
    uint32_t* pair_tok_idx,
    float* pair_gate_in_scale,
    float* pair_up_in_scale,
    float* pair_down_in_scale,
    uint32_t* tok_pair_slots,
    int num_tokens,
    int top_k,
    int num_experts,
    void* stream_raw
) {
    if (num_tokens <= 0 || top_k <= 0 || num_tokens * top_k > 64 || offs == nullptr) return 1;
    cudaStream_t stream = static_cast<cudaStream_t>(stream_raw);
    moe_plan_decode_kernel<<<1, 32, 0, stream>>>(
        routed_ids,
        expert_ptrs,
        static_cast<const Nvfp4ExpertMeta*>(expert_meta),
        *offs,
        hit_counts,
        num_groups_out,
        num_pairs_out,
        static_cast<Nvfp4GateUpDesc*>(gate_up_descs),
        static_cast<Nvfp4GroupDesc*>(down_descs),
        pair_tok_idx,
        pair_gate_in_scale,
        pair_up_in_scale,
        pair_down_in_scale,
        tok_pair_slots,
        num_tokens,
        top_k,
        num_experts
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int phonon_nvfp4_quant_grouped_act_pair_indirect_dev(
    const float* x_tok,
    const uint32_t* pair_tok_idx,
    const float* pair_gate_in_scale,
    const float* pair_up_in_scale,
    const uint32_t* num_pairs_dev,
    uint8_t* gate_codes,
    uint8_t* gate_scales,
    uint8_t* up_codes,
    uint8_t* up_scales,
    int max_pairs,
    int k16,
    void* stream_raw
) {
    if (max_pairs <= 0 || k16 <= 0) return 0;
    const int threads = 256;
    const int blocks = (max_pairs * k16 + threads - 1) / threads;
    cudaStream_t stream = static_cast<cudaStream_t>(stream_raw);
    launch_pdl(
        nvfp4_quant_grouped_act_pair_indirect_kernel,
        dim3(blocks), dim3(threads), 0, stream,
        x_tok, pair_tok_idx, pair_gate_in_scale, pair_up_in_scale, num_pairs_dev,
        gate_codes, gate_scales, up_codes, up_scales, k16
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int phonon_nvfp4_fused_gate_up_silu_quant_decode_indirect_dev(
    const uint8_t* act_gate_codes,
    const uint8_t* act_gate_scales,
    const uint8_t* act_up_codes,
    const uint8_t* act_up_scales,
    const void* groups,
    const uint32_t* num_groups_dev,
    const float* pair_down_scale,
    uint8_t* mid_codes,
    uint8_t* mid_scales,
    int max_groups,
    int inter,
    int k16_in,
    int out_cols_in,
    void* stream_raw
) {
    if (max_groups <= 0 || inter <= 0) return 0;
    const int n_tiles = (inter + 15) / 16;
    const int blocks = max_groups * n_tiles;
    cudaStream_t stream = static_cast<cudaStream_t>(stream_raw);
    launch_pdl(
        nvfp4_fused_gate_up_silu_quant_decode_indirect_kernel,
        dim3(blocks), dim3(128), 0, stream,
        act_gate_codes, act_gate_scales, act_up_codes, act_up_scales,
        static_cast<const Nvfp4GateUpDesc*>(groups), num_groups_dev,
        pair_down_scale, mid_codes, mid_scales, inter, k16_in, out_cols_in, n_tiles
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int phonon_nvfp4_grouped_gemm_decode_direct_indirect_dev(
    const uint8_t* act_codes,
    const uint8_t* act_scales,
    const void* groups,
    const uint32_t* num_groups_dev,
    float* out,
    int max_groups,
    int n,
    int k16,
    int out_cols,
    void* stream_raw
) {
    if (max_groups <= 0 || n <= 0) return 0;
    const int n_tiles = (n + 31) / 32;
    const int blocks = max_groups * n_tiles;
    cudaStream_t stream = static_cast<cudaStream_t>(stream_raw);
    launch_pdl(
        nvfp4_grouped_gemm_decode_direct_indirect_kernel,
        dim3(blocks), dim3(64), 0, stream,
        act_codes, act_scales, static_cast<const Nvfp4GroupDesc*>(groups), num_groups_dev,
        out, n, k16, out_cols, n_tiles
    );
    return static_cast<int>(cudaGetLastError());
}


struct VramPtrPatchBatch {
    uint32_t count;
    uint32_t _pad;
    uint32_t idx[32];
    uint64_t val[32];
};

struct TieredPlanStatus {
    uint32_t seq;
    uint32_t num_misses;
    uint32_t num_hit_pairs;
    uint32_t num_pairs;
    uint32_t routed_ids[64];
    uint32_t miss_eids[64];
    uint32_t _pad[12];
};

namespace {

__global__ void vram_ptrs_patch_kernel(
    uint64_t* __restrict__ vram_ptrs_dev,
    VramPtrPatchBatch batch
) {
    const uint32_t i = threadIdx.x;
    if (i < batch.count) {
        vram_ptrs_dev[batch.idx[i]] = batch.val[i];
    }
}

__global__ void moe_plan_tiered_hits_kernel(
    const uint32_t* __restrict__ routed_ids,         // [num_tokens, top_k]
    const uint64_t* __restrict__ vram_ptrs,          // [num_experts] (0 = RAM miss)
    const Nvfp4ExpertMeta* __restrict__ expert_meta, // [num_experts]
    Nvfp4SlotOffsets offs,
    uint32_t* __restrict__ seq_dev,                  // [1] monotonic per-layer counter in VRAM
    TieredPlanStatus* __restrict__ status_mapped,    // [1] mapped pinned host status
    uint32_t* __restrict__ num_groups_out,           // [1]
    uint32_t* __restrict__ num_pairs_out,            // [1]
    Nvfp4GateUpDesc* __restrict__ gate_up_descs,     // [max_pairs]
    Nvfp4GroupDesc* __restrict__ down_descs,         // [max_pairs]
    uint32_t* __restrict__ pair_tok_idx,             // [max_pairs]
    float* __restrict__ pair_gate_in_scale,          // [max_pairs]
    float* __restrict__ pair_up_in_scale,            // [max_pairs]
    float* __restrict__ pair_down_in_scale,          // [max_pairs]
    uint32_t* __restrict__ tok_pair_slots,           // [num_tokens * top_k]
    int num_tokens,
    int top_k,
    int num_experts
) {
    const int lane = threadIdx.x;
    const int total_pairs = num_tokens * top_k;

    __shared__ uint32_t s_rids[64];
    __shared__ uint64_t s_ptrs[64];
    __shared__ int s_group_eid[64];
    __shared__ int s_group_count[64];
    __shared__ int s_group_off[64];
    __shared__ int s_pair_group[64];
    __shared__ int s_pair_pos[64];
    __shared__ int s_n_groups;
    __shared__ int s_n_pairs;

    // Coalesced load of routed_ids + vram_ptrs AND coalesced PCIe write of status_mapped->routed_ids
    for (int p = lane; p < total_pairs; p += 32) {
        const uint32_t eid = routed_ids[p];
        s_rids[p] = eid;
        s_ptrs[p] = (eid < static_cast<uint32_t>(num_experts)) ? vram_ptrs[eid] : 0ull;
        status_mapped->routed_ids[p] = eid;
    }
    __syncwarp();

    if (lane == 0) {
        uint32_t miss_eids[64];
        int n_groups = 0;
        int n_misses = 0;
        for (int p = 0; p < total_pairs; ++p) {
            const uint32_t eid = s_rids[p];
            if (s_ptrs[p] == 0ull) {
                s_pair_group[p] = -1;
                bool seen = false;
                for (int m = 0; m < n_misses; ++m) {
                    if (miss_eids[m] == eid) { seen = true; break; }
                }
                if (!seen && n_misses < 64) miss_eids[n_misses++] = eid;
                continue;
            }
            int g = -1;
            for (int i = 0; i < n_groups; ++i) {
                if (s_group_eid[i] == static_cast<int>(eid)) { g = i; break; }
            }
            if (g < 0) {
                g = n_groups++;
                s_group_eid[g] = static_cast<int>(eid);
                s_group_count[g] = 0;
            }
            s_pair_group[p] = g;
            s_pair_pos[p] = s_group_count[g]++;
        }
        int cur = 0;
        for (int g = 0; g < n_groups; ++g) {
            s_group_off[g] = cur;
            cur += s_group_count[g];
        }
        s_n_groups = n_groups;
        s_n_pairs = cur;
        *num_groups_out = static_cast<uint32_t>(n_groups);
        *num_pairs_out  = static_cast<uint32_t>(cur);

        // Signal host ASAP (before parallel descriptor writes complete; host only reads status_mapped!)
        status_mapped->num_misses = static_cast<uint32_t>(n_misses);
        status_mapped->num_hit_pairs = static_cast<uint32_t>(cur);
        status_mapped->num_pairs = static_cast<uint32_t>(total_pairs);
        const uint32_t next_seq = (*seq_dev) + 1u;
        *seq_dev = next_seq;
        __threadfence_system();
        *reinterpret_cast<volatile uint32_t*>(&status_mapped->seq) = next_seq;
    }
    __syncwarp();

    // Warp-parallel descriptor construction in VRAM
    const int n_groups = s_n_groups;
    for (int g = lane; g < n_groups; g += 32) {
        const int eid = s_group_eid[g];
        const uint8_t* base = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(vram_ptrs[eid]));
        const Nvfp4ExpertMeta m = expert_meta[eid];
        const uint32_t x_off = static_cast<uint32_t>(s_group_off[g]);
        const uint32_t m_e   = static_cast<uint32_t>(s_group_count[g]);

        Nvfp4GateUpDesc gd;
        gd.gate_codes  = base + offs.gate_codes_off;
        gd.gate_scales = base + offs.gate_scales_off;
        gd.up_codes    = base + offs.up_codes_off;
        gd.up_scales   = base + offs.up_scales_off;
        gd.x_offset    = x_off;
        gd.m_e         = m_e;
        gd.alpha_gate  = m.gate_alpha;
        gd.alpha_up    = m.up_alpha;
        gate_up_descs[g] = gd;

        Nvfp4GroupDesc dd;
        dd.w_codes  = base + offs.down_codes_off;
        dd.w_scales = base + offs.down_scales_off;
        dd.x_offset = x_off;
        dd.m_e      = m_e;
        dd.alpha    = m.down_alpha;
        dd._pad     = 0;
        down_descs[g] = dd;
    }

    for (int p = lane; p < total_pairs; p += 32) {
        const int g = s_pair_group[p];
        if (g < 0) {
            tok_pair_slots[p] = 0xFFFFFFFFu;
        } else {
            const int dst = s_group_off[g] + s_pair_pos[p];
            const int tok = p / top_k;
            const int eid = s_group_eid[g];
            const Nvfp4ExpertMeta m = expert_meta[eid];
            pair_tok_idx[dst] = static_cast<uint32_t>(tok);
            pair_gate_in_scale[dst] = m.gate_in_scale;
            pair_up_in_scale[dst]   = m.up_in_scale;
            pair_down_in_scale[dst] = m.down_in_scale;
            tok_pair_slots[p] = static_cast<uint32_t>(dst);
        }
    }
}

__global__ void moe_plan_tiered_misses_kernel(
    const uint32_t* __restrict__ routed_ids,         // [num_tokens, top_k]
    const uint64_t* __restrict__ vram_ptrs,          // [num_experts] (patched with promoted ptrs)
    const Nvfp4ExpertMeta* __restrict__ expert_meta, // [num_experts]
    Nvfp4SlotOffsets offs,
    int hit_pairs_offset,
    uint32_t* __restrict__ num_groups_out,           // [1]
    uint32_t* __restrict__ num_pairs_out,            // [1]
    Nvfp4GateUpDesc* __restrict__ gate_up_descs,     // [max_pairs]
    Nvfp4GroupDesc* __restrict__ down_descs,         // [max_pairs]
    uint32_t* __restrict__ pair_tok_idx,             // [max_pairs]
    float* __restrict__ pair_gate_in_scale,          // [max_pairs]
    float* __restrict__ pair_up_in_scale,            // [max_pairs]
    float* __restrict__ pair_down_in_scale,          // [max_pairs]
    uint32_t* __restrict__ tok_pair_slots,           // [num_tokens * top_k] (in/out)
    int num_tokens,
    int top_k,
    int num_experts
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;

    const int total_pairs = num_tokens * top_k;
    int group_eid[64];
    int group_count[64];
    int pair_group[64];
    int pair_pos_in_group[64];
    int n_groups = 0;

    for (int p = 0; p < total_pairs; ++p) {
        if (tok_pair_slots[p] != 0xFFFFFFFFu) {
            pair_group[p] = -1;
            continue;
        }
        const uint32_t eid = routed_ids[p];
        const uint64_t base_u64 = (eid < static_cast<uint32_t>(num_experts)) ? vram_ptrs[eid] : 0ull;
        if (base_u64 == 0ull) {
            pair_group[p] = -1;
            continue;
        }
        int g = -1;
        for (int i = 0; i < n_groups; ++i) {
            if (group_eid[i] == static_cast<int>(eid)) {
                g = i;
                break;
            }
        }
        if (g < 0) {
            g = n_groups++;
            group_eid[g] = static_cast<int>(eid);
            group_count[g] = 0;
        }
        pair_group[p] = g;
        pair_pos_in_group[p] = group_count[g]++;
    }

    int group_off[64];
    int cur = 0;
    for (int g = 0; g < n_groups; ++g) {
        group_off[g] = cur;
        const int eid = group_eid[g];
        const uint8_t* base = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(vram_ptrs[eid]));
        const Nvfp4ExpertMeta m = expert_meta[eid];

        Nvfp4GateUpDesc gd;
        gd.gate_codes  = base + offs.gate_codes_off;
        gd.gate_scales = base + offs.gate_scales_off;
        gd.up_codes    = base + offs.up_codes_off;
        gd.up_scales   = base + offs.up_scales_off;
        gd.x_offset    = static_cast<uint32_t>(cur);
        gd.m_e         = static_cast<uint32_t>(group_count[g]);
        gd.alpha_gate  = m.gate_alpha;
        gd.alpha_up    = m.up_alpha;
        gate_up_descs[g] = gd;

        Nvfp4GroupDesc dd;
        dd.w_codes  = base + offs.down_codes_off;
        dd.w_scales = base + offs.down_scales_off;
        dd.x_offset = static_cast<uint32_t>(cur);
        dd.m_e      = static_cast<uint32_t>(group_count[g]);
        dd.alpha    = m.down_alpha;
        dd._pad     = 0;
        down_descs[g] = dd;

        cur += group_count[g];
    }

    for (int p = 0; p < total_pairs; ++p) {
        const int g = pair_group[p];
        if (g < 0) continue;
        const int dst = group_off[g] + pair_pos_in_group[p];
        const int tok = p / top_k;
        const int eid = group_eid[g];
        const Nvfp4ExpertMeta m = expert_meta[eid];
        pair_tok_idx[dst] = static_cast<uint32_t>(tok);
        pair_gate_in_scale[dst] = m.gate_in_scale;
        pair_up_in_scale[dst]   = m.up_in_scale;
        pair_down_in_scale[dst] = m.down_in_scale;
        tok_pair_slots[p] = static_cast<uint32_t>(hit_pairs_offset + dst);
    }

    *num_groups_out = static_cast<uint32_t>(n_groups);
    *num_pairs_out  = static_cast<uint32_t>(cur);
}

} // namespace

extern "C" int phonon_vram_ptrs_patch_dev(
    uint64_t* vram_ptrs_dev,
    const VramPtrPatchBatch* batch,
    void* stream_raw
) {
    if (batch == nullptr || batch->count == 0) return 0;
    cudaStream_t stream = static_cast<cudaStream_t>(stream_raw);
    vram_ptrs_patch_kernel<<<1, 32, 0, stream>>>(vram_ptrs_dev, *batch);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int phonon_moe_plan_tiered_hits_dev(
    const uint32_t* routed_ids,
    const uint64_t* vram_ptrs,
    const void* expert_meta,
    const Nvfp4SlotOffsets* offs,
    uint32_t* seq_dev,
    void* status_mapped,
    uint32_t* num_groups_out,
    uint32_t* num_pairs_out,
    void* gate_up_descs,
    void* down_descs,
    uint32_t* pair_tok_idx,
    float* pair_gate_in_scale,
    float* pair_up_in_scale,
    float* pair_down_in_scale,
    uint32_t* tok_pair_slots,
    int num_tokens,
    int top_k,
    int num_experts,
    void* stream_raw
) {
    if (num_tokens <= 0 || top_k <= 0) return 0;
    cudaStream_t stream = static_cast<cudaStream_t>(stream_raw);
    moe_plan_tiered_hits_kernel<<<1, 32, 0, stream>>>(
        routed_ids,
        vram_ptrs,
        static_cast<const Nvfp4ExpertMeta*>(expert_meta),
        *offs,
        seq_dev,
        static_cast<TieredPlanStatus*>(status_mapped),
        num_groups_out,
        num_pairs_out,
        static_cast<Nvfp4GateUpDesc*>(gate_up_descs),
        static_cast<Nvfp4GroupDesc*>(down_descs),
        pair_tok_idx,
        pair_gate_in_scale,
        pair_up_in_scale,
        pair_down_in_scale,
        tok_pair_slots,
        num_tokens,
        top_k,
        num_experts
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int phonon_moe_plan_tiered_misses_dev(
    const uint32_t* routed_ids,
    const uint64_t* vram_ptrs,
    const void* expert_meta,
    const Nvfp4SlotOffsets* offs,
    int hit_pairs_offset,
    uint32_t* num_groups_out,
    uint32_t* num_pairs_out,
    void* gate_up_descs,
    void* down_descs,
    uint32_t* pair_tok_idx,
    float* pair_gate_in_scale,
    float* pair_up_in_scale,
    float* pair_down_in_scale,
    uint32_t* tok_pair_slots,
    int num_tokens,
    int top_k,
    int num_experts,
    void* stream_raw
) {
    if (num_tokens <= 0 || top_k <= 0) return 0;
    cudaStream_t stream = static_cast<cudaStream_t>(stream_raw);
    moe_plan_tiered_misses_kernel<<<1, 32, 0, stream>>>(
        routed_ids,
        vram_ptrs,
        static_cast<const Nvfp4ExpertMeta*>(expert_meta),
        *offs,
        hit_pairs_offset,
        num_groups_out,
        num_pairs_out,
        static_cast<Nvfp4GateUpDesc*>(gate_up_descs),
        static_cast<Nvfp4GroupDesc*>(down_descs),
        pair_tok_idx,
        pair_gate_in_scale,
        pair_up_in_scale,
        pair_down_in_scale,
        tok_pair_slots,
        num_tokens,
        top_k,
        num_experts
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int phonon_nvfp4_grouped_gemm_decode_direct_indirect_off_dev(
    const uint8_t* act_codes,
    const uint8_t* act_scales,
    const void* groups,
    const uint32_t* num_groups_dev,
    float* out,
    size_t out_elem_offset,
    int max_groups,
    int n,
    int k16,
    int out_cols,
    void* stream_raw
) {
    if (max_groups <= 0 || n <= 0) return 0;
    const int n_tiles = (n + 31) / 32;
    const int blocks = max_groups * n_tiles;
    cudaStream_t stream = static_cast<cudaStream_t>(stream_raw);
    launch_pdl(
        nvfp4_grouped_gemm_decode_direct_indirect_kernel,
        dim3(blocks), dim3(64), 0, stream,
        act_codes, act_scales, static_cast<const Nvfp4GroupDesc*>(groups), num_groups_dev,
        out + out_elem_offset, n, k16, out_cols, n_tiles
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int phonon_moe_weighted_reduce_indirect_dev(
    const float* down_out,
    const uint32_t* tok_pair_slots,
    const float* tok_weights,
    const float* cpu_y_miss,
    float* mlp_out,
    int num_tokens,
    int top_k,
    int hidden,
    void* stream_raw
) {
    if (num_tokens <= 0 || hidden <= 0) return 0;
    const int total = ((hidden & 3) == 0) ? (num_tokens * (hidden >> 2)) : (num_tokens * hidden);
    const int threads = 256;
    const int blocks = (total + threads - 1) / threads;
    cudaStream_t stream = static_cast<cudaStream_t>(stream_raw);
    launch_pdl(
        moe_weighted_reduce_indirect_kernel,
        dim3(blocks), dim3(threads), 0, stream,
        down_out, tok_pair_slots, tok_weights, cpu_y_miss, mlp_out, num_tokens, top_k, hidden
    );
    return static_cast<int>(cudaGetLastError());
}


static constexpr float MOE_FX_SCALE = 262144.0f;
static constexpr float MOE_FX_INV_SCALE = 1.0f / 262144.0f;

__global__ void moe_init_from_shared_kernel(
    const float* __restrict__ shared_down,
    const float* __restrict__ shared_gate,
    int32_t* __restrict__ dst_moe_out,
    size_t tok_offset,
    int num_tokens,
    int hidden
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = num_tokens * hidden;
    if (idx >= total) return;
    const int tok = idx / hidden;
    const int h = idx % hidden;
    const float g = shared_gate[tok];
    const float s = 1.0f / (1.0f + expf(-g));
    const float v = s * shared_down[idx];
    dst_moe_out[(tok_offset + static_cast<size_t>(tok)) * hidden + h] = __float2int_rn(v * MOE_FX_SCALE);
}

__global__ void moe_scatter_add_pairs_kernel(
    const float* __restrict__ down_out,
    const uint32_t* __restrict__ pair_tok_idx,
    const float* __restrict__ pair_weights,
    float* __restrict__ moe_out,
    int num_pairs,
    int hidden
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = num_pairs * hidden;
    if (idx >= total) return;
    const int p = idx / hidden;
    const int h = idx % hidden;
    const size_t tok = static_cast<size_t>(pair_tok_idx[p]);
    const float w = pair_weights[p];
    atomicAdd(&moe_out[tok * hidden + h], w * down_out[idx]);
}

extern "C" int phonon_moe_init_from_shared_dev(
    const float* shared_down_dev,
    const float* shared_gate_dev,
    float* dst_moe_out_dev,
    size_t tok_offset,
    int num_tokens,
    int hidden,
    void* stream
) {
    if (num_tokens <= 0 || hidden <= 0) return 0;
    const int total = num_tokens * hidden;
    const int blocks = (total + 255) / 256;
    moe_init_from_shared_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        shared_down_dev, shared_gate_dev, reinterpret_cast<int32_t*>(dst_moe_out_dev),
        tok_offset, num_tokens, hidden
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int phonon_moe_scatter_add_pairs_dev(
    const float* down_out_dev,
    const uint32_t* pair_tok_idx_dev,
    const float* pair_weights_dev,
    float* moe_out_dev,
    int num_pairs,
    int hidden,
    void* stream
) {
    if (num_pairs <= 0 || hidden <= 0) return 0;
    const int total = num_pairs * hidden;
    const int blocks = (total + 255) / 256;
    moe_scatter_add_pairs_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        down_out_dev, pair_tok_idx_dev, pair_weights_dev, moe_out_dev, num_pairs, hidden
    );
    return static_cast<int>(cudaGetLastError());
}

__global__ void moe_csr_add_pairs_kernel(
    const float* __restrict__ down_out,
    const uint32_t* __restrict__ active_toks,
    const uint32_t* __restrict__ tok_offsets,
    const uint32_t* __restrict__ tok_pairs,
    const float* __restrict__ tok_weights,
    int32_t* __restrict__ moe_out,
    int num_active_toks,
    int hidden
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if ((hidden & 3) == 0) {
        const int h4 = hidden >> 2;
        const int total4 = num_active_toks * h4;
        if (idx >= total4) return;
        const int ai = idx / h4;
        const int h = idx % h4;
        const size_t tok = static_cast<size_t>(active_toks[ai]);
        const uint32_t beg = tok_offsets[ai];
        const uint32_t end = tok_offsets[ai + 1];
        int4* dst = reinterpret_cast<int4*>(moe_out + tok * hidden);
        int4 acc = dst[h];
        for (uint32_t i = beg; i < end; ++i) {
            const size_t p = static_cast<size_t>(tok_pairs[i]);
            const float ws = tok_weights[i] * MOE_FX_SCALE;
            const float4 v = reinterpret_cast<const float4*>(down_out + p * hidden)[h];
            acc.x += __float2int_rn(ws * v.x);
            acc.y += __float2int_rn(ws * v.y);
            acc.z += __float2int_rn(ws * v.z);
            acc.w += __float2int_rn(ws * v.w);
        }
        dst[h] = acc;
        return;
    }
    const int total = num_active_toks * hidden;
    if (idx >= total) return;
    const int ai = idx / hidden;
    const int h = idx % hidden;
    const size_t tok = static_cast<size_t>(active_toks[ai]);
    const uint32_t beg = tok_offsets[ai];
    const uint32_t end = tok_offsets[ai + 1];
    int32_t acc = moe_out[tok * hidden + h];
    for (uint32_t i = beg; i < end; ++i) {
        const size_t p = static_cast<size_t>(tok_pairs[i]);
        const float ws = tok_weights[i] * MOE_FX_SCALE;
        acc += __float2int_rn(ws * down_out[p * hidden + h]);
    }
    moe_out[tok * hidden + h] = acc;
}

extern "C" int phonon_moe_csr_add_pairs_dev(
    const float* down_out_dev,
    const uint32_t* active_toks_dev,
    const uint32_t* tok_offsets_dev,
    const uint32_t* tok_pairs_dev,
    const float* tok_weights_dev,
    float* moe_out_dev,
    int num_active_toks,
    int hidden,
    void* stream
) {
    if (num_active_toks <= 0 || hidden <= 0) return 0;
    const int total = ((hidden & 3) == 0) ? (num_active_toks * (hidden >> 2)) : (num_active_toks * hidden);
    const int blocks = (total + 255) / 256;
    moe_csr_add_pairs_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        down_out_dev, active_toks_dev, tok_offsets_dev, tok_pairs_dev, tok_weights_dev,
        reinterpret_cast<int32_t*>(moe_out_dev), num_active_toks, hidden
    );
    return static_cast<int>(cudaGetLastError());
}

__global__ void moe_fixed_to_f32_slice_kernel(
    const int32_t* __restrict__ src_fixed,
    size_t src_elem_offset,
    float* __restrict__ dst_f32,
    size_t count
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if ((count & 3) == 0 && (src_elem_offset & 3) == 0) {
        const size_t count4 = count >> 2;
        if (idx >= count4) return;
        const int4 v = reinterpret_cast<const int4*>(src_fixed + src_elem_offset)[idx];
        float4 out;
        out.x = static_cast<float>(v.x) * MOE_FX_INV_SCALE;
        out.y = static_cast<float>(v.y) * MOE_FX_INV_SCALE;
        out.z = static_cast<float>(v.z) * MOE_FX_INV_SCALE;
        out.w = static_cast<float>(v.w) * MOE_FX_INV_SCALE;
        reinterpret_cast<float4*>(dst_f32)[idx] = out;
        return;
    }
    if (idx >= count) return;
    dst_f32[idx] = static_cast<float>(src_fixed[src_elem_offset + idx]) * MOE_FX_INV_SCALE;
}

extern "C" int phonon_moe_fixed_to_f32_slice_dev(
    const float* src_fixed_dev,
    size_t src_elem_offset,
    float* dst_f32_dev,
    size_t count,
    void* stream
) {
    if (count == 0) return 0;
    const size_t work = ((count & 3) == 0 && (src_elem_offset & 3) == 0) ? (count >> 2) : count;
    const int blocks = static_cast<int>((work + 255) / 256);
    moe_fixed_to_f32_slice_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const int32_t*>(src_fixed_dev), src_elem_offset, dst_f32_dev, count
    );
    return static_cast<int>(cudaGetLastError());
}
