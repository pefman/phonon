// Hand-written CUDA kernels for Qwen4 Sparse Attention (QSA) + NVFP4/BF16 VRAM KV cache.
#include <cuda_runtime.h>
#include "pdl.cuh"
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

__device__ __constant__ float E2M1_LUT[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

__device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float e4m3_to_f32_dev(uint8_t b) {
    uint32_t sign = ((uint32_t)(b & 0x80u)) << 24;
    uint32_t exp = (b >> 3) & 0xFu;
    uint32_t mant = b & 0x7u;
    if (exp == 0u) {
        float mag = (float)mant * (1.0f / 512.0f);
        return sign ? -mag : mag;
    }
    if (exp == 15u && mant == 7u) {
        return NAN;
    }
    uint32_t bits = sign | ((exp + 120u) << 23) | (mant << 20);
    return __uint_as_float(bits);
}

__device__ __forceinline__ uint8_t f32_to_e4m3_dev(float x) {
    if (isnan(x)) return 0x7Fu;
    uint8_t sign = (signbit(x) ? 0x80u : 0u);
    float ax = fabsf(x);
    if (ax >= 448.0f) return sign | 0x7Eu; // max finite E4M3FN = 448.0
    if (ax == 0.0f) return sign;

    // Subnormal range: < 2^-6 = 0.015625
    if (ax < 0.015625f) {
        float scaled = ax * 512.0f; // / 2^-9
        int q = __float2int_rn(scaled);
        if (q >= 8) return sign | 0x08u; // smallest normal (exp=1, mant=0)
        return sign | (uint8_t)(q & 7);
    }

    int e;
    float m = frexpf(ax, &e); // ax = m * 2^e, m in [0.5, 1.0)
    // Convert to [1.0, 2.0) * 2^(e-1)
    int exp_unbiased = e - 1;
    int exp_biased = exp_unbiased + 7;
    float frac = (m * 2.0f - 1.0f) * 8.0f;
    int mant = __float2int_rn(frac);
    if (mant >= 8) {
        mant = 0;
        exp_biased += 1;
    }
    if (exp_biased >= 15 && mant >= 7) {
        return sign | 0x7Eu;
    }
    if (exp_biased <= 0) {
        return sign;
    }
    return sign | (uint8_t)((exp_biased << 3) | (mant & 7));
}

__device__ __forceinline__ uint8_t f32_to_e2m1_dev(float x) {
    uint8_t sign = (x < 0.0f) ? 8u : 0u;
    float ax = fabsf(x);
    uint8_t code;
    // Exact RNE midpoints for {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
    if (ax < 0.25f) code = 0u;
    else if (ax <= 0.25f) code = 0u; // tie -> even (0)
    else if (ax < 0.75f) code = 1u;
    else if (ax <= 0.75f) code = 2u; // tie -> even (2)
    else if (ax < 1.25f) code = 2u;
    else if (ax <= 1.25f) code = 2u; // tie -> even (2)
    else if (ax < 1.75f) code = 3u;
    else if (ax <= 1.75f) code = 4u; // tie -> even (4)
    else if (ax < 2.5f) code = 4u;
    else if (ax <= 2.5f) code = 4u;  // tie -> even (4)
    else if (ax < 3.5f) code = 5u;
    else if (ax <= 3.5f) code = 6u;  // tie -> even (6)
    else if (ax < 5.0f) code = 6u;
    else code = 7u;
    return sign | code;
}

__device__ __forceinline__ uint16_t f32_to_bf16_bits(float x) {
    uint32_t u = __float_as_uint(x);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t b) {
    return __uint_as_float(((uint32_t)b) << 16);
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float block256_sum_seq(float v, float* sh_buf) {
    sh_buf[threadIdx.x] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float acc = 0.0f;
        for (int i = 0; i < 256; ++i) acc += sh_buf[i];
        sh_buf[0] = acc;
    }
    __syncthreads();
    float res = sh_buf[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ float block256_sum(float v, float* sh_red) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) sh_red[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float total = (lane < 8) ? sh_red[lane] : 0.0f;
        total = warp_sum(total);
        if (lane == 0) sh_red[0] = total;
    }
    __syncthreads();
    float res = sh_red[0];
    __syncthreads();
    return res;
}

// Kernel 1: Q/gate split + QK GemmaRMSNorm + partial mRoPE + NVFP4/BF16 KV cache append.
// Grid: (nh + nkv, T, 1), Block: 256 threads (head_dim = 256).
__global__ void qsa_prep_and_kv_append_kernel(
    const float* __restrict__ q_gate,   // [T, nh, 2, 256]
    const float* __restrict__ k_raw,    // [T, nkv, 256]
    const float* __restrict__ v_raw,    // [T, nkv, 256]
    const float* __restrict__ q_norm_w, // [256]
    const float* __restrict__ k_norm_w, // [256]
    float* __restrict__ q_out,          // [T, nh, 256]
    float* __restrict__ gate_out,       // [T, nh, 256]
    uint8_t* __restrict__ kv_k_codes,   // [max_seq, nkv, 128] (if !is_bf16)
    uint8_t* __restrict__ kv_k_scales,  // [max_seq, nkv, 16]
    uint8_t* __restrict__ kv_v_codes,   // [max_seq, nkv, 128]
    uint8_t* __restrict__ kv_v_scales,  // [max_seq, nkv, 16]
    uint16_t* __restrict__ kv_k_bf16,   // [max_seq, nkv, 256] (if is_bf16)
    uint16_t* __restrict__ kv_v_bf16,   // [max_seq, nkv, 256]
    int start_pos_imm,
    const int* __restrict__ start_pos_dev,
    int T,
    int nh,
    int nkv,
    int rotary_dim,
    double rope_theta,
    float eps,
    int is_bf16
) {
    int h_idx = blockIdx.x;
    int tok = blockIdx.y;
    int d = threadIdx.x; // 0..255
    if (tok >= T || d >= 256) return;

    __shared__ float sh_vec[256];
    __shared__ float sh_v[256];
    __shared__ float sh_red[8];

    const int start_pos = start_pos_dev ? *start_pos_dev : start_pos_imm;
    int pos = start_pos + tok;
    int half = rotary_dim >> 1;

    if (h_idx < nh) {
        // Query head
        size_t src_base = ((size_t)tok * nh + h_idx) * 512;
        float qv = q_gate[src_base + d];
        float gv = q_gate[src_base + 256 + d];

        float ss = (T >= 16) ? block256_sum(qv * qv, sh_red) : block256_sum_seq(qv * qv, sh_vec);
        float inv_rms = (1.0f / sqrtf(ss * (1.0f / 256.0f) + eps));
        sh_vec[d] = qv * inv_rms * (1.0f + q_norm_w[d]);
        __syncthreads();

        float q_rot = sh_vec[d];
        if (d < rotary_dim) {
            int i = (d < half) ? d : (d - half);
            float c, s;
            if (T >= 16) {
                float inv_freq = 1.0f / powf((float)rope_theta, (float)(2 * i) / (float)rotary_dim);
                sincosf((float)pos * inv_freq, &s, &c);
            } else {
                double inv_freq = 1.0 / pow(rope_theta, (double)(2 * i) / (double)rotary_dim);
                double angle = (double)pos * inv_freq;
                c = (float)cos(angle);
                s = (float)sin(angle);
            }
            float x1 = sh_vec[i];
            float x2 = sh_vec[i + half];
            q_rot = (d < half) ? (x1 * c - x2 * s) : (x2 * c + x1 * s);
        }

        size_t dst_base = ((size_t)tok * nh + h_idx) * 256;
        q_out[dst_base + d] = q_rot;
        gate_out[dst_base + d] = gv;
    } else {
        // KV head
        int kvh = h_idx - nh;
        if (kvh >= nkv) return;
        size_t src_base = ((size_t)tok * nkv + kvh) * 256;
        float kv = k_raw[src_base + d];
        float vv = v_raw[src_base + d];

        float ss = (T >= 16) ? block256_sum(kv * kv, sh_red) : block256_sum_seq(kv * kv, sh_vec);
        float inv_rms = (1.0f / sqrtf(ss * (1.0f / 256.0f) + eps));
        sh_vec[d] = kv * inv_rms * (1.0f + k_norm_w[d]);
        sh_v[d] = vv;
        __syncthreads();

        float k_rot = sh_vec[d];
        if (d < rotary_dim) {
            int i = (d < half) ? d : (d - half);
            float c, s;
            if (T >= 16) {
                float inv_freq = 1.0f / powf((float)rope_theta, (float)(2 * i) / (float)rotary_dim);
                sincosf((float)pos * inv_freq, &s, &c);
            } else {
                double inv_freq = 1.0 / pow(rope_theta, (double)(2 * i) / (double)rotary_dim);
                double angle = (double)pos * inv_freq;
                c = (float)cos(angle);
                s = (float)sin(angle);
            }
            float x1 = sh_vec[i];
            float x2 = sh_vec[i + half];
            k_rot = (d < half) ? (x1 * c - x2 * s) : (x2 * c + x1 * s);
        }
        __syncthreads();
        sh_vec[d] = k_rot;
        __syncthreads();

        size_t slot = (size_t)pos * nkv + kvh;
        if (is_bf16) {
            kv_k_bf16[slot * 256 + d] = f32_to_bf16_bits(k_rot);
            kv_v_bf16[slot * 256 + d] = f32_to_bf16_bits(vv);
        } else {
            // NVFP4 group-16 quantization along d (16 groups per 256-dim head).
            int g = d >> 4;     // 0..15
            int glane = d & 15; // 0..15
            float ka = fabsf(k_rot);
            float va = fabsf(vv);
            for (int off = 8; off > 0; off >>= 1) {
                ka = fmaxf(ka, __shfl_xor_sync(0xFFFFFFFFu, ka, off));
                va = fmaxf(va, __shfl_xor_sync(0xFFFFFFFFu, va, off));
            }
            const float min_scale = 1.0f / 512.0f; // 2^-9
            uint8_t ks_b = f32_to_e4m3_dev(fminf(fmaxf(ka / 6.0f, min_scale), 448.0f));
            uint8_t vs_b = f32_to_e4m3_dev(fminf(fmaxf(va / 6.0f, min_scale), 448.0f));
            float ks = e4m3_to_f32_dev(ks_b);
            float vs = e4m3_to_f32_dev(vs_b);
            float k_inv = (ks > 0.0f) ? (1.0f / ks) : 0.0f;
            float v_inv = (vs > 0.0f) ? (1.0f / vs) : 0.0f;

            if (glane == 0) {
                kv_k_scales[slot * 16 + g] = ks_b;
                kv_v_scales[slot * 16 + g] = vs_b;
            }
            // Even lanes pack (d, d+1) into 1 byte
            if ((glane & 1) == 0) {
                float k0 = fminf(fmaxf(sh_vec[d] * k_inv, -6.0f), 6.0f);
                float k1 = fminf(fmaxf(sh_vec[d + 1] * k_inv, -6.0f), 6.0f);
                uint8_t kn0 = f32_to_e2m1_dev(k0);
                uint8_t kn1 = f32_to_e2m1_dev(k1);
                kv_k_codes[slot * 128 + (d >> 1)] = (kn0 & 0x0Fu) | ((kn1 & 0x0Fu) << 4);

                float v0 = fminf(fmaxf(sh_v[d] * v_inv, -6.0f), 6.0f);
                float v1 = fminf(fmaxf(sh_v[d + 1] * v_inv, -6.0f), 6.0f);
                uint8_t vn0 = f32_to_e2m1_dev(v0);
                uint8_t vn1 = f32_to_e2m1_dev(v1);
                kv_v_codes[slot * 128 + (d >> 1)] = (vn0 & 0x0Fu) | ((vn1 & 0x0Fu) << 4);
            }
        }
    }
}

__device__ __forceinline__ uint16_t e2m1_nib_to_bf16_bits(uint32_t nib) {
    uint32_t m = nib & 7u;
    uint32_t exp_man = (m == 0u) ? 0u : ((0xFCu + (m - (m == 1u))) << 6);
    return static_cast<uint16_t>(exp_man | ((nib & 8u) << 12));
}

__device__ __forceinline__ float e2m1_nib_to_f32(uint32_t nib) {
    uint32_t b16 = e2m1_nib_to_bf16_bits(nib);
    return __uint_as_float(b16 << 16);
}

__device__ __forceinline__ uint32_t f32x2_to_bf16x2_u32(float lo, float hi) {
    __nv_bfloat162 b2 = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&b2);
}

// Split two FP32 values into exact-sum BF16 high + residual BF16 low pairs (~16-bit precision).
__device__ __forceinline__ void f32x2_to_bf16x2_hilo(
    float x0, float x1, uint32_t& out_hi, uint32_t& out_lo
) {
    __nv_bfloat162 h2 = __floats2bfloat162_rn(x0, x1);
    float2 hf = __bfloat1622float2(h2);
    __nv_bfloat162 l2 = __floats2bfloat162_rn(x0 - hf.x, x1 - hf.y);
    out_hi = *reinterpret_cast<uint32_t*>(&h2);
    out_lo = *reinterpret_cast<uint32_t*>(&l2);
}

__device__ __forceinline__ uint32_t dequant_e2m1x2_bf16x2(uint32_t byte_val, __nv_bfloat162 s2) {
    uint32_t packed = static_cast<uint32_t>(e2m1_nib_to_bf16_bits(byte_val & 0xFu))
                    | (static_cast<uint32_t>(e2m1_nib_to_bf16_bits((byte_val >> 4) & 0xFu)) << 16);
    __nv_bfloat162 prod = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&packed), s2);
    return *reinterpret_cast<uint32_t*>(&prod);
}

// Dequantize one NVFP4 group of 16 elements (8 code bytes + 1 E4M3FN scale byte)
// into 8 packed BF16 pairs using native BF16x2 HMUL2 (exact: E2M1 * E4M3 has <= 5 mantissa bits).
__device__ __forceinline__ void dequant_nvfp4_group16_to_bf16x8(
    uint2 codes8,
    uint8_t scale_b,
    uint4& out_lo,
    uint4& out_hi
) {
    const __nv_bfloat162 s2 = __bfloat162bfloat162(__float2bfloat16_rn(e4m3_to_f32_dev(scale_b)));
    const uint32_t w0 = codes8.x;
    const uint32_t w1 = codes8.y;
    out_lo.x = dequant_e2m1x2_bf16x2(w0, s2);
    out_lo.y = dequant_e2m1x2_bf16x2(w0 >> 8, s2);
    out_lo.z = dequant_e2m1x2_bf16x2(w0 >> 16, s2);
    out_lo.w = dequant_e2m1x2_bf16x2(w0 >> 24, s2);

    out_hi.x = dequant_e2m1x2_bf16x2(w1, s2);
    out_hi.y = dequant_e2m1x2_bf16x2(w1 >> 8, s2);
    out_hi.z = dequant_e2m1x2_bf16x2(w1 >> 16, s2);
    out_hi.w = dequant_e2m1x2_bf16x2(w1 >> 24, s2);
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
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

__device__ __forceinline__ float load_kv_elem(
    size_t slot,
    int d,
    const uint8_t* codes,
    const uint8_t* scales,
    const uint16_t* bf16_buf,
    int is_bf16
) {
    if (is_bf16) {
        return bf16_bits_to_f32(bf16_buf[slot * 256 + d]);
    } else {
        uint8_t byte = codes[slot * 128 + (d >> 1)];
        uint8_t nib = (d & 1) ? (byte >> 4) : (byte & 0x0Fu);
        float s = e4m3_to_f32_dev(scales[slot * 16 + (d >> 4)]);
        return e2m1_nib_to_f32(nib) * s;
    }
}

// Kernel 2a: Fallback scalar direct causal GQA (used only when group > 8 or nh % nkv != 0).
__global__ void qsa_gqa_direct_kernel(
    const float* __restrict__ q_in,
    const float* __restrict__ gate_in,
    const uint8_t* __restrict__ kv_k_codes,
    const uint8_t* __restrict__ kv_k_scales,
    const uint8_t* __restrict__ kv_v_codes,
    const uint8_t* __restrict__ kv_v_scales,
    const uint16_t* __restrict__ kv_k_bf16,
    const uint16_t* __restrict__ kv_v_bf16,
    float* __restrict__ out,
    int start_pos,
    int T,
    int nh,
    int nkv,
    int is_bf16
) {
    int h = blockIdx.x;
    int tok = blockIdx.y;
    int d = threadIdx.x;
    if (h >= nh || tok >= T || d >= 256) return;

    int kvh = h / (nh / nkv);
    int causal_len = start_pos + tok + 1;
    const float scale = 1.0f / 16.0f;

    size_t q_base = ((size_t)tok * nh + h) * 256;
    float q_d = q_in[q_base + d];

    __shared__ float sh_red[8];

    float m = -INFINITY;
    float l = 0.0f;
    float acc = 0.0f;
    for (int p = 0; p < causal_len; ++p) {
        size_t slot = (size_t)p * nkv + kvh;
        float k_d = load_kv_elem(slot, d, kv_k_codes, kv_k_scales, kv_k_bf16, is_bf16);
        float score = block256_sum(q_d * k_d, sh_red) * scale;
        float m_new = fmaxf(m, score);
        float alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
        float beta = expf(score - m_new);
        l = l * alpha + beta;
        m = m_new;
        float v_d = load_kv_elem(slot, d, kv_v_codes, kv_v_scales, kv_v_bf16, is_bf16);
        acc = acc * alpha + beta * v_d;
    }

    float g_d = gate_in[q_base + d];
    out[q_base + d] = (acc / l) * sigmoid_f(g_d);
}

// Kernel 2b: Fallback scalar Split-KV GQA stage 1 (only when group > 8 or nh % nkv != 0).
__global__ void qsa_gqa_split_stage1_kernel(
    const float* __restrict__ q_in,
    const uint8_t* __restrict__ kv_k_codes,
    const uint8_t* __restrict__ kv_k_scales,
    const uint8_t* __restrict__ kv_v_codes,
    const uint8_t* __restrict__ kv_v_scales,
    const uint16_t* __restrict__ kv_k_bf16,
    const uint16_t* __restrict__ kv_v_bf16,
    float* __restrict__ partial_acc,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int causal_len,
    int nh,
    int nkv,
    int num_splits,
    int is_bf16
) {
    int h = blockIdx.x;
    int sp = blockIdx.y;
    int d = threadIdx.x;
    if (h >= nh || sp >= num_splits || d >= 256) return;

    int chunk = (causal_len + num_splits - 1) / num_splits;
    int p_start = sp * chunk;
    int p_end = min(causal_len, p_start + chunk);

    __shared__ float sh_red[8];

    if (p_start >= p_end) {
        if (d == 0) {
            partial_m[h * num_splits + sp] = -INFINITY;
            partial_l[h * num_splits + sp] = 0.0f;
        }
        partial_acc[((size_t)h * num_splits + sp) * 256 + d] = 0.0f;
        return;
    }

    int kvh = h / (nh / nkv);
    const float scale = 1.0f / 16.0f;
    float q_d = q_in[(size_t)h * 256 + d];

    float m = -INFINITY;
    float l = 0.0f;
    float acc = 0.0f;

    for (int p = p_start; p < p_end; ++p) {
        size_t slot = (size_t)p * nkv + kvh;
        float k_d = load_kv_elem(slot, d, kv_k_codes, kv_k_scales, kv_k_bf16, is_bf16);
        float score = block256_sum(q_d * k_d, sh_red) * scale;

        float m_new = fmaxf(m, score);
        float alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
        float beta = expf(score - m_new);
        l = l * alpha + beta;
        m = m_new;

        float v_d = load_kv_elem(slot, d, kv_v_codes, kv_v_scales, kv_v_bf16, is_bf16);
        acc = acc * alpha + beta * v_d;
    }

    if (d == 0) {
        partial_m[h * num_splits + sp] = m;
        partial_l[h * num_splits + sp] = l;
    }
    partial_acc[((size_t)h * num_splits + sp) * 256 + d] = acc;
}

// Fast Vectorized GQA Warp-Per-Head kernel for short-context decode (T=1, causal_len < 128)
// and tiny prefill (T < 16). Tile-level online softmax rescales acc once per BK=16 tokens.
__global__ void qsa_gqa_direct_warp_kernel(
    const float* __restrict__ q_in,
    const float* __restrict__ gate_in,
    const uint8_t* __restrict__ kv_k_codes,
    const uint8_t* __restrict__ kv_k_scales,
    const uint8_t* __restrict__ kv_v_codes,
    const uint8_t* __restrict__ kv_v_scales,
    const uint16_t* __restrict__ kv_k_bf16,
    const uint16_t* __restrict__ kv_v_bf16,
    float* __restrict__ out,
    int start_pos,
    int T,
    int nh,
    int nkv,
    int is_bf16
) {
    // 1 block (group * 32 threads) per (kvh, tok). All warps cooperatively load & dequantize
    // K and V tiles ONCE into shared memory (uint2/uint4 vectorized + HMUL2 BF16 dequant).
    // For causal_len <= 128, matches the exact sequential 0..255 dot + 2-pass FP64 exp softmax
    // of the reference direct kernel with zero per-token __syncthreads() (warp-local).
    const int kvh = blockIdx.x;
    const int tok = blockIdx.y;
    const int group = nh / nkv;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (kvh >= nkv || tok >= T || warp >= group) return;

    const int h = kvh * group + warp;
    const int causal_len = start_pos + tok + 1;
    const float scale = 1.0f / 16.0f;

    const size_t q_base = ((size_t)tok * nh + h) * 256;
    const float4 q0 = *reinterpret_cast<const float4*>(q_in + q_base + lane * 8);
    const float4 q1 = *reinterpret_cast<const float4*>(q_in + q_base + lane * 8 + 4);
    float q[8] = { q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w };

    constexpr int BK = 16;
    __shared__ uint4 sh_k[BK][32];       // 8 KiB
    __shared__ uint4 sh_v[BK][32];       // 8 KiB
    __shared__ float sh_prod[8][256];    // 8 KiB (warp-local exact 0..255 sequential sum)
    __shared__ float sh_sc[8][128];      // 4 KiB (2-pass softmax scores/weights)

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const int nthreads = group * 32;

    if (causal_len <= 128) {
        float max_l = -INFINITY;
        for (int p0 = 0; p0 < causal_len; p0 += BK) {
            const int plen = min(BK, causal_len - p0);
            for (int idx = threadIdx.x; idx < plen * 16; idx += nthreads) {
                const int j = idx >> 4;
                const int g = idx & 15;
                const size_t slot = (size_t)(p0 + j) * nkv + kvh;
                if (!is_bf16) {
                    const uint2 kc = reinterpret_cast<const uint2*>(kv_k_codes + slot * 128)[g];
                    const uint8_t ks = kv_k_scales[slot * 16 + g];
                    dequant_nvfp4_group16_to_bf16x8(kc, ks, sh_k[j][g * 2], sh_k[j][g * 2 + 1]);
                } else {
                    const uint4* kb = reinterpret_cast<const uint4*>(kv_k_bf16 + slot * 256);
                    sh_k[j][g * 2] = kb[g * 2];
                    sh_k[j][g * 2 + 1] = kb[g * 2 + 1];
                }
            }
            __syncthreads();

            for (int j = 0; j < plen; ++j) {
                const uint4 kv4 = sh_k[j][lane];
                const float2 kf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv4.x));
                const float2 kf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv4.y));
                const float2 kf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv4.z));
                const float2 kf3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv4.w));

                float* wp = sh_prod[warp] + lane * 8;
                wp[0] = q[0] * kf0.x; wp[1] = q[1] * kf0.y;
                wp[2] = q[2] * kf1.x; wp[3] = q[3] * kf1.y;
                wp[4] = q[4] * kf2.x; wp[5] = q[5] * kf2.y;
                wp[6] = q[6] * kf3.x; wp[7] = q[7] * kf3.y;
                __syncwarp();

                float score = 0.0f;
                if (lane == 0) {
                    float ssum = 0.0f;
                    const float* sp = sh_prod[warp];
                    #pragma unroll 8
                    for (int d = 0; d < 256; ++d) ssum += sp[d];
                    score = ssum * scale;
                    sh_sc[warp][p0 + j] = score;
                }
                score = __shfl_sync(0xFFFFFFFFu, score, 0);
                if (score > max_l) max_l = score;
                __syncwarp();
            }
            __syncthreads();
        }

        float sum_exp = 0.0f;
        for (int p = lane; p < causal_len; p += 32) {
            sh_sc[warp][p] = (float)exp((double)(sh_sc[warp][p] - max_l));
        }
        __syncwarp();
        if (lane == 0) {
            for (int p = 0; p < causal_len; ++p) sum_exp += sh_sc[warp][p];
        }
        sum_exp = __shfl_sync(0xFFFFFFFFu, sum_exp, 0);
        const float inv_sum = 1.0f / sum_exp;
        for (int p = lane; p < causal_len; p += 32) {
            sh_sc[warp][p] *= inv_sum;
        }
        __syncwarp();

        for (int p0 = 0; p0 < causal_len; p0 += BK) {
            const int plen = min(BK, causal_len - p0);
            for (int idx = threadIdx.x; idx < plen * 16; idx += nthreads) {
                const int j = idx >> 4;
                const int g = idx & 15;
                const size_t slot = (size_t)(p0 + j) * nkv + kvh;
                if (!is_bf16) {
                    const uint2 vc = reinterpret_cast<const uint2*>(kv_v_codes + slot * 128)[g];
                    const uint8_t vs = kv_v_scales[slot * 16 + g];
                    dequant_nvfp4_group16_to_bf16x8(vc, vs, sh_v[j][g * 2], sh_v[j][g * 2 + 1]);
                } else {
                    const uint4* vb = reinterpret_cast<const uint4*>(kv_v_bf16 + slot * 256);
                    sh_v[j][g * 2] = vb[g * 2];
                    sh_v[j][g * 2 + 1] = vb[g * 2 + 1];
                }
            }
            __syncthreads();

            for (int j = 0; j < plen; ++j) {
                const float w = sh_sc[warp][p0 + j];
                const uint4 vv4 = sh_v[j][lane];
                const float2 vf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv4.x));
                const float2 vf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv4.y));
                const float2 vf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv4.z));
                const float2 vf3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv4.w));

                acc[0] += w * vf0.x;
                acc[1] += w * vf0.y;
                acc[2] += w * vf1.x;
                acc[3] += w * vf1.y;
                acc[4] += w * vf2.x;
                acc[5] += w * vf2.y;
                acc[6] += w * vf3.x;
                acc[7] += w * vf3.y;
            }
            __syncthreads();
        }
    } else {
        float m = -INFINITY;
        float l = 0.0f;
        for (int p0 = 0; p0 < causal_len; p0 += BK) {
            const int plen = min(BK, causal_len - p0);
            for (int idx = threadIdx.x; idx < plen * 16; idx += nthreads) {
                const int j = idx >> 4;
                const int g = idx & 15;
                const size_t slot = (size_t)(p0 + j) * nkv + kvh;
                if (!is_bf16) {
                    const uint2 kc = reinterpret_cast<const uint2*>(kv_k_codes + slot * 128)[g];
                    const uint8_t ks = kv_k_scales[slot * 16 + g];
                    dequant_nvfp4_group16_to_bf16x8(kc, ks, sh_k[j][g * 2], sh_k[j][g * 2 + 1]);

                    const uint2 vc = reinterpret_cast<const uint2*>(kv_v_codes + slot * 128)[g];
                    const uint8_t vs = kv_v_scales[slot * 16 + g];
                    dequant_nvfp4_group16_to_bf16x8(vc, vs, sh_v[j][g * 2], sh_v[j][g * 2 + 1]);
                } else {
                    const uint4* kb = reinterpret_cast<const uint4*>(kv_k_bf16 + slot * 256);
                    sh_k[j][g * 2] = kb[g * 2];
                    sh_k[j][g * 2 + 1] = kb[g * 2 + 1];

                    const uint4* vb = reinterpret_cast<const uint4*>(kv_v_bf16 + slot * 256);
                    sh_v[j][g * 2] = vb[g * 2];
                    sh_v[j][g * 2 + 1] = vb[g * 2 + 1];
                }
            }
            __syncthreads();

            for (int j = 0; j < plen; ++j) {
                const uint4 kv4 = sh_k[j][lane];
                const float2 kf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv4.x));
                const float2 kf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv4.y));
                const float2 kf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv4.z));
                const float2 kf3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv4.w));

                float dot = fmaf(q[0], kf0.x, fmaf(q[1], kf0.y,
                            fmaf(q[2], kf1.x, fmaf(q[3], kf1.y,
                            fmaf(q[4], kf2.x, fmaf(q[5], kf2.y,
                            fmaf(q[6], kf3.x, q[7] * kf3.y)))))));
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
                }
                const float score = dot * scale;
                const float m_new = fmaxf(m, score);
                const float alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
                const float beta = expf(score - m_new);
                l = l * alpha + beta;
                m = m_new;

                const uint4 vv4 = sh_v[j][lane];
                const float2 vf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv4.x));
                const float2 vf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv4.y));
                const float2 vf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv4.z));
                const float2 vf3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv4.w));

                acc[0] = fmaf(acc[0], alpha, beta * vf0.x);
                acc[1] = fmaf(acc[1], alpha, beta * vf0.y);
                acc[2] = fmaf(acc[2], alpha, beta * vf1.x);
                acc[3] = fmaf(acc[3], alpha, beta * vf1.y);
                acc[4] = fmaf(acc[4], alpha, beta * vf2.x);
                acc[5] = fmaf(acc[5], alpha, beta * vf2.y);
                acc[6] = fmaf(acc[6], alpha, beta * vf3.x);
                acc[7] = fmaf(acc[7], alpha, beta * vf3.y);
            }
            __syncthreads();
        }
        const float inv_l = 1.0f / l;
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] *= inv_l;
    }

    const float4 g0 = *reinterpret_cast<const float4*>(gate_in + q_base + lane * 8);
    const float4 g1 = *reinterpret_cast<const float4*>(gate_in + q_base + lane * 8 + 4);
    *reinterpret_cast<float4*>(out + q_base + lane * 8) = make_float4(
        acc[0] * sigmoid_f(g0.x),
        acc[1] * sigmoid_f(g0.y),
        acc[2] * sigmoid_f(g0.z),
        acc[3] * sigmoid_f(g0.w)
    );
    *reinterpret_cast<float4*>(out + q_base + lane * 8 + 4) = make_float4(
        acc[4] * sigmoid_f(g1.x),
        acc[5] * sigmoid_f(g1.y),
        acc[6] * sigmoid_f(g1.z),
        acc[7] * sigmoid_f(g1.w)
    );
}

// Fast Vectorized GQA Warp-Per-Head Split-KV stage 1 for T=1 decode on mid/long contexts!
// Tile-level online softmax rescales acc once per BK=16 tokens; HMUL2 NVFP4 dequant.
__global__ void qsa_gqa_split_stage1_warp_kernel(
    const float* __restrict__ q_in,
    const uint8_t* __restrict__ kv_k_codes,
    const uint8_t* __restrict__ kv_k_scales,
    const uint8_t* __restrict__ kv_v_codes,
    const uint8_t* __restrict__ kv_v_scales,
    const uint16_t* __restrict__ kv_k_bf16,
    const uint16_t* __restrict__ kv_v_bf16,
    float* __restrict__ partial_acc,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int causal_len,
    int nh,
    int nkv,
    int num_splits,
    int is_bf16
) {
    const int kvh = blockIdx.x;
    const int sp = blockIdx.y;
    const int group = nh / nkv;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (kvh >= nkv || sp >= num_splits || warp >= group) return;

    const int h = kvh * group + warp;
    const int chunk = (causal_len + num_splits - 1) / num_splits;
    const int p_start = sp * chunk;
    const int p_end = min(causal_len, p_start + chunk);

    const size_t dst_base = ((size_t)h * num_splits + sp) * 256 + lane * 8;
    if (p_start >= p_end) {
        if (lane == 0) {
            partial_m[h * num_splits + sp] = -INFINITY;
            partial_l[h * num_splits + sp] = 0.0f;
        }
        *reinterpret_cast<float4*>(partial_acc + dst_base) = make_float4(0.f, 0.f, 0.f, 0.f);
        *reinterpret_cast<float4*>(partial_acc + dst_base + 4) = make_float4(0.f, 0.f, 0.f, 0.f);
        return;
    }

    const float scale = 1.0f / 16.0f;
    const float4 q0 = *reinterpret_cast<const float4*>(q_in + (size_t)h * 256 + lane * 8);
    const float4 q1 = *reinterpret_cast<const float4*>(q_in + (size_t)h * 256 + lane * 8 + 4);
    float q[8] = {
        q0.x * scale, q0.y * scale, q0.z * scale, q0.w * scale,
        q1.x * scale, q1.y * scale, q1.z * scale, q1.w * scale
    };

    constexpr int BK = 16;
    __shared__ uint4 sh_k[BK][32]; // 8 KiB
    __shared__ uint4 sh_v[BK][32]; // 8 KiB

    float m = -INFINITY;
    float l = 0.0f;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const int nthreads = group * 32;
    for (int p0 = p_start; p0 < p_end; p0 += BK) {
        const int plen = min(BK, p_end - p0);
        for (int idx = threadIdx.x; idx < plen * 16; idx += nthreads) {
            const int j = idx >> 4;
            const int g = idx & 15;
            const size_t slot = (size_t)(p0 + j) * nkv + kvh;
            if (!is_bf16) {
                const uint2 kc = reinterpret_cast<const uint2*>(kv_k_codes + slot * 128)[g];
                const uint8_t ks = kv_k_scales[slot * 16 + g];
                dequant_nvfp4_group16_to_bf16x8(kc, ks, sh_k[j][g * 2], sh_k[j][g * 2 + 1]);

                const uint2 vc = reinterpret_cast<const uint2*>(kv_v_codes + slot * 128)[g];
                const uint8_t vs = kv_v_scales[slot * 16 + g];
                dequant_nvfp4_group16_to_bf16x8(vc, vs, sh_v[j][g * 2], sh_v[j][g * 2 + 1]);
            } else {
                const uint4* kb = reinterpret_cast<const uint4*>(kv_k_bf16 + slot * 256);
                sh_k[j][g * 2] = kb[g * 2];
                sh_k[j][g * 2 + 1] = kb[g * 2 + 1];

                const uint4* vb = reinterpret_cast<const uint4*>(kv_v_bf16 + slot * 256);
                sh_v[j][g * 2] = vb[g * 2];
                sh_v[j][g * 2 + 1] = vb[g * 2 + 1];
            }
        }
        __syncthreads();

        float sc[BK];
        float m_tile = -INFINITY;
        for (int j = 0; j < plen; ++j) {
            const uint4 kv4 = sh_k[j][lane];
            const float2 kf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv4.x));
            const float2 kf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv4.y));
            const float2 kf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv4.z));
            const float2 kf3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv4.w));

            float dot = fmaf(q[0], kf0.x, fmaf(q[1], kf0.y,
                        fmaf(q[2], kf1.x, fmaf(q[3], kf1.y,
                        fmaf(q[4], kf2.x, fmaf(q[5], kf2.y,
                        fmaf(q[6], kf3.x, q[7] * kf3.y)))))));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
            }
            sc[j] = dot;
            m_tile = fmaxf(m_tile, dot);
        }

        const float m_new = fmaxf(m, m_tile);
        const float alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
        l *= alpha;
        #pragma unroll
        for (int r = 0; r < 8; ++r) acc[r] *= alpha;
        m = m_new;

        for (int j = 0; j < plen; ++j) {
            const float beta = expf(sc[j] - m_new);
            l += beta;
            const uint4 vv4 = sh_v[j][lane];
            const float2 vf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv4.x));
            const float2 vf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv4.y));
            const float2 vf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv4.z));
            const float2 vf3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv4.w));

            acc[0] = fmaf(beta, vf0.x, acc[0]);
            acc[1] = fmaf(beta, vf0.y, acc[1]);
            acc[2] = fmaf(beta, vf1.x, acc[2]);
            acc[3] = fmaf(beta, vf1.y, acc[3]);
            acc[4] = fmaf(beta, vf2.x, acc[4]);
            acc[5] = fmaf(beta, vf2.y, acc[5]);
            acc[6] = fmaf(beta, vf3.x, acc[6]);
            acc[7] = fmaf(beta, vf3.y, acc[7]);
        }
        __syncthreads();
    }

    if (lane == 0) {
        partial_m[h * num_splits + sp] = m;
        partial_l[h * num_splits + sp] = l;
    }
    *reinterpret_cast<float4*>(partial_acc + dst_base) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    *reinterpret_cast<float4*>(partial_acc + dst_base + 4) = make_float4(acc[4], acc[5], acc[6], acc[7]);
}

// Kernel 2c: Split-KV stage 2 combine + sigmoid output gate.
__global__ void qsa_gqa_split_stage2_kernel(
    const float* __restrict__ partial_acc,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const float* __restrict__ gate_in,
    float* __restrict__ out,
    int nh,
    int num_splits
) {
    int h = blockIdx.x;
    int d = threadIdx.x;
    if (h >= nh || d >= 256) return;

    float m_global = -INFINITY;
    for (int sp = 0; sp < num_splits; ++sp) {
        m_global = fmaxf(m_global, partial_m[h * num_splits + sp]);
    }

    float l_global = 0.0f;
    float acc_global = 0.0f;
    for (int sp = 0; sp < num_splits; ++sp) {
        float l_sp = partial_l[h * num_splits + sp];
        if (l_sp == 0.0f) continue;
        float w = expf(partial_m[h * num_splits + sp] - m_global);
        l_global += l_sp * w;
        acc_global += partial_acc[((size_t)h * num_splits + sp) * 256 + d] * w;
    }

    float g_d = gate_in[(size_t)h * 256 + d];
    out[(size_t)h * 256 + d] = (acc_global / l_global) * sigmoid_f(g_d);
}

// Shared-KV Multi-Query Split-KV Stage 1 (T_Q = 1..4) with optional device-scalar start_pos.
// Loads each BK=16 KV tile into shared memory ONCE and scores all T_Q queries against it.
template <int T_Q>
__global__ void qsa_gqa_split_stage1_multi_q_warp_kernel(
    const float* __restrict__ q_in,
    const uint8_t* __restrict__ kv_k_codes,
    const uint8_t* __restrict__ kv_k_scales,
    const uint8_t* __restrict__ kv_v_codes,
    const uint8_t* __restrict__ kv_v_scales,
    const uint16_t* __restrict__ kv_k_bf16,
    const uint16_t* __restrict__ kv_v_bf16,
    float* __restrict__ partial_acc,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int start_pos_imm,
    const int* __restrict__ start_pos_dev,
    int nh,
    int nkv,
    int num_splits,
    int is_bf16
) {
    const int kvh = blockIdx.x;
    const int sp = blockIdx.y;
    const int group = nh / nkv;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (kvh >= nkv || sp >= num_splits || warp >= group) return;

    pdl_wait();
    const int start_pos = start_pos_dev ? *start_pos_dev : start_pos_imm;
    const int max_causal_len = start_pos + T_Q;
    const int h = kvh * group + warp;
    int chunk = 64;
    if (max_causal_len > 64 * num_splits) {
        chunk = (max_causal_len <= 256 * num_splits) ? 256
              : (((max_causal_len + num_splits - 1) / num_splits + 15) & ~15);
    }
    const int p_start = sp * chunk;
    const int p_end = min(max_causal_len, p_start + chunk);

    if (p_start >= p_end) {
        pdl_trigger();
        return;
    }

    const float scale = 1.0f / 16.0f;
    float q[T_Q][8];
    float m[T_Q];
    float l[T_Q];
    float acc[T_Q][8];

    #pragma unroll
    for (int tok = 0; tok < T_Q; ++tok) {
        const size_t q_base = ((size_t)tok * nh + h) * 256 + lane * 8;
        const float4 q0 = *reinterpret_cast<const float4*>(q_in + q_base);
        const float4 q1 = *reinterpret_cast<const float4*>(q_in + q_base + 4);
        q[tok][0] = q0.x * scale; q[tok][1] = q0.y * scale;
        q[tok][2] = q0.z * scale; q[tok][3] = q0.w * scale;
        q[tok][4] = q1.x * scale; q[tok][5] = q1.y * scale;
        q[tok][6] = q1.z * scale; q[tok][7] = q1.w * scale;
        m[tok] = -INFINITY;
        l[tok] = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) acc[tok][r] = 0.0f;
    }

    constexpr int BK = 16;
    __shared__ uint4 sh_k[BK][32]; // 8 KiB
    __shared__ uint4 sh_v[BK][32]; // 8 KiB

    const int nthreads = group * 32;
    for (int p0 = p_start; p0 < p_end; p0 += BK) {
        const int plen = min(BK, p_end - p0);
        for (int idx = threadIdx.x; idx < plen * 16; idx += nthreads) {
            const int j = idx >> 4;
            const int g = idx & 15;
            const size_t slot = (size_t)(p0 + j) * nkv + kvh;
            if (!is_bf16) {
                const uint2 kc = reinterpret_cast<const uint2*>(kv_k_codes + slot * 128)[g];
                const uint8_t ks = kv_k_scales[slot * 16 + g];
                dequant_nvfp4_group16_to_bf16x8(kc, ks, sh_k[j][g * 2], sh_k[j][g * 2 + 1]);

                const uint2 vc = reinterpret_cast<const uint2*>(kv_v_codes + slot * 128)[g];
                const uint8_t vs = kv_v_scales[slot * 16 + g];
                dequant_nvfp4_group16_to_bf16x8(vc, vs, sh_v[j][g * 2], sh_v[j][g * 2 + 1]);
            } else {
                const uint4* kb = reinterpret_cast<const uint4*>(kv_k_bf16 + slot * 256);
                sh_k[j][g * 2] = kb[g * 2];
                sh_k[j][g * 2 + 1] = kb[g * 2 + 1];

                const uint4* vb = reinterpret_cast<const uint4*>(kv_v_bf16 + slot * 256);
                sh_v[j][g * 2] = vb[g * 2];
                sh_v[j][g * 2 + 1] = vb[g * 2 + 1];
            }
        }
        __syncthreads();

        #pragma unroll
        for (int tok = 0; tok < T_Q; ++tok) {
            const int tok_causal_len = start_pos + tok + 1;
            const int tok_plen = min(plen, tok_causal_len - p0);
            if (tok_plen <= 0) continue;

            float sc[BK];
            float m_tile = -INFINITY;
            for (int j = 0; j < tok_plen; ++j) {
                const uint4 kv4 = sh_k[j][lane];
                const float2 kf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv4.x));
                const float2 kf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv4.y));
                const float2 kf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv4.z));
                const float2 kf3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv4.w));

                float dot = fmaf(q[tok][0], kf0.x, fmaf(q[tok][1], kf0.y,
                            fmaf(q[tok][2], kf1.x, fmaf(q[tok][3], kf1.y,
                            fmaf(q[tok][4], kf2.x, fmaf(q[tok][5], kf2.y,
                            fmaf(q[tok][6], kf3.x, q[tok][7] * kf3.y)))))));
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
                }
                sc[j] = dot;
                m_tile = fmaxf(m_tile, dot);
            }

            const float m_new = fmaxf(m[tok], m_tile);
            const float alpha = (m[tok] == -INFINITY) ? 0.0f : expf(m[tok] - m_new);
            l[tok] *= alpha;
            #pragma unroll
            for (int r = 0; r < 8; ++r) acc[tok][r] *= alpha;
            m[tok] = m_new;

            for (int j = 0; j < tok_plen; ++j) {
                const float beta = expf(sc[j] - m_new);
                l[tok] += beta;
                const uint4 vv4 = sh_v[j][lane];
                const float2 vf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv4.x));
                const float2 vf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv4.y));
                const float2 vf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv4.z));
                const float2 vf3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv4.w));

                acc[tok][0] = fmaf(beta, vf0.x, acc[tok][0]);
                acc[tok][1] = fmaf(beta, vf0.y, acc[tok][1]);
                acc[tok][2] = fmaf(beta, vf1.x, acc[tok][2]);
                acc[tok][3] = fmaf(beta, vf1.y, acc[tok][3]);
                acc[tok][4] = fmaf(beta, vf2.x, acc[tok][4]);
                acc[tok][5] = fmaf(beta, vf2.y, acc[tok][5]);
                acc[tok][6] = fmaf(beta, vf3.x, acc[tok][6]);
                acc[tok][7] = fmaf(beta, vf3.y, acc[tok][7]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int tok = 0; tok < T_Q; ++tok) {
        const int th = tok * nh + h;
        const size_t dst_base = ((size_t)th * num_splits + sp) * 256 + lane * 8;
        if (lane == 0) {
            partial_m[th * num_splits + sp] = m[tok];
            partial_l[th * num_splits + sp] = l[tok];
        }
        *reinterpret_cast<float4*>(partial_acc + dst_base) = make_float4(acc[tok][0], acc[tok][1], acc[tok][2], acc[tok][3]);
        *reinterpret_cast<float4*>(partial_acc + dst_base + 4) = make_float4(acc[tok][4], acc[tok][5], acc[tok][6], acc[tok][7]);
    }
    pdl_trigger();
}

__global__ void qsa_gqa_split_stage2_multi_q_kernel(
    const float* __restrict__ partial_acc,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const float* __restrict__ gate_in,
    float* __restrict__ out,
    int nh,
    int num_splits,
    int t_q,
    const int* __restrict__ start_pos_dev
) {
    const int h = blockIdx.x;
    const int tok = blockIdx.y;
    const int d = threadIdx.x;
    if (h >= nh || d >= 256) return;

    pdl_wait();
    int active_splits = num_splits;
    if (start_pos_dev) {
        const int max_causal_len = (*start_pos_dev) + t_q;
        int chunk = 64;
        if (max_causal_len > 64 * num_splits) {
            chunk = (max_causal_len <= 256 * num_splits) ? 256
                  : (((max_causal_len + num_splits - 1) / num_splits + 15) & ~15);
        }
        active_splits = (max_causal_len + chunk - 1) / chunk;
        if (active_splits < 1) active_splits = 1;
        if (active_splits > num_splits) active_splits = num_splits;
    }

    const int th = tok * nh + h;
    float m_global = -INFINITY;
    for (int sp = 0; sp < active_splits; ++sp) {
        m_global = fmaxf(m_global, partial_m[th * num_splits + sp]);
    }

    float l_global = 0.0f;
    float acc_global = 0.0f;
    for (int sp = 0; sp < active_splits; ++sp) {
        float l_sp = partial_l[th * num_splits + sp];
        if (l_sp == 0.0f) continue;
        float w = expf(partial_m[th * num_splits + sp] - m_global);
        l_global += l_sp * w;
        acc_global += partial_acc[((size_t)th * num_splits + sp) * 256 + d] * w;
    }

    float g_d = gate_in[(size_t)th * 256 + d];
    out[(size_t)th * 256 + d] = (acc_global / l_global) * sigmoid_f(g_d);
    pdl_trigger();
}

// Tiled Flash-GQA Tensor-Core Prefill Kernel (BQ=64 query rows, BK=32 KV tokens, D=256).
// 8 warps (256 threads) arranged 4x2: 4 warps along Q (16 rows/warp) x 2 warps along D (128 cols/warp).
// Uses 2-term BF16 hi+lo MMA (mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32) for ~16-bit accuracy
// (rel_l2 ~ 4e-6 vs FP32 oracle), since NVFP4 and BF16 KV are both exact in BF16.
// Shared memory: sh_q_hi (32 KiB) + sh_q_lo (32 KiB) + sh_kv (16 KiB) = 80 KiB (8 warps/SM, 0 spills).
__global__ __launch_bounds__(256, 1) void qsa_gqa_flash_prefill_kernel(
    const float* __restrict__ q_in,
    const float* __restrict__ gate_in,
    const uint8_t* __restrict__ kv_k_codes,
    const uint8_t* __restrict__ kv_k_scales,
    const uint8_t* __restrict__ kv_v_codes,
    const uint8_t* __restrict__ kv_v_scales,
    const uint16_t* __restrict__ kv_k_bf16,
    const uint16_t* __restrict__ kv_v_bf16,
    float* __restrict__ out,
    int start_pos,
    int T,
    int nh,
    int nkv,
    int is_bf16,
    const int* __restrict__ sel_blocks,
    const int* __restrict__ sel_counts,
    int max_sel
) {
    const int kvh = blockIdx.x;
    const int q_blk = blockIdx.y;
    const int group = nh / nkv; // divides 64 (1, 2, 4, or 8)
    const int bq_tok = 64 / group;
    const int q_tok0 = q_blk * bq_tok;
    if (kvh >= nkv || q_tok0 >= T) return;

    const int tid_all = threadIdx.x; // 0..255
    const int warp = tid_all >> 5;   // 0..7
    const int w_q = warp >> 1;       // 0..3 (which 16-row Q slice)
    const int w_d = warp & 1;        // 0..1 (which 128-col D half)
    const int lane = tid_all & 31;   // 0..31
    const int groupID = lane >> 2;   // 0..7
    const int tid = lane & 3;        // 0..3

    const int tok_end = min(T, q_tok0 + bq_tok);
    const int kv_end = start_pos + tok_end;
    const int kv_unmasked_end = start_pos + q_tok0 + 1;

    // Dynamic shared memory (80 KiB):
    //   sh_q_hi: 64 x 128 u32 (32 KiB)
    //   sh_q_lo: 64 x 128 u32 (32 KiB)
    //   sh_kv:   4096 u32 (16 KiB), reused for K[32][128], S_red[4][32][16] (8 KiB), and V^T[256][16]
    extern __shared__ uint32_t smem[];
    uint32_t (*sh_q_hi)[128] = reinterpret_cast<uint32_t (*)[128]>(smem);
    uint32_t (*sh_q_lo)[128] = reinterpret_cast<uint32_t (*)[128]>(smem + 8192);
    uint32_t (*sh_k)[128]    = reinterpret_cast<uint32_t (*)[128]>(smem + 16384);
    uint32_t (*sh_vt)[16]    = reinterpret_cast<uint32_t (*)[16]>(smem + 16384);
    float    (*sh_s)[32][16] = reinterpret_cast<float (*)[32][16]>(smem + 16384); // 4 * 32 * 16 * 4 = 8 KiB

    // 1. Load BQ=64 query rows into sh_q_hi + sh_q_lo using all 256 threads (4 threads/row, 64 floats/thread).
    {
        const float scale = 1.0f / 16.0f;
        const int row = tid_all >> 2;      // 0..63
        const int qtr = tid_all & 3;       // 0..3 (32 u32 cols = 64 floats)
        const int tok_in_blk = row / group;
        const int h_in_grp = row - tok_in_blk * group;
        const int tok = q_tok0 + tok_in_blk;
        const int h = kvh * group + h_in_grp;
        const int swiz = (row & 7) << 2;
        const int col_base = qtr * 32;
        if (tok < T) {
            const float* q_ptr = q_in + ((size_t)tok * nh + h) * 256 + qtr * 64;
            #pragma unroll
            for (int c4 = 0; c4 < 16; ++c4) {
                const float4 v = reinterpret_cast<const float4*>(q_ptr)[c4];
                const int col0 = col_base + c4 * 2;
                uint32_t h0, l0, h1, l1;
                f32x2_to_bf16x2_hilo(v.x * scale, v.y * scale, h0, l0);
                f32x2_to_bf16x2_hilo(v.z * scale, v.w * scale, h1, l1);
                sh_q_hi[row][col0 ^ swiz] = h0;
                sh_q_lo[row][col0 ^ swiz] = l0;
                sh_q_hi[row][(col0 + 1) ^ swiz] = h1;
                sh_q_lo[row][(col0 + 1) ^ swiz] = l1;
            }
        } else {
            #pragma unroll
            for (int c = 0; c < 32; ++c) {
                sh_q_hi[row][(col_base + c) ^ swiz] = 0u;
                sh_q_lo[row][(col_base + c) ^ swiz] = 0u;
            }
        }
    }

    const int row0 = w_q * 16 + groupID;
    const int row1 = row0 + 8;
    const int tok0_in_blk = row0 / group;
    const int h0_in_grp = row0 - tok0_in_blk * group;
    const int tok0 = q_tok0 + tok0_in_blk;
    const int q_pos0 = (tok0 < T) ? (start_pos + tok0) : -1;

    const int tok1_in_blk = row1 / group;
    const int h1_in_grp = row1 - tok1_in_blk * group;
    const int tok1 = q_tok0 + tok1_in_blk;
    const int q_pos1 = (tok1 < T) ? (start_pos + tok1) : -1;

    const int q_swiz0 = (row0 & 7) << 2;
    const int q_swiz1 = (row1 & 7) << 2;
    const int k_swiz = groupID << 2;
    const int ks_start = w_d * 8;      // 0 or 8 (each warp computes half of D=256 for Q*K^T)
    const int dn_start = w_d * 16;     // 0 or 16 (each warp owns 128 output cols for O_acc)

    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f;
    float o_acc[16][4]; // 64 regs/thread (half of 4-warp version!)
    #pragma unroll
    for (int dn = 0; dn < 16; ++dn) {
        o_acc[dn][0] = 0.0f;
        o_acc[dn][1] = 0.0f;
        o_acc[dn][2] = 0.0f;
        o_acc[dn][3] = 0.0f;
    }

    __syncthreads();

    __shared__ int sh_blk[8];
    const bool is_sparse = (sel_blocks != nullptr);
    const int n_sel_blks = is_sparse ? sel_counts[q_blk] : ((kv_end + 3) >> 2);
    const int n_tiles = is_sparse ? ((n_sel_blks + 7) >> 3) : ((kv_end + 31) >> 5);
    const int* q_sel_ptr = is_sparse ? (sel_blocks + (size_t)q_blk * max_sel) : nullptr;

    // 2. Main loop over KV tiles of BK = 32 tokens (8 compressed blocks of 4 tokens).
    for (int tile_i = 0; tile_i < n_tiles; ++tile_i) {
        const int p0 = tile_i * 32;
        if (is_sparse) {
            if (tid_all < 8) {
                const int bi = tile_i * 8 + tid_all;
                sh_blk[tid_all] = (bi < n_sel_blks) ? q_sel_ptr[bi] : -1;
            }
            __syncthreads();
        }
        // 2a. Load K tile into sh_k[32][128] using all 256 threads (8 threads/tok, 2 groups/thread).
        {
            const int j = tid_all >> 3;     // 0..31
            const int blk32 = tid_all & 7;  // 0..7 (2 groups of 16 elems = 32 elems = 16 u32)
            const int p = is_sparse
                ? ((sh_blk[j >> 2] >= 0) ? (sh_blk[j >> 2] * 4 + (j & 3)) : kv_end)
                : (p0 + j);
            const int swiz = (j & 7) << 2;
            const int col_start = blk32 * 16;
            if (p < kv_end) {
                const size_t slot = (size_t)p * nkv + kvh;
                if (!is_bf16) {
                    const uint2* kc_ptr = reinterpret_cast<const uint2*>(kv_k_codes + slot * 128);
                    const uint8_t* ks_ptr = kv_k_scales + slot * 16;
                    #pragma unroll
                    for (int ig = 0; ig < 2; ++ig) {
                        const int g = blk32 * 2 + ig;
                        uint4 lo, hi;
                        dequant_nvfp4_group16_to_bf16x8(kc_ptr[g], ks_ptr[g], lo, hi);
                        const int c0 = col_start + ig * 8;
                        sh_k[j][(c0 + 0) ^ swiz] = lo.x;
                        sh_k[j][(c0 + 1) ^ swiz] = lo.y;
                        sh_k[j][(c0 + 2) ^ swiz] = lo.z;
                        sh_k[j][(c0 + 3) ^ swiz] = lo.w;
                        sh_k[j][(c0 + 4) ^ swiz] = hi.x;
                        sh_k[j][(c0 + 5) ^ swiz] = hi.y;
                        sh_k[j][(c0 + 6) ^ swiz] = hi.z;
                        sh_k[j][(c0 + 7) ^ swiz] = hi.w;
                    }
                } else {
                    const uint4* kb_ptr = reinterpret_cast<const uint4*>(kv_k_bf16 + slot * 256) + blk32 * 4;
                    #pragma unroll
                    for (int i4 = 0; i4 < 4; ++i4) {
                        const uint4 v = kb_ptr[i4];
                        const int c0 = col_start + i4 * 4;
                        sh_k[j][(c0 + 0) ^ swiz] = v.x;
                        sh_k[j][(c0 + 1) ^ swiz] = v.y;
                        sh_k[j][(c0 + 2) ^ swiz] = v.z;
                        sh_k[j][(c0 + 3) ^ swiz] = v.w;
                    }
                }
            } else {
                #pragma unroll
                for (int c = 0; c < 16; ++c) {
                    sh_k[j][(col_start + c) ^ swiz] = 0u;
                }
            }
        }
        __syncthreads();

        // 2b. Compute partial S[16 x 32] over this warp's D-half (8 k-steps = 128 dims).
        float s_acc[4][4] = {
            {0.f, 0.f, 0.f, 0.f},
            {0.f, 0.f, 0.f, 0.f},
            {0.f, 0.f, 0.f, 0.f},
            {0.f, 0.f, 0.f, 0.f}
        };
        #pragma unroll
        for (int ks_off = 0; ks_off < 8; ++ks_off) {
            const int ks = ks_start + ks_off;
            const int c0 = ks * 8 + tid;
            const int c1 = c0 + 4;
            const uint32_t ah0 = sh_q_hi[row0][c0 ^ q_swiz0];
            const uint32_t ah1 = sh_q_hi[row1][c0 ^ q_swiz1];
            const uint32_t ah2 = sh_q_hi[row0][c1 ^ q_swiz0];
            const uint32_t ah3 = sh_q_hi[row1][c1 ^ q_swiz1];
            const uint32_t al0 = sh_q_lo[row0][c0 ^ q_swiz0];
            const uint32_t al1 = sh_q_lo[row1][c0 ^ q_swiz1];
            const uint32_t al2 = sh_q_lo[row0][c1 ^ q_swiz0];
            const uint32_t al3 = sh_q_lo[row1][c1 ^ q_swiz1];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int k_row = nt * 8 + groupID;
                const uint32_t b0 = sh_k[k_row][c0 ^ k_swiz];
                const uint32_t b1 = sh_k[k_row][c1 ^ k_swiz];
                mma_m16n8k16_bf16(
                    s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
                    ah0, ah1, ah2, ah3, b0, b1
                );
                mma_m16n8k16_bf16(
                    s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
                    al0, al1, al2, al3, b0, b1
                );
            }
        }
        __syncthreads();

        // 2b-reduce: combine w_d=0 and w_d=1 partial S via sh_s[w_q][lane][0..15] (only 8 KiB inside sh_kv).
        if (w_d == 1) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                sh_s[w_q][lane][nt * 4 + 0] = s_acc[nt][0];
                sh_s[w_q][lane][nt * 4 + 1] = s_acc[nt][1];
                sh_s[w_q][lane][nt * 4 + 2] = s_acc[nt][2];
                sh_s[w_q][lane][nt * 4 + 3] = s_acc[nt][3];
            }
        }
        __syncthreads();
        if (w_d == 0) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s_acc[nt][0] += sh_s[w_q][lane][nt * 4 + 0];
                s_acc[nt][1] += sh_s[w_q][lane][nt * 4 + 1];
                s_acc[nt][2] += sh_s[w_q][lane][nt * 4 + 2];
                s_acc[nt][3] += sh_s[w_q][lane][nt * 4 + 3];
                sh_s[w_q][lane][nt * 4 + 0] = s_acc[nt][0];
                sh_s[w_q][lane][nt * 4 + 1] = s_acc[nt][1];
                sh_s[w_q][lane][nt * 4 + 2] = s_acc[nt][2];
                sh_s[w_q][lane][nt * 4 + 3] = s_acc[nt][3];
            }
        }
        __syncthreads();
        if (w_d == 1) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s_acc[nt][0] = sh_s[w_q][lane][nt * 4 + 0];
                s_acc[nt][1] = sh_s[w_q][lane][nt * 4 + 1];
                s_acc[nt][2] = sh_s[w_q][lane][nt * 4 + 2];
                s_acc[nt][3] = sh_s[w_q][lane][nt * 4 + 3];
            }
        }
        __syncthreads();

        // 2c. Load V tile [p0 .. p0+32) transposed into sh_vt[256][16] using all 256 threads!
        // 16 token-pairs x 16 groups of 16 dims = 256 -> EXACTLY 1 group of 16 dims per thread!
        {
            const int j_pair = tid_all >> 4; // 0..15
            const int g = tid_all & 15;      // 0..15 (dims g*16 .. g*16+15)
            const int blk_v = is_sparse ? sh_blk[j_pair >> 1] : -2;
            const int p_even = is_sparse
                ? ((blk_v >= 0) ? (blk_v * 4 + ((j_pair & 1) << 1)) : kv_end)
                : (p0 + j_pair * 2);
            const int p_odd = (p_even < kv_end) ? (p_even + 1) : kv_end;
            const int d_base = g * 16;

            uint32_t v0_u32[8];
            uint32_t v1_u32[8];

            if (p_even < kv_end) {
                const size_t slot0 = (size_t)p_even * nkv + kvh;
                if (!is_bf16) {
                    const uint2 vc = reinterpret_cast<const uint2*>(kv_v_codes + slot0 * 128)[g];
                    const uint8_t vs = kv_v_scales[slot0 * 16 + g];
                    uint4 lo, hi;
                    dequant_nvfp4_group16_to_bf16x8(vc, vs, lo, hi);
                    v0_u32[0] = lo.x; v0_u32[1] = lo.y; v0_u32[2] = lo.z; v0_u32[3] = lo.w;
                    v0_u32[4] = hi.x; v0_u32[5] = hi.y; v0_u32[6] = hi.z; v0_u32[7] = hi.w;
                } else {
                    const uint4* vb = reinterpret_cast<const uint4*>(kv_v_bf16 + slot0 * 256) + g * 2;
                    uint4 lo = vb[0], hi = vb[1];
                    v0_u32[0] = lo.x; v0_u32[1] = lo.y; v0_u32[2] = lo.z; v0_u32[3] = lo.w;
                    v0_u32[4] = hi.x; v0_u32[5] = hi.y; v0_u32[6] = hi.z; v0_u32[7] = hi.w;
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) v0_u32[i] = 0u;
            }

            if (p_odd < kv_end) {
                const size_t slot1 = (size_t)p_odd * nkv + kvh;
                if (!is_bf16) {
                    const uint2 vc = reinterpret_cast<const uint2*>(kv_v_codes + slot1 * 128)[g];
                    const uint8_t vs = kv_v_scales[slot1 * 16 + g];
                    uint4 lo, hi;
                    dequant_nvfp4_group16_to_bf16x8(vc, vs, lo, hi);
                    v1_u32[0] = lo.x; v1_u32[1] = lo.y; v1_u32[2] = lo.z; v1_u32[3] = lo.w;
                    v1_u32[4] = hi.x; v1_u32[5] = hi.y; v1_u32[6] = hi.z; v1_u32[7] = hi.w;
                } else {
                    const uint4* vb = reinterpret_cast<const uint4*>(kv_v_bf16 + slot1 * 256) + g * 2;
                    uint4 lo = vb[0], hi = vb[1];
                    v1_u32[0] = lo.x; v1_u32[1] = lo.y; v1_u32[2] = lo.z; v1_u32[3] = lo.w;
                    v1_u32[4] = hi.x; v1_u32[5] = hi.y; v1_u32[6] = hi.z; v1_u32[7] = hi.w;
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) v1_u32[i] = 0u;
            }

            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d_ev = d_base + i * 2;
                const int d_od = d_ev + 1;
                const uint32_t p_ev = (v0_u32[i] & 0xFFFFu) | ((v1_u32[i] & 0xFFFFu) << 16);
                const uint32_t p_od = (v0_u32[i] >> 16) | (v1_u32[i] & 0xFFFF0000u);
                const int swiz_d = ((d_ev >> 1) & 3) << 2;
                sh_vt[d_ev][j_pair ^ swiz_d] = p_ev;
                sh_vt[d_od][j_pair ^ swiz_d] = p_od;
            }
        }

        // 2d. Causal mask (only on diagonal/boundary tiles or sparse tail tiles) + online softmax.
        if (is_sparse) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int b = sh_blk[nt * 2 + (tid >> 1)];
                const int kc0 = (b >= 0) ? (b * 4 + ((tid & 1) << 1)) : 0x7fffffff;
                const int kc1 = (b >= 0) ? (kc0 + 1) : 0x7fffffff;
                if (kc0 > q_pos0) s_acc[nt][0] = -INFINITY;
                if (kc1 > q_pos0) s_acc[nt][1] = -INFINITY;
                if (kc0 > q_pos1) s_acc[nt][2] = -INFINITY;
                if (kc1 > q_pos1) s_acc[nt][3] = -INFINITY;
            }
        } else if (p0 + 32 > kv_unmasked_end) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int kc0 = p0 + nt * 8 + tid * 2;
                const int kc1 = kc0 + 1;
                if (kc0 > q_pos0) s_acc[nt][0] = -INFINITY;
                if (kc1 > q_pos0) s_acc[nt][1] = -INFINITY;
                if (kc0 > q_pos1) s_acc[nt][2] = -INFINITY;
                if (kc1 > q_pos1) s_acc[nt][3] = -INFINITY;
            }
        }

        float mt0 = -INFINITY, mt1 = -INFINITY;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            mt0 = fmaxf(mt0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
            mt1 = fmaxf(mt1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
        }
        mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 1));
        mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 2));
        mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFu, mt1, 1));
        mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFu, mt1, 2));

        float m0_new = fmaxf(m0, mt0);
        float alpha0 = (m0 == -INFINITY || mt0 == -INFINITY) ? ((m0 == -INFINITY) ? 0.0f : 1.0f) : expf(m0 - m0_new);
        float m1_new = fmaxf(m1, mt1);
        float alpha1 = (m1 == -INFINITY || mt1 == -INFINITY) ? ((m1 == -INFINITY) ? 0.0f : 1.0f) : expf(m1 - m1_new);

        if (alpha0 != 1.0f || alpha1 != 1.0f) {
            #pragma unroll
            for (int dn = 0; dn < 16; ++dn) {
                o_acc[dn][0] *= alpha0;
                o_acc[dn][1] *= alpha0;
                o_acc[dn][2] *= alpha1;
                o_acc[dn][3] *= alpha1;
            }
        }
        l0 *= alpha0;
        l1 *= alpha1;
        if (mt0 != -INFINITY) m0 = m0_new;
        if (mt1 != -INFINITY) m1 = m1_new;

        float lt0 = 0.0f, lt1 = 0.0f;
        float p_val[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            p_val[nt][0] = (s_acc[nt][0] == -INFINITY) ? 0.0f : expf(s_acc[nt][0] - m0);
            p_val[nt][1] = (s_acc[nt][1] == -INFINITY) ? 0.0f : expf(s_acc[nt][1] - m0);
            p_val[nt][2] = (s_acc[nt][2] == -INFINITY) ? 0.0f : expf(s_acc[nt][2] - m1);
            p_val[nt][3] = (s_acc[nt][3] == -INFINITY) ? 0.0f : expf(s_acc[nt][3] - m1);
            lt0 += p_val[nt][0] + p_val[nt][1];
            lt1 += p_val[nt][2] + p_val[nt][3];
        }
        lt0 += __shfl_xor_sync(0xFFFFFFFFu, lt0, 1);
        lt0 += __shfl_xor_sync(0xFFFFFFFFu, lt0, 2);
        lt1 += __shfl_xor_sync(0xFFFFFFFFu, lt1, 1);
        lt1 += __shfl_xor_sync(0xFFFFFFFFu, lt1, 2);
        l0 += lt0;
        l1 += lt1;

        uint32_t ph[2][4], pl[2][4];
        f32x2_to_bf16x2_hilo(p_val[0][0], p_val[0][1], ph[0][0], pl[0][0]);
        f32x2_to_bf16x2_hilo(p_val[0][2], p_val[0][3], ph[0][1], pl[0][1]);
        f32x2_to_bf16x2_hilo(p_val[1][0], p_val[1][1], ph[0][2], pl[0][2]);
        f32x2_to_bf16x2_hilo(p_val[1][2], p_val[1][3], ph[0][3], pl[0][3]);

        f32x2_to_bf16x2_hilo(p_val[2][0], p_val[2][1], ph[1][0], pl[1][0]);
        f32x2_to_bf16x2_hilo(p_val[2][2], p_val[2][3], ph[1][1], pl[1][1]);
        f32x2_to_bf16x2_hilo(p_val[3][0], p_val[3][1], ph[1][2], pl[1][2]);
        f32x2_to_bf16x2_hilo(p_val[3][2], p_val[3][3], ph[1][3], pl[1][3]);

        __syncthreads();

        // 2e. Compute O_acc[16 x 128] += (P_hi + P_lo) * V for this warp's 128-col D-half.
        const int v_swiz = ((groupID >> 1) & 3) << 2;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int jp0 = (ks * 8 + tid) ^ v_swiz;
            const int jp1 = (ks * 8 + 4 + tid) ^ v_swiz;
            #pragma unroll
            for (int dn = 0; dn < 16; ++dn) {
                const int d = (dn_start + dn) * 8 + groupID;
                const uint32_t b0 = sh_vt[d][jp0];
                const uint32_t b1 = sh_vt[d][jp1];
                mma_m16n8k16_bf16(
                    o_acc[dn][0], o_acc[dn][1], o_acc[dn][2], o_acc[dn][3],
                    ph[ks][0], ph[ks][1], ph[ks][2], ph[ks][3],
                    b0, b1
                );
                mma_m16n8k16_bf16(
                    o_acc[dn][0], o_acc[dn][1], o_acc[dn][2], o_acc[dn][3],
                    pl[ks][0], pl[ks][1], pl[ks][2], pl[ks][3],
                    b0, b1
                );
            }
        }
        __syncthreads();
    }

    // 3. Epilogue: each warp writes its own 128 output columns.
    if (tok0 < T) {
        const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        const int h0 = kvh * group + h0_in_grp;
        const size_t base0 = ((size_t)tok0 * nh + h0) * 256;
        #pragma unroll
        for (int dn = 0; dn < 16; ++dn) {
            const int d0 = (dn_start + dn) * 8 + tid * 2;
            const float2 g = *reinterpret_cast<const float2*>(gate_in + base0 + d0);
            *reinterpret_cast<float2*>(out + base0 + d0) = make_float2(
                (o_acc[dn][0] * inv_l0) * sigmoid_f(g.x),
                (o_acc[dn][1] * inv_l0) * sigmoid_f(g.y)
            );
        }
    }
    if (tok1 < T) {
        const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        const int h1 = kvh * group + h1_in_grp;
        const size_t base1 = ((size_t)tok1 * nh + h1) * 256;
        #pragma unroll
        for (int dn = 0; dn < 16; ++dn) {
            const int d0 = (dn_start + dn) * 8 + tid * 2;
            const float2 g = *reinterpret_cast<const float2*>(gate_in + base1 + d0);
            *reinterpret_cast<float2*>(out + base1 + d0) = make_float2(
                (o_acc[dn][2] * inv_l1) * sigmoid_f(g.x),
                (o_acc[dn][3] * inv_l1) * sigmoid_f(g.y)
            );
        }
    }
}

extern "C" int phonon_qsa_prep_and_kv_append_dev(
    const float* q_gate,
    const float* k_raw,
    const float* v_raw,
    const float* q_norm_w,
    const float* k_norm_w,
    float* q_out,
    float* gate_out,
    uint8_t* kv_k_codes,
    uint8_t* kv_k_scales,
    uint8_t* kv_v_codes,
    uint8_t* kv_v_scales,
    uint16_t* kv_k_bf16,
    uint16_t* kv_v_bf16,
    int start_pos,
    int T,
    int nh,
    int nkv,
    int head_dim,
    int rotary_dim,
    double rope_theta,
    float eps,
    int is_bf16,
    void* stream
) {
    if (T <= 0) return 0;
    if (head_dim != 256) return 1;
    dim3 grid(nh + nkv, T, 1);
    qsa_prep_and_kv_append_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        q_gate, k_raw, v_raw, q_norm_w, k_norm_w, q_out, gate_out,
        kv_k_codes, kv_k_scales, kv_v_codes, kv_v_scales, kv_k_bf16, kv_v_bf16,
        start_pos, nullptr, T, nh, nkv, rotary_dim, rope_theta, eps, is_bf16
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int phonon_qsa_prep_and_kv_append_pos_dev(
    const float* q_gate,
    const float* k_raw,
    const float* v_raw,
    const float* q_norm_w,
    const float* k_norm_w,
    float* q_out,
    float* gate_out,
    uint8_t* kv_k_codes,
    uint8_t* kv_k_scales,
    uint8_t* kv_v_codes,
    uint8_t* kv_v_scales,
    uint16_t* kv_k_bf16,
    uint16_t* kv_v_bf16,
    const int* start_pos_dev,
    int T,
    int nh,
    int nkv,
    int head_dim,
    int rotary_dim,
    double rope_theta,
    float eps,
    int is_bf16,
    void* stream
) {
    if (T <= 0) return 0;
    if (head_dim != 256 || !start_pos_dev) return 1;
    dim3 grid(nh + nkv, T, 1);
    qsa_prep_and_kv_append_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        q_gate, k_raw, v_raw, q_norm_w, k_norm_w, q_out, gate_out,
        kv_k_codes, kv_k_scales, kv_v_codes, kv_v_scales, kv_k_bf16, kv_v_bf16,
        0, start_pos_dev, T, nh, nkv, rotary_dim, rope_theta, eps, is_bf16
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int phonon_qsa_gqa_dev(
    const float* q_in,
    const float* gate_in,
    const uint8_t* kv_k_codes,
    const uint8_t* kv_k_scales,
    const uint8_t* kv_v_codes,
    const uint8_t* kv_v_scales,
    const uint16_t* kv_k_bf16,
    const uint16_t* kv_v_bf16,
    float* partial_acc,
    float* partial_m,
    float* partial_l,
    float* out,
    int start_pos,
    int T,
    int nh,
    int nkv,
    int head_dim,
    int max_splits,
    int is_bf16,
    void* stream
) {
    if (T <= 0) return 0;
    if (head_dim != 256) return 1;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const int group = (nkv > 0 && (nh % nkv) == 0) ? (nh / nkv) : 0;
    const bool use_warp_gqa = (group >= 1 && group <= 8);
    const bool use_flash_gqa = (group == 1 || group == 2 || group == 4 || group == 8);

    if (use_warp_gqa && (T <= 4 || (T <= 8 && start_pos > 0)) && max_splits >= 1) {
        const size_t tok_stride = static_cast<size_t>(nh) * 256;
        int tok = 0;
        while (tok < T) {
            const int rem = T - tok;
            const int step = (rem >= 4) ? 4 : rem;
            const float* q_blk = q_in + static_cast<size_t>(tok) * tok_stride;
            const float* g_blk = gate_in + static_cast<size_t>(tok) * tok_stride;
            float* o_blk = out + static_cast<size_t>(tok) * tok_stride;
            const int blk_pos = start_pos + tok;
            const int max_causal_len = blk_pos + step;
            int chunk = 64;
            if (max_causal_len > 64 * max_splits) {
                chunk = (max_causal_len <= 256 * max_splits) ? 256
                      : (((max_causal_len + max_splits - 1) / max_splits + 15) & ~15);
            }
            int splits = (max_causal_len + chunk - 1) / chunk;
            if (splits < 1) splits = 1;
            if (splits > max_splits) splits = max_splits;
            dim3 g1(nkv, splits, 1);
            cudaError_t err = cudaSuccess;
            if (step == 4) {
                err = launch_pdl(qsa_gqa_split_stage1_multi_q_warp_kernel<4>, g1, dim3(group * 32), 0, s,
                    q_blk, kv_k_codes, kv_k_scales, kv_v_codes, kv_v_scales, kv_k_bf16, kv_v_bf16,
                    partial_acc, partial_m, partial_l, blk_pos, nullptr, nh, nkv, splits, is_bf16);
            } else if (step == 3) {
                err = launch_pdl(qsa_gqa_split_stage1_multi_q_warp_kernel<3>, g1, dim3(group * 32), 0, s,
                    q_blk, kv_k_codes, kv_k_scales, kv_v_codes, kv_v_scales, kv_k_bf16, kv_v_bf16,
                    partial_acc, partial_m, partial_l, blk_pos, nullptr, nh, nkv, splits, is_bf16);
            } else if (step == 2) {
                err = launch_pdl(qsa_gqa_split_stage1_multi_q_warp_kernel<2>, g1, dim3(group * 32), 0, s,
                    q_blk, kv_k_codes, kv_k_scales, kv_v_codes, kv_v_scales, kv_k_bf16, kv_v_bf16,
                    partial_acc, partial_m, partial_l, blk_pos, nullptr, nh, nkv, splits, is_bf16);
            } else {
                err = launch_pdl(qsa_gqa_split_stage1_multi_q_warp_kernel<1>, g1, dim3(group * 32), 0, s,
                    q_blk, kv_k_codes, kv_k_scales, kv_v_codes, kv_v_scales, kv_k_bf16, kv_v_bf16,
                    partial_acc, partial_m, partial_l, blk_pos, nullptr, nh, nkv, splits, is_bf16);
            }
            if (err != cudaSuccess) return static_cast<int>(err);
            err = launch_pdl(qsa_gqa_split_stage2_multi_q_kernel, dim3(nh, step, 1), dim3(256), 0, s,
                partial_acc, partial_m, partial_l, g_blk, o_blk, nh, splits, step, (const int*)nullptr);
            if (err != cudaSuccess) return static_cast<int>(err);
            tok += step;
        }
        return 0;
    }

    if (T <= 4 || (T <= 8 && start_pos > 0)) {
        const size_t tok_stride = static_cast<size_t>(nh) * 256;
        for (int tok = 0; tok < T; ++tok) {
            const float* q_tok = q_in + static_cast<size_t>(tok) * tok_stride;
            const float* g_tok = gate_in + static_cast<size_t>(tok) * tok_stride;
            float* o_tok = out + static_cast<size_t>(tok) * tok_stride;
            const int tok_pos = start_pos + tok;
            const int causal_len = tok_pos + 1;
            if (causal_len >= 128 && max_splits >= 2) {
                int splits = (causal_len + 63) / 64;
                if (splits > max_splits) splits = max_splits;
                if (use_warp_gqa) {
                    dim3 g1(nkv, splits, 1);
                    qsa_gqa_split_stage1_warp_kernel<<<g1, group * 32, 0, s>>>(
                        q_tok, kv_k_codes, kv_k_scales, kv_v_codes, kv_v_scales, kv_k_bf16, kv_v_bf16,
                        partial_acc, partial_m, partial_l, causal_len, nh, nkv, splits, is_bf16
                    );
                } else {
                    dim3 g1(nh, splits, 1);
                    qsa_gqa_split_stage1_kernel<<<g1, 256, 0, s>>>(
                        q_tok, kv_k_codes, kv_k_scales, kv_v_codes, kv_v_scales, kv_k_bf16, kv_v_bf16,
                        partial_acc, partial_m, partial_l, causal_len, nh, nkv, splits, is_bf16
                    );
                }
                qsa_gqa_split_stage2_kernel<<<nh, 256, 0, s>>>(
                    partial_acc, partial_m, partial_l, g_tok, o_tok, nh, splits
                );
            } else if (use_warp_gqa) {
                dim3 grid(nkv, 1, 1);
                qsa_gqa_direct_warp_kernel<<<grid, group * 32, 0, s>>>(
                    q_tok, g_tok, kv_k_codes, kv_k_scales, kv_v_codes, kv_v_scales, kv_k_bf16, kv_v_bf16,
                    o_tok, tok_pos, 1, nh, nkv, is_bf16
                );
            } else {
                dim3 grid(nh, 1, 1);
                qsa_gqa_direct_kernel<<<grid, 256, 0, s>>>(
                    q_tok, g_tok, kv_k_codes, kv_k_scales, kv_v_codes, kv_v_scales, kv_k_bf16, kv_v_bf16,
                    o_tok, tok_pos, 1, nh, nkv, is_bf16
                );
            }
        }
    } else if (use_flash_gqa && T >= 16) {
        constexpr size_t FLASH_SMEM_BYTES = 80 * 1024;
        static bool flash_smem_configured = false;
        if (!flash_smem_configured) {
            cudaFuncSetAttribute(
                qsa_gqa_flash_prefill_kernel,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(FLASH_SMEM_BYTES)
            );
            flash_smem_configured = true;
        }
        const int bq_tok = 64 / group;
        dim3 grid(nkv, (T + bq_tok - 1) / bq_tok, 1);
        qsa_gqa_flash_prefill_kernel<<<grid, 256, FLASH_SMEM_BYTES, s>>>(
            q_in, gate_in, kv_k_codes, kv_k_scales, kv_v_codes, kv_v_scales, kv_k_bf16, kv_v_bf16,
            out, start_pos, T, nh, nkv, is_bf16, nullptr, nullptr, 0
        );
    } else if (use_warp_gqa) {
        dim3 grid(nkv, T, 1);
        qsa_gqa_direct_warp_kernel<<<grid, group * 32, 0, s>>>(
            q_in, gate_in, kv_k_codes, kv_k_scales, kv_v_codes, kv_v_scales, kv_k_bf16, kv_v_bf16,
            out, start_pos, T, nh, nkv, is_bf16
        );
    } else {
        dim3 grid(nh, T, 1);
        qsa_gqa_direct_kernel<<<grid, 256, 0, s>>>(
            q_in, gate_in, kv_k_codes, kv_k_scales, kv_v_codes, kv_v_scales, kv_k_bf16, kv_v_bf16,
            out, start_pos, T, nh, nkv, is_bf16
        );
    }
    return static_cast<int>(cudaGetLastError());
}


extern "C" int phonon_qsa_gqa_pos_dev(
    const float* q_in,
    const float* gate_in,
    const uint8_t* kv_k_codes,
    const uint8_t* kv_k_scales,
    const uint8_t* kv_v_codes,
    const uint8_t* kv_v_scales,
    const uint16_t* kv_k_bf16,
    const uint16_t* kv_v_bf16,
    float* partial_acc,
    float* partial_m,
    float* partial_l,
    float* out,
    const int* start_pos_dev,
    int T,
    int nh,
    int nkv,
    int head_dim,
    int fixed_splits,
    int is_bf16,
    void* stream
) {
    if (T <= 0 || T > 8) return 1;
    if (head_dim != 256 || !start_pos_dev || fixed_splits < 1) return 1;
    const int group = (nkv > 0 && (nh % nkv) == 0) ? (nh / nkv) : 0;
    if (group < 1 || group > 8) return 1;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    dim3 g1(nkv, fixed_splits, 1);
    cudaError_t err = cudaSuccess;
    if (T == 8) {
        err = launch_pdl(qsa_gqa_split_stage1_multi_q_warp_kernel<8>, g1, dim3(group * 32), 0, s,
            q_in, kv_k_codes, kv_k_scales, kv_v_codes, kv_v_scales, kv_k_bf16, kv_v_bf16,
            partial_acc, partial_m, partial_l, 0, start_pos_dev, nh, nkv, fixed_splits, is_bf16);
    } else if (T == 7) {
        err = launch_pdl(qsa_gqa_split_stage1_multi_q_warp_kernel<7>, g1, dim3(group * 32), 0, s,
            q_in, kv_k_codes, kv_k_scales, kv_v_codes, kv_v_scales, kv_k_bf16, kv_v_bf16,
            partial_acc, partial_m, partial_l, 0, start_pos_dev, nh, nkv, fixed_splits, is_bf16);
    } else if (T == 6) {
        err = launch_pdl(qsa_gqa_split_stage1_multi_q_warp_kernel<6>, g1, dim3(group * 32), 0, s,
            q_in, kv_k_codes, kv_k_scales, kv_v_codes, kv_v_scales, kv_k_bf16, kv_v_bf16,
            partial_acc, partial_m, partial_l, 0, start_pos_dev, nh, nkv, fixed_splits, is_bf16);
    } else if (T == 5) {
        err = launch_pdl(qsa_gqa_split_stage1_multi_q_warp_kernel<5>, g1, dim3(group * 32), 0, s,
            q_in, kv_k_codes, kv_k_scales, kv_v_codes, kv_v_scales, kv_k_bf16, kv_v_bf16,
            partial_acc, partial_m, partial_l, 0, start_pos_dev, nh, nkv, fixed_splits, is_bf16);
    } else if (T == 4) {
        err = launch_pdl(qsa_gqa_split_stage1_multi_q_warp_kernel<4>, g1, dim3(group * 32), 0, s,
            q_in, kv_k_codes, kv_k_scales, kv_v_codes, kv_v_scales, kv_k_bf16, kv_v_bf16,
            partial_acc, partial_m, partial_l, 0, start_pos_dev, nh, nkv, fixed_splits, is_bf16);
    } else if (T == 3) {
        err = launch_pdl(qsa_gqa_split_stage1_multi_q_warp_kernel<3>, g1, dim3(group * 32), 0, s,
            q_in, kv_k_codes, kv_k_scales, kv_v_codes, kv_v_scales, kv_k_bf16, kv_v_bf16,
            partial_acc, partial_m, partial_l, 0, start_pos_dev, nh, nkv, fixed_splits, is_bf16);
    } else if (T == 2) {
        err = launch_pdl(qsa_gqa_split_stage1_multi_q_warp_kernel<2>, g1, dim3(group * 32), 0, s,
            q_in, kv_k_codes, kv_k_scales, kv_v_codes, kv_v_scales, kv_k_bf16, kv_v_bf16,
            partial_acc, partial_m, partial_l, 0, start_pos_dev, nh, nkv, fixed_splits, is_bf16);
    } else {
        err = launch_pdl(qsa_gqa_split_stage1_multi_q_warp_kernel<1>, g1, dim3(group * 32), 0, s,
            q_in, kv_k_codes, kv_k_scales, kv_v_codes, kv_v_scales, kv_k_bf16, kv_v_bf16,
            partial_acc, partial_m, partial_l, 0, start_pos_dev, nh, nkv, fixed_splits, is_bf16);
    }
    if (err != cudaSuccess) return static_cast<int>(err);
    err = launch_pdl(qsa_gqa_split_stage2_multi_q_kernel, dim3(nh, T, 1), dim3(256), 0, s,
        partial_acc, partial_m, partial_l, gate_in, out, nh, fixed_splits, T, start_pos_dev);
    return static_cast<int>(err);
}

// ============================================================================
// Native QSA Sparse Indexer (Qwen4: 4 Q heads, 1 K head, dim=128, ratio=4, budget=2048)
// ============================================================================

__device__ __forceinline__ float block128_sum(float val, float* sh_red) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, off);
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) sh_red[warp] = val;
    __syncthreads();
    float total = 0.0f;
    if (warp == 0) {
        float wv = (lane < 4) ? sh_red[lane] : 0.0f;
        #pragma unroll
        for (int off = 2; off > 0; off >>= 1) {
            wv += __shfl_down_sync(0x0000000Fu, wv, off);
        }
        if (lane == 0) sh_red[0] = wv;
    }
    __syncthreads();
    total = sh_red[0];
    return total;
}

__global__ void qsa_indexer_prep_q_kernel(
    const float* __restrict__ idx_qk,      // [T, 640] (0..512 = 4*128 Q, 512..640 = 128 K)
    const float* __restrict__ q_norm_w,    // [128]
    __nv_bfloat16* __restrict__ idx_q_bf16,// [T, 4, 128]
    int start_pos,
    int T,
    int rotary_dim,
    double rope_theta,
    float eps
) {
    const int h = blockIdx.x;   // 0..3
    const int tok = blockIdx.y; // 0..T-1
    const int d = threadIdx.x;  // 0..127
    if (tok >= T || h >= 4 || d >= 128) return;

    __shared__ float sh_vec[128];
    __shared__ float sh_red[4];

    const float qv = idx_qk[(size_t)tok * 640 + h * 128 + d];
    const float ss = block128_sum(qv * qv, sh_red);
    const float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + eps);
    sh_vec[d] = qv * inv_rms * (1.0f + q_norm_w[d]);
    __syncthreads();

    float q_rot = sh_vec[d];
    const int half = rotary_dim >> 1;
    if (d < rotary_dim) {
        const int i = (d < half) ? d : (d - half);
        const float inv_freq = 1.0f / powf((float)rope_theta, (float)(2 * i) / (float)rotary_dim);
        float s, c;
        sincosf((float)(start_pos + tok) * inv_freq, &s, &c);
        const float x1 = sh_vec[i];
        const float x2 = sh_vec[i + half];
        q_rot = (d < half) ? (x1 * c - x2 * s) : (x2 * c + x1 * s);
    }
    idx_q_bf16[((size_t)tok * 4 + h) * 128 + d] = __float2bfloat16_rn(q_rot);
}

__global__ void qsa_indexer_compress_k_kernel(
    const float* __restrict__ idx_qk,         // [T, 640]
    const float* __restrict__ idx_k_raw_tail, // [4, 128]
    const float* __restrict__ k_norm_w,       // [128]
    uint8_t* __restrict__ idx_k_fp8,          // [max_blocks, 128]
    int start_pos,
    int T,
    int b0,
    int num_new_blocks,
    int rotary_dim,
    double rope_theta,
    float eps
) {
    const int bi = blockIdx.x;
    const int d = threadIdx.x; // 0..127
    if (bi >= num_new_blocks || d >= 128) return;
    const int b = b0 + bi;

    __shared__ float sh_vec[128];
    __shared__ float sh_red[4];

    float sum = 0.0f;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int p = b * 4 + r;
        if (p < start_pos) {
            sum += idx_k_raw_tail[r * 128 + d];
        } else {
            sum += idx_qk[(size_t)(p - start_pos) * 640 + 512 + d];
        }
    }
    const float kv = sum * 0.25f;
    const float ss = block128_sum(kv * kv, sh_red);
    const float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + eps);
    sh_vec[d] = kv * inv_rms * (1.0f + k_norm_w[d]);
    __syncthreads();

    float k_rot = sh_vec[d];
    const int half = rotary_dim >> 1;
    if (d < rotary_dim) {
        const int i = (d < half) ? d : (d - half);
        const float inv_freq = 1.0f / powf((float)rope_theta, (float)(2 * i) / (float)rotary_dim);
        float s, c;
        sincosf((float)(b * 4) * inv_freq, &s, &c);
        const float x1 = sh_vec[i];
        const float x2 = sh_vec[i + half];
        k_rot = (d < half) ? (x1 * c - x2 * s) : (x2 * c + x1 * s);
    }
    idx_k_fp8[(size_t)b * 128 + d] = f32_to_e4m3_dev(k_rot);
}

__global__ void qsa_indexer_save_tail_k_kernel(
    const float* __restrict__ idx_qk,
    float* __restrict__ idx_k_raw_tail,
    int start_pos,
    int T
) {
    const int r = blockIdx.x;
    const int d = threadIdx.x;
    const int end_pos = start_pos + T;
    const int tail_base = end_pos & ~3;
    const int p = tail_base + r;
    if (p >= start_pos && p < end_pos && d < 128) {
        idx_k_raw_tail[r * 128 + d] = idx_qk[(size_t)(p - start_pos) * 640 + 512 + d];
    }
}

__global__ __launch_bounds__(128) void qsa_indexer_score_groups_tc_kernel(
    const __nv_bfloat16* __restrict__ idx_q_bf16, // [T, 4, 128]
    const uint8_t* __restrict__ idx_k_fp8,        // [max_blocks, 128]
    float* __restrict__ group_scores,             // [strip_groups, score_stride]
    int start_pos,
    int T,
    int g0,
    int strip_groups,
    int score_stride
) {
    const int g_local = blockIdx.y;
    if (g_local >= strip_groups) return;
    const int g = g0 + g_local;
    const int q_tok0 = g * 8;
    const int past_blocks = (start_pos + q_tok0) >> 2;
    const int b_start = blockIdx.x * 128;
    if (b_start >= past_blocks) return;

    const int tid_all = threadIdx.x; // 0..127
    const int warp = tid_all >> 5;   // 0..3
    const int lane = tid_all & 31;
    const int groupID = lane >> 2;   // 0..7
    const int tid = lane & 3;        // 0..3
    const int w_m = warp >> 1;       // 0..1 (16 query rows each)
    const int w_n = warp & 1;        // 0..1 (16 K-block cols each)

    __shared__ uint32_t sh_q[32][64]; // 8 KiB: 32 query rows x 128 bf16
    __shared__ uint32_t sh_k[32][64]; // 8 KiB: 32 K blocks x 128 bf16
    __shared__ float sh_red[2][32];   // 256 B

    // Load 32 query rows (8 tokens x 4 heads) into sh_q[32][64]
    {
        const int r = tid_all >> 2; // 0..31
        const int c4 = tid_all & 3; // 0..3 (16 u32 = 32 bf16 per thread)
        const int tok = q_tok0 + (r >> 2);
        const int h = r & 3;
        if (tok < T) {
            const uint4* src = reinterpret_cast<const uint4*>(
                idx_q_bf16 + ((size_t)tok * 4 + h) * 128 + c4 * 32
            );
            uint4* dst = reinterpret_cast<uint4*>(&sh_q[r][c4 * 16]);
            #pragma unroll
            for (int i = 0; i < 4; ++i) dst[i] = src[i];
        } else {
            uint4* dst = reinterpret_cast<uint4*>(&sh_q[r][c4 * 16]);
            #pragma unroll
            for (int i = 0; i < 4; ++i) dst[i] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    __syncthreads();

    float* out_row = group_scores + (size_t)g_local * score_stride;

    for (int bt = 0; bt < 128; bt += 32) {
        const int b_base = b_start + bt;
        if (b_base >= past_blocks) break;

        // Dequant 32 K blocks [b_base..b_base+32) x 128 E4M3 -> BF16x2 in sh_k[32][64]
        {
            const int kb = tid_all >> 2; // 0..31
            const int c4 = tid_all & 3;  // 0..3 (32 e4m3 = 16 u32)
            const int b = b_base + kb;
            if (b < past_blocks) {
                const uint8_t* kp = idx_k_fp8 + (size_t)b * 128 + c4 * 32;
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    float f0 = e4m3_to_f32_dev(kp[2 * i + 0]);
                    float f1 = e4m3_to_f32_dev(kp[2 * i + 1]);
                    __nv_bfloat162 bf2 = __floats2bfloat162_rn(f0, f1);
                    sh_k[kb][c4 * 16 + i] = *reinterpret_cast<uint32_t*>(&bf2);
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 16; ++i) sh_k[kb][c4 * 16 + i] = 0u;
            }
        }
        __syncthreads();

        float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
        const int r0 = w_m * 16 + groupID;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int c0 = ks * 8 + tid;
            const int c1 = c0 + 4;
            const uint32_t a0 = sh_q[r0][c0];
            const uint32_t a1 = sh_q[r1][c0];
            const uint32_t a2 = sh_q[r0][c1];
            const uint32_t a3 = sh_q[r1][c1];
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int kr = w_n * 16 + nt * 8 + groupID;
                const uint32_t b0 = sh_k[kr][c0];
                const uint32_t b1 = sh_k[kr][c1];
                mma_m16n8k16_bf16(
                    acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                    a0, a1, a2, a3, b0, b1
                );
            }
        }

        // ReLU and sum across the 16 query rows in this warp (row0 + row1, then across groupID 0..7)
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            float s0 = fmaxf(0.0f, acc[nt][0]) + fmaxf(0.0f, acc[nt][2]);
            float s1 = fmaxf(0.0f, acc[nt][1]) + fmaxf(0.0f, acc[nt][3]);
            s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 4);
            s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 8);
            s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 16);
            s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 4);
            s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 8);
            s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 16);
            if (groupID == 0) {
                const int col0 = w_n * 16 + nt * 8 + tid * 2;
                sh_red[w_m][col0] = s0;
                sh_red[w_m][col0 + 1] = s1;
            }
        }
        __syncthreads();

        if (tid_all < 32 && (b_base + tid_all) < past_blocks) {
            out_row[b_base + tid_all] = sh_red[0][tid_all] + sh_red[1][tid_all];
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(256) void qsa_indexer_topk512_kernel(
    const float* __restrict__ group_scores, // [strip_groups, score_stride]
    int* __restrict__ sel_blocks,          // [total_groups, max_sel]
    int* __restrict__ sel_counts,          // [total_groups]
    int start_pos,
    int T,
    int g0,
    int strip_groups,
    int score_stride,
    int block_topk,
    int max_sel
) {
    const int g_local = blockIdx.x;
    if (g_local >= strip_groups) return;
    const int g = g0 + g_local;
    const int tid = threadIdx.x;
    const int q_tok0 = g * 8;
    const int tok_end = min(T, q_tok0 + 8);
    const int kv_end = start_pos + tok_end;
    const int past_blocks = (start_pos + q_tok0) >> 2;
    const int total_blocks = (kv_end + 3) >> 2;
    int* out_blk = sel_blocks + (size_t)g * max_sel;

    if (past_blocks <= block_topk) {
        for (int b = tid; b < total_blocks; b += 256) {
            out_blk[b] = b;
        }
        if (tid == 0) sel_counts[g] = total_blocks;
        return;
    }

    const float* scores = group_scores + (size_t)g_local * score_stride;
    __shared__ uint32_t hist[2048];
    __shared__ uint32_t sh_thresh;
    __shared__ uint32_t sh_out_cnt;

    for (int i = tid; i < 2048; i += 256) hist[i] = 0u;
    __syncthreads();

    for (int b = tid; b < past_blocks; b += 256) {
        uint32_t u = __float_as_uint(fmaxf(0.0f, scores[b]));
        uint32_t bin = u >> 20;
        if (bin > 2047u) bin = 2047u;
        atomicAdd(&hist[bin], 1u);
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t cnt = 0u;
        uint32_t th = 0u;
        for (int bin = 2047; bin >= 0; --bin) {
            cnt += hist[bin];
            if (cnt >= (uint32_t)block_topk) {
                th = (uint32_t)bin;
                break;
            }
        }
        sh_thresh = th;
        sh_out_cnt = 0u;
    }
    __syncthreads();

    const uint32_t th = sh_thresh;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const uint32_t lane_mask = (1u << lane) - 1u;
    __shared__ uint32_t sh_warp_cnt[8];

    // Deterministic single-pass collection: strictly sorted b order!
    // Count how many blocks have bin > th; we take all of them plus the first (block_topk - strict_cnt) blocks with bin == th.
    __shared__ uint32_t sh_tie_budget;
    if (tid == 0) {
        uint32_t strict_cnt = 0u;
        for (int bin = 2047; bin > (int)th; --bin) strict_cnt += hist[bin];
        sh_tie_budget = ((uint32_t)block_topk > strict_cnt) ? ((uint32_t)block_topk - strict_cnt) : 0u;
        sh_out_cnt = 0u;
    }
    __syncthreads();

    uint32_t tie_rem = sh_tie_budget;
    uint32_t out_base = 0u;
    for (int b0 = 0; b0 < past_blocks; b0 += 256) {
        const int b = b0 + tid;
        bool is_gt = false;
        bool is_eq = false;
        if (b < past_blocks) {
            uint32_t u = __float_as_uint(fmaxf(0.0f, scores[b]));
            uint32_t bin = u >> 20;
            if (bin > 2047u) bin = 2047u;
            is_gt = (bin > th);
            is_eq = (bin == th);
        }
        // First compute deterministic tie-rank within this 256-block chunk
        uint32_t eq_mask = __ballot_sync(0xFFFFFFFFu, is_eq);
        if (lane == 0) sh_warp_cnt[warp] = __popc(eq_mask);
        __syncthreads();
        uint32_t eq_w_off = 0u;
        for (int w = 0; w < warp; ++w) eq_w_off += sh_warp_cnt[w];
        uint32_t eq_total = eq_w_off;
        for (int w = warp; w < 8; ++w) eq_total += sh_warp_cnt[w];
        uint32_t eq_rank = eq_w_off + __popc(eq_mask & lane_mask);
        bool take = is_gt || (is_eq && eq_rank < tie_rem);
        tie_rem = (tie_rem > eq_total) ? (tie_rem - eq_total) : 0u;
        __syncthreads();

        // Deterministic prefix-sum of taken blocks -> strictly increasing b order!
        uint32_t tk_mask = __ballot_sync(0xFFFFFFFFu, take);
        if (lane == 0) sh_warp_cnt[warp] = __popc(tk_mask);
        __syncthreads();
        uint32_t tk_w_off = 0u;
        for (int w = 0; w < warp; ++w) tk_w_off += sh_warp_cnt[w];
        uint32_t tk_total = tk_w_off;
        for (int w = warp; w < 8; ++w) tk_total += sh_warp_cnt[w];
        if (take) {
            uint32_t pos = out_base + tk_w_off + __popc(tk_mask & lane_mask);
            if (pos < (uint32_t)block_topk) out_blk[pos] = b;
        }
        out_base += tk_total;
        __syncthreads();
    }

    const int local_blocks = total_blocks - past_blocks;
    for (int i = tid; i < local_blocks; i += 256) {
        out_blk[block_topk + i] = past_blocks + i;
    }
    if (tid == 0) {
        sel_counts[g] = block_topk + local_blocks;
    }
}

extern "C" int phonon_qsa_indexer_prep_and_append_dev(
    const float* idx_qk_dev,
    const float* idx_q_norm_w_dev,
    const float* idx_k_norm_w_dev,
    void* idx_q_bf16_dev,
    uint8_t* idx_k_fp8_dev,
    float* idx_k_raw_tail_dev,
    int start_pos,
    int T,
    int rotary_dim,
    double rope_theta,
    float eps,
    void* stream
) {
    if (!idx_qk_dev || !idx_q_norm_w_dev || !idx_k_norm_w_dev || !idx_k_fp8_dev || !idx_k_raw_tail_dev || T <= 0) {
        return 1;
    }
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (idx_q_bf16_dev) {
        dim3 gq(4, T, 1);
        qsa_indexer_prep_q_kernel<<<gq, 128, 0, s>>>(
            idx_qk_dev, idx_q_norm_w_dev, static_cast<__nv_bfloat16*>(idx_q_bf16_dev),
            start_pos, T, rotary_dim, rope_theta, eps
        );
    }
    const int b0 = start_pos >> 2;
    const int b1 = (start_pos + T) >> 2;
    const int num_new = b1 - b0;
    if (num_new > 0) {
        qsa_indexer_compress_k_kernel<<<num_new, 128, 0, s>>>(
            idx_qk_dev, idx_k_raw_tail_dev, idx_k_norm_w_dev, idx_k_fp8_dev,
            start_pos, T, b0, num_new, rotary_dim, rope_theta, eps
        );
    }
    const int new_rem = (start_pos + T) & 3;
    if (new_rem > 0) {
        qsa_indexer_save_tail_k_kernel<<<new_rem, 128, 0, s>>>(
            idx_qk_dev, idx_k_raw_tail_dev, start_pos, T
        );
    }
    return static_cast<int>(cudaGetLastError());
}

extern "C" int phonon_qsa_gqa_sparse_prefill_dev(
    const float* q_in,
    const float* gate_in,
    const uint8_t* kv_k_codes,
    const uint8_t* kv_k_scales,
    const uint8_t* kv_v_codes,
    const uint8_t* kv_v_scales,
    const uint16_t* kv_k_bf16,
    const uint16_t* kv_v_bf16,
    const void* idx_q_bf16_dev,
    const uint8_t* idx_k_fp8_dev,
    float* idx_scores_dev,
    int* idx_sel_blocks_dev,
    int* idx_sel_counts_dev,
    float* out,
    int start_pos,
    int T,
    int nh,
    int nkv,
    int head_dim,
    int block_topk,
    int max_sel,
    int score_stride,
    int strip_cap,
    int is_bf16,
    void* stream
) {
    if (head_dim != 256 || T < 16 || nh != 16 || nkv != 2) return 1;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const int n_groups = (T + 7) >> 3;
    const int max_past_blocks = (start_pos + T) >> 2;

    for (int g0 = 0; g0 < n_groups; g0 += strip_cap) {
        const int sg = min(strip_cap, n_groups - g0);
        const int gx = (max_past_blocks + 127) >> 7;
        if (gx > 0) {
            dim3 grid_s(gx, sg, 1);
            qsa_indexer_score_groups_tc_kernel<<<grid_s, 128, 0, s>>>(
                static_cast<const __nv_bfloat16*>(idx_q_bf16_dev),
                idx_k_fp8_dev,
                idx_scores_dev,
                start_pos, T, g0, sg, score_stride
            );
        }
        qsa_indexer_topk512_kernel<<<sg, 256, 0, s>>>(
            idx_scores_dev, idx_sel_blocks_dev, idx_sel_counts_dev,
            start_pos, T, g0, sg, score_stride, block_topk, max_sel
        );
    }

    constexpr size_t FLASH_SMEM_BYTES = 80 * 1024;
    static bool flash_smem_configured = false;
    if (!flash_smem_configured) {
        cudaFuncSetAttribute(
            qsa_gqa_flash_prefill_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(FLASH_SMEM_BYTES)
        );
        flash_smem_configured = true;
    }
    dim3 grid(nkv, n_groups, 1);
    qsa_gqa_flash_prefill_kernel<<<grid, 256, FLASH_SMEM_BYTES, s>>>(
        q_in, gate_in, kv_k_codes, kv_k_scales, kv_v_codes, kv_v_scales, kv_k_bf16, kv_v_bf16,
        out, start_pos, T, nh, nkv, is_bf16, idx_sel_blocks_dev, idx_sel_counts_dev, max_sel
    );
    return static_cast<int>(cudaGetLastError());
}
