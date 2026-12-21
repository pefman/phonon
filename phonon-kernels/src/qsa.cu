// Hand-written CUDA kernels for Qwen4 Sparse Attention (QSA) + NVFP4/BF16 VRAM KV cache.
#include <cuda_runtime.h>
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
    int start_pos,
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
        return E2M1_LUT[nib] * s;
    }
}

// Kernel 2a: Direct causal GQA (used for prefill or short contexts; 1 CTA per (head, tok)).
// Grid: (nh, T, 1), Block: 256 threads.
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
    const float scale = 1.0f / 16.0f; // 1 / sqrt(256)

    size_t q_base = ((size_t)tok * nh + h) * 256;
    float q_d = q_in[q_base + d];

    __shared__ float sh_red[256];
    __shared__ float sh_scores[128];

    float out_val = 0.0f;
    if (causal_len <= 128) {
        float max_l = -INFINITY;
        for (int p = 0; p < causal_len; ++p) {
            size_t slot = (size_t)p * nkv + kvh;
            float k_d = load_kv_elem(slot, d, kv_k_codes, kv_k_scales, kv_k_bf16, is_bf16);
            float score = block256_sum_seq(q_d * k_d, sh_red) * scale;
            if (d == 0) sh_scores[p] = score;
            if (score > max_l) max_l = score;
        }
        __syncthreads();
        float sum_exp = 0.0f;
        for (int p = 0; p < causal_len; ++p) {
            sum_exp += (float)exp((double)(sh_scores[p] - max_l));
        }
        float inv_sum = 1.0f / sum_exp;
        for (int p = 0; p < causal_len; ++p) {
            size_t slot = (size_t)p * nkv + kvh;
            float w = (float)exp((double)(sh_scores[p] - max_l)) * inv_sum;
            float v_d = load_kv_elem(slot, d, kv_v_codes, kv_v_scales, kv_v_bf16, is_bf16);
            out_val += w * v_d;
        }
    } else {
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
        out_val = acc / l;
    }

    float g_d = gate_in[q_base + d];
    out[q_base + d] = out_val * sigmoid_f(g_d);
}

// Kernel 2b: Split-KV GQA stage 1 (for decode T=1 on long contexts up to 128K!).
// Grid: (nh, num_splits, 1), Block: 256 threads.
__global__ void qsa_gqa_split_stage1_kernel(
    const float* __restrict__ q_in,
    const uint8_t* __restrict__ kv_k_codes,
    const uint8_t* __restrict__ kv_k_scales,
    const uint8_t* __restrict__ kv_v_codes,
    const uint8_t* __restrict__ kv_v_scales,
    const uint16_t* __restrict__ kv_k_bf16,
    const uint16_t* __restrict__ kv_v_bf16,
    float* __restrict__ partial_acc, // [nh, num_splits, 256]
    float* __restrict__ partial_m,   // [nh, num_splits]
    float* __restrict__ partial_l,   // [nh, num_splits]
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
        float alpha = (m == -INFINITY) ? 0.0f : (float)exp((double)(m - m_new));
        float beta = (float)exp((double)(score - m_new));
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


// Fast GQA Warp-Per-Head Flash-style kernel for prefill & short-context direct attention.
// Grid: (nkv, T, 1), Block: group_size * 32 threads (256 for nh=16, nkv=2).
// Each warp handles 1 query head; each lane holds 8 elements of head_dim=256: d = lane + 32*r (r=0..7).
// All 8 warps collaboratively load BK=16 KV tokens into shared memory, eliminating 8x KV traffic
// and all block-level reduction barriers!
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
    float q[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        q[r] = q_in[q_base + lane + r * 32] * scale;
    }

    constexpr int BK = 16;
    // Shared memory: 16 * 256 floats for K (16 KiB) + 16 * 256 floats for V (16 KiB) = 32 KiB.
    __shared__ float sh_k[BK][256];
    __shared__ float sh_v[BK][256];

    float m = -INFINITY;
    float l = 0.0f;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const int nthreads = group * 32;
    for (int p0 = 0; p0 < causal_len; p0 += BK) {
        const int plen = min(BK, causal_len - p0);
        // Collaborative dequant of plen * 256 elements into sh_k and sh_v.
        // With nthreads=256, threadIdx.x = d directly -> 16 iterations, 100% coalesced!
        for (int idx = threadIdx.x; idx < plen * 256; idx += nthreads) {
            int j = idx >> 8;
            int d = idx & 255;
            size_t slot = (size_t)(p0 + j) * nkv + kvh;
            sh_k[j][d] = load_kv_elem(slot, d, kv_k_codes, kv_k_scales, kv_k_bf16, is_bf16);
            sh_v[j][d] = load_kv_elem(slot, d, kv_v_codes, kv_v_scales, kv_v_bf16, is_bf16);
        }
        __syncthreads();

        for (int j = 0; j < plen; ++j) {
            float dot = 0.0f;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                dot = fmaf(q[r], sh_k[j][lane + r * 32], dot);
            }
            // Warp-wide full reduction (all lanes get the sum directly!)
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
            }
            float m_new = fmaxf(m, dot);
            float alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
            float beta = expf(dot - m_new);
            l = l * alpha + beta;
            m = m_new;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                acc[r] = fmaf(acc[r], alpha, beta * sh_v[j][lane + r * 32]);
            }
        }
        __syncthreads();
    }

    const float inv_l = 1.0f / l;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        int d = lane + r * 32;
        float g_d = gate_in[q_base + d];
        out[q_base + d] = (acc[r] * inv_l) * sigmoid_f(g_d);
    }
}

// Fast GQA Warp-Per-Head Split-KV stage 1 for T=1 decode on mid/long contexts!
// Grid: (nkv, num_splits, 1), Block: group_size * 32 threads (256 for nh=16, nkv=2).
__global__ void qsa_gqa_split_stage1_warp_kernel(
    const float* __restrict__ q_in,
    const uint8_t* __restrict__ kv_k_codes,
    const uint8_t* __restrict__ kv_k_scales,
    const uint8_t* __restrict__ kv_v_codes,
    const uint8_t* __restrict__ kv_v_scales,
    const uint16_t* __restrict__ kv_k_bf16,
    const uint16_t* __restrict__ kv_v_bf16,
    float* __restrict__ partial_acc, // [nh, num_splits, 256]
    float* __restrict__ partial_m,   // [nh, num_splits]
    float* __restrict__ partial_l,   // [nh, num_splits]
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

    if (p_start >= p_end) {
        if (lane == 0) {
            partial_m[h * num_splits + sp] = -INFINITY;
            partial_l[h * num_splits + sp] = 0.0f;
        }
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            partial_acc[((size_t)h * num_splits + sp) * 256 + lane + r * 32] = 0.0f;
        }
        return;
    }

    const float scale = 1.0f / 16.0f;
    float q[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        q[r] = q_in[(size_t)h * 256 + lane + r * 32] * scale;
    }

    constexpr int BK = 16;
    __shared__ float sh_k[BK][256];
    __shared__ float sh_v[BK][256];

    float m = -INFINITY;
    float l = 0.0f;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const int nthreads = group * 32;
    for (int p0 = p_start; p0 < p_end; p0 += BK) {
        const int plen = min(BK, p_end - p0);
        for (int idx = threadIdx.x; idx < plen * 256; idx += nthreads) {
            int j = idx >> 8;
            int d = idx & 255;
            size_t slot = (size_t)(p0 + j) * nkv + kvh;
            sh_k[j][d] = load_kv_elem(slot, d, kv_k_codes, kv_k_scales, kv_k_bf16, is_bf16);
            sh_v[j][d] = load_kv_elem(slot, d, kv_v_codes, kv_v_scales, kv_v_bf16, is_bf16);
        }
        __syncthreads();

        for (int j = 0; j < plen; ++j) {
            float dot = 0.0f;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                dot = fmaf(q[r], sh_k[j][lane + r * 32], dot);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
            }
            float m_new = fmaxf(m, dot);
            float alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
            float beta = expf(dot - m_new);
            l = l * alpha + beta;
            m = m_new;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                acc[r] = fmaf(acc[r], alpha, beta * sh_v[j][lane + r * 32]);
            }
        }
        __syncthreads();
    }

    if (lane == 0) {
        partial_m[h * num_splits + sp] = m;
        partial_l[h * num_splits + sp] = l;
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        partial_acc[((size_t)h * num_splits + sp) * 256 + lane + r * 32] = acc[r];
    }
}

// Kernel 2c: Split-KV stage 2 combine + sigmoid output gate.
// Grid: (nh, 1, 1), Block: 256 threads.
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
        start_pos, T, nh, nkv, rotary_dim, rope_theta, eps, is_bf16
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
    if (T == 1 && (start_pos + 1) >= 128 && max_splits >= 2) {
        int causal_len = start_pos + 1;
        int splits = (causal_len + 63) / 64;
        if (splits > max_splits) splits = max_splits;
        if (use_warp_gqa) {
            dim3 g1(nkv, splits, 1);
            qsa_gqa_split_stage1_warp_kernel<<<g1, group * 32, 0, s>>>(
                q_in, kv_k_codes, kv_k_scales, kv_v_codes, kv_v_scales, kv_k_bf16, kv_v_bf16,
                partial_acc, partial_m, partial_l, causal_len, nh, nkv, splits, is_bf16
            );
        } else {
            dim3 g1(nh, splits, 1);
            qsa_gqa_split_stage1_kernel<<<g1, 256, 0, s>>>(
                q_in, kv_k_codes, kv_k_scales, kv_v_codes, kv_v_scales, kv_k_bf16, kv_v_bf16,
                partial_acc, partial_m, partial_l, causal_len, nh, nkv, splits, is_bf16
            );
        }
        qsa_gqa_split_stage2_kernel<<<nh, 256, 0, s>>>(
            partial_acc, partial_m, partial_l, gate_in, out, nh, splits
        );
    } else if (use_warp_gqa && (start_pos + T) > 128) {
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
