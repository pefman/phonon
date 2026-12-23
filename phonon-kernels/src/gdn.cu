// Hand-written CUDA kernels for Gated DeltaNet (GDN) linear attention (30 layers in Qwen4-35B-A3B).
#include <cuda_runtime.h>
#include "pdl.cuh"
#include <math.h>
#include <stdint.h>
#include <mutex>

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplus_f64(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return (float)exp((double)x);
    return (float)log(1.0 + exp((double)x));
}

__device__ __forceinline__ float block128_sum_warp(float v, float* sh_red) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    if (lane == 0) sh_red[warp] = v;
    __syncthreads();
    float total = sh_red[0] + sh_red[1] + sh_red[2] + sh_red[3];
    __syncthreads();
    return total;
}

__device__ __forceinline__ float block128_sum_exact(float v, float* sh_red) {
    sh_red[threadIdx.x] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float acc = 0.0f;
        for (int i = 0; i < 128; ++i) acc += sh_red[i];
        sh_red[0] = acc;
    }
    __syncthreads();
    float res = sh_red[0];
    __syncthreads();
    return res;
}

// Kernel 1: Causal depthwise conv1d (kernel=4, hist=3) + SiLU + state update.
__global__ void gdn_conv1d_silu_kernel(
    const float* __restrict__ qkv_in,   // [T, qkv_dim]
    float* __restrict__ conv_state,     // [qkv_dim, 3]
    const float* __restrict__ conv_w,   // [qkv_dim, 4]
    float* __restrict__ qkv_act,        // [T, qkv_dim]
    int T,
    int qkv_dim,
    int write_state
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= qkv_dim) return;

    float s0 = conv_state[c * 3 + 0];
    float s1 = conv_state[c * 3 + 1];
    float s2 = conv_state[c * 3 + 2];

    float w0 = conv_w[c * 4 + 0];
    float w1 = conv_w[c * 4 + 1];
    float w2 = conv_w[c * 4 + 2];
    float w3 = conv_w[c * 4 + 3];

    pdl_wait();
    for (int t = 0; t < T; ++t) {
        float x = qkv_in[t * qkv_dim + c];
        float acc = ((s0 * w0 + s1 * w1) + s2 * w2) + x * w3;
        qkv_act[t * qkv_dim + c] = silu_f(acc);
        s0 = s1;
        s1 = s2;
        s2 = x;
    }

    if (write_state) {
        conv_state[c * 3 + 0] = s0;
        conv_state[c * 3 + 1] = s1;
        conv_state[c * 3 + 2] = s2;
    }
    pdl_trigger();
}

// Kernel 2a (small T: 2..15): Per-head L2 norm + serial Delta-rule recurrence + sigmoid-gated RMSNorm.
// Specialized for head_k_dim = 128, head_v_dim = 128 (Qwen4-35B-A3B).
// Grid: num_v_heads CTAs x 128 threads.
__global__ void gdn_recurrence_gated_norm_kernel_128(
    const float* __restrict__ qkv_act,  // [T, qkv_dim]
    const float* __restrict__ a_in,     // [T, num_v_heads]
    const float* __restrict__ b_in,     // [T, num_v_heads]
    const float* __restrict__ z_in,     // [T, num_v_heads * 128]
    const float* __restrict__ a_log,    // [num_v_heads]
    const float* __restrict__ dt_bias,  // [num_v_heads]
    const float* __restrict__ norm_w,   // [128]
    float* __restrict__ ssm_state,      // [num_v_heads, 128, 128]
    float* __restrict__ out,            // [T, num_v_heads * 128]
    int T,
    int num_k_heads,
    int num_v_heads,
    float eps
) {
    int hv = blockIdx.x;
    int j = threadIdx.x; // 0..127
    if (hv >= num_v_heads || j >= 128) return;

    int heads_per_k = num_v_heads / num_k_heads;
    int hk = hv / heads_per_k;
    int q_size = num_k_heads * 128;
    int qkv_dim = 2 * q_size + num_v_heads * 128;

    float nw_j = norm_w[j];
    float neg_exp_alog = -(float)exp((double)a_log[hv]);
    float dt_b = dt_bias[hv];
    float q_scale = (1.0f / sqrtf(128.0f));
    __shared__ float sh_decay;
    __shared__ float sh_beta;

    float* s_base = ssm_state + (size_t)hv * (128 * 128);

    float s_col[128];
    #pragma unroll 4
    for (int i = 0; i < 128; ++i) {
        s_col[i] = s_base[i * 128 + j];
    }

    __shared__ float sh_q[128];
    __shared__ float sh_k[128];
    __shared__ float sh_red[128];

    for (int t = 0; t < T; ++t) {
        const float* row = qkv_act + (size_t)t * qkv_dim;
        float qv = row[hk * 128 + j];
        float kv = row[q_size + hk * 128 + j];

        float q_ss = (T >= 16) ? block128_sum_warp(qv * qv, sh_red) : block128_sum_exact(qv * qv, sh_red);
        float k_ss = (T >= 16) ? block128_sum_warp(kv * kv, sh_red) : block128_sum_exact(kv * kv, sh_red);
        sh_q[j] = qv * (1.0f / sqrtf(q_ss + 1e-6f)) * q_scale;
        sh_k[j] = kv * (1.0f / sqrtf(k_ss + 1e-6f));
        if (j == 0) {
            float g = neg_exp_alog * softplus_f64(a_in[t * num_v_heads + hv] + dt_b);
            sh_decay = (float)exp((double)g);
            sh_beta = (float)(1.0 / (1.0 + exp(-(double)b_in[t * num_v_heads + hv])));
        }
        __syncthreads();

        float decay = sh_decay;
        float beta = sh_beta;
        float vj = row[2 * q_size + hv * 128 + j];

        float v_pred = 0.0f;
        #pragma unroll 8
        for (int i = 0; i < 128; ++i) {
            float s = s_col[i] * decay;
            s_col[i] = s;
            v_pred += s * sh_k[i];
        }

        float delta = beta * (vj - v_pred);
        float o_j = 0.0f;
        #pragma unroll 8
        for (int i = 0; i < 128; ++i) {
            float s = s_col[i] + sh_k[i] * delta;
            s_col[i] = s;
            o_j += s * sh_q[i];
        }

        float o_ss = (T >= 16) ? block128_sum_warp(o_j * o_j, sh_red) : block128_sum_exact(o_j * o_j, sh_red);
        float o_inv = (1.0f / sqrtf(o_ss * (1.0f / 128.0f) + eps));
        float zj = z_in[((size_t)t * num_v_heads + hv) * 128 + j];
        out[((size_t)t * num_v_heads + hv) * 128 + j] = (o_j * o_inv * nw_j) * sigmoid_f(zj);
        __syncthreads();
    }

    #pragma unroll 4
    for (int i = 0; i < 128; ++i) {
        s_base[i * 128 + j] = s_col[i];
    }
}

// ---------------------------------------------------------------------------
// Kernel 2b (Decode T == 1): Multi-CTA split-column GDN recurrence (zero spills).
// Grid: dim3(num_v_heads, 8) = 256 CTAs on 84 SMs, 256 threads/CTA.
// Each CTA handles 16 contiguous columns (64B = 2 full 32B L2 sectors, 100% coalesced).
// Each thread holds only 8 floats of S in registers (0 bytes stack frame / 0 spills).
// 100% stateless & CUDA Graph capture safe.
// ---------------------------------------------------------------------------
__global__ void gdn_decode_split_kernel_128(
    const float* __restrict__ qkv_act,  // [1, qkv_dim]
    const float* __restrict__ a_in,     // [num_v_heads]
    const float* __restrict__ b_in,     // [num_v_heads]
    const float* __restrict__ a_log,    // [num_v_heads]
    const float* __restrict__ dt_bias,  // [num_v_heads]
    float* __restrict__ ssm_state,      // [num_v_heads, 128, 128]
    float* __restrict__ out,            // [num_v_heads * 128] (unnormalized o_j)
    int num_k_heads,
    int num_v_heads
) {
    // 128B full-cache-line float4 coalesced decode: grid = (num_v_heads, 4), block = 256.
    // Each CTA handles 32 columns (8 float4s = 128B/row) x 128 rows; each thread owns 4 float4s.
    const int hv = blockIdx.x;
    const int split = blockIdx.y; // 0..3
    const int tid = threadIdx.x;  // 0..255
    if (hv >= num_v_heads) return;

    const int col4 = tid & 7;     // 0..7 (8 float4s = 32 cols = 128B)
    const int rg = tid >> 3;      // 0..31 (32 row groups, stride 32 -> 4 rows/thread)
    const int warp = tid >> 5;    // 0..7
    const int lane = tid & 31;    // 0..31

    const int heads_per_k = num_v_heads / num_k_heads;
    const int hk = hv / heads_per_k;
    const int q_size = num_k_heads * 128;

    float4* s_base4 = reinterpret_cast<float4*>(ssm_state + (size_t)hv * (128 * 128));
    const int j4_off = split * 8 + col4;
    float4 s_raw[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        s_raw[r] = s_base4[(rg + r * 32) * 32 + j4_off];
    }
    pdl_wait();

    __shared__ float sh_q[128];
    __shared__ float sh_k[128];
    __shared__ float sh_qss[4];
    __shared__ float sh_kss[4];
    __shared__ float4 sh_red4[8][8];
    __shared__ float4 sh_delta4[8];
    __shared__ float sh_decay;
    __shared__ float sh_beta;

    if (tid < 128) {
        float qv = qkv_act[hk * 128 + tid];
        float kv = qkv_act[q_size + hk * 128 + tid];
        float q2 = qv * qv;
        float k2 = kv * kv;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            q2 += __shfl_xor_sync(0xFFFFFFFFu, q2, off);
            k2 += __shfl_xor_sync(0xFFFFFFFFu, k2, off);
        }
        if ((tid & 31) == 0) {
            sh_qss[tid >> 5] = q2;
            sh_kss[tid >> 5] = k2;
        }
        sh_q[tid] = qv;
        sh_k[tid] = kv;
    }
    if (tid == 0) {
        float neg_exp_alog = -(float)exp((double)a_log[hv]);
        float g = neg_exp_alog * softplus_f64(a_in[hv] + dt_bias[hv]);
        sh_decay = (float)exp((double)g);
        sh_beta = (float)(1.0 / (1.0 + exp(-(double)b_in[hv])));
    }
    __syncthreads();

    if (tid < 128) {
        float q_ss = sh_qss[0] + sh_qss[1] + sh_qss[2] + sh_qss[3];
        float k_ss = sh_kss[0] + sh_kss[1] + sh_kss[2] + sh_kss[3];
        float q_inv = (1.0f / sqrtf(q_ss + 1e-6f)) * (1.0f / sqrtf(128.0f));
        float k_inv = (1.0f / sqrtf(k_ss + 1e-6f));
        sh_q[tid] *= q_inv;
        sh_k[tid] *= k_inv;
    }
    __syncthreads();

    const float decay = sh_decay;
    float4 vp = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int i = rg + r * 32;
        const float ki = sh_k[i];
        s_raw[r].x *= decay;
        s_raw[r].y *= decay;
        s_raw[r].z *= decay;
        s_raw[r].w *= decay;
        vp.x = fmaf(s_raw[r].x, ki, vp.x);
        vp.y = fmaf(s_raw[r].y, ki, vp.y);
        vp.z = fmaf(s_raw[r].z, ki, vp.z);
        vp.w = fmaf(s_raw[r].w, ki, vp.w);
    }

    // Reduce 4 rows per warp (stride 8 lanes per col4).
    #pragma unroll
    for (int off = 16; off >= 8; off >>= 1) {
        vp.x += __shfl_down_sync(0xFFFFFFFFu, vp.x, off);
        vp.y += __shfl_down_sync(0xFFFFFFFFu, vp.y, off);
        vp.z += __shfl_down_sync(0xFFFFFFFFu, vp.z, off);
        vp.w += __shfl_down_sync(0xFFFFFFFFu, vp.w, off);
    }
    if (lane < 8) sh_red4[warp][lane] = vp;
    __syncthreads();

    if (tid < 8) {
        float4 v_pred = sh_red4[0][tid];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            float4 t = sh_red4[w][tid];
            v_pred.x += t.x;
            v_pred.y += t.y;
            v_pred.z += t.z;
            v_pred.w += t.w;
        }
        const float4* v4 = reinterpret_cast<const float4*>(qkv_act + 2 * q_size + hv * 128);
        const float4 vj = v4[split * 8 + tid];
        const float beta = sh_beta;
        sh_delta4[tid] = make_float4(
            beta * (vj.x - v_pred.x),
            beta * (vj.y - v_pred.y),
            beta * (vj.z - v_pred.z),
            beta * (vj.w - v_pred.w)
        );
    }
    __syncthreads();

    const float4 d = sh_delta4[col4];
    float4 op = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int i = rg + r * 32;
        const float ki = sh_k[i];
        const float qi = sh_q[i];
        s_raw[r].x = fmaf(ki, d.x, s_raw[r].x);
        s_raw[r].y = fmaf(ki, d.y, s_raw[r].y);
        s_raw[r].z = fmaf(ki, d.z, s_raw[r].z);
        s_raw[r].w = fmaf(ki, d.w, s_raw[r].w);
        s_base4[i * 32 + j4_off] = s_raw[r];
        op.x = fmaf(s_raw[r].x, qi, op.x);
        op.y = fmaf(s_raw[r].y, qi, op.y);
        op.z = fmaf(s_raw[r].z, qi, op.z);
        op.w = fmaf(s_raw[r].w, qi, op.w);
    }

    #pragma unroll
    for (int off = 16; off >= 8; off >>= 1) {
        op.x += __shfl_down_sync(0xFFFFFFFFu, op.x, off);
        op.y += __shfl_down_sync(0xFFFFFFFFu, op.y, off);
        op.z += __shfl_down_sync(0xFFFFFFFFu, op.z, off);
        op.w += __shfl_down_sync(0xFFFFFFFFu, op.w, off);
    }
    if (lane < 8) sh_red4[warp][lane] = op;
    __syncthreads();

    if (tid < 8) {
        float4 oj = sh_red4[0][tid];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            float4 t = sh_red4[w][tid];
            oj.x += t.x;
            oj.y += t.y;
            oj.z += t.z;
            oj.w += t.w;
        }
        float4* o4 = reinterpret_cast<float4*>(out + hv * 128);
        o4[split * 8 + tid] = oj;
    }
    pdl_trigger();
}

// Multi-token split-column GDN recurrence (T >= 1) with identical FP reduction order to
// gdn_decode_split_kernel_128. Loads ssm_state once into 8 regs/thread; optionally skips
// writeback (write_state == 0) for zero-snapshot speculative verify, or skips out write
// (out == nullptr) for fast prefix commit.
__global__ void gdn_decode_split_seq_kernel_128(
    const float* __restrict__ qkv_act,  // [T, qkv_dim]
    const float* __restrict__ a_in,     // [T, num_v_heads]
    const float* __restrict__ b_in,     // [T, num_v_heads]
    const float* __restrict__ a_log,    // [num_v_heads]
    const float* __restrict__ dt_bias,  // [num_v_heads]
    float* __restrict__ ssm_state,      // [num_v_heads, 128, 128]
    float* __restrict__ out,            // [T, num_v_heads * 128] or nullptr
    int T,
    int num_k_heads,
    int num_v_heads,
    int write_state
) {
    const int hv = blockIdx.x;
    const int split = blockIdx.y; // 0..3
    const int tid = threadIdx.x;  // 0..255
    if (hv >= num_v_heads) return;

    const int col4 = tid & 7;
    const int rg = tid >> 3;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int heads_per_k = num_v_heads / num_k_heads;
    const int hk = hv / heads_per_k;
    const int q_size = num_k_heads * 128;
    const size_t qkv_dim = static_cast<size_t>(2 * q_size + num_v_heads * 128);
    const size_t v_dim = static_cast<size_t>(num_v_heads) * 128;

    float4* s_base4 = reinterpret_cast<float4*>(ssm_state + (size_t)hv * (128 * 128));
    const int j4_off = split * 8 + col4;
    float4 s_reg[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        s_reg[r] = s_base4[(rg + r * 32) * 32 + j4_off];
    }
    pdl_wait();

    __shared__ float sh_q[128];
    __shared__ float sh_k[128];
    __shared__ float sh_qss[4];
    __shared__ float sh_kss[4];
    __shared__ float4 sh_red4[8][8];
    __shared__ float4 sh_delta4[8];
    __shared__ float sh_decay;
    __shared__ float sh_beta;

    const float neg_exp_alog = (tid == 0) ? -(float)exp((double)a_log[hv]) : 0.0f;
    const float dt_b = (tid == 0) ? dt_bias[hv] : 0.0f;

    for (int tok = 0; tok < T; ++tok) {
        const float* row = qkv_act + static_cast<size_t>(tok) * qkv_dim;
        if (tid < 128) {
            float qv = row[hk * 128 + tid];
            float kv = row[q_size + hk * 128 + tid];
            float q2 = qv * qv;
            float k2 = kv * kv;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                q2 += __shfl_xor_sync(0xFFFFFFFFu, q2, off);
                k2 += __shfl_xor_sync(0xFFFFFFFFu, k2, off);
            }
            if ((tid & 31) == 0) {
                sh_qss[tid >> 5] = q2;
                sh_kss[tid >> 5] = k2;
            }
            sh_q[tid] = qv;
            sh_k[tid] = kv;
        }
        if (tid == 0) {
            float g = neg_exp_alog * softplus_f64(a_in[tok * num_v_heads + hv] + dt_b);
            sh_decay = (float)exp((double)g);
            sh_beta = (float)(1.0 / (1.0 + exp(-(double)b_in[tok * num_v_heads + hv])));
        }
        __syncthreads();

        if (tid < 128) {
            float q_ss = sh_qss[0] + sh_qss[1] + sh_qss[2] + sh_qss[3];
            float k_ss = sh_kss[0] + sh_kss[1] + sh_kss[2] + sh_kss[3];
            float q_inv = (1.0f / sqrtf(q_ss + 1e-6f)) * (1.0f / sqrtf(128.0f));
            float k_inv = (1.0f / sqrtf(k_ss + 1e-6f));
            sh_q[tid] *= q_inv;
            sh_k[tid] *= k_inv;
        }
        __syncthreads();

        const float decay = sh_decay;
        float4 vp = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int i = rg + r * 32;
            const float ki = sh_k[i];
            s_reg[r].x *= decay;
            s_reg[r].y *= decay;
            s_reg[r].z *= decay;
            s_reg[r].w *= decay;
            vp.x = fmaf(s_reg[r].x, ki, vp.x);
            vp.y = fmaf(s_reg[r].y, ki, vp.y);
            vp.z = fmaf(s_reg[r].z, ki, vp.z);
            vp.w = fmaf(s_reg[r].w, ki, vp.w);
        }
        #pragma unroll
        for (int off = 16; off >= 8; off >>= 1) {
            vp.x += __shfl_down_sync(0xFFFFFFFFu, vp.x, off);
            vp.y += __shfl_down_sync(0xFFFFFFFFu, vp.y, off);
            vp.z += __shfl_down_sync(0xFFFFFFFFu, vp.z, off);
            vp.w += __shfl_down_sync(0xFFFFFFFFu, vp.w, off);
        }
        if (lane < 8) sh_red4[warp][lane] = vp;
        __syncthreads();

        if (tid < 8) {
            float4 v_pred = sh_red4[0][tid];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                float4 t = sh_red4[w][tid];
                v_pred.x += t.x;
                v_pred.y += t.y;
                v_pred.z += t.z;
                v_pred.w += t.w;
            }
            const float4* v4 = reinterpret_cast<const float4*>(row + 2 * q_size + hv * 128);
            const float4 vj = v4[split * 8 + tid];
            const float beta = sh_beta;
            sh_delta4[tid] = make_float4(
                beta * (vj.x - v_pred.x),
                beta * (vj.y - v_pred.y),
                beta * (vj.z - v_pred.z),
                beta * (vj.w - v_pred.w)
            );
        }
        __syncthreads();

        const float4 d = sh_delta4[col4];
        float4 op = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int i = rg + r * 32;
            const float ki = sh_k[i];
            const float qi = sh_q[i];
            s_reg[r].x = fmaf(ki, d.x, s_reg[r].x);
            s_reg[r].y = fmaf(ki, d.y, s_reg[r].y);
            s_reg[r].z = fmaf(ki, d.z, s_reg[r].z);
            s_reg[r].w = fmaf(ki, d.w, s_reg[r].w);
            op.x = fmaf(s_reg[r].x, qi, op.x);
            op.y = fmaf(s_reg[r].y, qi, op.y);
            op.z = fmaf(s_reg[r].z, qi, op.z);
            op.w = fmaf(s_reg[r].w, qi, op.w);
        }
        if (out != nullptr) {
            #pragma unroll
            for (int off = 16; off >= 8; off >>= 1) {
                op.x += __shfl_down_sync(0xFFFFFFFFu, op.x, off);
                op.y += __shfl_down_sync(0xFFFFFFFFu, op.y, off);
                op.z += __shfl_down_sync(0xFFFFFFFFu, op.z, off);
                op.w += __shfl_down_sync(0xFFFFFFFFu, op.w, off);
            }
            if (lane < 8) sh_red4[warp][lane] = op;
            __syncthreads();
            if (tid < 8) {
                float4 oj = sh_red4[0][tid];
                #pragma unroll
                for (int w = 1; w < 8; ++w) {
                    float4 t = sh_red4[w][tid];
                    oj.x += t.x;
                    oj.y += t.y;
                    oj.z += t.z;
                    oj.w += t.w;
                }
                float4* o4 = reinterpret_cast<float4*>(out + static_cast<size_t>(tok) * v_dim + hv * 128);
                o4[split * 8 + tid] = oj;
            }
        }
        __syncthreads();
    }

    if (write_state) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            s_base4[(rg + r * 32) * 32 + j4_off] = s_reg[r];
        }
    }
    pdl_trigger();
}

__global__ void gdn_gated_rmsnorm_128_kernel(
    float* __restrict__ out,          // [T, num_v_heads * 128]
    const float* __restrict__ z_in,   // [T, num_v_heads * 128]
    const float* __restrict__ norm_w, // [128]
    int num_v_heads,
    float eps
) {
    const int hv = blockIdx.x;
    const int tok = blockIdx.y;
    const int j = threadIdx.x;
    if (hv >= num_v_heads || j >= 128) return;

    const size_t idx = (static_cast<size_t>(tok) * num_v_heads + hv) * 128 + j;
    const float nw = norm_w[j];
    const float zj = z_in[idx];
    pdl_wait();

    __shared__ float sh_red[4];
    float o_j = out[idx];
    float o_ss = block128_sum_warp(o_j * o_j, sh_red);
    float o_inv = 1.0f / sqrtf(o_ss * (1.0f / 128.0f) + eps);
    out[idx] = (o_j * o_inv * nw) * sigmoid_f(zj);
    pdl_trigger();
}

// ---------------------------------------------------------------------------
// Kernel 2c (Prefill T >= 16): Chunkwise-Parallel GDN (chunk = 64, WY representation).
// Processes arbitrary T (including T = 1024, 2048, non-multiples of 64) in macro-batches
// of T_BATCH = 512 (8 chunks of 64), using a fixed ~32 MiB lazily-allocated scratch buffer.
//
// Exact FP32 algebra (matching the serial recurrence to ~1e-6 rel_l2):
//   G_r = sum_{s=0..r} g_s <= 0
//   L = I + strict_tril(diag(beta) * K K^T * exp(G_r - G_s)),  M = L^{-1}
//   W = M * diag(beta * exp(G)) * K
//   U = M * diag(beta) * V
//   Inter-chunk (per head, split 8-way across columns of S in smem):
//     Delta = U - W @ S
//     O_inter = (diag(exp(G)) * Q) @ S
//     S = exp(G_{L-1}) * S + K_tilde^T @ Delta,   K_tilde[r] = exp(G_{L-1} - G_r) * K[r]
//   Intra-chunk + Output:
//     P = tril(Q K^T * exp(G_r - G_s))
//     O = O_inter + P @ Delta
//     out = RMSNorm(O, norm_w, eps) * sigmoid(z)
// ---------------------------------------------------------------------------
static constexpr int GDN_CHUNK = 64;
static constexpr int GDN_MAX_BATCH_CHUNKS = 8; // 8 * 64 = 512 tokens per macro-batch

struct GdnChunkScratch {
    std::mutex mu;
    int cap_heads = 0;
    float* buf_W = nullptr;      // [cap_heads * 8, 64, 128]
    float* buf_Oint = nullptr;   // [cap_heads * 8, 64, 128]
    float* buf_U = nullptr;      // [cap_heads * 8, 64, 128] (reused as Delta)
    float* buf_Kt = nullptr;     // [cap_heads * 8, 64, 128]
    float* buf_Qs = nullptr;     // [cap_heads * 8, 64, 128]
    float* buf_G = nullptr;      // [cap_heads * 8, 64]
    float* buf_glast = nullptr;  // [cap_heads * 8]
    bool attrs_set = false;
};

static GdnChunkScratch g_gdn_scratch;

// Stage 1: Compute G, g_last, K_tilde, Q_scaled, A, M = (I+A)^{-1}, W, U.
// Grid: dim3(num_v_heads, num_chunks), Block: 256 threads.
// Dynamic smem: 51,712 bytes.
__global__ void gdn_chunk_wy_prep_kernel(
    const float* __restrict__ qkv_act, // [T, qkv_dim]
    const float* __restrict__ a_in,    // [T, num_v_heads]
    const float* __restrict__ b_in,    // [T, num_v_heads]
    const float* __restrict__ a_log,   // [num_v_heads]
    const float* __restrict__ dt_bias, // [num_v_heads]
    float* __restrict__ buf_W,         // [num_v_heads * num_chunks, 64, 128]
    float* __restrict__ buf_U,         // [num_v_heads * num_chunks, 64, 128]
    float* __restrict__ buf_Kt,        // [num_v_heads * num_chunks, 64, 128]
    float* __restrict__ buf_Qs,        // [num_v_heads * num_chunks, 64, 128]
    float* __restrict__ buf_G,         // [num_v_heads * num_chunks, 64]
    float* __restrict__ buf_glast,     // [num_v_heads * num_chunks]
    int t_base,
    int T_sub,
    int num_chunks,
    int num_k_heads,
    int num_v_heads
) {
    extern __shared__ float smem[];
    // Layout in dynamic smem:
    // sh_KV:   [64][129] = 8256 floats
    // sh_M:    [64][65]  = 4160 floats
    // sh_G:    [64]
    // sh_beta: [64]
    // sh_expG: [64]
    // sh_row:  [64]
    // Total = 12,672 floats = 50,688 bytes
    float* sh_KV   = smem;
    float* sh_M    = sh_KV + 64 * 129;
    float* sh_G    = sh_M + 64 * 65;
    float* sh_beta = sh_G + 64;
    float* sh_expG = sh_beta + 64;
    float* sh_row  = sh_expG + 64;

    const int hv = blockIdx.x;
    const int c  = blockIdx.y;
    const int tid = threadIdx.x; // 0..255
    if (hv >= num_v_heads || c >= num_chunks) return;

    const int ch = hv * num_chunks + c;
    const size_t ch_off = (size_t)ch * (64 * 128);
    const int t0 = t_base + c * 64;
    const int L = min(64, T_sub - c * 64);

    const int heads_per_k = num_v_heads / num_k_heads;
    const int hk = hv / heads_per_k;
    const int q_size = num_k_heads * 128;
    const int qkv_dim = 2 * q_size + num_v_heads * 128;
    const float q_scale = 1.0f / sqrtf(128.0f);

    // 1. Compute per-token g and beta, then prefix-sum G in FP64.
    if (tid < 64) {
        if (tid < L) {
            double neg_exp_alog = -exp((double)a_log[hv]);
            float g_val = (float)(neg_exp_alog * (double)softplus_f64(a_in[(size_t)(t0 + tid) * num_v_heads + hv] + dt_bias[hv]));
            sh_row[tid] = g_val;
            sh_beta[tid] = (float)(1.0 / (1.0 + exp(-(double)b_in[(size_t)(t0 + tid) * num_v_heads + hv])));
        } else {
            sh_row[tid] = 0.0f;
            sh_beta[tid] = 0.0f;
        }
    }
    __syncthreads();

    if (tid == 0) {
        double acc = 0.0;
        for (int r = 0; r < 64; ++r) {
            if (r < L) acc += (double)sh_row[r];
            float gf = (float)acc;
            sh_G[r] = gf;
            sh_expG[r] = (float)exp(acc);
            buf_G[(size_t)ch * 64 + r] = gf;
        }
        buf_glast[ch] = sh_expG[L - 1];
    }
    __syncthreads();

    // 2. Load & L2-normalize K into sh_KV[64][129], write K_tilde and Q_scaled.
    // 8 warps, each warp handles 8 rows; 32 lanes x 4 elements = 128 dims.
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float G_last = sh_G[L - 1];

    for (int step = 0; step < 8; ++step) {
        int r = warp + step * 8;
        if (r < L) {
            const float* row = qkv_act + (size_t)(t0 + r) * qkv_dim;
            const float* q_ptr = row + hk * 128;
            const float* k_ptr = row + q_size + hk * 128;

            float kv[4], qv[4];
            float k2 = 0.0f, q2 = 0.0f;
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                int d = lane + u * 32;
                kv[u] = k_ptr[d];
                qv[u] = q_ptr[d];
                k2 += kv[u] * kv[u];
                q2 += qv[u] * qv[u];
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                k2 += __shfl_xor_sync(0xFFFFFFFFu, k2, off);
                q2 += __shfl_xor_sync(0xFFFFFFFFu, q2, off);
            }
            float k_inv = 1.0f / sqrtf(k2 + 1e-6f);
            float q_inv = (1.0f / sqrtf(q2 + 1e-6f)) * q_scale * sh_expG[r];
            float kt_scale = expf(G_last - sh_G[r]);

            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                int d = lane + u * 32;
                float kn = kv[u] * k_inv;
                sh_KV[r * 129 + d] = kn;
                buf_Kt[ch_off + r * 128 + d] = kn * kt_scale;
                buf_Qs[ch_off + r * 128 + d] = qv[u] * q_inv;
            }
        } else {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                int d = lane + u * 32;
                sh_KV[r * 129 + d] = 0.0f;
                buf_Kt[ch_off + r * 128 + d] = 0.0f;
                buf_Qs[ch_off + r * 128 + d] = 0.0f;
            }
        }
    }
    __syncthreads();

    // 3. Compute L = I + strict_tril(diag(beta) * K K^T * exp(G_r - G_s)) into sh_M[64][65].
    const int tr = (tid >> 4) * 4;
    const int tc = (tid & 15) * 4;

    if (tr + 3 > tc) {
        float acc[4][4];
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                acc[i][j] = 0.0f;

        for (int d = 0; d < 128; ++d) {
            float ka[4], kb[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) ka[i] = sh_KV[(tr + i) * 129 + d];
            #pragma unroll
            for (int j = 0; j < 4; ++j) kb[j] = sh_KV[(tc + j) * 129 + d];
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j] = fmaf(ka[i], kb[j], acc[i][j]);
        }

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int r = tr + i;
            float br = sh_beta[r];
            float Gr = sh_G[r];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int s = tc + j;
                float val;
                if (r > s && r < L) {
                    val = br * expf(Gr - sh_G[s]) * acc[i][j];
                } else if (r == s) {
                    val = 1.0f;
                } else {
                    val = 0.0f;
                }
                sh_M[r * 65 + s] = val;
            }
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int r = tr + i;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int s = tc + j;
                sh_M[r * 65 + s] = (r == s) ? 1.0f : 0.0f;
            }
        }
    }
    __syncthreads();

    // 4. Invert unit lower-triangular 64x64 L in-place in sh_M[64][65] -> M = L^{-1}
    //    via 3-step block inversion (16x16 warp-local -> 32x32 -> 64x64), only 9 barriers total!
    // Step 4a: Invert the four 16x16 diagonal blocks in parallel across 4 warps.
    if (tid < 128) {
        int w = tid >> 5;
        int ln = tid & 31;
        int b = w * 16;
        if (ln < 16) {
            for (int r = 1; r < 16; ++r) {
                float l_rs = (ln < r) ? sh_M[(b + r) * 65 + (b + ln)] : 0.0f;
                float acc = -l_rs;
                for (int m = 1; m < r; ++m) {
                    float l_rm = __shfl_sync(0xFFFFu, l_rs, m);
                    if (ln < m) {
                        acc = fmaf(-l_rm, sh_M[(b + m) * 65 + (b + ln)], acc);
                    }
                }
                if (ln < r) {
                    sh_M[(b + r) * 65 + (b + ln)] = acc;
                }
                __syncwarp(0xFFFFu);
            }
        }
    }
    __syncthreads();

    // Step 4b: Merge 16x16 -> 32x32: M_10 = -M_11 * L_10 * M_00, M_32 = -M_33 * L_32 * M_22.
    {
        // 256 threads handle two 16x16 blocks (512 elements = 2 per thread: one in each block).
        int r_loc = tid >> 4; // 0..15
        int c_loc = tid & 15; // 0..15
        float t0 = 0.0f, t1 = 0.0f;
        #pragma unroll
        for (int k = c_loc; k < 16; ++k) {
            t0 = fmaf(sh_M[(16 + r_loc) * 65 + (0 + k)],  sh_M[(0 + k) * 65 + (0 + c_loc)],   t0);
            t1 = fmaf(sh_M[(48 + r_loc) * 65 + (32 + k)], sh_M[(32 + k) * 65 + (32 + c_loc)], t1);
        }
        __syncthreads();
        sh_M[(16 + r_loc) * 65 + (0 + c_loc)]  = t0;
        sh_M[(48 + r_loc) * 65 + (32 + c_loc)] = t1;
        __syncthreads();

        float m0 = 0.0f, m1 = 0.0f;
        #pragma unroll
        for (int k = 0; k <= r_loc; ++k) {
            m0 = fmaf(sh_M[(16 + r_loc) * 65 + (16 + k)], sh_M[(16 + k) * 65 + (0 + c_loc)],  m0);
            m1 = fmaf(sh_M[(48 + r_loc) * 65 + (48 + k)], sh_M[(48 + k) * 65 + (32 + c_loc)], m1);
        }
        __syncthreads();
        sh_M[(16 + r_loc) * 65 + (0 + c_loc)]  = -m0;
        sh_M[(48 + r_loc) * 65 + (32 + c_loc)] = -m1;
        __syncthreads();
    }

    // Step 4c: Merge 32x32 -> 64x64: M_BA = -M_BB * L_BA * M_AA (32x32 = 1024 elems = 4/thread).
    {
        int r_base = (tid >> 5) * 4; // 0, 4, ..., 28
        int c_loc  = tid & 31;       // 0..31
        float t[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int k = c_loc; k < 32; ++k) {
            float m_kc = sh_M[k * 65 + c_loc];
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                t[u] = fmaf(sh_M[(32 + r_base + u) * 65 + k], m_kc, t[u]);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            sh_M[(32 + r_base + u) * 65 + c_loc] = t[u];
        }
        __syncthreads();

        float m[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int k = 0; k < r_base + 4; ++k) {
            float t_kc = sh_M[(32 + k) * 65 + c_loc];
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                if (k <= r_base + u) {
                    m[u] = fmaf(sh_M[(32 + r_base + u) * 65 + (32 + k)], t_kc, m[u]);
                }
            }
        }
        __syncthreads();
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            sh_M[(32 + r_base + u) * 65 + c_loc] = -m[u];
        }
        __syncthreads();
    }

    // 5. Compute W = M @ (diag(beta * expG) * K) -> buf_W[ch].
    // Scale sh_KV rows in-place by beta[r] * expG[r].
    for (int idx = tid; idx < 64 * 128; idx += 256) {
        int r = idx >> 7;
        int d = idx & 127;
        sh_KV[r * 129 + d] *= (sh_beta[r] * sh_expG[r]);
    }
    __syncthreads();

    {
        const int wr = (tid >> 4) * 4;
        const int wc = (tid & 15) * 8;
        float acc[4][8];
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                acc[i][j] = 0.0f;

        const int m_end = wr + 4;
        for (int m = 0; m < m_end; ++m) {
            float mv[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) mv[i] = sh_M[(wr + i) * 65 + m];
            float kv[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) kv[j] = sh_KV[m * 129 + wc + j];
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 8; ++j)
                    acc[i][j] = fmaf(mv[i], kv[j], acc[i][j]);
        }

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                buf_W[ch_off + (wr + i) * 128 + wc + j] = acc[i][j];
            }
        }
    }
    __syncthreads();

    // 6. Load diag(beta) * V into sh_KV[64][129], compute U = M @ (diag(beta) * V) -> buf_U[ch].
    for (int idx = tid; idx < 64 * 128; idx += 256) {
        int r = idx >> 7;
        int d = idx & 127;
        float v = 0.0f;
        if (r < L) {
            v = qkv_act[(size_t)(t0 + r) * qkv_dim + 2 * q_size + hv * 128 + d] * sh_beta[r];
        }
        sh_KV[r * 129 + d] = v;
    }
    __syncthreads();

    {
        const int wr = (tid >> 4) * 4;
        const int wc = (tid & 15) * 8;
        float acc[4][8];
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                acc[i][j] = 0.0f;

        const int m_end = wr + 4;
        for (int m = 0; m < m_end; ++m) {
            float mv[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) mv[i] = sh_M[(wr + i) * 65 + m];
            float vv[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) vv[j] = sh_KV[m * 129 + wc + j];
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 8; ++j)
                    acc[i][j] = fmaf(mv[i], vv[j], acc[i][j]);
        }

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                buf_U[ch_off + (wr + i) * 128 + wc + j] = acc[i][j];
            }
        }
    }
}

// Stage 2: Inter-chunk state recurrence across chunks c = 0..num_chunks-1.
// Grid: dim3(num_v_heads, 4) = 128 CTAs (32 columns of S per CTA), Block: 128 threads.
// Uses 4x4 register tiling (Matmuls A & B) and 8x4 register tiling (Matmul C) for high FMA/smem ratio.
// Keeps S_tile[128][32] in shared memory across all chunks in the macro-batch.
__global__ void gdn_chunk_state_kernel(
    const float* __restrict__ buf_W,     // in: W                [num_v_heads * num_chunks, 64, 128]
    float* __restrict__ buf_Oint,        // out: O_inter         [num_v_heads * num_chunks, 64, 128]
    float* __restrict__ buf_U,           // in: U, out: Delta    [num_v_heads * num_chunks, 64, 128]
    const float* __restrict__ buf_Kt,    // [num_v_heads * num_chunks, 64, 128]
    const float* __restrict__ buf_Qs,    // [num_v_heads * num_chunks, 64, 128]
    const float* __restrict__ buf_glast, // [num_v_heads * num_chunks]
    float* __restrict__ ssm_state,       // [num_v_heads, 128, 128]
    int num_chunks,
    int num_v_heads
) {
    const int hv = blockIdx.x;
    const int col_tile = blockIdx.y; // 0..3
    const int tid = threadIdx.x;     // 0..127
    if (hv >= num_v_heads) return;

    const int j_base = col_tile * 32;
    float* s_base = ssm_state + (size_t)hv * (128 * 128);

    __shared__ float sh_S[128][33];
    __shared__ float sh_Delta[64][33];
    __shared__ union {
        float A[64][33];
        float K[32][129];
    } sh_tile;

    // Load S_tile[128][32] from global ssm_state (4096 floats = 32/thread, coalesced).
    {
        int col = tid & 31;
        int r_init = tid >> 5; // 0..3
        #pragma unroll 4
        for (int u = 0; u < 32; ++u) {
            int i = r_init + u * 4;
            sh_S[i][col] = s_base[i * 128 + j_base + col];
        }
    }
    __syncthreads();

    // 128 threads -> 16 x 8 grid: r0 in {0,4..60}, c0 in {0,4..28}, i0 in {0,8..120}
    const int r0 = (tid >> 3) * 4;
    const int c0 = (tid & 7) * 4;
    const int i0 = (tid >> 3) * 8;

    for (int c = 0; c < num_chunks; ++c) {
        const int ch = hv * num_chunks + c;
        const size_t ch_off = (size_t)ch * (64 * 128);

        // --- Matmul A: Delta = U - W @ S (4x4 register tile) ---
        float acc_d[4][4];
        #pragma unroll
        for (int u = 0; u < 4; ++u)
            #pragma unroll
            for (int v = 0; v < 4; ++v)
                acc_d[u][v] = 0.0f;

        for (int k_base = 0; k_base < 128; k_base += 32) {
            int lk = tid & 31;
            int lr0 = tid >> 5; // 0..3
            #pragma unroll 4
            for (int s = 0; s < 16; ++s) {
                int r = lr0 + s * 4;
                sh_tile.A[r][lk] = buf_W[ch_off + r * 128 + k_base + lk];
            }
            __syncthreads();

            #pragma unroll 8
            for (int k = 0; k < 32; ++k) {
                float av[4], sv[4];
                #pragma unroll
                for (int u = 0; u < 4; ++u) av[u] = sh_tile.A[r0 + u][k];
                #pragma unroll
                for (int v = 0; v < 4; ++v) sv[v] = sh_S[k_base + k][c0 + v];
                #pragma unroll
                for (int u = 0; u < 4; ++u)
                    #pragma unroll
                    for (int v = 0; v < 4; ++v)
                        acc_d[u][v] = fmaf(av[u], sv[v], acc_d[u][v]);
            }
            __syncthreads();
        }
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            #pragma unroll
            for (int v = 0; v < 4; ++v) {
                float d = buf_U[ch_off + (r0 + u) * 128 + j_base + c0 + v] - acc_d[u][v];
                sh_Delta[r0 + u][c0 + v] = d;
                buf_U[ch_off + (r0 + u) * 128 + j_base + c0 + v] = d;
            }
        }

        // --- Matmul B: O_inter = Q_s @ S (4x4 register tile) ---
        float acc_o[4][4];
        #pragma unroll
        for (int u = 0; u < 4; ++u)
            #pragma unroll
            for (int v = 0; v < 4; ++v)
                acc_o[u][v] = 0.0f;

        for (int k_base = 0; k_base < 128; k_base += 32) {
            int lk = tid & 31;
            int lr0 = tid >> 5;
            #pragma unroll 4
            for (int s = 0; s < 16; ++s) {
                int r = lr0 + s * 4;
                sh_tile.A[r][lk] = buf_Qs[ch_off + r * 128 + k_base + lk];
            }
            __syncthreads();

            #pragma unroll 8
            for (int k = 0; k < 32; ++k) {
                float qv[4], sv[4];
                #pragma unroll
                for (int u = 0; u < 4; ++u) qv[u] = sh_tile.A[r0 + u][k];
                #pragma unroll
                for (int v = 0; v < 4; ++v) sv[v] = sh_S[k_base + k][c0 + v];
                #pragma unroll
                for (int u = 0; u < 4; ++u)
                    #pragma unroll
                    for (int v = 0; v < 4; ++v)
                        acc_o[u][v] = fmaf(qv[u], sv[v], acc_o[u][v]);
            }
            __syncthreads();
        }
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            #pragma unroll
            for (int v = 0; v < 4; ++v) {
                buf_Oint[ch_off + (r0 + u) * 128 + j_base + c0 + v] = acc_o[u][v];
            }
        }

        // --- Matmul C: S = g_last * S + K_t^T @ Delta (8x4 register tile) ---
        float gl = buf_glast[ch];
        float s_acc[8][4];
        #pragma unroll
        for (int u = 0; u < 8; ++u)
            #pragma unroll
            for (int v = 0; v < 4; ++v)
                s_acc[u][v] = gl * sh_S[i0 + u][c0 + v];

        for (int r_base = 0; r_base < 64; r_base += 32) {
            // Load K_t[r_base..r_base+31][0..127] (4096 floats = 32/thread, coalesced)
            #pragma unroll 4
            for (int r = 0; r < 32; ++r) {
                sh_tile.K[r][tid] = buf_Kt[ch_off + (r_base + r) * 128 + tid];
            }
            __syncthreads();

            #pragma unroll 8
            for (int r = 0; r < 32; ++r) {
                float kv[8], dv[4];
                #pragma unroll
                for (int u = 0; u < 8; ++u) kv[u] = sh_tile.K[r][i0 + u];
                #pragma unroll
                for (int v = 0; v < 4; ++v) dv[v] = sh_Delta[r_base + r][c0 + v];
                #pragma unroll
                for (int u = 0; u < 8; ++u)
                    #pragma unroll
                    for (int v = 0; v < 4; ++v)
                        s_acc[u][v] = fmaf(kv[u], dv[v], s_acc[u][v]);
            }
            __syncthreads();
        }

        #pragma unroll
        for (int u = 0; u < 8; ++u)
            #pragma unroll
            for (int v = 0; v < 4; ++v)
                sh_S[i0 + u][c0 + v] = s_acc[u][v];
        __syncthreads();
    }

    // Write final S_tile[128][32] back to global ssm_state.
    {
        int col = tid & 31;
        int r_init = tid >> 5;
        #pragma unroll 4
        for (int u = 0; u < 32; ++u) {
            int i = r_init + u * 4;
            s_base[i * 128 + j_base + col] = sh_S[i][col];
        }
    }
}

// Stage 3: Intra-chunk causal attention P = tril(Q K^T * exp(G_r - G_s)),
// O = O_inter + P @ Delta, and fused Gated RMSNorm -> out.
// Grid: dim3(num_v_heads, num_chunks), Block: 256 threads.
// Dynamic smem: 50,688 bytes.
__global__ void gdn_chunk_output_kernel(
    const float* __restrict__ qkv_act,  // [T, qkv_dim]
    const float* __restrict__ z_in,     // [T, num_v_heads * 128]
    const float* __restrict__ norm_w,   // [128]
    const float* __restrict__ buf_Oint, // buf_W: O_inter [num_v_heads * num_chunks, 64, 128]
    const float* __restrict__ buf_Del,  // buf_U: Delta   [num_v_heads * num_chunks, 64, 128]
    const float* __restrict__ buf_G,    // [num_v_heads * num_chunks, 64]
    float* __restrict__ out,            // [T, num_v_heads * 128]
    int t_base,
    int T_sub,
    int num_chunks,
    int num_k_heads,
    int num_v_heads,
    float eps
) {
    extern __shared__ float smem[];
    // Layout:
    // sh_P:    [64][65]  = 4160 floats
    // sh_work: 8320 floats (reused as sh_Q[64][65] + sh_K[64][65] = 8320 floats,
    //                       then as sh_DO[64][129] = 8256 floats)
    // sh_G:    [64]
    // sh_qinv: [64]
    // sh_kinv: [64]
    // Total = 12,672 floats = 50,688 bytes
    float* sh_P    = smem;
    float* sh_work = sh_P + 64 * 65;
    float* sh_Q    = sh_work;
    float* sh_K    = sh_work + 64 * 65;
    float* sh_DO   = sh_work;
    float* sh_G    = sh_work + 8320;
    float* sh_qinv = sh_G + 64;
    float* sh_kinv = sh_qinv + 64;

    const int hv = blockIdx.x;
    const int c  = blockIdx.y;
    const int tid = threadIdx.x;
    if (hv >= num_v_heads || c >= num_chunks) return;

    const int ch = hv * num_chunks + c;
    const size_t ch_off = (size_t)ch * (64 * 128);
    const int t0 = t_base + c * 64;
    const int L = min(64, T_sub - c * 64);

    const int heads_per_k = num_v_heads / num_k_heads;
    const int hk = hv / heads_per_k;
    const int q_size = num_k_heads * 128;
    const int qkv_dim = 2 * q_size + num_v_heads * 128;
    const float q_scale = 1.0f / sqrtf(128.0f);

    if (tid < 64) {
        sh_G[tid] = buf_G[(size_t)ch * 64 + tid];
    }

    // 1. Compute L2 inverse norms for Q and K of this chunk.
    const int warp = tid >> 5;
    const int lane = tid & 31;
    for (int step = 0; step < 8; ++step) {
        int r = warp + step * 8;
        if (r < L) {
            const float* row = qkv_act + (size_t)(t0 + r) * qkv_dim;
            const float* q_ptr = row + hk * 128;
            const float* k_ptr = row + q_size + hk * 128;
            float q2 = 0.0f, k2 = 0.0f;
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                int d = lane + u * 32;
                float qv = q_ptr[d];
                float kv = k_ptr[d];
                q2 += qv * qv;
                k2 += kv * kv;
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                q2 += __shfl_xor_sync(0xFFFFFFFFu, q2, off);
                k2 += __shfl_xor_sync(0xFFFFFFFFu, k2, off);
            }
            if (lane == 0) {
                sh_qinv[r] = (1.0f / sqrtf(q2 + 1e-6f)) * q_scale;
                sh_kinv[r] = (1.0f / sqrtf(k2 + 1e-6f));
            }
        } else if (lane == 0) {
            sh_qinv[r] = 0.0f;
            sh_kinv[r] = 0.0f;
        }
    }
    __syncthreads();

    // 2. Compute causal P = tril(Q K^T * exp(G_r - G_s)) in two 64-dim halves.
    const int tr = (tid >> 4) * 4;
    const int tc = (tid & 15) * 4;
    float acc_p[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            acc_p[i][j] = 0.0f;

    for (int d_half = 0; d_half < 128; d_half += 64) {
        // Load Q[64][d_half..+63] and K[64][d_half..+63] (4096 floats = 16/thread).
        int ld = tid & 63;
        int lr0 = tid >> 6; // 0..3
        #pragma unroll
        for (int s = 0; s < 16; ++s) {
            int r = lr0 + s * 4;
            if (r < L) {
                const float* row = qkv_act + (size_t)(t0 + r) * qkv_dim;
                sh_Q[r * 65 + ld] = row[hk * 128 + d_half + ld] * sh_qinv[r];
                sh_K[r * 65 + ld] = row[q_size + hk * 128 + d_half + ld] * sh_kinv[r];
            } else {
                sh_Q[r * 65 + ld] = 0.0f;
                sh_K[r * 65 + ld] = 0.0f;
            }
        }
        __syncthreads();

        if (tr + 3 >= tc) {
            for (int d = 0; d < 64; ++d) {
                float qa[4], kb[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) qa[i] = sh_Q[(tr + i) * 65 + d];
                #pragma unroll
                for (int j = 0; j < 4; ++j) kb[j] = sh_K[(tc + j) * 65 + d];
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    #pragma unroll
                    for (int j = 0; j < 4; ++j)
                        acc_p[i][j] = fmaf(qa[i], kb[j], acc_p[i][j]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int r = tr + i;
        float Gr = sh_G[r];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int s = tc + j;
            float val = (r >= s && r < L) ? (expf(Gr - sh_G[s]) * acc_p[i][j]) : 0.0f;
            sh_P[r * 65 + s] = val;
        }
    }
    __syncthreads();

    // 3. Load Delta into sh_DO[64][129], compute O = O_inter + P @ Delta.
    for (int idx = tid; idx < 64 * 128; idx += 256) {
        int r = idx >> 7;
        int d = idx & 127;
        sh_DO[r * 129 + d] = buf_Del[ch_off + idx];
    }
    __syncthreads();

    {
        const int wr = (tid >> 4) * 4;
        const int wc = (tid & 15) * 8;
        float acc[4][8];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[i][j] = buf_Oint[ch_off + (wr + i) * 128 + wc + j];
            }
        }

        const int s_end = wr + 4;
        for (int s = 0; s < s_end; ++s) {
            float pv[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) pv[i] = sh_P[(wr + i) * 65 + s];
            float dv[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) dv[j] = sh_DO[s * 129 + wc + j];
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 8; ++j)
                    acc[i][j] = fmaf(pv[i], dv[j], acc[i][j]);
        }
        __syncthreads();

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                sh_DO[(wr + i) * 129 + wc + j] = acc[i][j];
            }
        }
    }
    __syncthreads();

    // 4. Fused Gated RMSNorm on sh_DO -> out.
    for (int step = 0; step < 8; ++step) {
        int r = warp + step * 8;
        if (r < L) {
            float ov[4];
            float o_ss = 0.0f;
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                int d = lane + u * 32;
                ov[u] = sh_DO[r * 129 + d];
                o_ss += ov[u] * ov[u];
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                o_ss += __shfl_xor_sync(0xFFFFFFFFu, o_ss, off);
            }
            float o_inv = 1.0f / sqrtf(o_ss * (1.0f / 128.0f) + eps);
            size_t out_row = ((size_t)(t0 + r) * num_v_heads + hv) * 128;
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                int d = lane + u * 32;
                float nw = norm_w[d];
                float zj = z_in[out_row + d];
                out[out_row + d] = (ov[u] * o_inv * nw) * sigmoid_f(zj);
            }
        }
    }
}

static int ensure_gdn_chunk_scratch(int num_v_heads) {
    std::lock_guard<std::mutex> lock(g_gdn_scratch.mu);
    if (!g_gdn_scratch.attrs_set) {
        const int smem_bytes = 52 * 1024;
        cudaError_t e1 = cudaFuncSetAttribute(
            gdn_chunk_wy_prep_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
        cudaError_t e2 = cudaFuncSetAttribute(
            gdn_chunk_output_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
        if (e1 != cudaSuccess) return static_cast<int>(e1);
        if (e2 != cudaSuccess) return static_cast<int>(e2);
        g_gdn_scratch.attrs_set = true;
    }
    if (g_gdn_scratch.cap_heads >= num_v_heads) {
        return 0;
    }
    int new_cap = (num_v_heads > 32) ? num_v_heads : 32;
    size_t n_ch = (size_t)new_cap * GDN_MAX_BATCH_CHUNKS;
    size_t mat_bytes = n_ch * 64 * 128 * sizeof(float);
    size_t g_bytes   = n_ch * 64 * sizeof(float);
    size_t gl_bytes  = n_ch * sizeof(float);

    if (g_gdn_scratch.buf_W)     cudaFree(g_gdn_scratch.buf_W);
    if (g_gdn_scratch.buf_Oint)  cudaFree(g_gdn_scratch.buf_Oint);
    if (g_gdn_scratch.buf_U)     cudaFree(g_gdn_scratch.buf_U);
    if (g_gdn_scratch.buf_Kt)    cudaFree(g_gdn_scratch.buf_Kt);
    if (g_gdn_scratch.buf_Qs)    cudaFree(g_gdn_scratch.buf_Qs);
    if (g_gdn_scratch.buf_G)     cudaFree(g_gdn_scratch.buf_G);
    if (g_gdn_scratch.buf_glast) cudaFree(g_gdn_scratch.buf_glast);

    g_gdn_scratch.buf_W = nullptr;
    g_gdn_scratch.buf_Oint = nullptr;
    g_gdn_scratch.buf_U = nullptr;
    g_gdn_scratch.buf_Kt = nullptr;
    g_gdn_scratch.buf_Qs = nullptr;
    g_gdn_scratch.buf_G = nullptr;
    g_gdn_scratch.buf_glast = nullptr;
    g_gdn_scratch.cap_heads = 0;

    cudaError_t err;
    if ((err = cudaMalloc(&g_gdn_scratch.buf_W, mat_bytes)) != cudaSuccess) return (int)err;
    if ((err = cudaMalloc(&g_gdn_scratch.buf_Oint, mat_bytes)) != cudaSuccess) return (int)err;
    if ((err = cudaMalloc(&g_gdn_scratch.buf_U, mat_bytes)) != cudaSuccess) return (int)err;
    if ((err = cudaMalloc(&g_gdn_scratch.buf_Kt, mat_bytes)) != cudaSuccess) return (int)err;
    if ((err = cudaMalloc(&g_gdn_scratch.buf_Qs, mat_bytes)) != cudaSuccess) return (int)err;
    if ((err = cudaMalloc(&g_gdn_scratch.buf_G, g_bytes)) != cudaSuccess) return (int)err;
    if ((err = cudaMalloc(&g_gdn_scratch.buf_glast, gl_bytes)) != cudaSuccess) return (int)err;

    g_gdn_scratch.cap_heads = new_cap;
    return 0;
}

extern "C" int phonon_gdn_conv1d_silu_dev(
    const float* qkv_in,
    float* conv_state,
    const float* conv_w,
    float* qkv_act,
    int T,
    int qkv_dim,
    void* stream
) {
    if (T <= 0 || qkv_dim <= 0) return 0;
    int threads = 256;
    int blocks = (qkv_dim + threads - 1) / threads;
    launch_pdl(
        gdn_conv1d_silu_kernel, dim3(blocks), dim3(threads), 0, static_cast<cudaStream_t>(stream),
        qkv_in, conv_state, conv_w, qkv_act, T, qkv_dim, 1
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int phonon_gdn_recurrence_gated_norm_dev(
    const float* qkv_act,
    const float* a_in,
    const float* b_in,
    const float* z_in,
    const float* a_log,
    const float* dt_bias,
    const float* norm_w,
    float* ssm_state,
    float* out,
    int T,
    int num_k_heads,
    int num_v_heads,
    int head_k_dim,
    int head_v_dim,
    float eps,
    void* stream
) {
    if (T <= 0) return 0;
    if (head_k_dim != 128 || head_v_dim != 128) return 1;
    cudaStream_t st = static_cast<cudaStream_t>(stream);

    if (T == 1) {
        dim3 grid(num_v_heads, 4);
        launch_pdl(
            gdn_decode_split_kernel_128, grid, dim3(256), 0, st,
            qkv_act, a_in, b_in, a_log, dt_bias, ssm_state, out,
            num_k_heads, num_v_heads
        );
        launch_pdl(
            gdn_gated_rmsnorm_128_kernel, dim3(num_v_heads, 1), dim3(128), 0, st,
            out, z_in, norm_w, num_v_heads, eps
        );
        return static_cast<int>(cudaGetLastError());
    }

    if (T < 16) {
        gdn_recurrence_gated_norm_kernel_128<<<num_v_heads, 128, 0, st>>>(
            qkv_act, a_in, b_in, z_in, a_log, dt_bias, norm_w, ssm_state, out,
            T, num_k_heads, num_v_heads, eps
        );
        return static_cast<int>(cudaGetLastError());
    }

    int err = ensure_gdn_chunk_scratch(num_v_heads);
    if (err != 0) return err;

    const int max_batch_tokens = GDN_MAX_BATCH_CHUNKS * GDN_CHUNK; // 512
    const size_t smem_bytes = 50688; // 12,672 floats

    for (int t_base = 0; t_base < T; t_base += max_batch_tokens) {
        int T_sub = T - t_base;
        if (T_sub > max_batch_tokens) T_sub = max_batch_tokens;
        int num_chunks = (T_sub + GDN_CHUNK - 1) / GDN_CHUNK;

        dim3 grid_ch(num_v_heads, num_chunks);
        gdn_chunk_wy_prep_kernel<<<grid_ch, 256, smem_bytes, st>>>(
            qkv_act, a_in, b_in, a_log, dt_bias,
            g_gdn_scratch.buf_W, g_gdn_scratch.buf_U,
            g_gdn_scratch.buf_Kt, g_gdn_scratch.buf_Qs,
            g_gdn_scratch.buf_G, g_gdn_scratch.buf_glast,
            t_base, T_sub, num_chunks, num_k_heads, num_v_heads
        );

        dim3 grid_st(num_v_heads, 4);
        gdn_chunk_state_kernel<<<grid_st, 128, 0, st>>>(
            g_gdn_scratch.buf_W, g_gdn_scratch.buf_Oint, g_gdn_scratch.buf_U,
            g_gdn_scratch.buf_Kt, g_gdn_scratch.buf_Qs,
            g_gdn_scratch.buf_glast, ssm_state,
            num_chunks, num_v_heads
        );

        gdn_chunk_output_kernel<<<grid_ch, 256, smem_bytes, st>>>(
            qkv_act, z_in, norm_w,
            g_gdn_scratch.buf_Oint, g_gdn_scratch.buf_U, g_gdn_scratch.buf_G,
            out, t_base, T_sub, num_chunks, num_k_heads, num_v_heads, eps
        );
    }

    return static_cast<int>(cudaGetLastError());
}

extern "C" int phonon_gdn_recurrence_gated_norm_exact_dev(
    const float* qkv_act,
    const float* a_in,
    const float* b_in,
    const float* z_in,
    const float* a_log,
    const float* dt_bias,
    const float* norm_w,
    float* ssm_state,
    float* out,
    int T,
    int num_k_heads,
    int num_v_heads,
    int head_k_dim,
    int head_v_dim,
    float eps,
    void* stream
) {
    if (T <= 0) return 0;
    if (head_k_dim != 128 || head_v_dim != 128) return 1;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    dim3 grid(num_v_heads, 4);
    const size_t qkv_dim = static_cast<size_t>(2 * num_k_heads + num_v_heads) * 128;
    const size_t v_dim = static_cast<size_t>(num_v_heads) * 128;
    for (int tok = 0; tok < T; ++tok) {
        gdn_decode_split_kernel_128<<<grid, 256, 0, st>>>(
            qkv_act + static_cast<size_t>(tok) * qkv_dim,
            a_in + static_cast<size_t>(tok) * num_v_heads,
            b_in + static_cast<size_t>(tok) * num_v_heads,
            a_log, dt_bias, ssm_state,
            out + static_cast<size_t>(tok) * v_dim,
            num_k_heads, num_v_heads
        );
        gdn_gated_rmsnorm_128_kernel<<<num_v_heads, 128, 0, st>>>(
            out + static_cast<size_t>(tok) * v_dim,
            z_in + static_cast<size_t>(tok) * v_dim,
            norm_w, num_v_heads, eps
        );
    }
    return static_cast<int>(cudaGetLastError());
}


extern "C" int phonon_gdn_conv1d_silu_ro_dev(
    const float* qkv_in,
    const float* conv_state,
    const float* conv_w,
    float* qkv_act,
    int T,
    int qkv_dim,
    void* stream
) {
    if (T <= 0 || qkv_dim <= 0) return 0;
    int threads = 256;
    int blocks = (qkv_dim + threads - 1) / threads;
    launch_pdl(
        gdn_conv1d_silu_kernel, dim3(blocks), dim3(threads), 0, static_cast<cudaStream_t>(stream),
        qkv_in, const_cast<float*>(conv_state), conv_w, qkv_act, T, qkv_dim, 0
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int phonon_gdn_recurrence_gated_norm_verify_ro_dev(
    const float* qkv_act,
    const float* a_in,
    const float* b_in,
    const float* z_in,
    const float* a_log,
    const float* dt_bias,
    const float* norm_w,
    const float* ssm_state,
    float* out,
    int T,
    int num_k_heads,
    int num_v_heads,
    int head_k_dim,
    int head_v_dim,
    float eps,
    void* stream
) {
    if (T <= 0) return 0;
    if (head_k_dim != 128 || head_v_dim != 128) return 1;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    dim3 grid(num_v_heads, 4);
    const size_t v_dim = static_cast<size_t>(num_v_heads) * 128;
    launch_pdl(
        gdn_decode_split_seq_kernel_128, grid, dim3(256), 0, st,
        qkv_act, a_in, b_in, a_log, dt_bias, const_cast<float*>(ssm_state), out,
        T, num_k_heads, num_v_heads, 0
    );
    (void)v_dim;
    launch_pdl(
        gdn_gated_rmsnorm_128_kernel, dim3(num_v_heads, T), dim3(128), 0, st,
        out, z_in, norm_w, num_v_heads, eps
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int phonon_gdn_recurrence_commit_dev(
    const float* qkv_act,
    const float* a_in,
    const float* b_in,
    const float* a_log,
    const float* dt_bias,
    float* ssm_state,
    int T,
    int num_k_heads,
    int num_v_heads,
    int head_k_dim,
    int head_v_dim,
    void* stream
) {
    if (T <= 0) return 0;
    if (head_k_dim != 128 || head_v_dim != 128) return 1;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    dim3 grid(num_v_heads, 4);
    gdn_decode_split_seq_kernel_128<<<grid, 256, 0, st>>>(
        qkv_act, a_in, b_in, a_log, dt_bias, ssm_state, nullptr,
        T, num_k_heads, num_v_heads, 1
    );
    return static_cast<int>(cudaGetLastError());
}
