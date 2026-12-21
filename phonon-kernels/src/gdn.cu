// Hand-written CUDA kernels for Gated DeltaNet (GDN) linear attention (30 layers in Qwen4-35B-A3B).
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplus_f(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return expf(x);
    return logf(1.0f + expf(x));
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float block128_sum(float v, float* sh_red) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) sh_red[warp] = v;
    __syncthreads();
    float total = 0.0f;
    if (warp == 0) {
        total = (lane < 4) ? sh_red[lane] : 0.0f;
        total = warp_sum(total);
        if (lane == 0) sh_red[0] = total;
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
    int qkv_dim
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

    for (int t = 0; t < T; ++t) {
        float x = qkv_in[t * qkv_dim + c];
        float acc = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, x * w3)));
        qkv_act[t * qkv_dim + c] = silu_f(acc);
        s0 = s1;
        s1 = s2;
        s2 = x;
    }

    conv_state[c * 3 + 0] = s0;
    conv_state[c * 3 + 1] = s1;
    conv_state[c * 3 + 2] = s2;
}

// Kernel 2: Per-head L2 norm + Delta-rule recurrence + sigmoid-gated RMSNorm.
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
    float neg_exp_alog = -expf(a_log[hv]);
    float dt_b = dt_bias[hv];
    float q_scale = rsqrtf(128.0f);

    float* s_base = ssm_state + (size_t)hv * (128 * 128);

    // Keep column S[0..128, j] in registers across all T tokens in the chunk!
    float s_col[128];
    #pragma unroll 4
    for (int i = 0; i < 128; ++i) {
        s_col[i] = s_base[i * 128 + j];
    }

    __shared__ float sh_q[128];
    __shared__ float sh_k[128];
    __shared__ float sh_red[4];

    for (int t = 0; t < T; ++t) {
        const float* row = qkv_act + (size_t)t * qkv_dim;
        float qv = row[hk * 128 + j];
        float kv = row[q_size + hk * 128 + j];

        float q_ss = block128_sum(qv * qv, sh_red);
        float k_ss = block128_sum(kv * kv, sh_red);
        sh_q[j] = qv * rsqrtf(q_ss + 1e-6f) * q_scale;
        sh_k[j] = kv * rsqrtf(k_ss + 1e-6f);
        __syncthreads();

        float g = neg_exp_alog * softplus_f(a_in[t * num_v_heads + hv] + dt_b);
        float decay = expf(g);
        float beta = sigmoid_f(b_in[t * num_v_heads + hv]);
        float vj = row[2 * q_size + hv * 128 + j];

        float v_pred = 0.0f;
        #pragma unroll 8
        for (int i = 0; i < 128; ++i) {
            float s = s_col[i] * decay;
            s_col[i] = s;
            v_pred = fmaf(s, sh_k[i], v_pred);
        }

        float delta = beta * (vj - v_pred);
        float o_j = 0.0f;
        #pragma unroll 8
        for (int i = 0; i < 128; ++i) {
            float s = fmaf(sh_k[i], delta, s_col[i]);
            s_col[i] = s;
            o_j = fmaf(s, sh_q[i], o_j);
        }

        float o_ss = block128_sum(o_j * o_j, sh_red);
        float o_inv = rsqrtf(o_ss * (1.0f / 128.0f) + eps);
        float zj = z_in[((size_t)t * num_v_heads + hv) * 128 + j];
        out[((size_t)t * num_v_heads + hv) * 128 + j] = (o_j * o_inv * nw_j) * sigmoid_f(zj);
        __syncthreads();
    }

    #pragma unroll 4
    for (int i = 0; i < 128; ++i) {
        s_base[i * 128 + j] = s_col[i];
    }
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
    gdn_conv1d_silu_kernel<<<blocks, threads, 0, static_cast<cudaStream_t>(stream)>>>(
        qkv_in, conv_state, conv_w, qkv_act, T, qkv_dim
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
    gdn_recurrence_gated_norm_kernel_128<<<num_v_heads, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        qkv_act, a_in, b_in, z_in, a_log, dt_bias, norm_w, ssm_state, out,
        T, num_k_heads, num_v_heads, eps
    );
    return static_cast<int>(cudaGetLastError());
}
