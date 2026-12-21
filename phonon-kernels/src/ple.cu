// Hand-written CUDA kernels for Position-Learning Enhancement (PLE) — layer 1 only.
// Matches phonon-engine/src/ple.rs (ple_gate_cpu + ple_dilated_conv_seq) with IEEE f32 math.

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

// One block (256 threads) per (tok, stream s) pair.
// Computes GemmaRMSNorm(key) and GemmaRMSNorm(hidden), dot/sqrt(H),
// g = sigmoid(sign(d) * sqrt(max(|d|, 1e-6))), gated = g * value, conv_in = GemmaRMSNorm(gated).
__global__ void ple_gate_kernel(
    const float* __restrict__ key,
    const float* __restrict__ value,
    const float* __restrict__ hidden,
    const float* __restrict__ norm_key_w,
    const float* __restrict__ norm_query_w,
    const float* __restrict__ norm_conv_w,
    float* __restrict__ gated,
    float* __restrict__ conv_in,
    int t, int hc_count, int hidden_size, float eps
) {
    const int row = blockIdx.x;
    if (row >= t * hc_count) return;
    const int tok = row / hc_count;
    const int s = row % hc_count;
    const int hdim = hc_count * hidden_size;
    const int offs = s * hidden_size;
    const size_t base = static_cast<size_t>(tok) * hdim + offs;

    const float* kr = key + base;
    const float* qr = hidden + base;
    const float* vr = value + static_cast<size_t>(tok) * hidden_size;
    const float* w_k = norm_key_w + offs;
    const float* w_q = norm_query_w + offs;
    const float* w_c = norm_conv_w + offs;
    float* gr = gated + base;
    float* cr = conv_in + base;

    __shared__ float smem_k[256];
    __shared__ float smem_q[256];

    float sum_k = 0.0f;
    float sum_q = 0.0f;
    for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
        float kv = kr[i];
        float qv = qr[i];
        sum_k += kv * kv;
        sum_q += qv * qv;
    }
    smem_k[threadIdx.x] = sum_k;
    smem_q[threadIdx.x] = sum_q;
    __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1) {
        if (threadIdx.x < st) {
            smem_k[threadIdx.x] += smem_k[threadIdx.x + st];
            smem_q[threadIdx.x] += smem_q[threadIdx.x + st];
        }
        __syncthreads();
    }
    const float inv_rms_k = rsqrtf(smem_k[0] / static_cast<float>(hidden_size) + eps);
    const float inv_rms_q = rsqrtf(smem_q[0] / static_cast<float>(hidden_size) + eps);

    float dot = 0.0f;
    for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
        float kn = kr[i] * inv_rms_k * (1.0f + w_k[i]);
        float qn = qr[i] * inv_rms_q * (1.0f + w_q[i]);
        dot += kn * qn;
    }
    smem_k[threadIdx.x] = dot;
    __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1) {
        if (threadIdx.x < st) {
            smem_k[threadIdx.x] += smem_k[threadIdx.x + st];
        }
        __syncthreads();
    }

    const float d = smem_k[0] * rsqrtf(static_cast<float>(hidden_size));
    const float sign = (d > 0.0f) ? 1.0f : ((d < 0.0f) ? -1.0f : 0.0f);
    const float abs_d = fmaxf(fabsf(d), 1e-6f);
    const float arg = sign * sqrtf(abs_d);
    const float g = 1.0f / (1.0f + expf(-arg));

    float sum_g = 0.0f;
    for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
        float gv = g * vr[i];
        gr[i] = gv;
        sum_g += gv * gv;
    }
    smem_k[threadIdx.x] = sum_g;
    __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1) {
        if (threadIdx.x < st) {
            smem_k[threadIdx.x] += smem_k[threadIdx.x + st];
        }
        __syncthreads();
    }
    const float inv_rms_c = rsqrtf(smem_k[0] / static_cast<float>(hidden_size) + eps);
    for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
        cr[i] = gr[i] * inv_rms_c * (1.0f + w_c[i]);
    }
}

// One thread per channel c in 0..ch (ch = 8192).
// Processes t tokens sequentially with register-resident conv_state[0..slen).
__global__ void ple_dilated_conv_kernel(
    float* __restrict__ conv_state,
    const float* __restrict__ conv_input,
    const float* __restrict__ conv_weight,
    const float* __restrict__ gated,
    const float* __restrict__ outer_residual,
    float* __restrict__ out,
    int t, int ch, int klen, int dil, int slen
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;

    float w[8];
    for (int k = 0; k < klen; ++k) {
        w[k] = conv_weight[static_cast<size_t>(c) * klen + k];
    }
    float s[16];
    float* s_global = conv_state + static_cast<size_t>(c) * slen;
    for (int i = 0; i < slen; ++i) {
        s[i] = s_global[i];
    }

    for (int tok = 0; tok < t; ++tok) {
        const size_t idx = static_cast<size_t>(tok) * ch + c;
        const float x_cur = conv_input[idx];

        float acc = 0.0f;
        for (int k = 0; k < klen - 1; ++k) {
            acc += s[k * dil] * w[k];
        }
        acc += x_cur * w[klen - 1];

        const float silu_acc = acc / (1.0f + expf(-acc));
        out[idx] = outer_residual[idx] + gated[idx] + silu_acc;

        for (int i = 0; i < slen - 1; ++i) {
            s[i] = s[i + 1];
        }
        if (slen > 0) {
            s[slen - 1] = x_cur;
        }
    }

    for (int i = 0; i < slen; ++i) {
        s_global[i] = s[i];
    }
}

} // namespace

extern "C" int phonon_ple_gate_dev(
    const float* key_dev,
    const float* value_dev,
    const float* hidden_dev,
    const float* norm_key_w_dev,
    const float* norm_query_w_dev,
    const float* norm_conv_w_dev,
    float* gated_dev,
    float* conv_in_dev,
    int t, int hc_count, int hidden_size, float eps,
    void* stream
) {
    if (!key_dev || !value_dev || !hidden_dev || !norm_key_w_dev || !norm_query_w_dev ||
        !norm_conv_w_dev || !gated_dev || !conv_in_dev || t <= 0 || hc_count <= 0 || hidden_size <= 0) {
        return 1;
    }
    ple_gate_kernel<<<t * hc_count, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        key_dev, value_dev, hidden_dev, norm_key_w_dev, norm_query_w_dev, norm_conv_w_dev,
        gated_dev, conv_in_dev, t, hc_count, hidden_size, eps
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int phonon_ple_dilated_conv_dev(
    float* conv_state_dev,
    const float* conv_input_dev,
    const float* conv_weight_dev,
    const float* gated_dev,
    const float* outer_residual_dev,
    float* out_dev,
    int t, int ch, int klen, int dil, int slen,
    void* stream
) {
    if (!conv_state_dev || !conv_input_dev || !conv_weight_dev || !gated_dev ||
        !outer_residual_dev || !out_dev || t <= 0 || ch <= 0 || klen <= 0 || klen > 8 || slen > 16) {
        return 1;
    }
    const int threads = 256;
    const int blocks = (ch + threads - 1) / threads;
    ple_dilated_conv_kernel<<<blocks, threads, 0, static_cast<cudaStream_t>(stream)>>>(
        conv_state_dev, conv_input_dev, conv_weight_dev, gated_dev, outer_residual_dev, out_dev,
        t, ch, klen, dil, slen
    );
    return static_cast<int>(cudaGetLastError());
}

__global__ void ple_dilated_conv_step_kernel(
    const float* __restrict__ state_in,
    float* __restrict__ state_out,
    const float* __restrict__ conv_input,
    const float* __restrict__ conv_weight,
    const float* __restrict__ gated,
    const float* __restrict__ outer_residual,
    float* __restrict__ out,
    int tok, int ch, int klen, int dil, int slen
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;

    const float* s_in = state_in + static_cast<size_t>(c) * slen;
    float* s_out = state_out + static_cast<size_t>(c) * slen;
    const size_t idx = static_cast<size_t>(tok) * ch + c;
    const float x_cur = conv_input[idx];

    float acc = 0.0f;
    for (int k = 0; k < klen - 1; ++k) {
        acc += s_in[k * dil] * conv_weight[static_cast<size_t>(c) * klen + k];
    }
    acc += x_cur * conv_weight[static_cast<size_t>(c) * klen + (klen - 1)];

    const float silu_acc = acc / (1.0f + expf(-acc));
    out[idx] = outer_residual[idx] + gated[idx] + silu_acc;

    for (int i = 0; i < slen - 1; ++i) {
        s_out[i] = s_in[i + 1];
    }
    if (slen > 0) {
        s_out[slen - 1] = x_cur;
    }
}

extern "C" int phonon_ple_dilated_conv_step_dev(
    const float* state_in_dev,
    float* state_out_dev,
    const float* conv_input_dev,
    const float* conv_weight_dev,
    const float* gated_dev,
    const float* outer_residual_dev,
    float* out_dev,
    int tok, int ch, int klen, int dil, int slen,
    void* stream
) {
    if (!state_in_dev || !state_out_dev || !conv_input_dev || !conv_weight_dev || !gated_dev ||
        !outer_residual_dev || !out_dev || tok < 0 || ch <= 0 || klen <= 0 || klen > 8 || slen > 16) {
        return 1;
    }
    const int threads = 256;
    const int blocks = (ch + threads - 1) / threads;
    ple_dilated_conv_step_kernel<<<blocks, threads, 0, static_cast<cudaStream_t>(stream)>>>(
        state_in_dev, state_out_dev, conv_input_dev, conv_weight_dev, gated_dev, outer_residual_dev,
        out_dev, tok, ch, klen, dil, slen
    );
    return static_cast<int>(cudaGetLastError());
}
