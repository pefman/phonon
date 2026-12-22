// DFlash 2 parallel block drafter CUDA kernels (sm_120).
//
// Kernels:
//   1. phonon_dflash2_rmsnorm_f32_wbf16   — RMSNorm (hidden=2048 or head_dim=128)
//   2. phonon_dflash2_dynamic_conv_f32    — 2-tap grouped causal dynamic conv (prepare/finish)
//   3. phonon_dflash2_rope_kv_ring_write  — NeoX RoPE on Q/K + commit context K/V to 2048 ring
//   4. phonon_dflash2_sliding_gqa_attn    — Causal sliding-window (2048) GQA attention (16Q/2KV)
//   5. phonon_dflash2_residual_add_f32    — Elementwise residual add
//   6. phonon_dflash2_selector_greedy     — Rank-256 top-16 bilinear path selector reading
//                                           codebooks directly from mapped pinned host RAM
//   7. phonon_dflash2_topk_f32            — Row-wise top-K (K <= 16) over [M, vocab_size] logits

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum_256(float v, float* smem) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float total = 0.0f;
    if (warp == 0) {
        total = (lane < 8) ? smem[lane] : 0.0f;
        total = warp_reduce_sum(total);
        if (lane == 0) smem[0] = total;
    }
    __syncthreads();
    return smem[0];
}

// 1. RMSNorm: y[r, c] = x[r, c] * rsqrt(mean(x[r]^2) + eps) * w[c]
__global__ void dflash2_rmsnorm_kernel(
    const float* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    float* __restrict__ y,
    int rows,
    int dim,
    float eps
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    const float* xr = x + static_cast<size_t>(row) * dim;
    float* yr = y + static_cast<size_t>(row) * dim;

    float sq = 0.0f;
    for (int c = threadIdx.x; c < dim; c += blockDim.x) {
        float v = xr[c];
        sq += v * v;
    }
    __shared__ float smem[8];
    float sum_sq = block_reduce_sum_256(sq, smem);
    float inv = rsqrtf(sum_sq / static_cast<float>(dim) + eps);
    for (int c = threadIdx.x; c < dim; c += blockDim.x) {
        yr[c] = xr[c] * inv * __bfloat162float(w[c]);
    }
}

// 2. Two-tap (or K-tap) grouped causal dynamic convolution.
__global__ void dflash2_dynamic_conv_kernel(
    const float* __restrict__ x,
    const float* __restrict__ dyn,
    const __nv_bfloat16* __restrict__ base,
    float* __restrict__ y,
    int t_len,
    int hidden_size,
    int kernel_size,
    int group_size,
    int stage
) {
    int t = blockIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= t_len || c >= hidden_size) return;

    int groups = hidden_size / group_size;
    int g = c / group_size;
    float acc = 0.0f;
    for (int off = 0; off < kernel_size; ++off) {
        if (off > t) break;
        float b = __bfloat162float(base[((stage * kernel_size + off) * hidden_size) + c]);
        float d = dyn[(((t * 2 + stage) * kernel_size + off) * groups) + g];
        float v = x[(t - off) * hidden_size + c];
        acc += (b + d) * v;
    }
    y[t * hidden_size + c] = acc;
}

// 3a. NeoX RoPE in-place on Q [q_len, num_q_heads, head_dim] at positions start_pos + t
__global__ void dflash2_rope_q_kernel(
    float* __restrict__ q,
    int q_len,
    int num_q_heads,
    int head_dim,
    int start_pos,
    const int32_t* __restrict__ params_dev,
    double rope_theta
) {
    int half = head_dim / 2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = q_len * num_q_heads * half;
    if (idx >= total) return;

    int d = idx % half;
    int rem = idx / half;
    int h = rem % num_q_heads;
    int t = rem / num_q_heads;

    int sp = params_dev ? params_dev[0] : start_pos;
    double pos = static_cast<double>(sp + t);
    double inv_freq = 1.0 / pow(rope_theta, static_cast<double>(2 * d) / static_cast<double>(head_dim));
    float angle = static_cast<float>(pos * inv_freq);
    float c = cosf(angle);
    float s = sinf(angle);

    size_t base = (static_cast<size_t>(t) * num_q_heads + h) * head_dim;
    float x0 = q[base + d];
    float x1 = q[base + d + half];
    q[base + d]        = x0 * c - x1 * s;
    q[base + d + half] = x1 * c + x0 * s;
}

// 3b. NeoX RoPE on K_ctx [ctx_len, H_kv, D] + write K_ctx & V_ctx (BF16) to ring buffer,
//     and NeoX RoPE in-place on K_noise [q_len, H_kv, D].
__global__ void dflash2_rope_k_and_ring_kernel(
    const float* __restrict__ k_ctx,
    const float* __restrict__ v_ctx,
    float* __restrict__ k_noise,
    __nv_bfloat16* __restrict__ k_ring,
    __nv_bfloat16* __restrict__ v_ring,
    int ctx_len,
    int q_len,
    int num_kv_heads,
    int head_dim,
    int start_pos,
    const int32_t* __restrict__ params_dev,
    int ring_cap,
    double rope_theta
) {
    int half = head_dim / 2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = (ctx_len + q_len) * num_kv_heads * half;
    if (idx >= total) return;

    int d = idx % half;
    int rem = idx / half;
    int h = rem % num_kv_heads;
    int t = rem / num_kv_heads;

    int sp = params_dev ? params_dev[0] : start_pos;
    int abs_pos = (sp - ctx_len) + t;
    double inv_freq = 1.0 / pow(rope_theta, static_cast<double>(2 * d) / static_cast<double>(head_dim));
    float angle = static_cast<float>(static_cast<double>(abs_pos) * inv_freq);
    float c = cosf(angle);
    float s = sinf(angle);

    if (t < ctx_len) {
        size_t src = (static_cast<size_t>(t) * num_kv_heads + h) * head_dim;
        float x0 = k_ctx[src + d];
        float x1 = k_ctx[src + d + half];
        float r0 = x0 * c - x1 * s;
        float r1 = x1 * c + x0 * s;

        int slot = abs_pos % ring_cap;
        if (slot < 0) slot += ring_cap;
        size_t dst = (static_cast<size_t>(slot) * num_kv_heads + h) * head_dim;
        k_ring[dst + d]        = __float2bfloat16(r0);
        k_ring[dst + d + half] = __float2bfloat16(r1);
        v_ring[dst + d]        = __float2bfloat16(v_ctx[src + d]);
        v_ring[dst + d + half] = __float2bfloat16(v_ctx[src + d + half]);
    } else {
        int qi = t - ctx_len;
        size_t base = (static_cast<size_t>(qi) * num_kv_heads + h) * head_dim;
        float x0 = k_noise[base + d];
        float x1 = k_noise[base + d + half];
        k_noise[base + d]        = x0 * c - x1 * s;
        k_noise[base + d + half] = x1 * c + x0 * s;
    }
}

// 4. Causal sliding-window GQA attention over [ring context, transient noise].
__global__ void dflash2_sliding_gqa_attn_kernel(
    const float* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_ring,
    const __nv_bfloat16* __restrict__ v_ring,
    const float* __restrict__ k_noise,
    const float* __restrict__ v_noise,
    float* __restrict__ out,
    int q_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int start_pos,
    int ring_cap,
    int sliding_window,
    int min_valid_pos,
    const int32_t* __restrict__ params_dev
) {
    int hq = blockIdx.x;
    int qi = blockIdx.y;
    int d = threadIdx.x;
    if (hq >= num_q_heads || qi >= q_len || d >= head_dim) return;

    int sp = params_dev ? params_dev[0] : start_pos;
    int mv = params_dev ? params_dev[1] : min_valid_pos;

    int kv_groups = num_q_heads / num_kv_heads;
    int hkv = hq / kv_groups;
    float scale = rsqrtf(static_cast<float>(head_dim));

    float q_val = q[(static_cast<size_t>(qi) * num_q_heads + hq) * head_dim + d];

    int q_pos = sp + qi;
    int k_min = q_pos - sliding_window + 1;
    if (k_min < 0) k_min = 0;
    int ring_oldest = sp - ring_cap;
    if (k_min < ring_oldest) k_min = ring_oldest;
    if (k_min < mv) k_min = mv;
    int k_max = q_pos;

    float m_i = -1e30f;
    float l_i = 0.0f;
    float acc = 0.0f;

    __shared__ float smem[4];

    for (int k_pos = k_min; k_pos <= k_max; ++k_pos) {
        float k_val, v_val;
        if (k_pos < sp) {
            int slot = k_pos % ring_cap;
            size_t off = (static_cast<size_t>(slot) * num_kv_heads + hkv) * head_dim + d;
            k_val = __bfloat162float(k_ring[off]);
            v_val = __bfloat162float(v_ring[off]);
        } else {
            int ni = k_pos - sp;
            size_t off = (static_cast<size_t>(ni) * num_kv_heads + hkv) * head_dim + d;
            k_val = k_noise[off];
            v_val = v_noise[off];
        }

        float prod = q_val * k_val;
        int lane = d & 31;
        int warp = d >> 5;
        prod = warp_reduce_sum(prod);
        if (lane == 0) smem[warp] = prod;
        __syncthreads();
        float dot = 0.0f;
        if (warp == 0) {
            dot = (lane < 4) ? smem[lane] : 0.0f;
            dot = warp_reduce_sum(dot);
            if (lane == 0) smem[0] = dot;
        }
        __syncthreads();
        float score = smem[0] * scale;

        float m_new = fmaxf(m_i, score);
        float alpha = expf(m_i - m_new);
        float p = expf(score - m_new);
        l_i = l_i * alpha + p;
        acc = acc * alpha + p * v_val;
        m_i = m_new;
    }

    out[(static_cast<size_t>(qi) * num_q_heads + hq) * head_dim + d] =
        (l_i > 0.0f) ? (acc / l_i) : 0.0f;
}

// 5. Residual add: y[i] = a[i] + b[i]
__global__ void dflash2_residual_add_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ y,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a[i] + b[i];
}

// 6. Rank-256 Candidate Path Selector (greedy) reading codebooks from mapped pinned host RAM.
__global__ void dflash2_selector_greedy_kernel(
    const float* __restrict__ h_proj,
    const int32_t* __restrict__ cand_ids,
    const float* __restrict__ unary_logits,
    const __nv_bfloat16* __restrict__ pred_cb,
    const __nv_bfloat16* __restrict__ succ_cb,
    int32_t* __restrict__ selected_ids,
    float* __restrict__ out_scores,
    int m_slots,
    int top_k,
    int rank,
    int32_t anchor_id,
    const int32_t* __restrict__ params_dev
) {
    int r = threadIdx.x;
    __shared__ float smem[8];
    __shared__ int32_t s_pred;
    if (r == 0) s_pred = params_dev ? params_dev[2] : anchor_id;
    __syncthreads();

    for (int pos = 0; pos < m_slots; ++pos) {
        int32_t pred = s_pred;
        float a = 0.0f;
        if (r < rank) {
            a = __bfloat162float(pred_cb[static_cast<size_t>(pred) * rank + r])
                * h_proj[static_cast<size_t>(pos) * rank + r];
        }

        float best_score = -1e30f;
        int32_t best_cand = 0;

        for (int k = 0; k < top_k; ++k) {
            int32_t cid = cand_ids[pos * top_k + k];
            float prod = 0.0f;
            if (r < rank) {
                prod = a * __bfloat162float(succ_cb[static_cast<size_t>(cid) * rank + r]);
            }
            float dot = block_reduce_sum_256(prod, smem);
            if (r == 0) {
                float sc = unary_logits[pos * top_k + k] + dot;
                if (out_scores != nullptr) {
                    out_scores[pos * top_k + k] = sc;
                }
                if (sc > best_score) {
                    best_score = sc;
                    best_cand = cid;
                }
            }
        }
        if (r == 0) {
            selected_ids[pos] = best_cand;
            s_pred = best_cand;
        }
        __syncthreads();
    }
}

// 7. Row-wise top-K (K <= 16) over [M, vocab_size] float logits.
__global__ void dflash2_topk_kernel(
    const float* __restrict__ logits,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_vals,
    int m_slots,
    int vocab_size,
    int top_k
) {
    int row = blockIdx.x;
    if (row >= m_slots) return;
    const float* lr = logits + static_cast<size_t>(row) * vocab_size;

    float local_v[16];
    int32_t local_i[16];
    for (int k = 0; k < 16; ++k) {
        local_v[k] = -1e30f;
        local_i[k] = -1;
    }

    for (int v = threadIdx.x; v < vocab_size; v += blockDim.x) {
        float val = lr[v];
        if (val > local_v[top_k - 1]) {
            int pos = top_k - 1;
            while (pos > 0 && val > local_v[pos - 1]) {
                local_v[pos] = local_v[pos - 1];
                local_i[pos] = local_i[pos - 1];
                --pos;
            }
            local_v[pos] = val;
            local_i[pos] = v;
        }
    }

    __shared__ float s_val[256];
    __shared__ int32_t s_id[256];
    __shared__ int s_head[256];
    int tid = threadIdx.x;
    int cur = 0;

    for (int out_k = 0; out_k < top_k; ++out_k) {
        s_val[tid] = (cur < top_k) ? local_v[cur] : -1e30f;
        s_id[tid] = (cur < top_k) ? local_i[cur] : -1;
        s_head[tid] = tid;
        __syncthreads();

        for (int stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride) {
                float v0 = s_val[tid];
                float v1 = s_val[tid + stride];
                if (v1 > v0 || (v1 == v0 && s_id[tid + stride] < s_id[tid])) {
                    s_val[tid] = v1;
                    s_id[tid] = s_id[tid + stride];
                    s_head[tid] = s_head[tid + stride];
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            out_vals[row * top_k + out_k] = s_val[0];
            out_ids[row * top_k + out_k] = s_id[0];
        }
        if (tid == s_head[0]) {
            ++cur;
        }
        __syncthreads();
    }
}

} // namespace

extern "C" int phonon_dflash2_rmsnorm_f32_wbf16(
    const void* x,
    const void* w,
    void* y,
    int rows,
    int dim,
    float eps,
    void* stream
) {
    if (rows <= 0 || dim <= 0) return 0;
    dflash2_rmsnorm_kernel<<<rows, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const float*>(x),
        static_cast<const __nv_bfloat16*>(w),
        static_cast<float*>(y),
        rows,
        dim,
        eps
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int phonon_dflash2_dynamic_conv_f32(
    const void* x,
    const void* dyn,
    const void* base,
    void* y,
    int t_len,
    int hidden_size,
    int kernel_size,
    int group_size,
    int stage,
    void* stream
) {
    if (t_len <= 0 || hidden_size <= 0) return 0;
    dim3 block(256);
    dim3 grid((hidden_size + 255) / 256, t_len);
    dflash2_dynamic_conv_kernel<<<grid, block, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const float*>(x),
        static_cast<const float*>(dyn),
        static_cast<const __nv_bfloat16*>(base),
        static_cast<float*>(y),
        t_len,
        hidden_size,
        kernel_size,
        group_size,
        stage
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int phonon_dflash2_rope_kv_ring_write(
    void* q,
    const void* k_ctx,
    const void* v_ctx,
    void* k_noise,
    void* k_ring,
    void* v_ring,
    int ctx_len,
    int q_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int start_pos,
    int ring_cap,
    double rope_theta,
    void* stream
) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    int half = head_dim / 2;
    int total_q = q_len * num_q_heads * half;
    if (total_q > 0) {
        dflash2_rope_q_kernel<<<(total_q + 255) / 256, 256, 0, s>>>(
            static_cast<float*>(q), q_len, num_q_heads, head_dim, start_pos, nullptr, rope_theta
        );
    }
    int total_k = (ctx_len + q_len) * num_kv_heads * half;
    if (total_k > 0) {
        dflash2_rope_k_and_ring_kernel<<<(total_k + 255) / 256, 256, 0, s>>>(
            static_cast<const float*>(k_ctx),
            static_cast<const float*>(v_ctx),
            static_cast<float*>(k_noise),
            static_cast<__nv_bfloat16*>(k_ring),
            static_cast<__nv_bfloat16*>(v_ring),
            ctx_len,
            q_len,
            num_kv_heads,
            head_dim,
            start_pos,
            nullptr,
            ring_cap,
            rope_theta
        );
    }
    return static_cast<int>(cudaGetLastError());
}

extern "C" int phonon_dflash2_rope_kv_ring_write_devparams(
    void* q,
    const void* k_ctx,
    const void* v_ctx,
    void* k_noise,
    void* k_ring,
    void* v_ring,
    int ctx_len,
    int q_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    const void* params_dev,
    int ring_cap,
    double rope_theta,
    void* stream
) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const int32_t* pdev = static_cast<const int32_t*>(params_dev);
    int half = head_dim / 2;
    int total_q = q_len * num_q_heads * half;
    if (total_q > 0) {
        dflash2_rope_q_kernel<<<(total_q + 255) / 256, 256, 0, s>>>(
            static_cast<float*>(q), q_len, num_q_heads, head_dim, 0, pdev, rope_theta
        );
    }
    int total_k = (ctx_len + q_len) * num_kv_heads * half;
    if (total_k > 0) {
        dflash2_rope_k_and_ring_kernel<<<(total_k + 255) / 256, 256, 0, s>>>(
            static_cast<const float*>(k_ctx),
            static_cast<const float*>(v_ctx),
            static_cast<float*>(k_noise),
            static_cast<__nv_bfloat16*>(k_ring),
            static_cast<__nv_bfloat16*>(v_ring),
            ctx_len,
            q_len,
            num_kv_heads,
            head_dim,
            0,
            pdev,
            ring_cap,
            rope_theta
        );
    }
    return static_cast<int>(cudaGetLastError());
}

extern "C" int phonon_dflash2_sliding_gqa_attn_bounded(
    const void* q,
    const void* k_ring,
    const void* v_ring,
    const void* k_noise,
    const void* v_noise,
    void* out,
    int q_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int start_pos,
    int ring_cap,
    int sliding_window,
    int min_valid_pos,
    void* stream
) {
    if (q_len <= 0) return 0;
    dim3 grid(num_q_heads, q_len);
    dim3 block(head_dim);
    dflash2_sliding_gqa_attn_kernel<<<grid, block, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const float*>(q),
        static_cast<const __nv_bfloat16*>(k_ring),
        static_cast<const __nv_bfloat16*>(v_ring),
        static_cast<const float*>(k_noise),
        static_cast<const float*>(v_noise),
        static_cast<float*>(out),
        q_len,
        num_q_heads,
        num_kv_heads,
        head_dim,
        start_pos,
        ring_cap,
        sliding_window,
        min_valid_pos,
        nullptr
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int phonon_dflash2_sliding_gqa_attn_bounded_devparams(
    const void* q,
    const void* k_ring,
    const void* v_ring,
    const void* k_noise,
    const void* v_noise,
    void* out,
    int q_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    const void* params_dev,
    int ring_cap,
    int sliding_window,
    void* stream
) {
    if (q_len <= 0) return 0;
    dim3 grid(num_q_heads, q_len);
    dim3 block(head_dim);
    dflash2_sliding_gqa_attn_kernel<<<grid, block, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const float*>(q),
        static_cast<const __nv_bfloat16*>(k_ring),
        static_cast<const __nv_bfloat16*>(v_ring),
        static_cast<const float*>(k_noise),
        static_cast<const float*>(v_noise),
        static_cast<float*>(out),
        q_len,
        num_q_heads,
        num_kv_heads,
        head_dim,
        0,
        ring_cap,
        sliding_window,
        0,
        static_cast<const int32_t*>(params_dev)
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int phonon_dflash2_residual_add_f32(
    const void* a,
    const void* b,
    void* y,
    int n,
    void* stream
) {
    if (n <= 0) return 0;
    dflash2_residual_add_kernel<<<(n + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const float*>(a),
        static_cast<const float*>(b),
        static_cast<float*>(y),
        n
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int phonon_dflash2_selector_greedy(
    const void* h_proj,
    const void* cand_ids,
    const void* unary_logits,
    const void* pred_cb,
    const void* succ_cb,
    void* selected_ids,
    void* out_scores,
    int m_slots,
    int top_k,
    int rank,
    int32_t anchor_id,
    void* stream
) {
    if (m_slots <= 0) return 0;
    dflash2_selector_greedy_kernel<<<1, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const float*>(h_proj),
        static_cast<const int32_t*>(cand_ids),
        static_cast<const float*>(unary_logits),
        static_cast<const __nv_bfloat16*>(pred_cb),
        static_cast<const __nv_bfloat16*>(succ_cb),
        static_cast<int32_t*>(selected_ids),
        static_cast<float*>(out_scores),
        m_slots,
        top_k,
        rank,
        anchor_id,
        nullptr
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int phonon_dflash2_selector_greedy_devparams(
    const void* h_proj,
    const void* cand_ids,
    const void* unary_logits,
    const void* pred_cb,
    const void* succ_cb,
    void* selected_ids,
    void* out_scores,
    int m_slots,
    int top_k,
    int rank,
    const void* params_dev,
    void* stream
) {
    if (m_slots <= 0) return 0;
    dflash2_selector_greedy_kernel<<<1, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const float*>(h_proj),
        static_cast<const int32_t*>(cand_ids),
        static_cast<const float*>(unary_logits),
        static_cast<const __nv_bfloat16*>(pred_cb),
        static_cast<const __nv_bfloat16*>(succ_cb),
        static_cast<int32_t*>(selected_ids),
        static_cast<float*>(out_scores),
        m_slots,
        top_k,
        rank,
        0,
        static_cast<const int32_t*>(params_dev)
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int phonon_dflash2_topk_f32(
    const void* logits,
    void* out_ids,
    void* out_vals,
    int m_slots,
    int vocab_size,
    int top_k,
    void* stream
) {
    if (m_slots <= 0 || vocab_size <= 0 || top_k <= 0 || top_k > 16) return 1;
    dflash2_topk_kernel<<<m_slots, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const float*>(logits),
        static_cast<int32_t*>(out_ids),
        static_cast<float*>(out_vals),
        m_slots,
        vocab_size,
        top_k
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int phonon_dflash2_sliding_gqa_attn(
    const void* q,
    const void* k_ring,
    const void* v_ring,
    const void* k_noise,
    const void* v_noise,
    void* out,
    int q_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int start_pos,
    int ring_cap,
    int sliding_window,
    void* stream
) {
    return phonon_dflash2_sliding_gqa_attn_bounded(
        q, k_ring, v_ring, k_noise, v_noise, out,
        q_len, num_q_heads, num_kv_heads, head_dim,
        start_pos, ring_cap, sliding_window, 0, stream
    );
}

// 8. Scatter one target tap tensor [T, H] into concatenated taps [T, num_taps * H] at slot tap_idx.
__global__ void dflash2_scatter_tap_kernel(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int src_tok_off,
    int t_len,
    int hidden_size,
    int tap_idx,
    int num_taps
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = t_len * hidden_size;
    if (idx >= total) return;
    int tok = idx / hidden_size;
    int col = idx % hidden_size;
    size_t src_idx = static_cast<size_t>(src_tok_off + tok) * hidden_size + col;
    dst[(static_cast<size_t>(tok) * num_taps + tap_idx) * hidden_size + col] = src[src_idx];
}

extern "C" int phonon_dflash2_scatter_tap_f32(
    const void* src,
    void* dst,
    int src_tok_off,
    int t_len,
    int hidden_size,
    int tap_idx,
    int num_taps,
    void* stream
) {
    int total = t_len * hidden_size;
    if (total <= 0) return 0;
    int block = 256;
    int grid = (total + block - 1) / block;
    dflash2_scatter_tap_kernel<<<grid, block, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const float*>(src),
        static_cast<float*>(dst),
        src_tok_off,
        t_len,
        hidden_size,
        tap_idx,
        num_taps
    );
    return static_cast<int>(cudaGetLastError());
}
