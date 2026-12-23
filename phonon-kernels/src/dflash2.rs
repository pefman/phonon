//! Safe Rust wrappers for DFlash 2 drafter CUDA kernels, sliding-window KV ring,
//! and the linear-projection interface (BF16 placeholder today, Format v2 int8
//! W8A16 drop-in once feat/format-v2 lands).

use std::collections::HashMap;
use std::ffi::c_void;

use crate::{
    CudaError, CudaStream, DeviceBuf, MappedPinnedBuf, alloc_bytes, linear_bf16_w_dev_async,
    silu_mul_dev,
};

#[cfg(phonon_has_cuda)]
unsafe extern "C" {
    fn phonon_dflash2_rmsnorm_f32_wbf16(
        x: *const c_void,
        w: *const c_void,
        y: *mut c_void,
        rows: i32,
        dim: i32,
        eps: f32,
        stream: *mut c_void,
    ) -> i32;

    fn phonon_dflash2_dynamic_conv_f32(
        x: *const c_void,
        dyn_k: *const c_void,
        base: *const c_void,
        y: *mut c_void,
        t_len: i32,
        hidden_size: i32,
        kernel_size: i32,
        group_size: i32,
        stage: i32,
        stream: *mut c_void,
    ) -> i32;

    fn phonon_dflash2_rope_kv_ring_write(
        q: *mut c_void,
        k_ctx: *const c_void,
        v_ctx: *const c_void,
        k_noise: *mut c_void,
        k_ring: *mut c_void,
        v_ring: *mut c_void,
        ctx_len: i32,
        q_len: i32,
        num_q_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        start_pos: i32,
        ring_cap: i32,
        rope_theta: f64,
        stream: *mut c_void,
    ) -> i32;

    fn phonon_dflash2_sliding_gqa_attn(
        q: *const c_void,
        k_ring: *const c_void,
        v_ring: *const c_void,
        k_noise: *const c_void,
        v_noise: *const c_void,
        out: *mut c_void,
        q_len: i32,
        num_q_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        start_pos: i32,
        ring_cap: i32,
        sliding_window: i32,
        stream: *mut c_void,
    ) -> i32;

    fn phonon_dflash2_residual_add_f32(
        a: *const c_void,
        b: *const c_void,
        y: *mut c_void,
        n: i32,
        stream: *mut c_void,
    ) -> i32;

    fn phonon_dflash2_selector_greedy(
        h_proj: *const c_void,
        cand_ids: *const c_void,
        unary_logits: *const c_void,
        pred_cb: *const c_void,
        succ_cb: *const c_void,
        selected_ids: *mut c_void,
        out_scores: *mut c_void,
        m_slots: i32,
        top_k: i32,
        rank: i32,
        anchor_id: i32,
        stream: *mut c_void,
    ) -> i32;

    fn phonon_dflash2_sliding_gqa_attn_bounded(
        q: *const c_void,
        k_ring: *const c_void,
        v_ring: *const c_void,
        k_noise: *const c_void,
        v_noise: *const c_void,
        out: *mut c_void,
        q_len: i32,
        num_q_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        start_pos: i32,
        ring_cap: i32,
        sliding_window: i32,
        min_valid_pos: i32,
        stream: *mut c_void,
    ) -> i32;
    fn phonon_dflash2_scatter_tap_f32(
        src: *const c_void,
        dst: *mut c_void,
        src_tok_off: i32,
        t_len: i32,
        hidden_size: i32,
        tap_idx: i32,
        num_taps: i32,
        stream: *mut c_void,
    ) -> i32;
    fn phonon_dflash2_rope_kv_ring_write_devparams(
        q: *mut c_void,
        k_ctx: *const c_void,
        v_ctx: *const c_void,
        k_noise: *mut c_void,
        k_ring: *mut c_void,
        v_ring: *mut c_void,
        ctx_len: i32,
        q_len: i32,
        num_q_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        params_dev: *const c_void,
        ring_cap: i32,
        rope_theta: f64,
        stream: *mut c_void,
    ) -> i32;
    fn phonon_dflash2_sliding_gqa_attn_bounded_devparams(
        q: *const c_void,
        k_ring: *const c_void,
        v_ring: *const c_void,
        k_noise: *const c_void,
        v_noise: *const c_void,
        out: *mut c_void,
        q_len: i32,
        num_q_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        params_dev: *const c_void,
        ring_cap: i32,
        sliding_window: i32,
        stream: *mut c_void,
    ) -> i32;
    fn phonon_dflash2_selector_greedy_devparams(
        h_proj: *const c_void,
        cand_ids: *const c_void,
        unary_logits: *const c_void,
        pred_cb: *const c_void,
        succ_cb: *const c_void,
        selected_ids: *mut c_void,
        out_scores: *mut c_void,
        m_slots: i32,
        top_k: i32,
        rank: i32,
        params_dev: *const c_void,
        stream: *mut c_void,
    ) -> i32;
    fn phonon_dflash2_topk_f32(
        logits: *const c_void,
        out_ids: *mut c_void,
        out_vals: *mut c_void,
        m_slots: i32,
        vocab_size: i32,
        top_k: i32,
        stream: *mut c_void,
    ) -> i32;
}

#[inline]
fn check_rc(rc: i32) -> Result<(), CudaError> {
    if rc == 0 { Ok(()) } else { Err(CudaError(rc)) }
}

pub fn dflash2_rmsnorm_dev(
    x: &DeviceBuf,
    w: &DeviceBuf,
    y: &mut DeviceBuf,
    rows: usize,
    dim: usize,
    eps: f32,
    stream: &CudaStream,
) -> Result<(), CudaError> {
    #[cfg(phonon_has_cuda)]
    unsafe {
        check_rc(phonon_dflash2_rmsnorm_f32_wbf16(
            x.as_ptr(),
            w.as_ptr(),
            y.as_mut_ptr(),
            rows as i32,
            dim as i32,
            eps,
            stream.raw(),
        ))
    }
    #[cfg(not(phonon_has_cuda))]
    {
        let _ = (x, w, y, rows, dim, eps, stream);
        Err(CudaError(-1))
    }
}

#[allow(clippy::too_many_arguments)]
pub fn dflash2_dynamic_conv_dev(
    x: &DeviceBuf,
    dyn_k: &DeviceBuf,
    base: &DeviceBuf,
    y: &mut DeviceBuf,
    t_len: usize,
    hidden_size: usize,
    kernel_size: usize,
    group_size: usize,
    stage: usize,
    stream: &CudaStream,
) -> Result<(), CudaError> {
    #[cfg(phonon_has_cuda)]
    unsafe {
        check_rc(phonon_dflash2_dynamic_conv_f32(
            x.as_ptr(),
            dyn_k.as_ptr(),
            base.as_ptr(),
            y.as_mut_ptr(),
            t_len as i32,
            hidden_size as i32,
            kernel_size as i32,
            group_size as i32,
            stage as i32,
            stream.raw(),
        ))
    }
    #[cfg(not(phonon_has_cuda))]
    {
        let _ = (
            x,
            dyn_k,
            base,
            y,
            t_len,
            hidden_size,
            kernel_size,
            group_size,
            stage,
            stream,
        );
        Err(CudaError(-1))
    }
}

#[allow(clippy::too_many_arguments)]
pub fn dflash2_rope_kv_ring_write_dev(
    q: &mut DeviceBuf,
    k_ctx: &DeviceBuf,
    v_ctx: &DeviceBuf,
    k_noise: &mut DeviceBuf,
    k_ring: &mut DeviceBuf,
    v_ring: &mut DeviceBuf,
    ctx_len: usize,
    q_len: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    start_pos: usize,
    ring_cap: usize,
    rope_theta: f64,
    stream: &CudaStream,
) -> Result<(), CudaError> {
    #[cfg(phonon_has_cuda)]
    unsafe {
        check_rc(phonon_dflash2_rope_kv_ring_write(
            q.as_mut_ptr(),
            k_ctx.as_ptr(),
            v_ctx.as_ptr(),
            k_noise.as_mut_ptr(),
            k_ring.as_mut_ptr(),
            v_ring.as_mut_ptr(),
            ctx_len as i32,
            q_len as i32,
            num_q_heads as i32,
            num_kv_heads as i32,
            head_dim as i32,
            start_pos as i32,
            ring_cap as i32,
            rope_theta,
            stream.raw(),
        ))
    }
    #[cfg(not(phonon_has_cuda))]
    {
        let _ = (
            q,
            k_ctx,
            v_ctx,
            k_noise,
            k_ring,
            v_ring,
            ctx_len,
            q_len,
            num_q_heads,
            num_kv_heads,
            head_dim,
            start_pos,
            ring_cap,
            rope_theta,
            stream,
        );
        Err(CudaError(-1))
    }
}

#[allow(clippy::too_many_arguments)]
pub fn dflash2_sliding_gqa_attn_dev(
    q: &DeviceBuf,
    k_ring: &DeviceBuf,
    v_ring: &DeviceBuf,
    k_noise: &DeviceBuf,
    v_noise: &DeviceBuf,
    out: &mut DeviceBuf,
    q_len: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    start_pos: usize,
    ring_cap: usize,
    sliding_window: usize,
    stream: &CudaStream,
) -> Result<(), CudaError> {
    #[cfg(phonon_has_cuda)]
    unsafe {
        check_rc(phonon_dflash2_sliding_gqa_attn(
            q.as_ptr(),
            k_ring.as_ptr(),
            v_ring.as_ptr(),
            k_noise.as_ptr(),
            v_noise.as_ptr(),
            out.as_mut_ptr(),
            q_len as i32,
            num_q_heads as i32,
            num_kv_heads as i32,
            head_dim as i32,
            start_pos as i32,
            ring_cap as i32,
            sliding_window as i32,
            stream.raw(),
        ))
    }
    #[cfg(not(phonon_has_cuda))]
    {
        let _ = (
            q,
            k_ring,
            v_ring,
            k_noise,
            v_noise,
            out,
            q_len,
            num_q_heads,
            num_kv_heads,
            head_dim,
            start_pos,
            ring_cap,
            sliding_window,
            stream,
        );
        Err(CudaError(-1))
    }
}

pub fn dflash2_residual_add_dev(
    a: &DeviceBuf,
    b: &DeviceBuf,
    y: &mut DeviceBuf,
    n: usize,
    stream: &CudaStream,
) -> Result<(), CudaError> {
    #[cfg(phonon_has_cuda)]
    unsafe {
        check_rc(phonon_dflash2_residual_add_f32(
            a.as_ptr(),
            b.as_ptr(),
            y.as_mut_ptr(),
            n as i32,
            stream.raw(),
        ))
    }
    #[cfg(not(phonon_has_cuda))]
    {
        let _ = (a, b, y, n, stream);
        Err(CudaError(-1))
    }
}

#[allow(clippy::too_many_arguments)]
pub fn dflash2_selector_greedy_dev(
    h_proj: &DeviceBuf,
    cand_ids: &DeviceBuf,
    unary_logits: &DeviceBuf,
    pred_codebook_host: &MappedPinnedBuf,
    succ_codebook_host: &MappedPinnedBuf,
    selected_ids: &mut DeviceBuf,
    out_scores: Option<&mut DeviceBuf>,
    m_slots: usize,
    top_k: usize,
    rank: usize,
    anchor_id: i32,
    stream: &CudaStream,
) -> Result<(), CudaError> {
    #[cfg(phonon_has_cuda)]
    unsafe {
        let scores_ptr = out_scores
            .map(|b| b.as_mut_ptr())
            .unwrap_or(std::ptr::null_mut());
        check_rc(phonon_dflash2_selector_greedy(
            h_proj.as_ptr(),
            cand_ids.as_ptr(),
            unary_logits.as_ptr(),
            pred_codebook_host.dev_ptr_at(0),
            succ_codebook_host.dev_ptr_at(0),
            selected_ids.as_mut_ptr(),
            scores_ptr,
            m_slots as i32,
            top_k as i32,
            rank as i32,
            anchor_id,
            stream.raw(),
        ))
    }
    #[cfg(not(phonon_has_cuda))]
    {
        let _ = (
            h_proj,
            cand_ids,
            unary_logits,
            pred_codebook_host,
            succ_codebook_host,
            selected_ids,
            out_scores,
            m_slots,
            top_k,
            rank,
            anchor_id,
            stream,
        );
        Err(CudaError(-1))
    }
}

pub fn dflash2_topk_dev(
    logits: &DeviceBuf,
    out_ids: &mut DeviceBuf,
    out_vals: &mut DeviceBuf,
    m_slots: usize,
    vocab_size: usize,
    top_k: usize,
    stream: &CudaStream,
) -> Result<(), CudaError> {
    #[cfg(phonon_has_cuda)]
    unsafe {
        check_rc(phonon_dflash2_topk_f32(
            logits.as_ptr(),
            out_ids.as_mut_ptr(),
            out_vals.as_mut_ptr(),
            m_slots as i32,
            vocab_size as i32,
            top_k as i32,
            stream.raw(),
        ))
    }
    #[cfg(not(phonon_has_cuda))]
    {
        let _ = (
            logits, out_ids, out_vals, m_slots, vocab_size, top_k, stream,
        );
        Err(CudaError(-1))
    }
}

/// Pluggable linear projection interface for the 36 2D drafter projections.
///
/// Today uses BF16 GEMV/GEMM (Bf16LinearPlaceholder); once Format v2's
/// int8 per-row W8A16 kernel merges, a 10-line Int8PerRowLinear impl drops
/// straight in with zero changes to the drafter forward pass.
pub trait DFlash2Linear {
    #[allow(clippy::too_many_arguments)]
    fn linear(
        &self,
        x: &DeviceBuf,
        weight_name: &str,
        y: &mut DeviceBuf,
        rows: usize,
        out_dim: usize,
        in_dim: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError>;
}

/// BF16 linear projection placeholder backed by linear_bf16_w_dev_async.
pub struct Bf16LinearPlaceholder {
    weights: HashMap<String, DeviceBuf>,
}

impl Bf16LinearPlaceholder {
    pub fn new(weights: HashMap<String, DeviceBuf>) -> Self {
        Self { weights }
    }

    pub fn get(&self, name: &str) -> Option<&DeviceBuf> {
        self.weights.get(name)
    }
}

impl DFlash2Linear for Bf16LinearPlaceholder {
    fn linear(
        &self,
        x: &DeviceBuf,
        weight_name: &str,
        y: &mut DeviceBuf,
        rows: usize,
        out_dim: usize,
        in_dim: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let w = self.weights.get(weight_name).ok_or(CudaError(-2))?;
        linear_bf16_w_dev_async(x, w, y, rows, out_dim, in_dim, stream)
    }
}

/// Format v2 INT8_ROW linear projections backed by linear_int8_row_dev_async.
pub struct Int8PerRowLinear {
    /// Map from drafter tensor name (e.g. "fc.weight") -> (INT8_ROW blob, scales_byte_offset).
    weights: HashMap<String, (DeviceBuf, usize)>,
}

impl Int8PerRowLinear {
    pub fn new(weights: HashMap<String, (DeviceBuf, usize)>) -> Self {
        Self { weights }
    }

    pub fn vram_bytes(&self) -> usize {
        self.weights.values().map(|(b, _)| b.len_bytes()).sum()
    }
}

impl DFlash2Linear for Int8PerRowLinear {
    fn linear(
        &self,
        x: &DeviceBuf,
        weight_name: &str,
        y: &mut DeviceBuf,
        rows: usize,
        out_dim: usize,
        in_dim: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let (w, scales_off) = self.weights.get(weight_name).ok_or(CudaError(-2))?;
        crate::linear_int8_row_dev_async(x, w, *scales_off, y, rows, out_dim, in_dim, stream)
    }
}

/// 5-layer sliding-window (2048-token) BF16 draft KV ring buffer (10.0 MiB VRAM).
pub struct DraftKvRing {
    pub num_layers: usize,
    pub ring_cap: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub k_rings: Vec<DeviceBuf>,
    pub v_rings: Vec<DeviceBuf>,
}

impl DraftKvRing {
    pub fn alloc(
        num_layers: usize,
        ring_cap: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Result<Self, CudaError> {
        let per_layer_bytes = ring_cap * num_kv_heads * head_dim * 2;
        let mut k_rings = Vec::with_capacity(num_layers);
        let mut v_rings = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            k_rings.push(alloc_bytes(per_layer_bytes)?);
            v_rings.push(alloc_bytes(per_layer_bytes)?);
        }
        Ok(Self {
            num_layers,
            ring_cap,
            num_kv_heads,
            head_dim,
            k_rings,
            v_rings,
        })
    }

    pub fn vram_bytes(&self) -> usize {
        self.num_layers * self.ring_cap * self.num_kv_heads * self.head_dim * 4
    }
}

/// Reusable scratch workspace for one DFlash 2 parallel block forward pass.
pub struct DFlash2Workspace {
    pub max_ctx_len: usize,
    pub max_q_len: usize,
    pub ctx_proj: DeviceBuf,
    pub ctx_feat: DeviceBuf,
    pub hidden_a: DeviceBuf,
    pub hidden_b: DeviceBuf,
    pub normed: DeviceBuf,
    pub conv_dyn: DeviceBuf,
    pub conv_out: DeviceBuf,
    pub q_buf: DeviceBuf,
    pub q_normed: DeviceBuf,
    pub k_ctx: DeviceBuf,
    pub k_ctx_normed: DeviceBuf,
    pub v_ctx: DeviceBuf,
    pub k_noise: DeviceBuf,
    pub k_noise_normed: DeviceBuf,
    pub v_noise: DeviceBuf,
    pub attn_out: DeviceBuf,
    pub o_out: DeviceBuf,
    pub gate_out: DeviceBuf,
    pub up_out: DeviceBuf,
    pub mlp_mid: DeviceBuf,
    pub down_out: DeviceBuf,
}

impl DFlash2Workspace {
    #[allow(clippy::too_many_arguments)]
    pub fn alloc(
        max_ctx_len: usize,
        max_q_len: usize,
        hidden_size: usize,
        intermediate_size: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        conv_kernel_size: usize,
        conv_group_size: usize,
    ) -> Result<Self, CudaError> {
        let f32_b = 4usize;
        let q_dim = num_q_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;
        let conv_dyn_dim = 2 * conv_kernel_size * (hidden_size / conv_group_size);
        Ok(Self {
            max_ctx_len,
            max_q_len,
            ctx_proj: alloc_bytes(max_ctx_len * hidden_size * f32_b)?,
            ctx_feat: alloc_bytes(max_ctx_len * hidden_size * f32_b)?,
            hidden_a: alloc_bytes(max_q_len * hidden_size * f32_b)?,
            hidden_b: alloc_bytes(max_q_len * hidden_size * f32_b)?,
            normed: alloc_bytes(max_q_len * hidden_size * f32_b)?,
            conv_dyn: alloc_bytes(max_q_len * conv_dyn_dim * f32_b)?,
            conv_out: alloc_bytes(max_q_len * hidden_size * f32_b)?,
            q_buf: alloc_bytes(max_q_len * q_dim * f32_b)?,
            q_normed: alloc_bytes(max_q_len * q_dim * f32_b)?,
            k_ctx: alloc_bytes(max_ctx_len * kv_dim * f32_b)?,
            k_ctx_normed: alloc_bytes(max_ctx_len * kv_dim * f32_b)?,
            v_ctx: alloc_bytes(max_ctx_len * kv_dim * f32_b)?,
            k_noise: alloc_bytes(max_q_len * kv_dim * f32_b)?,
            k_noise_normed: alloc_bytes(max_q_len * kv_dim * f32_b)?,
            v_noise: alloc_bytes(max_q_len * kv_dim * f32_b)?,
            attn_out: alloc_bytes(max_q_len * q_dim * f32_b)?,
            o_out: alloc_bytes(max_q_len * hidden_size * f32_b)?,
            gate_out: alloc_bytes(max_q_len * intermediate_size * f32_b)?,
            up_out: alloc_bytes(max_q_len * intermediate_size * f32_b)?,
            mlp_mid: alloc_bytes(max_q_len * intermediate_size * f32_b)?,
            down_out: alloc_bytes(max_q_len * hidden_size * f32_b)?,
        })
    }
}

/// Hyperparameters for the DFlash 2 forward pass.
#[derive(Debug, Clone)]
pub struct DFlash2Params {
    pub num_layers: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f64,
    pub sliding_window: usize,
    pub conv_kernel_size: usize,
    pub conv_group_size: usize,
    pub num_tap_layers: usize,
}

impl DFlash2Params {
    pub fn qwen4_35b_a3b() -> Self {
        Self {
            num_layers: 5,
            hidden_size: 2048,
            intermediate_size: 6144,
            num_q_heads: 16,
            num_kv_heads: 2,
            head_dim: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000_000.0,
            sliding_window: 2048,
            conv_kernel_size: 2,
            conv_group_size: 16,
            num_tap_layers: 5,
        }
    }
}

/// Run the full 5-layer DFlash 2 parallel block forward pass on GPU.
#[allow(clippy::too_many_arguments)]
pub fn dflash2_forward_block_dev<L: DFlash2Linear>(
    params: &DFlash2Params,
    target_hidden: &DeviceBuf,
    noise_emb: &DeviceBuf,
    ctx_len: usize,
    q_len: usize,
    start_pos: usize,
    proj: &L,
    bf16_small: &HashMap<String, DeviceBuf>,
    kv_ring: &mut DraftKvRing,
    ws: &mut DFlash2Workspace,
    final_out: &mut DeviceBuf,
    stream: &CudaStream,
) -> Result<(), CudaError> {
    let h = params.hidden_size;
    let inter = params.intermediate_size;
    let q_dim = params.num_q_heads * params.head_dim;
    let kv_dim = params.num_kv_heads * params.head_dim;
    let conv_dyn_dim = 2 * params.conv_kernel_size * (h / params.conv_group_size);
    let eps = params.rms_norm_eps;
    let get_bf16 = |name: &str| bf16_small.get(name).ok_or(CudaError(-3));

    if ctx_len > 0 {
        proj.linear(
            target_hidden,
            "fc.weight",
            &mut ws.ctx_proj,
            ctx_len,
            h,
            params.num_tap_layers * h,
            stream,
        )?;
        dflash2_rmsnorm_dev(
            &ws.ctx_proj,
            get_bf16("hidden_norm.weight")?,
            &mut ws.ctx_feat,
            ctx_len,
            h,
            eps,
            stream,
        )?;
    }

    crate::copy_d2d_async(&mut ws.hidden_a, 0, noise_emb, 0, q_len * h * 4, stream)?;

    for li in 0..params.num_layers {
        let p = format!("layers.{li}");

        dflash2_rmsnorm_dev(
            &ws.hidden_a,
            get_bf16(&format!("{p}.input_layernorm.weight"))?,
            &mut ws.normed,
            q_len,
            h,
            eps,
            stream,
        )?;
        linear_bf16_w_dev_async(
            &ws.normed,
            get_bf16(&format!("{p}.attention_conv.kernel_projection.weight"))?,
            &mut ws.conv_dyn,
            q_len,
            conv_dyn_dim,
            h,
            stream,
        )?;
        dflash2_dynamic_conv_dev(
            &ws.normed,
            &ws.conv_dyn,
            get_bf16(&format!("{p}.attention_conv.base_kernel"))?,
            &mut ws.conv_out,
            q_len,
            h,
            params.conv_kernel_size,
            params.conv_group_size,
            0,
            stream,
        )?;

        proj.linear(
            &ws.conv_out,
            &format!("{p}.self_attn.q_proj.weight"),
            &mut ws.q_buf,
            q_len,
            q_dim,
            h,
            stream,
        )?;
        dflash2_rmsnorm_dev(
            &ws.q_buf,
            get_bf16(&format!("{p}.self_attn.q_norm.weight"))?,
            &mut ws.q_normed,
            q_len * params.num_q_heads,
            params.head_dim,
            eps,
            stream,
        )?;

        if ctx_len > 0 {
            proj.linear(
                &ws.ctx_feat,
                &format!("{p}.self_attn.k_proj.weight"),
                &mut ws.k_ctx,
                ctx_len,
                kv_dim,
                h,
                stream,
            )?;
            dflash2_rmsnorm_dev(
                &ws.k_ctx,
                get_bf16(&format!("{p}.self_attn.k_norm.weight"))?,
                &mut ws.k_ctx_normed,
                ctx_len * params.num_kv_heads,
                params.head_dim,
                eps,
                stream,
            )?;
            proj.linear(
                &ws.ctx_feat,
                &format!("{p}.self_attn.v_proj.weight"),
                &mut ws.v_ctx,
                ctx_len,
                kv_dim,
                h,
                stream,
            )?;
        }

        proj.linear(
            &ws.conv_out,
            &format!("{p}.self_attn.k_proj.weight"),
            &mut ws.k_noise,
            q_len,
            kv_dim,
            h,
            stream,
        )?;
        dflash2_rmsnorm_dev(
            &ws.k_noise,
            get_bf16(&format!("{p}.self_attn.k_norm.weight"))?,
            &mut ws.k_noise_normed,
            q_len * params.num_kv_heads,
            params.head_dim,
            eps,
            stream,
        )?;
        proj.linear(
            &ws.conv_out,
            &format!("{p}.self_attn.v_proj.weight"),
            &mut ws.v_noise,
            q_len,
            kv_dim,
            h,
            stream,
        )?;

        dflash2_rope_kv_ring_write_dev(
            &mut ws.q_normed,
            &ws.k_ctx_normed,
            &ws.v_ctx,
            &mut ws.k_noise_normed,
            &mut kv_ring.k_rings[li],
            &mut kv_ring.v_rings[li],
            ctx_len,
            q_len,
            params.num_q_heads,
            params.num_kv_heads,
            params.head_dim,
            start_pos,
            kv_ring.ring_cap,
            params.rope_theta,
            stream,
        )?;

        dflash2_sliding_gqa_attn_dev(
            &ws.q_normed,
            &kv_ring.k_rings[li],
            &kv_ring.v_rings[li],
            &ws.k_noise_normed,
            &ws.v_noise,
            &mut ws.attn_out,
            q_len,
            params.num_q_heads,
            params.num_kv_heads,
            params.head_dim,
            start_pos,
            kv_ring.ring_cap,
            params.sliding_window,
            stream,
        )?;

        proj.linear(
            &ws.attn_out,
            &format!("{p}.self_attn.o_proj.weight"),
            &mut ws.o_out,
            q_len,
            h,
            q_dim,
            stream,
        )?;
        dflash2_dynamic_conv_dev(
            &ws.o_out,
            &ws.conv_dyn,
            get_bf16(&format!("{p}.attention_conv.base_kernel"))?,
            &mut ws.conv_out,
            q_len,
            h,
            params.conv_kernel_size,
            params.conv_group_size,
            1,
            stream,
        )?;
        dflash2_residual_add_dev(
            &ws.hidden_a,
            &ws.conv_out,
            &mut ws.hidden_b,
            q_len * h,
            stream,
        )?;

        dflash2_rmsnorm_dev(
            &ws.hidden_b,
            get_bf16(&format!("{p}.post_attention_layernorm.weight"))?,
            &mut ws.normed,
            q_len,
            h,
            eps,
            stream,
        )?;
        linear_bf16_w_dev_async(
            &ws.normed,
            get_bf16(&format!("{p}.mlp_conv.kernel_projection.weight"))?,
            &mut ws.conv_dyn,
            q_len,
            conv_dyn_dim,
            h,
            stream,
        )?;
        dflash2_dynamic_conv_dev(
            &ws.normed,
            &ws.conv_dyn,
            get_bf16(&format!("{p}.mlp_conv.base_kernel"))?,
            &mut ws.conv_out,
            q_len,
            h,
            params.conv_kernel_size,
            params.conv_group_size,
            0,
            stream,
        )?;

        proj.linear(
            &ws.conv_out,
            &format!("{p}.mlp.gate_proj.weight"),
            &mut ws.gate_out,
            q_len,
            inter,
            h,
            stream,
        )?;
        proj.linear(
            &ws.conv_out,
            &format!("{p}.mlp.up_proj.weight"),
            &mut ws.up_out,
            q_len,
            inter,
            h,
            stream,
        )?;
        silu_mul_dev(
            &ws.gate_out,
            &ws.up_out,
            &mut ws.mlp_mid,
            q_len * inter,
            stream,
        )?;
        proj.linear(
            &ws.mlp_mid,
            &format!("{p}.mlp.down_proj.weight"),
            &mut ws.down_out,
            q_len,
            h,
            inter,
            stream,
        )?;
        dflash2_dynamic_conv_dev(
            &ws.down_out,
            &ws.conv_dyn,
            get_bf16(&format!("{p}.mlp_conv.base_kernel"))?,
            &mut ws.conv_out,
            q_len,
            h,
            params.conv_kernel_size,
            params.conv_group_size,
            1,
            stream,
        )?;
        dflash2_residual_add_dev(
            &ws.hidden_b,
            &ws.conv_out,
            &mut ws.hidden_a,
            q_len * h,
            stream,
        )?;
    }

    dflash2_rmsnorm_dev(
        &ws.hidden_a,
        get_bf16("norm.weight")?,
        final_out,
        q_len,
        h,
        eps,
        stream,
    )?;
    Ok(())
}

/// Ingest a chunk of target hidden states [ctx_len, 5*H] into the 5-layer draft KV ring
/// at positions [start_pos - ctx_len .. start_pos) without running the noise block.
#[allow(clippy::too_many_arguments)]
pub fn dflash2_ingest_ctx_dev<L: DFlash2Linear>(
    params: &DFlash2Params,
    target_hidden: &DeviceBuf,
    ctx_len: usize,
    start_pos: usize,
    proj: &L,
    bf16_small: &HashMap<String, DeviceBuf>,
    kv_ring: &mut DraftKvRing,
    ws: &mut DFlash2Workspace,
    stream: &CudaStream,
) -> Result<(), CudaError> {
    if ctx_len == 0 {
        return Ok(());
    }
    let h = params.hidden_size;
    let kv_dim = params.num_kv_heads * params.head_dim;
    let eps = params.rms_norm_eps;
    let get_bf16 = |name: &str| bf16_small.get(name).ok_or(CudaError(-3));

    proj.linear(
        target_hidden,
        "fc.weight",
        &mut ws.ctx_proj,
        ctx_len,
        h,
        params.num_tap_layers * h,
        stream,
    )?;
    dflash2_rmsnorm_dev(
        &ws.ctx_proj,
        get_bf16("hidden_norm.weight")?,
        &mut ws.ctx_feat,
        ctx_len,
        h,
        eps,
        stream,
    )?;

    for li in 0..params.num_layers {
        let p = format!("layers.{li}");
        proj.linear(
            &ws.ctx_feat,
            &format!("{p}.self_attn.k_proj.weight"),
            &mut ws.k_ctx,
            ctx_len,
            kv_dim,
            h,
            stream,
        )?;
        dflash2_rmsnorm_dev(
            &ws.k_ctx,
            get_bf16(&format!("{p}.self_attn.k_norm.weight"))?,
            &mut ws.k_ctx_normed,
            ctx_len * params.num_kv_heads,
            params.head_dim,
            eps,
            stream,
        )?;
        proj.linear(
            &ws.ctx_feat,
            &format!("{p}.self_attn.v_proj.weight"),
            &mut ws.v_ctx,
            ctx_len,
            kv_dim,
            h,
            stream,
        )?;
        dflash2_rope_kv_ring_write_dev(
            &mut ws.q_normed,
            &ws.k_ctx_normed,
            &ws.v_ctx,
            &mut ws.k_noise_normed,
            &mut kv_ring.k_rings[li],
            &mut kv_ring.v_rings[li],
            ctx_len,
            0,
            params.num_q_heads,
            params.num_kv_heads,
            params.head_dim,
            start_pos,
            kv_ring.ring_cap,
            params.rope_theta,
            stream,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn dflash2_sliding_gqa_attn_bounded_dev(
    q: &DeviceBuf,
    k_ring: &DeviceBuf,
    v_ring: &DeviceBuf,
    k_noise: &DeviceBuf,
    v_noise: &DeviceBuf,
    out: &mut DeviceBuf,
    q_len: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    start_pos: usize,
    ring_cap: usize,
    sliding_window: usize,
    min_valid_pos: usize,
    stream: &CudaStream,
) -> Result<(), CudaError> {
    #[cfg(phonon_has_cuda)]
    {
        check_rc(unsafe {
            phonon_dflash2_sliding_gqa_attn_bounded(
                q.as_ptr(),
                k_ring.as_ptr(),
                v_ring.as_ptr(),
                k_noise.as_ptr(),
                v_noise.as_ptr(),
                out.as_mut_ptr(),
                q_len as i32,
                num_q_heads as i32,
                num_kv_heads as i32,
                head_dim as i32,
                start_pos as i32,
                ring_cap as i32,
                sliding_window as i32,
                min_valid_pos as i32,
                stream.raw(),
            )
        })
    }
    #[cfg(not(phonon_has_cuda))]
    {
        let _ = (
            q,
            k_ring,
            v_ring,
            k_noise,
            v_noise,
            out,
            q_len,
            num_q_heads,
            num_kv_heads,
            head_dim,
            start_pos,
            ring_cap,
            sliding_window,
            min_valid_pos,
            stream,
        );
        Err(CudaError(-1))
    }
}

#[allow(clippy::too_many_arguments)]
pub fn dflash2_scatter_tap_dev(
    src: &DeviceBuf,
    dst: &mut DeviceBuf,
    src_tok_off: usize,
    t_len: usize,
    hidden_size: usize,
    tap_idx: usize,
    num_taps: usize,
    stream: &CudaStream,
) -> Result<(), CudaError> {
    #[cfg(phonon_has_cuda)]
    {
        check_rc(unsafe {
            phonon_dflash2_scatter_tap_f32(
                src.as_ptr(),
                dst.as_mut_ptr(),
                src_tok_off as i32,
                t_len as i32,
                hidden_size as i32,
                tap_idx as i32,
                num_taps as i32,
                stream.raw(),
            )
        })
    }
    #[cfg(not(phonon_has_cuda))]
    {
        let _ = (
            src,
            dst,
            src_tok_off,
            t_len,
            hidden_size,
            tap_idx,
            num_taps,
            stream,
        );
        Err(CudaError(-1))
    }
}

/// Bounded variant of dflash2_forward_block_dev that only attends to KV ring positions >= min_valid_pos.
#[allow(clippy::too_many_arguments)]
pub fn dflash2_forward_block_bounded_dev<L: DFlash2Linear>(
    params: &DFlash2Params,
    target_hidden: &DeviceBuf,
    noise_emb: &DeviceBuf,
    ctx_len: usize,
    q_len: usize,
    start_pos: usize,
    min_valid_pos: usize,
    proj: &L,
    bf16_small: &HashMap<String, DeviceBuf>,
    kv_ring: &mut DraftKvRing,
    ws: &mut DFlash2Workspace,
    final_out: &mut DeviceBuf,
    stream: &CudaStream,
) -> Result<(), CudaError> {
    let h = params.hidden_size;
    let inter = params.intermediate_size;
    let q_dim = params.num_q_heads * params.head_dim;
    let kv_dim = params.num_kv_heads * params.head_dim;
    let conv_dyn_dim = 2 * params.conv_kernel_size * (h / params.conv_group_size);
    let eps = params.rms_norm_eps;
    let get_bf16 = |name: &str| bf16_small.get(name).ok_or(CudaError(-3));

    if ctx_len > 0 {
        proj.linear(
            target_hidden,
            "fc.weight",
            &mut ws.ctx_proj,
            ctx_len,
            h,
            params.num_tap_layers * h,
            stream,
        )?;
        dflash2_rmsnorm_dev(
            &ws.ctx_proj,
            get_bf16("hidden_norm.weight")?,
            &mut ws.ctx_feat,
            ctx_len,
            h,
            eps,
            stream,
        )?;
    }

    crate::copy_d2d_async(&mut ws.hidden_a, 0, noise_emb, 0, q_len * h * 4, stream)?;

    for li in 0..params.num_layers {
        let p = format!("layers.{li}");
        dflash2_rmsnorm_dev(
            &ws.hidden_a,
            get_bf16(&format!("{p}.input_layernorm.weight"))?,
            &mut ws.normed,
            q_len,
            h,
            eps,
            stream,
        )?;
        linear_bf16_w_dev_async(
            &ws.normed,
            get_bf16(&format!("{p}.attention_conv.kernel_projection.weight"))?,
            &mut ws.conv_dyn,
            q_len,
            conv_dyn_dim,
            h,
            stream,
        )?;
        dflash2_dynamic_conv_dev(
            &ws.normed,
            &ws.conv_dyn,
            get_bf16(&format!("{p}.attention_conv.base_kernel"))?,
            &mut ws.conv_out,
            q_len,
            h,
            params.conv_kernel_size,
            params.conv_group_size,
            0,
            stream,
        )?;
        proj.linear(
            &ws.conv_out,
            &format!("{p}.self_attn.q_proj.weight"),
            &mut ws.q_buf,
            q_len,
            q_dim,
            h,
            stream,
        )?;
        dflash2_rmsnorm_dev(
            &ws.q_buf,
            get_bf16(&format!("{p}.self_attn.q_norm.weight"))?,
            &mut ws.q_normed,
            q_len * params.num_q_heads,
            params.head_dim,
            eps,
            stream,
        )?;
        if ctx_len > 0 {
            proj.linear(
                &ws.ctx_feat,
                &format!("{p}.self_attn.k_proj.weight"),
                &mut ws.k_ctx,
                ctx_len,
                kv_dim,
                h,
                stream,
            )?;
            dflash2_rmsnorm_dev(
                &ws.k_ctx,
                get_bf16(&format!("{p}.self_attn.k_norm.weight"))?,
                &mut ws.k_ctx_normed,
                ctx_len * params.num_kv_heads,
                params.head_dim,
                eps,
                stream,
            )?;
            proj.linear(
                &ws.ctx_feat,
                &format!("{p}.self_attn.v_proj.weight"),
                &mut ws.v_ctx,
                ctx_len,
                kv_dim,
                h,
                stream,
            )?;
        }
        proj.linear(
            &ws.conv_out,
            &format!("{p}.self_attn.k_proj.weight"),
            &mut ws.k_noise,
            q_len,
            kv_dim,
            h,
            stream,
        )?;
        dflash2_rmsnorm_dev(
            &ws.k_noise,
            get_bf16(&format!("{p}.self_attn.k_norm.weight"))?,
            &mut ws.k_noise_normed,
            q_len * params.num_kv_heads,
            params.head_dim,
            eps,
            stream,
        )?;
        proj.linear(
            &ws.conv_out,
            &format!("{p}.self_attn.v_proj.weight"),
            &mut ws.v_noise,
            q_len,
            kv_dim,
            h,
            stream,
        )?;
        dflash2_rope_kv_ring_write_dev(
            &mut ws.q_normed,
            &ws.k_ctx_normed,
            &ws.v_ctx,
            &mut ws.k_noise_normed,
            &mut kv_ring.k_rings[li],
            &mut kv_ring.v_rings[li],
            ctx_len,
            q_len,
            params.num_q_heads,
            params.num_kv_heads,
            params.head_dim,
            start_pos,
            kv_ring.ring_cap,
            params.rope_theta,
            stream,
        )?;
        dflash2_sliding_gqa_attn_bounded_dev(
            &ws.q_normed,
            &kv_ring.k_rings[li],
            &kv_ring.v_rings[li],
            &ws.k_noise_normed,
            &ws.v_noise,
            &mut ws.attn_out,
            q_len,
            params.num_q_heads,
            params.num_kv_heads,
            params.head_dim,
            start_pos,
            kv_ring.ring_cap,
            params.sliding_window,
            min_valid_pos,
            stream,
        )?;
        proj.linear(
            &ws.attn_out,
            &format!("{p}.self_attn.o_proj.weight"),
            &mut ws.o_out,
            q_len,
            h,
            q_dim,
            stream,
        )?;
        dflash2_dynamic_conv_dev(
            &ws.o_out,
            &ws.conv_dyn,
            get_bf16(&format!("{p}.attention_conv.base_kernel"))?,
            &mut ws.conv_out,
            q_len,
            h,
            params.conv_kernel_size,
            params.conv_group_size,
            1,
            stream,
        )?;
        dflash2_residual_add_dev(
            &ws.hidden_a,
            &ws.conv_out,
            &mut ws.hidden_b,
            q_len * h,
            stream,
        )?;
        dflash2_rmsnorm_dev(
            &ws.hidden_b,
            get_bf16(&format!("{p}.post_attention_layernorm.weight"))?,
            &mut ws.normed,
            q_len,
            h,
            eps,
            stream,
        )?;
        linear_bf16_w_dev_async(
            &ws.normed,
            get_bf16(&format!("{p}.mlp_conv.kernel_projection.weight"))?,
            &mut ws.conv_dyn,
            q_len,
            conv_dyn_dim,
            h,
            stream,
        )?;
        dflash2_dynamic_conv_dev(
            &ws.normed,
            &ws.conv_dyn,
            get_bf16(&format!("{p}.mlp_conv.base_kernel"))?,
            &mut ws.conv_out,
            q_len,
            h,
            params.conv_kernel_size,
            params.conv_group_size,
            0,
            stream,
        )?;
        proj.linear(
            &ws.conv_out,
            &format!("{p}.mlp.gate_proj.weight"),
            &mut ws.gate_out,
            q_len,
            inter,
            h,
            stream,
        )?;
        proj.linear(
            &ws.conv_out,
            &format!("{p}.mlp.up_proj.weight"),
            &mut ws.up_out,
            q_len,
            inter,
            h,
            stream,
        )?;
        silu_mul_dev(
            &ws.gate_out,
            &ws.up_out,
            &mut ws.mlp_mid,
            q_len * inter,
            stream,
        )?;
        proj.linear(
            &ws.mlp_mid,
            &format!("{p}.mlp.down_proj.weight"),
            &mut ws.down_out,
            q_len,
            h,
            inter,
            stream,
        )?;
        dflash2_dynamic_conv_dev(
            &ws.down_out,
            &ws.conv_dyn,
            get_bf16(&format!("{p}.mlp_conv.base_kernel"))?,
            &mut ws.conv_out,
            q_len,
            h,
            params.conv_kernel_size,
            params.conv_group_size,
            1,
            stream,
        )?;
        dflash2_residual_add_dev(
            &ws.hidden_b,
            &ws.conv_out,
            &mut ws.hidden_a,
            q_len * h,
            stream,
        )?;
    }

    dflash2_rmsnorm_dev(
        &ws.hidden_a,
        get_bf16("norm.weight")?,
        final_out,
        q_len,
        h,
        eps,
        stream,
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn dflash2_rope_kv_ring_write_devparams(
    q: &mut DeviceBuf,
    k_ctx: &DeviceBuf,
    v_ctx: &DeviceBuf,
    k_noise: &mut DeviceBuf,
    k_ring: &mut DeviceBuf,
    v_ring: &mut DeviceBuf,
    ctx_len: usize,
    q_len: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    params_dev: &MappedPinnedBuf,
    ring_cap: usize,
    rope_theta: f64,
    stream: &CudaStream,
) -> Result<(), CudaError> {
    #[cfg(phonon_has_cuda)]
    unsafe {
        check_rc(phonon_dflash2_rope_kv_ring_write_devparams(
            q.as_mut_ptr(),
            k_ctx.as_ptr(),
            v_ctx.as_ptr(),
            k_noise.as_mut_ptr(),
            k_ring.as_mut_ptr(),
            v_ring.as_mut_ptr(),
            ctx_len as i32,
            q_len as i32,
            num_q_heads as i32,
            num_kv_heads as i32,
            head_dim as i32,
            params_dev.dev_ptr_at(0),
            ring_cap as i32,
            rope_theta,
            stream.raw(),
        ))
    }
    #[cfg(not(phonon_has_cuda))]
    {
        let _ = (
            q,
            k_ctx,
            v_ctx,
            k_noise,
            k_ring,
            v_ring,
            ctx_len,
            q_len,
            num_q_heads,
            num_kv_heads,
            head_dim,
            params_dev,
            ring_cap,
            rope_theta,
            stream,
        );
        Err(CudaError(-1))
    }
}

#[allow(clippy::too_many_arguments)]
pub fn dflash2_sliding_gqa_attn_bounded_devparams(
    q: &DeviceBuf,
    k_ring: &DeviceBuf,
    v_ring: &DeviceBuf,
    k_noise: &DeviceBuf,
    v_noise: &DeviceBuf,
    out: &mut DeviceBuf,
    q_len: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    params_dev: &MappedPinnedBuf,
    ring_cap: usize,
    sliding_window: usize,
    stream: &CudaStream,
) -> Result<(), CudaError> {
    #[cfg(phonon_has_cuda)]
    unsafe {
        check_rc(phonon_dflash2_sliding_gqa_attn_bounded_devparams(
            q.as_ptr(),
            k_ring.as_ptr(),
            v_ring.as_ptr(),
            k_noise.as_ptr(),
            v_noise.as_ptr(),
            out.as_mut_ptr(),
            q_len as i32,
            num_q_heads as i32,
            num_kv_heads as i32,
            head_dim as i32,
            params_dev.dev_ptr_at(0),
            ring_cap as i32,
            sliding_window as i32,
            stream.raw(),
        ))
    }
    #[cfg(not(phonon_has_cuda))]
    {
        let _ = (
            q,
            k_ring,
            v_ring,
            k_noise,
            v_noise,
            out,
            q_len,
            num_q_heads,
            num_kv_heads,
            head_dim,
            params_dev,
            ring_cap,
            sliding_window,
            stream,
        );
        Err(CudaError(-1))
    }
}

#[allow(clippy::too_many_arguments)]
pub fn dflash2_selector_greedy_devparams(
    h_proj: &DeviceBuf,
    cand_ids: &DeviceBuf,
    unary_logits: &DeviceBuf,
    pred_codebook_host: &MappedPinnedBuf,
    succ_codebook_host: &MappedPinnedBuf,
    selected_ids: &mut DeviceBuf,
    out_scores: Option<&mut DeviceBuf>,
    m_slots: usize,
    top_k: usize,
    rank: usize,
    params_dev: &MappedPinnedBuf,
    stream: &CudaStream,
) -> Result<(), CudaError> {
    #[cfg(phonon_has_cuda)]
    unsafe {
        let scores_ptr = out_scores
            .map(|b| b.as_mut_ptr())
            .unwrap_or(std::ptr::null_mut());
        check_rc(phonon_dflash2_selector_greedy_devparams(
            h_proj.as_ptr(),
            cand_ids.as_ptr(),
            unary_logits.as_ptr(),
            pred_codebook_host.dev_ptr_at(0),
            succ_codebook_host.dev_ptr_at(0),
            selected_ids.as_mut_ptr(),
            scores_ptr,
            m_slots as i32,
            top_k as i32,
            rank as i32,
            params_dev.dev_ptr_at(0),
            stream.raw(),
        ))
    }
    #[cfg(not(phonon_has_cuda))]
    {
        let _ = (
            h_proj,
            cand_ids,
            unary_logits,
            pred_codebook_host,
            succ_codebook_host,
            selected_ids,
            out_scores,
            m_slots,
            top_k,
            rank,
            params_dev,
            stream,
        );
        Err(CudaError(-1))
    }
}

pub fn dflash2_forward_block_bounded_devparams<L: DFlash2Linear>(
    params: &DFlash2Params,
    target_hidden: &DeviceBuf,
    noise_emb: &DeviceBuf,
    ctx_len: usize,
    q_len: usize,
    params_dev: &MappedPinnedBuf,
    proj: &L,
    bf16_small: &HashMap<String, DeviceBuf>,
    kv_ring: &mut DraftKvRing,
    ws: &mut DFlash2Workspace,
    final_out: &mut DeviceBuf,
    stream: &CudaStream,
) -> Result<(), CudaError> {
    let h = params.hidden_size;
    let inter = params.intermediate_size;
    let q_dim = params.num_q_heads * params.head_dim;
    let kv_dim = params.num_kv_heads * params.head_dim;
    let conv_dyn_dim = 2 * params.conv_kernel_size * (h / params.conv_group_size);
    let eps = params.rms_norm_eps;
    let get_bf16 = |name: &str| bf16_small.get(name).ok_or(CudaError(-3));

    if ctx_len > 0 {
        proj.linear(
            target_hidden,
            "fc.weight",
            &mut ws.ctx_proj,
            ctx_len,
            h,
            params.num_tap_layers * h,
            stream,
        )?;
        dflash2_rmsnorm_dev(
            &ws.ctx_proj,
            get_bf16("hidden_norm.weight")?,
            &mut ws.ctx_feat,
            ctx_len,
            h,
            eps,
            stream,
        )?;
    }

    crate::copy_d2d_async(&mut ws.hidden_a, 0, noise_emb, 0, q_len * h * 4, stream)?;

    for li in 0..params.num_layers {
        let p = format!("layers.{li}");
        dflash2_rmsnorm_dev(
            &ws.hidden_a,
            get_bf16(&format!("{p}.input_layernorm.weight"))?,
            &mut ws.normed,
            q_len,
            h,
            eps,
            stream,
        )?;
        linear_bf16_w_dev_async(
            &ws.normed,
            get_bf16(&format!("{p}.attention_conv.kernel_projection.weight"))?,
            &mut ws.conv_dyn,
            q_len,
            conv_dyn_dim,
            h,
            stream,
        )?;
        dflash2_dynamic_conv_dev(
            &ws.normed,
            &ws.conv_dyn,
            get_bf16(&format!("{p}.attention_conv.base_kernel"))?,
            &mut ws.conv_out,
            q_len,
            h,
            params.conv_kernel_size,
            params.conv_group_size,
            0,
            stream,
        )?;
        proj.linear(
            &ws.conv_out,
            &format!("{p}.self_attn.q_proj.weight"),
            &mut ws.q_buf,
            q_len,
            q_dim,
            h,
            stream,
        )?;
        dflash2_rmsnorm_dev(
            &ws.q_buf,
            get_bf16(&format!("{p}.self_attn.q_norm.weight"))?,
            &mut ws.q_normed,
            q_len * params.num_q_heads,
            params.head_dim,
            eps,
            stream,
        )?;
        if ctx_len > 0 {
            proj.linear(
                &ws.ctx_feat,
                &format!("{p}.self_attn.k_proj.weight"),
                &mut ws.k_ctx,
                ctx_len,
                kv_dim,
                h,
                stream,
            )?;
            dflash2_rmsnorm_dev(
                &ws.k_ctx,
                get_bf16(&format!("{p}.self_attn.k_norm.weight"))?,
                &mut ws.k_ctx_normed,
                ctx_len * params.num_kv_heads,
                params.head_dim,
                eps,
                stream,
            )?;
            proj.linear(
                &ws.ctx_feat,
                &format!("{p}.self_attn.v_proj.weight"),
                &mut ws.v_ctx,
                ctx_len,
                kv_dim,
                h,
                stream,
            )?;
        }
        proj.linear(
            &ws.conv_out,
            &format!("{p}.self_attn.k_proj.weight"),
            &mut ws.k_noise,
            q_len,
            kv_dim,
            h,
            stream,
        )?;
        dflash2_rmsnorm_dev(
            &ws.k_noise,
            get_bf16(&format!("{p}.self_attn.k_norm.weight"))?,
            &mut ws.k_noise_normed,
            q_len * params.num_kv_heads,
            params.head_dim,
            eps,
            stream,
        )?;
        proj.linear(
            &ws.conv_out,
            &format!("{p}.self_attn.v_proj.weight"),
            &mut ws.v_noise,
            q_len,
            kv_dim,
            h,
            stream,
        )?;
        dflash2_rope_kv_ring_write_devparams(
            &mut ws.q_normed,
            &ws.k_ctx_normed,
            &ws.v_ctx,
            &mut ws.k_noise_normed,
            &mut kv_ring.k_rings[li],
            &mut kv_ring.v_rings[li],
            ctx_len,
            q_len,
            params.num_q_heads,
            params.num_kv_heads,
            params.head_dim,
            params_dev,
            kv_ring.ring_cap,
            params.rope_theta,
            stream,
        )?;
        dflash2_sliding_gqa_attn_bounded_devparams(
            &ws.q_normed,
            &kv_ring.k_rings[li],
            &kv_ring.v_rings[li],
            &ws.k_noise_normed,
            &ws.v_noise,
            &mut ws.attn_out,
            q_len,
            params.num_q_heads,
            params.num_kv_heads,
            params.head_dim,
            params_dev,
            kv_ring.ring_cap,
            params.sliding_window,
            stream,
        )?;
        proj.linear(
            &ws.attn_out,
            &format!("{p}.self_attn.o_proj.weight"),
            &mut ws.o_out,
            q_len,
            h,
            q_dim,
            stream,
        )?;
        dflash2_dynamic_conv_dev(
            &ws.o_out,
            &ws.conv_dyn,
            get_bf16(&format!("{p}.attention_conv.base_kernel"))?,
            &mut ws.conv_out,
            q_len,
            h,
            params.conv_kernel_size,
            params.conv_group_size,
            1,
            stream,
        )?;
        dflash2_residual_add_dev(
            &ws.hidden_a,
            &ws.conv_out,
            &mut ws.hidden_b,
            q_len * h,
            stream,
        )?;
        dflash2_rmsnorm_dev(
            &ws.hidden_b,
            get_bf16(&format!("{p}.post_attention_layernorm.weight"))?,
            &mut ws.normed,
            q_len,
            h,
            eps,
            stream,
        )?;
        linear_bf16_w_dev_async(
            &ws.normed,
            get_bf16(&format!("{p}.mlp_conv.kernel_projection.weight"))?,
            &mut ws.conv_dyn,
            q_len,
            conv_dyn_dim,
            h,
            stream,
        )?;
        dflash2_dynamic_conv_dev(
            &ws.normed,
            &ws.conv_dyn,
            get_bf16(&format!("{p}.mlp_conv.base_kernel"))?,
            &mut ws.conv_out,
            q_len,
            h,
            params.conv_kernel_size,
            params.conv_group_size,
            0,
            stream,
        )?;
        proj.linear(
            &ws.conv_out,
            &format!("{p}.mlp.gate_proj.weight"),
            &mut ws.gate_out,
            q_len,
            inter,
            h,
            stream,
        )?;
        proj.linear(
            &ws.conv_out,
            &format!("{p}.mlp.up_proj.weight"),
            &mut ws.up_out,
            q_len,
            inter,
            h,
            stream,
        )?;
        silu_mul_dev(
            &ws.gate_out,
            &ws.up_out,
            &mut ws.mlp_mid,
            q_len * inter,
            stream,
        )?;
        proj.linear(
            &ws.mlp_mid,
            &format!("{p}.mlp.down_proj.weight"),
            &mut ws.down_out,
            q_len,
            h,
            inter,
            stream,
        )?;
        dflash2_dynamic_conv_dev(
            &ws.down_out,
            &ws.conv_dyn,
            get_bf16(&format!("{p}.mlp_conv.base_kernel"))?,
            &mut ws.conv_out,
            q_len,
            h,
            params.conv_kernel_size,
            params.conv_group_size,
            1,
            stream,
        )?;
        dflash2_residual_add_dev(
            &ws.hidden_b,
            &ws.conv_out,
            &mut ws.hidden_a,
            q_len * h,
            stream,
        )?;
    }

    dflash2_rmsnorm_dev(
        &ws.hidden_a,
        get_bf16("norm.weight")?,
        final_out,
        q_len,
        h,
        eps,
        stream,
    )?;
    Ok(())
}
