//! phonon-kernels — hand-written CUDA kernels and device memory FFI for phonon.
//!
//! Build rules (AGENTS.md): hot-path kernels are hand-written CUDA compiled by
//! `build.rs` with nvcc for sm_120 / sm_120a; cuBLAS is a correctness reference only.
//! Machines without nvcc build host-only under `phonon_no_cuda`.
// CUDA FFI wrappers mirror the kernel signatures, which take many arguments.
#![allow(clippy::too_many_arguments)]

pub mod dflash2;

use std::ffi::c_void;

/// A `cudaError_t` code surfaced from a kernel launch or memory op (0 = success).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CudaError(pub i32);

impl std::fmt::Display for CudaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let name = match self.0 {
            0 => "cudaSuccess",
            1 => "cudaErrorInvalidValue",
            2 => "cudaErrorMemoryAllocation",
            -1 => "cudaUnavailable (built with phonon_no_cuda)",
            _ => "cudaError",
        };
        write!(f, "CUDA error {}: {name}", self.0)
    }
}

impl CudaError {
    /// Returns true when the CUDA error is cudaErrorMemoryAllocation (2).
    pub const fn is_oom(self) -> bool {
        self.0 == 2
    }
}

impl std::error::Error for CudaError {}

/// Returns true when compiled with nvcc / CUDA support (`phonon_has_cuda`).
pub const fn has_cuda() -> bool {
    cfg!(phonon_has_cuda)
}

/// Page-lock a host buffer in RAM via POSIX `mlock`.
pub fn page_lock(host: &[u8]) -> std::io::Result<()> {
    if host.is_empty() {
        return Ok(());
    }
    unsafe extern "C" {
        fn mlock(addr: *const c_void, len: usize) -> i32;
    }
    let rc = unsafe { mlock(host.as_ptr() as *const c_void, host.len()) };
    if rc == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

/// Unlock a previously page-locked host buffer via POSIX `munlock`.
pub fn page_unlock(host: &[u8]) -> std::io::Result<()> {
    if host.is_empty() {
        return Ok(());
    }
    unsafe extern "C" {
        fn munlock(addr: *const c_void, len: usize) -> i32;
    }
    let rc = unsafe { munlock(host.as_ptr() as *const c_void, host.len()) };
    if rc == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

/// RAII handle to a CUDA device buffer allocated via `cudaMalloc`.
#[derive(Debug)]
pub struct DeviceBuf {
    ptr: *mut c_void,
    len_bytes: usize,
}

unsafe impl Send for DeviceBuf {}
unsafe impl Sync for DeviceBuf {}

impl DeviceBuf {
    pub fn as_ptr(&self) -> *const c_void {
        self.ptr
    }

    pub fn as_mut_ptr(&mut self) -> *mut c_void {
        self.ptr
    }

    pub fn len_bytes(&self) -> usize {
        self.len_bytes
    }

    pub fn is_empty(&self) -> bool {
        self.len_bytes == 0
    }
}

/// RAII handle to page-locked host memory allocated via `cudaMallocHost`.
#[derive(Debug)]
pub struct PinnedBuf {
    ptr: *mut u8,
    len_bytes: usize,
    thp_registered: bool,
}

unsafe impl Send for PinnedBuf {}
unsafe impl Sync for PinnedBuf {}

impl PinnedBuf {
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }

    pub fn len_bytes(&self) -> usize {
        self.len_bytes
    }

    pub fn is_empty(&self) -> bool {
        self.len_bytes == 0
    }

    pub fn as_slice(&self) -> &[u8] {
        if self.len_bytes == 0 || self.ptr.is_null() {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.ptr, self.len_bytes) }
        }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        if self.len_bytes == 0 || self.ptr.is_null() {
            &mut []
        } else {
            unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len_bytes) }
        }
    }
}

/// Page-locked write-combined host buffer mapped into GPU address space (zero-copy).
/// Host writes sequentially; GPU kernels read directly over PCIe without touching the Copy Engine.
#[derive(Debug)]
pub struct MappedPinnedBuf {
    host_ptr: *mut u8,
    dev_ptr: *mut c_void,
    len_bytes: usize,
}

unsafe impl Send for MappedPinnedBuf {}
unsafe impl Sync for MappedPinnedBuf {}

impl MappedPinnedBuf {
    pub fn len_bytes(&self) -> usize {
        self.len_bytes
    }

    pub fn as_ptr(&self) -> *const u8 {
        self.host_ptr
    }

    pub fn is_empty(&self) -> bool {
        self.len_bytes == 0
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        if self.len_bytes == 0 || self.host_ptr.is_null() {
            &mut []
        } else {
            unsafe { std::slice::from_raw_parts_mut(self.host_ptr, self.len_bytes) }
        }
    }

    #[inline]
    pub fn dev_ptr_at(&self, byte_offset: usize) -> *const c_void {
        debug_assert!(byte_offset <= self.len_bytes);
        unsafe { (self.dev_ptr as *const u8).add(byte_offset) as *const c_void }
    }
}

/// RAII handle to a non-blocking `cudaStream_t`.
#[derive(Debug)]
pub struct CudaStream {
    raw: *mut c_void,
}

unsafe impl Send for CudaStream {}
unsafe impl Sync for CudaStream {}

impl CudaStream {
    pub fn raw(&self) -> *mut c_void {
        self.raw
    }
}

/// RAII handle to a `cudaEvent_t` (timing disabled).
#[derive(Debug)]
pub struct CudaEvent {
    raw: *mut c_void,
}

unsafe impl Send for CudaEvent {}
unsafe impl Sync for CudaEvent {}

impl CudaEvent {
    pub fn raw(&self) -> *mut c_void {
        self.raw
    }
}

/// Per-expert descriptor passed to nvfp4_grouped_gemm_dev (matches Nvfp4GroupDesc in nvfp4_moe.cu).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Nvfp4GroupDesc {
    pub w_codes: *const u8,
    pub w_scales: *const u8,
    pub x_offset: u32,
    pub m_e: u32,
    pub alpha: f32,
    pub _pad: u32,
}

unsafe impl Send for Nvfp4GroupDesc {}
unsafe impl Sync for Nvfp4GroupDesc {}

/// Per-expert fused gate+up descriptor (matches Nvfp4GateUpDesc in nvfp4_moe.cu).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Nvfp4GateUpDesc {
    pub gate_codes: *const u8,
    pub gate_scales: *const u8,
    pub up_codes: *const u8,
    pub up_scales: *const u8,
    pub x_offset: u32,
    pub m_e: u32,
    pub alpha_gate: f32,
    pub alpha_up: f32,
}

unsafe impl Send for Nvfp4GateUpDesc {}
unsafe impl Sync for Nvfp4GateUpDesc {}

/// Per-CTA tile work item passed to nvfp4_grouped_gemm_dev (matches Nvfp4TileWork in nvfp4_moe.cu).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Nvfp4TileWork {
    pub group_idx: u16,
    pub n_tile: u16,
    pub m_tile: u16,
    pub _pad: u16,
}

/// Per-expert NVFP4 scale metadata (matches Nvfp4ExpertMeta in nvfp4_moe.cu).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Nvfp4ExpertMeta {
    pub gate_in_scale: f32,
    pub gate_alpha: f32,
    pub up_in_scale: f32,
    pub up_alpha: f32,
    pub down_in_scale: f32,
    pub down_alpha: f32,
}

/// Byte offsets of an expert's tensors inside its slot (matches Nvfp4SlotOffsets in nvfp4_moe.cu).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Nvfp4SlotOffsets {
    pub gate_codes_off: u32,
    pub gate_scales_off: u32,
    pub up_codes_off: u32,
    pub up_scales_off: u32,
    pub down_codes_off: u32,
    pub down_scales_off: u32,
}

/// Batch of up to 32 (flat_index, vram_ptr) updates for vram_ptrs_dev (matches nvfp4_moe.cu).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct VramPtrPatchBatch {
    pub count: u32,
    pub _pad: u32,
    pub idx: [u32; 32],
    pub val: [u64; 32],
}

impl Default for VramPtrPatchBatch {
    fn default() -> Self {
        Self {
            count: 0,
            _pad: 0,
            idx: [0; 32],
            val: [0; 32],
        }
    }
}

/// Host-polled status written by moe_plan_tiered_hits_kernel (matches nvfp4_moe.cu, 576B = 9 cache lines).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct TieredPlanStatus {
    pub seq: u32,
    pub num_misses: u32,
    pub num_hit_pairs: u32,
    pub num_pairs: u32,
    pub routed_ids: [u32; 64],
    pub miss_eids: [u32; 64],
    pub _pad: [u32; 12],
}


#[cfg(phonon_has_cuda)]
mod cuda {
    use super::*;

    unsafe extern "C" {
        fn phonon_hello_inplace(buf: *mut f32, n: i32) -> i32;
        fn phonon_cuda_malloc(out: *mut *mut c_void, bytes: usize) -> i32;
        fn phonon_cuda_free(ptr: *mut c_void) -> i32;
        fn phonon_cuda_malloc_host(out: *mut *mut c_void, bytes: usize) -> i32;
        fn phonon_cuda_malloc_host_thp(out: *mut *mut c_void, bytes: usize) -> i32;
        fn phonon_cuda_free_host_thp(ptr: *mut c_void, bytes: usize) -> i32;
        fn phonon_cuda_register_host_thp(ptr: *mut c_void, bytes: usize) -> i32;
        fn phonon_cuda_malloc_host_wc(out: *mut *mut c_void, bytes: usize) -> i32;
        fn phonon_cuda_malloc_host_mapped(
            out_host: *mut *mut c_void,
            out_dev: *mut *mut c_void,
            bytes: usize,
        ) -> i32;
        fn phonon_cuda_malloc_host_mapped_cached(
            out_host: *mut *mut c_void,
            out_dev: *mut *mut c_void,
            bytes: usize,
        ) -> i32;
        fn phonon_cuda_free_host(ptr: *mut c_void) -> i32;
        fn phonon_cuda_host_get_device_pointer(
            dev_ptr: *mut *mut c_void,
            host_ptr: *mut c_void,
        ) -> i32;
        fn phonon_vram_ptrs_patch_dev(
            vram_ptrs_dev: *mut u64,
            batch: *const VramPtrPatchBatch,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_moe_plan_tiered_hits_dev(
            routed_ids: *const u32,
            vram_ptrs: *const u64,
            expert_meta: *const c_void,
            offs: *const Nvfp4SlotOffsets,
            seq_dev: *mut u32,
            status_mapped: *mut c_void,
            num_groups_out: *mut u32,
            num_pairs_out: *mut u32,
            gate_up_descs: *mut c_void,
            down_descs: *mut c_void,
            pair_tok_idx: *mut u32,
            pair_gate_in_scale: *mut f32,
            pair_up_in_scale: *mut f32,
            pair_down_in_scale: *mut f32,
            tok_pair_slots: *mut u32,
            num_tokens: i32,
            top_k: i32,
            num_experts: i32,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_moe_plan_tiered_misses_dev(
            routed_ids: *const u32,
            vram_ptrs: *const u64,
            expert_meta: *const c_void,
            offs: *const Nvfp4SlotOffsets,
            hit_pairs_offset: i32,
            num_groups_out: *mut u32,
            num_pairs_out: *mut u32,
            gate_up_descs: *mut c_void,
            down_descs: *mut c_void,
            pair_tok_idx: *mut u32,
            pair_gate_in_scale: *mut f32,
            pair_up_in_scale: *mut f32,
            pair_down_in_scale: *mut f32,
            tok_pair_slots: *mut u32,
            num_tokens: i32,
            top_k: i32,
            num_experts: i32,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_nvfp4_grouped_gemm_decode_direct_indirect_off_dev(
            act_codes: *const u8,
            act_scales: *const u8,
            groups: *const c_void,
            num_groups_dev: *const u32,
            out: *mut f32,
            out_elem_offset: usize,
            max_groups: i32,
            n: i32,
            k16: i32,
            out_cols: i32,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_moe_plan_decode_dev(
            routed_ids: *const u32,
            expert_ptrs: *const u64,
            expert_meta: *const c_void,
            offs: *const Nvfp4SlotOffsets,
            hit_counts: *mut u32,
            num_groups_out: *mut u32,
            num_pairs_out: *mut u32,
            gate_up_descs: *mut c_void,
            down_descs: *mut c_void,
            pair_tok_idx: *mut u32,
            pair_gate_in_scale: *mut f32,
            pair_up_in_scale: *mut f32,
            pair_down_in_scale: *mut f32,
            tok_pair_slots: *mut u32,
            num_tokens: i32,
            top_k: i32,
            num_experts: i32,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_nvfp4_quant_grouped_act_pair_indirect_dev(
            x_tok: *const f32,
            pair_tok_idx: *const u32,
            pair_gate_in_scale: *const f32,
            pair_up_in_scale: *const f32,
            num_pairs_dev: *const u32,
            gate_codes: *mut u8,
            gate_scales: *mut u8,
            up_codes: *mut u8,
            up_scales: *mut u8,
            max_pairs: i32,
            k16: i32,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_nvfp4_fused_gate_up_silu_quant_decode_indirect_dev(
            act_gate_codes: *const u8,
            act_gate_scales: *const u8,
            act_up_codes: *const u8,
            act_up_scales: *const u8,
            groups: *const c_void,
            num_groups_dev: *const u32,
            pair_down_scale: *const f32,
            mid_codes: *mut u8,
            mid_scales: *mut u8,
            max_groups: i32,
            inter: i32,
            k16_in: i32,
            out_cols_in: i32,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_nvfp4_grouped_gemm_decode_direct_indirect_dev(
            act_codes: *const u8,
            act_scales: *const u8,
            groups: *const c_void,
            num_groups_dev: *const u32,
            out: *mut f32,
            max_groups: i32,
            n: i32,
            k16: i32,
            out_cols: i32,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_moe_weighted_reduce_indirect_dev(
            down_out: *const f32,
            tok_pair_slots: *const u32,
            tok_weights: *const f32,
            cpu_y_miss: *const f32,
            mlp_out: *mut f32,
            num_tokens: i32,
            top_k: i32,
            hidden: i32,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_cuda_memcpy_h2d(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
        fn phonon_cuda_memcpy_d2h(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
        fn phonon_cuda_memcpy_h2d_async(
            dst: *mut c_void,
            src: *const c_void,
            bytes: usize,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_copy_mapped_to_dev(
            dst_dev: *mut c_void,
            src_mapped_dev: *const c_void,
            bytes: usize,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_cuda_memcpy_d2h_async(
            dst: *mut c_void,
            src: *const c_void,
            bytes: usize,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_cuda_memcpy_d2d_async(
            dst: *mut c_void,
            src: *const c_void,
            bytes: usize,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_cuda_memset_async(
            dst: *mut c_void,
            value: i32,
            bytes: usize,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_cuda_sync() -> i32;
        fn phonon_cuda_mem_get_info(free_bytes: *mut usize, total_bytes: *mut usize) -> i32;
        fn phonon_cuda_stream_begin_capture(stream: *mut c_void) -> i32;
        fn phonon_cuda_stream_end_capture(stream: *mut c_void, out_graph: *mut *mut c_void) -> i32;
        fn phonon_cuda_graph_instantiate(graph: *mut c_void, out_exec: *mut *mut c_void) -> i32;
        fn phonon_cuda_graph_launch(exec: *mut c_void, stream: *mut c_void) -> i32;
        fn phonon_cuda_graph_destroy(graph: *mut c_void) -> i32;
        fn phonon_cuda_graph_exec_destroy(exec: *mut c_void) -> i32;
        fn phonon_qsa_prep_and_kv_append_dev(
            q_gate: *const f32,
            k_raw: *const f32,
            v_raw: *const f32,
            q_norm_w: *const f32,
            k_norm_w: *const f32,
            q_out: *mut f32,
            gate_out: *mut f32,
            kv_k_codes: *mut u8,
            kv_k_scales: *mut u8,
            kv_v_codes: *mut u8,
            kv_v_scales: *mut u8,
            kv_k_bf16: *mut u16,
            kv_v_bf16: *mut u16,
            start_pos: i32,
            t: i32,
            nh: i32,
            nkv: i32,
            head_dim: i32,
            rotary_dim: i32,
            rope_theta: f64,
            eps: f32,
            is_bf16: i32,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_qsa_indexer_prep_and_append_dev(
            idx_qk_dev: *const f32,
            idx_q_norm_w_dev: *const f32,
            idx_k_norm_w_dev: *const f32,
            idx_q_bf16_dev: *mut c_void,
            idx_k_fp8_dev: *mut u8,
            idx_k_raw_tail_dev: *mut f32,
            start_pos: i32,
            t: i32,
            rotary_dim: i32,
            rope_theta: f64,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_qsa_gqa_sparse_prefill_dev(
            q_in: *const f32,
            gate_in: *const f32,
            kv_k_codes: *const u8,
            kv_k_scales: *const u8,
            kv_v_codes: *const u8,
            kv_v_scales: *const u8,
            kv_k_bf16: *const u16,
            kv_v_bf16: *const u16,
            idx_q_bf16_dev: *const c_void,
            idx_k_fp8_dev: *const u8,
            idx_scores_dev: *mut f32,
            idx_sel_blocks_dev: *mut i32,
            idx_sel_counts_dev: *mut i32,
            out: *mut f32,
            start_pos: i32,
            t: i32,
            nh: i32,
            nkv: i32,
            head_dim: i32,
            block_topk: i32,
            max_sel: i32,
            score_stride: i32,
            strip_cap: i32,
            is_bf16: i32,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_qsa_gqa_dev(
            q_in: *const f32,
            gate_in: *const f32,
            kv_k_codes: *const u8,
            kv_k_scales: *const u8,
            kv_v_codes: *const u8,
            kv_v_scales: *const u8,
            kv_k_bf16: *const u16,
            kv_v_bf16: *const u16,
            partial_acc: *mut f32,
            partial_m: *mut f32,
            partial_l: *mut f32,
            out: *mut f32,
            start_pos: i32,
            t: i32,
            nh: i32,
            nkv: i32,
            head_dim: i32,
            max_splits: i32,
            is_bf16: i32,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_qsa_prep_and_kv_append_pos_dev(
            q_gate: *const f32,
            k_raw: *const f32,
            v_raw: *const f32,
            q_norm_w: *const f32,
            k_norm_w: *const f32,
            q_out: *mut f32,
            gate_out: *mut f32,
            kv_k_codes: *mut u8,
            kv_k_scales: *mut u8,
            kv_v_codes: *mut u8,
            kv_v_scales: *mut u8,
            kv_k_bf16: *mut u16,
            kv_v_bf16: *mut u16,
            start_pos_dev: *const i32,
            t: i32,
            nh: i32,
            nkv: i32,
            head_dim: i32,
            rotary_dim: i32,
            rope_theta: f64,
            eps: f32,
            is_bf16: i32,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_qsa_gqa_pos_dev(
            q_in: *const f32,
            gate_in: *const f32,
            kv_k_codes: *const u8,
            kv_k_scales: *const u8,
            kv_v_codes: *const u8,
            kv_v_scales: *const u8,
            kv_k_bf16: *const u16,
            kv_v_bf16: *const u16,
            partial_acc: *mut f32,
            partial_m: *mut f32,
            partial_l: *mut f32,
            out: *mut f32,
            start_pos_dev: *const i32,
            t: i32,
            nh: i32,
            nkv: i32,
            head_dim: i32,
            fixed_splits: i32,
            is_bf16: i32,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_gdn_conv1d_silu_dev(
            qkv_in: *const f32,
            conv_state: *mut f32,
            conv_w: *const f32,
            qkv_act: *mut f32,
            t: i32,
            qkv_dim: i32,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_gdn_recurrence_gated_norm_dev(
            qkv_act: *const f32,
            a_in: *const f32,
            b_in: *const f32,
            z_in: *const f32,
            a_log: *const f32,
            dt_bias: *const f32,
            norm_w: *const f32,
            ssm_state: *mut f32,
            out: *mut f32,
            t: i32,
            num_k_heads: i32,
            num_v_heads: i32,
            head_k_dim: i32,
            head_v_dim: i32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_gdn_recurrence_gated_norm_exact_dev(
            qkv_act: *const f32,
            a_in: *const f32,
            b_in: *const f32,
            z_in: *const f32,
            a_log: *const f32,
            dt_bias: *const f32,
            norm_w: *const f32,
            ssm_state: *mut f32,
            out: *mut f32,
            t: i32,
            num_k_heads: i32,
            num_v_heads: i32,
            head_k_dim: i32,
            head_v_dim: i32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_gdn_conv1d_silu_ro_dev(
            qkv_in: *const f32,
            conv_state: *const f32,
            conv_w: *const f32,
            qkv_act: *mut f32,
            t: i32,
            qkv_dim: i32,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_gdn_recurrence_gated_norm_verify_ro_dev(
            qkv_act: *const f32,
            a_in: *const f32,
            b_in: *const f32,
            z_in: *const f32,
            a_log: *const f32,
            dt_bias: *const f32,
            norm_w: *const f32,
            ssm_state: *const f32,
            out: *mut f32,
            t: i32,
            num_k_heads: i32,
            num_v_heads: i32,
            head_k_dim: i32,
            head_v_dim: i32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_gdn_recurrence_commit_dev(
            qkv_act: *const f32,
            a_in: *const f32,
            b_in: *const f32,
            a_log: *const f32,
            dt_bias: *const f32,
            ssm_state: *mut f32,
            t: i32,
            num_k_heads: i32,
            num_v_heads: i32,
            head_k_dim: i32,
            head_v_dim: i32,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_cuda_stream_create(out: *mut *mut c_void) -> i32;
        fn phonon_cuda_stream_destroy(stream: *mut c_void) -> i32;
        fn phonon_cuda_stream_sync(stream: *mut c_void) -> i32;
        fn phonon_cuda_stream_wait_event(stream: *mut c_void, event: *mut c_void) -> i32;
        fn phonon_cuda_event_create(out: *mut *mut c_void) -> i32;
        fn phonon_cuda_event_destroy(event: *mut c_void) -> i32;
        fn phonon_cuda_event_record(event: *mut c_void, stream: *mut c_void) -> i32;
        fn phonon_cuda_event_query(event: *mut c_void) -> i32;
        fn phonon_gemm_f32_host(
            a: *const f32,
            b: *const f32,
            c: *mut f32,
            m: i32,
            n: i32,
            k: i32,
        ) -> i32;
        fn phonon_linear_bf16_w_dev(
            a_dev: *const f32,
            b_bf16_dev: *const c_void,
            c_dev: *mut f32,
            m: i32,
            n: i32,
            k: i32,
        ) -> i32;
        fn phonon_linear_bf16_w_dev_async(
            a_dev: *const f32,
            b_bf16_dev: *const c_void,
            c_dev: *mut f32,
            m: i32,
            n: i32,
            k: i32,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_gemma_rmsnorm_host(
            x: *const f32,
            w: *const f32,
            out: *mut f32,
            rows: i32,
            dim: i32,
            eps: f32,
        ) -> i32;
        fn phonon_silu_mul_host(gate: *const f32, up: *const f32, out: *mut f32, n: i32) -> i32;
        fn phonon_w4a4_expert_host(
            act_codes: *const u8,
            act_scales: *const u8,
            w_codes: *const u8,
            w_codes_len: usize,
            w_scales_tiled: *const u8,
            w_scales_len: usize,
            out: *mut f32,
            n: i32,
            k16: i32,
            alpha: f32,
        ) -> i32;
        fn phonon_nvfp4_mma_tile_test_host(
            w_codes: *const u8,
            w_scales: *const u8,
            x_codes: *const u8,
            x_scales: *const u8,
            out: *mut f32,
            alpha: f32,
        ) -> i32;
        fn phonon_nvfp4_grouped_gemm_dev(
            act_codes_dev: *const u8,
            act_scales_dev: *const u8,
            groups_dev: *const c_void,
            tiles_dev: *const c_void,
            num_tiles: i32,
            out_dev: *mut f32,
            n: i32,
            k16: i32,
            out_cols: i32,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_nvfp4_fused_gate_up_silu_quant_decode_dev(
            act_gate_codes_dev: *const u8,
            act_gate_scales_dev: *const u8,
            act_up_codes_dev: *const u8,
            act_up_scales_dev: *const u8,
            groups_dev: *const c_void,
            tiles_dev: *const c_void,
            num_tiles: i32,
            pair_down_scale_dev: *const f32,
            mid_codes_dev: *mut u8,
            mid_scales_dev: *mut u8,
            inter: i32,
            k16_in: i32,
            out_cols_in: i32,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_nvfp4_grouped_gemm_decode_direct_dev(
            act_codes_dev: *const u8,
            act_scales_dev: *const u8,
            groups_dev: *const c_void,
            tiles_dev: *const c_void,
            num_tiles: i32,
            out_dev: *mut f32,
            n: i32,
            k16: i32,
            out_cols: i32,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_nvfp4_fused_gate_up_silu_quant_prefill_64x64_dev(
            act_codes_dev: *const u8,
            act_scales_dev: *const u8,
            groups_dev: *const c_void,
            tiles_dev: *const c_void,
            num_tiles: i32,
            pair_down_scale_dev: *const f32,
            mid_codes_dev: *mut u8,
            mid_scales_dev: *mut u8,
            inter: i32,
            k16_in: i32,
            out_cols_in: i32,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_nvfp4_grouped_gemm_prefill_128x64_dev(
            act_codes_dev: *const u8,
            act_scales_dev: *const u8,
            groups_dev: *const c_void,
            tiles_dev: *const c_void,
            num_tiles: i32,
            out_dev: *mut f32,
            n: i32,
            k16: i32,
            out_cols: i32,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_nvfp4_fused_gate_up_silu_quant_prefill_dev(
            act_codes_dev: *const u8,
            act_scales_dev: *const u8,
            groups_dev: *const c_void,
            tiles_dev: *const c_void,
            num_tiles: i32,
            pair_down_scale_dev: *const f32,
            mid_codes_dev: *mut u8,
            mid_scales_dev: *mut u8,
            inter: i32,
            k16_in: i32,
            out_cols_in: i32,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_grouped_gemma_rmsnorm_bf16w_dev(
            hyper_in_dev: *const f32,
            hc_norm_bf16_dev: *const c_void,
            normed_dev: *mut f32,
            t: i32,
            hc_count: i32,
            hidden: i32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_f32_to_bf16_slice_dev(
            src_f32: *const f32,
            dst_bf16: *mut c_void,
            dst_elem_offset: usize,
            count: usize,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_bf16_to_f32_slice_dev(
            src_bf16: *const c_void,
            src_elem_offset: usize,
            dst_f32: *mut f32,
            count: usize,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_moe_init_from_shared_dev(
            shared_down_dev: *const f32,
            shared_gate_dev: *const f32,
            dst_moe_out_dev: *mut f32,
            tok_offset: usize,
            num_tokens: i32,
            hidden: i32,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_moe_csr_add_pairs_dev(
            down_out_dev: *const f32,
            active_toks_dev: *const u32,
            tok_offsets_dev: *const u32,
            tok_pairs_dev: *const u32,
            tok_weights_dev: *const f32,
            moe_out_dev: *mut f32,
            num_active_toks: i32,
            hidden: i32,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_moe_fixed_to_f32_slice_dev(
            src_fixed_dev: *const f32,
            src_elem_offset: usize,
            dst_f32_dev: *mut f32,
            count: usize,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_moe_scatter_add_pairs_dev(
            down_out_dev: *const f32,
            pair_tok_idx_dev: *const u32,
            pair_weights_dev: *const f32,
            moe_out_dev: *mut f32,
            num_pairs: i32,
            hidden: i32,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_nvfp4_grouped_gemm_prefill_bm32_dev(
            act_codes_dev: *const u8,
            act_scales_dev: *const u8,
            groups_dev: *const c_void,
            tiles_dev: *const c_void,
            num_tiles: i32,
            out_dev: *mut f32,
            n: i32,
            k16: i32,
            out_cols: i32,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_nvfp4_quant_grouped_act_dev(
            x_tok_dev: *const f32,
            pair_tok_idx_dev: *const u32,
            pair_input_scale_dev: *const f32,
            act_codes_dev: *mut u8,
            act_scales_dev: *mut u8,
            num_pairs: i32,
            k16: i32,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_nvfp4_silu_mul_quant_dev(
            gate_dev: *const f32,
            up_dev: *const f32,
            pair_input_scale_dev: *const f32,
            mid_codes_dev: *mut u8,
            mid_scales_dev: *mut u8,
            num_pairs: i32,
            k16: i32,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_nvfp4_silu_mul_quant_range_dev(
            gate_dev: *const f32,
            up_dev: *const f32,
            pair_input_scale_dev: *const f32,
            mid_codes_dev: *mut u8,
            mid_scales_dev: *mut u8,
            pair_offset: i32,
            num_pairs: i32,
            k16: i32,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_hc_mix_bf16_dev(
            hyper_in_dev: *const f32,
            hc_norm_bf16_dev: *const c_void,
            mix_down_bf16_dev: *const c_void,
            mix_up_bf16_dev: *const c_void,
            normed_dev: *mut f32,
            gate_down_dev: *mut f32,
            gate_up_dev: *mut f32,
            mixed_out_dev: *mut f32,
            t: i32,
            hc_count: i32,
            hidden: i32,
            lowrank: i32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_hc_combine_bf16_dev(
            hyper_in_dev: *const f32,
            normed_dev: *const f32,
            block_out_dev: *const f32,
            block_inject_bf16_dev: *const c_void,
            inj_dev: *mut f32,
            out_dev: *mut f32,
            t: i32,
            hc_count: i32,
            hidden: i32,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_shared_add_hc_combine_bf16_dev(
            hyper_in_dev: *const f32,
            normed_dev: *const f32,
            block_out_dev: *mut f32,
            shared_down_dev: *const f32,
            shared_gate_dev: *const f32,
            block_inject_bf16_dev: *const c_void,
            inj_dev: *mut f32,
            out_dev: *mut f32,
            t: i32,
            hc_count: i32,
            hidden: i32,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_moe_weighted_reduce_dev(
            down_out_dev: *const f32,
            tok_pair_slots_dev: *const u32,
            tok_weights_dev: *const f32,
            mlp_out_dev: *mut f32,
            num_tokens: i32,
            top_k: i32,
            hidden: i32,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_silu_mul_dev(
            gate_dev: *const f32,
            up_dev: *const f32,
            out_dev: *mut f32,
            n: i32,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_embed_repeat_hc_dev(
            emb_dev: *const f32,
            hidden_dev: *mut f32,
            t: i32,
            hc_count: i32,
            hidden: i32,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_shared_expert_add_dev(
            mlp_out_dev: *mut f32,
            shared_down_dev: *const f32,
            shared_gate_dev: *const f32,
            t: i32,
            hidden: i32,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_shared_expert_gate_up_silu_sgate_dev(
            x_dev: *const f32,
            gate_w_bf16_dev: *const c_void,
            up_w_bf16_dev: *const c_void,
            sgate_w_bf16_dev: *const c_void,
            mid_out_dev: *mut f32,
            sgate_out_dev: *mut f32,
            t: i32,
            inter: i32,
            hidden: i32,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_router_topk_softmax_dev(
            logits_dev: *const f32,
            out_ids_dev: *mut u32,
            out_weights_dev: *mut f32,
            t: i32,
            num_experts: i32,
            top_k: i32,
            norm_topk_prob: i32,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_argmax_top5_dev(
            logits_dev: *const f32,
            scratch_dev: *mut c_void,
            out_ids_dev: *mut u32,
            out_lps_dev: *mut f32,
            vocab_size: i32,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_hc_mix_bf16_offset_dev(
            hyper_in_dev: *const f32,
            hyper_in_elem_offset: usize,
            hc_norm_bf16_dev: *const c_void,
            mix_down_bf16_dev: *const c_void,
            mix_up_bf16_dev: *const c_void,
            normed_dev: *mut f32,
            gate_down_dev: *mut f32,
            gate_up_dev: *mut f32,
            mixed_out_dev: *mut f32,
            t: i32,
            hc_count: i32,
            hidden: i32,
            lowrank: i32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_ple_gate_dev(
            key_dev: *const f32,
            value_dev: *const f32,
            hidden_dev: *const f32,
            norm_key_w_dev: *const f32,
            norm_query_w_dev: *const f32,
            norm_conv_w_dev: *const f32,
            gated_dev: *mut f32,
            conv_in_dev: *mut f32,
            t: i32,
            hc_count: i32,
            hidden_size: i32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_ple_dilated_conv_dev(
            conv_state_dev: *mut f32,
            conv_input_dev: *const f32,
            conv_weight_dev: *const f32,
            gated_dev: *const f32,
            outer_residual_dev: *const f32,
            out_dev: *mut f32,
            t: i32,
            ch: i32,
            klen: i32,
            dil: i32,
            slen: i32,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_hc_add_broadcast_dev(
            h_dev: *mut f32,
            emb_dev: *const f32,
            t: i32,
            hc_count: i32,
            hidden: i32,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_gemma_rmsnorm_dev(
            x_dev: *const f32,
            w_dev: *const f32,
            out_dev: *mut f32,
            rows: i32,
            dim: i32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_linear_int8_row_dev_async(
            a_dev: *const f32,
            weight_blob_dev: *const c_void,
            scales_byte_offset: usize,
            c_dev: *mut f32,
            m: i32,
            n: i32,
            k: i32,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_linear_int8_row_fused4_dev_async(
            a_dev: *const f32,
            w0_blob_dev: *const c_void,
            w0_scales_off: usize,
            c0_dev: *mut f32,
            n0: i32,
            w1_blob_dev: *const c_void,
            w1_scales_off: usize,
            c1_dev: *mut f32,
            n1: i32,
            w2_blob_dev: *const c_void,
            w2_scales_off: usize,
            c2_dev: *mut f32,
            n2: i32,
            w3_blob_dev: *const c_void,
            w3_scales_off: usize,
            c3_dev: *mut f32,
            n3: i32,
            m: i32,
            k: i32,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_lm_head_int8_row_argmax_top5_dev(
            a_dev: *const f32,
            weight_blob_dev: *const c_void,
            scales_byte_offset: usize,
            scratch_dev: *mut c_void,
            out_ids_dev: *mut u32,
            out_lps_dev: *mut f32,
            m: i32,
            vocab_size: i32,
            k: i32,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_linear_fp8_row_dev_async(
            a_dev: *const f32,
            weight_blob_dev: *const c_void,
            scales_byte_offset: usize,
            c_dev: *mut f32,
            m: i32,
            n: i32,
            k: i32,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_hc_mix_fp8_row_dev(
            hyper_in_dev: *const f32,
            hc_norm_bf16_dev: *const c_void,
            mix_down_blob_dev: *const c_void,
            mix_down_scales_off: usize,
            mix_up_blob_dev: *const c_void,
            mix_up_scales_off: usize,
            normed_dev: *mut f32,
            gate_down_dev: *mut f32,
            gate_up_dev: *mut f32,
            mixed_out_dev: *mut f32,
            t: i32,
            hc_count: i32,
            hidden: i32,
            lowrank: i32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_hc_mix_fp8_row_offset_dev(
            hyper_in_dev: *const f32,
            hyper_in_elem_offset: usize,
            hc_norm_bf16_dev: *const c_void,
            mix_down_blob_dev: *const c_void,
            mix_down_scales_off: usize,
            mix_up_blob_dev: *const c_void,
            mix_up_scales_off: usize,
            normed_dev: *mut f32,
            gate_down_dev: *mut f32,
            gate_up_dev: *mut f32,
            mixed_out_dev: *mut f32,
            t: i32,
            hc_count: i32,
            hidden: i32,
            lowrank: i32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_hc_combine_fp8_row_dev(
            hyper_in_dev: *const f32,
            normed_dev: *const f32,
            block_out_dev: *const f32,
            block_inject_blob_dev: *const c_void,
            block_inject_scales_off: usize,
            out_dev: *mut f32,
            t: i32,
            hc_count: i32,
            hidden: i32,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_shared_add_hc_combine_fp8_row_dev(
            hyper_in_dev: *const f32,
            normed_dev: *const f32,
            block_out_dev: *const f32,
            shared_down_dev: *const f32,
            shared_gate_dev: *const f32,
            block_inject_blob_dev: *const c_void,
            block_inject_scales_off: usize,
            out_dev: *mut f32,
            t: i32,
            hc_count: i32,
            hidden: i32,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_hc_combine_and_mix_fp8_row_offset_dev(
            hyper_io_dev: *mut f32,
            hyper_elem_offset: usize,
            normed_io_dev: *mut f32,
            block_out_dev: *const f32,
            attn_inject_blob_dev: *const c_void,
            attn_inject_scales_off: usize,
            next_hc_norm_bf16_dev: *const c_void,
            mix_down_blob_dev: *const c_void,
            mix_down_scales_off: usize,
            mix_up_blob_dev: *const c_void,
            mix_up_scales_off: usize,
            gate_down_dev: *mut f32,
            gate_up_dev: *mut f32,
            mixed_out_dev: *mut f32,
            mlp_inject_blob_dev: *const c_void,
            mlp_inject_scales_off: usize,
            mlp_inj_out_dev: *mut f32,
            mlp_inj_tok_offset: usize,
            t: i32,
            hc_count: i32,
            hidden: i32,
            lowrank: i32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_hc_combine_fp8_row_offset_inplace_dev(
            hyper_io_dev: *mut f32,
            hyper_elem_offset: usize,
            normed_dev: *const f32,
            block_out_dev: *const f32,
            inject_blob_dev: *const c_void,
            inject_scales_off: usize,
            t: i32,
            hc_count: i32,
            hidden: i32,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_hc_compute_inj_fp8_row_dev(
            normed_dev: *const f32,
            inject_blob_dev: *const c_void,
            inject_scales_off: usize,
            s_inj_out_dev: *mut f32,
            out_tok_offset: usize,
            t: i32,
            hc_count: i32,
            hidden: i32,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_hc_combine_precomp_inj_fixed_inplace_dev(
            hyper_io_dev: *mut f32,
            moe_fixed_dev: *const f32,
            s_inj_dev: *const f32,
            t: i32,
            hc_count: i32,
            hidden: i32,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_shared_expert_gate_up_silu_sgate_int8_row_dev(
            x_dev: *const f32,
            gate_blob_dev: *const c_void,
            gate_scales_off: usize,
            up_blob_dev: *const c_void,
            up_scales_off: usize,
            sgate_blob_dev: *const c_void,
            sgate_scales_off: usize,
            mid_out_dev: *mut f32,
            sgate_out_dev: *mut f32,
            t: i32,
            inter: i32,
            hidden: i32,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_argmax_top5_row_dev(
            logits_dev: *const f32,
            logits_row_offset: usize,
            scratch_dev: *mut c_void,
            out_ids_dev: *mut u32,
            out_offset: usize,
            out_lps_dev: *mut f32,
            vocab_size: i32,
            stream: *mut c_void,
        ) -> i32;
        fn phonon_ple_dilated_conv_step_dev(
            state_in_dev: *const f32,
            state_out_dev: *mut f32,
            conv_input_dev: *const f32,
            conv_weight_dev: *const f32,
            gated_dev: *const f32,
            outer_residual_dev: *const f32,
            out_dev: *mut f32,
            tok: i32,
            ch: i32,
            klen: i32,
            dil: i32,
            slen: i32,
            stream: *mut c_void,
        ) -> i32;
    }

    fn check(code: i32) -> Result<(), CudaError> {
        if code == 0 {
            Ok(())
        } else {
            Err(CudaError(code))
        }
    }

    impl Drop for DeviceBuf {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                unsafe {
                    let _ = phonon_cuda_free(self.ptr);
                }
                self.ptr = std::ptr::null_mut();
            }
        }
    }

    impl Drop for PinnedBuf {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                unsafe {
                    if self.thp_registered {
                        let _ = phonon_cuda_free_host_thp(self.ptr as *mut c_void, self.len_bytes);
                    } else {
                        let _ = phonon_cuda_free_host(self.ptr as *mut c_void);
                    }
                }
                self.ptr = std::ptr::null_mut();
            }
        }
    }

    impl Drop for MappedPinnedBuf {
        fn drop(&mut self) {
            if !self.host_ptr.is_null() {
                unsafe {
                    let _ = phonon_cuda_free_host(self.host_ptr as *mut c_void);
                }
                self.host_ptr = std::ptr::null_mut();
                self.dev_ptr = std::ptr::null_mut();
            }
        }
    }

    impl Drop for CudaStream {
        fn drop(&mut self) {
            if !self.raw.is_null() {
                unsafe {
                    let _ = phonon_cuda_stream_destroy(self.raw);
                }
                self.raw = std::ptr::null_mut();
            }
        }
    }

    impl Drop for CudaEvent {
        fn drop(&mut self) {
            if !self.raw.is_null() {
                unsafe {
                    let _ = phonon_cuda_event_destroy(self.raw);
                }
                self.raw = std::ptr::null_mut();
            }
        }
    }

    pub fn alloc_bytes(bytes: usize) -> Result<DeviceBuf, CudaError> {
        let mut ptr: *mut c_void = std::ptr::null_mut();
        check(unsafe { phonon_cuda_malloc(&mut ptr, bytes) })?;
        Ok(DeviceBuf {
            ptr,
            len_bytes: bytes,
        })
    }

    pub fn pinned_host_device_ptr(buf: &PinnedBuf) -> Result<*const u8, CudaError> {
        if buf.len_bytes == 0 || buf.ptr.is_null() {
            return Ok(std::ptr::null());
        }
        let mut dev_ptr: *mut c_void = std::ptr::null_mut();
        check(unsafe {
            phonon_cuda_host_get_device_pointer(&mut dev_ptr, buf.ptr as *mut c_void)
        })?;
        Ok(dev_ptr as *const u8)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn vram_ptrs_patch_dev(
        vram_ptrs_dev: &DeviceBuf,
        batch: &VramPtrPatchBatch,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_vram_ptrs_patch_dev(
                vram_ptrs_dev.as_ptr() as *mut u64,
                batch as *const VramPtrPatchBatch,
                stream.raw,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_plan_tiered_hits_dev(
        routed_ids_dev: &DeviceBuf,
        vram_ptrs_dev: &DeviceBuf,
        vram_ptrs_byte_off: usize,
        expert_meta_dev: &DeviceBuf,
        expert_meta_byte_off: usize,
        offs: &Nvfp4SlotOffsets,
        seq_dev: &mut DeviceBuf,
        seq_byte_off: usize,
        status_mapped: &mut MappedPinnedBuf,
        status_byte_off: usize,
        num_groups_out: &mut DeviceBuf,
        num_pairs_out: &mut DeviceBuf,
        gate_up_descs: &mut DeviceBuf,
        down_descs: &mut DeviceBuf,
        pair_tok_idx: &mut DeviceBuf,
        pair_gate_in_scale: &mut DeviceBuf,
        pair_up_in_scale: &mut DeviceBuf,
        pair_down_in_scale: &mut DeviceBuf,
        tok_pair_slots: &mut DeviceBuf,
        num_tokens: usize,
        top_k: usize,
        num_experts: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_moe_plan_tiered_hits_dev(
                routed_ids_dev.as_ptr() as *const u32,
                vram_ptrs_dev.as_ptr().add(vram_ptrs_byte_off) as *const u64,
                expert_meta_dev.as_ptr().add(expert_meta_byte_off),
                offs as *const Nvfp4SlotOffsets,
                seq_dev.as_mut_ptr().add(seq_byte_off) as *mut u32,
                status_mapped.dev_ptr_at(status_byte_off) as *mut c_void,
                num_groups_out.as_mut_ptr() as *mut u32,
                num_pairs_out.as_mut_ptr() as *mut u32,
                gate_up_descs.as_mut_ptr(),
                down_descs.as_mut_ptr(),
                pair_tok_idx.as_mut_ptr() as *mut u32,
                pair_gate_in_scale.as_mut_ptr() as *mut f32,
                pair_up_in_scale.as_mut_ptr() as *mut f32,
                pair_down_in_scale.as_mut_ptr() as *mut f32,
                tok_pair_slots.as_mut_ptr() as *mut u32,
                num_tokens as i32,
                top_k as i32,
                num_experts as i32,
                stream.raw,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_plan_tiered_misses_dev(
        routed_ids_dev: &DeviceBuf,
        vram_ptrs_dev: &DeviceBuf,
        vram_ptrs_byte_off: usize,
        expert_meta_dev: &DeviceBuf,
        expert_meta_byte_off: usize,
        offs: &Nvfp4SlotOffsets,
        hit_pairs_offset: usize,
        num_groups_out: &mut DeviceBuf,
        num_pairs_out: &mut DeviceBuf,
        gate_up_descs: &mut DeviceBuf,
        down_descs: &mut DeviceBuf,
        pair_tok_idx: &mut DeviceBuf,
        pair_gate_in_scale: &mut DeviceBuf,
        pair_up_in_scale: &mut DeviceBuf,
        pair_down_in_scale: &mut DeviceBuf,
        tok_pair_slots: &mut DeviceBuf,
        num_tokens: usize,
        top_k: usize,
        num_experts: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_moe_plan_tiered_misses_dev(
                routed_ids_dev.as_ptr() as *const u32,
                vram_ptrs_dev.as_ptr().add(vram_ptrs_byte_off) as *const u64,
                expert_meta_dev.as_ptr().add(expert_meta_byte_off),
                offs as *const Nvfp4SlotOffsets,
                hit_pairs_offset as i32,
                num_groups_out.as_mut_ptr() as *mut u32,
                num_pairs_out.as_mut_ptr() as *mut u32,
                gate_up_descs.as_mut_ptr(),
                down_descs.as_mut_ptr(),
                pair_tok_idx.as_mut_ptr() as *mut u32,
                pair_gate_in_scale.as_mut_ptr() as *mut f32,
                pair_up_in_scale.as_mut_ptr() as *mut f32,
                pair_down_in_scale.as_mut_ptr() as *mut f32,
                tok_pair_slots.as_mut_ptr() as *mut u32,
                num_tokens as i32,
                top_k as i32,
                num_experts as i32,
                stream.raw,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn nvfp4_grouped_gemm_decode_direct_indirect_off_dev(
        act_codes: &DeviceBuf,
        act_scales: &DeviceBuf,
        groups: &DeviceBuf,
        num_groups_dev: &DeviceBuf,
        out: &mut DeviceBuf,
        out_elem_offset: usize,
        max_groups: usize,
        n: usize,
        k16: usize,
        out_cols: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_nvfp4_grouped_gemm_decode_direct_indirect_off_dev(
                act_codes.as_ptr() as *const u8,
                act_scales.as_ptr() as *const u8,
                groups.as_ptr(),
                num_groups_dev.as_ptr() as *const u32,
                out.as_mut_ptr() as *mut f32,
                out_elem_offset,
                max_groups as i32,
                n as i32,
                k16 as i32,
                out_cols as i32,
                stream.raw,
            )
        })
    }

    pub fn moe_plan_decode_dev(
        routed_ids_dev: &DeviceBuf,
        expert_ptrs_dev: &DeviceBuf,
        expert_ptrs_byte_off: usize,
        expert_meta_dev: &DeviceBuf,
        expert_meta_byte_off: usize,
        offs: &Nvfp4SlotOffsets,
        hit_counts_dev: Option<(&mut DeviceBuf, usize)>,
        num_groups_out: &mut DeviceBuf,
        num_pairs_out: &mut DeviceBuf,
        gate_up_descs: &mut DeviceBuf,
        down_descs: &mut DeviceBuf,
        pair_tok_idx: &mut DeviceBuf,
        pair_gate_in_scale: &mut DeviceBuf,
        pair_up_in_scale: &mut DeviceBuf,
        pair_down_in_scale: &mut DeviceBuf,
        tok_pair_slots: &mut DeviceBuf,
        num_tokens: usize,
        top_k: usize,
        num_experts: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let hit_ptr = match hit_counts_dev {
            Some((buf, off)) => unsafe { buf.as_mut_ptr().add(off) as *mut u32 },
            None => std::ptr::null_mut(),
        };
        check(unsafe {
            phonon_moe_plan_decode_dev(
                routed_ids_dev.as_ptr() as *const u32,
                expert_ptrs_dev.as_ptr().add(expert_ptrs_byte_off) as *const u64,
                expert_meta_dev.as_ptr().add(expert_meta_byte_off),
                offs as *const Nvfp4SlotOffsets,
                hit_ptr,
                num_groups_out.as_mut_ptr() as *mut u32,
                num_pairs_out.as_mut_ptr() as *mut u32,
                gate_up_descs.as_mut_ptr(),
                down_descs.as_mut_ptr(),
                pair_tok_idx.as_mut_ptr() as *mut u32,
                pair_gate_in_scale.as_mut_ptr() as *mut f32,
                pair_up_in_scale.as_mut_ptr() as *mut f32,
                pair_down_in_scale.as_mut_ptr() as *mut f32,
                tok_pair_slots.as_mut_ptr() as *mut u32,
                num_tokens as i32,
                top_k as i32,
                num_experts as i32,
                stream.raw(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    pub fn nvfp4_quant_grouped_act_single_indirect_dev(
        x_tok: &DeviceBuf,
        pair_tok_idx: &DeviceBuf,
        pair_gate_in_scale: &DeviceBuf,
        num_pairs_dev: &DeviceBuf,
        gate_codes: &mut DeviceBuf,
        gate_scales: &mut DeviceBuf,
        max_pairs: usize,
        k16: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_nvfp4_quant_grouped_act_pair_indirect_dev(
                x_tok.as_ptr() as *const f32,
                pair_tok_idx.as_ptr() as *const u32,
                pair_gate_in_scale.as_ptr() as *const f32,
                pair_gate_in_scale.as_ptr() as *const f32,
                num_pairs_dev.as_ptr() as *const u32,
                gate_codes.as_mut_ptr() as *mut u8,
                gate_scales.as_mut_ptr() as *mut u8,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                max_pairs as i32,
                k16 as i32,
                stream.raw,
            )
        })
    }

    pub fn nvfp4_quant_grouped_act_pair_indirect_dev(
        x_tok: &DeviceBuf,
        pair_tok_idx: &DeviceBuf,
        pair_gate_in_scale: &DeviceBuf,
        pair_up_in_scale: &DeviceBuf,
        num_pairs_dev: &DeviceBuf,
        gate_codes: &mut DeviceBuf,
        gate_scales: &mut DeviceBuf,
        up_codes: &mut DeviceBuf,
        up_scales: &mut DeviceBuf,
        max_pairs: usize,
        k16: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_nvfp4_quant_grouped_act_pair_indirect_dev(
                x_tok.as_ptr() as *const f32,
                pair_tok_idx.as_ptr() as *const u32,
                pair_gate_in_scale.as_ptr() as *const f32,
                pair_up_in_scale.as_ptr() as *const f32,
                num_pairs_dev.as_ptr() as *const u32,
                gate_codes.as_mut_ptr() as *mut u8,
                gate_scales.as_mut_ptr() as *mut u8,
                up_codes.as_mut_ptr() as *mut u8,
                up_scales.as_mut_ptr() as *mut u8,
                max_pairs as i32,
                k16 as i32,
                stream.raw(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn nvfp4_fused_gate_up_silu_quant_decode_indirect_dev(
        act_gate_codes: &DeviceBuf,
        act_gate_scales: &DeviceBuf,
        act_up_codes: &DeviceBuf,
        act_up_scales: &DeviceBuf,
        groups: &DeviceBuf,
        num_groups_dev: &DeviceBuf,
        pair_down_scale: &DeviceBuf,
        mid_codes: &mut DeviceBuf,
        mid_scales: &mut DeviceBuf,
        max_groups: usize,
        inter: usize,
        k16_in: usize,
        out_cols_in: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_nvfp4_fused_gate_up_silu_quant_decode_indirect_dev(
                act_gate_codes.as_ptr() as *const u8,
                act_gate_scales.as_ptr() as *const u8,
                act_up_codes.as_ptr() as *const u8,
                act_up_scales.as_ptr() as *const u8,
                groups.as_ptr(),
                num_groups_dev.as_ptr() as *const u32,
                pair_down_scale.as_ptr() as *const f32,
                mid_codes.as_mut_ptr() as *mut u8,
                mid_scales.as_mut_ptr() as *mut u8,
                max_groups as i32,
                inter as i32,
                k16_in as i32,
                out_cols_in as i32,
                stream.raw(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn nvfp4_grouped_gemm_decode_direct_indirect_dev(
        act_codes: &DeviceBuf,
        act_scales: &DeviceBuf,
        groups: &DeviceBuf,
        num_groups_dev: &DeviceBuf,
        out: &mut DeviceBuf,
        max_groups: usize,
        n: usize,
        k16: usize,
        out_cols: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_nvfp4_grouped_gemm_decode_direct_indirect_dev(
                act_codes.as_ptr() as *const u8,
                act_scales.as_ptr() as *const u8,
                groups.as_ptr(),
                num_groups_dev.as_ptr() as *const u32,
                out.as_mut_ptr() as *mut f32,
                max_groups as i32,
                n as i32,
                k16 as i32,
                out_cols as i32,
                stream.raw(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    pub fn moe_weighted_reduce_indirect_dev(
        down_out: &DeviceBuf,
        tok_pair_slots: &DeviceBuf,
        tok_weights: &DeviceBuf,
        cpu_y_miss_dev_ptr: *const f32,
        mlp_out: &mut DeviceBuf,
        num_tokens: usize,
        top_k: usize,
        hidden: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_moe_weighted_reduce_indirect_dev(
                down_out.as_ptr() as *const f32,
                tok_pair_slots.as_ptr() as *const u32,
                tok_weights.as_ptr() as *const f32,
                cpu_y_miss_dev_ptr,
                mlp_out.as_mut_ptr() as *mut f32,
                num_tokens as i32,
                top_k as i32,
                hidden as i32,
                stream.raw(),
            )
        })
    }

    pub fn alloc_pinned_bytes(bytes: usize) -> Result<PinnedBuf, CudaError> {
        let mut ptr: *mut c_void = std::ptr::null_mut();
        check(unsafe { phonon_cuda_malloc_host(&mut ptr, bytes) })?;
        Ok(PinnedBuf {
            ptr: ptr as *mut u8,
            len_bytes: bytes,
            thp_registered: false,
        })
    }

    /// Register a mapping from [`PrefaultedThp::into_raw`] as mapped pinned memory
    /// and wrap it in a `PinnedBuf` that releases it on drop. On failure the
    /// mapping is released by the registration call.
    ///
    /// # Safety
    /// `ptr` must be a live mapping of `bytes` bytes from `PrefaultedThp`, not
    /// registered yet, and ownership is transferred to the returned buffer.
    pub unsafe fn register_prefaulted_thp(
        ptr: *mut u8,
        bytes: usize,
    ) -> Result<PinnedBuf, CudaError> {
        check(unsafe { phonon_cuda_register_host_thp(ptr as *mut c_void, bytes) })?;
        Ok(PinnedBuf {
            ptr,
            len_bytes: bytes,
            thp_registered: true,
        })
    }

    /// Allocate a THP-backed anonymous mapping registered once with cudaHostRegister,
    /// falling back to cudaMallocHost if hugepage registration fails.
    pub fn alloc_pinned_thp_bytes(bytes: usize) -> Result<PinnedBuf, CudaError> {
        let mut ptr: *mut c_void = std::ptr::null_mut();
        if unsafe { phonon_cuda_malloc_host_thp(&mut ptr, bytes) } == 0 {
            return Ok(PinnedBuf {
                ptr: ptr as *mut u8,
                len_bytes: bytes,
                thp_registered: true,
            });
        }
        alloc_pinned_bytes(bytes)
    }

    pub fn alloc_pinned_wc_bytes(bytes: usize) -> Result<PinnedBuf, CudaError> {
        let mut ptr: *mut c_void = std::ptr::null_mut();
        check(unsafe { phonon_cuda_malloc_host_wc(&mut ptr, bytes) })?;
        Ok(PinnedBuf {
            ptr: ptr as *mut u8,
            len_bytes: bytes,
            thp_registered: false,
        })
    }

    pub fn alloc_pinned_mapped_bytes(bytes: usize) -> Result<MappedPinnedBuf, CudaError> {
        let mut host_ptr: *mut c_void = std::ptr::null_mut();
        let mut dev_ptr: *mut c_void = std::ptr::null_mut();
        check(unsafe { phonon_cuda_malloc_host_mapped(&mut host_ptr, &mut dev_ptr, bytes) })?;
        Ok(MappedPinnedBuf {
            host_ptr: host_ptr as *mut u8,
            dev_ptr,
            len_bytes: bytes,
        })
    }

    pub fn alloc_pinned_mapped_cached_bytes(bytes: usize) -> Result<MappedPinnedBuf, CudaError> {
        let mut host_ptr: *mut c_void = std::ptr::null_mut();
        let mut dev_ptr: *mut c_void = std::ptr::null_mut();
        check(unsafe {
            phonon_cuda_malloc_host_mapped_cached(&mut host_ptr, &mut dev_ptr, bytes)
        })?;
        Ok(MappedPinnedBuf {
            host_ptr: host_ptr as *mut u8,
            dev_ptr,
            len_bytes: bytes,
        })
    }

    pub fn create_stream() -> Result<CudaStream, CudaError> {
        let mut raw: *mut c_void = std::ptr::null_mut();
        check(unsafe { phonon_cuda_stream_create(&mut raw) })?;
        Ok(CudaStream { raw })
    }

    pub fn stream_sync(stream: &CudaStream) -> Result<(), CudaError> {
        check(unsafe { phonon_cuda_stream_sync(stream.raw()) })
    }

    pub fn stream_wait_event(stream: &CudaStream, event: &CudaEvent) -> Result<(), CudaError> {
        check(unsafe { phonon_cuda_stream_wait_event(stream.raw(), event.raw()) })
    }

    pub fn create_event() -> Result<CudaEvent, CudaError> {
        let mut raw: *mut c_void = std::ptr::null_mut();
        check(unsafe { phonon_cuda_event_create(&mut raw) })?;
        Ok(CudaEvent { raw })
    }

    /// Owned instantiated CUDA graph executable (cudaGraphExec_t).
    pub struct CudaGraphExec {
        raw: *mut c_void,
    }
    unsafe impl Send for CudaGraphExec {}
    unsafe impl Sync for CudaGraphExec {}
    impl Drop for CudaGraphExec {
        fn drop(&mut self) {
            if !self.raw.is_null() {
                unsafe {
                    let _ = phonon_cuda_graph_exec_destroy(self.raw);
                }
                self.raw = std::ptr::null_mut();
            }
        }
    }

    pub fn stream_begin_capture(stream: &CudaStream) -> Result<(), CudaError> {
        check(unsafe { phonon_cuda_stream_begin_capture(stream.raw()) })
    }

    pub fn stream_end_capture_instantiate(stream: &CudaStream) -> Result<CudaGraphExec, CudaError> {
        let mut graph: *mut c_void = std::ptr::null_mut();
        check(unsafe { phonon_cuda_stream_end_capture(stream.raw(), &mut graph) })?;
        let mut exec: *mut c_void = std::ptr::null_mut();
        let rc = unsafe { phonon_cuda_graph_instantiate(graph, &mut exec) };
        unsafe {
            let _ = phonon_cuda_graph_destroy(graph);
        }
        check(rc)?;
        Ok(CudaGraphExec { raw: exec })
    }

    pub fn graph_launch(exec: &CudaGraphExec, stream: &CudaStream) -> Result<(), CudaError> {
        check(unsafe { phonon_cuda_graph_launch(exec.raw, stream.raw()) })
    }

    pub fn event_record(event: &CudaEvent, stream: &CudaStream) -> Result<(), CudaError> {
        check(unsafe { phonon_cuda_event_record(event.raw(), stream.raw()) })
    }

    pub fn event_query(event: &CudaEvent) -> Result<bool, CudaError> {
        let code = unsafe { phonon_cuda_event_query(event.raw()) };
        if code == 0 {
            Ok(true)
        } else if code == -1 {
            Ok(false)
        } else {
            Err(CudaError(code))
        }
    }

    pub fn stream_sync_poll(event: &CudaEvent, stream: &CudaStream) -> Result<(), CudaError> {
        event_record(event, stream)?;
        // Brief spin (~150-250 us) catches fast T=1..4 decode router syncs without OS wakeup
        // latency, then falls back to blocking stream_sync so long kernels / prefill / multi-user
        // contention do not burn a CPU core.
        for _ in 0..512u32 {
            if event_query(event)? {
                return Ok(());
            }
            std::hint::spin_loop();
        }
        stream_sync(stream)
    }

    pub fn copy_h2d_async(
        dst: &mut DeviceBuf,
        dst_offset: usize,
        src: &[u8],
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        if dst_offset + src.len() > dst.len_bytes() {
            return Err(CudaError(1));
        }
        if src.is_empty() {
            return Ok(());
        }
        let dst_ptr = unsafe { (dst.as_mut_ptr() as *mut u8).add(dst_offset) as *mut c_void };
        check(unsafe {
            phonon_cuda_memcpy_h2d_async(
                dst_ptr,
                src.as_ptr() as *const c_void,
                src.len(),
                stream.raw(),
            )
        })
    }

    pub fn copy_mapped_to_dev(
        dst: &mut DeviceBuf,
        src: &MappedPinnedBuf,
        bytes: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let aligned = (bytes + 15) & !15;
        if aligned > dst.len_bytes() || aligned > src.len_bytes() {
            return Err(CudaError(1));
        }
        if bytes == 0 {
            return Ok(());
        }
        check(unsafe {
            phonon_copy_mapped_to_dev(
                dst.as_mut_ptr() as *mut c_void,
                src.dev_ptr_at(0),
                bytes,
                stream.raw(),
            )
        })
    }

    pub fn copy_d2h_async(
        src: &DeviceBuf,
        src_offset: usize,
        dst: &mut [u8],
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        if src_offset + dst.len() > src.len_bytes() {
            return Err(CudaError(1));
        }
        if dst.is_empty() {
            return Ok(());
        }
        let src_ptr = unsafe { (src.as_ptr() as *const u8).add(src_offset) as *const c_void };
        check(unsafe {
            phonon_cuda_memcpy_d2h_async(
                dst.as_mut_ptr() as *mut c_void,
                src_ptr,
                dst.len(),
                stream.raw(),
            )
        })
    }

    pub fn copy_d2d_async(
        dst: &mut DeviceBuf,
        dst_offset: usize,
        src: &DeviceBuf,
        src_offset: usize,
        bytes: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        if dst_offset + bytes > dst.len_bytes() || src_offset + bytes > src.len_bytes() {
            return Err(CudaError(1));
        }
        if bytes == 0 {
            return Ok(());
        }
        let dst_ptr = unsafe { (dst.as_mut_ptr() as *mut u8).add(dst_offset) as *mut c_void };
        let src_ptr = unsafe { (src.as_ptr() as *const u8).add(src_offset) as *const c_void };
        check(unsafe { phonon_cuda_memcpy_d2d_async(dst_ptr, src_ptr, bytes, stream.raw()) })
    }

    pub fn memset_zero_async(
        dst: &mut DeviceBuf,
        dst_offset: usize,
        bytes: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        if dst_offset + bytes > dst.len_bytes() {
            return Err(CudaError(1));
        }
        if bytes == 0 {
            return Ok(());
        }
        let dst_ptr = unsafe { (dst.as_mut_ptr() as *mut u8).add(dst_offset) as *mut c_void };
        check(unsafe { phonon_cuda_memset_async(dst_ptr, 0, bytes, stream.raw()) })
    }

    pub fn upload_bytes(host: &[u8]) -> Result<DeviceBuf, CudaError> {
        let mut buf = alloc_bytes(host.len())?;
        if !host.is_empty() {
            check(unsafe {
                phonon_cuda_memcpy_h2d(buf.as_mut_ptr(), host.as_ptr() as *const c_void, host.len())
            })?;
        }
        Ok(buf)
    }

    pub fn upload_f32(host: &[f32]) -> Result<DeviceBuf, CudaError> {
        let bytes = unsafe {
            std::slice::from_raw_parts(host.as_ptr() as *const u8, std::mem::size_of_val(host))
        };
        upload_bytes(bytes)
    }

    pub fn download_bytes(dev: &DeviceBuf, out: &mut [u8]) -> Result<(), CudaError> {
        if out.len() != dev.len_bytes {
            return Err(CudaError(1));
        }
        if !out.is_empty() {
            check(unsafe {
                phonon_cuda_memcpy_d2h(out.as_mut_ptr() as *mut c_void, dev.as_ptr(), out.len())
            })?;
        }
        Ok(())
    }

    pub fn download_f32(dev: &DeviceBuf, out: &mut [f32]) -> Result<(), CudaError> {
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, std::mem::size_of_val(out))
        };
        download_bytes(dev, bytes)
    }

    pub fn sync() -> Result<(), CudaError> {
        check(unsafe { phonon_cuda_sync() })
    }

    pub fn gdn_conv1d_silu_dev(
        qkv_in: &DeviceBuf,
        conv_state: &mut DeviceBuf,
        conv_w: &DeviceBuf,
        qkv_act: &mut DeviceBuf,
        t: usize,
        qkv_dim: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_gdn_conv1d_silu_dev(
                qkv_in.as_ptr() as *const f32,
                conv_state.as_mut_ptr() as *mut f32,
                conv_w.as_ptr() as *const f32,
                qkv_act.as_mut_ptr() as *mut f32,
                t as i32,
                qkv_dim as i32,
                stream.raw(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gdn_recurrence_gated_norm_dev(
        qkv_act: &DeviceBuf,
        a_in: &DeviceBuf,
        b_in: &DeviceBuf,
        z_in: &DeviceBuf,
        a_log: &DeviceBuf,
        dt_bias: &DeviceBuf,
        norm_w: &DeviceBuf,
        ssm_state: &mut DeviceBuf,
        out: &mut DeviceBuf,
        t: usize,
        num_k_heads: usize,
        num_v_heads: usize,
        head_k_dim: usize,
        head_v_dim: usize,
        eps: f32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_gdn_recurrence_gated_norm_dev(
                qkv_act.as_ptr() as *const f32,
                a_in.as_ptr() as *const f32,
                b_in.as_ptr() as *const f32,
                z_in.as_ptr() as *const f32,
                a_log.as_ptr() as *const f32,
                dt_bias.as_ptr() as *const f32,
                norm_w.as_ptr() as *const f32,
                ssm_state.as_mut_ptr() as *mut f32,
                out.as_mut_ptr() as *mut f32,
                t as i32,
                num_k_heads as i32,
                num_v_heads as i32,
                head_k_dim as i32,
                head_v_dim as i32,
                eps,
                stream.raw(),
            )
        })
    }
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_recurrence_gated_norm_exact_dev(
        qkv_act: &DeviceBuf,
        a_in: &DeviceBuf,
        b_in: &DeviceBuf,
        z_in: &DeviceBuf,
        a_log: &DeviceBuf,
        dt_bias: &DeviceBuf,
        norm_w: &DeviceBuf,
        ssm_state: &mut DeviceBuf,
        out: &mut DeviceBuf,
        t: usize,
        num_k_heads: usize,
        num_v_heads: usize,
        head_k_dim: usize,
        head_v_dim: usize,
        eps: f32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_gdn_recurrence_gated_norm_exact_dev(
                qkv_act.as_ptr() as *const f32,
                a_in.as_ptr() as *const f32,
                b_in.as_ptr() as *const f32,
                z_in.as_ptr() as *const f32,
                a_log.as_ptr() as *const f32,
                dt_bias.as_ptr() as *const f32,
                norm_w.as_ptr() as *const f32,
                ssm_state.as_mut_ptr() as *mut f32,
                out.as_mut_ptr() as *mut f32,
                t as i32,
                num_k_heads as i32,
                num_v_heads as i32,
                head_k_dim as i32,
                head_v_dim as i32,
                eps,
                stream.raw(),
            )
        })
    }
    pub fn gdn_conv1d_silu_ro_dev(
        qkv_in: &DeviceBuf,
        conv_state: &DeviceBuf,
        conv_w: &DeviceBuf,
        qkv_act: &mut DeviceBuf,
        t: usize,
        qkv_dim: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_gdn_conv1d_silu_ro_dev(
                qkv_in.as_ptr() as *const f32,
                conv_state.as_ptr() as *const f32,
                conv_w.as_ptr() as *const f32,
                qkv_act.as_mut_ptr() as *mut f32,
                t as i32,
                qkv_dim as i32,
                stream.raw(),
            )
        })
    }
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_recurrence_gated_norm_verify_ro_dev(
        qkv_act: &DeviceBuf,
        a_in: &DeviceBuf,
        b_in: &DeviceBuf,
        z_in: &DeviceBuf,
        a_log: &DeviceBuf,
        dt_bias: &DeviceBuf,
        norm_w: &DeviceBuf,
        ssm_state: &DeviceBuf,
        out: &mut DeviceBuf,
        t: usize,
        num_k_heads: usize,
        num_v_heads: usize,
        head_k_dim: usize,
        head_v_dim: usize,
        eps: f32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_gdn_recurrence_gated_norm_verify_ro_dev(
                qkv_act.as_ptr() as *const f32,
                a_in.as_ptr() as *const f32,
                b_in.as_ptr() as *const f32,
                z_in.as_ptr() as *const f32,
                a_log.as_ptr() as *const f32,
                dt_bias.as_ptr() as *const f32,
                norm_w.as_ptr() as *const f32,
                ssm_state.as_ptr() as *const f32,
                out.as_mut_ptr() as *mut f32,
                t as i32,
                num_k_heads as i32,
                num_v_heads as i32,
                head_k_dim as i32,
                head_v_dim as i32,
                eps,
                stream.raw(),
            )
        })
    }
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_recurrence_commit_dev(
        qkv_act: &DeviceBuf,
        a_in: &DeviceBuf,
        b_in: &DeviceBuf,
        a_log: &DeviceBuf,
        dt_bias: &DeviceBuf,
        ssm_state: &mut DeviceBuf,
        t: usize,
        num_k_heads: usize,
        num_v_heads: usize,
        head_k_dim: usize,
        head_v_dim: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_gdn_recurrence_commit_dev(
                qkv_act.as_ptr() as *const f32,
                a_in.as_ptr() as *const f32,
                b_in.as_ptr() as *const f32,
                a_log.as_ptr() as *const f32,
                dt_bias.as_ptr() as *const f32,
                ssm_state.as_mut_ptr() as *mut f32,
                t as i32,
                num_k_heads as i32,
                num_v_heads as i32,
                head_k_dim as i32,
                head_v_dim as i32,
                stream.raw(),
            )
        })
    }

    /// Single-row (t=1) in-place PLE dilated conv on row row_idx of a batched [B, ch] tensor.
    #[allow(clippy::too_many_arguments)]
    pub fn ple_dilated_conv_row_dev(
        conv_state: &mut DeviceBuf,
        conv_input: &DeviceBuf,
        conv_weight: &DeviceBuf,
        gated: &DeviceBuf,
        outer_residual: &DeviceBuf,
        out: &mut DeviceBuf,
        row_idx: usize,
        ch: usize,
        klen: usize,
        dil: usize,
        slen: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let off = row_idx * ch;
        check(unsafe {
            phonon_ple_dilated_conv_dev(
                conv_state.as_mut_ptr() as *mut f32,
                (conv_input.as_ptr() as *const f32).add(off),
                conv_weight.as_ptr() as *const f32,
                (gated.as_ptr() as *const f32).add(off),
                (outer_residual.as_ptr() as *const f32).add(off),
                (out.as_mut_ptr() as *mut f32).add(off),
                1,
                ch as i32,
                klen as i32,
                dil as i32,
                slen as i32,
                stream.raw(),
            )
        })
    }

    /// Single-row (t=1) GDN conv1d+SiLU on row row_idx of a batched [B, qkv_dim] tensor.
    pub fn gdn_conv1d_silu_row_dev(
        qkv: &DeviceBuf,
        conv_state: &mut DeviceBuf,
        conv_weight: &DeviceBuf,
        qkv_act: &mut DeviceBuf,
        row_idx: usize,
        qkv_dim: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_gdn_conv1d_silu_dev(
                (qkv.as_ptr() as *const f32).add(row_idx * qkv_dim),
                conv_state.as_mut_ptr() as *mut f32,
                conv_weight.as_ptr() as *const f32,
                qkv_act.as_mut_ptr() as *mut f32,
                1,
                qkv_dim as i32,
                stream.raw(),
            )
        })
    }

    /// Single-row (t=1) GDN recurrence + gated norm on row row_idx of batched [B, ...] tensors.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_recurrence_gated_norm_row_dev(
        qkv_act: &DeviceBuf,
        a: &DeviceBuf,
        b: &DeviceBuf,
        z: &DeviceBuf,
        a_log: &DeviceBuf,
        dt_bias: &DeviceBuf,
        norm_weight: &DeviceBuf,
        ssm_state: &mut DeviceBuf,
        out: &mut DeviceBuf,
        row_idx: usize,
        num_k_heads: usize,
        num_v_heads: usize,
        head_k_dim: usize,
        head_v_dim: usize,
        rms_norm_eps: f32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let z_stride = num_v_heads * head_v_dim;
        check(unsafe {
            phonon_gdn_recurrence_gated_norm_dev(
                qkv_act.as_ptr() as *const f32,
                (a.as_ptr() as *const f32).add(row_idx * num_v_heads),
                (b.as_ptr() as *const f32).add(row_idx * num_v_heads),
                (z.as_ptr() as *const f32).add(row_idx * z_stride),
                a_log.as_ptr() as *const f32,
                dt_bias.as_ptr() as *const f32,
                norm_weight.as_ptr() as *const f32,
                ssm_state.as_mut_ptr() as *mut f32,
                (out.as_mut_ptr() as *mut f32).add(row_idx * z_stride),
                1,
                num_k_heads as i32,
                num_v_heads as i32,
                head_k_dim as i32,
                head_v_dim as i32,
                rms_norm_eps,
                stream.raw(),
            )
        })
    }

    /// Single-row (t=1) QSA prep + KV append on row row_idx of batched [B, ...] tensors.
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_prep_and_kv_append_row_dev(
        q_gate: &DeviceBuf,
        k_raw: &DeviceBuf,
        v_raw: &DeviceBuf,
        q_norm_w: &DeviceBuf,
        k_norm_w: &DeviceBuf,
        q_out: &mut DeviceBuf,
        gate_out: &mut DeviceBuf,
        kv_k_codes: Option<&mut DeviceBuf>,
        kv_k_scales: Option<&mut DeviceBuf>,
        kv_v_codes: Option<&mut DeviceBuf>,
        kv_v_scales: Option<&mut DeviceBuf>,
        kv_k_bf16: Option<&mut DeviceBuf>,
        kv_v_bf16: Option<&mut DeviceBuf>,
        row_idx: usize,
        start_pos: usize,
        nh: usize,
        nkv: usize,
        head_dim: usize,
        rotary_dim: usize,
        rope_theta: f64,
        eps: f32,
        is_bf16: bool,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let ptr_u8 = |b: Option<&mut DeviceBuf>| {
            b.map(|x| x.as_mut_ptr() as *mut u8)
                .unwrap_or(std::ptr::null_mut())
        };
        let ptr_u16 = |b: Option<&mut DeviceBuf>| {
            b.map(|x| x.as_mut_ptr() as *mut u16)
                .unwrap_or(std::ptr::null_mut())
        };
        let qg_stride = nh * 2 * head_dim;
        let kv_stride = nkv * head_dim;
        check(unsafe {
            phonon_qsa_prep_and_kv_append_dev(
                (q_gate.as_ptr() as *const f32).add(row_idx * qg_stride),
                (k_raw.as_ptr() as *const f32).add(row_idx * kv_stride),
                (v_raw.as_ptr() as *const f32).add(row_idx * kv_stride),
                q_norm_w.as_ptr() as *const f32,
                k_norm_w.as_ptr() as *const f32,
                q_out.as_mut_ptr() as *mut f32,
                gate_out.as_mut_ptr() as *mut f32,
                ptr_u8(kv_k_codes),
                ptr_u8(kv_k_scales),
                ptr_u8(kv_v_codes),
                ptr_u8(kv_v_scales),
                ptr_u16(kv_k_bf16),
                ptr_u16(kv_v_bf16),
                start_pos as i32,
                1,
                nh as i32,
                nkv as i32,
                head_dim as i32,
                rotary_dim as i32,
                rope_theta,
                eps,
                if is_bf16 { 1 } else { 0 },
                stream.raw(),
            )
        })
    }

    /// Single-row (t=1) QSA GQA decode writing into row row_idx of batched out [B, nh*head_dim].
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_gqa_row_dev(
        q_in: &DeviceBuf,
        gate_in: &DeviceBuf,
        kv_k_codes: Option<&DeviceBuf>,
        kv_k_scales: Option<&DeviceBuf>,
        kv_v_codes: Option<&DeviceBuf>,
        kv_v_scales: Option<&DeviceBuf>,
        kv_k_bf16: Option<&DeviceBuf>,
        kv_v_bf16: Option<&DeviceBuf>,
        partial_acc: &mut DeviceBuf,
        partial_m: &mut DeviceBuf,
        partial_l: &mut DeviceBuf,
        out: &mut DeviceBuf,
        row_idx: usize,
        start_pos: usize,
        nh: usize,
        nkv: usize,
        head_dim: usize,
        max_splits: usize,
        is_bf16: bool,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let ptr_u8 = |b: Option<&DeviceBuf>| {
            b.map(|x| x.as_ptr() as *const u8)
                .unwrap_or(std::ptr::null())
        };
        let ptr_u16 = |b: Option<&DeviceBuf>| {
            b.map(|x| x.as_ptr() as *const u16)
                .unwrap_or(std::ptr::null())
        };
        let out_stride = nh * head_dim;
        check(unsafe {
            phonon_qsa_gqa_dev(
                q_in.as_ptr() as *const f32,
                gate_in.as_ptr() as *const f32,
                ptr_u8(kv_k_codes),
                ptr_u8(kv_k_scales),
                ptr_u8(kv_v_codes),
                ptr_u8(kv_v_scales),
                ptr_u16(kv_k_bf16),
                ptr_u16(kv_v_bf16),
                partial_acc.as_mut_ptr() as *mut f32,
                partial_m.as_mut_ptr() as *mut f32,
                partial_l.as_mut_ptr() as *mut f32,
                (out.as_mut_ptr() as *mut f32).add(row_idx * out_stride),
                start_pos as i32,
                1,
                nh as i32,
                nkv as i32,
                head_dim as i32,
                max_splits as i32,
                if is_bf16 { 1 } else { 0 },
                stream.raw(),
            )
        })
    }

    pub fn qsa_prep_and_kv_append_dev(
        q_gate: &DeviceBuf,
        k_raw: &DeviceBuf,
        v_raw: &DeviceBuf,
        q_norm_w: &DeviceBuf,
        k_norm_w: &DeviceBuf,
        q_out: &mut DeviceBuf,
        gate_out: &mut DeviceBuf,
        kv_k_codes: Option<&mut DeviceBuf>,
        kv_k_scales: Option<&mut DeviceBuf>,
        kv_v_codes: Option<&mut DeviceBuf>,
        kv_v_scales: Option<&mut DeviceBuf>,
        kv_k_bf16: Option<&mut DeviceBuf>,
        kv_v_bf16: Option<&mut DeviceBuf>,
        start_pos: usize,
        t: usize,
        nh: usize,
        nkv: usize,
        head_dim: usize,
        rotary_dim: usize,
        rope_theta: f64,
        eps: f32,
        is_bf16: bool,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let ptr_u8 = |b: Option<&mut DeviceBuf>| {
            b.map(|x| x.as_mut_ptr() as *mut u8)
                .unwrap_or(std::ptr::null_mut())
        };
        let ptr_u16 = |b: Option<&mut DeviceBuf>| {
            b.map(|x| x.as_mut_ptr() as *mut u16)
                .unwrap_or(std::ptr::null_mut())
        };
        check(unsafe {
            phonon_qsa_prep_and_kv_append_dev(
                q_gate.as_ptr() as *const f32,
                k_raw.as_ptr() as *const f32,
                v_raw.as_ptr() as *const f32,
                q_norm_w.as_ptr() as *const f32,
                k_norm_w.as_ptr() as *const f32,
                q_out.as_mut_ptr() as *mut f32,
                gate_out.as_mut_ptr() as *mut f32,
                ptr_u8(kv_k_codes),
                ptr_u8(kv_k_scales),
                ptr_u8(kv_v_codes),
                ptr_u8(kv_v_scales),
                ptr_u16(kv_k_bf16),
                ptr_u16(kv_v_bf16),
                start_pos as i32,
                t as i32,
                nh as i32,
                nkv as i32,
                head_dim as i32,
                rotary_dim as i32,
                rope_theta,
                eps,
                if is_bf16 { 1 } else { 0 },
                stream.raw(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qsa_indexer_prep_and_append_dev(
        idx_qk_dev: &DeviceBuf,
        idx_q_norm_w_dev: &DeviceBuf,
        idx_k_norm_w_dev: &DeviceBuf,
        idx_q_bf16_dev: Option<&mut DeviceBuf>,
        idx_k_fp8_dev: &mut DeviceBuf,
        idx_k_raw_tail_dev: &mut DeviceBuf,
        start_pos: usize,
        t: usize,
        rotary_dim: usize,
        rope_theta: f64,
        eps: f32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_qsa_indexer_prep_and_append_dev(
                idx_qk_dev.as_ptr() as *const f32,
                idx_q_norm_w_dev.as_ptr() as *const f32,
                idx_k_norm_w_dev.as_ptr() as *const f32,
                idx_q_bf16_dev.map_or(std::ptr::null_mut(), |b| b.as_mut_ptr()),
                idx_k_fp8_dev.as_mut_ptr() as *mut u8,
                idx_k_raw_tail_dev.as_mut_ptr() as *mut f32,
                start_pos as i32,
                t as i32,
                rotary_dim as i32,
                rope_theta,
                eps,
                stream.raw(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qsa_gqa_sparse_prefill_dev(
        q_in: &DeviceBuf,
        gate_in: &DeviceBuf,
        kv_k_codes: Option<&DeviceBuf>,
        kv_k_scales: Option<&DeviceBuf>,
        kv_v_codes: Option<&DeviceBuf>,
        kv_v_scales: Option<&DeviceBuf>,
        kv_k_bf16: Option<&DeviceBuf>,
        kv_v_bf16: Option<&DeviceBuf>,
        idx_q_bf16_dev: &DeviceBuf,
        idx_k_fp8_dev: &DeviceBuf,
        idx_scores_dev: &mut DeviceBuf,
        idx_sel_blocks_dev: &mut DeviceBuf,
        idx_sel_counts_dev: &mut DeviceBuf,
        out: &mut DeviceBuf,
        start_pos: usize,
        t: usize,
        nh: usize,
        nkv: usize,
        head_dim: usize,
        block_topk: usize,
        max_sel: usize,
        score_stride: usize,
        strip_cap: usize,
        is_bf16: bool,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_qsa_gqa_sparse_prefill_dev(
                q_in.as_ptr() as *const f32,
                gate_in.as_ptr() as *const f32,
                kv_k_codes.map_or(std::ptr::null(), |b| b.as_ptr() as *const u8),
                kv_k_scales.map_or(std::ptr::null(), |b| b.as_ptr() as *const u8),
                kv_v_codes.map_or(std::ptr::null(), |b| b.as_ptr() as *const u8),
                kv_v_scales.map_or(std::ptr::null(), |b| b.as_ptr() as *const u8),
                kv_k_bf16.map_or(std::ptr::null(), |b| b.as_ptr() as *const u16),
                kv_v_bf16.map_or(std::ptr::null(), |b| b.as_ptr() as *const u16),
                idx_q_bf16_dev.as_ptr(),
                idx_k_fp8_dev.as_ptr() as *const u8,
                idx_scores_dev.as_mut_ptr() as *mut f32,
                idx_sel_blocks_dev.as_mut_ptr() as *mut i32,
                idx_sel_counts_dev.as_mut_ptr() as *mut i32,
                out.as_mut_ptr() as *mut f32,
                start_pos as i32,
                t as i32,
                nh as i32,
                nkv as i32,
                head_dim as i32,
                block_topk as i32,
                max_sel as i32,
                score_stride as i32,
                strip_cap as i32,
                if is_bf16 { 1 } else { 0 },
                stream.raw(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qsa_gqa_dev(
        q_in: &DeviceBuf,
        gate_in: &DeviceBuf,
        kv_k_codes: Option<&DeviceBuf>,
        kv_k_scales: Option<&DeviceBuf>,
        kv_v_codes: Option<&DeviceBuf>,
        kv_v_scales: Option<&DeviceBuf>,
        kv_k_bf16: Option<&DeviceBuf>,
        kv_v_bf16: Option<&DeviceBuf>,
        partial_acc: &mut DeviceBuf,
        partial_m: &mut DeviceBuf,
        partial_l: &mut DeviceBuf,
        out: &mut DeviceBuf,
        start_pos: usize,
        t: usize,
        nh: usize,
        nkv: usize,
        head_dim: usize,
        max_splits: usize,
        is_bf16: bool,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let ptr_u8 = |b: Option<&DeviceBuf>| {
            b.map(|x| x.as_ptr() as *const u8)
                .unwrap_or(std::ptr::null())
        };
        let ptr_u16 = |b: Option<&DeviceBuf>| {
            b.map(|x| x.as_ptr() as *const u16)
                .unwrap_or(std::ptr::null())
        };
        check(unsafe {
            phonon_qsa_gqa_dev(
                q_in.as_ptr() as *const f32,
                gate_in.as_ptr() as *const f32,
                ptr_u8(kv_k_codes),
                ptr_u8(kv_k_scales),
                ptr_u8(kv_v_codes),
                ptr_u8(kv_v_scales),
                ptr_u16(kv_k_bf16),
                ptr_u16(kv_v_bf16),
                partial_acc.as_mut_ptr() as *mut f32,
                partial_m.as_mut_ptr() as *mut f32,
                partial_l.as_mut_ptr() as *mut f32,
                out.as_mut_ptr() as *mut f32,
                start_pos as i32,
                t as i32,
                nh as i32,
                nkv as i32,
                head_dim as i32,
                max_splits as i32,
                if is_bf16 { 1 } else { 0 },
                stream.raw(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qsa_prep_and_kv_append_pos_dev(
        q_gate: &DeviceBuf,
        k_raw: &DeviceBuf,
        v_raw: &DeviceBuf,
        q_norm_w: &DeviceBuf,
        k_norm_w: &DeviceBuf,
        q_out: &mut DeviceBuf,
        gate_out: &mut DeviceBuf,
        kv_k_codes: Option<&mut DeviceBuf>,
        kv_k_scales: Option<&mut DeviceBuf>,
        kv_v_codes: Option<&mut DeviceBuf>,
        kv_v_scales: Option<&mut DeviceBuf>,
        kv_k_bf16: Option<&mut DeviceBuf>,
        kv_v_bf16: Option<&mut DeviceBuf>,
        start_pos_dev: &DeviceBuf,
        t: usize,
        nh: usize,
        nkv: usize,
        head_dim: usize,
        rotary_dim: usize,
        rope_theta: f64,
        eps: f32,
        is_bf16: bool,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_qsa_prep_and_kv_append_pos_dev(
                q_gate.as_ptr() as *const f32,
                k_raw.as_ptr() as *const f32,
                v_raw.as_ptr() as *const f32,
                q_norm_w.as_ptr() as *const f32,
                k_norm_w.as_ptr() as *const f32,
                q_out.as_mut_ptr() as *mut f32,
                gate_out.as_mut_ptr() as *mut f32,
                kv_k_codes.map_or(std::ptr::null_mut(), |b| b.as_mut_ptr() as *mut u8),
                kv_k_scales.map_or(std::ptr::null_mut(), |b| b.as_mut_ptr() as *mut u8),
                kv_v_codes.map_or(std::ptr::null_mut(), |b| b.as_mut_ptr() as *mut u8),
                kv_v_scales.map_or(std::ptr::null_mut(), |b| b.as_mut_ptr() as *mut u8),
                kv_k_bf16.map_or(std::ptr::null_mut(), |b| b.as_mut_ptr() as *mut u16),
                kv_v_bf16.map_or(std::ptr::null_mut(), |b| b.as_mut_ptr() as *mut u16),
                start_pos_dev.as_ptr() as *const i32,
                t as i32,
                nh as i32,
                nkv as i32,
                head_dim as i32,
                rotary_dim as i32,
                rope_theta,
                eps,
                if is_bf16 { 1 } else { 0 },
                stream.raw(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qsa_gqa_pos_dev(
        q_in: &DeviceBuf,
        gate_in: &DeviceBuf,
        kv_k_codes: Option<&DeviceBuf>,
        kv_k_scales: Option<&DeviceBuf>,
        kv_v_codes: Option<&DeviceBuf>,
        kv_v_scales: Option<&DeviceBuf>,
        kv_k_bf16: Option<&DeviceBuf>,
        kv_v_bf16: Option<&DeviceBuf>,
        partial_acc: &mut DeviceBuf,
        partial_m: &mut DeviceBuf,
        partial_l: &mut DeviceBuf,
        out: &mut DeviceBuf,
        start_pos_dev: &DeviceBuf,
        t: usize,
        nh: usize,
        nkv: usize,
        head_dim: usize,
        fixed_splits: usize,
        is_bf16: bool,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_qsa_gqa_pos_dev(
                q_in.as_ptr() as *const f32,
                gate_in.as_ptr() as *const f32,
                kv_k_codes.map_or(std::ptr::null(), |b| b.as_ptr() as *const u8),
                kv_k_scales.map_or(std::ptr::null(), |b| b.as_ptr() as *const u8),
                kv_v_codes.map_or(std::ptr::null(), |b| b.as_ptr() as *const u8),
                kv_v_scales.map_or(std::ptr::null(), |b| b.as_ptr() as *const u8),
                kv_k_bf16.map_or(std::ptr::null(), |b| b.as_ptr() as *const u16),
                kv_v_bf16.map_or(std::ptr::null(), |b| b.as_ptr() as *const u16),
                partial_acc.as_mut_ptr() as *mut f32,
                partial_m.as_mut_ptr() as *mut f32,
                partial_l.as_mut_ptr() as *mut f32,
                out.as_mut_ptr() as *mut f32,
                start_pos_dev.as_ptr() as *const i32,
                t as i32,
                nh as i32,
                nkv as i32,
                head_dim as i32,
                fixed_splits as i32,
                if is_bf16 { 1 } else { 0 },
                stream.raw(),
            )
        })
    }

    /// Query (free_bytes, total_bytes) of current CUDA device VRAM via cudaMemGetInfo.
    pub fn mem_get_info() -> Result<(usize, usize), CudaError> {
        let mut free: usize = 0;
        let mut total: usize = 0;
        check(unsafe { phonon_cuda_mem_get_info(&mut free, &mut total) })?;
        Ok((free, total))
    }

    pub fn hello_inplace(buf: &mut [f32]) -> Result<(), CudaError> {
        let n = i32::try_from(buf.len()).map_err(|_| CudaError(1))?;
        check(unsafe { phonon_hello_inplace(buf.as_mut_ptr(), n) })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_f32_host(
        a: &[f32],
        b: &[f32],
        c: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), CudaError> {
        if a.len() < m * k || b.len() < n * k || c.len() < m * n {
            return Err(CudaError(1));
        }
        check(unsafe {
            phonon_gemm_f32_host(
                a.as_ptr(),
                b.as_ptr(),
                c.as_mut_ptr(),
                m as i32,
                n as i32,
                k as i32,
            )
        })
    }

    pub fn linear_bf16_w_dev_async(
        a_dev: &DeviceBuf,
        b_bf16_dev: &DeviceBuf,
        c_dev: &mut DeviceBuf,
        m: usize,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_linear_bf16_w_dev_async(
                a_dev.as_ptr() as *const f32,
                b_bf16_dev.as_ptr(),
                c_dev.as_mut_ptr() as *mut f32,
                m as i32,
                n as i32,
                k as i32,
                stream.raw(),
            )
        })
    }
    pub fn linear_bf16_w_dev(
        a_dev: &DeviceBuf,
        b_bf16_dev: &DeviceBuf,
        c_dev: &mut DeviceBuf,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), CudaError> {
        if a_dev.len_bytes() < m * k * 4
            || b_bf16_dev.len_bytes() < n * k * 2
            || c_dev.len_bytes() < m * n * 4
        {
            return Err(CudaError(1));
        }
        check(unsafe {
            phonon_linear_bf16_w_dev(
                a_dev.as_ptr() as *const f32,
                b_bf16_dev.as_ptr(),
                c_dev.as_mut_ptr() as *mut f32,
                m as i32,
                n as i32,
                k as i32,
            )
        })
    }

    pub fn gemma_rmsnorm_host(
        x: &[f32],
        w: &[f32],
        out: &mut [f32],
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<(), CudaError> {
        if x.len() < rows * dim || w.len() < dim || out.len() < rows * dim {
            return Err(CudaError(1));
        }
        check(unsafe {
            phonon_gemma_rmsnorm_host(
                x.as_ptr(),
                w.as_ptr(),
                out.as_mut_ptr(),
                rows as i32,
                dim as i32,
                eps,
            )
        })
    }

    pub fn silu_mul_host(gate: &[f32], up: &[f32], out: &mut [f32]) -> Result<(), CudaError> {
        let n = gate.len();
        if up.len() != n || out.len() != n {
            return Err(CudaError(1));
        }
        check(unsafe {
            phonon_silu_mul_host(gate.as_ptr(), up.as_ptr(), out.as_mut_ptr(), n as i32)
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn w4a4_expert_host(
        act_codes: &[u8],
        act_scales: &[u8],
        w_codes: &[u8],
        w_scales_tiled: &[u8],
        out: &mut [f32],
        n: usize,
        k16: usize,
        alpha: f32,
    ) -> Result<(), CudaError> {
        if act_codes.len() < k16 * 8 || act_scales.len() < k16 || out.len() < n {
            return Err(CudaError(1));
        }
        let n_i = i32::try_from(n).map_err(|_| CudaError(1))?;
        let k16_i = i32::try_from(k16).map_err(|_| CudaError(1))?;
        check(unsafe {
            phonon_w4a4_expert_host(
                act_codes.as_ptr(),
                act_scales.as_ptr(),
                w_codes.as_ptr(),
                w_codes.len(),
                w_scales_tiled.as_ptr(),
                w_scales_tiled.len(),
                out.as_mut_ptr(),
                n_i,
                k16_i,
                alpha,
            )
        })
    }

    pub fn nvfp4_mma_tile_test_host(
        w_codes: &[u8],
        w_scales: &[u8],
        x_codes: &[u8],
        x_scales: &[u8],
        out: &mut [f32],
        alpha: f32,
    ) -> Result<(), CudaError> {
        if w_codes.len() < 16 * 32
            || w_scales.len() < 16 * 4
            || x_codes.len() < 8 * 32
            || x_scales.len() < 8 * 4
            || out.len() < 8 * 16
        {
            return Err(CudaError(1));
        }
        check(unsafe {
            phonon_nvfp4_mma_tile_test_host(
                w_codes.as_ptr(),
                w_scales.as_ptr(),
                x_codes.as_ptr(),
                x_scales.as_ptr(),
                out.as_mut_ptr(),
                alpha,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn nvfp4_grouped_gemm_dev(
        act_codes_dev: &DeviceBuf,
        act_scales_dev: &DeviceBuf,
        groups_dev: &DeviceBuf,
        tiles_dev: &DeviceBuf,
        num_tiles: usize,
        out_dev: &mut DeviceBuf,
        n: usize,
        k16: usize,
        out_cols: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_nvfp4_grouped_gemm_dev(
                act_codes_dev.as_ptr() as *const u8,
                act_scales_dev.as_ptr() as *const u8,
                groups_dev.as_ptr(),
                tiles_dev.as_ptr(),
                num_tiles as i32,
                out_dev.as_mut_ptr() as *mut f32,
                n as i32,
                k16 as i32,
                out_cols as i32,
                stream.raw(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn nvfp4_quant_grouped_act_dev(
        x_tok_dev: &DeviceBuf,
        pair_tok_idx_dev: &DeviceBuf,
        pair_input_scale_dev: &DeviceBuf,
        act_codes_dev: &mut DeviceBuf,
        act_scales_dev: &mut DeviceBuf,
        num_pairs: usize,
        k16: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_nvfp4_quant_grouped_act_dev(
                x_tok_dev.as_ptr() as *const f32,
                pair_tok_idx_dev.as_ptr() as *const u32,
                pair_input_scale_dev.as_ptr() as *const f32,
                act_codes_dev.as_mut_ptr() as *mut u8,
                act_scales_dev.as_mut_ptr() as *mut u8,
                num_pairs as i32,
                k16 as i32,
                stream.raw(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn nvfp4_silu_mul_quant_dev(
        gate_dev: &DeviceBuf,
        up_dev: &DeviceBuf,
        pair_input_scale_dev: &DeviceBuf,
        mid_codes_dev: &mut DeviceBuf,
        mid_scales_dev: &mut DeviceBuf,
        num_pairs: usize,
        k16: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_nvfp4_silu_mul_quant_dev(
                gate_dev.as_ptr() as *const f32,
                up_dev.as_ptr() as *const f32,
                pair_input_scale_dev.as_ptr() as *const f32,
                mid_codes_dev.as_mut_ptr() as *mut u8,
                mid_scales_dev.as_mut_ptr() as *mut u8,
                num_pairs as i32,
                k16 as i32,
                stream.raw(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hc_mix_bf16_dev(
        hyper_in_dev: &DeviceBuf,
        hc_norm_bf16_dev: &DeviceBuf,
        mix_down_bf16_dev: &DeviceBuf,
        mix_up_bf16_dev: &DeviceBuf,
        normed_dev: &mut DeviceBuf,
        gate_down_dev: &mut DeviceBuf,
        gate_up_dev: &mut DeviceBuf,
        mixed_out_dev: &mut DeviceBuf,
        t: usize,
        hc_count: usize,
        hidden: usize,
        lowrank: usize,
        eps: f32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_hc_mix_bf16_dev(
                hyper_in_dev.as_ptr() as *const f32,
                hc_norm_bf16_dev.as_ptr(),
                mix_down_bf16_dev.as_ptr(),
                mix_up_bf16_dev.as_ptr(),
                normed_dev.as_mut_ptr() as *mut f32,
                gate_down_dev.as_mut_ptr() as *mut f32,
                gate_up_dev.as_mut_ptr() as *mut f32,
                mixed_out_dev.as_mut_ptr() as *mut f32,
                t as i32,
                hc_count as i32,
                hidden as i32,
                lowrank as i32,
                eps,
                stream.raw(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hc_combine_bf16_dev(
        hyper_in_dev: &DeviceBuf,
        normed_dev: &DeviceBuf,
        block_out_dev: &DeviceBuf,
        block_inject_bf16_dev: &DeviceBuf,
        inj_dev: &mut DeviceBuf,
        out_dev: &mut DeviceBuf,
        t: usize,
        hc_count: usize,
        hidden: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_hc_combine_bf16_dev(
                hyper_in_dev.as_ptr() as *const f32,
                normed_dev.as_ptr() as *const f32,
                block_out_dev.as_ptr() as *const f32,
                block_inject_bf16_dev.as_ptr(),
                inj_dev.as_mut_ptr() as *mut f32,
                out_dev.as_mut_ptr() as *mut f32,
                t as i32,
                hc_count as i32,
                hidden as i32,
                stream.raw(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn shared_add_hc_combine_bf16_dev(
        hyper_in_dev: &DeviceBuf,
        normed_dev: &DeviceBuf,
        block_out_dev: &mut DeviceBuf,
        shared_down_dev: &DeviceBuf,
        shared_gate_dev: &DeviceBuf,
        block_inject_bf16_dev: &DeviceBuf,
        inj_dev: &mut DeviceBuf,
        out_dev: &mut DeviceBuf,
        t: usize,
        hc_count: usize,
        hidden: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_shared_add_hc_combine_bf16_dev(
                hyper_in_dev.as_ptr() as *const f32,
                normed_dev.as_ptr() as *const f32,
                block_out_dev.as_mut_ptr() as *mut f32,
                shared_down_dev.as_ptr() as *const f32,
                shared_gate_dev.as_ptr() as *const f32,
                block_inject_bf16_dev.as_ptr(),
                inj_dev.as_mut_ptr() as *mut f32,
                out_dev.as_mut_ptr() as *mut f32,
                t as i32,
                hc_count as i32,
                hidden as i32,
                stream.raw(),
            )
        })
    }

    pub fn moe_weighted_reduce_dev(
        down_out_dev: &DeviceBuf,
        tok_pair_slots_dev: &DeviceBuf,
        tok_weights_dev: &DeviceBuf,
        mlp_out_dev: &mut DeviceBuf,
        num_tokens: usize,
        top_k: usize,
        hidden: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_moe_weighted_reduce_dev(
                down_out_dev.as_ptr() as *const f32,
                tok_pair_slots_dev.as_ptr() as *const u32,
                tok_weights_dev.as_ptr() as *const f32,
                mlp_out_dev.as_mut_ptr() as *mut f32,
                num_tokens as i32,
                top_k as i32,
                hidden as i32,
                stream.raw(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn nvfp4_silu_mul_quant_range_dev(
        gate_dev: &DeviceBuf,
        up_dev: &DeviceBuf,
        pair_input_scale_dev: &DeviceBuf,
        mid_codes_dev: &mut DeviceBuf,
        mid_scales_dev: &mut DeviceBuf,
        pair_offset: usize,
        num_pairs: usize,
        k16: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_nvfp4_silu_mul_quant_range_dev(
                gate_dev.as_ptr() as *const f32,
                up_dev.as_ptr() as *const f32,
                pair_input_scale_dev.as_ptr() as *const f32,
                mid_codes_dev.as_mut_ptr() as *mut u8,
                mid_scales_dev.as_mut_ptr() as *mut u8,
                pair_offset as i32,
                num_pairs as i32,
                k16 as i32,
                stream.raw(),
            )
        })
    }

    /// Same as nvfp4_grouped_gemm_dev, taking raw device-accessible pointers (e.g. mapped pinned host memory) for metadata.
    ///
    /// # Safety
    /// groups_ptr and tiles_ptr must remain valid until stream finishes executing the kernel.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn nvfp4_grouped_gemm_meta_ptr(
        act_codes_dev: &DeviceBuf,
        act_scales_dev: &DeviceBuf,
        groups_ptr: *const c_void,
        tiles_ptr: *const c_void,
        num_tiles: usize,
        out_dev: &mut DeviceBuf,
        n: usize,
        k16: usize,
        out_cols: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_nvfp4_grouped_gemm_dev(
                act_codes_dev.as_ptr() as *const u8,
                act_scales_dev.as_ptr() as *const u8,
                groups_ptr,
                tiles_ptr,
                num_tiles as i32,
                out_dev.as_mut_ptr() as *mut f32,
                n as i32,
                k16 as i32,
                out_cols as i32,
                stream.raw(),
            )
        })
    }

    /// Same as nvfp4_quant_grouped_act_dev, taking raw device-accessible metadata pointers.
    ///
    /// # Safety
    /// pair_tok_idx_ptr and pair_input_scale_ptr must remain valid until stream finishes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn nvfp4_quant_grouped_act_meta_ptr(
        x_tok_dev: &DeviceBuf,
        pair_tok_idx_ptr: *const u32,
        pair_input_scale_ptr: *const f32,
        act_codes_dev: &mut DeviceBuf,
        act_scales_dev: &mut DeviceBuf,
        num_pairs: usize,
        k16: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_nvfp4_quant_grouped_act_dev(
                x_tok_dev.as_ptr() as *const f32,
                pair_tok_idx_ptr,
                pair_input_scale_ptr,
                act_codes_dev.as_mut_ptr() as *mut u8,
                act_scales_dev.as_mut_ptr() as *mut u8,
                num_pairs as i32,
                k16 as i32,
                stream.raw(),
            )
        })
    }

    /// Same as nvfp4_silu_mul_quant_range_dev, taking a raw device-accessible pair_input_scale_ptr.
    ///
    /// # Safety
    /// pair_input_scale_ptr must remain valid until stream finishes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn nvfp4_silu_mul_quant_range_meta_ptr(
        gate_dev: &DeviceBuf,
        up_dev: &DeviceBuf,
        pair_input_scale_ptr: *const f32,
        mid_codes_dev: &mut DeviceBuf,
        mid_scales_dev: &mut DeviceBuf,
        pair_offset: usize,
        num_pairs: usize,
        k16: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_nvfp4_silu_mul_quant_range_dev(
                gate_dev.as_ptr() as *const f32,
                up_dev.as_ptr() as *const f32,
                pair_input_scale_ptr,
                mid_codes_dev.as_mut_ptr() as *mut u8,
                mid_scales_dev.as_mut_ptr() as *mut u8,
                pair_offset as i32,
                num_pairs as i32,
                k16 as i32,
                stream.raw(),
            )
        })
    }

    /// Same as moe_weighted_reduce_dev, taking raw device-accessible metadata pointers.
    ///
    /// # Safety
    /// tok_pair_slots_ptr and tok_weights_ptr must remain valid until stream finishes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe_weighted_reduce_meta_ptr(
        down_out_dev: &DeviceBuf,
        tok_pair_slots_ptr: *const u32,
        tok_weights_ptr: *const f32,
        mlp_out_dev: &mut DeviceBuf,
        num_tokens: usize,
        top_k: usize,
        hidden: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_moe_weighted_reduce_dev(
                down_out_dev.as_ptr() as *const f32,
                tok_pair_slots_ptr,
                tok_weights_ptr,
                mlp_out_dev.as_mut_ptr() as *mut f32,
                num_tokens as i32,
                top_k as i32,
                hidden as i32,
                stream.raw(),
            )
        })
    }

    /// # Safety
    /// The caller must pass device buffers and metadata pointers that match the
    /// kernel's shapes and stay valid until the work on 'stream' completes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn nvfp4_fused_gate_up_silu_quant_decode_meta_ptr(
        act_gate_codes_dev: &DeviceBuf,
        act_gate_scales_dev: &DeviceBuf,
        act_up_codes_dev: &DeviceBuf,
        act_up_scales_dev: &DeviceBuf,
        groups_ptr: *const c_void,
        tiles_ptr: *const c_void,
        num_tiles: usize,
        pair_down_scale_ptr: *const f32,
        mid_codes_dev: &mut DeviceBuf,
        mid_scales_dev: &mut DeviceBuf,
        inter: usize,
        k16_in: usize,
        out_cols_in: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_nvfp4_fused_gate_up_silu_quant_decode_dev(
                act_gate_codes_dev.as_ptr() as *const u8,
                act_gate_scales_dev.as_ptr() as *const u8,
                act_up_codes_dev.as_ptr() as *const u8,
                act_up_scales_dev.as_ptr() as *const u8,
                groups_ptr,
                tiles_ptr,
                num_tiles as i32,
                pair_down_scale_ptr,
                mid_codes_dev.as_mut_ptr() as *mut u8,
                mid_scales_dev.as_mut_ptr() as *mut u8,
                inter as i32,
                k16_in as i32,
                out_cols_in as i32,
                stream.raw(),
            )
        })
    }

    /// # Safety
    /// The caller must pass device buffers and metadata pointers that match the
    /// kernel's shapes and stay valid until the work on 'stream' completes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn nvfp4_grouped_gemm_decode_direct_meta_ptr(
        act_codes_dev: &DeviceBuf,
        act_scales_dev: &DeviceBuf,
        groups_ptr: *const c_void,
        tiles_ptr: *const c_void,
        num_tiles: usize,
        out_dev: &mut DeviceBuf,
        n: usize,
        k16: usize,
        out_cols: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_nvfp4_grouped_gemm_decode_direct_dev(
                act_codes_dev.as_ptr() as *const u8,
                act_scales_dev.as_ptr() as *const u8,
                groups_ptr,
                tiles_ptr,
                num_tiles as i32,
                out_dev.as_mut_ptr() as *mut f32,
                n as i32,
                k16 as i32,
                out_cols as i32,
                stream.raw(),
            )
        })
    }

    /// # Safety
    /// The caller must pass device buffers and metadata pointers that match the
    /// kernel's shapes and stay valid until the work on 'stream' completes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn nvfp4_fused_gate_up_silu_quant_prefill_64x64_meta_ptr(
        act_codes_dev: &DeviceBuf,
        act_scales_dev: &DeviceBuf,
        groups_ptr: *const c_void,
        tiles_ptr: *const c_void,
        num_tiles: usize,
        pair_down_scale_ptr: *const f32,
        mid_codes_dev: &mut DeviceBuf,
        mid_scales_dev: &mut DeviceBuf,
        inter: usize,
        k16_in: usize,
        out_cols_in: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_nvfp4_fused_gate_up_silu_quant_prefill_64x64_dev(
                act_codes_dev.as_ptr() as *const u8,
                act_scales_dev.as_ptr() as *const u8,
                groups_ptr,
                tiles_ptr,
                num_tiles as i32,
                pair_down_scale_ptr,
                mid_codes_dev.as_mut_ptr() as *mut u8,
                mid_scales_dev.as_mut_ptr() as *mut u8,
                inter as i32,
                k16_in as i32,
                out_cols_in as i32,
                stream.raw(),
            )
        })
    }

    /// # Safety
    /// The caller must pass device buffers and metadata pointers that match the
    /// kernel's shapes and stay valid until the work on 'stream' completes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn nvfp4_grouped_gemm_prefill_128x64_meta_ptr(
        act_codes_dev: &DeviceBuf,
        act_scales_dev: &DeviceBuf,
        groups_ptr: *const c_void,
        tiles_ptr: *const c_void,
        num_tiles: usize,
        out_dev: &mut DeviceBuf,
        n: usize,
        k16: usize,
        out_cols: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_nvfp4_grouped_gemm_prefill_128x64_dev(
                act_codes_dev.as_ptr() as *const u8,
                act_scales_dev.as_ptr() as *const u8,
                groups_ptr,
                tiles_ptr,
                num_tiles as i32,
                out_dev.as_mut_ptr() as *mut f32,
                n as i32,
                k16 as i32,
                out_cols as i32,
                stream.raw(),
            )
        })
    }

    /// # Safety
    /// The caller must pass device buffers and metadata pointers that match the
    /// kernel's shapes and stay valid until the work on 'stream' completes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn nvfp4_fused_gate_up_silu_quant_prefill_meta_ptr(
        act_codes_dev: &DeviceBuf,
        act_scales_dev: &DeviceBuf,
        groups_ptr: *const c_void,
        tiles_ptr: *const c_void,
        num_tiles: usize,
        pair_down_scale_ptr: *const f32,
        mid_codes_dev: &mut DeviceBuf,
        mid_scales_dev: &mut DeviceBuf,
        inter: usize,
        k16_in: usize,
        out_cols_in: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_nvfp4_fused_gate_up_silu_quant_prefill_dev(
                act_codes_dev.as_ptr() as *const u8,
                act_scales_dev.as_ptr() as *const u8,
                groups_ptr,
                tiles_ptr,
                num_tiles as i32,
                pair_down_scale_ptr,
                mid_codes_dev.as_mut_ptr() as *mut u8,
                mid_scales_dev.as_mut_ptr() as *mut u8,
                inter as i32,
                k16_in as i32,
                out_cols_in as i32,
                stream.raw(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn grouped_gemma_rmsnorm_bf16w_dev(
        hyper_in_dev: &DeviceBuf,
        hc_norm_bf16_dev: &DeviceBuf,
        normed_dev: &mut DeviceBuf,
        t: usize,
        hc_count: usize,
        hidden: usize,
        eps: f32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_grouped_gemma_rmsnorm_bf16w_dev(
                hyper_in_dev.as_ptr() as *const f32,
                hc_norm_bf16_dev.as_ptr(),
                normed_dev.as_mut_ptr() as *mut f32,
                t as i32,
                hc_count as i32,
                hidden as i32,
                eps,
                stream.raw(),
            )
        })
    }

    pub fn f32_to_bf16_slice_dev(
        src_f32: &DeviceBuf,
        dst_bf16: &mut DeviceBuf,
        dst_elem_offset: usize,
        count: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_f32_to_bf16_slice_dev(
                src_f32.as_ptr() as *const f32,
                dst_bf16.as_mut_ptr(),
                dst_elem_offset,
                count,
                stream.raw(),
            )
        })
    }

    pub fn bf16_to_f32_slice_dev(
        src_bf16: &DeviceBuf,
        src_elem_offset: usize,
        dst_f32: &mut DeviceBuf,
        count: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_bf16_to_f32_slice_dev(
                src_bf16.as_ptr(),
                src_elem_offset,
                dst_f32.as_mut_ptr() as *mut f32,
                count,
                stream.raw(),
            )
        })
    }

    pub fn moe_fixed_to_f32_slice_dev(
        src_fixed_dev: &DeviceBuf,
        src_elem_offset: usize,
        dst_f32_dev: &mut DeviceBuf,
        count: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_moe_fixed_to_f32_slice_dev(
                src_fixed_dev.as_ptr() as *const f32,
                src_elem_offset,
                dst_f32_dev.as_mut_ptr() as *mut f32,
                count,
                stream.raw(),
            )
        })
    }

    pub fn moe_init_from_shared_dev(
        shared_down_dev: &DeviceBuf,
        shared_gate_dev: &DeviceBuf,
        dst_moe_out_dev: &mut DeviceBuf,
        tok_offset: usize,
        num_tokens: usize,
        hidden: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_moe_init_from_shared_dev(
                shared_down_dev.as_ptr() as *const f32,
                shared_gate_dev.as_ptr() as *const f32,
                dst_moe_out_dev.as_mut_ptr() as *mut f32,
                tok_offset,
                num_tokens as i32,
                hidden as i32,
                stream.raw(),
            )
        })
    }

    /// # Safety
    /// Caller must ensure metadata pointers stay valid until stream completes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe_csr_add_pairs_meta_ptr(
        down_out_dev: &DeviceBuf,
        active_toks_ptr: *const u32,
        tok_offsets_ptr: *const u32,
        tok_pairs_ptr: *const u32,
        tok_weights_ptr: *const f32,
        moe_out_dev: &mut DeviceBuf,
        num_active_toks: usize,
        hidden: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_moe_csr_add_pairs_dev(
                down_out_dev.as_ptr() as *const f32,
                active_toks_ptr,
                tok_offsets_ptr,
                tok_pairs_ptr,
                tok_weights_ptr,
                moe_out_dev.as_mut_ptr() as *mut f32,
                num_active_toks as i32,
                hidden as i32,
                stream.raw(),
            )
        })
    }

    /// # Safety
    /// Caller must ensure pair_tok_idx_ptr and pair_weights_ptr stay valid until stream completes.
    pub unsafe fn moe_scatter_add_pairs_meta_ptr(
        down_out_dev: &DeviceBuf,
        pair_tok_idx_ptr: *const u32,
        pair_weights_ptr: *const f32,
        moe_out_dev: &mut DeviceBuf,
        num_pairs: usize,
        hidden: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_moe_scatter_add_pairs_dev(
                down_out_dev.as_ptr() as *const f32,
                pair_tok_idx_ptr,
                pair_weights_ptr,
                moe_out_dev.as_mut_ptr() as *mut f32,
                num_pairs as i32,
                hidden as i32,
                stream.raw(),
            )
        })
    }

    /// # Safety
    /// The caller must pass device buffers and metadata pointers that match the
    /// kernel's shapes and stay valid until the work on 'stream' completes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn nvfp4_grouped_gemm_prefill_bm32_meta_ptr(
        act_codes_dev: &DeviceBuf,
        act_scales_dev: &DeviceBuf,
        groups_ptr: *const c_void,
        tiles_ptr: *const c_void,
        num_tiles: usize,
        out_dev: &mut DeviceBuf,
        n: usize,
        k16: usize,
        out_cols: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_nvfp4_grouped_gemm_prefill_bm32_dev(
                act_codes_dev.as_ptr() as *const u8,
                act_scales_dev.as_ptr() as *const u8,
                groups_ptr,
                tiles_ptr,
                num_tiles as i32,
                out_dev.as_mut_ptr() as *mut f32,
                n as i32,
                k16 as i32,
                out_cols as i32,
                stream.raw(),
            )
        })
    }

    pub fn silu_mul_dev(
        gate_dev: &DeviceBuf,
        up_dev: &DeviceBuf,
        out_dev: &mut DeviceBuf,
        n: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_silu_mul_dev(
                gate_dev.as_ptr() as *const f32,
                up_dev.as_ptr() as *const f32,
                out_dev.as_mut_ptr() as *mut f32,
                n as i32,
                stream.raw(),
            )
        })
    }

    pub fn embed_repeat_hc_dev(
        emb_dev: &DeviceBuf,
        hidden_dev: &mut DeviceBuf,
        t: usize,
        hc_count: usize,
        hidden: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_embed_repeat_hc_dev(
                emb_dev.as_ptr() as *const f32,
                hidden_dev.as_mut_ptr() as *mut f32,
                t as i32,
                hc_count as i32,
                hidden as i32,
                stream.raw(),
            )
        })
    }

    pub fn shared_expert_add_dev(
        mlp_out_dev: &mut DeviceBuf,
        shared_down_dev: &DeviceBuf,
        shared_gate_dev: &DeviceBuf,
        t: usize,
        hidden: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_shared_expert_add_dev(
                mlp_out_dev.as_mut_ptr() as *mut f32,
                shared_down_dev.as_ptr() as *const f32,
                shared_gate_dev.as_ptr() as *const f32,
                t as i32,
                hidden as i32,
                stream.raw(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn shared_expert_gate_up_silu_sgate_dev(
        x_dev: &DeviceBuf,
        gate_w_bf16_dev: &DeviceBuf,
        up_w_bf16_dev: &DeviceBuf,
        sgate_w_bf16_dev: &DeviceBuf,
        mid_out_dev: &mut DeviceBuf,
        sgate_out_dev: &mut DeviceBuf,
        t: usize,
        inter: usize,
        hidden: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_shared_expert_gate_up_silu_sgate_dev(
                x_dev.as_ptr() as *const f32,
                gate_w_bf16_dev.as_ptr(),
                up_w_bf16_dev.as_ptr(),
                sgate_w_bf16_dev.as_ptr(),
                mid_out_dev.as_mut_ptr() as *mut f32,
                sgate_out_dev.as_mut_ptr() as *mut f32,
                t as i32,
                inter as i32,
                hidden as i32,
                stream.raw(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn router_topk_softmax_dev(
        logits_dev: &DeviceBuf,
        out_ids_dev: &mut DeviceBuf,
        out_weights_dev: &mut DeviceBuf,
        t: usize,
        num_experts: usize,
        top_k: usize,
        norm_topk_prob: bool,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_router_topk_softmax_dev(
                logits_dev.as_ptr() as *const f32,
                out_ids_dev.as_mut_ptr() as *mut u32,
                out_weights_dev.as_mut_ptr() as *mut f32,
                t as i32,
                num_experts as i32,
                top_k as i32,
                if norm_topk_prob { 1 } else { 0 },
                stream.raw(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn router_topk_softmax_mapped_dev(
        logits_dev: &DeviceBuf,
        out_ids: &mut MappedPinnedBuf,
        out_weights: &mut MappedPinnedBuf,
        t: usize,
        num_experts: usize,
        top_k: usize,
        norm_topk_prob: bool,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_router_topk_softmax_dev(
                logits_dev.as_ptr() as *const f32,
                out_ids.dev_ptr as *mut u32,
                out_weights.dev_ptr as *mut f32,
                t as i32,
                num_experts as i32,
                top_k as i32,
                if norm_topk_prob { 1 } else { 0 },
                stream.raw(),
            )
        })
    }

    pub fn argmax_top5_dev(
        logits_dev: &DeviceBuf,
        scratch_dev: &mut DeviceBuf,
        out_ids_dev: &mut DeviceBuf,
        out_lps_dev: &mut DeviceBuf,
        vocab_size: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_argmax_top5_dev(
                logits_dev.as_ptr() as *const f32,
                scratch_dev.as_mut_ptr(),
                out_ids_dev.as_mut_ptr() as *mut u32,
                out_lps_dev.as_mut_ptr() as *mut f32,
                vocab_size as i32,
                stream.raw(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hc_mix_bf16_offset_dev(
        hyper_in_dev: &DeviceBuf,
        hyper_in_elem_offset: usize,
        hc_norm_bf16_dev: &DeviceBuf,
        mix_down_bf16_dev: &DeviceBuf,
        mix_up_bf16_dev: &DeviceBuf,
        normed_dev: &mut DeviceBuf,
        gate_down_dev: &mut DeviceBuf,
        gate_up_dev: &mut DeviceBuf,
        mixed_out_dev: &mut DeviceBuf,
        t: usize,
        hc_count: usize,
        hidden: usize,
        lowrank: usize,
        eps: f32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_hc_mix_bf16_offset_dev(
                hyper_in_dev.as_ptr() as *const f32,
                hyper_in_elem_offset,
                hc_norm_bf16_dev.as_ptr(),
                mix_down_bf16_dev.as_ptr(),
                mix_up_bf16_dev.as_ptr(),
                normed_dev.as_mut_ptr() as *mut f32,
                gate_down_dev.as_mut_ptr() as *mut f32,
                gate_up_dev.as_mut_ptr() as *mut f32,
                mixed_out_dev.as_mut_ptr() as *mut f32,
                t as i32,
                hc_count as i32,
                hidden as i32,
                lowrank as i32,
                eps,
                stream.raw(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ple_gate_dev(
        key_dev: &DeviceBuf,
        value_dev: &DeviceBuf,
        hidden_dev: &DeviceBuf,
        norm_key_w_dev: &DeviceBuf,
        norm_query_w_dev: &DeviceBuf,
        norm_conv_w_dev: &DeviceBuf,
        gated_dev: &mut DeviceBuf,
        conv_in_dev: &mut DeviceBuf,
        t: usize,
        hc_count: usize,
        hidden_size: usize,
        eps: f32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_ple_gate_dev(
                key_dev.as_ptr() as *const f32,
                value_dev.as_ptr() as *const f32,
                hidden_dev.as_ptr() as *const f32,
                norm_key_w_dev.as_ptr() as *const f32,
                norm_query_w_dev.as_ptr() as *const f32,
                norm_conv_w_dev.as_ptr() as *const f32,
                gated_dev.as_mut_ptr() as *mut f32,
                conv_in_dev.as_mut_ptr() as *mut f32,
                t as i32,
                hc_count as i32,
                hidden_size as i32,
                eps,
                stream.raw(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ple_dilated_conv_dev(
        conv_state_dev: &mut DeviceBuf,
        conv_input_dev: &DeviceBuf,
        conv_weight_dev: &DeviceBuf,
        gated_dev: &DeviceBuf,
        outer_residual_dev: &DeviceBuf,
        out_dev: &mut DeviceBuf,
        t: usize,
        ch: usize,
        klen: usize,
        dil: usize,
        slen: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_ple_dilated_conv_dev(
                conv_state_dev.as_mut_ptr() as *mut f32,
                conv_input_dev.as_ptr() as *const f32,
                conv_weight_dev.as_ptr() as *const f32,
                gated_dev.as_ptr() as *const f32,
                outer_residual_dev.as_ptr() as *const f32,
                out_dev.as_mut_ptr() as *mut f32,
                t as i32,
                ch as i32,
                klen as i32,
                dil as i32,
                slen as i32,
                stream.raw(),
            )
        })
    }

    pub fn hc_add_broadcast_dev(
        h_dev: &mut DeviceBuf,
        emb_dev: &DeviceBuf,
        t: usize,
        hc_count: usize,
        hidden: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_hc_add_broadcast_dev(
                h_dev.as_mut_ptr() as *mut f32,
                emb_dev.as_ptr() as *const f32,
                t as i32,
                hc_count as i32,
                hidden as i32,
                stream.raw(),
            )
        })
    }

    pub fn gemma_rmsnorm_dev(
        x_dev: &DeviceBuf,
        w_dev: &DeviceBuf,
        out_dev: &mut DeviceBuf,
        rows: usize,
        dim: usize,
        eps: f32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_gemma_rmsnorm_dev(
                x_dev.as_ptr() as *const f32,
                w_dev.as_ptr() as *const f32,
                out_dev.as_mut_ptr() as *mut f32,
                rows as i32,
                dim as i32,
                eps,
                stream.raw(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn linear_int8_row_dev_async(
        a_dev: &DeviceBuf,
        weight_blob_dev: &DeviceBuf,
        scales_byte_offset: usize,
        c_dev: &mut DeviceBuf,
        m: usize,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_linear_int8_row_dev_async(
                a_dev.as_ptr() as *const f32,
                weight_blob_dev.as_ptr(),
                scales_byte_offset,
                c_dev.as_mut_ptr() as *mut f32,
                m as i32,
                n as i32,
                k as i32,
                stream.raw(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn linear_int8_row_fused4_dev_async(
        a_dev: &DeviceBuf,
        w0: (&DeviceBuf, usize, &mut DeviceBuf, usize),
        w1: (&DeviceBuf, usize, &mut DeviceBuf, usize),
        w2: (&DeviceBuf, usize, &mut DeviceBuf, usize),
        w3: Option<(&DeviceBuf, usize, &mut DeviceBuf, usize)>,
        m: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let (w3_ptr, w3_off, c3_ptr, n3) = match w3 {
            Some((b, off, c, n)) => (b.as_ptr(), off, c.as_mut_ptr() as *mut f32, n as i32),
            None => (std::ptr::null(), 0, std::ptr::null_mut(), 0),
        };
        check(unsafe {
            phonon_linear_int8_row_fused4_dev_async(
                a_dev.as_ptr() as *const f32,
                w0.0.as_ptr(),
                w0.1,
                w0.2.as_mut_ptr() as *mut f32,
                w0.3 as i32,
                w1.0.as_ptr(),
                w1.1,
                w1.2.as_mut_ptr() as *mut f32,
                w1.3 as i32,
                w2.0.as_ptr(),
                w2.1,
                w2.2.as_mut_ptr() as *mut f32,
                w2.3 as i32,
                w3_ptr,
                w3_off,
                c3_ptr,
                n3,
                m as i32,
                k as i32,
                stream.raw(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lm_head_int8_row_argmax_top5_dev(
        a_dev: &DeviceBuf,
        weight_blob_dev: &DeviceBuf,
        scales_byte_offset: usize,
        scratch_dev: &mut DeviceBuf,
        out_ids_dev: &mut DeviceBuf,
        out_lps_dev: &mut DeviceBuf,
        m: usize,
        vocab_size: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_lm_head_int8_row_argmax_top5_dev(
                a_dev.as_ptr() as *const f32,
                weight_blob_dev.as_ptr(),
                scales_byte_offset,
                scratch_dev.as_mut_ptr(),
                out_ids_dev.as_mut_ptr() as *mut u32,
                out_lps_dev.as_mut_ptr() as *mut f32,
                m as i32,
                vocab_size as i32,
                k as i32,
                stream.raw(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn linear_fp8_row_dev_async(
        a_dev: &DeviceBuf,
        weight_blob_dev: &DeviceBuf,
        scales_byte_offset: usize,
        c_dev: &mut DeviceBuf,
        m: usize,
        n: usize,
        k: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_linear_fp8_row_dev_async(
                a_dev.as_ptr() as *const f32,
                weight_blob_dev.as_ptr(),
                scales_byte_offset,
                c_dev.as_mut_ptr() as *mut f32,
                m as i32,
                n as i32,
                k as i32,
                stream.raw(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hc_mix_fp8_row_dev(
        hyper_in_dev: &DeviceBuf,
        hc_norm_bf16_dev: &DeviceBuf,
        mix_down_blob_dev: &DeviceBuf,
        mix_down_scales_off: usize,
        mix_up_blob_dev: &DeviceBuf,
        mix_up_scales_off: usize,
        normed_dev: &mut DeviceBuf,
        gate_down_dev: &mut DeviceBuf,
        gate_up_dev: &mut DeviceBuf,
        mixed_out_dev: &mut DeviceBuf,
        t: usize,
        hc_count: usize,
        hidden: usize,
        lowrank: usize,
        eps: f32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_hc_mix_fp8_row_dev(
                hyper_in_dev.as_ptr() as *const f32,
                hc_norm_bf16_dev.as_ptr(),
                mix_down_blob_dev.as_ptr(),
                mix_down_scales_off,
                mix_up_blob_dev.as_ptr(),
                mix_up_scales_off,
                normed_dev.as_mut_ptr() as *mut f32,
                gate_down_dev.as_mut_ptr() as *mut f32,
                gate_up_dev.as_mut_ptr() as *mut f32,
                mixed_out_dev.as_mut_ptr() as *mut f32,
                t as i32,
                hc_count as i32,
                hidden as i32,
                lowrank as i32,
                eps,
                stream.raw(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hc_mix_fp8_row_offset_dev(
        hyper_in_dev: &DeviceBuf,
        hyper_in_elem_offset: usize,
        hc_norm_bf16_dev: &DeviceBuf,
        mix_down_blob_dev: &DeviceBuf,
        mix_down_scales_off: usize,
        mix_up_blob_dev: &DeviceBuf,
        mix_up_scales_off: usize,
        normed_dev: &mut DeviceBuf,
        gate_down_dev: &mut DeviceBuf,
        gate_up_dev: &mut DeviceBuf,
        mixed_out_dev: &mut DeviceBuf,
        t: usize,
        hc_count: usize,
        hidden: usize,
        lowrank: usize,
        eps: f32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_hc_mix_fp8_row_offset_dev(
                hyper_in_dev.as_ptr() as *const f32,
                hyper_in_elem_offset,
                hc_norm_bf16_dev.as_ptr(),
                mix_down_blob_dev.as_ptr(),
                mix_down_scales_off,
                mix_up_blob_dev.as_ptr(),
                mix_up_scales_off,
                normed_dev.as_mut_ptr() as *mut f32,
                gate_down_dev.as_mut_ptr() as *mut f32,
                gate_up_dev.as_mut_ptr() as *mut f32,
                mixed_out_dev.as_mut_ptr() as *mut f32,
                t as i32,
                hc_count as i32,
                hidden as i32,
                lowrank as i32,
                eps,
                stream.raw(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hc_combine_fp8_row_dev(
        hyper_in_dev: &DeviceBuf,
        normed_dev: &DeviceBuf,
        block_out_dev: &DeviceBuf,
        block_inject_blob_dev: &DeviceBuf,
        block_inject_scales_off: usize,
        out_dev: &mut DeviceBuf,
        t: usize,
        hc_count: usize,
        hidden: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_hc_combine_fp8_row_dev(
                hyper_in_dev.as_ptr() as *const f32,
                normed_dev.as_ptr() as *const f32,
                block_out_dev.as_ptr() as *const f32,
                block_inject_blob_dev.as_ptr(),
                block_inject_scales_off,
                out_dev.as_mut_ptr() as *mut f32,
                t as i32,
                hc_count as i32,
                hidden as i32,
                stream.raw(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn shared_add_hc_combine_fp8_row_dev(
        hyper_in_dev: &DeviceBuf,
        normed_dev: &DeviceBuf,
        block_out_dev: &DeviceBuf,
        shared_down_dev: &DeviceBuf,
        shared_gate_dev: &DeviceBuf,
        block_inject_blob_dev: &DeviceBuf,
        block_inject_scales_off: usize,
        out_dev: &mut DeviceBuf,
        t: usize,
        hc_count: usize,
        hidden: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_shared_add_hc_combine_fp8_row_dev(
                hyper_in_dev.as_ptr() as *const f32,
                normed_dev.as_ptr() as *const f32,
                block_out_dev.as_ptr() as *const f32,
                shared_down_dev.as_ptr() as *const f32,
                shared_gate_dev.as_ptr() as *const f32,
                block_inject_blob_dev.as_ptr(),
                block_inject_scales_off,
                out_dev.as_mut_ptr() as *mut f32,
                t as i32,
                hc_count as i32,
                hidden as i32,
                stream.raw(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hc_combine_and_mix_fp8_row_offset_dev(
        hyper_io_dev: &mut DeviceBuf,
        hyper_elem_offset: usize,
        normed_io_dev: &mut DeviceBuf,
        block_out_dev: &DeviceBuf,
        attn_inject_blob_dev: &DeviceBuf,
        attn_inject_scales_off: usize,
        next_hc_norm_bf16_dev: &DeviceBuf,
        mix_down_blob_dev: &DeviceBuf,
        mix_down_scales_off: usize,
        mix_up_blob_dev: &DeviceBuf,
        mix_up_scales_off: usize,
        gate_down_dev: &mut DeviceBuf,
        gate_up_dev: &mut DeviceBuf,
        mixed_out_dev: &mut DeviceBuf,
        mlp_inject: Option<(&DeviceBuf, usize, &mut DeviceBuf, usize)>,
        t: usize,
        hc_count: usize,
        hidden: usize,
        lowrank: usize,
        eps: f32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let (mlp_ptr, mlp_off, mlp_out_ptr, mlp_tok_off) = match mlp_inject {
            Some((b, off, out, toff)) => (b.as_ptr(), off, out.as_mut_ptr() as *mut f32, toff),
            None => (std::ptr::null(), 0, std::ptr::null_mut(), 0),
        };
        check(unsafe {
            phonon_hc_combine_and_mix_fp8_row_offset_dev(
                hyper_io_dev.as_mut_ptr() as *mut f32,
                hyper_elem_offset,
                normed_io_dev.as_mut_ptr() as *mut f32,
                block_out_dev.as_ptr() as *const f32,
                attn_inject_blob_dev.as_ptr(),
                attn_inject_scales_off,
                next_hc_norm_bf16_dev.as_ptr(),
                mix_down_blob_dev.as_ptr(),
                mix_down_scales_off,
                mix_up_blob_dev.as_ptr(),
                mix_up_scales_off,
                gate_down_dev.as_mut_ptr() as *mut f32,
                gate_up_dev.as_mut_ptr() as *mut f32,
                mixed_out_dev.as_mut_ptr() as *mut f32,
                mlp_ptr,
                mlp_off,
                mlp_out_ptr,
                mlp_tok_off,
                t as i32,
                hc_count as i32,
                hidden as i32,
                lowrank as i32,
                eps,
                stream.raw(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hc_combine_fp8_row_offset_inplace_dev(
        hyper_io_dev: &mut DeviceBuf,
        hyper_elem_offset: usize,
        normed_dev: &DeviceBuf,
        block_out_dev: &DeviceBuf,
        block_inject_blob_dev: &DeviceBuf,
        block_inject_scales_off: usize,
        t: usize,
        hc_count: usize,
        hidden: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_hc_combine_fp8_row_offset_inplace_dev(
                hyper_io_dev.as_mut_ptr() as *mut f32,
                hyper_elem_offset,
                normed_dev.as_ptr() as *const f32,
                block_out_dev.as_ptr() as *const f32,
                block_inject_blob_dev.as_ptr(),
                block_inject_scales_off,
                t as i32,
                hc_count as i32,
                hidden as i32,
                stream.raw(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hc_compute_inj_fp8_row_dev(
        normed_dev: &DeviceBuf,
        block_inject_blob_dev: &DeviceBuf,
        block_inject_scales_off: usize,
        s_inj_out_dev: &mut DeviceBuf,
        out_tok_offset: usize,
        t: usize,
        hc_count: usize,
        hidden: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_hc_compute_inj_fp8_row_dev(
                normed_dev.as_ptr() as *const f32,
                block_inject_blob_dev.as_ptr(),
                block_inject_scales_off,
                s_inj_out_dev.as_mut_ptr() as *mut f32,
                out_tok_offset,
                t as i32,
                hc_count as i32,
                hidden as i32,
                stream.raw(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hc_combine_precomp_inj_fixed_inplace_dev(
        hyper_io_dev: &mut DeviceBuf,
        moe_fixed_dev: &DeviceBuf,
        s_inj_dev: &DeviceBuf,
        t: usize,
        hc_count: usize,
        hidden: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_hc_combine_precomp_inj_fixed_inplace_dev(
                hyper_io_dev.as_mut_ptr() as *mut f32,
                moe_fixed_dev.as_ptr() as *const f32,
                s_inj_dev.as_ptr() as *const f32,
                t as i32,
                hc_count as i32,
                hidden as i32,
                stream.raw(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn shared_expert_gate_up_silu_sgate_int8_row_dev(
        x_dev: &DeviceBuf,
        gate_blob_dev: &DeviceBuf,
        gate_scales_off: usize,
        up_blob_dev: &DeviceBuf,
        up_scales_off: usize,
        sgate_blob_dev: &DeviceBuf,
        sgate_scales_off: usize,
        mid_out_dev: &mut DeviceBuf,
        sgate_out_dev: &mut DeviceBuf,
        t: usize,
        inter: usize,
        hidden: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_shared_expert_gate_up_silu_sgate_int8_row_dev(
                x_dev.as_ptr() as *const f32,
                gate_blob_dev.as_ptr(),
                gate_scales_off,
                up_blob_dev.as_ptr(),
                up_scales_off,
                sgate_blob_dev.as_ptr(),
                sgate_scales_off,
                mid_out_dev.as_mut_ptr() as *mut f32,
                sgate_out_dev.as_mut_ptr() as *mut f32,
                t as i32,
                inter as i32,
                hidden as i32,
                stream.raw(),
            )
        })
    }

    pub fn argmax_top5_row_dev(
        logits_dev: &DeviceBuf,
        logits_row_offset: usize,
        scratch_dev: &mut DeviceBuf,
        out_ids_dev: &mut DeviceBuf,
        out_offset: usize,
        out_lps_dev: &mut DeviceBuf,
        vocab_size: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_argmax_top5_row_dev(
                logits_dev.as_ptr() as *const f32,
                logits_row_offset,
                scratch_dev.as_mut_ptr(),
                out_ids_dev.as_mut_ptr() as *mut u32,
                out_offset,
                out_lps_dev.as_mut_ptr() as *mut f32,
                vocab_size as i32,
                stream.raw(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ple_dilated_conv_step_dev(
        state_in_dev: &DeviceBuf,
        state_out_dev: &mut DeviceBuf,
        conv_input_dev: &DeviceBuf,
        conv_weight_dev: &DeviceBuf,
        gated_dev: &DeviceBuf,
        outer_residual_dev: &DeviceBuf,
        out_dev: &mut DeviceBuf,
        tok: usize,
        ch: usize,
        klen: usize,
        dil: usize,
        slen: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        check(unsafe {
            phonon_ple_dilated_conv_step_dev(
                state_in_dev.as_ptr() as *const f32,
                state_out_dev.as_mut_ptr() as *mut f32,
                conv_input_dev.as_ptr() as *const f32,
                conv_weight_dev.as_ptr() as *const f32,
                gated_dev.as_ptr() as *const f32,
                outer_residual_dev.as_ptr() as *const f32,
                out_dev.as_mut_ptr() as *mut f32,
                tok as i32,
                ch as i32,
                klen as i32,
                dil as i32,
                slen as i32,
                stream.raw(),
            )
        })
    }
}

#[cfg(phonon_no_cuda)]
mod cuda {
    use super::*;

    impl Drop for DeviceBuf {
        fn drop(&mut self) {}
    }
    impl Drop for PinnedBuf {
        fn drop(&mut self) {}
    }
    impl Drop for MappedPinnedBuf {
        fn drop(&mut self) {}
    }
    impl Drop for CudaStream {
        fn drop(&mut self) {}
    }
    impl Drop for CudaEvent {
        fn drop(&mut self) {}
    }

    pub fn alloc_bytes(_bytes: usize) -> Result<DeviceBuf, CudaError> {
        Err(CudaError(-1))
    }
    pub fn alloc_pinned_bytes(_bytes: usize) -> Result<PinnedBuf, CudaError> {
        Err(CudaError(-1))
    }
    pub fn alloc_pinned_thp_bytes(_bytes: usize) -> Result<PinnedBuf, CudaError> {
        Err(CudaError(-1))
    }
    ///
    /// # Safety
    /// See the CUDA implementation.
    pub unsafe fn register_prefaulted_thp(
        _ptr: *mut u8,
        _bytes: usize,
    ) -> Result<PinnedBuf, CudaError> {
        Err(CudaError(-1))
    }
    pub fn alloc_pinned_wc_bytes(_bytes: usize) -> Result<PinnedBuf, CudaError> {
        Err(CudaError(-1))
    }
    pub fn alloc_pinned_mapped_bytes(_bytes: usize) -> Result<MappedPinnedBuf, CudaError> {
        Err(CudaError(-1))
    }
    pub fn alloc_pinned_mapped_cached_bytes(_bytes: usize) -> Result<MappedPinnedBuf, CudaError> {
        Err(CudaError(-1))
    }
    pub fn create_stream() -> Result<CudaStream, CudaError> {
        Err(CudaError(-1))
    }
    pub fn stream_sync(_stream: &CudaStream) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    pub fn stream_wait_event(_stream: &CudaStream, _event: &CudaEvent) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    pub fn create_event() -> Result<CudaEvent, CudaError> {
        Err(CudaError(-1))
    }
    pub struct CudaGraphExec;
    pub fn stream_begin_capture(_stream: &CudaStream) -> Result<(), CudaError> {
        Err(CudaError::NoCuda)
    }
    pub fn stream_end_capture_instantiate(
        _stream: &CudaStream,
    ) -> Result<CudaGraphExec, CudaError> {
        Err(CudaError::NoCuda)
    }
    pub fn graph_launch(_exec: &CudaGraphExec, _stream: &CudaStream) -> Result<(), CudaError> {
        Err(CudaError::NoCuda)
    }

    pub fn event_record(_event: &CudaEvent, _stream: &CudaStream) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    pub fn event_query(_event: &CudaEvent) -> Result<bool, CudaError> {
        Err(CudaError(-1))
    }
    pub fn stream_sync_poll(_event: &CudaEvent, _stream: &CudaStream) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    pub fn copy_h2d_async(
        _dst: &mut DeviceBuf,
        _dst_offset: usize,
        _src: &[u8],
        _stream: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    pub fn copy_mapped_to_dev(
        _dst: &mut DeviceBuf,
        _src: &MappedPinnedBuf,
        _bytes: usize,
        _stream: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }

    pub fn copy_d2h_async(
        _src: &DeviceBuf,
        _src_offset: usize,
        _dst: &mut [u8],
        _stream: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    pub fn memset_zero_async(
        _dst: &mut DeviceBuf,
        _dst_offset: usize,
        _bytes: usize,
        _stream: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    pub fn upload_bytes(_host: &[u8]) -> Result<DeviceBuf, CudaError> {
        Err(CudaError(-1))
    }
    pub fn upload_f32(_host: &[f32]) -> Result<DeviceBuf, CudaError> {
        Err(CudaError(-1))
    }
    pub fn download_bytes(_dev: &DeviceBuf, _out: &mut [u8]) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    pub fn download_f32(_dev: &DeviceBuf, _out: &mut [f32]) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    pub fn sync() -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    pub fn mem_get_info() -> Result<(usize, usize), CudaError> {
        Err(CudaError(-1))
    }
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    pub fn ple_dilated_conv_row_dev(
        _cs: &mut DeviceBuf,
        _ci: &DeviceBuf,
        _cw: &DeviceBuf,
        _g: &DeviceBuf,
        _r: &DeviceBuf,
        _o: &mut DeviceBuf,
        _ri: usize,
        _ch: usize,
        _k: usize,
        _d: usize,
        _s: usize,
        _st: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    pub fn gdn_conv1d_silu_row_dev(
        _q: &DeviceBuf,
        _cs: &mut DeviceBuf,
        _cw: &DeviceBuf,
        _qa: &mut DeviceBuf,
        _ri: usize,
        _qd: usize,
        _s: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_recurrence_gated_norm_row_dev(
        _qa: &DeviceBuf,
        _a: &DeviceBuf,
        _b: &DeviceBuf,
        _z: &DeviceBuf,
        _al: &DeviceBuf,
        _dt: &DeviceBuf,
        _nw: &DeviceBuf,
        _st: &mut DeviceBuf,
        _o: &mut DeviceBuf,
        _ri: usize,
        _nk: usize,
        _nv: usize,
        _dk: usize,
        _dv: usize,
        _e: f32,
        _s: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_prep_and_kv_append_row_dev(
        _qg: &DeviceBuf,
        _kr: &DeviceBuf,
        _vr: &DeviceBuf,
        _qn: &DeviceBuf,
        _kn: &DeviceBuf,
        _qo: &mut DeviceBuf,
        _go: &mut DeviceBuf,
        _kc: Option<&mut DeviceBuf>,
        _ks: Option<&mut DeviceBuf>,
        _vc: Option<&mut DeviceBuf>,
        _vs: Option<&mut DeviceBuf>,
        _kb: Option<&mut DeviceBuf>,
        _vb: Option<&mut DeviceBuf>,
        _ri: usize,
        _sp: usize,
        _nh: usize,
        _nkv: usize,
        _hd: usize,
        _rd: usize,
        _th: f64,
        _eps: f32,
        _ib: bool,
        _s: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_gqa_row_dev(
        _q: &DeviceBuf,
        _g: &DeviceBuf,
        _kc: Option<&DeviceBuf>,
        _ks: Option<&DeviceBuf>,
        _vc: Option<&DeviceBuf>,
        _vs: Option<&DeviceBuf>,
        _kb: Option<&DeviceBuf>,
        _vb: Option<&DeviceBuf>,
        _pa: &mut DeviceBuf,
        _pm: &mut DeviceBuf,
        _pl: &mut DeviceBuf,
        _o: &mut DeviceBuf,
        _ri: usize,
        _sp: usize,
        _nh: usize,
        _nkv: usize,
        _hd: usize,
        _ms: usize,
        _ib: bool,
        _s: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }

    pub fn qsa_prep_and_kv_append_dev(
        _qg: &DeviceBuf,
        _kr: &DeviceBuf,
        _vr: &DeviceBuf,
        _qn: &DeviceBuf,
        _kn: &DeviceBuf,
        _qo: &mut DeviceBuf,
        _go: &mut DeviceBuf,
        _kc: Option<&mut DeviceBuf>,
        _ks: Option<&mut DeviceBuf>,
        _vc: Option<&mut DeviceBuf>,
        _vs: Option<&mut DeviceBuf>,
        _kb: Option<&mut DeviceBuf>,
        _vb: Option<&mut DeviceBuf>,
        _sp: usize,
        _t: usize,
        _nh: usize,
        _nkv: usize,
        _hd: usize,
        _rd: usize,
        _th: f64,
        _eps: f32,
        _ib: bool,
        _s: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_indexer_prep_and_append_dev(
        _a: &DeviceBuf,
        _b: &DeviceBuf,
        _c: &DeviceBuf,
        _d: Option<&mut DeviceBuf>,
        _e: &mut DeviceBuf,
        _f: &mut DeviceBuf,
        _sp: usize,
        _t: usize,
        _rd: usize,
        _rt: f64,
        _eps: f32,
        _s: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_gqa_sparse_prefill_dev(
        _q: &DeviceBuf,
        _g: &DeviceBuf,
        _kc: Option<&DeviceBuf>,
        _ks: Option<&DeviceBuf>,
        _vc: Option<&DeviceBuf>,
        _vs: Option<&DeviceBuf>,
        _kb: Option<&DeviceBuf>,
        _vb: Option<&DeviceBuf>,
        _iq: &DeviceBuf,
        _ik: &DeviceBuf,
        _is: &mut DeviceBuf,
        _sb: &mut DeviceBuf,
        _sc: &mut DeviceBuf,
        _o: &mut DeviceBuf,
        _sp: usize,
        _t: usize,
        _nh: usize,
        _nkv: usize,
        _hd: usize,
        _bt: usize,
        _ms: usize,
        _ss: usize,
        _stc: usize,
        _ib: bool,
        _s: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    pub fn qsa_gqa_dev(
        _q: &DeviceBuf,
        _g: &DeviceBuf,
        _kc: Option<&DeviceBuf>,
        _ks: Option<&DeviceBuf>,
        _vc: Option<&DeviceBuf>,
        _vs: Option<&DeviceBuf>,
        _kb: Option<&DeviceBuf>,
        _vb: Option<&DeviceBuf>,
        _pa: &mut DeviceBuf,
        _pm: &mut DeviceBuf,
        _pl: &mut DeviceBuf,
        _o: &mut DeviceBuf,
        _sp: usize,
        _t: usize,
        _nh: usize,
        _nkv: usize,
        _hd: usize,
        _ms: usize,
        _ib: bool,
        _s: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qsa_prep_and_kv_append_pos_dev(
        _q_gate: &DeviceBuf,
        _k_raw: &DeviceBuf,
        _v_raw: &DeviceBuf,
        _q_norm_w: &DeviceBuf,
        _k_norm_w: &DeviceBuf,
        _q_out: &mut DeviceBuf,
        _gate_out: &mut DeviceBuf,
        _kv_k_codes: Option<&mut DeviceBuf>,
        _kv_k_scales: Option<&mut DeviceBuf>,
        _kv_v_codes: Option<&mut DeviceBuf>,
        _kv_v_scales: Option<&mut DeviceBuf>,
        _kv_k_bf16: Option<&mut DeviceBuf>,
        _kv_v_bf16: Option<&mut DeviceBuf>,
        _start_pos_dev: &DeviceBuf,
        _t: usize,
        _nh: usize,
        _nkv: usize,
        _head_dim: usize,
        _rotary_dim: usize,
        _rope_theta: f64,
        _eps: f32,
        _is_bf16: bool,
        _stream: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError::Unavailable)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qsa_gqa_pos_dev(
        _q_in: &DeviceBuf,
        _gate_in: &DeviceBuf,
        _kv_k_codes: Option<&DeviceBuf>,
        _kv_k_scales: Option<&DeviceBuf>,
        _kv_v_codes: Option<&DeviceBuf>,
        _kv_v_scales: Option<&DeviceBuf>,
        _kv_k_bf16: Option<&DeviceBuf>,
        _kv_v_bf16: Option<&DeviceBuf>,
        _partial_acc: &mut DeviceBuf,
        _partial_m: &mut DeviceBuf,
        _partial_l: &mut DeviceBuf,
        _out: &mut DeviceBuf,
        _start_pos_dev: &DeviceBuf,
        _t: usize,
        _nh: usize,
        _nkv: usize,
        _head_dim: usize,
        _fixed_splits: usize,
        _is_bf16: bool,
        _stream: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError::Unavailable)
    }
    pub fn gdn_conv1d_silu_dev(
        _q: &DeviceBuf,
        _cs: &mut DeviceBuf,
        _cw: &DeviceBuf,
        _qa: &mut DeviceBuf,
        _t: usize,
        _qd: usize,
        _s: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_recurrence_gated_norm_dev(
        _qa: &DeviceBuf,
        _a: &DeviceBuf,
        _b: &DeviceBuf,
        _z: &DeviceBuf,
        _al: &DeviceBuf,
        _dt: &DeviceBuf,
        _nw: &DeviceBuf,
        _st: &mut DeviceBuf,
        _o: &mut DeviceBuf,
        _t: usize,
        _nk: usize,
        _nv: usize,
        _dk: usize,
        _dv: usize,
        _e: f32,
        _s: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_recurrence_gated_norm_exact_dev(
        _qa: &DeviceBuf,
        _a: &DeviceBuf,
        _b: &DeviceBuf,
        _z: &DeviceBuf,
        _al: &DeviceBuf,
        _dt: &DeviceBuf,
        _nw: &DeviceBuf,
        _st: &mut DeviceBuf,
        _o: &mut DeviceBuf,
        _t: usize,
        _nk: usize,
        _nv: usize,
        _dk: usize,
        _dv: usize,
        _e: f32,
        _s: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    pub fn gdn_conv1d_silu_ro_dev(
        _q: &DeviceBuf,
        _cs: &DeviceBuf,
        _cw: &DeviceBuf,
        _qa: &mut DeviceBuf,
        _t: usize,
        _qd: usize,
        _s: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_recurrence_gated_norm_verify_ro_dev(
        _qa: &DeviceBuf,
        _a: &DeviceBuf,
        _b: &DeviceBuf,
        _z: &DeviceBuf,
        _al: &DeviceBuf,
        _dt: &DeviceBuf,
        _nw: &DeviceBuf,
        _st: &DeviceBuf,
        _o: &mut DeviceBuf,
        _t: usize,
        _nk: usize,
        _nv: usize,
        _dk: usize,
        _dv: usize,
        _e: f32,
        _s: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_recurrence_commit_dev(
        _qa: &DeviceBuf,
        _a: &DeviceBuf,
        _b: &DeviceBuf,
        _al: &DeviceBuf,
        _dt: &DeviceBuf,
        _st: &mut DeviceBuf,
        _t: usize,
        _nk: usize,
        _nv: usize,
        _dk: usize,
        _dv: usize,
        _s: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    pub fn hello_inplace(_buf: &mut [f32]) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_f32_host(
        _a: &[f32],
        _b: &[f32],
        _c: &mut [f32],
        _m: usize,
        _n: usize,
        _k: usize,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn linear_int8_row_dev_async(
        _a: &DeviceBuf,
        _w: &DeviceBuf,
        _so: usize,
        _c: &mut DeviceBuf,
        _m: usize,
        _n: usize,
        _k: usize,
        _s: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn linear_int8_row_fused4_dev_async(
        _a_dev: &DeviceBuf,
        _w0: (&DeviceBuf, usize, &mut DeviceBuf, usize),
        _w1: (&DeviceBuf, usize, &mut DeviceBuf, usize),
        _w2: (&DeviceBuf, usize, &mut DeviceBuf, usize),
        _w3: Option<(&DeviceBuf, usize, &mut DeviceBuf, usize)>,
        _m: usize,
        _k: usize,
        _stream: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError::Unavailable)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lm_head_int8_row_argmax_top5_dev(
        _a_dev: &DeviceBuf,
        _weight_blob_dev: &DeviceBuf,
        _scales_byte_offset: usize,
        _scratch_dev: &mut DeviceBuf,
        _out_ids_dev: &mut DeviceBuf,
        _out_lps_dev: &mut DeviceBuf,
        _m: usize,
        _vocab_size: usize,
        _k: usize,
        _stream: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    #[allow(clippy::too_many_arguments)]
    pub fn linear_fp8_row_dev_async(
        _a: &DeviceBuf,
        _w: &DeviceBuf,
        _so: usize,
        _c: &mut DeviceBuf,
        _m: usize,
        _n: usize,
        _k: usize,
        _s: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    #[allow(clippy::too_many_arguments)]
    pub fn hc_mix_fp8_row_dev(
        _hi: &DeviceBuf,
        _hn: &DeviceBuf,
        _md: &DeviceBuf,
        _mds: usize,
        _mu: &DeviceBuf,
        _mus: usize,
        _n: &mut DeviceBuf,
        _gd: &mut DeviceBuf,
        _gu: &mut DeviceBuf,
        _mo: &mut DeviceBuf,
        _t: usize,
        _hc: usize,
        _h: usize,
        _lr: usize,
        _eps: f32,
        _s: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    #[allow(clippy::too_many_arguments)]
    pub fn hc_mix_fp8_row_offset_dev(
        _hi: &DeviceBuf,
        _off: usize,
        _hn: &DeviceBuf,
        _md: &DeviceBuf,
        _mds: usize,
        _mu: &DeviceBuf,
        _mus: usize,
        _n: &mut DeviceBuf,
        _gd: &mut DeviceBuf,
        _gu: &mut DeviceBuf,
        _mo: &mut DeviceBuf,
        _t: usize,
        _hc: usize,
        _h: usize,
        _lr: usize,
        _eps: f32,
        _s: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    #[allow(clippy::too_many_arguments)]
    pub fn hc_combine_fp8_row_dev(
        _hi: &DeviceBuf,
        _n: &DeviceBuf,
        _bo: &DeviceBuf,
        _bi: &DeviceBuf,
        _bis: usize,
        _o: &mut DeviceBuf,
        _t: usize,
        _hc: usize,
        _h: usize,
        _s: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    #[allow(clippy::too_many_arguments)]
    pub fn shared_add_hc_combine_fp8_row_dev(
        _hi: &DeviceBuf,
        _n: &DeviceBuf,
        _bo: &DeviceBuf,
        _sd: &DeviceBuf,
        _sg: &DeviceBuf,
        _bi: &DeviceBuf,
        _bis: usize,
        _o: &mut DeviceBuf,
        _t: usize,
        _hc: usize,
        _h: usize,
        _s: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    pub fn hc_combine_and_mix_fp8_row_offset_dev(
        _hyper_io_dev: &mut DeviceBuf,
        _hyper_elem_offset: usize,
        _normed_io_dev: &mut DeviceBuf,
        _block_out_dev: &DeviceBuf,
        _attn_inject_blob_dev: &DeviceBuf,
        _attn_inject_scales_off: usize,
        _next_hc_norm_bf16_dev: &DeviceBuf,
        _mix_down_blob_dev: &DeviceBuf,
        _mix_down_scales_off: usize,
        _mix_up_blob_dev: &DeviceBuf,
        _mix_up_scales_off: usize,
        _gate_down_dev: &mut DeviceBuf,
        _gate_up_dev: &mut DeviceBuf,
        _mixed_out_dev: &mut DeviceBuf,
        _mlp_inject: Option<(&DeviceBuf, usize, &mut DeviceBuf, usize)>,
        _t: usize,
        _hc_count: usize,
        _hidden: usize,
        _lowrank: usize,
        _eps: f32,
        _stream: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError::Unavailable)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hc_combine_fp8_row_offset_inplace_dev(
        _hi: &mut DeviceBuf,
        _off: usize,
        _n: &DeviceBuf,
        _bo: &DeviceBuf,
        _bi: &DeviceBuf,
        _bis: usize,
        _t: usize,
        _hc: usize,
        _h: usize,
        _s: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    #[allow(clippy::too_many_arguments)]
    pub fn hc_compute_inj_fp8_row_dev(
        _n: &DeviceBuf,
        _bi: &DeviceBuf,
        _bis: usize,
        _out: &mut DeviceBuf,
        _off: usize,
        _t: usize,
        _hc: usize,
        _h: usize,
        _s: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    #[allow(clippy::too_many_arguments)]
    pub fn hc_combine_precomp_inj_fixed_inplace_dev(
        _hi: &mut DeviceBuf,
        _m: &DeviceBuf,
        _si: &DeviceBuf,
        _t: usize,
        _hc: usize,
        _h: usize,
        _s: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    pub fn shared_expert_gate_up_silu_sgate_int8_row_dev(
        _x: &DeviceBuf,
        _g: &DeviceBuf,
        _gs: usize,
        _u: &DeviceBuf,
        _us: usize,
        _sg: &DeviceBuf,
        _sgs: usize,
        _mo: &mut DeviceBuf,
        _so: &mut DeviceBuf,
        _t: usize,
        _inter: usize,
        _h: usize,
        _s: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }

    pub fn linear_bf16_w_dev_async(
        _a: &DeviceBuf,
        _b: &DeviceBuf,
        _c: &mut DeviceBuf,
        _m: usize,
        _n: usize,
        _k: usize,
        _s: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    pub fn linear_bf16_w_dev(
        _a_dev: &DeviceBuf,
        _b_bf16_dev: &DeviceBuf,
        _c_dev: &mut DeviceBuf,
        _m: usize,
        _n: usize,
        _k: usize,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    pub fn gemma_rmsnorm_host(
        _x: &[f32],
        _w: &[f32],
        _out: &mut [f32],
        _rows: usize,
        _dim: usize,
        _eps: f32,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    pub fn silu_mul_host(_gate: &[f32], _up: &[f32], _out: &mut [f32]) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    #[allow(clippy::too_many_arguments)]
    pub fn w4a4_expert_host(
        _act_codes: &[u8],
        _act_scales: &[u8],
        _w_codes: &[u8],
        _w_scales_tiled: &[u8],
        _out: &mut [f32],
        _n: usize,
        _k16: usize,
        _alpha: f32,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    pub fn nvfp4_mma_tile_test_host(
        _wc: &[u8],
        _ws: &[u8],
        _xc: &[u8],
        _xs: &[u8],
        _out: &mut [f32],
        _alpha: f32,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    #[allow(clippy::too_many_arguments)]
    pub fn nvfp4_grouped_gemm_dev(
        _ac: &DeviceBuf,
        _as: &DeviceBuf,
        _g: &DeviceBuf,
        _t: &DeviceBuf,
        _nt: usize,
        _o: &mut DeviceBuf,
        _n: usize,
        _k16: usize,
        _oc: usize,
        _s: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    #[allow(clippy::too_many_arguments)]
    pub fn nvfp4_quant_grouped_act_dev(
        _x: &DeviceBuf,
        _idx: &DeviceBuf,
        _sc: &DeviceBuf,
        _ac: &mut DeviceBuf,
        _as: &mut DeviceBuf,
        _np: usize,
        _k16: usize,
        _s: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    #[allow(clippy::too_many_arguments)]
    pub fn nvfp4_silu_mul_quant_dev(
        _g: &DeviceBuf,
        _u: &DeviceBuf,
        _sc: &DeviceBuf,
        _mc: &mut DeviceBuf,
        _ms: &mut DeviceBuf,
        _np: usize,
        _k16: usize,
        _s: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    pub fn hc_mix_bf16_dev(
        _hi: &DeviceBuf,
        _hn: &DeviceBuf,
        _md: &DeviceBuf,
        _mu: &DeviceBuf,
        _nd: &mut DeviceBuf,
        _gd: &mut DeviceBuf,
        _gu: &mut DeviceBuf,
        _mo: &mut DeviceBuf,
        _t: usize,
        _hc: usize,
        _h: usize,
        _lr: usize,
        _eps: f32,
        _s: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    #[allow(clippy::too_many_arguments)]
    pub fn hc_combine_bf16_dev(
        _hi: &DeviceBuf,
        _nd: &DeviceBuf,
        _bo: &DeviceBuf,
        _bi: &DeviceBuf,
        _inj: &mut DeviceBuf,
        _o: &mut DeviceBuf,
        _t: usize,
        _hc: usize,
        _h: usize,
        _s: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    pub fn moe_weighted_reduce_dev(
        _d: &DeviceBuf,
        _sl: &DeviceBuf,
        _w: &DeviceBuf,
        _o: &mut DeviceBuf,
        _nt: usize,
        _tk: usize,
        _h: usize,
        _s: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn nvfp4_silu_mul_quant_range_dev(
        _g: &DeviceBuf,
        _u: &DeviceBuf,
        _sc: &DeviceBuf,
        _mc: &mut DeviceBuf,
        _ms: &mut DeviceBuf,
        _off: usize,
        _np: usize,
        _k16: usize,
        _s: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn nvfp4_grouped_gemm_meta_ptr(
        _ac: &DeviceBuf,
        _as: &DeviceBuf,
        _g: *const c_void,
        _t: *const c_void,
        _nt: usize,
        _o: &mut DeviceBuf,
        _n: usize,
        _k16: usize,
        _oc: usize,
        _s: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn nvfp4_quant_grouped_act_meta_ptr(
        _x: &DeviceBuf,
        _idx: *const u32,
        _sc: *const f32,
        _ac: &mut DeviceBuf,
        _as: &mut DeviceBuf,
        _np: usize,
        _k16: usize,
        _s: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn nvfp4_silu_mul_quant_range_meta_ptr(
        _g: &DeviceBuf,
        _u: &DeviceBuf,
        _sc: *const f32,
        _mc: &mut DeviceBuf,
        _ms: &mut DeviceBuf,
        _off: usize,
        _np: usize,
        _k16: usize,
        _s: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe_weighted_reduce_meta_ptr(
        _d: &DeviceBuf,
        _sl: *const u32,
        _w: *const f32,
        _o: &mut DeviceBuf,
        _nt: usize,
        _tk: usize,
        _h: usize,
        _s: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn nvfp4_fused_gate_up_silu_quant_decode_meta_ptr(
        _agc: &DeviceBuf,
        _ags: &DeviceBuf,
        _auc: &DeviceBuf,
        _aus: &DeviceBuf,
        _g: *const c_void,
        _t: *const c_void,
        _nt: usize,
        _ds: *const f32,
        _mc: &mut DeviceBuf,
        _ms: &mut DeviceBuf,
        _i: usize,
        _k: usize,
        _oc: usize,
        _s: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn nvfp4_grouped_gemm_decode_direct_meta_ptr(
        _ac: &DeviceBuf,
        _as: &DeviceBuf,
        _g: *const c_void,
        _t: *const c_void,
        _nt: usize,
        _o: &mut DeviceBuf,
        _n: usize,
        _k: usize,
        _oc: usize,
        _s: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn nvfp4_fused_gate_up_silu_quant_prefill_64x64_meta_ptr(
        _ac: &DeviceBuf,
        _as: &DeviceBuf,
        _g: *const c_void,
        _t: *const c_void,
        _nt: usize,
        _ds: *const f32,
        _mc: &mut DeviceBuf,
        _ms: &mut DeviceBuf,
        _i: usize,
        _k: usize,
        _oc: usize,
        _s: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn nvfp4_grouped_gemm_prefill_128x64_meta_ptr(
        _ac: &DeviceBuf,
        _as: &DeviceBuf,
        _g: *const c_void,
        _t: *const c_void,
        _nt: usize,
        _o: &mut DeviceBuf,
        _n: usize,
        _k: usize,
        _oc: usize,
        _s: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn nvfp4_fused_gate_up_silu_quant_prefill_meta_ptr(
        _ac: &DeviceBuf,
        _as: &DeviceBuf,
        _g: *const c_void,
        _t: *const c_void,
        _nt: usize,
        _ds: *const f32,
        _mc: &mut DeviceBuf,
        _ms: &mut DeviceBuf,
        _i: usize,
        _k: usize,
        _oc: usize,
        _s: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    #[allow(clippy::too_many_arguments)]
    pub fn grouped_gemma_rmsnorm_bf16w_dev(
        _h: &DeviceBuf,
        _n: &DeviceBuf,
        _o: &mut DeviceBuf,
        _t: usize,
        _hc: usize,
        _hid: usize,
        _eps: f32,
        _s: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    pub fn f32_to_bf16_slice_dev(
        _s: &DeviceBuf,
        _d: &mut DeviceBuf,
        _o: usize,
        _c: usize,
        _st: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    pub fn bf16_to_f32_slice_dev(
        _s: &DeviceBuf,
        _o: usize,
        _d: &mut DeviceBuf,
        _c: usize,
        _st: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    pub fn moe_init_from_shared_dev(
        _sd: &DeviceBuf,
        _sg: &DeviceBuf,
        _dst: &mut DeviceBuf,
        _to: usize,
        _nt: usize,
        _h: usize,
        _st: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe_csr_add_pairs_meta_ptr(
        _do: &DeviceBuf,
        _at: *const u32,
        _to: *const u32,
        _tp: *const u32,
        _tw: *const f32,
        _mo: &mut DeviceBuf,
        _nat: usize,
        _h: usize,
        _st: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    pub unsafe fn moe_scatter_add_pairs_meta_ptr(
        _do: &DeviceBuf,
        _pti: *const u32,
        _pw: *const f32,
        _mo: &mut DeviceBuf,
        _np: usize,
        _h: usize,
        _st: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn nvfp4_grouped_gemm_prefill_bm32_meta_ptr(
        _ac: &DeviceBuf,
        _as: &DeviceBuf,
        _g: *const c_void,
        _t: *const c_void,
        _nt: usize,
        _o: &mut DeviceBuf,
        _n: usize,
        _k: usize,
        _oc: usize,
        _s: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    pub fn silu_mul_dev(
        _g: &DeviceBuf,
        _u: &DeviceBuf,
        _o: &mut DeviceBuf,
        _n: usize,
        _s: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    pub fn embed_repeat_hc_dev(
        _e: &DeviceBuf,
        _h: &mut DeviceBuf,
        _t: usize,
        _hc: usize,
        _hd: usize,
        _s: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    pub fn shared_expert_add_dev(
        _m: &mut DeviceBuf,
        _sd: &DeviceBuf,
        _sg: &DeviceBuf,
        _t: usize,
        _h: usize,
        _s: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    #[allow(clippy::too_many_arguments)]
    pub fn shared_expert_gate_up_silu_sgate_dev(
        _x: &DeviceBuf,
        _gw: &DeviceBuf,
        _uw: &DeviceBuf,
        _sw: &DeviceBuf,
        _m: &mut DeviceBuf,
        _so: &mut DeviceBuf,
        _t: usize,
        _i: usize,
        _h: usize,
        _s: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    #[allow(clippy::too_many_arguments)]
    pub fn shared_add_hc_combine_bf16_dev(
        _hi: &DeviceBuf,
        _nd: &DeviceBuf,
        _bo: &mut DeviceBuf,
        _sd: &DeviceBuf,
        _sg: &DeviceBuf,
        _bi: &DeviceBuf,
        _inj: &mut DeviceBuf,
        _o: &mut DeviceBuf,
        _t: usize,
        _hc: usize,
        _h: usize,
        _s: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    #[allow(clippy::too_many_arguments)]
    pub fn pinned_host_device_ptr(_buf: &PinnedBuf) -> Result<*const u8, CudaError> {
        Err(CudaError(-1))
    }
    #[allow(clippy::too_many_arguments)]
    pub fn vram_ptrs_patch_dev(
        _vram_ptrs_dev: &DeviceBuf,
        _batch: &VramPtrPatchBatch,
        _stream: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_plan_tiered_hits_dev(
        _routed_ids_dev: &DeviceBuf,
        _vram_ptrs_dev: &DeviceBuf,
        _vram_ptrs_byte_off: usize,
        _expert_meta_dev: &DeviceBuf,
        _expert_meta_byte_off: usize,
        _offs: &Nvfp4SlotOffsets,
        _seq_dev: &mut DeviceBuf,
        _seq_byte_off: usize,
        _status_mapped: &mut MappedPinnedBuf,
        _status_byte_off: usize,
        _num_groups_out: &mut DeviceBuf,
        _num_pairs_out: &mut DeviceBuf,
        _gate_up_descs: &mut DeviceBuf,
        _down_descs: &mut DeviceBuf,
        _pair_tok_idx: &mut DeviceBuf,
        _pair_gate_in_scale: &mut DeviceBuf,
        _pair_up_in_scale: &mut DeviceBuf,
        _pair_down_in_scale: &mut DeviceBuf,
        _tok_pair_slots: &mut DeviceBuf,
        _num_tokens: usize,
        _top_k: usize,
        _num_experts: usize,
        _stream: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_plan_tiered_misses_dev(
        _routed_ids_dev: &DeviceBuf,
        _vram_ptrs_dev: &DeviceBuf,
        _vram_ptrs_byte_off: usize,
        _expert_meta_dev: &DeviceBuf,
        _expert_meta_byte_off: usize,
        _offs: &Nvfp4SlotOffsets,
        _hit_pairs_offset: usize,
        _num_groups_out: &mut DeviceBuf,
        _num_pairs_out: &mut DeviceBuf,
        _gate_up_descs: &mut DeviceBuf,
        _down_descs: &mut DeviceBuf,
        _pair_tok_idx: &mut DeviceBuf,
        _pair_gate_in_scale: &mut DeviceBuf,
        _pair_up_in_scale: &mut DeviceBuf,
        _pair_down_in_scale: &mut DeviceBuf,
        _tok_pair_slots: &mut DeviceBuf,
        _num_tokens: usize,
        _top_k: usize,
        _num_experts: usize,
        _stream: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn nvfp4_grouped_gemm_decode_direct_indirect_off_dev(
        _act_codes: &DeviceBuf,
        _act_scales: &DeviceBuf,
        _groups: &DeviceBuf,
        _num_groups_dev: &DeviceBuf,
        _out: &mut DeviceBuf,
        _out_elem_offset: usize,
        _max_groups: usize,
        _n: usize,
        _k16: usize,
        _out_cols: usize,
        _stream: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }

    pub fn moe_plan_decode_dev(
        _routed_ids_dev: &DeviceBuf,
        _expert_ptrs_dev: &DeviceBuf,
        _expert_ptrs_byte_off: usize,
        _expert_meta_dev: &DeviceBuf,
        _expert_meta_byte_off: usize,
        _offs: &Nvfp4SlotOffsets,
        _hit_counts_dev: Option<(&mut DeviceBuf, usize)>,
        _num_groups_out: &mut DeviceBuf,
        _num_pairs_out: &mut DeviceBuf,
        _gate_up_descs: &mut DeviceBuf,
        _down_descs: &mut DeviceBuf,
        _pair_tok_idx: &mut DeviceBuf,
        _pair_gate_in_scale: &mut DeviceBuf,
        _pair_up_in_scale: &mut DeviceBuf,
        _pair_down_in_scale: &mut DeviceBuf,
        _tok_pair_slots: &mut DeviceBuf,
        _num_tokens: usize,
        _top_k: usize,
        _num_experts: usize,
        _stream: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    pub fn nvfp4_quant_grouped_act_single_indirect_dev(
        _x_tok: &DeviceBuf,
        _pair_tok_idx: &DeviceBuf,
        _pair_gate_in_scale: &DeviceBuf,
        _num_pairs_dev: &DeviceBuf,
        _gate_codes: &mut DeviceBuf,
        _gate_scales: &mut DeviceBuf,
        _max_pairs: usize,
        _k16: usize,
        _stream: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }

    pub fn nvfp4_quant_grouped_act_pair_indirect_dev(
        _x_tok: &DeviceBuf,
        _pair_tok_idx: &DeviceBuf,
        _pair_gate_in_scale: &DeviceBuf,
        _pair_up_in_scale: &DeviceBuf,
        _num_pairs_dev: &DeviceBuf,
        _gate_codes: &mut DeviceBuf,
        _gate_scales: &mut DeviceBuf,
        _up_codes: &mut DeviceBuf,
        _up_scales: &mut DeviceBuf,
        _max_pairs: usize,
        _k16: usize,
        _stream: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    #[allow(clippy::too_many_arguments)]
    pub fn nvfp4_fused_gate_up_silu_quant_decode_indirect_dev(
        _act_gate_codes: &DeviceBuf,
        _act_gate_scales: &DeviceBuf,
        _act_up_codes: &DeviceBuf,
        _act_up_scales: &DeviceBuf,
        _groups: &DeviceBuf,
        _num_groups_dev: &DeviceBuf,
        _pair_down_scale: &DeviceBuf,
        _mid_codes: &mut DeviceBuf,
        _mid_scales: &mut DeviceBuf,
        _max_groups: usize,
        _inter: usize,
        _k16_in: usize,
        _out_cols_in: usize,
        _stream: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    #[allow(clippy::too_many_arguments)]
    pub fn nvfp4_grouped_gemm_decode_direct_indirect_dev(
        _act_codes: &DeviceBuf,
        _act_scales: &DeviceBuf,
        _groups: &DeviceBuf,
        _num_groups_dev: &DeviceBuf,
        _out: &mut DeviceBuf,
        _max_groups: usize,
        _n: usize,
        _k16: usize,
        _out_cols: usize,
        _stream: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    #[allow(clippy::too_many_arguments)]
    pub fn moe_weighted_reduce_indirect_dev(
        _down_out: &DeviceBuf,
        _tok_pair_slots: &DeviceBuf,
        _tok_weights: &DeviceBuf,
        _cpu_y_miss_dev_ptr: *const f32,
        _mlp_out: &mut DeviceBuf,
        _num_tokens: usize,
        _top_k: usize,
        _hidden: usize,
        _stream: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    pub fn router_topk_softmax_dev(
        _l: &DeviceBuf,
        _oi: &mut DeviceBuf,
        _ow: &mut DeviceBuf,
        _t: usize,
        _ne: usize,
        _tk: usize,
        _n: bool,
        _s: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    #[allow(clippy::too_many_arguments)]
    pub fn router_topk_softmax_mapped_dev(
        _logits_dev: &DeviceBuf,
        _out_ids: &mut MappedPinnedBuf,
        _out_weights: &mut MappedPinnedBuf,
        _t: usize,
        _num_experts: usize,
        _top_k: usize,
        _norm_topk_prob: bool,
        _stream: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    pub fn argmax_top5_dev(
        _l: &DeviceBuf,
        _sc: &mut DeviceBuf,
        _oi: &mut DeviceBuf,
        _ol: &mut DeviceBuf,
        _v: usize,
        _s: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    #[allow(clippy::too_many_arguments)]
    pub fn hc_mix_bf16_offset_dev(
        _hi: &DeviceBuf,
        _off: usize,
        _hn: &DeviceBuf,
        _md: &DeviceBuf,
        _mu: &DeviceBuf,
        _nd: &mut DeviceBuf,
        _gd: &mut DeviceBuf,
        _gu: &mut DeviceBuf,
        _mo: &mut DeviceBuf,
        _t: usize,
        _hc: usize,
        _h: usize,
        _lr: usize,
        _eps: f32,
        _s: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    #[allow(clippy::too_many_arguments)]
    pub fn ple_gate_dev(
        _k: &DeviceBuf,
        _v: &DeviceBuf,
        _h: &DeviceBuf,
        _nk: &DeviceBuf,
        _nq: &DeviceBuf,
        _nc: &DeviceBuf,
        _g: &mut DeviceBuf,
        _ci: &mut DeviceBuf,
        _t: usize,
        _hc: usize,
        _hs: usize,
        _e: f32,
        _s: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
    #[allow(clippy::too_many_arguments)]
    pub fn ple_dilated_conv_dev(
        _cs: &mut DeviceBuf,
        _ci: &DeviceBuf,
        _cw: &DeviceBuf,
        _g: &DeviceBuf,
        _or: &DeviceBuf,
        _o: &mut DeviceBuf,
        _t: usize,
        _ch: usize,
        _kl: usize,
        _d: usize,
        _sl: usize,
        _s: &CudaStream,
    ) -> Result<(), CudaError> {
        Err(CudaError(-1))
    }
}

pub use cuda::{
    CudaGraphExec, alloc_bytes, alloc_pinned_bytes, alloc_pinned_mapped_bytes,
    alloc_pinned_mapped_cached_bytes, alloc_pinned_thp_bytes, alloc_pinned_wc_bytes,
    register_prefaulted_thp,
    argmax_top5_dev, argmax_top5_row_dev, bf16_to_f32_slice_dev, copy_d2d_async, copy_d2h_async,
    copy_h2d_async, copy_mapped_to_dev, create_event, create_stream, download_bytes, download_f32, embed_repeat_hc_dev,
    event_query, event_record, f32_to_bf16_slice_dev, gdn_conv1d_silu_dev, gdn_conv1d_silu_ro_dev,
    gdn_conv1d_silu_row_dev, gdn_recurrence_commit_dev, gdn_recurrence_gated_norm_dev,
    gdn_recurrence_gated_norm_exact_dev, gdn_recurrence_gated_norm_row_dev,
    gdn_recurrence_gated_norm_verify_ro_dev, gemm_f32_host, gemma_rmsnorm_dev, gemma_rmsnorm_host,
    graph_launch, grouped_gemma_rmsnorm_bf16w_dev, hc_add_broadcast_dev,
    hc_combine_and_mix_fp8_row_offset_dev, hc_combine_bf16_dev, hc_combine_fp8_row_dev,
    hc_combine_fp8_row_offset_inplace_dev, hc_combine_precomp_inj_fixed_inplace_dev,
    hc_compute_inj_fp8_row_dev, hc_mix_bf16_dev, hc_mix_bf16_offset_dev, hc_mix_fp8_row_dev,
    hc_mix_fp8_row_offset_dev, hello_inplace, linear_bf16_w_dev, linear_bf16_w_dev_async,
    linear_fp8_row_dev_async, linear_int8_row_dev_async, linear_int8_row_fused4_dev_async,
    lm_head_int8_row_argmax_top5_dev, mem_get_info, memset_zero_async, moe_csr_add_pairs_meta_ptr,
    moe_fixed_to_f32_slice_dev, moe_init_from_shared_dev, moe_plan_decode_dev,
    moe_plan_tiered_hits_dev, moe_plan_tiered_misses_dev,
    moe_scatter_add_pairs_meta_ptr, moe_weighted_reduce_dev, moe_weighted_reduce_indirect_dev,
    moe_weighted_reduce_meta_ptr, nvfp4_fused_gate_up_silu_quant_decode_indirect_dev,
    nvfp4_fused_gate_up_silu_quant_decode_meta_ptr,
    nvfp4_fused_gate_up_silu_quant_prefill_64x64_meta_ptr,
    nvfp4_fused_gate_up_silu_quant_prefill_meta_ptr, nvfp4_grouped_gemm_decode_direct_indirect_dev,
    nvfp4_grouped_gemm_decode_direct_indirect_off_dev, vram_ptrs_patch_dev,
    nvfp4_grouped_gemm_decode_direct_meta_ptr, nvfp4_grouped_gemm_dev, nvfp4_grouped_gemm_meta_ptr,
    nvfp4_grouped_gemm_prefill_128x64_meta_ptr, nvfp4_grouped_gemm_prefill_bm32_meta_ptr,
    nvfp4_mma_tile_test_host, nvfp4_quant_grouped_act_dev, nvfp4_quant_grouped_act_meta_ptr,
    nvfp4_quant_grouped_act_pair_indirect_dev, nvfp4_quant_grouped_act_single_indirect_dev, nvfp4_silu_mul_quant_dev,
    nvfp4_silu_mul_quant_range_dev, nvfp4_silu_mul_quant_range_meta_ptr, pinned_host_device_ptr,
    ple_dilated_conv_dev, ple_dilated_conv_row_dev, ple_dilated_conv_step_dev, ple_gate_dev,
    qsa_gqa_dev, qsa_gqa_pos_dev, qsa_gqa_row_dev, qsa_gqa_sparse_prefill_dev,
    qsa_indexer_prep_and_append_dev, qsa_prep_and_kv_append_dev, qsa_prep_and_kv_append_pos_dev,
    qsa_prep_and_kv_append_row_dev, router_topk_softmax_dev, router_topk_softmax_mapped_dev,
    shared_add_hc_combine_bf16_dev, shared_add_hc_combine_fp8_row_dev, shared_expert_add_dev,
    shared_expert_gate_up_silu_sgate_dev, shared_expert_gate_up_silu_sgate_int8_row_dev,
    silu_mul_dev, silu_mul_host, stream_begin_capture, stream_end_capture_instantiate, stream_sync,
    stream_sync_poll, stream_wait_event, sync, upload_bytes, upload_f32, w4a4_expert_host,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hello_kernel_runs_on_5080() {
        if !has_cuda() {
            let mut buf = vec![1.0f32; 8];
            assert_eq!(hello_inplace(&mut buf), Err(CudaError(-1)));
            return;
        }
        let mut buf: Vec<f32> = (0..1024).map(|i| i as f32).collect();
        hello_inplace(&mut buf).expect("hello sm_120 kernel failed");
        for (i, &v) in buf.iter().enumerate() {
            assert_eq!(v, (i as f32) * 2.0 + 1.0, "mismatch at {i}");
        }
    }

    #[test]
    fn device_buf_roundtrip_and_page_lock() {
        if !has_cuda() {
            assert!(alloc_bytes(64).is_err());
            return;
        }
        let src: Vec<f32> = (0..256).map(|i| i as f32 * 0.25 - 10.0).collect();
        let dev = upload_f32(&src).expect("upload_f32");
        assert_eq!(dev.len_bytes(), src.len() * 4);
        let mut dst = vec![0.0f32; src.len()];
        download_f32(&dev, &mut dst).expect("download_f32");
        assert_eq!(src, dst);
        sync().expect("cuda sync");

        let host = vec![0x42u8; 64 * 1024];
        page_lock(&host).expect("page_lock");
        page_unlock(&host).expect("page_unlock");
    }

    #[test]
    fn pinned_buf_async_roundtrip() {
        if !has_cuda() {
            assert!(alloc_pinned_bytes(64).is_err());
            assert!(create_stream().is_err());
            assert!(create_event().is_err());
            return;
        }
        let n = 4 * 1024 * 1024;
        let mut h_src = alloc_pinned_bytes(n).expect("alloc_pinned_bytes src");
        let mut h_dst = alloc_pinned_bytes(n).expect("alloc_pinned_bytes dst");
        for (i, b) in h_src.as_mut_slice().iter_mut().enumerate() {
            *b = ((i * 31 + 7) & 0xFF) as u8;
        }
        let mut dev = alloc_bytes(n).expect("alloc_bytes");
        let s_copy = create_stream().expect("create_stream copy");
        let s_read = create_stream().expect("create_stream read");
        let ev = create_event().expect("create_event");

        copy_h2d_async(&mut dev, 0, h_src.as_slice(), &s_copy).expect("h2d_async");
        event_record(&ev, &s_copy).expect("event_record");
        stream_wait_event(&s_read, &ev).expect("stream_wait_event");
        copy_d2h_async(&dev, 0, h_dst.as_mut_slice(), &s_read).expect("d2h_async");
        stream_sync(&s_read).expect("stream_sync");
        assert_eq!(h_src.as_slice(), h_dst.as_slice());
    }

    #[test]
    fn mem_get_info_reports_vram_and_oom_helper() {
        assert!(CudaError(2).is_oom());
        assert!(!CudaError(0).is_oom());
        assert!(!CudaError(1).is_oom());
        if !has_cuda() {
            assert_eq!(mem_get_info(), Err(CudaError(-1)));
            return;
        }
        let (free, total) = mem_get_info().expect("mem_get_info");
        assert!(free > 0, "expected positive free VRAM, got {free}");
        assert!(free <= total, "expected free ({free}) <= total ({total})");
        assert!(
            total >= 1024 * 1024 * 1024,
            "expected >= 1 GiB total VRAM, got {total}"
        );
    }
}
