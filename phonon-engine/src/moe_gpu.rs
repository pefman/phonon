//! Persistent GPU MoE workspace and token-by-expert grouped NVFP4 forward pass (v0.3.0).
//!
//! Eliminates v0.2.0's per-projection cudaMalloc/cudaFree and pageable H2D transfers:
//! - Allocates 2 VRAM expert staging slots + 2 cudaMallocHost pinned host staging slots once at load.
//! - Groups T * top_k token-expert assignments by expert_id so prefill transfers each unique expert
//!   at most once per layer.
//! - Overlaps host->pinned memcpy, async PCIe H2D (copy_stream), and sm_120a NVFP4 grouped MMA
//!   compute (compute_stream) via double-buffered CUDA events.

use std::collections::BTreeMap;

use phonon_kernels::{
    alloc_bytes, alloc_pinned_bytes, alloc_pinned_wc_bytes, copy_d2h_async, copy_h2d_async, create_event, create_stream,
    event_record, moe_weighted_reduce_dev, nvfp4_grouped_gemm_dev, nvfp4_quant_grouped_act_dev,
    nvfp4_silu_mul_quant_dev, stream_sync, stream_wait_event, CudaEvent, CudaStream, DeviceBuf,
    Nvfp4GroupDesc, Nvfp4TileWork, PinnedBuf,
};

use crate::loader::EngineWeights;
use crate::{EngineError, EngineResult};

/// One unique active expert bucket within a token chunk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertBucket {
    pub expert_id: u32,
    /// Starting pair index in the grouped pair arrays.
    pub x_offset: u32,
    /// Number of tokens routed to this expert in this chunk.
    pub m_e: u32,
}

/// Result of grouping T * top_k routed assignments by expert_id.
#[derive(Debug, Clone)]
pub struct GroupedRouting {
    pub buckets: Vec<ExpertBucket>,
    /// Length T * top_k: pair_idx -> source token index in 0..T.
    pub pair_tok_idx: Vec<u32>,
    /// Length T * top_k: tok * top_k + slot -> grouped pair_idx (for deterministic 8-slot reduce).
    pub tok_pair_slots: Vec<u32>,
}

/// Group routed (token, slot) -> expert_id assignments into contiguous per-expert buckets.
pub fn build_expert_buckets(
    routed_ids: &[u32],
    num_tokens: usize,
    top_k: usize,
) -> GroupedRouting {
    assert_eq!(routed_ids.len(), num_tokens * top_k);
    let mut by_expert: BTreeMap<u32, Vec<(u32, usize)>> = BTreeMap::new();
    for tok in 0..num_tokens {
        for slot in 0..top_k {
            let eid = routed_ids[tok * top_k + slot];
            by_expert
                .entry(eid)
                .or_default()
                .push((tok as u32, tok * top_k + slot));
        }
    }

    let total_pairs = num_tokens * top_k;
    let mut buckets = Vec::with_capacity(by_expert.len());
    let mut pair_tok_idx = vec![0u32; total_pairs];
    let mut tok_pair_slots = vec![0u32; total_pairs];

    let mut cursor = 0u32;
    for (eid, entries) in by_expert {
        let start = cursor;
        for (tok, tok_slot_idx) in entries {
            pair_tok_idx[cursor as usize] = tok;
            tok_pair_slots[tok_slot_idx] = cursor;
            cursor += 1;
        }
        buckets.push(ExpertBucket {
            expert_id: eid,
            x_offset: start,
            m_e: cursor - start,
        });
    }

    GroupedRouting {
        buckets,
        pair_tok_idx,
        tok_pair_slots,
    }
}

/// Build flat CTA tile work items for nvfp4_grouped_gemm_dev (BM_N = 64, BN_M = 8).
pub fn build_tile_work(buckets: &[ExpertBucket], n: usize) -> Vec<Nvfp4TileWork> {
    let n_tiles = n.div_ceil(64) as u16;
    let mut tiles = Vec::new();
    for (gi, b) in buckets.iter().enumerate() {
        let m_tiles = (b.m_e as usize).div_ceil(8) as u16;
        for nt in 0..n_tiles {
            for mt in 0..m_tiles {
                tiles.push(Nvfp4TileWork {
                    group_idx: gi as u16,
                    n_tile: nt,
                    m_tile: mt,
                    _pad: 0,
                });
            }
        }
    }
    tiles
}

/// Byte layout of one expert inside a contiguous staging slot.
#[derive(Debug, Clone, Copy)]
pub struct ExpertSlotLayout {
    pub gate_codes_off: usize,
    pub gate_scales_off: usize,
    pub up_codes_off: usize,
    pub up_scales_off: usize,
    pub down_codes_off: usize,
    pub down_scales_off: usize,
    pub stride_bytes: usize,
}

impl ExpertSlotLayout {
    pub fn for_dims(hidden: usize, inter: usize) -> Self {
        let align16 = |x: usize| x.div_ceil(16) * 16;
        let k16_in = hidden / 16;
        let k16_mid = inter / 16;
        let out_cols_in = k16_in.div_ceil(4) * 4;
        let out_cols_mid = k16_mid.div_ceil(4) * 4;

        let gc_len = inter * k16_in * 8;
        let gs_len = inter.div_ceil(128) * 128 * out_cols_in;
        let dc_len = hidden * k16_mid * 8;
        let ds_len = hidden.div_ceil(128) * 128 * out_cols_mid;

        let gate_codes_off = 0;
        let gate_scales_off = align16(gate_codes_off + gc_len);
        let up_codes_off = align16(gate_scales_off + gs_len);
        let up_scales_off = align16(up_codes_off + gc_len);
        let down_codes_off = align16(up_scales_off + gs_len);
        let down_scales_off = align16(down_codes_off + dc_len);
        let stride_bytes = align16(down_scales_off + ds_len);

        Self {
            gate_codes_off,
            gate_scales_off,
            up_codes_off,
            up_scales_off,
            down_codes_off,
            down_scales_off,
            stride_bytes,
        }
    }
}

/// Persistent GPU + pinned-RAM workspace for grouped NVFP4 MoE layers.

/// Lightweight persistent thread pool for parallel mmap -> pinned-RAM expert copies.
/// Zero external dependencies and zero per-call allocations.
struct CopyJob {
    src: *const u8,
    dst: *mut u8,
    len: usize,
}
unsafe impl Send for CopyJob {}
unsafe impl Sync for CopyJob {}

struct CopyPoolState {
    epoch: u64,
    shutdown: bool,
    jobs: Vec<CopyJob>,
    remaining: usize,
}

struct CopyPool {
    num_threads: usize,
    shared: std::sync::Arc<(std::sync::Mutex<CopyPoolState>, std::sync::Condvar, std::sync::Condvar)>,
    workers: Vec<std::thread::JoinHandle<()>>,
}

impl CopyPool {
    fn new(num_threads: usize) -> Self {
        let n = num_threads.max(1);
        let shared = std::sync::Arc::new((
            std::sync::Mutex::new(CopyPoolState {
                epoch: 0,
                shutdown: false,
                jobs: Vec::new(),
                remaining: 0,
            }),
            std::sync::Condvar::new(), // wake workers
            std::sync::Condvar::new(), // wake caller
        ));
        let mut workers = Vec::with_capacity(n);
        for tid in 0..n {
            let sh = std::sync::Arc::clone(&shared);
            workers.push(std::thread::spawn(move || {
                let mut seen_epoch = 0u64;
                loop {
                    let (jobs_ptr, jobs_len, epoch) = {
                        let mut st = sh.0.lock().unwrap();
                        while !st.shutdown && st.epoch == seen_epoch {
                            st = sh.1.wait(st).unwrap();
                        }
                        if st.shutdown {
                            return;
                        }
                        (st.jobs.as_ptr(), st.jobs.len(), st.epoch)
                    };
                    seen_epoch = epoch;
                    // Copy disjoint slice range assigned to this worker
                    let start = tid * jobs_len / n;
                    let end = (tid + 1) * jobs_len / n;
                    for i in start..end {
                        unsafe {
                            let j = &*jobs_ptr.add(i);
                            std::ptr::copy_nonoverlapping(j.src, j.dst, j.len);
                        }
                    }
                    let mut st = sh.0.lock().unwrap();
                    st.remaining -= 1;
                    if st.remaining == 0 {
                        sh.2.notify_one();
                    }
                }
            }));
        }
        Self { num_threads: n, shared, workers }
    }

    fn execute(&self, jobs: Vec<CopyJob>) {
        if jobs.is_empty() {
            return;
        }
        if self.num_threads <= 1 || jobs.len() <= 1 {
            for j in &jobs {
                unsafe { std::ptr::copy_nonoverlapping(j.src, j.dst, j.len); }
            }
            return;
        }
        let mut st = self.shared.0.lock().unwrap();
        st.jobs = jobs;
        st.remaining = self.num_threads;
        st.epoch += 1;
        self.shared.1.notify_all();
        while st.remaining > 0 {
            st = self.shared.2.wait(st).unwrap();
        }
        st.jobs.clear();
    }
}

impl Drop for CopyPool {
    fn drop(&mut self) {
        {
            let mut st = self.shared.0.lock().unwrap();
            st.shutdown = true;
            self.shared.1.notify_all();
        }
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

pub struct MoeWorkspace {
    hidden: usize,
    inter: usize,
    top_k: usize,
    max_chunk_tokens: usize,
    slot_experts: usize,
    layout: ExpertSlotLayout,

    // Double-buffered expert weight staging (2 slots)
    vram_slots: [DeviceBuf; 2],
    pinned_slots: [PinnedBuf; 2],
    copy_stream: CudaStream,
    compute_stream: CudaStream,
    h2d_done: [CudaEvent; 2],
    compute_done: [CudaEvent; 2],

    // Persistent VRAM activation / intermediate / output / metadata scratch
    x_tok_dev: DeviceBuf,
    mlp_out_dev: DeviceBuf,
    pair_tok_idx_dev: DeviceBuf,
    pair_gate_scale_dev: DeviceBuf,
    pair_up_scale_dev: DeviceBuf,
    pair_down_scale_dev: DeviceBuf,
    tok_pair_slots_dev: DeviceBuf,
    tok_weights_dev: DeviceBuf,

    act_gate_codes_dev: DeviceBuf,
    act_gate_scales_dev: DeviceBuf,
    act_up_codes_dev: DeviceBuf,
    act_up_scales_dev: DeviceBuf,
    gate_out_dev: DeviceBuf,
    up_out_dev: DeviceBuf,
    mid_codes_dev: DeviceBuf,
    mid_scales_dev: DeviceBuf,
    down_out_dev: DeviceBuf,

    groups_gate_dev: DeviceBuf,
    groups_up_dev: DeviceBuf,
    groups_down_dev: DeviceBuf,
    tiles_inter_dev: DeviceBuf,
    tiles_hidden_dev: DeviceBuf,

    // Small pinned host buffer for mlp_in / mlp_out / metadata
    pinned_io: PinnedBuf,
    copy_pool: CopyPool,
}

impl MoeWorkspace {
    /// Allocate all persistent VRAM and pinned host buffers once at Engine::load.
    pub fn new(
        hidden: usize,
        inter: usize,
        top_k: usize,
        max_chunk_tokens: usize,
        slot_experts: usize,
    ) -> EngineResult<Self> {
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        let layout = ExpertSlotLayout::for_dims(hidden, inter);
        let slot_bytes = slot_experts * layout.stride_bytes;
        let max_pairs = max_chunk_tokens * top_k;
        let k16_in = hidden / 16;
        let k16_mid = inter / 16;

        let vram_slots = [
            alloc_bytes(slot_bytes).map_err(map_err)?,
            alloc_bytes(slot_bytes).map_err(map_err)?,
        ];
        let pinned_slots = [
            alloc_pinned_wc_bytes(slot_bytes).map_err(map_err)?,
            alloc_pinned_wc_bytes(slot_bytes).map_err(map_err)?,
        ];
        let copy_stream = create_stream().map_err(map_err)?;
        let compute_stream = create_stream().map_err(map_err)?;
        let h2d_done = [
            create_event().map_err(map_err)?,
            create_event().map_err(map_err)?,
        ];
        let compute_done = [
            create_event().map_err(map_err)?,
            create_event().map_err(map_err)?,
        ];

        let max_tiles_inter = slot_experts * inter.div_ceil(64) * max_chunk_tokens.div_ceil(8).max(1);
        let max_tiles_hidden = slot_experts * hidden.div_ceil(64) * max_chunk_tokens.div_ceil(8).max(1);

        let x_tok_dev = alloc_bytes(max_chunk_tokens * hidden * 4).map_err(map_err)?;
        let mlp_out_dev = alloc_bytes(max_chunk_tokens * hidden * 4).map_err(map_err)?;
        let pair_tok_idx_dev = alloc_bytes(max_pairs * 4).map_err(map_err)?;
        let pair_gate_scale_dev = alloc_bytes(max_pairs * 4).map_err(map_err)?;
        let pair_up_scale_dev = alloc_bytes(max_pairs * 4).map_err(map_err)?;
        let pair_down_scale_dev = alloc_bytes(max_pairs * 4).map_err(map_err)?;
        let tok_pair_slots_dev = alloc_bytes(max_pairs * 4).map_err(map_err)?;
        let tok_weights_dev = alloc_bytes(max_pairs * 4).map_err(map_err)?;

        let act_gate_codes_dev = alloc_bytes(max_pairs * k16_in * 8).map_err(map_err)?;
        let act_gate_scales_dev = alloc_bytes(max_pairs * k16_in).map_err(map_err)?;
        let act_up_codes_dev = alloc_bytes(max_pairs * k16_in * 8).map_err(map_err)?;
        let act_up_scales_dev = alloc_bytes(max_pairs * k16_in).map_err(map_err)?;
        let gate_out_dev = alloc_bytes(max_pairs * inter * 4).map_err(map_err)?;
        let up_out_dev = alloc_bytes(max_pairs * inter * 4).map_err(map_err)?;
        let mid_codes_dev = alloc_bytes(max_pairs * k16_mid * 8).map_err(map_err)?;
        let mid_scales_dev = alloc_bytes(max_pairs * k16_mid).map_err(map_err)?;
        let down_out_dev = alloc_bytes(max_pairs * hidden * 4).map_err(map_err)?;

        let desc_size = std::mem::size_of::<Nvfp4GroupDesc>();
        let tile_size = std::mem::size_of::<Nvfp4TileWork>();
        let groups_gate_dev = alloc_bytes(slot_experts * desc_size).map_err(map_err)?;
        let groups_up_dev = alloc_bytes(slot_experts * desc_size).map_err(map_err)?;
        let groups_down_dev = alloc_bytes(slot_experts * desc_size).map_err(map_err)?;
        let tiles_inter_dev = alloc_bytes(max_tiles_inter.max(1024) * tile_size).map_err(map_err)?;
        let tiles_hidden_dev = alloc_bytes(max_tiles_hidden.max(1024) * tile_size).map_err(map_err)?;

        let pinned_io = alloc_pinned_bytes(max_chunk_tokens * hidden * 4).map_err(map_err)?;
        let copy_threads = std::env::var("PHONON_COPY_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(4);
        let copy_pool = CopyPool::new(copy_threads);

        Ok(Self {
            hidden,
            inter,
            top_k,
            max_chunk_tokens,
            slot_experts,
            layout,
            vram_slots,
            pinned_slots,
            copy_stream,
            compute_stream,
            h2d_done,
            compute_done,
            x_tok_dev,
            mlp_out_dev,
            pair_tok_idx_dev,
            pair_gate_scale_dev,
            pair_up_scale_dev,
            pair_down_scale_dev,
            tok_pair_slots_dev,
            tok_weights_dev,
            act_gate_codes_dev,
            act_gate_scales_dev,
            act_up_codes_dev,
            act_up_scales_dev,
            gate_out_dev,
            up_out_dev,
            mid_codes_dev,
            mid_scales_dev,
            down_out_dev,
            groups_gate_dev,
            groups_up_dev,
            groups_down_dev,
            tiles_inter_dev,
            tiles_hidden_dev,
            pinned_io,
            copy_pool,
        })
    }

    /// Execute one routed W4A4 MoE layer for num_tokens tokens (T=1 decode or T>1 prefill).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_layer(
        &mut self,
        weights: &EngineWeights,
        layer_idx: usize,
        mlp_in: &[f32],
        routed_ids: &[u32],
        routed_weights: &[f32],
        num_tokens: usize,
    ) -> EngineResult<Vec<f32>> {
        let mut full_out = vec![0.0f32; num_tokens * self.hidden];
        let mut tok_start = 0;
        while tok_start < num_tokens {
            let chunk_t = (num_tokens - tok_start).min(self.max_chunk_tokens);
            let in_slice = &mlp_in[tok_start * self.hidden..(tok_start + chunk_t) * self.hidden];
            let id_slice = &routed_ids[tok_start * self.top_k..(tok_start + chunk_t) * self.top_k];
            let w_slice = &routed_weights[tok_start * self.top_k..(tok_start + chunk_t) * self.top_k];
            let out_slice = &mut full_out[tok_start * self.hidden..(tok_start + chunk_t) * self.hidden];
            self.forward_chunk(weights, layer_idx, in_slice, id_slice, w_slice, chunk_t, out_slice)?;
            tok_start += chunk_t;
        }
        Ok(full_out)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_chunk(
        &mut self,
        weights: &EngineWeights,
        layer_idx: usize,
        mlp_in: &[f32],
        routed_ids: &[u32],
        routed_weights: &[f32],
        t: usize,
        out: &mut [f32],
    ) -> EngineResult<()> {
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        let routing = build_expert_buckets(routed_ids, t, self.top_k);
        let total_pairs = t * self.top_k;
        let k16_in = self.hidden / 16;
        let k16_mid = self.inter / 16;
        let out_cols_in = k16_in.div_ceil(4) * 4;
        let out_cols_mid = k16_mid.div_ceil(4) * 4;

        // Build per-pair input scales on host (tiny: 8 * T floats)
        let mut gate_in_scales = vec![0.0f32; total_pairs];
        let mut up_in_scales = vec![0.0f32; total_pairs];
        let mut down_in_scales = vec![0.0f32; total_pairs];
        let mut all_gate_up_same = true;

        for b in &routing.buckets {
            let erec = weights.expert_record(layer_idx, b.expert_id as usize).ok_or_else(|| {
                EngineError::Invalid(format!("missing expert ({layer_idx}, {})", b.expert_id))
            })?;
            if (erec.gate.input_scale - erec.up.input_scale).abs() != 0.0 {
                all_gate_up_same = false;
            }
            for p in b.x_offset as usize..(b.x_offset + b.m_e) as usize {
                gate_in_scales[p] = erec.gate.input_scale;
                up_in_scales[p] = erec.up.input_scale;
                down_in_scales[p] = erec.down.input_scale;
            }
        }

        // Upload x_tok + routing metadata on compute_stream
        let in_bytes = unsafe {
            std::slice::from_raw_parts(mlp_in.as_ptr() as *const u8, std::mem::size_of_val(mlp_in))
        };
        self.pinned_io.as_mut_slice()[..in_bytes.len()].copy_from_slice(in_bytes);
        copy_h2d_async(
            &mut self.x_tok_dev,
            0,
            &self.pinned_io.as_slice()[..in_bytes.len()],
            &self.compute_stream,
        )
        .map_err(map_err)?;

        let as_bytes_u32 = |s: &[u32]| unsafe {
            std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s))
        };
        let as_bytes_f32 = |s: &[f32]| unsafe {
            std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s))
        };

        copy_h2d_async(&mut self.pair_tok_idx_dev, 0, as_bytes_u32(&routing.pair_tok_idx), &self.compute_stream).map_err(map_err)?;
        copy_h2d_async(&mut self.pair_gate_scale_dev, 0, as_bytes_f32(&gate_in_scales), &self.compute_stream).map_err(map_err)?;
        if !all_gate_up_same {
            copy_h2d_async(&mut self.pair_up_scale_dev, 0, as_bytes_f32(&up_in_scales), &self.compute_stream).map_err(map_err)?;
        }
        copy_h2d_async(&mut self.pair_down_scale_dev, 0, as_bytes_f32(&down_in_scales), &self.compute_stream).map_err(map_err)?;
        copy_h2d_async(&mut self.tok_pair_slots_dev, 0, as_bytes_u32(&routing.tok_pair_slots), &self.compute_stream).map_err(map_err)?;
        copy_h2d_async(&mut self.tok_weights_dev, 0, as_bytes_f32(routed_weights), &self.compute_stream).map_err(map_err)?;

        // Quantize input activations once on GPU for all pairs in this chunk
        nvfp4_quant_grouped_act_dev(
            &self.x_tok_dev,
            &self.pair_tok_idx_dev,
            &self.pair_gate_scale_dev,
            &mut self.act_gate_codes_dev,
            &mut self.act_gate_scales_dev,
            total_pairs,
            k16_in,
            &self.compute_stream,
        )
        .map_err(map_err)?;
        if !all_gate_up_same {
            nvfp4_quant_grouped_act_dev(
                &self.x_tok_dev,
                &self.pair_tok_idx_dev,
                &self.pair_up_scale_dev,
                &mut self.act_up_codes_dev,
                &mut self.act_up_scales_dev,
                total_pairs,
                k16_in,
                &self.compute_stream,
            )
            .map_err(map_err)?;
        }

        // Choose expert chunk size: 4 experts per slot for decode (overlaps 2 slots for 8 experts),
        // up to self.slot_experts for prefill.
        let chunk_experts = if routing.buckets.len() <= 8 {
            4.min(self.slot_experts)
        } else {
            self.slot_experts
        };

        let mut slot_used = [false, false];
        for (chunk_idx, bucket_chunk) in routing.buckets.chunks(chunk_experts).enumerate() {
            let s = chunk_idx & 1;

            // Wait until previous compute using slot s has finished before overwriting pinned_slots[s] / vram_slots[s].
            if slot_used[s] {
                stream_wait_event(&self.copy_stream, &self.compute_done[s]).map_err(map_err)?;
                stream_sync(&self.compute_stream).map_err(map_err)?;
            }

            // 1. Copy this chunk's experts from mmap -> pinned_slots[s]
            let n_exp = bucket_chunk.len();
            let stride = self.layout.stride_bytes;
            let pinned_bytes = &mut self.pinned_slots[s].as_mut_slice()[..n_exp * stride];

            let mut gate_descs = Vec::with_capacity(n_exp);
            let mut up_descs = Vec::with_capacity(n_exp);
            let mut down_descs = Vec::with_capacity(n_exp);
            let mut jobs = Vec::with_capacity(n_exp * 6);
            let vram_base = self.vram_slots[s].as_ptr() as *const u8;
            let pinned_ptr = pinned_bytes.as_mut_ptr();

            for (ei, b) in bucket_chunk.iter().enumerate() {
                let erec = weights.expert_record(layer_idx, b.expert_id as usize).ok_or_else(|| {
                    EngineError::Invalid(format!("missing expert ({layer_idx}, {})", b.expert_id))
                })?;
                let (gc, gs) = weights.expert_slices(&erec.gate)?;
                let (uc, us) = weights.expert_slices(&erec.up)?;
                let (dc, ds) = weights.expert_slices(&erec.down)?;

                let base = ei * stride;
                unsafe {
                    jobs.push(CopyJob { src: gc.as_ptr(), dst: pinned_ptr.add(base + self.layout.gate_codes_off), len: gc.len() });
                    jobs.push(CopyJob { src: gs.as_ptr(), dst: pinned_ptr.add(base + self.layout.gate_scales_off), len: gs.len() });
                    jobs.push(CopyJob { src: uc.as_ptr(), dst: pinned_ptr.add(base + self.layout.up_codes_off), len: uc.len() });
                    jobs.push(CopyJob { src: us.as_ptr(), dst: pinned_ptr.add(base + self.layout.up_scales_off), len: us.len() });
                    jobs.push(CopyJob { src: dc.as_ptr(), dst: pinned_ptr.add(base + self.layout.down_codes_off), len: dc.len() });
                    jobs.push(CopyJob { src: ds.as_ptr(), dst: pinned_ptr.add(base + self.layout.down_scales_off), len: ds.len() });
                }

                unsafe {
                    let e_ptr = vram_base.add(base);
                    gate_descs.push(Nvfp4GroupDesc {
                        w_codes: e_ptr.add(self.layout.gate_codes_off),
                        w_scales: e_ptr.add(self.layout.gate_scales_off),
                        x_offset: b.x_offset,
                        m_e: b.m_e,
                        alpha: erec.gate.input_scale * erec.gate.scale2,
                        _pad: 0,
                    });
                    up_descs.push(Nvfp4GroupDesc {
                        w_codes: e_ptr.add(self.layout.up_codes_off),
                        w_scales: e_ptr.add(self.layout.up_scales_off),
                        x_offset: b.x_offset,
                        m_e: b.m_e,
                        alpha: erec.up.input_scale * erec.up.scale2,
                        _pad: 0,
                    });
                    down_descs.push(Nvfp4GroupDesc {
                        w_codes: e_ptr.add(self.layout.down_codes_off),
                        w_scales: e_ptr.add(self.layout.down_scales_off),
                        x_offset: b.x_offset,
                        m_e: b.m_e,
                        alpha: erec.down.input_scale * erec.down.scale2,
                        _pad: 0,
                    });
                }
            }

            self.copy_pool.execute(jobs);

            // 2. Async H2D of expert weights on copy_stream -> vram_slots[s]
            copy_h2d_async(
                &mut self.vram_slots[s],
                0,
                &self.pinned_slots[s].as_slice()[..n_exp * stride],
                &self.copy_stream,
            )
            .map_err(map_err)?;
            event_record(&self.h2d_done[s], &self.copy_stream).map_err(map_err)?;

            // 3. Build tile work and wait for H2D on compute_stream
            let tiles_inter = build_tile_work(bucket_chunk, self.inter);
            let tiles_hidden = build_tile_work(bucket_chunk, self.hidden);

            stream_wait_event(&self.compute_stream, &self.h2d_done[s]).map_err(map_err)?;

            let as_bytes_desc = |d: &[Nvfp4GroupDesc]| unsafe {
                std::slice::from_raw_parts(d.as_ptr() as *const u8, std::mem::size_of_val(d))
            };
            let as_bytes_tile = |tw: &[Nvfp4TileWork]| unsafe {
                std::slice::from_raw_parts(tw.as_ptr() as *const u8, std::mem::size_of_val(tw))
            };

            copy_h2d_async(&mut self.groups_gate_dev, 0, as_bytes_desc(&gate_descs), &self.compute_stream).map_err(map_err)?;
            copy_h2d_async(&mut self.groups_up_dev, 0, as_bytes_desc(&up_descs), &self.compute_stream).map_err(map_err)?;
            copy_h2d_async(&mut self.groups_down_dev, 0, as_bytes_desc(&down_descs), &self.compute_stream).map_err(map_err)?;
            copy_h2d_async(&mut self.tiles_inter_dev, 0, as_bytes_tile(&tiles_inter), &self.compute_stream).map_err(map_err)?;
            copy_h2d_async(&mut self.tiles_hidden_dev, 0, as_bytes_tile(&tiles_hidden), &self.compute_stream).map_err(map_err)?;

            // Gate grouped GEMM
            nvfp4_grouped_gemm_dev(
                &self.act_gate_codes_dev,
                &self.act_gate_scales_dev,
                &self.groups_gate_dev,
                &self.tiles_inter_dev,
                tiles_inter.len(),
                &mut self.gate_out_dev,
                self.inter,
                k16_in,
                out_cols_in,
                &self.compute_stream,
            )
            .map_err(map_err)?;

            // Up grouped GEMM
            let (up_c, up_s) = if all_gate_up_same {
                (&self.act_gate_codes_dev, &self.act_gate_scales_dev)
            } else {
                (&self.act_up_codes_dev, &self.act_up_scales_dev)
            };
            nvfp4_grouped_gemm_dev(
                up_c,
                up_s,
                &self.groups_up_dev,
                &self.tiles_inter_dev,
                tiles_inter.len(),
                &mut self.up_out_dev,
                self.inter,
                k16_in,
                out_cols_in,
                &self.compute_stream,
            )
            .map_err(map_err)?;

            // Fused SiLU(gate)*up + NVFP4 quant for the pairs belonging to this chunk
            // (We run on all total_pairs or only the chunk's contiguous slice; since buckets are contiguous,
            // pair range is [first_off .. last_end) — running over total_pairs only once after all gate/up
            // would require waiting for all chunks, so here we run on the chunk's contiguous pair slice!)
            // For simplicity and zero pointer-offset boilerplate, quantize all pairs once? Wait: gate_out_dev
            // has only this chunk's pairs populated so far, so we can run silu_mul_quant on all pairs
            // right before down_gemm — unpopulated pairs are never read by this chunk's down_gemm!
            nvfp4_silu_mul_quant_dev(
                &self.gate_out_dev,
                &self.up_out_dev,
                &self.pair_down_scale_dev,
                &mut self.mid_codes_dev,
                &mut self.mid_scales_dev,
                total_pairs,
                k16_mid,
                &self.compute_stream,
            )
            .map_err(map_err)?;

            // Down grouped GEMM
            nvfp4_grouped_gemm_dev(
                &self.mid_codes_dev,
                &self.mid_scales_dev,
                &self.groups_down_dev,
                &self.tiles_hidden_dev,
                tiles_hidden.len(),
                &mut self.down_out_dev,
                self.hidden,
                k16_mid,
                out_cols_mid,
                &self.compute_stream,
            )
            .map_err(map_err)?;

            event_record(&self.compute_done[s], &self.compute_stream).map_err(map_err)?;
            slot_used[s] = true;
        }

        // Deterministic 8-slot weighted reduction into mlp_out_dev [t, hidden]
        moe_weighted_reduce_dev(
            &self.down_out_dev,
            &self.tok_pair_slots_dev,
            &self.tok_weights_dev,
            &mut self.mlp_out_dev,
            t,
            self.top_k,
            self.hidden,
            &self.compute_stream,
        )
        .map_err(map_err)?;

        // Single async D2H copy of mlp_out
        let out_bytes_len = t * self.hidden * 4;
        copy_d2h_async(
            &self.mlp_out_dev,
            0,
            &mut self.pinned_io.as_mut_slice()[..out_bytes_len],
            &self.compute_stream,
        )
        .map_err(map_err)?;
        stream_sync(&self.compute_stream).map_err(map_err)?;

        let out_f32 = unsafe {
            std::slice::from_raw_parts(self.pinned_io.as_ptr() as *const f32, t * self.hidden)
        };
        out.copy_from_slice(out_f32);
        Ok(())
    }
}
