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
    CudaEvent, CudaStream, DeviceBuf, MappedPinnedBuf, Nvfp4GateUpDesc, Nvfp4GroupDesc,
    Nvfp4TileWork, PinnedBuf, alloc_bytes, alloc_pinned_bytes, alloc_pinned_mapped_bytes, alloc_pinned_mapped_cached_bytes, Nvfp4ExpertMeta, Nvfp4SlotOffsets, TieredPlanStatus,
    alloc_pinned_wc_bytes, copy_d2h_async, copy_h2d_async, copy_mapped_to_dev, create_event, create_stream,
    event_record, moe_weighted_reduce_dev, moe_weighted_reduce_meta_ptr,
    nvfp4_fused_gate_up_silu_quant_decode_meta_ptr,
    nvfp4_fused_gate_up_silu_quant_prefill_64x64_meta_ptr,
    nvfp4_fused_gate_up_silu_quant_prefill_meta_ptr, nvfp4_grouped_gemm_decode_direct_meta_ptr,
    nvfp4_grouped_gemm_dev, nvfp4_grouped_gemm_meta_ptr,
    nvfp4_grouped_gemm_prefill_128x64_meta_ptr, nvfp4_grouped_gemm_prefill_bm32_meta_ptr,
    nvfp4_quant_grouped_act_dev, nvfp4_quant_grouped_act_meta_ptr, nvfp4_silu_mul_quant_dev,
    nvfp4_silu_mul_quant_range_meta_ptr, stream_sync, stream_wait_event,
};

use crate::expert_pool::{ExpertLoc, ExpertPool, LruTransfer};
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
pub fn build_expert_buckets(routed_ids: &[u32], num_tokens: usize, top_k: usize) -> GroupedRouting {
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

/// Build flat CTA tile work items with custom (bm_n, bn_m) tile strides.
pub fn build_tile_work_stride(
    buckets: &[ExpertBucket],
    n: usize,
    bm_n: usize,
    bn_m: usize,
) -> Vec<Nvfp4TileWork> {
    let n_tiles = n.div_ceil(bm_n) as u16;
    let mut tiles = Vec::new();
    for (gi, b) in buckets.iter().enumerate() {
        let m_tiles = (b.m_e as usize).div_ceil(bn_m) as u16;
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

        // Contiguous gate|up layout matching Phonon format v1 on-disk order:
        // gate_codes, up_codes, gate_scales, up_scales, down_codes, down_scales.
        let gate_codes_off = 0;
        let up_codes_off = align16(gate_codes_off + gc_len);
        let gate_scales_off = align16(up_codes_off + gc_len);
        let up_scales_off = align16(gate_scales_off + gs_len);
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
    shared: std::sync::Arc<(
        std::sync::Mutex<CopyPoolState>,
        std::sync::Condvar,
        std::sync::Condvar,
    )>,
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
        Self {
            num_threads: n,
            shared,
            workers,
        }
    }

    fn execute(&self, jobs: Vec<CopyJob>) {
        if jobs.is_empty() {
            return;
        }
        if self.num_threads <= 1 || jobs.len() <= 1 {
            for j in &jobs {
                unsafe {
                    std::ptr::copy_nonoverlapping(j.src, j.dst, j.len);
                }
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
    lru_h2d_done: CudaEvent,
    compute_done: [CudaEvent; 2],
    // Side stream for the tiered hit planner so it overlaps the shared expert
    // instead of delaying it on the compute stream.
    plan_stream: CudaStream,
    plan_fork_ev: CudaEvent,
    plan_done_ev: CudaEvent,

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
    pinned_meta: MappedPinnedBuf,
    meta_dev: DeviceBuf,
    copy_pool: CopyPool,
    // Tiny device-side planning buffers for zero-sync decode/verify (T <= 8, max 64 pairs/groups).
    plan_num_groups_dev: DeviceBuf,
    plan_num_pairs_dev: DeviceBuf,
    plan_gate_up_descs_dev: DeviceBuf,
    // Tiered zero-sync per-layer sequence counter (VRAM) + cached mapped host status [64].
    tiered_seq_dev: DeviceBuf,
    pinned_tiered_status: MappedPinnedBuf,
    tiered_host_seq: [u32; 64],
    /// Cross-layer prefill prefetch state: (target_layer, vram_slot_idx, vec of (expert_id, sub_idx)).
    prefetched: Option<(usize, usize, Vec<(u32, usize)>)>,
    /// Reusable decode/verify scratch buffers (zero per-layer heap allocs on hot path).
    decode_transfers: Vec<LruTransfer>,
    decode_locs: Vec<ExpertLoc>,
    decode_active_ids: Vec<usize>,
    // Pre-allocated scratch buffers for zero-allocation decode/verify hot path (t <= 16).
    scratch_pair_tok_idx: Vec<u32>,
    scratch_tok_pair_slots: Vec<u32>,
    scratch_gate_in_scales: Vec<f32>,
    scratch_up_in_scales: Vec<f32>,
    scratch_down_in_scales: Vec<f32>,
    scratch_gu_descs: Vec<Nvfp4GateUpDesc>,
    scratch_dn_descs: Vec<Nvfp4GroupDesc>,
    scratch_tiles_gu: Vec<Nvfp4TileWork>,
    scratch_tiles_down: Vec<Nvfp4TileWork>,
    split_t1_overlap: bool,
    stats_enabled: bool,
    stats: MoeResidencyStats,
    pub last_stream_experts: u64,
    pub last_vram_experts: u64,
    profile_enabled: bool,
    pub prof_h2d_wait_ms: f64,
    prof_layers: u64,
    pub prof_tokens: u64,
}

struct MoeResidencyStats {
    t1_layers: u64,
    t1_hits: u64,
    t1_promotes: u64,
    tv_layers: u64,
    tv_hits: u64,
    tv_promotes: u64,
    t1_cpu_ns: u64,
    tv_cpu_ns: u64,
    per_layer_promotes: [u64; 64],
}
impl Default for MoeResidencyStats {
    fn default() -> Self {
        Self {
            t1_layers: 0,
            t1_hits: 0,
            t1_promotes: 0,
            tv_layers: 0,
            tv_hits: 0,
            tv_promotes: 0,
            t1_cpu_ns: 0,
            tv_cpu_ns: 0,
            per_layer_promotes: [0; 64],
        }
    }
}

impl Drop for MoeWorkspace {
    fn drop(&mut self) {
        if self.profile_enabled && self.prof_layers > 0 {
            let chunks_2k = self.prof_tokens as f64 / 2048.0;
            let per_2k = if chunks_2k > 0.0 {
                self.prof_h2d_wait_ms / chunks_2k
            } else {
                0.0
            };
            eprintln!(
                "moe-profile: layers={} tokens={} moe_h2d_wait_total={:.2}ms ({:.2}ms per 2K tok)",
                self.prof_layers, self.prof_tokens, self.prof_h2d_wait_ms, per_2k
            );
        }
        if !self.stats_enabled || (self.stats.t1_layers == 0 && self.stats.tv_layers == 0) {
            return;
        }
        let s = &self.stats;
        let t1_tot = s.t1_hits + s.t1_promotes;
        let tv_tot = s.tv_hits + s.tv_promotes;
        let t1_hr = if t1_tot > 0 {
            100.0 * s.t1_hits as f64 / t1_tot as f64
        } else {
            0.0
        };
        let tv_hr = if tv_tot > 0 {
            100.0 * s.tv_hits as f64 / tv_tot as f64
        } else {
            0.0
        };
        let t1_us = if s.t1_layers > 0 {
            s.t1_cpu_ns as f64 / (s.t1_layers as f64 * 1000.0)
        } else {
            0.0
        };
        let tv_us = if s.tv_layers > 0 {
            s.tv_cpu_ns as f64 / (s.tv_layers as f64 * 1000.0)
        } else {
            0.0
        };
        eprintln!(
            "moe_stats: T=1 L={} hit={:.1}% ({}/{}, prom={}, cpu={:.1}us/L) | T>1 L={} hit={:.1}% ({}/{}, prom={}, cpu={:.1}us/L)",
            s.t1_layers,
            t1_hr,
            s.t1_hits,
            t1_tot,
            s.t1_promotes,
            t1_us,
            s.tv_layers,
            tv_hr,
            s.tv_hits,
            tv_tot,
            s.tv_promotes,
            tv_us
        );
    }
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
        let lru_h2d_done = create_event().map_err(map_err)?;
        let plan_stream = create_stream().map_err(map_err)?;
        let plan_fork_ev = create_event().map_err(map_err)?;
        let plan_done_ev = create_event().map_err(map_err)?;
        let compute_done = [
            create_event().map_err(map_err)?,
            create_event().map_err(map_err)?,
        ];

        // Legacy non-dev & unfused-fallback buffers: cap initial allocation at 64 tokens
        // (forward_layer_tiered_dev uses mapped pinned metadata and fused gate+up+SiLU+quant,
        // so this reclaims ~112 MiB VRAM at max_chunk_tokens=2048 for extra VRAM experts).
        let legacy_t = max_chunk_tokens.min(64);
        let legacy_pairs = legacy_t * top_k;
        let max_row_tiles = 256 + legacy_pairs.div_ceil(8);
        let max_tiles_inter = max_row_tiles * inter.div_ceil(64);
        let max_tiles_hidden = max_row_tiles * hidden.div_ceil(64);

        let x_tok_dev = alloc_bytes(legacy_t * hidden * 4).map_err(map_err)?;
        let mlp_out_dev = alloc_bytes(legacy_t * hidden * 4).map_err(map_err)?;
        let pair_tok_idx_dev = alloc_bytes(legacy_pairs * 4).map_err(map_err)?;
        let pair_gate_scale_dev = alloc_bytes(legacy_pairs * 4).map_err(map_err)?;
        let pair_up_scale_dev = alloc_bytes(legacy_pairs * 4).map_err(map_err)?;
        let pair_down_scale_dev = alloc_bytes(legacy_pairs * 4).map_err(map_err)?;
        let tok_pair_slots_dev = alloc_bytes(legacy_pairs * 4).map_err(map_err)?;
        let tok_weights_dev = alloc_bytes(legacy_pairs * 4).map_err(map_err)?;

        let act_gate_codes_dev = alloc_bytes(max_pairs * k16_in * 8).map_err(map_err)?;
        let act_gate_scales_dev = alloc_bytes(max_pairs * k16_in).map_err(map_err)?;
        let act_up_codes_dev = alloc_bytes(legacy_pairs * k16_in * 8).map_err(map_err)?;
        let act_up_scales_dev = alloc_bytes(legacy_pairs * k16_in).map_err(map_err)?;
        let gate_out_dev = alloc_bytes(legacy_pairs * inter * 4).map_err(map_err)?;
        let up_out_dev = alloc_bytes(legacy_pairs * inter * 4).map_err(map_err)?;
        let mid_codes_dev = alloc_bytes(max_pairs * k16_mid * 8).map_err(map_err)?;
        let mid_scales_dev = alloc_bytes(max_pairs * k16_mid).map_err(map_err)?;
        let down_out_dev = alloc_bytes(max_pairs * hidden * 4).map_err(map_err)?;

        let desc_size = std::mem::size_of::<Nvfp4GroupDesc>();
        let tile_size = std::mem::size_of::<Nvfp4TileWork>();
        let max_descs = slot_experts.max(256);
        let groups_gate_dev = alloc_bytes(max_descs * desc_size).map_err(map_err)?;
        let groups_up_dev = alloc_bytes(max_descs * desc_size).map_err(map_err)?;
        let groups_down_dev = alloc_bytes(max_descs * desc_size).map_err(map_err)?;
        let tiles_inter_dev =
            alloc_bytes(max_tiles_inter.max(1024) * tile_size).map_err(map_err)?;
        let tiles_hidden_dev =
            alloc_bytes(max_tiles_hidden.max(1024) * tile_size).map_err(map_err)?;

        let pinned_io = alloc_pinned_bytes(legacy_t * hidden * 4).map_err(map_err)?;
        let pinned_meta = alloc_pinned_mapped_bytes(8 * 1024 * 1024).map_err(map_err)?;
        let meta_dev = alloc_bytes(64 * 1024).map_err(map_err)?;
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
            lru_h2d_done,
            compute_done,
            plan_stream,
            plan_fork_ev,
            plan_done_ev,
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
            pinned_meta,
            meta_dev,
            copy_pool,
            plan_num_groups_dev: alloc_bytes(4).map_err(map_err)?,
            plan_num_pairs_dev: alloc_bytes(4).map_err(map_err)?,
            plan_gate_up_descs_dev: alloc_bytes(64 * std::mem::size_of::<Nvfp4GateUpDesc>())
                .map_err(map_err)?,
            tiered_seq_dev: {
                let zeros = [0u8; 64 * 4];
                phonon_kernels::upload_bytes(&zeros).map_err(map_err)?
            },
            pinned_tiered_status: {
                let mut buf = alloc_pinned_mapped_cached_bytes(
                    64 * std::mem::size_of::<TieredPlanStatus>(),
                )
                .map_err(map_err)?;
                buf.as_mut_slice().fill(0);
                buf
            },
            tiered_host_seq: [0u32; 64],
            prefetched: None,
            decode_transfers: Vec::with_capacity(64),
            decode_locs: Vec::with_capacity(64),
            decode_active_ids: Vec::with_capacity(64),
            scratch_pair_tok_idx: Vec::with_capacity(128),
            scratch_tok_pair_slots: Vec::with_capacity(128),
            scratch_gate_in_scales: Vec::with_capacity(128),
            scratch_up_in_scales: Vec::with_capacity(128),
            scratch_down_in_scales: Vec::with_capacity(128),
            scratch_gu_descs: Vec::with_capacity(64),
            scratch_dn_descs: Vec::with_capacity(64),
            scratch_tiles_gu: Vec::with_capacity(2048),
            scratch_tiles_down: Vec::with_capacity(4096),
            split_t1_overlap: std::env::var("PHONON_SPLIT_T1").ok().as_deref() != Some("0"),
            stats_enabled: std::env::var("PHONON_MOE_STATS").ok().as_deref() == Some("1"),
            stats: MoeResidencyStats::default(),
            last_stream_experts: 0,
            last_vram_experts: 0,
            profile_enabled: std::env::var("PHONON_MOE_PROFILE").ok().as_deref() == Some("1"),
            prof_h2d_wait_ms: 0.0,
            prof_layers: 0,
            prof_tokens: 0,
        })
    }

    /// Execute one routed W4A4 MoE layer for num_tokens tokens (legacy mmap path, no ExpertPool).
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
        self.forward_layer_tiered(
            weights,
            None,
            layer_idx,
            mlp_in,
            routed_ids,
            routed_weights,
            num_tokens,
        )
    }

    /// Execute one routed W4A4 MoE layer using the 3-tier ExpertPool when provided.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_layer_tiered(
        &mut self,
        weights: &EngineWeights,
        pool: Option<&ExpertPool>,
        layer_idx: usize,
        mlp_in: &[f32],
        routed_ids: &[u32],
        routed_weights: &[f32],
        num_tokens: usize,
    ) -> EngineResult<Vec<f32>> {
        let mut full_out = vec![0.0f32; num_tokens * self.hidden];
        let mut tok_start = 0;
        while tok_start < num_tokens {
            let chunk_t = (num_tokens - tok_start).min(self.max_chunk_tokens.min(64));
            let in_slice = &mlp_in[tok_start * self.hidden..(tok_start + chunk_t) * self.hidden];
            let id_slice = &routed_ids[tok_start * self.top_k..(tok_start + chunk_t) * self.top_k];
            let w_slice =
                &routed_weights[tok_start * self.top_k..(tok_start + chunk_t) * self.top_k];
            let out_slice =
                &mut full_out[tok_start * self.hidden..(tok_start + chunk_t) * self.hidden];
            self.forward_chunk(
                weights, pool, layer_idx, in_slice, id_slice, w_slice, chunk_t, out_slice,
            )?;
            tok_start += chunk_t;
        }
        Ok(full_out)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_grouped_gemm_batch(
        &mut self,
        buckets: &[ExpertBucket],
        gate_descs: &[Nvfp4GroupDesc],
        up_descs: &[Nvfp4GroupDesc],
        down_descs: &[Nvfp4GroupDesc],
        total_pairs: usize,
        all_gate_up_same: bool,
    ) -> EngineResult<()> {
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        let k16_in = self.hidden / 16;
        let k16_mid = self.inter / 16;
        let out_cols_in = k16_in.div_ceil(4) * 4;
        let out_cols_mid = k16_mid.div_ceil(4) * 4;

        let tiles_inter = build_tile_work(buckets, self.inter);
        let tiles_hidden = build_tile_work(buckets, self.hidden);

        let as_bytes_desc = |d: &[Nvfp4GroupDesc]| unsafe {
            std::slice::from_raw_parts(d.as_ptr() as *const u8, std::mem::size_of_val(d))
        };
        let as_bytes_tile = |tw: &[Nvfp4TileWork]| unsafe {
            std::slice::from_raw_parts(tw.as_ptr() as *const u8, std::mem::size_of_val(tw))
        };

        copy_h2d_async(
            &mut self.groups_gate_dev,
            0,
            as_bytes_desc(gate_descs),
            &self.compute_stream,
        )
        .map_err(map_err)?;
        copy_h2d_async(
            &mut self.groups_up_dev,
            0,
            as_bytes_desc(up_descs),
            &self.compute_stream,
        )
        .map_err(map_err)?;
        copy_h2d_async(
            &mut self.groups_down_dev,
            0,
            as_bytes_desc(down_descs),
            &self.compute_stream,
        )
        .map_err(map_err)?;
        copy_h2d_async(
            &mut self.tiles_inter_dev,
            0,
            as_bytes_tile(&tiles_inter),
            &self.compute_stream,
        )
        .map_err(map_err)?;
        copy_h2d_async(
            &mut self.tiles_hidden_dev,
            0,
            as_bytes_tile(&tiles_hidden),
            &self.compute_stream,
        )
        .map_err(map_err)?;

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

        Ok(())
    }

    fn build_descs_for_ptrs(
        &self,
        weights: &EngineWeights,
        layer_idx: usize,
        buckets: &[ExpertBucket],
        base_ptrs: &[*const u8],
    ) -> EngineResult<(
        Vec<Nvfp4GroupDesc>,
        Vec<Nvfp4GroupDesc>,
        Vec<Nvfp4GroupDesc>,
    )> {
        let n = buckets.len();
        let mut gate_descs = Vec::with_capacity(n);
        let mut up_descs = Vec::with_capacity(n);
        let mut down_descs = Vec::with_capacity(n);
        for (b, &e_ptr) in buckets.iter().zip(base_ptrs.iter()) {
            let erec = weights
                .expert_record(layer_idx, b.expert_id as usize)
                .ok_or_else(|| {
                    EngineError::Invalid(format!("missing expert ({layer_idx}, {})", b.expert_id))
                })?;
            unsafe {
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
        Ok((gate_descs, up_descs, down_descs))
    }

    /// Zero-allocation descriptor builder directly into scratch_gu_descs and scratch_dn_descs.
    fn fill_gu_dn_descs(
        &mut self,
        weights: &EngineWeights,
        layer_idx: usize,
        buckets: &[ExpertBucket],
        base_ptrs: &[*const u8],
    ) -> EngineResult<()> {
        self.scratch_gu_descs.clear();
        self.scratch_dn_descs.clear();
        let lay = &self.layout;
        for (b, &e_ptr) in buckets.iter().zip(base_ptrs.iter()) {
            let erec = weights
                .expert_record(layer_idx, b.expert_id as usize)
                .ok_or_else(|| {
                    EngineError::Invalid(format!("missing expert ({layer_idx}, {})", b.expert_id))
                })?;
            unsafe {
                self.scratch_gu_descs.push(Nvfp4GateUpDesc {
                    gate_codes: e_ptr.add(lay.gate_codes_off),
                    gate_scales: e_ptr.add(lay.gate_scales_off),
                    up_codes: e_ptr.add(lay.up_codes_off),
                    up_scales: e_ptr.add(lay.up_scales_off),
                    x_offset: b.x_offset,
                    m_e: b.m_e,
                    alpha_gate: erec.gate.input_scale * erec.gate.scale2,
                    alpha_up: erec.up.input_scale * erec.up.scale2,
                });
                self.scratch_dn_descs.push(Nvfp4GroupDesc {
                    w_codes: e_ptr.add(lay.down_codes_off),
                    w_scales: e_ptr.add(lay.down_scales_off),
                    x_offset: b.x_offset,
                    m_e: b.m_e,
                    alpha: erec.down.input_scale * erec.down.scale2,
                    _pad: 0,
                });
            }
        }
        Ok(())
    }

    /// Stage one chunk of PinnedRam / Ssd experts into vram_slots[s] on copy_stream and record h2d_done[s].
    fn enqueue_stream_chunk(
        &mut self,
        weights: &EngineWeights,
        pool: &ExpertPool,
        chunk: &[(ExpertBucket, ExpertLoc)],
        s: usize,
        slot_used: bool,
    ) -> EngineResult<()> {
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        let stride = self.layout.stride_bytes;
        let has_ssd = chunk
            .iter()
            .any(|(_, loc)| matches!(loc, ExpertLoc::Ssd { .. }));

        if slot_used {
            stream_wait_event(&self.copy_stream, &self.compute_done[s]).map_err(map_err)?;
            if has_ssd {
                // Ensure previous H2D from pinned_slots[s] finished before CPU pread overwrites it.
                stream_sync(&self.copy_stream).map_err(map_err)?;
            }
        }

        if has_ssd {
            let file = weights.pack_file().ok_or_else(|| {
                EngineError::Invalid(
                    "SSD expert requires EngineWeights opened from a file path".into(),
                )
            })?;
            let pinned_slice = self.pinned_slots[s].as_mut_slice();
            // Read SSD experts into their slots in pinned_slots[s] (parallel across up to 4 threads if >1 SSD).
            let ssd_indices: Vec<usize> = chunk
                .iter()
                .enumerate()
                .filter_map(|(i, (_, loc))| matches!(loc, ExpertLoc::Ssd { .. }).then_some(i))
                .collect();
            if ssd_indices.len() <= 1 {
                for &ei in &ssd_indices {
                    let (_, loc) = &chunk[ei];
                    pool.read_ssd_expert_into(
                        *loc,
                        file,
                        &mut pinned_slice[ei * stride..(ei + 1) * stride],
                    )?;
                }
            } else {
                let mut err: Option<EngineError> = None;
                let mut results = Vec::with_capacity(ssd_indices.len());
                std::thread::scope(|scope| {
                    let mut handles = Vec::with_capacity(ssd_indices.len());
                    let base_ptr = pinned_slice.as_mut_ptr() as usize;
                    for &ei in &ssd_indices {
                        let loc = chunk[ei].1;
                        handles.push(scope.spawn(move || -> EngineResult<()> {
                            let dst = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (base_ptr + ei * stride) as *mut u8,
                                    stride,
                                )
                            };
                            pool.read_ssd_expert_into(loc, file, dst)
                        }));
                    }
                    for h in handles {
                        results.push(h.join().unwrap_or_else(|_| {
                            Err(EngineError::Invalid("SSD pread worker panicked".into()))
                        }));
                    }
                });
                for r in results {
                    if let Err(e) = r {
                        err = Some(e);
                        break;
                    }
                }
                if let Some(e) = err {
                    return Err(e);
                }
            }
        }

        // Issue direct async H2D for each expert in this chunk:
        // - PinnedRam: zero-copy directly from pool.pinned_slice (0 CPU memcpy!)
        // - Ssd: from pinned_slots[s] just filled by pread
        for (ei, (_, loc)) in chunk.iter().enumerate() {
            let dst_off = ei * stride;
            match *loc {
                ExpertLoc::PinnedRam { slab, byte_off } => {
                    copy_h2d_async(
                        &mut self.vram_slots[s],
                        dst_off,
                        pool.pinned_slice(slab, byte_off),
                        &self.copy_stream,
                    )
                    .map_err(map_err)?;
                }
                ExpertLoc::Ssd { .. } => {
                    copy_h2d_async(
                        &mut self.vram_slots[s],
                        dst_off,
                        &self.pinned_slots[s].as_slice()[dst_off..dst_off + stride],
                        &self.copy_stream,
                    )
                    .map_err(map_err)?;
                }
                ExpertLoc::Vram { .. } => unreachable!("VRAM expert in stream_buckets"),
            }
        }

        event_record(&self.h2d_done[s], &self.copy_stream).map_err(map_err)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_chunk(
        &mut self,
        weights: &EngineWeights,
        pool: Option<&ExpertPool>,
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

        // Build per-pair input scales on host (tiny: 8 * T floats)
        let mut gate_in_scales = vec![0.0f32; total_pairs];
        let mut up_in_scales = vec![0.0f32; total_pairs];
        let mut down_in_scales = vec![0.0f32; total_pairs];
        let mut all_gate_up_same = true;

        for b in &routing.buckets {
            let erec = weights
                .expert_record(layer_idx, b.expert_id as usize)
                .ok_or_else(|| {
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

        copy_h2d_async(
            &mut self.pair_tok_idx_dev,
            0,
            as_bytes_u32(&routing.pair_tok_idx),
            &self.compute_stream,
        )
        .map_err(map_err)?;
        copy_h2d_async(
            &mut self.pair_gate_scale_dev,
            0,
            as_bytes_f32(&gate_in_scales),
            &self.compute_stream,
        )
        .map_err(map_err)?;
        if !all_gate_up_same {
            copy_h2d_async(
                &mut self.pair_up_scale_dev,
                0,
                as_bytes_f32(&up_in_scales),
                &self.compute_stream,
            )
            .map_err(map_err)?;
        }
        copy_h2d_async(
            &mut self.pair_down_scale_dev,
            0,
            as_bytes_f32(&down_in_scales),
            &self.compute_stream,
        )
        .map_err(map_err)?;
        copy_h2d_async(
            &mut self.tok_pair_slots_dev,
            0,
            as_bytes_u32(&routing.tok_pair_slots),
            &self.compute_stream,
        )
        .map_err(map_err)?;
        copy_h2d_async(
            &mut self.tok_weights_dev,
            0,
            as_bytes_f32(routed_weights),
            &self.compute_stream,
        )
        .map_err(map_err)?;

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

        if let Some(pool) = pool {
            // 3-tier mixed dispatch: partition into zero-copy VRAM vs streamed (PinnedRam/Ssd).
            let mut vram_buckets: Vec<ExpertBucket> = Vec::new();
            let mut vram_ptrs: Vec<*const u8> = Vec::new();
            let mut stream_buckets: Vec<(ExpertBucket, ExpertLoc)> = Vec::new();

            for b in routing.buckets {
                let loc = pool.loc(layer_idx, b.expert_id as usize);
                match loc {
                    ExpertLoc::Vram { ptr, .. } => {
                        vram_buckets.push(b);
                        vram_ptrs.push(ptr);
                    }
                    ExpertLoc::PinnedRam { .. } | ExpertLoc::Ssd { .. } => {
                        stream_buckets.push((b, loc));
                    }
                }
            }

            let stream_chunk_experts = if stream_buckets.len() <= 8 {
                4.min(self.slot_experts)
            } else {
                self.slot_experts
            };
            let stream_chunks: Vec<&[(ExpertBucket, ExpertLoc)]> = if stream_buckets.is_empty() {
                Vec::new()
            } else {
                stream_buckets.chunks(stream_chunk_experts).collect()
            };

            let mut slot_used = [false, false];

            // Overlap step 1: kick off async H2D for stream_chunks[0] BEFORE running VRAM compute!
            if !stream_chunks.is_empty() {
                self.enqueue_stream_chunk(weights, pool, stream_chunks[0], 0, false)?;
            }

            // Overlap step 2: immediately run all VRAM-resident experts on compute_stream (zero copy!).
            if !vram_buckets.is_empty() {
                let mut offset = 0usize;
                while offset < vram_buckets.len() {
                    let end = (offset + self.slot_experts).min(vram_buckets.len());
                    let b_slice = &vram_buckets[offset..end];
                    let p_slice = &vram_ptrs[offset..end];
                    let (gd, ud, dd) =
                        self.build_descs_for_ptrs(weights, layer_idx, b_slice, p_slice)?;
                    self.launch_grouped_gemm_batch(
                        b_slice,
                        &gd,
                        &ud,
                        &dd,
                        total_pairs,
                        all_gate_up_same,
                    )?;
                    offset = end;
                }
            }

            // Overlap step 3: double-buffered streamed chunks (PinnedRam / Ssd).
            let stride = self.layout.stride_bytes;
            for (ci, chunk) in stream_chunks.iter().enumerate() {
                let s = ci & 1;
                // Prefetch next chunk into the other slot while compute_stream processes slot s.
                if ci + 1 < stream_chunks.len() {
                    let next_s = (ci + 1) & 1;
                    self.enqueue_stream_chunk(
                        weights,
                        pool,
                        stream_chunks[ci + 1],
                        next_s,
                        slot_used[next_s],
                    )?;
                }

                stream_wait_event(&self.compute_stream, &self.h2d_done[s]).map_err(map_err)?;

                let vram_base = self.vram_slots[s].as_ptr() as *const u8;
                let b_only: Vec<ExpertBucket> = chunk.iter().map(|(b, _)| b.clone()).collect();
                let ptrs: Vec<*const u8> = (0..chunk.len())
                    .map(|ei| unsafe { vram_base.add(ei * stride) })
                    .collect();
                let (gd, ud, dd) = self.build_descs_for_ptrs(weights, layer_idx, &b_only, &ptrs)?;
                self.launch_grouped_gemm_batch(
                    &b_only,
                    &gd,
                    &ud,
                    &dd,
                    total_pairs,
                    all_gate_up_same,
                )?;

                event_record(&self.compute_done[s], &self.compute_stream).map_err(map_err)?;
                slot_used[s] = true;
            }
        } else {
            // Legacy v0.3.0 mmap -> CopyPool -> pinned_slots path (used by standalone unit tests).
            let chunk_experts = if routing.buckets.len() <= 8 {
                4.min(self.slot_experts)
            } else {
                self.slot_experts
            };
            let mut slot_used = [false, false];
            let stride = self.layout.stride_bytes;
            for (chunk_idx, bucket_chunk) in routing.buckets.chunks(chunk_experts).enumerate() {
                let s = chunk_idx & 1;
                if slot_used[s] {
                    stream_wait_event(&self.copy_stream, &self.compute_done[s]).map_err(map_err)?;
                    stream_sync(&self.compute_stream).map_err(map_err)?;
                }
                let n_exp = bucket_chunk.len();
                let pinned_bytes = &mut self.pinned_slots[s].as_mut_slice()[..n_exp * stride];
                let mut jobs = Vec::with_capacity(n_exp * 6);
                let pinned_ptr = pinned_bytes.as_mut_ptr();
                for (ei, b) in bucket_chunk.iter().enumerate() {
                    let erec = weights
                        .expert_record(layer_idx, b.expert_id as usize)
                        .ok_or_else(|| {
                            EngineError::Invalid(format!(
                                "missing expert ({layer_idx}, {})",
                                b.expert_id
                            ))
                        })?;
                    let (gc, gs) = weights.expert_slices(&erec.gate)?;
                    let (uc, us) = weights.expert_slices(&erec.up)?;
                    let (dc, ds) = weights.expert_slices(&erec.down)?;
                    let base = ei * stride;
                    unsafe {
                        jobs.push(CopyJob {
                            src: gc.as_ptr(),
                            dst: pinned_ptr.add(base + self.layout.gate_codes_off),
                            len: gc.len(),
                        });
                        jobs.push(CopyJob {
                            src: gs.as_ptr(),
                            dst: pinned_ptr.add(base + self.layout.gate_scales_off),
                            len: gs.len(),
                        });
                        jobs.push(CopyJob {
                            src: uc.as_ptr(),
                            dst: pinned_ptr.add(base + self.layout.up_codes_off),
                            len: uc.len(),
                        });
                        jobs.push(CopyJob {
                            src: us.as_ptr(),
                            dst: pinned_ptr.add(base + self.layout.up_scales_off),
                            len: us.len(),
                        });
                        jobs.push(CopyJob {
                            src: dc.as_ptr(),
                            dst: pinned_ptr.add(base + self.layout.down_codes_off),
                            len: dc.len(),
                        });
                        jobs.push(CopyJob {
                            src: ds.as_ptr(),
                            dst: pinned_ptr.add(base + self.layout.down_scales_off),
                            len: ds.len(),
                        });
                    }
                }
                self.copy_pool.execute(jobs);
                copy_h2d_async(
                    &mut self.vram_slots[s],
                    0,
                    &self.pinned_slots[s].as_slice()[..n_exp * stride],
                    &self.copy_stream,
                )
                .map_err(map_err)?;
                event_record(&self.h2d_done[s], &self.copy_stream).map_err(map_err)?;
                stream_wait_event(&self.compute_stream, &self.h2d_done[s]).map_err(map_err)?;

                let vram_base = self.vram_slots[s].as_ptr() as *const u8;
                let ptrs: Vec<*const u8> = (0..n_exp)
                    .map(|ei| unsafe { vram_base.add(ei * stride) })
                    .collect();
                let (gd, ud, dd) =
                    self.build_descs_for_ptrs(weights, layer_idx, bucket_chunk, &ptrs)?;
                self.launch_grouped_gemm_batch(
                    bucket_chunk,
                    &gd,
                    &ud,
                    &dd,
                    total_pairs,
                    all_gate_up_same,
                )?;

                event_record(&self.compute_done[s], &self.compute_stream).map_err(map_err)?;
                slot_used[s] = true;
            }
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

    /// Helper: copy bytes into mapped write-combined pinned_meta at current bump offset
    /// and return the GPU-accessible device pointer (zero Copy-Engine H2D!).
    fn stage_mapped_meta(
        pinned_meta: &mut MappedPinnedBuf,
        meta_off: &mut usize,
        src: &[u8],
    ) -> EngineResult<*const std::ffi::c_void> {
        if src.is_empty() {
            return Ok(std::ptr::null());
        }
        let align = (*meta_off + 15) & !15;
        let end = align + src.len();
        if end > pinned_meta.len_bytes() {
            return Err(EngineError::Invalid(format!(
                "pinned_meta overflow: need {} > {}",
                end,
                pinned_meta.len_bytes()
            )));
        }
        pinned_meta.as_mut_slice()[align..end].copy_from_slice(src);
        *meta_off = end;
        Ok(pinned_meta.dev_ptr_at(align))
    }


    fn stage_pinned_offset(
        pinned_meta: &mut MappedPinnedBuf,
        meta_off: &mut usize,
        src: &[u8],
    ) -> EngineResult<usize> {
        let align = (*meta_off + 15) & !15;
        let end = align + src.len();
        if end > pinned_meta.len_bytes() {
            return Err(EngineError::Invalid(format!(
                "pinned_meta overflow: need {} > {}",
                end,
                pinned_meta.len_bytes()
            )));
        }
        if !src.is_empty() {
            pinned_meta.as_mut_slice()[align..end].copy_from_slice(src);
        }
        *meta_off = end;
        Ok(align)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_grouped_gemm_batch_on(
        &mut self,
        buckets: &[ExpertBucket],
        gate_descs: &[Nvfp4GroupDesc],
        up_descs: &[Nvfp4GroupDesc],
        down_descs: &[Nvfp4GroupDesc],
        down_scale_ptr: *const f32,
        pair_offset: usize,
        batch_pairs: usize,
        all_gate_up_same: bool,
        meta_off: &mut usize,
        stream: &CudaStream,
    ) -> EngineResult<()> {
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        let k16_in = self.hidden / 16;
        let k16_mid = self.inter / 16;
        let out_cols_in = k16_in.div_ceil(4) * 4;
        let out_cols_mid = k16_mid.div_ceil(4) * 4;

        let as_bytes_desc = |d: &[Nvfp4GroupDesc]| unsafe {
            std::slice::from_raw_parts(d.as_ptr() as *const u8, std::mem::size_of_val(d))
        };
        let as_bytes_gu_desc = |d: &[Nvfp4GateUpDesc]| unsafe {
            std::slice::from_raw_parts(d.as_ptr() as *const u8, std::mem::size_of_val(d))
        };
        let as_bytes_tile = |tw: &[Nvfp4TileWork]| unsafe {
            std::slice::from_raw_parts(tw.as_ptr() as *const u8, std::mem::size_of_val(tw))
        };

        let max_m_e = buckets.iter().map(|b| b.m_e).max().unwrap_or(0);
        let dims_aligned = k16_in.is_multiple_of(4) && k16_mid.is_multiple_of(4);

        if (max_m_e <= 8
            || (max_m_e <= 16
                && buckets.iter().map(|b| b.m_e as usize).sum::<usize>() <= 16 * self.top_k))
            && dims_aligned
            && self.inter.is_multiple_of(16)
            && self.hidden.is_multiple_of(32)
        {
            // Decode fast path (P4): fused gate+up+SiLU+NVFP4-quant (BM_N=16, BN_M=8, 2 warps/CTA,
            // zero-smem K-loop) + direct-register down GEMM (BM_N=32, BN_M=8, 2 warps/CTA).
            self.scratch_gu_descs.clear();
            for (g, u) in gate_descs.iter().zip(up_descs.iter()) {
                self.scratch_gu_descs.push(Nvfp4GateUpDesc {
                    gate_codes: g.w_codes,
                    gate_scales: g.w_scales,
                    up_codes: u.w_codes,
                    up_scales: u.w_scales,
                    x_offset: g.x_offset,
                    m_e: g.m_e,
                    alpha_gate: g.alpha,
                    alpha_up: u.alpha,
                });
            }
            let num_tiles_gu;
            let num_tiles_down;
            let tiles_gu_ptr;
            let tiles_down_ptr;
            if max_m_e <= 8 {
                num_tiles_gu = buckets.len() * self.inter.div_ceil(16);
                num_tiles_down = buckets.len() * self.hidden.div_ceil(32);
                tiles_gu_ptr = std::ptr::null();
                tiles_down_ptr = std::ptr::null();
            } else {
                self.scratch_tiles_gu.clear();
                for (gi, b) in buckets.iter().enumerate() {
                    let m_tiles = (b.m_e as usize).div_ceil(8);
                    let n_tiles = self.inter.div_ceil(16);
                    for mt in 0..m_tiles {
                        for nt in 0..n_tiles {
                            self.scratch_tiles_gu.push(Nvfp4TileWork {
                                group_idx: gi as u16,
                                m_tile: mt as u16,
                                n_tile: nt as u16,
                                _pad: 0,
                            });
                        }
                    }
                }
                self.scratch_tiles_down.clear();
                for (gi, b) in buckets.iter().enumerate() {
                    let m_tiles = (b.m_e as usize).div_ceil(8);
                    let n_tiles = self.hidden.div_ceil(32);
                    for mt in 0..m_tiles {
                        for nt in 0..n_tiles {
                            self.scratch_tiles_down.push(Nvfp4TileWork {
                                group_idx: gi as u16,
                                m_tile: mt as u16,
                                n_tile: nt as u16,
                                _pad: 0,
                            });
                        }
                    }
                }
                num_tiles_gu = self.scratch_tiles_gu.len();
                num_tiles_down = self.scratch_tiles_down.len();
                tiles_gu_ptr = Self::stage_mapped_meta(
                    &mut self.pinned_meta,
                    meta_off,
                    as_bytes_tile(&self.scratch_tiles_gu),
                )?;
                tiles_down_ptr = Self::stage_mapped_meta(
                    &mut self.pinned_meta,
                    meta_off,
                    as_bytes_tile(&self.scratch_tiles_down),
                )?;
            }

            let groups_gu_ptr = Self::stage_mapped_meta(
                &mut self.pinned_meta,
                meta_off,
                as_bytes_gu_desc(&self.scratch_gu_descs),
            )?;
            let groups_down_ptr = Self::stage_mapped_meta(
                &mut self.pinned_meta,
                meta_off,
                as_bytes_desc(down_descs),
            )?;
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);

            let (up_c, up_s) = if all_gate_up_same {
                (&self.act_gate_codes_dev, &self.act_gate_scales_dev)
            } else {
                (&self.act_up_codes_dev, &self.act_up_scales_dev)
            };

            unsafe {
                nvfp4_fused_gate_up_silu_quant_decode_meta_ptr(
                    &self.act_gate_codes_dev,
                    &self.act_gate_scales_dev,
                    up_c,
                    up_s,
                    groups_gu_ptr,
                    tiles_gu_ptr,
                    num_tiles_gu,
                    down_scale_ptr,
                    &mut self.mid_codes_dev,
                    &mut self.mid_scales_dev,
                    self.inter,
                    k16_in,
                    out_cols_in,
                    stream,
                )
                .map_err(map_err)?;

                nvfp4_grouped_gemm_decode_direct_meta_ptr(
                    &self.mid_codes_dev,
                    &self.mid_scales_dev,
                    groups_down_ptr,
                    tiles_down_ptr,
                    num_tiles_down,
                    &mut self.down_out_dev,
                    self.hidden,
                    k16_mid,
                    out_cols_mid,
                    stream,
                )
                .map_err(map_err)?;
            }
            return Ok(());
        }

        if max_m_e > 32
            && all_gate_up_same
            && k16_in.is_multiple_of(8)
            && k16_mid.is_multiple_of(8)
            && out_cols_in.is_multiple_of(8)
            && out_cols_mid.is_multiple_of(8)
            && self.inter.is_multiple_of(64)
            && self.hidden.is_multiple_of(128)
        {
            // Prefill large-tile path (sm_120a): 64x64 fused gate+up+SiLU+NVFP4-quant (8 warps,
            // BK=128, 3-stage cp.async) + 128x64 down GEMM (8 warps, BK=128, 3-stage cp.async).
            let gu_descs: Vec<Nvfp4GateUpDesc> = gate_descs
                .iter()
                .zip(up_descs.iter())
                .map(|(g, u)| Nvfp4GateUpDesc {
                    gate_codes: g.w_codes,
                    gate_scales: g.w_scales,
                    up_codes: u.w_codes,
                    up_scales: u.w_scales,
                    x_offset: g.x_offset,
                    m_e: g.m_e,
                    alpha_gate: g.alpha,
                    alpha_up: u.alpha,
                })
                .collect();
            let tiles_gu = build_tile_work_stride(buckets, self.inter, 64, 64);
            let tiles_down = build_tile_work_stride(buckets, self.hidden, 128, 64);

            let groups_gu_ptr = Self::stage_mapped_meta(
                &mut self.pinned_meta,
                meta_off,
                as_bytes_gu_desc(&gu_descs),
            )?;
            let groups_down_ptr = Self::stage_mapped_meta(
                &mut self.pinned_meta,
                meta_off,
                as_bytes_desc(down_descs),
            )?;
            let tiles_gu_ptr =
                Self::stage_mapped_meta(&mut self.pinned_meta, meta_off, as_bytes_tile(&tiles_gu))?;
            let tiles_down_ptr = Self::stage_mapped_meta(
                &mut self.pinned_meta,
                meta_off,
                as_bytes_tile(&tiles_down),
            )?;
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);

            unsafe {
                nvfp4_fused_gate_up_silu_quant_prefill_64x64_meta_ptr(
                    &self.act_gate_codes_dev,
                    &self.act_gate_scales_dev,
                    groups_gu_ptr,
                    tiles_gu_ptr,
                    tiles_gu.len(),
                    down_scale_ptr,
                    &mut self.mid_codes_dev,
                    &mut self.mid_scales_dev,
                    self.inter,
                    k16_in,
                    out_cols_in,
                    stream,
                )
                .map_err(map_err)?;

                nvfp4_grouped_gemm_prefill_128x64_meta_ptr(
                    &self.mid_codes_dev,
                    &self.mid_scales_dev,
                    groups_down_ptr,
                    tiles_down_ptr,
                    tiles_down.len(),
                    &mut self.down_out_dev,
                    self.hidden,
                    k16_mid,
                    out_cols_mid,
                    stream,
                )
                .map_err(map_err)?;
            }
            return Ok(());
        }

        if max_m_e > 8
            && all_gate_up_same
            && dims_aligned
            && self.inter.is_multiple_of(32)
            && self.hidden.is_multiple_of(64)
        {
            // Prefill fast path (P4): fused gate+up+SiLU+NVFP4-quant (BM_N=32, BN_M=32, 2-stage cp.async)
            // + BN_M=32 2-stage cp.async down GEMM (4x weight reuse & 4x smaller tile list).
            let gu_descs: Vec<Nvfp4GateUpDesc> = gate_descs
                .iter()
                .zip(up_descs.iter())
                .map(|(g, u)| Nvfp4GateUpDesc {
                    gate_codes: g.w_codes,
                    gate_scales: g.w_scales,
                    up_codes: u.w_codes,
                    up_scales: u.w_scales,
                    x_offset: g.x_offset,
                    m_e: g.m_e,
                    alpha_gate: g.alpha,
                    alpha_up: u.alpha,
                })
                .collect();
            let tiles_gu = build_tile_work_stride(buckets, self.inter, 32, 32);
            let tiles_down = build_tile_work_stride(buckets, self.hidden, 64, 32);

            let groups_gu_ptr = Self::stage_mapped_meta(
                &mut self.pinned_meta,
                meta_off,
                as_bytes_gu_desc(&gu_descs),
            )?;
            let groups_down_ptr = Self::stage_mapped_meta(
                &mut self.pinned_meta,
                meta_off,
                as_bytes_desc(down_descs),
            )?;
            let tiles_gu_ptr =
                Self::stage_mapped_meta(&mut self.pinned_meta, meta_off, as_bytes_tile(&tiles_gu))?;
            let tiles_down_ptr = Self::stage_mapped_meta(
                &mut self.pinned_meta,
                meta_off,
                as_bytes_tile(&tiles_down),
            )?;
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);

            unsafe {
                nvfp4_fused_gate_up_silu_quant_prefill_meta_ptr(
                    &self.act_gate_codes_dev,
                    &self.act_gate_scales_dev,
                    groups_gu_ptr,
                    tiles_gu_ptr,
                    tiles_gu.len(),
                    down_scale_ptr,
                    &mut self.mid_codes_dev,
                    &mut self.mid_scales_dev,
                    self.inter,
                    k16_in,
                    out_cols_in,
                    stream,
                )
                .map_err(map_err)?;

                nvfp4_grouped_gemm_prefill_bm32_meta_ptr(
                    &self.mid_codes_dev,
                    &self.mid_scales_dev,
                    groups_down_ptr,
                    tiles_down_ptr,
                    tiles_down.len(),
                    &mut self.down_out_dev,
                    self.hidden,
                    k16_mid,
                    out_cols_mid,
                    stream,
                )
                .map_err(map_err)?;
            }
            return Ok(());
        }

        // General fallback path (unaligned dims or differing gate/up input_scale on prefill).
        let tiles_inter = build_tile_work(buckets, self.inter);
        let tiles_hidden = build_tile_work(buckets, self.hidden);

        let groups_gate_ptr =
            Self::stage_mapped_meta(&mut self.pinned_meta, meta_off, as_bytes_desc(gate_descs))?;
        let groups_up_ptr =
            Self::stage_mapped_meta(&mut self.pinned_meta, meta_off, as_bytes_desc(up_descs))?;
        let groups_down_ptr =
            Self::stage_mapped_meta(&mut self.pinned_meta, meta_off, as_bytes_desc(down_descs))?;
        let tiles_inter_ptr =
            Self::stage_mapped_meta(&mut self.pinned_meta, meta_off, as_bytes_tile(&tiles_inter))?;
        let tiles_hidden_ptr = Self::stage_mapped_meta(
            &mut self.pinned_meta,
            meta_off,
            as_bytes_tile(&tiles_hidden),
        )?;
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);

        unsafe {
            nvfp4_grouped_gemm_meta_ptr(
                &self.act_gate_codes_dev,
                &self.act_gate_scales_dev,
                groups_gate_ptr,
                tiles_inter_ptr,
                tiles_inter.len(),
                &mut self.gate_out_dev,
                self.inter,
                k16_in,
                out_cols_in,
                stream,
            )
            .map_err(map_err)?;

            let (up_c, up_s) = if all_gate_up_same {
                (&self.act_gate_codes_dev, &self.act_gate_scales_dev)
            } else {
                (&self.act_up_codes_dev, &self.act_up_scales_dev)
            };
            nvfp4_grouped_gemm_meta_ptr(
                up_c,
                up_s,
                groups_up_ptr,
                tiles_inter_ptr,
                tiles_inter.len(),
                &mut self.up_out_dev,
                self.inter,
                k16_in,
                out_cols_in,
                stream,
            )
            .map_err(map_err)?;

            nvfp4_silu_mul_quant_range_meta_ptr(
                &self.gate_out_dev,
                &self.up_out_dev,
                down_scale_ptr,
                &mut self.mid_codes_dev,
                &mut self.mid_scales_dev,
                pair_offset,
                batch_pairs,
                k16_mid,
                stream,
            )
            .map_err(map_err)?;

            nvfp4_grouped_gemm_meta_ptr(
                &self.mid_codes_dev,
                &self.mid_scales_dev,
                groups_down_ptr,
                tiles_hidden_ptr,
                tiles_hidden.len(),
                &mut self.down_out_dev,
                self.hidden,
                k16_mid,
                out_cols_mid,
                stream,
            )
            .map_err(map_err)?;
        }

        Ok(())
    }

    /// Zero-host-sync device-planned NVFP4 MoE forward for T <= 8 (decode & DFlash verify).
    /// Entirely graph-capture-safe: fixed launch grids read active group/pair counts from device memory.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_layer_device_planned_dev(
        &mut self,
        pool: &ExpertPool,
        layer_idx: usize,
        mlp_in_dev: &DeviceBuf,
        routed_ids_dev: &DeviceBuf,
        routed_weights_dev: &DeviceBuf,
        cpu_y_miss_dev_ptr: *const f32,
        mlp_out_dev: &mut DeviceBuf,
        t: usize,
        compute_stream: &CudaStream,
    ) -> EngineResult<()> {
        debug_assert!(t <= 8 && t * self.top_k <= 64);
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        let (ptrs_dev, meta_dev, _hit_counts_dev) = pool.device_plan_tables().ok_or_else(|| {
            EngineError::Invalid("ExpertPool device plan tables unavailable".into())
        })?;

        let num_experts = pool.experts_per_layer();
        let max_pairs = t * self.top_k;
        let k16_in = self.hidden / 16;
        let k16_mid = self.inter / 16;
        let out_cols_in = k16_in.div_ceil(4) * 4;
        let out_cols_mid = k16_mid.div_ceil(4) * 4;

        let ptrs_byte_off = layer_idx * num_experts * 8;
        let meta_byte_off =
            layer_idx * num_experts * std::mem::size_of::<phonon_kernels::Nvfp4ExpertMeta>();
        let offs = phonon_kernels::Nvfp4SlotOffsets {
            gate_codes_off: self.layout.gate_codes_off as u32,
            gate_scales_off: self.layout.gate_scales_off as u32,
            up_codes_off: self.layout.up_codes_off as u32,
            up_scales_off: self.layout.up_scales_off as u32,
            down_codes_off: self.layout.down_codes_off as u32,
            down_scales_off: self.layout.down_scales_off as u32,
        };

        phonon_kernels::moe_plan_decode_dev(
            routed_ids_dev,
            ptrs_dev,
            ptrs_byte_off,
            meta_dev,
            meta_byte_off,
            &offs,
            None,
            &mut self.plan_num_groups_dev,
            &mut self.plan_num_pairs_dev,
            &mut self.plan_gate_up_descs_dev,
            &mut self.groups_down_dev,
            &mut self.pair_tok_idx_dev,
            &mut self.pair_gate_scale_dev,
            &mut self.pair_up_scale_dev,
            &mut self.pair_down_scale_dev,
            &mut self.tok_pair_slots_dev,
            t,
            self.top_k,
            num_experts,
            compute_stream,
        )
        .map_err(map_err)?;

        phonon_kernels::nvfp4_quant_grouped_act_pair_indirect_dev(
            mlp_in_dev,
            &self.pair_tok_idx_dev,
            &self.pair_gate_scale_dev,
            &self.pair_up_scale_dev,
            &self.plan_num_pairs_dev,
            &mut self.act_gate_codes_dev,
            &mut self.act_gate_scales_dev,
            &mut self.act_up_codes_dev,
            &mut self.act_up_scales_dev,
            max_pairs,
            k16_in,
            compute_stream,
        )
        .map_err(map_err)?;

        phonon_kernels::nvfp4_fused_gate_up_silu_quant_decode_indirect_dev(
            &self.act_gate_codes_dev,
            &self.act_gate_scales_dev,
            &self.act_up_codes_dev,
            &self.act_up_scales_dev,
            &self.plan_gate_up_descs_dev,
            &self.plan_num_groups_dev,
            &self.pair_down_scale_dev,
            &mut self.mid_codes_dev,
            &mut self.mid_scales_dev,
            max_pairs,
            self.inter,
            k16_in,
            out_cols_in,
            compute_stream,
        )
        .map_err(map_err)?;

        phonon_kernels::nvfp4_grouped_gemm_decode_direct_indirect_dev(
            &self.mid_codes_dev,
            &self.mid_scales_dev,
            &self.groups_down_dev,
            &self.plan_num_groups_dev,
            &mut self.down_out_dev,
            max_pairs,
            self.hidden,
            k16_mid,
            out_cols_mid,
            compute_stream,
        )
        .map_err(map_err)?;

        phonon_kernels::moe_weighted_reduce_indirect_dev(
            &self.down_out_dev,
            &self.tok_pair_slots_dev,
            routed_weights_dev,
            cpu_y_miss_dev_ptr,
            mlp_out_dev,
            t,
            self.top_k,
            self.hidden,
            compute_stream,
        )
        .map_err(map_err)?;

        Ok(())
    }

    #[inline]
    pub fn can_use_tiered_nosync(&self, t: usize) -> bool {
        t > 0
            && t <= 8
            && t * self.top_k <= 64
            && self.inter.is_multiple_of(16)
            && self.hidden.is_multiple_of(32)
            && (self.hidden / 16).is_multiple_of(4)
            && (self.inter / 16).is_multiple_of(4)
    }

    /// Fork the tiered hit planner onto plan_stream: plan_stream waits for everything queued on
    /// `stream` so far (router output, earlier vram_ptrs patches), then runs the planner.
    pub fn fork_tiered_hit_plan(&mut self, pool: &ExpertPool, li: usize, routed_ids_dev: &DeviceBuf, t: usize, stream: &CudaStream) -> EngineResult<()> {
        phonon_kernels::event_record(&self.plan_fork_ev, stream).map_err(|e| EngineError::Invalid(format!("CUDA error: {e}")))?;
        phonon_kernels::stream_wait_event(&self.plan_stream, &self.plan_fork_ev).map_err(|e| EngineError::Invalid(format!("CUDA error: {e}")))?;
        let ps = &self.plan_stream as *const CudaStream;
        // SAFETY: plan_stream is owned by self and not mutably borrowed elsewhere here.
        self.launch_tiered_hit_plan_dev(pool, li, routed_ids_dev, t, unsafe { &*ps })?;
        phonon_kernels::event_record(&self.plan_done_ev, &self.plan_stream).map_err(|e| EngineError::Invalid(format!("CUDA error: {e}")))
    }

    /// Make `stream` wait until the forked hit planner has written its descriptors.
    pub fn join_tiered_hit_plan(&self, stream: &CudaStream) -> EngineResult<()> {
        phonon_kernels::stream_wait_event(stream, &self.plan_done_ev).map_err(|e| EngineError::Invalid(format!("CUDA error: {e}")))
    }

    /// Launch GPU-side tiered hit planner right after router_topk_softmax_dev (zero CPU sync).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_tiered_hit_plan_dev(
        &mut self,
        pool: &ExpertPool,
        layer_idx: usize,
        routed_ids_dev: &DeviceBuf,
        t: usize,
        compute_stream: &CudaStream,
    ) -> EngineResult<()> {
        let (vram_ptrs_dev, meta_dev) = pool.tiered_plan_tables().ok_or_else(|| {
            EngineError::Invalid("ExpertPool missing tiered_plan_tables".into())
        })?;
        let n_exp = pool.experts_per_layer();
        let ptrs_byte_off = layer_idx * n_exp * std::mem::size_of::<u64>();
        let meta_byte_off = layer_idx * n_exp * std::mem::size_of::<Nvfp4ExpertMeta>();
        let offs = Nvfp4SlotOffsets {
            gate_codes_off: self.layout.gate_codes_off as u32,
            gate_scales_off: self.layout.gate_scales_off as u32,
            up_codes_off: self.layout.up_codes_off as u32,
            up_scales_off: self.layout.up_scales_off as u32,
            down_codes_off: self.layout.down_codes_off as u32,
            down_scales_off: self.layout.down_scales_off as u32,
        };
        let seq_byte_off = layer_idx * std::mem::size_of::<u32>();
        let status_byte_off = layer_idx * std::mem::size_of::<TieredPlanStatus>();
        phonon_kernels::moe_plan_tiered_hits_dev(
            routed_ids_dev,
            vram_ptrs_dev,
            ptrs_byte_off,
            meta_dev,
            meta_byte_off,
            &offs,
            &mut self.tiered_seq_dev,
            seq_byte_off,
            &mut self.pinned_tiered_status,
            status_byte_off,
            &mut self.plan_num_groups_dev,
            &mut self.plan_num_pairs_dev,
            &mut self.plan_gate_up_descs_dev,
            &mut self.groups_down_dev,
            &mut self.pair_tok_idx_dev,
            &mut self.pair_gate_scale_dev,
            &mut self.pair_up_scale_dev,
            &mut self.pair_down_scale_dev,
            &mut self.tok_pair_slots_dev,
            t,
            self.top_k,
            n_exp,
            compute_stream,
        )
        .map_err(|e| EngineError::Invalid(format!("CUDA error: {e}")))
    }

    /// Launch indirect VRAM-hit MoE (act_quant + fused gate_up + down) with zero CPU sync.
    pub fn launch_tiered_hit_moe_dev(
        &mut self,
        mlp_in_dev: &DeviceBuf,
        all_gate_up_same: bool,
        t: usize,
        compute_stream: &CudaStream,
    ) -> EngineResult<()> {
        let max_pairs = t * self.top_k;
        let k16_in = self.hidden / 16;
        let k16_mid = self.inter / 16;
        let out_cols_in = k16_in.div_ceil(4) * 4;
        let out_cols_mid = k16_mid.div_ceil(4) * 4;

        if all_gate_up_same {
            phonon_kernels::nvfp4_quant_grouped_act_single_indirect_dev(
                mlp_in_dev,
                &self.pair_tok_idx_dev,
                &self.pair_gate_scale_dev,
                &self.plan_num_pairs_dev,
                &mut self.act_gate_codes_dev,
                &mut self.act_gate_scales_dev,
                max_pairs,
                k16_in,
                compute_stream,
            )
            .map_err(|e| EngineError::Invalid(format!("CUDA error: {e}")))?;
        } else {
            phonon_kernels::nvfp4_quant_grouped_act_pair_indirect_dev(
                mlp_in_dev,
                &self.pair_tok_idx_dev,
                &self.pair_gate_scale_dev,
                &self.pair_up_scale_dev,
                &self.plan_num_pairs_dev,
                &mut self.act_gate_codes_dev,
                &mut self.act_gate_scales_dev,
                &mut self.act_up_codes_dev,
                &mut self.act_up_scales_dev,
                max_pairs,
                k16_in,
                compute_stream,
            )
            .map_err(|e| EngineError::Invalid(format!("CUDA error: {e}")))?;
        }

        let (up_c, up_s) = if all_gate_up_same {
            (&self.act_gate_codes_dev, &self.act_gate_scales_dev)
        } else {
            (&self.act_up_codes_dev, &self.act_up_scales_dev)
        };
        phonon_kernels::nvfp4_fused_gate_up_silu_quant_decode_indirect_dev(
            &self.act_gate_codes_dev,
            &self.act_gate_scales_dev,
            up_c,
            up_s,
            &self.plan_gate_up_descs_dev,
            &self.plan_num_groups_dev,
            &self.pair_down_scale_dev,
            &mut self.mid_codes_dev,
            &mut self.mid_scales_dev,
            max_pairs,
            self.inter,
            k16_in,
            out_cols_in,
            compute_stream,
        )
        .map_err(|e| EngineError::Invalid(format!("CUDA error: {e}")))?;

        phonon_kernels::nvfp4_grouped_gemm_decode_direct_indirect_dev(
            &self.mid_codes_dev,
            &self.mid_scales_dev,
            &self.groups_down_dev,
            &self.plan_num_groups_dev,
            &mut self.down_out_dev,
            max_pairs,
            self.hidden,
            k16_mid,
            out_cols_mid,
            compute_stream,
        )
        .map_err(|e| EngineError::Invalid(format!("CUDA error: {e}")))
    }

    /// Spin-poll cached mapped pinned TieredPlanStatus[layer_idx].seq in host RAM (zero CUDA calls).
    pub fn wait_tiered_plan_status(
        &mut self,
        layer_idx: usize,
        t: usize,
        compute_stream: &CudaStream,
    ) -> EngineResult<(u32, u32, [u32; 64])> {
        let expected = self.tiered_host_seq[layer_idx].wrapping_add(1);
        self.tiered_host_seq[layer_idx] = expected;
        let status_ptr = unsafe {
            (self.pinned_tiered_status.as_ptr() as *const TieredPlanStatus).add(layer_idx)
        };
        let mut spins: u64 = 0;
        loop {
            let cur = unsafe { std::ptr::read_volatile(&(*status_ptr).seq) };
            if cur == expected {
                break;
            }
            spins += 1;
            if spins == 50_000_000 {
                phonon_kernels::stream_sync(compute_stream).map_err(|e| EngineError::Invalid(format!("CUDA error: {e}")))?;
                let cur2 = unsafe { std::ptr::read_volatile(&(*status_ptr).seq) };
                if cur2 == expected {
                    break;
                }
                return Err(EngineError::Invalid(format!(
                    "tiered plan status seq mismatch on layer {layer_idx}: got {cur2}, expected {expected}"
                )));
            }
            std::hint::spin_loop();
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
        let num_misses = unsafe { std::ptr::read_volatile(&(*status_ptr).num_misses) };
        let num_hit_pairs = unsafe { std::ptr::read_volatile(&(*status_ptr).num_hit_pairs) };
        let n_pairs = t * self.top_k;
        let mut routed_ids = [0u32; 64];
        unsafe {
            let src = (*status_ptr).routed_ids.as_ptr();
            std::ptr::copy_nonoverlapping(src, routed_ids.as_mut_ptr(), n_pairs);
        }
        Ok((num_misses, num_hit_pairs, routed_ids))
    }

    /// Handle RAM misses for a layer: promote into VRAM LRU, H2D on copy_stream, patch vram_ptrs_dev,
    /// plan & execute miss-only indirect GEMMs into down_out_dev[num_hit_pairs..].
    #[allow(clippy::too_many_arguments)]
    pub fn run_tiered_miss_pass_dev(
        &mut self,
        pool: &ExpertPool,
        layer_idx: usize,
        mlp_in_dev: &DeviceBuf,
        routed_ids_dev: &DeviceBuf,
        routed_ids: &[u32],
        num_hit_pairs: u32,
        num_misses: u32,
        t: usize,
        compute_stream: &CudaStream,
    ) -> EngineResult<()> {
        let n_exp = pool.experts_per_layer();
        self.decode_active_ids.clear();
        let mut seen = [0u64; 8];
        let use_mask = n_exp <= 512;
        for &eid_u32 in routed_ids {
            let e = eid_u32 as usize;
            if e >= n_exp {
                continue;
            }
            if use_mask {
                let word = e >> 6;
                let bit = 1u64 << (e & 63);
                if (seen[word] & bit) != 0 {
                    continue;
                }
                seen[word] |= bit;
            } else if self.decode_active_ids.contains(&e) {
                continue;
            }
            self.decode_active_ids.push(e);
        }

        pool.promote_decode_experts_into(
            layer_idx,
            &self.decode_active_ids,
            &mut self.decode_transfers,
            &mut self.decode_locs,
        );
        if !self.decode_transfers.is_empty() {
            pool.copy_lru_transfers_async(&self.decode_transfers, &self.copy_stream)?;
            event_record(&self.lru_h2d_done, &self.copy_stream).map_err(|e| EngineError::Invalid(format!("CUDA error: {e}")))?;
        }

        pool.flush_vram_ptr_patches(compute_stream)?;
        if !self.decode_transfers.is_empty() {
            stream_wait_event(compute_stream, &self.lru_h2d_done).map_err(|e| EngineError::Invalid(format!("CUDA error: {e}")))?;
        }

        let (vram_ptrs_dev, meta_dev) = pool.tiered_plan_tables().ok_or_else(|| {
            EngineError::Invalid("ExpertPool missing tiered_plan_tables".into())
        })?;
        let ptrs_byte_off = layer_idx * n_exp * std::mem::size_of::<u64>();
        let meta_byte_off = layer_idx * n_exp * std::mem::size_of::<Nvfp4ExpertMeta>();
        let offs = Nvfp4SlotOffsets {
            gate_codes_off: self.layout.gate_codes_off as u32,
            gate_scales_off: self.layout.gate_scales_off as u32,
            up_codes_off: self.layout.up_codes_off as u32,
            up_scales_off: self.layout.up_scales_off as u32,
            down_codes_off: self.layout.down_codes_off as u32,
            down_scales_off: self.layout.down_scales_off as u32,
        };

        phonon_kernels::moe_plan_tiered_misses_dev(
            routed_ids_dev,
            vram_ptrs_dev,
            ptrs_byte_off,
            meta_dev,
            meta_byte_off,
            &offs,
            num_hit_pairs as usize,
            &mut self.plan_num_groups_dev,
            &mut self.plan_num_pairs_dev,
            &mut self.plan_gate_up_descs_dev,
            &mut self.groups_down_dev,
            &mut self.pair_tok_idx_dev,
            &mut self.pair_gate_scale_dev,
            &mut self.pair_up_scale_dev,
            &mut self.pair_down_scale_dev,
            &mut self.tok_pair_slots_dev,
            t,
            self.top_k,
            n_exp,
            compute_stream,
        )
        .map_err(|e| EngineError::Invalid(format!("CUDA error: {e}")))?;

        let max_miss_pairs = (t * self.top_k).saturating_sub(num_hit_pairs as usize).max(1);
        let max_miss_groups = (num_misses as usize).max(1);
        let k16_in = self.hidden / 16;
        let k16_mid = self.inter / 16;
        let out_cols_in = k16_in.div_ceil(4) * 4;
        let out_cols_mid = k16_mid.div_ceil(4) * 4;

        let all_gate_up_same = pool.all_gate_up_same_in_scale();
        if all_gate_up_same {
            phonon_kernels::nvfp4_quant_grouped_act_single_indirect_dev(
                mlp_in_dev,
                &self.pair_tok_idx_dev,
                &self.pair_gate_scale_dev,
                &self.plan_num_pairs_dev,
                &mut self.act_gate_codes_dev,
                &mut self.act_gate_scales_dev,
                max_miss_pairs,
                k16_in,
                compute_stream,
            )
            .map_err(|e| EngineError::Invalid(format!("CUDA error: {e}")))?;
        } else {
            phonon_kernels::nvfp4_quant_grouped_act_pair_indirect_dev(
                mlp_in_dev,
                &self.pair_tok_idx_dev,
                &self.pair_gate_scale_dev,
                &self.pair_up_scale_dev,
                &self.plan_num_pairs_dev,
                &mut self.act_gate_codes_dev,
                &mut self.act_gate_scales_dev,
                &mut self.act_up_codes_dev,
                &mut self.act_up_scales_dev,
                max_miss_pairs,
                k16_in,
                compute_stream,
            )
            .map_err(|e| EngineError::Invalid(format!("CUDA error: {e}")))?;
        }

        let (up_c, up_s) = if all_gate_up_same {
            (&self.act_gate_codes_dev, &self.act_gate_scales_dev)
        } else {
            (&self.act_up_codes_dev, &self.act_up_scales_dev)
        };
        phonon_kernels::nvfp4_fused_gate_up_silu_quant_decode_indirect_dev(
            &self.act_gate_codes_dev,
            &self.act_gate_scales_dev,
            up_c,
            up_s,
            &self.plan_gate_up_descs_dev,
            &self.plan_num_groups_dev,
            &self.pair_down_scale_dev,
            &mut self.mid_codes_dev,
            &mut self.mid_scales_dev,
            max_miss_groups,
            self.inter,
            k16_in,
            out_cols_in,
            compute_stream,
        )
        .map_err(|e| EngineError::Invalid(format!("CUDA error: {e}")))?;

        phonon_kernels::nvfp4_grouped_gemm_decode_direct_indirect_off_dev(
            &self.mid_codes_dev,
            &self.mid_scales_dev,
            &self.groups_down_dev,
            &self.plan_num_groups_dev,
            &mut self.down_out_dev,
            (num_hit_pairs as usize) * self.hidden,
            max_miss_groups,
            self.hidden,
            k16_mid,
            out_cols_mid,
            compute_stream,
        )
        .map_err(|e| EngineError::Invalid(format!("CUDA error: {e}")))
    }

    /// Launch indirect weighted reduction across all hit + miss down_out slots into mlp_out_dev.
    pub fn launch_tiered_reduce_dev(
        &mut self,
        routed_weights_dev: &DeviceBuf,
        mlp_out_dev: &mut DeviceBuf,
        t: usize,
        compute_stream: &CudaStream,
    ) -> EngineResult<()> {
        phonon_kernels::moe_weighted_reduce_indirect_dev(
            &self.down_out_dev,
            &self.tok_pair_slots_dev,
            routed_weights_dev,
            std::ptr::null(),
            mlp_out_dev,
            t,
            self.top_k,
            self.hidden,
            compute_stream,
        )
        .map_err(|e| EngineError::Invalid(format!("CUDA error: {e}")))
    }

    pub fn forward_layer_tiered_dev(
        &mut self,
        weights: &EngineWeights,
        pool: &ExpertPool,
        layer_idx: usize,
        mlp_in_dev: &DeviceBuf,
        routed_ids: &[u32],
        routed_weights: &[f32],
        mlp_out_dev: &mut DeviceBuf,
        t: usize,
        compute_stream: &CudaStream,
    ) -> EngineResult<()> {
        assert!(
            t <= self.max_chunk_tokens,
            "MoE chunk {t} > max {}",
            self.max_chunk_tokens
        );
        let _prof_t0 = if self.stats_enabled {
            Some(std::time::Instant::now())
        } else {
            None
        };
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        let total_pairs = t * self.top_k;
        let k16_in = self.hidden / 16;

        // For decode/verify with LRU active, deduplicate active experts and launch copy_stream
        // H2D IMMEDIATELY before building buckets/descriptors so PCIe DMA overlaps with
        // shared_expert, moe.prep, act_quant, and ready VRAM expert GEMMs.
        let mut lru_waited = false;
        let fast_lru = t <= 16 && pool.lru_active();
        if fast_lru {
            self.decode_active_ids.clear();
            let mut seen_mask = [0u64; 8];
            for &eid in &routed_ids[..total_pairs] {
                let e = eid as usize;
                if e < 512 {
                    let bit = 1u64 << (e & 63);
                    if (seen_mask[e >> 6] & bit) == 0 {
                        seen_mask[e >> 6] |= bit;
                        self.decode_active_ids.push(e);
                    }
                } else if !self.decode_active_ids.contains(&e) {
                    self.decode_active_ids.push(e);
                }
            }
            pool.promote_decode_experts_into(
                layer_idx,
                &self.decode_active_ids,
                &mut self.decode_transfers,
                &mut self.decode_locs,
            );
            if !self.decode_transfers.is_empty() {
                lru_waited = true;
                pool.copy_lru_transfers_async(&self.decode_transfers, &self.copy_stream)?;
                event_record(&self.lru_h2d_done, &self.copy_stream).map_err(map_err)?;
            }
        }

        // Fast grouping: flat linear scan for decode/verify (t <= 16), counting-sort buckets
        // indexed by expert id (ascending, same order as a sorted map) for larger chunks.
        let mut entries_flat: Vec<(u32, Vec<(usize, usize)>)> =
            Vec::with_capacity(total_pairs.min(64));
        if t <= 16 {
            for tok in 0..t {
                for slot in 0..self.top_k {
                    let eid = routed_ids[tok * self.top_k + slot];
                    if let Some((_, ps)) = entries_flat.iter_mut().find(|(e, _)| *e == eid) {
                        ps.push((tok, slot));
                    } else {
                        entries_flat.push((eid, vec![(tok, slot)]));
                    }
                }
            }
        } else {
            let ids = &routed_ids[..total_pairs];
            let n_exp = ids.iter().copied().max().map_or(0, |m| m as usize + 1);
            let mut counts = vec![0usize; n_exp];
            for &eid in ids {
                counts[eid as usize] += 1;
            }
            let mut by_exp: Vec<Vec<(usize, usize)>> = counts
                .iter()
                .map(|&c| {
                    if c > 0 {
                        Vec::with_capacity(c)
                    } else {
                        Vec::new()
                    }
                })
                .collect();
            for tok in 0..t {
                for slot in 0..self.top_k {
                    let eid = ids[tok * self.top_k + slot];
                    by_exp[eid as usize].push((tok, slot));
                }
            }
            entries_flat.extend(
                by_exp
                    .into_iter()
                    .enumerate()
                    .filter(|(_, v)| !v.is_empty())
                    .map(|(e, v)| (e as u32, v)),
            );
        }

        let mut ready_vram_entries: Vec<(u32, *const u8, Vec<(usize, usize)>)> = Vec::new();
        let mut promoted_lru_entries: Vec<(u32, *const u8, Vec<(usize, usize)>)> = Vec::new();
        let mut stream_entries: Vec<(u32, ExpertLoc, Vec<(usize, usize)>)> = Vec::new();
        if fast_lru {
            // Overlap ready VRAM experts with in-flight copy_stream H2D whenever >= 1 expert is transferring.
            let split_overlap =
                !self.decode_transfers.is_empty() && (t > 1 || self.split_t1_overlap);
            let mut n_hits = 0u64;
            let mut n_prom = 0u64;
            for ((eid, pairs), &loc) in entries_flat.into_iter().zip(self.decode_locs.iter()) {
                match loc {
                    ExpertLoc::Vram { ptr, .. } => {
                        let is_prom = self
                            .decode_transfers
                            .iter()
                            .any(|tr| tr.expert == eid as usize);
                        if is_prom {
                            n_prom += 1;
                        } else {
                            n_hits += 1;
                        }
                        if split_overlap && !is_prom {
                            ready_vram_entries.push((eid, ptr, pairs));
                        } else if split_overlap || lru_waited {
                            promoted_lru_entries.push((eid, ptr, pairs));
                        } else {
                            ready_vram_entries.push((eid, ptr, pairs));
                        }
                    }
                    ExpertLoc::PinnedRam { .. } | ExpertLoc::Ssd { .. } => {
                        stream_entries.push((eid, loc, pairs))
                    }
                }
            }
            if self.stats_enabled {
                if layer_idx < 64 {
                    self.stats.per_layer_promotes[layer_idx] += n_prom;
                }
                if t == 1 {
                    self.stats.t1_layers += 1;
                    self.stats.t1_hits += n_hits;
                    self.stats.t1_promotes += n_prom;
                } else {
                    self.stats.tv_layers += 1;
                    self.stats.tv_hits += n_hits;
                    self.stats.tv_promotes += n_prom;
                }
            }
        } else {
            let active_ids: Vec<usize> =
                entries_flat.iter().map(|(eid, _)| *eid as usize).collect();
            let locs = pool.locs_for_experts(layer_idx, &active_ids);
            for ((eid, pairs), loc) in entries_flat.into_iter().zip(locs) {
                match loc {
                    ExpertLoc::Vram { ptr, .. } => ready_vram_entries.push((eid, ptr, pairs)),
                    ExpertLoc::PinnedRam { .. } | ExpertLoc::Ssd { .. } => {
                        stream_entries.push((eid, loc, pairs))
                    }
                }
            }
        }

        self.last_vram_experts += (ready_vram_entries.len() + promoted_lru_entries.len()) as u64;
        self.last_stream_experts += stream_entries.len() as u64;
        let mut ready_vram_buckets: Vec<ExpertBucket> =
            Vec::with_capacity(ready_vram_entries.len());
        let mut ready_vram_ptrs: Vec<*const u8> = Vec::with_capacity(ready_vram_entries.len());
        let mut promoted_lru_buckets: Vec<ExpertBucket> =
            Vec::with_capacity(promoted_lru_entries.len());
        let mut promoted_lru_ptrs: Vec<*const u8> = Vec::with_capacity(promoted_lru_entries.len());
        let mut stream_buckets: Vec<(ExpertBucket, ExpertLoc)> =
            Vec::with_capacity(stream_entries.len());

        let mut pair_tok_idx = std::mem::take(&mut self.scratch_pair_tok_idx);
        pair_tok_idx.clear();
        let mut tok_pair_slots = std::mem::take(&mut self.scratch_tok_pair_slots);
        tok_pair_slots.clear();
        tok_pair_slots.resize(total_pairs, 0u32);
        let mut gate_in_scales = std::mem::take(&mut self.scratch_gate_in_scales);
        gate_in_scales.clear();
        gate_in_scales.resize(total_pairs, 0.0f32);
        let mut up_in_scales = std::mem::take(&mut self.scratch_up_in_scales);
        up_in_scales.clear();
        up_in_scales.resize(total_pairs, 0.0f32);
        let mut down_in_scales = std::mem::take(&mut self.scratch_down_in_scales);
        down_in_scales.clear();
        down_in_scales.resize(total_pairs, 0.0f32);
        let mut all_gate_up_same = true;
        let mut x_offset = 0u32;

        for (eid, ptr, pairs) in ready_vram_entries {
            let m_e = pairs.len() as u32;
            let erec = weights
                .expert_record(layer_idx, eid as usize)
                .ok_or_else(|| {
                    EngineError::Invalid(format!("missing expert ({layer_idx}, {eid})"))
                })?;
            if (erec.gate.input_scale - erec.up.input_scale).abs() != 0.0 {
                all_gate_up_same = false;
            }
            for &(tok, slot) in &pairs {
                let p = pair_tok_idx.len();
                tok_pair_slots[tok * self.top_k + slot] = p as u32;
                pair_tok_idx.push(tok as u32);
                gate_in_scales[p] = erec.gate.input_scale;
                up_in_scales[p] = erec.up.input_scale;
                down_in_scales[p] = erec.down.input_scale;
            }
            ready_vram_buckets.push(ExpertBucket {
                expert_id: eid,
                x_offset,
                m_e,
            });
            ready_vram_ptrs.push(ptr);
            x_offset += m_e;
        }
        let ready_vram_pairs = x_offset as usize;

        for (eid, ptr, pairs) in promoted_lru_entries {
            let m_e = pairs.len() as u32;
            let erec = weights
                .expert_record(layer_idx, eid as usize)
                .ok_or_else(|| {
                    EngineError::Invalid(format!("missing expert ({layer_idx}, {eid})"))
                })?;
            if (erec.gate.input_scale - erec.up.input_scale).abs() != 0.0 {
                all_gate_up_same = false;
            }
            for &(tok, slot) in &pairs {
                let p = pair_tok_idx.len();
                tok_pair_slots[tok * self.top_k + slot] = p as u32;
                pair_tok_idx.push(tok as u32);
                gate_in_scales[p] = erec.gate.input_scale;
                up_in_scales[p] = erec.up.input_scale;
                down_in_scales[p] = erec.down.input_scale;
            }
            promoted_lru_buckets.push(ExpertBucket {
                expert_id: eid,
                x_offset,
                m_e,
            });
            promoted_lru_ptrs.push(ptr);
            x_offset += m_e;
        }
        let promoted_lru_pairs = (x_offset as usize) - ready_vram_pairs;

        for (eid, loc, pairs) in stream_entries {
            let m_e = pairs.len() as u32;
            let erec = weights
                .expert_record(layer_idx, eid as usize)
                .ok_or_else(|| {
                    EngineError::Invalid(format!("missing expert ({layer_idx}, {eid})"))
                })?;
            if (erec.gate.input_scale - erec.up.input_scale).abs() != 0.0 {
                all_gate_up_same = false;
            }
            for &(tok, slot) in &pairs {
                let p = pair_tok_idx.len();
                tok_pair_slots[tok * self.top_k + slot] = p as u32;
                pair_tok_idx.push(tok as u32);
                gate_in_scales[p] = erec.gate.input_scale;
                up_in_scales[p] = erec.up.input_scale;
                down_in_scales[p] = erec.down.input_scale;
            }
            stream_buckets.push((
                ExpertBucket {
                    expert_id: eid,
                    x_offset,
                    m_e,
                },
                loc,
            ));
            x_offset += m_e;
        }

        // Check if cross-layer prefill prefetch already populated one vram_slot for this layer.
        let active_prefetch = self.prefetched.take();
        let mut pf_slot_opt: Option<usize> = None;
        let mut pf_buckets: Vec<ExpertBucket> = Vec::new();
        let mut pf_ptrs: Vec<*const u8> = Vec::new();
        let mut pf_pairs: usize = 0;

        if t > 4
            && let Some((pf_layer, pf_slot, pf_eids)) = active_prefetch
            && pf_layer == layer_idx
            && !pf_eids.is_empty()
        {
            let stride = self.layout.stride_bytes;
            let vram_base = self.vram_slots[pf_slot].as_ptr() as *const u8;
            let mut rem_stream = Vec::with_capacity(stream_buckets.len());
            for (b, loc) in stream_buckets.into_iter() {
                if let Some(&(_, sub_idx)) = pf_eids.iter().find(|&&(eid, _)| eid == b.expert_id) {
                    pf_pairs += b.m_e as usize;
                    pf_buckets.push(b);
                    pf_ptrs.push(unsafe { vram_base.add(sub_idx * stride) });
                } else {
                    rem_stream.push((b, loc));
                }
            }
            stream_buckets = rem_stream;
            if !pf_buckets.is_empty() {
                pf_slot_opt = Some(pf_slot);
            }
        }

        // Kick off first remaining streamed chunk H2D on copy_stream IMMEDIATELY
        // (overlaps with metadata staging + act quant + VRAM compute + prefetched compute!).
        let stream_chunk_experts = if stream_buckets.len() <= 8 {
            4.min(self.slot_experts)
        } else {
            self.slot_experts
        };
        let stream_chunks: Vec<&[(ExpertBucket, ExpertLoc)]> = if stream_buckets.is_empty() {
            Vec::new()
        } else {
            stream_buckets.chunks(stream_chunk_experts).collect()
        };
        let first_stream_slot = match pf_slot_opt {
            Some(pfs) => pfs ^ 1,
            None => 0,
        };
        let mut slot_used = [false, false];
        if !stream_chunks.is_empty() {
            self.enqueue_stream_chunk(weights, pool, stream_chunks[0], first_stream_slot, false)?;
        }

        // Stage routing metadata: for decode/verify (t <= 8, no stream_entries), pack ALL metadata
        // including ready/promoted descriptors into one contiguous <=4 KB H2D copy to meta_dev BEFORE
        // starting copy_stream LRU DMA, eliminating all PCIe contention during VRAM-expert GEMMs!
        let mut meta_off = 0usize;
        let as_bytes_u32 = |s: &[u32]| unsafe {
            std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s))
        };
        let as_bytes_f32 = |s: &[f32]| unsafe {
            std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s))
        };
        let as_bytes_desc = |d: &[Nvfp4GroupDesc]| unsafe {
            std::slice::from_raw_parts(d.as_ptr() as *const u8, std::mem::size_of_val(d))
        };
        let as_bytes_gu_desc = |d: &[Nvfp4GateUpDesc]| unsafe {
            std::slice::from_raw_parts(d.as_ptr() as *const u8, std::mem::size_of_val(d))
        };

        let use_vram_meta = t <= 8
            && stream_buckets.is_empty()
            && pf_slot_opt.is_none()
            && self.inter.is_multiple_of(16)
            && self.hidden.is_multiple_of(32)
            && (self.hidden / 16).is_multiple_of(4)
            && (self.inter / 16).is_multiple_of(4);

        let (
            pair_tok_idx_ptr,
            pair_gate_scale_ptr,
            pair_up_scale_ptr,
            pair_down_scale_ptr,
            tok_pair_slots_ptr,
            tok_weights_ptr,
            vram_ready_gu_ptr,
            vram_ready_dn_ptr,
            vram_prom_gu_ptr,
            vram_prom_dn_ptr,
        ) = if use_vram_meta {
            let off_tok = Self::stage_pinned_offset(&mut self.pinned_meta, &mut meta_off, as_bytes_u32(&pair_tok_idx))?;
            let off_gs = Self::stage_pinned_offset(&mut self.pinned_meta, &mut meta_off, as_bytes_f32(&gate_in_scales))?;
            let off_us = if !all_gate_up_same {
                Self::stage_pinned_offset(&mut self.pinned_meta, &mut meta_off, as_bytes_f32(&up_in_scales))?
            } else {
                off_gs
            };
            let off_ds = Self::stage_pinned_offset(&mut self.pinned_meta, &mut meta_off, as_bytes_f32(&down_in_scales))?;
            let off_slots = Self::stage_pinned_offset(&mut self.pinned_meta, &mut meta_off, as_bytes_u32(&tok_pair_slots))?;
            let off_w = Self::stage_pinned_offset(&mut self.pinned_meta, &mut meta_off, as_bytes_f32(routed_weights))?;

            let mut off_r_gu = 0usize;
            let mut off_r_dn = 0usize;
            if !ready_vram_buckets.is_empty() {
                self.fill_gu_dn_descs(weights, layer_idx, &ready_vram_buckets, &ready_vram_ptrs)?;
                off_r_gu = Self::stage_pinned_offset(&mut self.pinned_meta, &mut meta_off, as_bytes_gu_desc(&self.scratch_gu_descs))?;
                off_r_dn = Self::stage_pinned_offset(&mut self.pinned_meta, &mut meta_off, as_bytes_desc(&self.scratch_dn_descs))?;
            }
            let mut off_p_gu = 0usize;
            let mut off_p_dn = 0usize;
            if !promoted_lru_buckets.is_empty() {
                self.fill_gu_dn_descs(weights, layer_idx, &promoted_lru_buckets, &promoted_lru_ptrs)?;
                off_p_gu = Self::stage_pinned_offset(&mut self.pinned_meta, &mut meta_off, as_bytes_gu_desc(&self.scratch_gu_descs))?;
                off_p_dn = Self::stage_pinned_offset(&mut self.pinned_meta, &mut meta_off, as_bytes_desc(&self.scratch_dn_descs))?;
            }

            // Copy tiny metadata (~2-4 KB) from mapped pinned_meta to meta_dev using a 1-block SM
            // kernel on compute_stream so it NEVER stalls behind copy_stream on the H2D Copy Engine!
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            copy_mapped_to_dev(&mut self.meta_dev, &self.pinned_meta, meta_off, compute_stream)
                .map_err(map_err)?;

            let base = self.meta_dev.as_ptr() as *const u8;
            unsafe {
                (
                    base.add(off_tok) as *const u32,
                    base.add(off_gs) as *const f32,
                    base.add(off_us) as *const f32,
                    base.add(off_ds) as *const f32,
                    base.add(off_slots) as *const u32,
                    base.add(off_w) as *const f32,
                    base.add(off_r_gu) as *const std::ffi::c_void,
                    base.add(off_r_dn) as *const std::ffi::c_void,
                    base.add(off_p_gu) as *const std::ffi::c_void,
                    base.add(off_p_dn) as *const std::ffi::c_void,
                )
            }
        } else {
            let p_tok = Self::stage_mapped_meta(&mut self.pinned_meta, &mut meta_off, as_bytes_u32(&pair_tok_idx))? as *const u32;
            let p_gs = Self::stage_mapped_meta(&mut self.pinned_meta, &mut meta_off, as_bytes_f32(&gate_in_scales))? as *const f32;
            let p_us = if !all_gate_up_same {
                Self::stage_mapped_meta(&mut self.pinned_meta, &mut meta_off, as_bytes_f32(&up_in_scales))? as *const f32
            } else {
                p_gs
            };
            let p_ds = Self::stage_mapped_meta(&mut self.pinned_meta, &mut meta_off, as_bytes_f32(&down_in_scales))? as *const f32;
            let p_slots = Self::stage_mapped_meta(&mut self.pinned_meta, &mut meta_off, as_bytes_u32(&tok_pair_slots))? as *const u32;
            let p_w = Self::stage_mapped_meta(&mut self.pinned_meta, &mut meta_off, as_bytes_f32(routed_weights))? as *const f32;
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            (p_tok, p_gs, p_us, p_ds, p_slots, p_w, std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null())
        };
        self.scratch_pair_tok_idx = pair_tok_idx;
        self.scratch_tok_pair_slots = tok_pair_slots;
        self.scratch_gate_in_scales = gate_in_scales;
        self.scratch_up_in_scales = up_in_scales;
        self.scratch_down_in_scales = down_in_scales;

        // Quantize input activations directly from mlp_in_dev (zero activation H2D, zero Copy-Engine wait!)
        unsafe {
            nvfp4_quant_grouped_act_meta_ptr(
                mlp_in_dev,
                pair_tok_idx_ptr,
                pair_gate_scale_ptr,
                &mut self.act_gate_codes_dev,
                &mut self.act_gate_scales_dev,
                total_pairs,
                k16_in,
                compute_stream,
            )
            .map_err(map_err)?;
            if !all_gate_up_same {
                nvfp4_quant_grouped_act_meta_ptr(
                    mlp_in_dev,
                    pair_tok_idx_ptr,
                    pair_up_scale_ptr,
                    &mut self.act_up_codes_dev,
                    &mut self.act_up_scales_dev,
                    total_pairs,
                    k16_in,
                    compute_stream,
                )
                .map_err(map_err)?;
            }
        }

        // Launch already-resident VRAM experts immediately without waiting on LRU PCIe H2D,
        // overlapping VRAM-expert compute with copy_stream transfers at t > 1.
        if !ready_vram_buckets.is_empty() {
            if use_vram_meta {
                let k16_in = self.hidden / 16;
                let k16_mid = self.inter / 16;
                let out_cols_in = k16_in.div_ceil(4) * 4;
                let out_cols_mid = k16_mid.div_ceil(4) * 4;
                let (up_c, up_s) = if all_gate_up_same {
                    (&self.act_gate_codes_dev, &self.act_gate_scales_dev)
                } else {
                    (&self.act_up_codes_dev, &self.act_up_scales_dev)
                };
                unsafe {
                    nvfp4_fused_gate_up_silu_quant_decode_meta_ptr(
                        &self.act_gate_codes_dev,
                        &self.act_gate_scales_dev,
                        up_c,
                        up_s,
                        vram_ready_gu_ptr,
                        std::ptr::null(),
                        ready_vram_buckets.len() * (self.inter / 16),
                        pair_down_scale_ptr,
                        &mut self.mid_codes_dev,
                        &mut self.mid_scales_dev,
                        self.inter,
                        k16_in,
                        out_cols_in,
                        compute_stream,
                    )
                    .map_err(map_err)?;
                    nvfp4_grouped_gemm_decode_direct_meta_ptr(
                        &self.mid_codes_dev,
                        &self.mid_scales_dev,
                        vram_ready_dn_ptr,
                        std::ptr::null(),
                        ready_vram_buckets.len() * (self.hidden / 32),
                        &mut self.down_out_dev,
                        self.hidden,
                        k16_mid,
                        out_cols_mid,
                        compute_stream,
                    )
                    .map_err(map_err)?;
                }
            } else {
                let (gd, ud, dd) = self.build_descs_for_ptrs(
                    weights,
                    layer_idx,
                    &ready_vram_buckets,
                    &ready_vram_ptrs,
                )?;
                self.launch_grouped_gemm_batch_on(
                    &ready_vram_buckets,
                    &gd,
                    &ud,
                    &dd,
                    pair_down_scale_ptr,
                    0,
                    ready_vram_pairs,
                    all_gate_up_same,
                    &mut meta_off,
                    compute_stream,
                )?;
            }
        }

        if lru_waited {
            stream_wait_event(compute_stream, &self.lru_h2d_done).map_err(map_err)?;
        }
        if !promoted_lru_buckets.is_empty() {
            if use_vram_meta {
                let k16_in = self.hidden / 16;
                let k16_mid = self.inter / 16;
                let out_cols_in = k16_in.div_ceil(4) * 4;
                let out_cols_mid = k16_mid.div_ceil(4) * 4;
                let (up_c, up_s) = if all_gate_up_same {
                    (&self.act_gate_codes_dev, &self.act_gate_scales_dev)
                } else {
                    (&self.act_up_codes_dev, &self.act_up_scales_dev)
                };
                unsafe {
                    nvfp4_fused_gate_up_silu_quant_decode_meta_ptr(
                        &self.act_gate_codes_dev,
                        &self.act_gate_scales_dev,
                        up_c,
                        up_s,
                        vram_prom_gu_ptr,
                        std::ptr::null(),
                        promoted_lru_buckets.len() * (self.inter / 16),
                        pair_down_scale_ptr,
                        &mut self.mid_codes_dev,
                        &mut self.mid_scales_dev,
                        self.inter,
                        k16_in,
                        out_cols_in,
                        compute_stream,
                    )
                    .map_err(map_err)?;
                    nvfp4_grouped_gemm_decode_direct_meta_ptr(
                        &self.mid_codes_dev,
                        &self.mid_scales_dev,
                        vram_prom_dn_ptr,
                        std::ptr::null(),
                        promoted_lru_buckets.len() * (self.hidden / 32),
                        &mut self.down_out_dev,
                        self.hidden,
                        k16_mid,
                        out_cols_mid,
                        compute_stream,
                    )
                    .map_err(map_err)?;
                }
            } else {
                let (gd, ud, dd) = self.build_descs_for_ptrs(
                    weights,
                    layer_idx,
                    &promoted_lru_buckets,
                    &promoted_lru_ptrs,
                )?;
                self.launch_grouped_gemm_batch_on(
                    &promoted_lru_buckets,
                    &gd,
                    &ud,
                    &dd,
                    pair_down_scale_ptr,
                    ready_vram_pairs,
                    promoted_lru_pairs,
                    all_gate_up_same,
                    &mut meta_off,
                    compute_stream,
                )?;
            }
        }

        let mut last_used_slot: usize = 0;

        // Run cross-layer prefetched chunk (already resident in vram_slots[pf_slot]!).
        if self.profile_enabled && t >= 512 {
            self.prof_layers += 1;
            self.prof_tokens += t as u64;
        }
        if let Some(pf_slot) = pf_slot_opt {
            if self.profile_enabled && t >= 512 {
                stream_sync(compute_stream).map_err(map_err)?;
                let tw = std::time::Instant::now();
                stream_wait_event(compute_stream, &self.h2d_done[pf_slot]).map_err(map_err)?;
                stream_sync(compute_stream).map_err(map_err)?;
                self.prof_h2d_wait_ms += tw.elapsed().as_secs_f64() * 1000.0;
            } else {
                stream_wait_event(compute_stream, &self.h2d_done[pf_slot]).map_err(map_err)?;
            }
            let pf_pair_off = pf_buckets[0].x_offset as usize;
            let (gd, ud, dd) =
                self.build_descs_for_ptrs(weights, layer_idx, &pf_buckets, &pf_ptrs)?;
            self.launch_grouped_gemm_batch_on(
                &pf_buckets,
                &gd,
                &ud,
                &dd,
                pair_down_scale_ptr,
                pf_pair_off,
                pf_pairs,
                all_gate_up_same,
                &mut meta_off,
                compute_stream,
            )?;
            event_record(&self.compute_done[pf_slot], compute_stream).map_err(map_err)?;
            slot_used[pf_slot] = true;
            last_used_slot = pf_slot;
        }

        // Double-buffered streamed chunks (PinnedRam / Ssd)
        let stride = self.layout.stride_bytes;
        for (ci, chunk) in stream_chunks.iter().enumerate() {
            let s = if (ci & 1) == 0 {
                first_stream_slot
            } else {
                first_stream_slot ^ 1
            };
            if ci + 1 < stream_chunks.len() {
                let next_s = s ^ 1;
                self.enqueue_stream_chunk(
                    weights,
                    pool,
                    stream_chunks[ci + 1],
                    next_s,
                    slot_used[next_s],
                )?;
            }

            if self.profile_enabled && t >= 512 {
                stream_sync(compute_stream).map_err(map_err)?;
                let tw = std::time::Instant::now();
                stream_wait_event(compute_stream, &self.h2d_done[s]).map_err(map_err)?;
                stream_sync(compute_stream).map_err(map_err)?;
                self.prof_h2d_wait_ms += tw.elapsed().as_secs_f64() * 1000.0;
            } else {
                stream_wait_event(compute_stream, &self.h2d_done[s]).map_err(map_err)?;
            }

            let vram_base = self.vram_slots[s].as_ptr() as *const u8;
            let b_only: Vec<ExpertBucket> = chunk.iter().map(|(b, _)| b.clone()).collect();
            let ptrs: Vec<*const u8> = (0..chunk.len())
                .map(|ei| unsafe { vram_base.add(ei * stride) })
                .collect();
            let chunk_pair_off = b_only[0].x_offset as usize;
            let chunk_pairs: usize = b_only.iter().map(|b| b.m_e as usize).sum();
            let (gd, ud, dd) = self.build_descs_for_ptrs(weights, layer_idx, &b_only, &ptrs)?;
            self.launch_grouped_gemm_batch_on(
                &b_only,
                &gd,
                &ud,
                &dd,
                pair_down_scale_ptr,
                chunk_pair_off,
                chunk_pairs,
                all_gate_up_same,
                &mut meta_off,
                compute_stream,
            )?;

            event_record(&self.compute_done[s], compute_stream).map_err(map_err)?;
            slot_used[s] = true;
            last_used_slot = s;
        }

        // Cross-layer async expert prefetch for large prefill chunks (t >= 512):
        // overlap the first slot_experts PinnedRam experts of layer_idx + 1 on copy_stream
        // with this layer's reduce/hc_combine and next layer's GDN/QSA + router + shared_expert.
        if t >= 512 && layer_idx + 1 < pool.num_layers() {
            let next_layer = layer_idx + 1;
            let ram_exps = pool.ram_experts_for_layer(next_layer, self.slot_experts);
            if !ram_exps.is_empty() {
                let pf_slot = last_used_slot ^ 1;
                if slot_used[pf_slot] {
                    stream_wait_event(&self.copy_stream, &self.compute_done[pf_slot])
                        .map_err(map_err)?;
                }
                let mut pf_eids = Vec::with_capacity(ram_exps.len());
                for (sub_idx, (eid, slab, byte_off)) in ram_exps.into_iter().enumerate() {
                    let src = pool.pinned_slice(slab, byte_off);
                    copy_h2d_async(
                        &mut self.vram_slots[pf_slot],
                        sub_idx * stride,
                        src,
                        &self.copy_stream,
                    )
                    .map_err(map_err)?;
                    pf_eids.push((eid, sub_idx));
                }
                event_record(&self.h2d_done[pf_slot], &self.copy_stream).map_err(map_err)?;
                self.prefetched = Some((next_layer, pf_slot, pf_eids));
            }
        }

        // Deterministic 8-slot weighted reduction directly into caller's mlp_out_dev (zero D2H, zero sync!)
        unsafe {
            moe_weighted_reduce_meta_ptr(
                &self.down_out_dev,
                tok_pair_slots_ptr,
                tok_weights_ptr,
                mlp_out_dev,
                t,
                self.top_k,
                self.hidden,
                compute_stream,
            )
            .map_err(map_err)?;
        }

        if let Some(t0) = _prof_t0 {
            let dt = t0.elapsed().as_nanos() as u64;
            if t == 1 {
                self.stats.t1_cpu_ns += dt;
            } else if t <= 16 {
                self.stats.tv_cpu_ns += dt;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_macro_subbatch(
        &mut self,
        weights: &EngineWeights,
        layer_idx: usize,
        entries: &[(u32, *const u8, &[(usize, usize)])],
        mlp_in_dev: &DeviceBuf,
        routed_weights: &[f32],
        mlp_out_dev: &mut DeviceBuf,
        meta_off: &mut usize,
        compute_stream: &CudaStream,
    ) -> EngineResult<()> {
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        let k16_in = self.hidden / 16;
        let sub_pairs: usize = entries.iter().map(|(_, _, p)| p.len()).sum();
        if sub_pairs == 0 {
            return Ok(());
        }

        let mut buckets: Vec<ExpertBucket> = Vec::with_capacity(entries.len());
        let mut ptrs: Vec<*const u8> = Vec::with_capacity(entries.len());
        let mut pair_tok_idx: Vec<u32> = Vec::with_capacity(sub_pairs);
        let mut pair_weights: Vec<f32> = Vec::with_capacity(sub_pairs);
        let mut gate_in_scales: Vec<f32> = Vec::with_capacity(sub_pairs);
        let mut up_in_scales: Vec<f32> = Vec::with_capacity(sub_pairs);
        let mut down_in_scales: Vec<f32> = Vec::with_capacity(sub_pairs);
        let mut all_gate_up_same = true;
        let mut x_offset = 0u32;

        for &(eid, ptr, pairs) in entries {
            let m_e = pairs.len() as u32;
            let erec = weights
                .expert_record(layer_idx, eid as usize)
                .ok_or_else(|| {
                    EngineError::Invalid(format!("missing expert ({layer_idx}, {eid})"))
                })?;
            if (erec.gate.input_scale - erec.up.input_scale).abs() != 0.0 {
                all_gate_up_same = false;
            }
            for &(tok, slot) in pairs {
                pair_tok_idx.push(tok as u32);
                pair_weights.push(routed_weights[tok * self.top_k + slot]);
                gate_in_scales.push(erec.gate.input_scale);
                up_in_scales.push(erec.up.input_scale);
                down_in_scales.push(erec.down.input_scale);
            }
            buckets.push(ExpertBucket {
                expert_id: eid,
                x_offset,
                m_e,
            });
            ptrs.push(ptr);
            x_offset += m_e;
        }

        let as_bytes_u32 = |s: &[u32]| unsafe {
            std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s))
        };
        let as_bytes_f32 = |s: &[f32]| unsafe {
            std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s))
        };

        let pair_tok_idx_ptr =
            Self::stage_mapped_meta(&mut self.pinned_meta, meta_off, as_bytes_u32(&pair_tok_idx))?
                as *const u32;
        let pair_weights_ptr =
            Self::stage_mapped_meta(&mut self.pinned_meta, meta_off, as_bytes_f32(&pair_weights))?
                as *const f32;
        let pair_gate_scale_ptr = Self::stage_mapped_meta(
            &mut self.pinned_meta,
            meta_off,
            as_bytes_f32(&gate_in_scales),
        )? as *const f32;
        let pair_up_scale_ptr = if !all_gate_up_same {
            Self::stage_mapped_meta(&mut self.pinned_meta, meta_off, as_bytes_f32(&up_in_scales))?
                as *const f32
        } else {
            pair_gate_scale_ptr
        };
        let pair_down_scale_ptr = Self::stage_mapped_meta(
            &mut self.pinned_meta,
            meta_off,
            as_bytes_f32(&down_in_scales),
        )? as *const f32;
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);

        unsafe {
            nvfp4_quant_grouped_act_meta_ptr(
                mlp_in_dev,
                pair_tok_idx_ptr,
                pair_gate_scale_ptr,
                &mut self.act_gate_codes_dev,
                &mut self.act_gate_scales_dev,
                sub_pairs,
                k16_in,
                compute_stream,
            )
            .map_err(map_err)?;
            if !all_gate_up_same {
                nvfp4_quant_grouped_act_meta_ptr(
                    mlp_in_dev,
                    pair_tok_idx_ptr,
                    pair_up_scale_ptr,
                    &mut self.act_up_codes_dev,
                    &mut self.act_up_scales_dev,
                    sub_pairs,
                    k16_in,
                    compute_stream,
                )
                .map_err(map_err)?;
            }
        }

        let (gd, ud, dd) = self.build_descs_for_ptrs(weights, layer_idx, &buckets, &ptrs)?;
        self.launch_grouped_gemm_batch_on(
            &buckets,
            &gd,
            &ud,
            &dd,
            pair_down_scale_ptr,
            0,
            sub_pairs,
            all_gate_up_same,
            meta_off,
            compute_stream,
        )?;

        // Build deterministic per-token CSR over this sub-batch's pairs (zero atomics, float4).
        let max_tok = pair_tok_idx.iter().copied().max().unwrap_or(0) as usize;
        let mut tok_counts = vec![0u32; max_tok + 1];
        for &tok in &pair_tok_idx {
            tok_counts[tok as usize] += 1;
        }
        let mut active_toks: Vec<u32> = Vec::new();
        let mut tok_to_ai = vec![u32::MAX; max_tok + 1];
        let mut tok_offsets: Vec<u32> = Vec::new();
        let mut running = 0u32;
        for (tok, &c) in tok_counts.iter().enumerate() {
            if c > 0 {
                tok_to_ai[tok] = active_toks.len() as u32;
                active_toks.push(tok as u32);
                tok_offsets.push(running);
                running += c;
            }
        }
        tok_offsets.push(running);
        let mut tok_pairs = vec![0u32; sub_pairs];
        let mut tok_weights = vec![0.0f32; sub_pairs];
        let mut cursor = tok_offsets[..active_toks.len()].to_vec();
        for (p, (&tok, &w)) in pair_tok_idx.iter().zip(pair_weights.iter()).enumerate() {
            let ai = tok_to_ai[tok as usize] as usize;
            let dst = cursor[ai] as usize;
            tok_pairs[dst] = p as u32;
            tok_weights[dst] = w;
            cursor[ai] += 1;
        }

        let active_toks_ptr =
            Self::stage_mapped_meta(&mut self.pinned_meta, meta_off, as_bytes_u32(&active_toks))?
                as *const u32;
        let tok_offsets_ptr =
            Self::stage_mapped_meta(&mut self.pinned_meta, meta_off, as_bytes_u32(&tok_offsets))?
                as *const u32;
        let tok_pairs_ptr =
            Self::stage_mapped_meta(&mut self.pinned_meta, meta_off, as_bytes_u32(&tok_pairs))?
                as *const u32;
        let tok_weights_ptr =
            Self::stage_mapped_meta(&mut self.pinned_meta, meta_off, as_bytes_f32(&tok_weights))?
                as *const f32;
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);

        let _ = pair_weights_ptr;
        unsafe {
            phonon_kernels::moe_csr_add_pairs_meta_ptr(
                &self.down_out_dev,
                active_toks_ptr,
                tok_offsets_ptr,
                tok_pairs_ptr,
                tok_weights_ptr,
                mlp_out_dev,
                active_toks.len(),
                self.hidden,
                compute_stream,
            )
            .map_err(map_err)?;
        }
        Ok(())
    }

    /// Prefetch the first slot_experts PinnedRam experts of layer_idx into vram_slots[0]
    /// on copy_stream so H2D overlaps with all micro-chunks of attention/GDN/QSA and HC.
    pub fn prefetch_layer_ram_experts_macro(
        &mut self,
        pool: &ExpertPool,
        layer_idx: usize,
    ) -> EngineResult<()> {
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        self.prefetched = None;
        let ram_exps = pool.ram_experts_for_layer(layer_idx, self.slot_experts);
        if ram_exps.is_empty() {
            return Ok(());
        }
        let pf_slot = 0usize;
        let stride = self.layout.stride_bytes;
        let mut pf_eids = Vec::with_capacity(ram_exps.len());
        for (sub_idx, (eid, slab, byte_off)) in ram_exps.into_iter().enumerate() {
            let src = pool.pinned_slice(slab, byte_off);
            copy_h2d_async(
                &mut self.vram_slots[pf_slot],
                sub_idx * stride,
                src,
                &self.copy_stream,
            )
            .map_err(map_err)?;
            pf_eids.push((eid, sub_idx));
        }
        event_record(&self.h2d_done[pf_slot], &self.copy_stream).map_err(map_err)?;
        self.prefetched = Some((layer_idx, pf_slot, pf_eids));
        Ok(())
    }

    /// Expert-amortized macro-batch MoE forward across up to 8K–16K tokens.
    /// Streams each RAM-resident expert over PCIe at most ONCE per macro-batch and
    /// accumulates weighted expert outputs directly into mlp_out_dev.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_layer_macro_dev(
        &mut self,
        weights: &EngineWeights,
        pool: &ExpertPool,
        layer_idx: usize,
        mlp_in_dev: &DeviceBuf,
        routed_ids: &[u32],
        routed_weights: &[f32],
        mlp_out_dev: &mut DeviceBuf,
        m: usize,
        compute_stream: &CudaStream,
    ) -> EngineResult<()> {
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        if self.profile_enabled {
            self.prof_layers += 1;
            self.prof_tokens += m as u64;
        }
        let prefetched = self.prefetched.take();
        let total_pairs = m * self.top_k;
        let max_pairs = self.max_chunk_tokens * self.top_k;
        let stride = self.layout.stride_bytes;

        let ids = &routed_ids[..total_pairs];
        let n_exp = ids.iter().copied().max().map_or(0, |v| v as usize + 1);
        let mut counts = vec![0usize; n_exp];
        for &eid in ids {
            counts[eid as usize] += 1;
        }
        let mut by_exp: Vec<Vec<(usize, usize)>> = counts
            .iter()
            .map(|&c| {
                if c > 0 {
                    Vec::with_capacity(c)
                } else {
                    Vec::new()
                }
            })
            .collect();
        for tok in 0..m {
            for slot in 0..self.top_k {
                let eid = ids[tok * self.top_k + slot];
                by_exp[eid as usize].push((tok, slot));
            }
        }
        let entries_flat: Vec<(u32, Vec<(usize, usize)>)> = by_exp
            .into_iter()
            .enumerate()
            .filter(|(_, v)| !v.is_empty())
            .map(|(e, v)| (e as u32, v))
            .collect();

        let active_ids: Vec<usize> = entries_flat.iter().map(|(e, _)| *e as usize).collect();
        let locs = pool.locs_for_experts(layer_idx, &active_ids);

        let (pf_slot_opt, pf_map): (Option<usize>, Vec<Option<usize>>) = match prefetched {
            Some((pf_l, pf_s, pf_eids)) if pf_l == layer_idx => {
                let mut map = vec![None; n_exp.max(256)];
                for (eid, sub_idx) in pf_eids {
                    if (eid as usize) < map.len() {
                        map[eid as usize] = Some(sub_idx);
                    }
                }
                (Some(pf_s), map)
            }
            _ => (None, Vec::new()),
        };

        let mut vram_entries: Vec<(u32, *const u8, Vec<(usize, usize)>)> = Vec::new();
        let mut pf_entries: Vec<(u32, *const u8, Vec<(usize, usize)>)> = Vec::new();
        let mut ram_entries: Vec<(u32, ExpertLoc, Vec<(usize, usize)>)> = Vec::new();
        let pf_base = pf_slot_opt.map(|s| self.vram_slots[s].as_ptr() as *const u8);
        for ((eid, pairs), loc) in entries_flat.into_iter().zip(locs) {
            match loc {
                ExpertLoc::Vram { ptr, .. } => vram_entries.push((eid, ptr, pairs)),
                ExpertLoc::PinnedRam { .. } | ExpertLoc::Ssd { .. } => {
                    if let (Some(base), Some(&Some(sub_idx))) = (pf_base, pf_map.get(eid as usize))
                    {
                        let ptr = unsafe { base.add(sub_idx * stride) };
                        pf_entries.push((eid, ptr, pairs));
                    } else {
                        ram_entries.push((eid, loc, pairs));
                    }
                }
            }
        }

        self.last_vram_experts += vram_entries.len() as u64;
        self.last_stream_experts += (pf_entries.len() + ram_entries.len()) as u64;

        let mut ram_chunks: Vec<Vec<(u32, ExpertLoc, Vec<(usize, usize)>)>> = Vec::new();
        let mut cur_chunk: Vec<(u32, ExpertLoc, Vec<(usize, usize)>)> = Vec::new();
        let mut cur_pairs = 0usize;
        for entry in ram_entries {
            let plen = entry.2.len();
            if !cur_chunk.is_empty()
                && (cur_chunk.len() >= self.slot_experts || cur_pairs + plen > max_pairs)
            {
                ram_chunks.push(std::mem::take(&mut cur_chunk));
                cur_pairs = 0;
            }
            cur_pairs += plen;
            cur_chunk.push(entry);
        }
        if !cur_chunk.is_empty() {
            ram_chunks.push(cur_chunk);
        }

        let first_stream_slot = match pf_slot_opt {
            Some(pf_s) if !pf_entries.is_empty() => pf_s ^ 1,
            _ => 0,
        };

        if !ram_chunks.is_empty() {
            let dummy0: Vec<(ExpertBucket, ExpertLoc)> = ram_chunks[0]
                .iter()
                .map(|(eid, loc, _)| {
                    (
                        ExpertBucket {
                            expert_id: *eid,
                            x_offset: 0,
                            m_e: 0,
                        },
                        *loc,
                    )
                })
                .collect();
            self.enqueue_stream_chunk(weights, pool, &dummy0, first_stream_slot, false)?;
        }

        let mut meta_off = 0usize;
        let mut slot_used = [false, false];

        {
            let mut batch: Vec<(u32, *const u8, &[(usize, usize)])> = Vec::new();
            let mut bpairs = 0usize;
            for (eid, ptr, pairs) in &vram_entries {
                if !batch.is_empty() && bpairs + pairs.len() > max_pairs {
                    self.run_macro_subbatch(
                        weights,
                        layer_idx,
                        &batch,
                        mlp_in_dev,
                        routed_weights,
                        mlp_out_dev,
                        &mut meta_off,
                        compute_stream,
                    )?;
                    batch.clear();
                    bpairs = 0;
                }
                bpairs += pairs.len();
                batch.push((*eid, *ptr, pairs.as_slice()));
            }
            if !batch.is_empty() {
                self.run_macro_subbatch(
                    weights,
                    layer_idx,
                    &batch,
                    mlp_in_dev,
                    routed_weights,
                    mlp_out_dev,
                    &mut meta_off,
                    compute_stream,
                )?;
            }
        }

        if let Some(pf_s) = pf_slot_opt
            && !pf_entries.is_empty()
        {
            if self.profile_enabled {
                stream_sync(compute_stream).map_err(map_err)?;
                let tw = std::time::Instant::now();
                stream_wait_event(compute_stream, &self.h2d_done[pf_s]).map_err(map_err)?;
                stream_sync(compute_stream).map_err(map_err)?;
                self.prof_h2d_wait_ms += tw.elapsed().as_secs_f64() * 1000.0;
            } else {
                stream_wait_event(compute_stream, &self.h2d_done[pf_s]).map_err(map_err)?;
            }
            let mut batch: Vec<(u32, *const u8, &[(usize, usize)])> = Vec::new();
            let mut bpairs = 0usize;
            for (eid, ptr, pairs) in &pf_entries {
                if !batch.is_empty() && bpairs + pairs.len() > max_pairs {
                    self.run_macro_subbatch(
                        weights,
                        layer_idx,
                        &batch,
                        mlp_in_dev,
                        routed_weights,
                        mlp_out_dev,
                        &mut meta_off,
                        compute_stream,
                    )?;
                    batch.clear();
                    bpairs = 0;
                }
                bpairs += pairs.len();
                batch.push((*eid, *ptr, pairs.as_slice()));
            }
            if !batch.is_empty() {
                self.run_macro_subbatch(
                    weights,
                    layer_idx,
                    &batch,
                    mlp_in_dev,
                    routed_weights,
                    mlp_out_dev,
                    &mut meta_off,
                    compute_stream,
                )?;
            }
            event_record(&self.compute_done[pf_s], compute_stream).map_err(map_err)?;
            slot_used[pf_s] = true;
        }

        for (ci, chunk) in ram_chunks.iter().enumerate() {
            let s = if (ci & 1) == 0 {
                first_stream_slot
            } else {
                first_stream_slot ^ 1
            };
            if ci + 1 < ram_chunks.len() {
                let next_s = s ^ 1;
                let dummyn: Vec<(ExpertBucket, ExpertLoc)> = ram_chunks[ci + 1]
                    .iter()
                    .map(|(eid, loc, _)| {
                        (
                            ExpertBucket {
                                expert_id: *eid,
                                x_offset: 0,
                                m_e: 0,
                            },
                            *loc,
                        )
                    })
                    .collect();
                self.enqueue_stream_chunk(weights, pool, &dummyn, next_s, slot_used[next_s])?;
            }
            if self.profile_enabled {
                stream_sync(compute_stream).map_err(map_err)?;
                let tw = std::time::Instant::now();
                stream_wait_event(compute_stream, &self.h2d_done[s]).map_err(map_err)?;
                stream_sync(compute_stream).map_err(map_err)?;
                self.prof_h2d_wait_ms += tw.elapsed().as_secs_f64() * 1000.0;
            } else {
                stream_wait_event(compute_stream, &self.h2d_done[s]).map_err(map_err)?;
            }
            let vram_base = self.vram_slots[s].as_ptr() as *const u8;
            let batch: Vec<(u32, *const u8, &[(usize, usize)])> = chunk
                .iter()
                .enumerate()
                .map(|(ei, (eid, _, pairs))| {
                    let ptr = unsafe { vram_base.add(ei * stride) };
                    (*eid, ptr, pairs.as_slice())
                })
                .collect();
            self.run_macro_subbatch(
                weights,
                layer_idx,
                &batch,
                mlp_in_dev,
                routed_weights,
                mlp_out_dev,
                &mut meta_off,
                compute_stream,
            )?;
            event_record(&self.compute_done[s], compute_stream).map_err(map_err)?;
            slot_used[s] = true;
        }

        for s in 0..2 {
            if slot_used[s] {
                stream_wait_event(&self.copy_stream, &self.compute_done[s]).map_err(map_err)?;
            }
        }
        Ok(())
    }
}
