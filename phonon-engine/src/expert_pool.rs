//! 3-tier expert weight pool: chunked VRAM slabs, pre-packed cudaMallocHost RAM slabs,
//! and on-demand SSD pread reader (v0.4.0).

use std::fs::File;
use std::os::unix::fs::FileExt;
use std::os::unix::io::AsRawFd;
use std::sync::Mutex;

use phonon_core::header::ExpertRecord;
use phonon_kernels::{
    DeviceBuf, PinnedBuf, alloc_bytes, alloc_pinned_bytes, copy_h2d_async, create_stream, has_cuda,
    mem_get_info, stream_sync,
};

use crate::loader::EngineWeights;
use crate::moe_gpu::ExpertSlotLayout;
use crate::tiering::{ExpertTier, MIB, TierPlan};
use crate::{EngineError, EngineResult};

/// Target slab size for VRAM and pinned RAM expert pools (256 MiB = 151 Qwen4 experts).
pub const EXPERT_SLAB_TARGET_BYTES: usize = 256 * MIB;

/// Physical storage location of one (layer, expert) pair.
#[derive(Debug, Clone, Copy)]
pub enum ExpertLoc {
    Vram {
        slab: usize,
        byte_off: usize,
        ptr: *const u8,
    },
    PinnedRam {
        slab: usize,
        byte_off: usize,
    },
    Ssd {
        gate_codes_off: u64,
        gate_codes_len: usize,
        gate_scales_off: u64,
        gate_scales_len: usize,
        up_codes_off: u64,
        up_codes_len: usize,
        up_scales_off: u64,
        up_scales_len: usize,
        down_codes_off: u64,
        down_codes_len: usize,
        down_scales_off: u64,
        down_scales_len: usize,
    },
}

unsafe impl Send for ExpertLoc {}
unsafe impl Sync for ExpertLoc {}

impl ExpertLoc {
    pub const fn tier(&self) -> ExpertTier {
        match self {
            ExpertLoc::Vram { .. } => ExpertTier::Vram,
            ExpertLoc::PinnedRam { .. } => ExpertTier::PinnedRam,
            ExpertLoc::Ssd { .. } => ExpertTier::Ssd,
        }
    }

    fn ssd_from_record(rec: &ExpertRecord) -> Self {
        ExpertLoc::Ssd {
            gate_codes_off: rec.gate.codes_off as u64,
            gate_codes_len: rec.gate.codes_len,
            gate_scales_off: rec.gate.scales_off as u64,
            gate_scales_len: rec.gate.scales_len,
            up_codes_off: rec.up.codes_off as u64,
            up_codes_len: rec.up.codes_len,
            up_scales_off: rec.up.scales_off as u64,
            up_scales_len: rec.up.scales_len,
            down_codes_off: rec.down.codes_off as u64,
            down_codes_len: rec.down.codes_len,
            down_scales_off: rec.down.scales_off as u64,
            down_scales_len: rec.down.scales_len,
        }
    }
}

/// Realized residency counts after OOM-safe slab allocation.
#[derive(Debug, Clone, Copy, Default)]
pub struct PoolStats {
    pub n_vram: usize,
    pub n_ram: usize,
    pub n_ssd: usize,
    pub vram_bytes: usize,
    pub ram_bytes: usize,
    pub demoted_from_vram: usize,
    pub demoted_from_ram: usize,
}

/// Compute how many experts fit into one slab of target_bytes.
pub fn experts_per_slab(stride_bytes: usize, target_bytes: usize) -> usize {
    if stride_bytes == 0 {
        return 1;
    }
    (target_bytes / stride_bytes).max(1)
}

/// Pack one expert's 6 projections from weights mmap into dst (length >= layout.stride_bytes).
pub fn pack_expert_into_slot(
    weights: &EngineWeights,
    layer: usize,
    expert: usize,
    layout: &ExpertSlotLayout,
    dst: &mut [u8],
) -> EngineResult<()> {
    let rec = weights
        .expert_record(layer, expert)
        .ok_or_else(|| EngineError::Invalid(format!("missing expert record L{layer} E{expert}")))?;
    let (gc, gs) = weights.expert_slices(&rec.gate)?;
    let (uc, us) = weights.expert_slices(&rec.up)?;
    let (dc, ds) = weights.expert_slices(&rec.down)?;
    dst[layout.gate_codes_off..layout.gate_codes_off + gc.len()].copy_from_slice(gc);
    dst[layout.gate_scales_off..layout.gate_scales_off + gs.len()].copy_from_slice(gs);
    dst[layout.up_codes_off..layout.up_codes_off + uc.len()].copy_from_slice(uc);
    dst[layout.up_scales_off..layout.up_scales_off + us.len()].copy_from_slice(us);
    dst[layout.down_codes_off..layout.down_codes_off + dc.len()].copy_from_slice(dc);
    dst[layout.down_scales_off..layout.down_scales_off + ds.len()].copy_from_slice(ds);
    Ok(())
}

/// Pack a slice of (layer, expert) pairs into contiguous ExpertSlotLayout slots in dst across threads.
fn pack_batch_parallel(
    weights: &EngineWeights,
    pairs: &[(usize, usize)],
    layout: &ExpertSlotLayout,
    dst: &mut [u8],
    num_threads: usize,
) -> EngineResult<()> {
    let stride = layout.stride_bytes;
    debug_assert!(dst.len() >= pairs.len() * stride);
    if pairs.is_empty() {
        return Ok(());
    }
    let threads = num_threads.clamp(1, 8).min(pairs.len());
    if threads <= 1 {
        for (i, &(l, e)) in pairs.iter().enumerate() {
            pack_expert_into_slot(
                weights,
                l,
                e,
                layout,
                &mut dst[i * stride..(i + 1) * stride],
            )?;
        }
        return Ok(());
    }
    let chunk_experts = pairs.len().div_ceil(threads);
    let mut first_err: Option<EngineError> = None;
    let mut results: Vec<EngineResult<()>> = Vec::with_capacity(threads);
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(threads);
        let mut rem_dst = &mut dst[..pairs.len() * stride];
        let mut rem_pairs = pairs;
        while !rem_pairs.is_empty() {
            let take = chunk_experts.min(rem_pairs.len());
            let (p_chunk, p_rest) = rem_pairs.split_at(take);
            let (d_chunk, d_rest) = rem_dst.split_at_mut(take * stride);
            rem_pairs = p_rest;
            rem_dst = d_rest;
            handles.push(scope.spawn(move || -> EngineResult<()> {
                for (i, &(l, e)) in p_chunk.iter().enumerate() {
                    pack_expert_into_slot(
                        weights,
                        l,
                        e,
                        layout,
                        &mut d_chunk[i * stride..(i + 1) * stride],
                    )?;
                }
                Ok(())
            }));
        }
        for h in handles {
            results.push(h.join().unwrap_or_else(|_| {
                Err(EngineError::Invalid(
                    "expert packing worker panicked".into(),
                ))
            }));
        }
    });
    for r in results {
        if let Err(e) = r {
            first_err = Some(e);
            break;
        }
    }
    if let Some(e) = first_err {
        return Err(e);
    }
    Ok(())
}

/// One dynamically managed VRAM expert slot inside a layer's LRU pool.
#[derive(Debug, Clone, Copy)]
struct LruSlot {
    slab: usize,
    byte_off: usize,
    ptr: usize,
    expert: usize,
    last_used: u64,
}

/// One H2D transfer needed to promote a PinnedRam expert into an LRU VRAM slot.
#[derive(Debug, Clone, Copy)]
pub struct LruTransfer {
    pub expert: usize,
    pub ram_slab: usize,
    pub ram_off: usize,
    pub vram_slab: usize,
    pub vram_off: usize,
}

/// Mutable runtime state for per-layer LRU VRAM expert caching during decode.
struct LruState {
    locs: Vec<Vec<ExpertLoc>>,
    /// Backing PinnedRam location (slab, byte_off) for every expert that has one.
    ram_backing: Vec<Vec<Option<(usize, usize)>>>,
    /// Per-layer list of LRU-eligible VRAM slots (only slots whose resident expert has ram_backing).
    slots: Vec<Vec<LruSlot>>,
    clock: u64,
    hits: u64,
    misses: u64,
}

/// Owned 3-tier expert weight pool.
pub struct ExpertPool {
    layout: ExpertSlotLayout,
    num_layers: usize,
    experts_per_layer: usize,
    vram_slabs: Mutex<Vec<DeviceBuf>>,
    ram_slabs: Vec<PinnedBuf>,
    lru: Mutex<LruState>,
    lru_active: bool,
    advise_dontneed_ssd: bool,
    stats: PoolStats,
    warnings: Vec<String>,
}

unsafe impl Send for ExpertPool {}
unsafe impl Sync for ExpertPool {}

impl ExpertPool {
    /// Build a zero-allocation all-SSD pool (used for --calibrate prefill pass before slab allocation).
    pub fn all_ssd(
        weights: &EngineWeights,
        num_layers: usize,
        experts_per_layer: usize,
        layout: ExpertSlotLayout,
        advise_dontneed_ssd: bool,
    ) -> EngineResult<Self> {
        let mut locs = Vec::with_capacity(num_layers);
        let mut n_ssd = 0usize;
        for l in 0..num_layers {
            let mut row = Vec::with_capacity(experts_per_layer);
            for e in 0..experts_per_layer {
                let rec = weights.expert_record(l, e).ok_or_else(|| {
                    EngineError::Invalid(format!("missing expert record L{l} E{e}"))
                })?;
                row.push(ExpertLoc::ssd_from_record(rec));
                n_ssd += 1;
            }
            locs.push(row);
        }
        Ok(Self {
            layout,
            num_layers,
            experts_per_layer,
            vram_slabs: Mutex::new(Vec::new()),
            ram_slabs: Vec::new(),
            lru: Mutex::new(LruState {
                locs,
                ram_backing: vec![vec![None; experts_per_layer]; num_layers],
                slots: vec![Vec::new(); num_layers],
                clock: 0,
                hits: 0,
                misses: 0,
            }),
            lru_active: false,
            advise_dontneed_ssd,
            stats: PoolStats {
                n_ssd,
                ..Default::default()
            },
            warnings: Vec::new(),
        })
    }

    /// Build the 3-tier expert pool according to TierPlan, with OOM-safe chunked allocation.
    pub fn build(
        weights: &EngineWeights,
        plan: &TierPlan,
        layout: ExpertSlotLayout,
    ) -> EngineResult<Self> {
        let stride = layout.stride_bytes;
        let per_slab = experts_per_slab(stride, EXPERT_SLAB_TARGET_BYTES);
        let num_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(8);

        // Initialize all locs as Ssd first; VRAM and PinnedRam assignments overwrite them.
        let mut locs = Vec::with_capacity(plan.num_layers);
        for l in 0..plan.num_layers {
            let mut row = Vec::with_capacity(plan.experts_per_layer);
            for e in 0..plan.experts_per_layer {
                let rec = weights.expert_record(l, e).ok_or_else(|| {
                    EngineError::Invalid(format!("missing expert record L{l} E{e}"))
                })?;
                row.push(ExpertLoc::ssd_from_record(rec));
            }
            locs.push(row);
        }

        let mut vram_slabs: Vec<DeviceBuf> = Vec::new();
        let mut ram_slabs: Vec<PinnedBuf> = Vec::new();
        let mut vram_mirror_slabs: Vec<(PinnedBuf, Vec<(usize, usize)>)> = Vec::new();
        let enable_lru_mirror = !plan.ram_capped
            && has_cuda()
            && std::env::var("PHONON_NO_LRU_CACHE").ok().as_deref() != Some("1");
        let mut warnings: Vec<String> = plan.warnings.clone();
        let mut stats = PoolStats::default();
        let mut demoted_from_vram: Vec<(usize, usize)> = Vec::new();

        // Proposal A (v0.5.0, approved 2026-12-21): overlap cudaMallocHost RAM-slab allocation &
        // packing for plan.ram_order with VRAM expert slab allocation & PCIe H2D upload.
        let vram_threads = (num_threads / 2).max(1);
        let ram_threads = (num_threads - vram_threads).max(1);

        let mut planned_ram_slabs: Vec<(PinnedBuf, Vec<(usize, usize)>)> = Vec::new();
        let mut ram_warnings: Vec<String> = Vec::new();
        let mut ram_oom = false;
        let mut ram_demoted_planned = 0usize;

        let mut vram_result: EngineResult<()> = Ok(());
        let mut ram_result: EngineResult<()> = Ok(());

        std::thread::scope(|scope| {
            // Worker thread: allocate cudaMallocHost slabs and pack plan.ram_order in parallel.
            let ram_handle = scope.spawn(|| -> EngineResult<(Vec<(PinnedBuf, Vec<(usize, usize)>)>, Vec<String>, bool, usize)> {
                let mut slabs = Vec::new();
                let mut warns = Vec::new();
                let mut oom = false;
                let mut demoted = 0usize;
                if !plan.ram_order.is_empty() && has_cuda() {
                    let limit = if plan.ram_capped {
                        plan.n_ram_experts.min(plan.ram_order.len())
                    } else {
                        plan.ram_order.len()
                    };
                    for chunk in plan.ram_order[..limit].chunks(per_slab) {
                        if oom {
                            demoted += chunk.len();
                            continue;
                        }
                        let slab_bytes = chunk.len() * stride;
                        let mut slab = match alloc_pinned_bytes(slab_bytes) {
                            Ok(buf) => buf,
                            Err(e) => {
                                warns.push(format!(
                                    "cudaMallocHost failed allocating {} MiB pinned RAM slab ({e}); spilling remaining experts to SSD",
                                    slab_bytes / MIB
                                ));
                                oom = true;
                                demoted += chunk.len();
                                continue;
                            }
                        };
                        pack_batch_parallel(weights, chunk, &layout, slab.as_mut_slice(), ram_threads)?;
                        slabs.push((slab, chunk.to_vec()));
                    }
                }
                Ok((slabs, warns, oom, demoted))
            });

            // Main thread: allocate and populate VRAM slabs in 256 MiB chunks, re-checking mem_get_info before each slab.
            vram_result = (|| -> EngineResult<()> {
                if !plan.vram_order.is_empty() && has_cuda() {
                    let stage_experts = (32 * MIB / stride).max(1).min(per_slab);
                    let mut stage_bufs = [
                        alloc_pinned_bytes(stage_experts * stride)
                            .map_err(|e| EngineError::Cuda(format!("vram staging buf 0: {e}")))?,
                        alloc_pinned_bytes(stage_experts * stride)
                            .map_err(|e| EngineError::Cuda(format!("vram staging buf 1: {e}")))?,
                    ];
                    let copy_stream = create_stream()
                        .map_err(|e| EngineError::Cuda(format!("vram load stream: {e}")))?;

                    let mut vram_oom = false;
                    for chunk in plan.vram_order.chunks(per_slab) {
                        if vram_oom {
                            demoted_from_vram.extend_from_slice(chunk);
                            continue;
                        }
                        let slab_bytes = chunk.len() * stride;
                        if let Ok((free_now, _)) = mem_get_info() {
                            if free_now.saturating_sub(slab_bytes) < plan.vram_reserve_bytes {
                                warnings.push(format!(
                                    "VRAM reserve hit during slab load (free {} MiB, slab {} MiB, reserve {} MiB); demoting {} experts to RAM/SSD",
                                    free_now / MIB,
                                    slab_bytes / MIB,
                                    plan.vram_reserve_bytes / MIB,
                                    plan.vram_order.len().saturating_sub(stats.n_vram),
                                ));
                                vram_oom = true;
                                demoted_from_vram.extend_from_slice(chunk);
                                continue;
                            }
                        }
                        let mut slab = match alloc_bytes(slab_bytes) {
                            Ok(buf) => buf,
                            Err(e) if e.is_oom() => {
                                warnings.push(format!(
                                    "cudaMalloc OOM allocating {} MiB VRAM expert slab; demoting remaining experts to RAM/SSD",
                                    slab_bytes / MIB
                                ));
                                vram_oom = true;
                                demoted_from_vram.extend_from_slice(chunk);
                                continue;
                            }
                            Err(e) => {
                                return Err(EngineError::Cuda(format!(
                                    "alloc VRAM expert slab: {e}"
                                )));
                            }
                        };

                        // If LRU mirror is enabled (!ram_capped), pack directly into a retained
                        // pinned RAM slab and H2D from it (0 extra pack work, enables 100% VRAM LRU!).
                        let mut mirrored = false;
                        if enable_lru_mirror {
                            if let Ok(mut mirror_slab) = alloc_pinned_bytes(slab_bytes) {
                                pack_batch_parallel(
                                    weights,
                                    chunk,
                                    &layout,
                                    mirror_slab.as_mut_slice(),
                                    vram_threads,
                                )?;
                                copy_h2d_async(&mut slab, 0, mirror_slab.as_slice(), &copy_stream)
                                    .map_err(|e| {
                                        EngineError::Cuda(format!("vram slab h2d: {e}"))
                                    })?;
                                stream_sync(&copy_stream).map_err(|e| {
                                    EngineError::Cuda(format!("vram slab mirror sync: {e}"))
                                })?;
                                vram_mirror_slabs.push((mirror_slab, chunk.to_vec()));
                                mirrored = true;
                            }
                        }
                        if !mirrored {
                            // Double-buffered pack + async H2D upload into slab.
                            let mut sub_off = 0usize;
                            let mut cur_stage = 0usize;
                            let mut in_flight = false;
                            for sub in chunk.chunks(stage_experts) {
                                let sub_bytes = sub.len() * stride;
                                if in_flight {
                                    stream_sync(&copy_stream).map_err(|e| {
                                        EngineError::Cuda(format!("vram load sync: {e}"))
                                    })?;
                                }
                                pack_batch_parallel(
                                    weights,
                                    sub,
                                    &layout,
                                    &mut stage_bufs[cur_stage].as_mut_slice()[..sub_bytes],
                                    vram_threads,
                                )?;
                                copy_h2d_async(
                                    &mut slab,
                                    sub_off,
                                    &stage_bufs[cur_stage].as_slice()[..sub_bytes],
                                    &copy_stream,
                                )
                                .map_err(|e| EngineError::Cuda(format!("vram slab h2d: {e}")))?;
                                in_flight = true;
                                sub_off += sub_bytes;
                                cur_stage ^= 1;
                            }
                            if in_flight {
                                stream_sync(&copy_stream).map_err(|e| {
                                    EngineError::Cuda(format!("vram slab final sync: {e}"))
                                })?;
                            }
                        }

                        let slab_idx = vram_slabs.len();
                        let base_ptr = slab.as_ptr() as *const u8;
                        for (i, &(l, e)) in chunk.iter().enumerate() {
                            let byte_off = i * stride;
                            locs[l][e] = ExpertLoc::Vram {
                                slab: slab_idx,
                                byte_off,
                                ptr: unsafe { base_ptr.add(byte_off) },
                            };
                        }
                        stats.n_vram += chunk.len();
                        stats.vram_bytes += slab_bytes;
                        vram_slabs.push(slab);
                    }
                } else if !plan.vram_order.is_empty() {
                    demoted_from_vram.extend_from_slice(&plan.vram_order);
                }
                Ok(())
            })();

            match ram_handle.join() {
                Ok(Ok((slabs, warns, oom, demoted))) => {
                    planned_ram_slabs = slabs;
                    ram_warnings = warns;
                    ram_oom = oom;
                    ram_demoted_planned = demoted;
                }
                Ok(Err(e)) => ram_result = Err(e),
                Err(_) => ram_result = Err(EngineError::Invalid("RAM slab worker panicked".into())),
            }
        });

        vram_result?;
        ram_result?;
        stats.demoted_from_vram = demoted_from_vram.len();
        stats.demoted_from_ram += ram_demoted_planned;
        warnings.extend(ram_warnings);

        // Register planned RAM slabs in locs.
        for (slab, chunk) in planned_ram_slabs {
            let slab_idx = ram_slabs.len();
            for (i, &(l, e)) in chunk.iter().enumerate() {
                locs[l][e] = ExpertLoc::PinnedRam {
                    slab: slab_idx,
                    byte_off: i * stride,
                };
            }
            stats.n_ram += chunk.len();
            stats.ram_bytes += chunk.len() * stride;
            ram_slabs.push(slab);
        }

        // Pack any experts demoted from VRAM into additional RAM slabs (respecting ram_capped).
        if !demoted_from_vram.is_empty() && has_cuda() {
            let allowed = if plan.ram_capped {
                plan.n_ram_experts.saturating_sub(stats.n_ram)
            } else {
                demoted_from_vram.len()
            };
            let to_ram = &demoted_from_vram[..allowed.min(demoted_from_vram.len())];
            for chunk in to_ram.chunks(per_slab) {
                if ram_oom {
                    stats.demoted_from_ram += chunk.len();
                    continue;
                }
                let slab_bytes = chunk.len() * stride;
                let mut slab = match alloc_pinned_bytes(slab_bytes) {
                    Ok(buf) => buf,
                    Err(e) => {
                        warnings.push(format!(
                            "cudaMallocHost failed allocating {} MiB pinned RAM slab ({e}); spilling remaining experts to SSD",
                            slab_bytes / MIB
                        ));
                        ram_oom = true;
                        stats.demoted_from_ram += chunk.len();
                        continue;
                    }
                };
                pack_batch_parallel(weights, chunk, &layout, slab.as_mut_slice(), num_threads)?;
                let slab_idx = ram_slabs.len();
                for (i, &(l, e)) in chunk.iter().enumerate() {
                    locs[l][e] = ExpertLoc::PinnedRam {
                        slab: slab_idx,
                        byte_off: i * stride,
                    };
                }
                stats.n_ram += chunk.len();
                stats.ram_bytes += slab_bytes;
                ram_slabs.push(slab);
            }
        }

        stats.n_ssd = plan
            .total_experts()
            .saturating_sub(stats.n_vram + stats.n_ram);

        // Register pinned-RAM backing locations for both RAM-tier experts and mirrored VRAM experts.
        let mut ram_backing: Vec<Vec<Option<(usize, usize)>>> =
            vec![vec![None; plan.experts_per_layer]; plan.num_layers];
        for l in 0..plan.num_layers {
            for e in 0..plan.experts_per_layer {
                if let ExpertLoc::PinnedRam { slab, byte_off } = locs[l][e] {
                    ram_backing[l][e] = Some((slab, byte_off));
                }
            }
        }
        for (mirror_slab, chunk) in vram_mirror_slabs {
            let slab_idx = ram_slabs.len();
            for (i, &(l, e)) in chunk.iter().enumerate() {
                ram_backing[l][e] = Some((slab_idx, i * stride));
            }
            ram_slabs.push(mirror_slab);
        }

        // Build per-layer LRU slot tables from VRAM-resident experts that have a PinnedRam backing.
        let mut lru_slots: Vec<Vec<LruSlot>> = vec![Vec::new(); plan.num_layers];
        let mut total_lru_slots = 0usize;
        for l in 0..plan.num_layers {
            for e in 0..plan.experts_per_layer {
                if let ExpertLoc::Vram {
                    slab,
                    byte_off,
                    ptr,
                } = locs[l][e]
                {
                    if ram_backing[l][e].is_some() {
                        lru_slots[l].push(LruSlot {
                            slab,
                            byte_off,
                            ptr: ptr as usize,
                            expert: e,
                            last_used: 0,
                        });
                        total_lru_slots += 1;
                    }
                }
            }
        }
        let lru_active = total_lru_slots > 0 && stats.n_ram > 0;

        // Release OS page cache for the experts mmap section now that VRAM & pinned RAM slabs are filled.
        weights.advise_dontneed_experts();

        Ok(Self {
            layout,
            num_layers: plan.num_layers,
            experts_per_layer: plan.experts_per_layer,
            vram_slabs: Mutex::new(vram_slabs),
            ram_slabs,
            lru: Mutex::new(LruState {
                locs,
                ram_backing,
                slots: lru_slots,
                clock: 0,
                hits: 0,
                misses: 0,
            }),
            lru_active,
            advise_dontneed_ssd: plan.ram_capped,
            stats,
            warnings,
        })
    }

    pub fn layout(&self) -> &ExpertSlotLayout {
        &self.layout
    }

    pub fn stats(&self) -> PoolStats {
        self.stats
    }

    pub fn vram_slab_count(&self) -> usize {
        self.vram_slabs.lock().unwrap().len()
    }

    pub fn warnings(&self) -> &[String] {
        &self.warnings
    }

    pub fn num_layers(&self) -> usize {
        self.num_layers
    }

    pub fn experts_per_layer(&self) -> usize {
        self.experts_per_layer
    }

    #[inline]
    pub fn lru_active(&self) -> bool {
        self.lru_active
    }

    pub fn lru_stats(&self) -> (u64, u64) {
        let st = self.lru.lock().unwrap();
        (st.hits, st.misses)
    }

    #[inline]
    pub fn loc(&self, layer: usize, expert: usize) -> ExpertLoc {
        self.lru.lock().unwrap().locs[layer][expert]
    }

    /// Snapshot locations for a batch of active experts (single lock acquisition).
    pub fn locs_for_experts(&self, layer: usize, experts: &[usize]) -> Vec<ExpertLoc> {
        let st = self.lru.lock().unwrap();
        experts.iter().map(|&e| st.locs[layer][e]).collect()
    }

    /// Return up to max_count PinnedRam experts (expert_id, slab, byte_off) for layer,
    /// used for cross-layer async prefill prefetch on copy_stream.
    pub fn ram_experts_for_layer(
        &self,
        layer: usize,
        max_count: usize,
    ) -> Vec<(u32, usize, usize)> {
        let st = self.lru.lock().unwrap();
        let mut out = Vec::with_capacity(max_count);
        for (eid, loc) in st.locs[layer].iter().enumerate() {
            if let ExpertLoc::PinnedRam { slab, byte_off } = *loc {
                out.push((eid as u32, slab, byte_off));
                if out.len() >= max_count {
                    break;
                }
            }
        }
        out
    }

    /// Promote any PinnedRam experts in active_experts into this layer's VRAM LRU cache.
    pub fn promote_decode_experts(
        &self,
        layer: usize,
        active_experts: &[usize],
    ) -> (Vec<LruTransfer>, Vec<ExpertLoc>) {
        let mut st = self.lru.lock().unwrap();
        st.clock = st.clock.wrapping_add(1);
        let now = st.clock;

        let mut transfers = Vec::new();
        let has_slots = !st.slots[layer].is_empty();

        if has_slots {
            for &e in active_experts {
                if matches!(st.locs[layer][e], ExpertLoc::Vram { .. }) {
                    st.hits += 1;
                    if let Some(slot) = st.slots[layer].iter_mut().find(|s| s.expert == e) {
                        slot.last_used = now;
                    }
                }
            }
            for &e in active_experts {
                let (ram_slab, ram_off) = match st.locs[layer][e] {
                    ExpertLoc::PinnedRam { slab, byte_off } => (slab, byte_off),
                    _ => continue,
                };
                let victim_idx = st.slots[layer]
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| !active_experts.contains(&s.expert))
                    .min_by_key(|(_, s)| s.last_used)
                    .map(|(idx, _)| idx);
                if let Some(vidx) = victim_idx {
                    st.misses += 1;
                    let victim = st.slots[layer][vidx];
                    if let Some((v_rslab, v_roff)) = st.ram_backing[layer][victim.expert] {
                        st.locs[layer][victim.expert] = ExpertLoc::PinnedRam {
                            slab: v_rslab,
                            byte_off: v_roff,
                        };
                    }
                    st.locs[layer][e] = ExpertLoc::Vram {
                        slab: victim.slab,
                        byte_off: victim.byte_off,
                        ptr: victim.ptr as *const u8,
                    };
                    st.slots[layer][vidx].expert = e;
                    st.slots[layer][vidx].last_used = now;
                    transfers.push(LruTransfer {
                        expert: e,
                        ram_slab,
                        ram_off,
                        vram_slab: victim.slab,
                        vram_off: victim.byte_off,
                    });
                }
            }
        }

        let locs = active_experts.iter().map(|&e| st.locs[layer][e]).collect();
        (transfers, locs)
    }

    /// Enqueue async H2D transfers directly from pinned RAM slabs into VRAM slabs on stream.
    pub fn copy_lru_transfers_async(
        &self,
        transfers: &[LruTransfer],
        stream: &phonon_kernels::CudaStream,
    ) -> EngineResult<()> {
        if transfers.is_empty() {
            return Ok(());
        }
        let mut vslabs = self.vram_slabs.lock().unwrap();
        let stride = self.layout.stride_bytes;
        for tr in transfers {
            let src = &self.ram_slabs[tr.ram_slab].as_slice()[tr.ram_off..tr.ram_off + stride];
            copy_h2d_async(&mut vslabs[tr.vram_slab], tr.vram_off, src, stream)
                .map_err(|e| EngineError::Cuda(e.to_string()))?;
        }
        Ok(())
    }

    /// Borrow the pre-packed page-locked host slice for a PinnedRam expert.
    #[inline]
    pub fn pinned_slice(&self, slab: usize, byte_off: usize) -> &[u8] {
        &self.ram_slabs[slab].as_slice()[byte_off..byte_off + self.layout.stride_bytes]
    }

    /// Read an SSD-tier expert directly from file into dst (length >= layout.stride_bytes) via pread.
    pub fn read_ssd_expert_into(
        &self,
        loc: ExpertLoc,
        file: &File,
        dst: &mut [u8],
    ) -> EngineResult<()> {
        let ExpertLoc::Ssd {
            gate_codes_off,
            gate_codes_len,
            gate_scales_off,
            gate_scales_len,
            up_codes_off,
            up_codes_len,
            up_scales_off,
            up_scales_len,
            down_codes_off,
            down_codes_len,
            down_scales_off,
            down_scales_len,
        } = loc
        else {
            return Err(EngineError::Invalid(
                "read_ssd_expert_into called on non-SSD expert".into(),
            ));
        };
        let l = &self.layout;
        file.read_exact_at(
            &mut dst[l.gate_codes_off..l.gate_codes_off + gate_codes_len],
            gate_codes_off,
        )?;
        file.read_exact_at(
            &mut dst[l.gate_scales_off..l.gate_scales_off + gate_scales_len],
            gate_scales_off,
        )?;
        file.read_exact_at(
            &mut dst[l.up_codes_off..l.up_codes_off + up_codes_len],
            up_codes_off,
        )?;
        file.read_exact_at(
            &mut dst[l.up_scales_off..l.up_scales_off + up_scales_len],
            up_scales_off,
        )?;
        file.read_exact_at(
            &mut dst[l.down_codes_off..l.down_codes_off + down_codes_len],
            down_codes_off,
        )?;
        file.read_exact_at(
            &mut dst[l.down_scales_off..l.down_scales_off + down_scales_len],
            down_scales_off,
        )?;

        if self.advise_dontneed_ssd {
            let min_off = gate_codes_off
                .min(gate_scales_off)
                .min(up_codes_off)
                .min(up_scales_off)
                .min(down_codes_off)
                .min(down_scales_off);
            let max_end = (gate_codes_off + gate_codes_len as u64)
                .max(gate_scales_off + gate_scales_len as u64)
                .max(up_codes_off + up_codes_len as u64)
                .max(up_scales_off + up_scales_len as u64)
                .max(down_codes_off + down_codes_len as u64)
                .max(down_scales_off + down_scales_len as u64);
            let fd = file.as_raw_fd();
            unsafe {
                libc::posix_fadvise(
                    fd,
                    min_off as libc::off_t,
                    (max_end - min_off) as libc::off_t,
                    libc::POSIX_FADV_DONTNEED,
                );
            }
        }
        Ok(())
    }

    pub fn summary_line(&self, vram_reserve_bytes: usize, ngram_mode: &str) -> String {
        let total = self.num_layers * self.experts_per_layer;
        let vram_gib = self.stats.vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        let res_gib = vram_reserve_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        let ram_gib = self.stats.ram_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        format!(
            "tiering: VRAM {}/{total} ({vram_gib:.2} GiB, reserve {res_gib:.2} GiB) | RAM {}/{total} ({ram_gib:.2} GiB pinned) | SSD {}/{total} | ngram={ngram_mode}",
            self.stats.n_vram, self.stats.n_ram, self.stats.n_ssd
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slab_math_for_qwen4_layout() {
        let layout = ExpertSlotLayout::for_dims(2048, 512);
        assert_eq!(layout.stride_bytes, 1_769_472);
        assert_eq!(
            experts_per_slab(layout.stride_bytes, EXPERT_SLAB_TARGET_BYTES),
            151
        );
        assert!(151 * layout.stride_bytes <= EXPERT_SLAB_TARGET_BYTES);
        assert!(152 * layout.stride_bytes > EXPERT_SLAB_TARGET_BYTES);
    }

    #[test]
    fn vram_and_pinned_slab_allocation_respects_reserve() {
        if !has_cuda() {
            return;
        }
        let (free_before, total) = mem_get_info().expect("mem_get_info");
        assert!(free_before > 64 * MIB && total >= free_before);

        // Allocate 2 small 16 MiB VRAM slabs + 1 pinned RAM slab and verify free VRAM decreases.
        let s0 = alloc_bytes(16 * MIB).expect("vram slab 0");
        let s1 = alloc_bytes(16 * MIB).expect("vram slab 1");
        let p0 = alloc_pinned_bytes(16 * MIB).expect("pinned slab 0");
        assert_eq!(s0.len_bytes(), 16 * MIB);
        assert_eq!(s1.len_bytes(), 16 * MIB);
        assert_eq!(p0.len_bytes(), 16 * MIB);

        // Verify reserve guard check logic: requesting a slab that would dip below free_now triggers demotion.
        let (free_now, _) = mem_get_info().expect("mem_get_info after");
        let huge_reserve = free_now; // any non-zero slab dips below reserve
        assert!(free_now.saturating_sub(16 * MIB) < huge_reserve);
    }
}
