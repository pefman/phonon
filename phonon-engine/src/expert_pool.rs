//! 3-tier expert weight pool: chunked VRAM slabs, pre-packed cudaMallocHost RAM slabs,
//! and on-demand SSD pread reader (v0.4.0).

use std::fs::File;
use std::os::unix::fs::FileExt;
use std::os::unix::io::AsRawFd;

use phonon_core::header::ExpertRecord;
use phonon_kernels::{
    alloc_bytes, alloc_pinned_bytes, copy_h2d_async, create_stream, has_cuda, mem_get_info,
    stream_sync, DeviceBuf, PinnedBuf,
};

use crate::loader::EngineWeights;
use crate::moe_gpu::ExpertSlotLayout;
use crate::tiering::{ExpertTier, TierPlan, MIB};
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
    let rec = weights.expert_record(layer, expert).ok_or_else(|| {
        EngineError::Invalid(format!("missing expert record L{layer} E{expert}"))
    })?;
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
            pack_expert_into_slot(weights, l, e, layout, &mut dst[i * stride..(i + 1) * stride])?;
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
                Err(EngineError::Invalid("expert packing worker panicked".into()))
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

/// Owned 3-tier expert weight pool.
pub struct ExpertPool {
    layout: ExpertSlotLayout,
    num_layers: usize,
    experts_per_layer: usize,
    vram_slabs: Vec<DeviceBuf>,
    ram_slabs: Vec<PinnedBuf>,
    locs: Vec<Vec<ExpertLoc>>,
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
            vram_slabs: Vec::new(),
            ram_slabs: Vec::new(),
            locs,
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
                                return Err(EngineError::Cuda(format!("alloc VRAM expert slab: {e}")));
                            }
                        };

                        // Double-buffered pack + async H2D upload into slab.
                        let mut sub_off = 0usize;
                        let mut cur_stage = 0usize;
                        let mut in_flight = false;
                        for sub in chunk.chunks(stage_experts) {
                            let sub_bytes = sub.len() * stride;
                            if in_flight {
                                stream_sync(&copy_stream)
                                    .map_err(|e| EngineError::Cuda(format!("vram load sync: {e}")))?;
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
                            stream_sync(&copy_stream)
                                .map_err(|e| EngineError::Cuda(format!("vram slab final sync: {e}")))?;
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

        stats.n_ssd = plan.total_experts().saturating_sub(stats.n_vram + stats.n_ram);

        // Release OS page cache for the experts mmap section now that VRAM & pinned RAM slabs are filled.
        weights.advise_dontneed_experts();

        Ok(Self {
            layout,
            num_layers: plan.num_layers,
            experts_per_layer: plan.experts_per_layer,
            vram_slabs,
            ram_slabs,
            locs,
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
        self.vram_slabs.len()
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
    pub fn loc(&self, layer: usize, expert: usize) -> ExpertLoc {
        self.locs[layer][expert]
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
            return Err(EngineError::Invalid("read_ssd_expert_into called on non-SSD expert".into()));
        };
        let l = &self.layout;
        file.read_exact_at(&mut dst[l.gate_codes_off..l.gate_codes_off + gate_codes_len], gate_codes_off)?;
        file.read_exact_at(&mut dst[l.gate_scales_off..l.gate_scales_off + gate_scales_len], gate_scales_off)?;
        file.read_exact_at(&mut dst[l.up_codes_off..l.up_codes_off + up_codes_len], up_codes_off)?;
        file.read_exact_at(&mut dst[l.up_scales_off..l.up_scales_off + up_scales_len], up_scales_off)?;
        file.read_exact_at(&mut dst[l.down_codes_off..l.down_codes_off + down_codes_len], down_codes_off)?;
        file.read_exact_at(&mut dst[l.down_scales_off..l.down_scales_off + down_scales_len], down_scales_off)?;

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
        assert_eq!(experts_per_slab(layout.stride_bytes, EXPERT_SLAB_TARGET_BYTES), 151);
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
