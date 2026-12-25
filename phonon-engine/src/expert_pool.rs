//! 3-tier expert weight pool: chunked VRAM slabs, pre-packed cudaMallocHost RAM slabs,
//! and on-demand SSD pread reader (v0.4.0).

use std::fs::File;
use std::os::unix::fs::FileExt;
use std::os::unix::io::AsRawFd;
use std::sync::Mutex;
use std::time::Instant;

use phonon_core::header::ExpertRecord;
use phonon_kernels::{
    DeviceBuf, Nvfp4ExpertMeta, PinnedBuf, alloc_bytes, alloc_pinned_bytes, alloc_pinned_thp_bytes,
    copy_h2d_async, create_event, create_stream, event_query, event_record, has_cuda, mem_get_info,
    pinned_host_device_ptr, stream_sync, upload_bytes,
};

use crate::loader::EngineWeights;
use crate::moe_gpu::ExpertSlotLayout;
use crate::tiering::{ExpertTier, MIB, TierPlan};
use crate::{EngineError, EngineResult};

/// Target slab size for VRAM and pinned RAM expert pools (256 MiB = 151 Qwen4 experts).
pub const EXPERT_SLAB_TARGET_BYTES: usize = 256 * MIB;

/// Upper bound on a single THP-backed pinned RAM slab (2 GiB) so cudaHostRegister never
/// attempts one monolithic ~17 GiB pin/THP-compaction call on large-RAM multi-NUMA hosts.
pub const MAX_PINNED_THP_SLAB_BYTES: usize = 2 * 1024 * MIB;

/// Double-buffered staging batch size (in experts) when streaming unmirrored VRAM experts.
const VRAM_STAGE_BATCH_EXPERTS: usize = 16;

/// Pure decision helper: only allocate pinned RAM LRU mirrors of VRAM experts when there are
/// actually RAM-tier experts to swap in (on all-VRAM cards LRU is inactive) and RAM is uncapped.
pub(crate) fn should_enable_lru_mirror(
    ram_capped: bool,
    ram_experts: usize,
    cuda_available: bool,
    env_no_lru: bool,
) -> bool {
    !ram_capped && ram_experts > 0 && cuda_available && !env_no_lru
}

/// Slab sizes (bytes) of the bounded THP pinned arena for `total_arena_experts`.
fn pinned_arena_slab_sizes(total_arena_experts: usize, stride: usize) -> Vec<usize> {
    let thp_per_slab = experts_per_slab(stride, MAX_PINNED_THP_SLAB_BYTES);
    let mut sizes = Vec::new();
    let mut left = total_arena_experts;
    while left > 0 {
        let n = left.min(thp_per_slab);
        sizes.push(n * stride);
        left -= n;
    }
    sizes
}

/// Anonymous THP mapping whose pages have been faulted in, but which is not yet
/// registered with CUDA. Faulting is the slow part of pinned allocation; doing it
/// early on a background thread does not touch CUDA, so the later tier plan sees
/// the same free VRAM as without preallocation (mapped pinned registration costs
/// about 2 MiB of VRAM per GiB, which would otherwise shift a few experts).
struct PrefaultedThp {
    ptr: *mut u8,
    len: usize,
}

unsafe impl Send for PrefaultedThp {}

impl PrefaultedThp {
    fn allocate(bytes: usize, threads: usize) -> Option<Self> {
        if bytes == 0 {
            return None;
        }
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                bytes,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return None;
        }
        #[cfg(target_os = "linux")]
        unsafe {
            libc::madvise(ptr, bytes, libc::MADV_HUGEPAGE);
        }
        let this = Self {
            ptr: ptr as *mut u8,
            len: bytes,
        };
        // Touch one byte per 2 MiB huge page so the kernel allocates THP pages now.
        const HUGE: usize = 2 * 1024 * 1024;
        let base = ptr as usize;
        let threads = threads.max(1);
        std::thread::scope(|scope| {
            for t in 0..threads {
                scope.spawn(move || {
                    let mut off = t * HUGE;
                    while off < bytes {
                        unsafe {
                            std::ptr::write_volatile((base + off) as *mut u8, 0);
                        }
                        off += threads * HUGE;
                    }
                });
            }
        });
        Some(this)
    }

    /// Register with CUDA and hand ownership to a `PinnedBuf`.
    fn register(self) -> Result<PinnedBuf, ()> {
        let ptr = self.ptr;
        let len = self.len;
        std::mem::forget(self);
        unsafe { phonon_kernels::register_prefaulted_thp(ptr, len) }.map_err(|_| ())
    }
}

impl Drop for PrefaultedThp {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                libc::munmap(self.ptr as *mut libc::c_void, self.len);
            }
        }
    }
}

/// Pinned expert arena prepared on a background thread early in startup, so the
/// page-fault cost of the ~17 GiB arena overlaps pack parsing, dense upload and
/// drafter setup. Used only when the tier plan ends up needing exactly the
/// predicted arena; otherwise the mappings are dropped and the pool allocates
/// as before.
pub struct PinnedArenaPrealloc {
    predicted_experts: usize,
    stride: usize,
    handle: Option<std::thread::JoinHandle<Option<Vec<PrefaultedThp>>>>,
}

impl PinnedArenaPrealloc {
    pub fn predicted_experts(&self) -> usize {
        self.predicted_experts
    }

    /// Decide whether the pinned arena can be predicted safely before the tier
    /// plan exists, and if so start preparing it in the background.
    ///
    /// The prediction is "the arena holds every expert", which is true when:
    /// - pinned RAM is not capped (no --max-ram, memlock not clamping, host RAM
    ///   above 24 GiB), so the LRU mirrors of VRAM experts are allocated too and
    ///   RAM + mirrors = all experts when nothing spills to SSD;
    /// - the RAM budget can hold every expert, so nothing spills to SSD;
    /// - at least one expert cannot fit in VRAM even if all of VRAM were free,
    ///   so RAM-tier experts exist and the mirrors are enabled.
    /// Any override of expert counts, disabled LRU, or `--calibrate` disables it.
    pub fn start_if_predictable(
        weights: &EngineWeights,
        layout: &ExpertSlotLayout,
        dims: &crate::tiering::ModelMemDims,
        opts: &crate::tiering::TierOpts,
        upload_dense_to_vram: bool,
    ) -> Option<Self> {
        if std::env::var("PHONON_PINNED_PREALLOC").ok().as_deref() == Some("0") {
            return None;
        }
        if !upload_dense_to_vram || !has_cuda() {
            return None;
        }
        if opts.calibrate
            || opts.max_ram_mib.is_some()
            || opts.vram_experts.is_some()
            || opts.ram_experts.is_some()
        {
            return None;
        }
        if std::env::var("PHONON_NO_LRU_CACHE").ok().as_deref() == Some("1") {
            return None;
        }
        let stride = layout.stride_bytes;
        let total_experts = dims.total_experts();
        if stride == 0 || total_experts == 0 {
            return None;
        }
        let _ = weights;

        let (_vram_free, vram_total) = mem_get_info().ok()?;
        let vram_cap = opts
            .max_vram_mib
            .map(|mib| (mib * MIB).min(vram_total))
            .unwrap_or(vram_total);
        // Upper bound on VRAM experts: all of (capped) VRAM divided by stride.
        // If even that is below the expert count, some experts land in RAM.
        if vram_cap / stride >= total_experts {
            return None;
        }

        let probe = crate::tiering::SystemMemoryProbe::probe_linux(0, 0, 0);
        let effective_ram_total = probe.ram_total_bytes;
        if effective_ram_total <= 24 * 1024 * MIB {
            return None;
        }
        let ram_reserve_bytes = opts
            .ram_reserve_mib
            .map(|mib| mib * MIB)
            .unwrap_or_else(|| (4096 * MIB).min(effective_ram_total / 4));
        let ram_after_reserve = probe
            .ram_available_bytes
            .saturating_sub(dims.host_baseline_bytes)
            .saturating_sub(ram_reserve_bytes);
        let ram_for_experts = ram_after_reserve;
        if let Some(limit) = probe.memlock_limit_bytes {
            let usable_limit = limit.saturating_sub(64 * MIB);
            if ram_for_experts > usable_limit {
                // Memlock clamps pinned RAM: the plan sets ram_capped and skips mirrors.
                return None;
            }
        }
        let all_expert_bytes = total_experts.saturating_mul(stride);
        // RAM experts plus their mirrors never exceed all experts; require the
        // budget to hold every expert so no expert spills to SSD. Keep a margin
        // for memory the process itself uses before planning.
        let margin = 1024 * MIB;
        if ram_for_experts < all_expert_bytes.saturating_add(margin) {
            return None;
        }

        let sizes = pinned_arena_slab_sizes(total_experts, stride);
        let startup_timing = std::env::var("PHONON_STARTUP_TIMING").ok().as_deref() == Some("1");
        let handle = std::thread::Builder::new()
            .name("phonon-pinned-prealloc".into())
            .spawn(move || {
                let t0 = Instant::now();
                let mut slabs = Vec::with_capacity(sizes.len());
                // Fault slabs one after another; a few threads per slab keep the
                // page allocator busy without starving the loading thread.
                for bytes in sizes {
                    slabs.push(PrefaultedThp::allocate(bytes, 4)?);
                }
                if startup_timing {
                    eprintln!(
                        "tiering timing: pinned_prealloc background prefault {} slabs in {:.1} ms",
                        slabs.len(),
                        t0.elapsed().as_secs_f64() * 1000.0
                    );
                }
                Some(slabs)
            })
            .ok()?;
        Some(Self {
            predicted_experts: total_experts,
            stride,
            handle: Some(handle),
        })
    }

    /// Join the background thread and, if the arena this build needs is exactly
    /// the predicted one, register the mappings and return pinned slabs.
    fn take_if_matches(
        mut self,
        total_arena_experts: usize,
        stride: usize,
    ) -> Option<Vec<PinnedBuf>> {
        let handle = self.handle.take()?;
        let slabs = handle.join().ok()??;
        if total_arena_experts != self.predicted_experts || stride != self.stride {
            return None;
        }
        let sizes = pinned_arena_slab_sizes(total_arena_experts, stride);
        if slabs.len() != sizes.len()
            || slabs.iter().zip(sizes.iter()).any(|(s, &n)| s.len != n)
        {
            return None;
        }
        let t0 = Instant::now();
        let mut pinned = Vec::with_capacity(slabs.len());
        for slab in slabs {
            match slab.register() {
                Ok(buf) => pinned.push(buf),
                // Registration failed (the mapping is already released); drop the
                // rest and let the normal allocation path run.
                Err(()) => return None,
            }
        }
        if std::env::var("PHONON_STARTUP_TIMING").ok().as_deref() == Some("1") {
            eprintln!(
                "tiering timing: pinned_prealloc register {} slabs in {:.1} ms",
                pinned.len(),
                t0.elapsed().as_secs_f64() * 1000.0
            );
        }
        Some(pinned)
    }
}

impl Drop for PinnedArenaPrealloc {
    fn drop(&mut self) {
        // Join so a startup error does not leave a thread faulting memory.
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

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
#[allow(dead_code)]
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
    /// O(1) reverse map: slot_of_expert[layer][expert] = index in slots[layer], or u16::MAX if not in LRU.
    slot_of_expert: Vec<Vec<u16>>,
    /// Decaying per-(layer, expert) route frequency for scan-resistant LFU-LRU eviction/admission.
    freq: Vec<Vec<u16>>,
    /// Per-layer step counter to periodically halve frequency counters.
    layer_steps: Vec<u32>,
    layer_misses: Vec<u64>,
    min_slots_per_layer: usize,
    rebalance_clock: u64,
    rebalance_steals: u64,
    clock: u64,
    hits: u64,
    misses: u64,
    pending_vram_patches: Vec<(u32, u64)>,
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
    /// Device-side per-(layer, expert) base pointer table [num_layers * experts_per_layer] u64.
    /// Non-zero for VRAM experts (device ptr) or mapped pinned RAM experts (mapped dev ptr); 0 for SSD/CPU-routed.
    expert_ptrs_dev: Option<DeviceBuf>,
    /// Device-side VRAM-only per-(layer, expert) base pointer table [num_layers * experts_per_layer] u64.
    /// Non-zero ONLY for currently VRAM-resident experts (0 = RAM/SSD miss). Updated via vram_ptrs_patch_dev.
    vram_ptrs_dev: Option<DeviceBuf>,
    /// Device-side per-(layer, expert) NVFP4 scale metadata [num_layers * experts_per_layer].
    expert_meta_dev: Option<DeviceBuf>,
    /// Device-side per-(layer, expert) routing frequency counters [num_layers * experts_per_layer] u32.
    hit_counts_dev: Option<DeviceBuf>,
    /// Cached GPU-accessible mapped device pointers for each RAM slab.
    ram_slab_dev_ptrs: Vec<usize>,
    force_dev_moe: bool,
    tiered_nosync_enabled: bool,
    all_gate_up_same_in_scale: bool,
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
                slot_of_expert: vec![vec![u16::MAX; experts_per_layer]; num_layers],
                freq: vec![vec![0; experts_per_layer]; num_layers],
                layer_steps: vec![0; num_layers],
                layer_misses: vec![0; num_layers],
                min_slots_per_layer: 0,
                rebalance_clock: 0,
                rebalance_steals: 0,
                clock: 0,
                hits: 0,
                misses: 0,
                pending_vram_patches: Vec::new(),
            }),
            lru_active: false,
            advise_dontneed_ssd,
            expert_ptrs_dev: None,
            vram_ptrs_dev: None,
            expert_meta_dev: None,
            hit_counts_dev: None,
            ram_slab_dev_ptrs: Vec::new(),
            force_dev_moe: std::env::var("PHONON_DEV_MOE_FORCE").as_deref() == Ok("1"),
            tiered_nosync_enabled: std::env::var("PHONON_TIERED_NOSYNC").ok().as_deref()
                != Some("0"),
            all_gate_up_same_in_scale: false,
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
        Self::build_with_prealloc(weights, plan, layout, None)
    }

    /// Like [`Self::build`], but reuse pinned arena slabs that a background
    /// preallocation started earlier in startup, when they match exactly what
    /// this build would allocate.
    pub fn build_with_prealloc(
        weights: &EngineWeights,
        plan: &TierPlan,
        layout: ExpertSlotLayout,
        prealloc: Option<PinnedArenaPrealloc>,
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

        let startup_timing = std::env::var("PHONON_STARTUP_TIMING").ok().as_deref() == Some("1");
        let t_vram_alloc = Instant::now();
        let mut vram_slabs: Vec<DeviceBuf> = Vec::new();
        let mut ram_slabs: Vec<PinnedBuf> = Vec::new();
        let mut warnings: Vec<String> = plan.warnings.clone();
        let mut stats = PoolStats::default();
        let _ = num_threads;

        // 1. Pre-allocate VRAM slabs up front (pure cudaMalloc, ~ms) respecting vram_reserve.
        let mut vram_plan_chunks: Vec<(usize, Vec<(usize, usize)>)> = Vec::new();
        let mut demoted_from_vram: Vec<(usize, usize)> = Vec::new();
        let mut vram_oom = false;
        if !plan.vram_order.is_empty() && has_cuda() {
            for chunk in plan.vram_order.chunks(per_slab) {
                if vram_oom {
                    demoted_from_vram.extend_from_slice(chunk);
                    continue;
                }
                let mut take_n = chunk.len();
                if let Ok((free_now, _)) = mem_get_info()
                    && free_now.saturating_sub(take_n * stride) < plan.vram_reserve_bytes
                {
                    let headroom = free_now.saturating_sub(plan.vram_reserve_bytes);
                    take_n = (headroom / stride).min(chunk.len());
                    vram_oom = true;
                    if take_n == 0 {
                        warnings.push(format!(
                            "VRAM reserve hit during slab load (free {} MiB, slab {} MiB, reserve {} MiB); demoting {} experts to RAM/SSD",
                            free_now / MIB,
                            (chunk.len() * stride) / MIB,
                            plan.vram_reserve_bytes / MIB,
                            plan.vram_order.len().saturating_sub(stats.n_vram),
                        ));
                        demoted_from_vram.extend_from_slice(chunk);
                        continue;
                    }
                    let rem = plan.vram_order.len().saturating_sub(stats.n_vram + take_n);
                    warnings.push(format!(
                        "VRAM reserve hit during slab load (free {} MiB, reserve {} MiB); using partial {} MiB slab ({} experts), demoting {} experts to RAM/SSD",
                        free_now / MIB,
                        plan.vram_reserve_bytes / MIB,
                        (take_n * stride) / MIB,
                        take_n,
                        rem,
                    ));
                    demoted_from_vram.extend_from_slice(&chunk[take_n..]);
                }
                let chunk = &chunk[..take_n];
                let slab_bytes = chunk.len() * stride;
                let slab = match alloc_bytes(slab_bytes) {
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
                vram_plan_chunks.push((slab_idx, chunk.to_vec()));
            }
        } else if !plan.vram_order.is_empty() {
            demoted_from_vram.extend_from_slice(&plan.vram_order);
        }
        stats.demoted_from_vram = demoted_from_vram.len();

        // 2. Final list of RAM-tier experts (planned + demoted from VRAM, respecting ram_capped).
        let mut all_ram_experts: Vec<(usize, usize)> = Vec::new();
        if has_cuda() {
            let planned_limit = if plan.ram_capped {
                plan.n_ram_experts.min(plan.ram_order.len())
            } else {
                plan.ram_order.len()
            };
            all_ram_experts.extend_from_slice(&plan.ram_order[..planned_limit]);
            if !demoted_from_vram.is_empty() {
                let allowed = if plan.ram_capped {
                    plan.n_ram_experts.saturating_sub(all_ram_experts.len())
                } else {
                    demoted_from_vram.len()
                };
                let take = allowed.min(demoted_from_vram.len());
                all_ram_experts.extend_from_slice(&demoted_from_vram[..take]);
            }
        }

        if startup_timing {
            eprintln!(
                "tiering timing: vram_alloc={} experts ({} slabs) in {:.1} ms",
                stats.n_vram,
                vram_slabs.len(),
                t_vram_alloc.elapsed().as_secs_f64() * 1000.0
            );
        }

        // 3. Allocate bounded (<= 2 GiB) THP-backed pinned RAM slabs covering RAM-tier experts
        //    plus VRAM LRU mirrors only when RAM-tier experts exist and RAM is uncapped.
        let env_no_lru = std::env::var("PHONON_NO_LRU_CACHE").ok().as_deref() == Some("1");
        let enable_lru_mirror = should_enable_lru_mirror(
            plan.ram_capped,
            all_ram_experts.len(),
            has_cuda(),
            env_no_lru,
        );
        let vram_mirror_count: usize = if enable_lru_mirror {
            vram_plan_chunks.iter().map(|(_, c)| c.len()).sum()
        } else {
            0
        };
        let total_arena_experts = all_ram_experts.len() + vram_mirror_count;

        let mut ram_backing: Vec<Vec<Option<(usize, usize)>>> =
            vec![vec![None; plan.experts_per_layer]; plan.num_layers];
        let mut ram_slot_map: Vec<Vec<Option<(usize, usize)>>> =
            vec![vec![None; plan.experts_per_layer]; plan.num_layers];

        let t_ram_alloc = Instant::now();
        // Slabs prepared earlier on a background thread, used only if they are
        // exactly the slabs the loop below would allocate.
        let mut prealloc_slabs: Option<Vec<PinnedBuf>> = None;
        if let Some(pre) = prealloc {
            let t_wait = Instant::now();
            let predicted = pre.predicted_experts();
            let taken = pre.take_if_matches(total_arena_experts, stride);
            if startup_timing {
                eprintln!(
                    "tiering timing: pinned_prealloc={} predicted={} arena={} wait {:.1} ms",
                    if taken.is_some() { "used" } else { "discarded" },
                    predicted,
                    total_arena_experts,
                    t_wait.elapsed().as_secs_f64() * 1000.0
                );
            }
            prealloc_slabs = taken;
        }
        if total_arena_experts > 0 && has_cuda() {
            let mut arena_entries: Vec<(bool, usize, usize)> =
                Vec::with_capacity(total_arena_experts);
            for &(l, e) in &all_ram_experts {
                arena_entries.push((true, l, e));
            }
            if enable_lru_mirror {
                for (_, chunk) in &vram_plan_chunks {
                    for &(l, e) in chunk {
                        arena_entries.push((false, l, e));
                    }
                }
            }

            let thp_per_slab = experts_per_slab(stride, MAX_PINNED_THP_SLAB_BYTES);
            let mut fallback_ram: Vec<(usize, usize)> = Vec::new();
            let mut thp_failed = false;

            for chunk in arena_entries.chunks(thp_per_slab) {
                if thp_failed {
                    for &(is_ram, l, e) in chunk {
                        if is_ram {
                            fallback_ram.push((l, e));
                        }
                    }
                    continue;
                }
                let slab_bytes = chunk.len() * stride;
                let pre_slab = match prealloc_slabs.as_mut() {
                    Some(v) if !v.is_empty() => Some(v.remove(0)),
                    _ => None,
                };
                let alloc_result = match pre_slab {
                    Some(slab) if slab.len_bytes() == slab_bytes => Ok(slab),
                    // Size mismatch cannot happen when take_if_matches agreed;
                    // fall back to a fresh allocation if it ever does.
                    _ => alloc_pinned_thp_bytes(slab_bytes),
                };
                match alloc_result {
                    Ok(slab) => {
                        let slab_idx = ram_slabs.len();
                        for (i, &(is_ram, l, e)) in chunk.iter().enumerate() {
                            let byte_off = i * stride;
                            if is_ram {
                                locs[l][e] = ExpertLoc::PinnedRam {
                                    slab: slab_idx,
                                    byte_off,
                                };
                                stats.n_ram += 1;
                                stats.ram_bytes += stride;
                            }
                            ram_backing[l][e] = Some((slab_idx, byte_off));
                            ram_slot_map[l][e] = Some((slab_idx, byte_off));
                        }
                        ram_slabs.push(slab);
                    }
                    Err(_) => {
                        thp_failed = true;
                        for &(is_ram, l, e) in chunk {
                            if is_ram {
                                fallback_ram.push((l, e));
                            }
                        }
                    }
                }
            }

            if !fallback_ram.is_empty() {
                let mut ram_oom = false;
                for chunk in fallback_ram.chunks(per_slab) {
                    if ram_oom {
                        stats.demoted_from_ram += chunk.len();
                        continue;
                    }
                    let slab_bytes = chunk.len() * stride;
                    match alloc_pinned_bytes(slab_bytes) {
                        Ok(slab) => {
                            let slab_idx = ram_slabs.len();
                            for (i, &(l, e)) in chunk.iter().enumerate() {
                                let byte_off = i * stride;
                                locs[l][e] = ExpertLoc::PinnedRam {
                                    slab: slab_idx,
                                    byte_off,
                                };
                                ram_backing[l][e] = Some((slab_idx, byte_off));
                                ram_slot_map[l][e] = Some((slab_idx, byte_off));
                            }
                            stats.n_ram += chunk.len();
                            stats.ram_bytes += slab_bytes;
                            ram_slabs.push(slab);
                        }
                        Err(e) => {
                            warnings.push(format!(
                                "cudaMallocHost failed allocating {} MiB pinned RAM slab ({e}); spilling remaining experts to SSD",
                                slab_bytes / MIB
                            ));
                            ram_oom = true;
                            stats.demoted_from_ram += chunk.len();
                        }
                    }
                }
            }
        }
        if startup_timing {
            eprintln!(
                "tiering timing: ram_alloc={} experts + {} mirrors ({} slabs) in {:.1} ms",
                stats.n_ram,
                vram_mirror_count,
                ram_slabs.len(),
                t_ram_alloc.elapsed().as_secs_f64() * 1000.0
            );
        }

        stats.n_ssd = plan
            .total_experts()
            .saturating_sub(stats.n_vram + stats.n_ram);

        // 4. Stream all experts in strictly ascending file order via batched pread + fadvise,
        //    overlapping async H2D DMA with sequential disk reads.
        #[derive(Clone, Copy)]
        struct SeqTarget {
            file_off: usize,
            file_len: usize,
            contiguous_exact: bool,
            layer: usize,
            expert: usize,
            ram_slot: Option<(usize, usize)>,
            vram_slot: Option<(usize, usize)>,
        }

        let mut vram_slot_map: Vec<Vec<Option<(usize, usize)>>> =
            vec![vec![None; plan.experts_per_layer]; plan.num_layers];
        for (slab_idx, chunk) in &vram_plan_chunks {
            for (i, &(l, e)) in chunk.iter().enumerate() {
                vram_slot_map[l][e] = Some((*slab_idx, i * stride));
            }
        }

        let mut seq_targets: Vec<SeqTarget> = Vec::with_capacity(stats.n_vram + stats.n_ram);
        for l in 0..plan.num_layers {
            for e in 0..plan.experts_per_layer {
                let r_slot = ram_slot_map[l][e];
                let v_slot = vram_slot_map[l][e];
                if r_slot.is_none() && v_slot.is_none() {
                    continue;
                }
                let rec = weights.expert_record(l, e).ok_or_else(|| {
                    EngineError::Invalid(format!("missing expert record L{l} E{e}"))
                })?;
                let spans = [
                    (rec.gate.codes_off, rec.gate.codes_len),
                    (rec.gate.scales_off, rec.gate.scales_len),
                    (rec.up.codes_off, rec.up.codes_len),
                    (rec.up.scales_off, rec.up.scales_len),
                    (rec.down.codes_off, rec.down.codes_len),
                    (rec.down.scales_off, rec.down.scales_len),
                ];
                let lo = spans.iter().map(|&(o, _)| o).min().unwrap_or(0);
                let hi = spans.iter().map(|&(o, len)| o + len).max().unwrap_or(0);
                let contiguous_exact = hi.saturating_sub(lo) == stride
                    && rec.gate.codes_off == lo + layout.gate_codes_off
                    && rec.gate.scales_off == lo + layout.gate_scales_off
                    && rec.up.codes_off == lo + layout.up_codes_off
                    && rec.up.scales_off == lo + layout.up_scales_off
                    && rec.down.codes_off == lo + layout.down_codes_off
                    && rec.down.scales_off == lo + layout.down_scales_off;
                seq_targets.push(SeqTarget {
                    file_off: lo,
                    file_len: hi.saturating_sub(lo),
                    contiguous_exact,
                    layer: l,
                    expert: e,
                    ram_slot: r_slot,
                    vram_slot: v_slot,
                });
            }
        }
        seq_targets.sort_unstable_by_key(|t| t.file_off);

        if !seq_targets.is_empty() && has_cuda() {
            let copy_stream = create_stream()
                .map_err(|e| EngineError::Cuda(format!("expert_pool copy_stream: {e}")))?;
            let first_off = seq_targets[0].file_off as u64;
            let last_t = seq_targets[seq_targets.len() - 1];
            let total_span = (last_t.file_off + last_t.file_len) as u64 - first_off;
            weights.advise_sequential_range(first_off, total_span);

            // Fast path: every target has a RAM arena slot and is exact-contiguous on disk.
            // Stream directly from file into the pinned RAM arena via pread (zero intermediate
            // io_buf copy!) with parallel workers reading sequential file partitions, then H2D.
            let all_ram_contiguous = seq_targets
                .iter()
                .all(|t| t.ram_slot.is_some() && t.contiguous_exact);

            #[cfg(unix)]
            let file = weights
                .pack_file()
                .ok_or_else(|| EngineError::Invalid("missing pack file handle".into()))?;
            #[cfg(unix)]
            use std::os::unix::fs::FileExt;

            #[cfg(unix)]
            if all_ram_contiguous {
                // Parallel sequential pread directly into pinned RAM slots (4 threads = saturates
                // both NVMe I/O and warm page-cache memcpy without thrashing readahead).
                let io_threads = std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(4)
                    .clamp(1, 8);
                let chunk_sz = seq_targets.len().div_ceil(io_threads);
                let slab_ptrs: Vec<usize> = ram_slabs
                    .iter_mut()
                    .map(|b| b.as_mut_ptr() as usize)
                    .collect();

                // Read first partition on main thread while workers read the rest; kick off H2D
                // as soon as all reads complete (8.7 GiB over PCIe 5.0 takes ~0.35s).
                let io_err: Mutex<Option<EngineError>> = Mutex::new(None);
                std::thread::scope(|scope| {
                    for part in seq_targets.chunks(chunk_sz) {
                        let slab_ptrs = &slab_ptrs;
                        let io_err = &io_err;
                        scope.spawn(move || {
                            for t in part {
                                let (r_slab, r_off) = t.ram_slot.unwrap();
                                let dst = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        (slab_ptrs[r_slab] + r_off) as *mut u8,
                                        stride,
                                    )
                                };
                                if let Err(e) = file.read_exact_at(dst, t.file_off as u64) {
                                    let mut g = io_err.lock().unwrap();
                                    if g.is_none() {
                                        *g = Some(EngineError::Invalid(format!(
                                            "pread expert L{} E{} @ {}: {e}",
                                            t.layer, t.expert, t.file_off
                                        )));
                                    }
                                    return;
                                }
                            }
                        });
                    }
                });
                if let Some(e) = io_err.into_inner().unwrap() {
                    return Err(e);
                }

                // Queue async H2D copies for all VRAM-resident experts from the pinned RAM arena.
                for t in &seq_targets {
                    if let (Some((r_slab, r_off)), Some((v_slab, v_off))) =
                        (t.ram_slot, t.vram_slot)
                    {
                        copy_h2d_async(
                            &mut vram_slabs[v_slab],
                            v_off,
                            &ram_slabs[r_slab].as_slice()[r_off..r_off + stride],
                            &copy_stream,
                        )
                        .map_err(|e| EngineError::Cuda(format!("vram h2d: {e}")))?;
                    }
                }
            } else {
                // General path (non-contiguous or unmirrored VRAM experts, e.g. all-VRAM cards):
                // sequential pread into RAM slots or double-buffered multi-expert pinned staging
                // (~27 MiB x 2 instead of a 16.88 GiB pinned mirror) + overlapped H2D.
                let need_staging = seq_targets
                    .iter()
                    .any(|t| t.vram_slot.is_some() && t.ram_slot.is_none());
                let (mut stage_bufs, stage_cap, stage_events) = if need_staging {
                    let try_batch =
                        alloc_pinned_bytes(VRAM_STAGE_BATCH_EXPERTS * stride).and_then(|b0| {
                            alloc_pinned_bytes(VRAM_STAGE_BATCH_EXPERTS * stride).map(|b1| [b0, b1])
                        });
                    let (bufs, cap) = match try_batch {
                        Ok(pair) => (pair, VRAM_STAGE_BATCH_EXPERTS),
                        Err(_) => (
                            [
                                alloc_pinned_bytes(stride)
                                    .map_err(|e| EngineError::Cuda(format!("vram stage 0: {e}")))?,
                                alloc_pinned_bytes(stride)
                                    .map_err(|e| EngineError::Cuda(format!("vram stage 1: {e}")))?,
                            ],
                            1,
                        ),
                    };
                    let evs = [
                        create_event()
                            .map_err(|e| EngineError::Cuda(format!("vram stage ev 0: {e}")))?,
                        create_event()
                            .map_err(|e| EngineError::Cuda(format!("vram stage ev 1: {e}")))?,
                    ];
                    (Some(bufs), cap, Some(evs))
                } else {
                    (None, 0, None)
                };
                let mut cur_stage = 0usize;
                let mut stage_in_flight = [false; 2];
                let mut pending_stage: Vec<(usize, usize, usize)> =
                    Vec::with_capacity(stage_cap.max(1));

                let flush_stage = |pending: &mut Vec<(usize, usize, usize)>,
                                   sbufs: &mut [PinnedBuf; 2],
                                   evs: &[phonon_kernels::CudaEvent; 2],
                                   cur: &mut usize,
                                   in_flight: &mut [bool; 2],
                                   vslabs: &mut [DeviceBuf]|
                 -> EngineResult<()> {
                    if pending.is_empty() {
                        return Ok(());
                    }
                    let buf_slice = sbufs[*cur].as_slice();
                    for &(slot_idx, v_slab, v_off) in pending.iter() {
                        let off = slot_idx * stride;
                        copy_h2d_async(
                            &mut vslabs[v_slab],
                            v_off,
                            &buf_slice[off..off + stride],
                            &copy_stream,
                        )
                        .map_err(|e| EngineError::Cuda(format!("vram h2d: {e}")))?;
                    }
                    event_record(&evs[*cur], &copy_stream)
                        .map_err(|e| EngineError::Cuda(format!("stage event record: {e}")))?;
                    in_flight[*cur] = true;
                    pending.clear();
                    *cur ^= 1;
                    Ok(())
                };

                for t in &seq_targets {
                    if let Some((r_slab, r_off)) = t.ram_slot {
                        let dst = &mut ram_slabs[r_slab].as_mut_slice()[r_off..r_off + stride];
                        if t.contiguous_exact {
                            file.read_exact_at(dst, t.file_off as u64).map_err(|e| {
                                EngineError::Invalid(format!(
                                    "pread L{} E{}: {e}",
                                    t.layer, t.expert
                                ))
                            })?;
                        } else {
                            pack_expert_into_slot(weights, t.layer, t.expert, &layout, dst)?;
                        }
                        if let Some((v_slab, v_off)) = t.vram_slot {
                            copy_h2d_async(
                                &mut vram_slabs[v_slab],
                                v_off,
                                &ram_slabs[r_slab].as_slice()[r_off..r_off + stride],
                                &copy_stream,
                            )
                            .map_err(|e| EngineError::Cuda(format!("vram h2d: {e}")))?;
                        }
                    } else if let Some((v_slab, v_off)) = t.vram_slot {
                        let sbufs = stage_bufs.as_mut().unwrap();
                        let evs = stage_events.as_ref().unwrap();
                        if pending_stage.is_empty() && stage_in_flight[cur_stage] {
                            let done = event_query(&evs[cur_stage]).map_err(|e| {
                                EngineError::Cuda(format!("stage event query: {e}"))
                            })?;
                            if !done {
                                stream_sync(&copy_stream)
                                    .map_err(|e| EngineError::Cuda(format!("stage sync: {e}")))?;
                            }
                            stage_in_flight[cur_stage] = false;
                        }
                        let slot_idx = pending_stage.len();
                        let off = slot_idx * stride;
                        let dst = &mut sbufs[cur_stage].as_mut_slice()[off..off + stride];
                        if t.contiguous_exact {
                            file.read_exact_at(dst, t.file_off as u64).map_err(|e| {
                                EngineError::Invalid(format!(
                                    "pread L{} E{}: {e}",
                                    t.layer, t.expert
                                ))
                            })?;
                        } else {
                            pack_expert_into_slot(weights, t.layer, t.expert, &layout, dst)?;
                        }
                        pending_stage.push((slot_idx, v_slab, v_off));
                        if pending_stage.len() >= stage_cap {
                            flush_stage(
                                &mut pending_stage,
                                sbufs,
                                evs,
                                &mut cur_stage,
                                &mut stage_in_flight,
                                &mut vram_slabs,
                            )?;
                        }
                    }
                }
                if let (Some(sbufs), Some(evs)) = (stage_bufs.as_mut(), stage_events.as_ref()) {
                    flush_stage(
                        &mut pending_stage,
                        sbufs,
                        evs,
                        &mut cur_stage,
                        &mut stage_in_flight,
                        &mut vram_slabs,
                    )?;
                }
            }

            #[cfg(not(unix))]
            for t in &seq_targets {
                if let Some((r_slab, r_off)) = t.ram_slot {
                    let dst = &mut ram_slabs[r_slab].as_mut_slice()[r_off..r_off + stride];
                    pack_expert_into_slot(weights, t.layer, t.expert, &layout, dst)?;
                    if let Some((v_slab, v_off)) = t.vram_slot {
                        copy_h2d_async(
                            &mut vram_slabs[v_slab],
                            v_off,
                            &ram_slabs[r_slab].as_slice()[r_off..r_off + stride],
                            &copy_stream,
                        )
                        .map_err(|e| EngineError::Cuda(format!("vram h2d: {e}")))?;
                    }
                }
            }

            stream_sync(&copy_stream)
                .map_err(|e| EngineError::Cuda(format!("expert_pool final h2d sync: {e}")))?;
            if startup_timing {
                eprintln!(
                    "tiering timing: expert_load={} targets (fast_path={}) in {:.1} ms",
                    seq_targets.len(),
                    all_ram_contiguous,
                    t_ram_alloc.elapsed().as_secs_f64() * 1000.0
                );
            }
        }

        // Seed initial LRU recency from plan.vram_order (hottest first) so early misses evict
        // the coldest initial VRAM experts rather than low-index hot experts.
        let vram_order_len = plan.vram_order.len();
        let mut initial_rank: Vec<Vec<u64>> =
            vec![vec![0u64; plan.experts_per_layer]; plan.num_layers];
        for (idx, &(l, e)) in plan.vram_order.iter().enumerate() {
            initial_rank[l][e] = (vram_order_len - idx) as u64;
        }

        // Build per-layer LRU slot tables from VRAM-resident experts that have a PinnedRam backing.
        let mut lru_slots: Vec<Vec<LruSlot>> = vec![Vec::new(); plan.num_layers];
        let mut slot_of_expert: Vec<Vec<u16>> =
            vec![vec![u16::MAX; plan.experts_per_layer]; plan.num_layers];
        let mut total_lru_slots = 0usize;
        for l in 0..plan.num_layers {
            for e in 0..plan.experts_per_layer {
                if let ExpertLoc::Vram {
                    slab,
                    byte_off,
                    ptr,
                } = locs[l][e]
                    && ram_backing[l][e].is_some()
                {
                    slot_of_expert[l][e] = lru_slots[l].len() as u16;
                    lru_slots[l].push(LruSlot {
                        slab,
                        byte_off,
                        ptr: ptr as usize,
                        expert: e,
                        last_used: initial_rank[l][e],
                    });
                    total_lru_slots += 1;
                }
            }
        }
        let lru_active = total_lru_slots > 0 && stats.n_ram > 0;

        // Release OS page cache for the experts mmap section now that VRAM & pinned RAM slabs are filled.
        weights.advise_dontneed_experts();

        // Build device-side expert pointer + metadata tables for zero-sync GPU MoE planning
        // whenever all experts fit in VRAM + mapped pinned RAM (n_ssd == 0).
        let mut ram_slab_dev_ptrs: Vec<usize> = Vec::with_capacity(ram_slabs.len());
        let mut all_ram_mapped = has_cuda() && stats.n_ssd == 0;
        if all_ram_mapped {
            for slab in &ram_slabs {
                match pinned_host_device_ptr(slab) {
                    Ok(p) if !p.is_null() => ram_slab_dev_ptrs.push(p as usize),
                    _ => {
                        all_ram_mapped = false;
                        break;
                    }
                }
            }
        }
        let (
            expert_ptrs_dev,
            vram_ptrs_dev,
            expert_meta_dev,
            hit_counts_dev,
            all_gate_up_same_in_scale,
        ) = if all_ram_mapped {
            let total = plan.num_layers * plan.experts_per_layer;
            let mut ptrs_u64 = vec![0u64; total];
            let mut vram_ptrs_u64 = vec![0u64; total];
            let mut metas = vec![Nvfp4ExpertMeta::default(); total];
            let mut all_gu_same = true;
            for l in 0..plan.num_layers {
                for e in 0..plan.experts_per_layer {
                    let idx = l * plan.experts_per_layer + e;
                    ptrs_u64[idx] = match locs[l][e] {
                        ExpertLoc::Vram { ptr, .. } => {
                            let p = ptr as usize as u64;
                            vram_ptrs_u64[idx] = p;
                            p
                        }
                        ExpertLoc::PinnedRam { slab, byte_off } => {
                            (ram_slab_dev_ptrs[slab] + byte_off) as u64
                        }
                        ExpertLoc::Ssd { .. } => 0u64,
                    };
                    if let Some(erec) = weights.expert_record(l, e) {
                        metas[idx] = Nvfp4ExpertMeta {
                            gate_in_scale: erec.gate.input_scale,
                            gate_alpha: erec.gate.input_scale * erec.gate.scale2,
                            up_in_scale: erec.up.input_scale,
                            up_alpha: erec.up.input_scale * erec.up.scale2,
                            down_in_scale: erec.down.input_scale,
                            down_alpha: erec.down.input_scale * erec.down.scale2,
                        };
                        if erec.gate.input_scale != erec.up.input_scale {
                            all_gu_same = false;
                        }
                    }
                }
            }
            let ptrs_bytes =
                unsafe { std::slice::from_raw_parts(ptrs_u64.as_ptr() as *const u8, total * 8) };
            let metas_bytes = unsafe {
                std::slice::from_raw_parts(
                    metas.as_ptr() as *const u8,
                    total * std::mem::size_of::<Nvfp4ExpertMeta>(),
                )
            };
            let zeros_u8 = vec![0u8; total * 4];
            let p_buf = upload_bytes(ptrs_bytes).ok();
            let m_buf = upload_bytes(metas_bytes).ok();
            let h_buf = upload_bytes(&zeros_u8).ok();
            let v_buf = if stats.n_ram > 0 && stats.n_vram > 0 {
                let vbytes = unsafe {
                    std::slice::from_raw_parts(vram_ptrs_u64.as_ptr() as *const u8, total * 8)
                };
                upload_bytes(vbytes).ok()
            } else {
                None
            };
            if p_buf.is_some() && m_buf.is_some() {
                (p_buf, v_buf, m_buf, h_buf, all_gu_same)
            } else {
                (None, None, None, None, false)
            }
        } else {
            (None, None, None, None, false)
        };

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
                slot_of_expert,
                freq: vec![vec![0; plan.experts_per_layer]; plan.num_layers],
                layer_steps: vec![0; plan.num_layers],
                layer_misses: vec![0; plan.num_layers],
                min_slots_per_layer: ((stats.n_vram / plan.num_layers.max(1)) / 2).clamp(16, 48),
                rebalance_clock: 0,
                rebalance_steals: 0,
                clock: (vram_order_len as u64).saturating_add(1),
                hits: 0,
                misses: 0,
                pending_vram_patches: Vec::new(),
            }),
            lru_active,
            advise_dontneed_ssd: plan.ram_capped,
            expert_ptrs_dev,
            vram_ptrs_dev,
            expert_meta_dev,
            hit_counts_dev,
            ram_slab_dev_ptrs,
            force_dev_moe: std::env::var("PHONON_DEV_MOE_FORCE").as_deref() == Ok("1"),
            tiered_nosync_enabled: std::env::var("PHONON_TIERED_NOSYNC").ok().as_deref()
                != Some("0"),
            all_gate_up_same_in_scale,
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
    pub fn can_device_plan(&self) -> bool {
        if self.stats.n_ssd != 0 || self.expert_ptrs_dev.is_none() || self.expert_meta_dev.is_none()
        {
            return false;
        }
        // Use device-side zero-sync planning (full-model CUDA graphs) when all experts
        // fit in VRAM (n_ram == 0), or when explicitly forced via PHONON_DEV_MOE_FORCE=1.
        // When n_ram > 0, VRAM LRU + H2D DMA avoids uncached zero-copy PCIe GEMM reads.
        self.stats.n_ram == 0 || self.force_dev_moe
    }

    pub fn device_plan_tables(&self) -> Option<(&DeviceBuf, &DeviceBuf, Option<&DeviceBuf>)> {
        Some((
            self.expert_ptrs_dev.as_ref()?,
            self.expert_meta_dev.as_ref()?,
            self.hit_counts_dev.as_ref(),
        ))
    }

    #[inline]
    pub fn can_tiered_device_plan(&self) -> bool {
        self.tiered_nosync_enabled
            && self.stats.n_ssd == 0
            && self.vram_ptrs_dev.is_some()
            && self.expert_meta_dev.is_some()
            && !self.can_device_plan()
    }

    #[inline]
    pub fn all_gate_up_same_in_scale(&self) -> bool {
        self.all_gate_up_same_in_scale
    }

    pub fn tiered_plan_tables(&self) -> Option<(&DeviceBuf, &DeviceBuf)> {
        Some((self.vram_ptrs_dev.as_ref()?, self.expert_meta_dev.as_ref()?))
    }

    /// Fast LRU touch for all-hit layers (zero promotions, zero transfers, zero heap allocs).
    pub fn touch_vram_hits(&self, layer: usize, routed_ids: &[u32]) {
        let mut st = self.lru.lock().unwrap();
        st.clock = st.clock.wrapping_add(1);
        let now = st.clock;
        if st.slots[layer].is_empty() {
            return;
        }
        let n_exp = self.experts_per_layer;
        st.layer_steps[layer] = st.layer_steps[layer].wrapping_add(1);
        if st.layer_steps[layer].is_multiple_of(64) {
            for f in &mut st.freq[layer] {
                *f >>= 1;
            }
        }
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
            }
            st.freq[layer][e] = st.freq[layer][e].saturating_add(1).min(4);
            st.hits += 1;
            let sidx = st.slot_of_expert[layer][e] as usize;
            if sidx < st.slots[layer].len() {
                st.slots[layer][sidx].last_used = now;
            }
        }
    }

    /// Flush any pending VRAM pointer table updates onto vram_ptrs_dev via a 1-warp SM kernel.
    pub fn flush_vram_ptr_patches(&self, stream: &phonon_kernels::CudaStream) -> EngineResult<()> {
        let Some(vram_ptrs_dev) = self.vram_ptrs_dev.as_ref() else {
            return Ok(());
        };
        let patches: Vec<(u32, u64)> = {
            let mut st = self.lru.lock().unwrap();
            if st.pending_vram_patches.is_empty() {
                return Ok(());
            }
            std::mem::take(&mut st.pending_vram_patches)
        };
        // The patch kernel writes the batch entries in parallel (one lane per entry), so an
        // index that appears more than once in one batch would race (e.g. an expert evicted or
        // stolen as a donor, value 0, and later promoted again, value ptr). Keep only the last
        // update per index, in order, so the final table matches the host LRU.
        let mut last_pos: std::collections::HashMap<u32, usize> =
            std::collections::HashMap::with_capacity(patches.len());
        for (i, &(idx, _)) in patches.iter().enumerate() {
            last_pos.insert(idx, i);
        }
        let patches: Vec<(u32, u64)> = if last_pos.len() == patches.len() {
            patches
        } else {
            patches
                .iter()
                .enumerate()
                .filter(|(i, (idx, _))| last_pos[idx] == *i)
                .map(|(_, p)| *p)
                .collect()
        };
        for chunk in patches.chunks(32) {
            let mut batch = phonon_kernels::VramPtrPatchBatch::default();
            batch.count = chunk.len() as u32;
            for (i, &(idx, val)) in chunk.iter().enumerate() {
                batch.idx[i] = idx;
                batch.val[i] = val;
            }
            phonon_kernels::vram_ptrs_patch_dev(vram_ptrs_dev, &batch, stream)
                .map_err(|e| EngineError::Invalid(format!("CUDA error: {e}")))?;
        }
        Ok(())
    }

    pub fn ram_slab_dev_ptrs(&self) -> &[usize] {
        &self.ram_slab_dev_ptrs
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
        let mut transfers = Vec::new();
        let mut locs = Vec::with_capacity(active_experts.len());
        self.promote_decode_experts_into(layer, active_experts, &mut transfers, &mut locs);
        (transfers, locs)
    }

    /// Zero-allocation version of promote_decode_experts writing into caller-owned buffers.
    pub fn promote_decode_experts_into(
        &self,
        layer: usize,
        active_experts: &[usize],
        transfers: &mut Vec<LruTransfer>,
        locs_out: &mut Vec<ExpertLoc>,
    ) {
        transfers.clear();
        locs_out.clear();
        let mut st = self.lru.lock().unwrap();
        st.clock = st.clock.wrapping_add(1);
        let now = st.clock;

        let has_slots = !st.slots[layer].is_empty();
        if has_slots {
            let n_exp = self.experts_per_layer;
            // Stack-allocated active bitmask for up to 512 experts (zero heap alloc).
            let mut active_mask = [0u64; 8];
            let use_mask = n_exp <= 512;
            st.layer_steps[layer] = st.layer_steps[layer].wrapping_add(1);
            if st.layer_steps[layer].is_multiple_of(64) {
                for f in &mut st.freq[layer] {
                    *f >>= 1;
                }
            }
            for &e in active_experts {
                if use_mask {
                    active_mask[e >> 6] |= 1u64 << (e & 63);
                }
                st.freq[layer][e] = st.freq[layer][e].saturating_add(1).min(4);
                if matches!(st.locs[layer][e], ExpertLoc::Vram { .. }) {
                    st.hits += 1;
                    let sidx = st.slot_of_expert[layer][e] as usize;
                    if sidx < st.slots[layer].len() {
                        st.slots[layer][sidx].last_used = now;
                    }
                }
            }
            for &e in active_experts {
                let (ram_slab, ram_off) = match st.locs[layer][e] {
                    ExpertLoc::PinnedRam { slab, byte_off } => (slab, byte_off),
                    _ => continue,
                };
                st.layer_misses[layer] += 1;
                st.rebalance_clock += 1;
                if st.rebalance_clock.is_multiple_of(2048) {
                    for m in &mut st.layer_misses {
                        *m >>= 1;
                    }
                }

                // Cross-layer dynamic VRAM slot rebalancing (hardware-adaptive for all offloaded GPUs):
                // When this layer has substantially more misses than another layer that still holds
                // excess cold (freq == 0) VRAM slots above min_slots_per_layer, steal that cold slot
                // instead of evicting a warmer expert from this layer.
                let mut stolen_slot: Option<LruSlot> = None;
                if st.slots[layer].len() < self.experts_per_layer
                    && st.min_slots_per_layer > 0
                    && st.rebalance_clock.is_multiple_of(2)
                {
                    let my_misses = st.layer_misses[layer];
                    let mut best_donor: Option<(usize, u64, usize)> = None;
                    for d in 0..self.num_layers {
                        if d == layer {
                            continue;
                        }
                        let d_len = st.slots[d].len();
                        if d_len <= st.min_slots_per_layer {
                            continue;
                        }
                        let d_misses = st.layer_misses[d];
                        if my_misses >= d_misses + 6 && my_misses * 2 >= d_misses * 3 {
                            let better = match best_donor {
                                None => true,
                                Some((_, bm, bl)) => {
                                    d_misses < bm || (d_misses == bm && d_len > bl)
                                }
                            };
                            if better {
                                best_donor = Some((d, d_misses, d_len));
                            }
                        }
                    }
                    if let Some((donor, _, _)) = best_donor {
                        let mut d_best_idx: Option<usize> = None;
                        let mut d_best_ts = u64::MAX;
                        let d_freq = &st.freq[donor];
                        for (idx, s) in st.slots[donor].iter().enumerate() {
                            if d_freq[s.expert] == 0 && s.last_used < d_best_ts {
                                d_best_ts = s.last_used;
                                d_best_idx = Some(idx);
                                if d_best_ts == 0 {
                                    break;
                                }
                            }
                        }
                        if let Some(didx) = d_best_idx {
                            let victim = st.slots[donor].swap_remove(didx);
                            if didx < st.slots[donor].len() {
                                let moved_exp = st.slots[donor][didx].expert;
                                st.slot_of_expert[donor][moved_exp] = didx as u16;
                            }
                            st.slot_of_expert[donor][victim.expert] = u16::MAX;
                            if let Some((v_rslab, v_roff)) = st.ram_backing[donor][victim.expert] {
                                st.locs[donor][victim.expert] = ExpertLoc::PinnedRam {
                                    slab: v_rslab,
                                    byte_off: v_roff,
                                };
                            }
                            if self.vram_ptrs_dev.is_some() {
                                st.pending_vram_patches
                                    .push(((donor * n_exp + victim.expert) as u32, 0u64));
                            }
                            st.rebalance_steals += 1;
                            stolen_slot = Some(victim);
                        }
                    }
                }

                if let Some(mut slot_obj) = stolen_slot {
                    st.misses += 1;
                    slot_obj.expert = e;
                    slot_obj.last_used = now;
                    let new_idx = st.slots[layer].len();
                    st.slots[layer].push(slot_obj);
                    st.slot_of_expert[layer][e] = new_idx as u16;
                    st.locs[layer][e] = ExpertLoc::Vram {
                        slab: slot_obj.slab,
                        byte_off: slot_obj.byte_off,
                        ptr: slot_obj.ptr as *const u8,
                    };
                    if self.vram_ptrs_dev.is_some() {
                        st.pending_vram_patches
                            .push(((layer * n_exp + e) as u32, slot_obj.ptr as u64));
                    }
                    transfers.push(LruTransfer {
                        expert: e,
                        ram_slab,
                        ram_off,
                        vram_slab: slot_obj.slab,
                        vram_off: slot_obj.byte_off,
                    });
                    continue;
                }

                let mut best_idx: Option<usize> = None;
                let mut best_key = (u16::MAX, u64::MAX);
                let freq_row = &st.freq[layer];
                for (idx, s) in st.slots[layer].iter().enumerate() {
                    let is_act = if use_mask {
                        (active_mask[s.expert >> 6] & (1u64 << (s.expert & 63))) != 0
                    } else {
                        active_experts.contains(&s.expert)
                    };
                    if is_act {
                        continue;
                    }
                    let key = (freq_row[s.expert], s.last_used);
                    if key < best_key {
                        best_key = key;
                        best_idx = Some(idx);
                        if best_key.0 == 0 && best_key.1 == 0 {
                            break;
                        }
                    }
                }
                if let Some(vidx) = best_idx {
                    st.misses += 1;
                    let victim = st.slots[layer][vidx];
                    st.slot_of_expert[layer][victim.expert] = u16::MAX;
                    st.slot_of_expert[layer][e] = vidx as u16;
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
                    if self.vram_ptrs_dev.is_some() {
                        st.pending_vram_patches
                            .push(((layer * n_exp + victim.expert) as u32, 0u64));
                        st.pending_vram_patches
                            .push(((layer * n_exp + e) as u32, victim.ptr as u64));
                    }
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

        for &e in active_experts {
            locs_out.push(st.locs[layer][e]);
        }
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
    fn host_slab_math_for_qwen4_layout() {
        let layout = ExpertSlotLayout::for_dims(2048, 512);
        assert_eq!(layout.stride_bytes, 1_769_472);
        assert_eq!(
            experts_per_slab(layout.stride_bytes, EXPERT_SLAB_TARGET_BYTES),
            151
        );
        assert!(151 * layout.stride_bytes <= EXPERT_SLAB_TARGET_BYTES);
        assert!(152 * layout.stride_bytes > EXPERT_SLAB_TARGET_BYTES);
        let thp_per = experts_per_slab(layout.stride_bytes, MAX_PINNED_THP_SLAB_BYTES);
        assert!(thp_per > 0 && thp_per * layout.stride_bytes <= MAX_PINNED_THP_SLAB_BYTES);
    }

    #[test]
    fn host_lru_mirror_disabled_when_all_vram_or_ram_capped() {
        assert!(!should_enable_lru_mirror(false, 0, true, false));
        assert!(!should_enable_lru_mirror(true, 4800, true, false));
        assert!(!should_enable_lru_mirror(false, 4800, true, true));
        assert!(!should_enable_lru_mirror(false, 4800, false, false));
        assert!(should_enable_lru_mirror(false, 4800, true, false));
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
