//! Multi-conversation hybrid radix prefix cache (attention KV + recurrent checkpoints).
//!
//! Stores shared prompt prefixes as a compressed radix tree:
//! - Each edge stores only its incremental QSA KV + indexer slice (`[parent.boundary .. boundary]`),
//!   so shared prefixes (e.g. system prompts and tool definitions) are stored once.
//! - Restorable nodes additionally hold a fixed-size recurrent-state checkpoint (GDN conv/ssm,
//!   PLE conv/ngram, QSA indexer tail) valid at `boundary`.
//! - Two-tier storage: spare VRAM above the configured reserve (auto-detected) plus pinned host
//!   RAM (auto-sized from `MemAvailable`), with leaf-first LRU eviction under byte budgets.
//! - Same-session follow-ups whose prefix is already resident in slot 0's VRAM KV cache skip
//!   all KV DMA transfers and restore only the recurrent checkpoint.

use crate::kv::KvCacheGpu;
use crate::loader::KvMode;
use crate::{EngineError, EngineResult};
use phonon_kernels::{CudaStream, DeviceBuf, PinnedBuf};

const MIB: usize = 1024 * 1024;
const GIB: usize = 1024 * 1024 * 1024;
/// Extra VRAM headroom kept above `vram_reserve_bytes` so ephemeral prefill workspaces never contend.
const VRAM_WORKSPACE_HEADROOM: usize = 512 * MIB;
const MIN_HOST_RAM_BUDGET: usize = 512 * MIB;
const MAX_HOST_RAM_BUDGET: usize = 4 * GIB;
const FALLBACK_HOST_RAM_BUDGET: usize = 2 * GIB;
const MAX_FREE_REC_BUFS: usize = 3;
const MAX_FREE_KV_BUFS: usize = 8;

pub type NodeId = usize;
const ROOT: NodeId = 0;

/// Prompt-prefix cache mode across consecutive solo requests.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PrefixCacheMode {
    /// Disabled: every request prefills from scratch.
    Off,
    /// Chunk-aligned snapshots only: bit-identical to cold prefill.
    Exact,
    /// Chunk-aligned plus exact prompt-end and post-reply snapshots (default):
    /// follow-up turns prefill only their newly added tokens.
    #[default]
    Fast,
}

impl PrefixCacheMode {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "fast" | "on" | "1" | "true" => Some(Self::Fast),
            "exact" => Some(Self::Exact),
            "off" | "0" | "false" => Some(Self::Off),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Exact => "exact",
            Self::Fast => "fast",
        }
    }

    pub fn is_enabled(self) -> bool {
        self != Self::Off
    }

    pub fn from_env() -> Self {
        let mut mode = std::env::var("PHONON_PREFIX_CACHE")
            .ok()
            .and_then(|v| Self::parse(&v))
            .unwrap_or(Self::Fast);
        // Debug override kept for bisecting exact vs fast behavior.
        if mode.is_enabled() {
            match std::env::var("PHONON_PREFIX_EXACT").ok().as_deref() {
                Some("1" | "on" | "true") => mode = Self::Exact,
                Some("0" | "off" | "false") => mode = Self::Fast,
                _ => {}
            }
        }
        mode
    }
}

pub fn prefix_restorable(boundary: usize, chunk: usize, mode: PrefixCacheMode) -> bool {
    match mode {
        PrefixCacheMode::Off => false,
        PrefixCacheMode::Exact => boundary.is_multiple_of(chunk),
        PrefixCacheMode::Fast => true,
    }
}

/// Length of the common token prefix of two sequences.
pub fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// Snapshot of current prefix-cache occupancy and budgets.
#[derive(Debug, Clone, Copy, Default)]
pub struct PrefixCacheStats {
    pub nodes: usize,
    pub snapshots: usize,
    pub ram_bytes: usize,
    pub vram_bytes: usize,
    pub ram_budget_bytes: usize,
    pub vram_budget_bytes: usize,
    pub evictions: usize,
}

/// Backing storage for a cached KV slice or recurrent checkpoint.
pub enum CacheBuf {
    Vram(DeviceBuf),
    Pinned(PinnedBuf),
}

impl CacheBuf {
    pub fn len_bytes(&self) -> usize {
        match self {
            Self::Vram(b) => b.len_bytes(),
            Self::Pinned(b) => b.len_bytes(),
        }
    }

    pub fn is_vram(&self) -> bool {
        matches!(self, Self::Vram(_))
    }

    pub fn copy_from_device_async(
        &mut self,
        dst_off: usize,
        src: &DeviceBuf,
        src_off: usize,
        bytes: usize,
        stream: &CudaStream,
    ) -> EngineResult<()> {
        if bytes == 0 {
            return Ok(());
        }
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        match self {
            Self::Vram(dst) => {
                phonon_kernels::copy_d2d_async(dst, dst_off, src, src_off, bytes, stream)
                    .map_err(map_err)
            }
            Self::Pinned(dst) => {
                let slice = &mut dst.as_mut_slice()[dst_off..dst_off + bytes];
                phonon_kernels::copy_d2h_async(src, src_off, slice, stream).map_err(map_err)
            }
        }
    }

    pub fn copy_to_device_async(
        &self,
        src_off: usize,
        dst: &mut DeviceBuf,
        dst_off: usize,
        bytes: usize,
        stream: &CudaStream,
    ) -> EngineResult<()> {
        if bytes == 0 {
            return Ok(());
        }
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        match self {
            Self::Vram(src) => {
                phonon_kernels::copy_d2d_async(dst, dst_off, src, src_off, bytes, stream)
                    .map_err(map_err)
            }
            Self::Pinned(src) => {
                let slice = &src.as_slice()[src_off..src_off + bytes];
                phonon_kernels::copy_h2d_async(dst, dst_off, slice, stream).map_err(map_err)
            }
        }
    }
}

/// Layout descriptor for one QSA layer's GPU KV cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvLayerSpec {
    pub mode: KvMode,
    pub num_kv_heads: usize,
    pub head_dim: usize,
}

impl KvLayerSpec {
    pub fn from_kv(kv: &KvCacheGpu) -> Self {
        Self {
            mode: kv.mode,
            num_kv_heads: kv.num_kv_heads,
            head_dim: kv.head_dim,
        }
    }

    /// Bytes per token for each sub-buffer (codes, scales) in NVFP4 mode.
    fn nvfp4_strides(self) -> (usize, usize) {
        (
            self.num_kv_heads * (self.head_dim / 2),
            self.num_kv_heads * (self.head_dim / 16),
        )
    }

    /// Bytes per token for K (or V) in BF16 mode.
    fn bf16_stride(self) -> usize {
        self.num_kv_heads * self.head_dim * 2
    }

    /// Exact byte size for token range `[start .. end]` (including finalized `idx_k_fp8` blocks).
    pub fn slice_bytes(self, start: usize, end: usize) -> usize {
        let n_tok = end.saturating_sub(start);
        let n_blk = (end / 4).saturating_sub(start / 4);
        let kv_bytes = match self.mode {
            KvMode::Nvfp4 => {
                let (c, s) = self.nvfp4_strides();
                n_tok * 2 * (c + s)
            }
            KvMode::Bf16 => n_tok * 2 * self.bf16_stride(),
        };
        kv_bytes + n_blk * 128
    }
}

pub fn kv_slice_total_bytes(specs: &[KvLayerSpec], start: usize, end: usize) -> usize {
    specs.iter().map(|sp| sp.slice_bytes(start, end)).sum()
}

/// Incremental QSA KV + indexer slice covering token range `[start .. end]`.
pub struct KvSlice {
    pub start: usize,
    pub end: usize,
    pub buf: CacheBuf,
}

/// Fixed-size recurrent-state checkpoint (GDN + PLE + QSA indexer tail) at `boundary`.
pub struct RecurrentSnap {
    pub buf: CacheBuf,
    pub ngram: Vec<u32>,
}

struct RadixNode {
    parent: Option<NodeId>,
    children: Vec<NodeId>,
    edge_tokens: Vec<u32>,
    boundary: usize,
    kv: Option<KvSlice>,
    recurrent: Option<RecurrentSnap>,
    last_used: u64,
}

impl RadixNode {
    fn root() -> Self {
        Self {
            parent: None,
            children: Vec::new(),
            edge_tokens: Vec::new(),
            boundary: 0,
            kv: None,
            recurrent: None,
            last_used: 0,
        }
    }
}

/// Read `MemAvailable` in bytes from `/proc/meminfo` (Linux).
fn host_mem_available_bytes() -> Option<usize> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kb: usize = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb * 1024);
        }
    }
    None
}

fn auto_host_ram_budget_bytes() -> usize {
    if let Some(mb) = std::env::var("PHONON_PREFIX_CACHE_RAM_MB")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
    {
        return mb.saturating_mul(MIB);
    }
    let avail = host_mem_available_bytes().unwrap_or(FALLBACK_HOST_RAM_BUDGET * 8);
    (avail / 8).clamp(MIN_HOST_RAM_BUDGET, MAX_HOST_RAM_BUDGET)
}

fn auto_vram_budget_bytes(vram_reserve_bytes: usize) -> usize {
    if let Some(mb) = std::env::var("PHONON_PREFIX_CACHE_VRAM_MB")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
    {
        return mb.saturating_mul(MIB);
    }
    if !phonon_kernels::has_cuda() {
        return 0;
    }
    let free = phonon_kernels::mem_get_info().map(|(f, _)| f).unwrap_or(0);
    free.saturating_sub(vram_reserve_bytes.saturating_add(VRAM_WORKSPACE_HEADROOM))
}

fn max_snaps_env_override() -> Option<usize> {
    std::env::var("PHONON_PREFIX_CACHE_SNAPSHOTS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
}

/// Copy `[start .. end]` of all QSA KV caches from GPU into `dst` asynchronously.
pub fn capture_kv_slice_async(
    kv_caches: &[Option<KvCacheGpu>],
    start: usize,
    end: usize,
    dst: &mut CacheBuf,
    stream: &CudaStream,
) -> EngineResult<()> {
    let n_tok = end.saturating_sub(start);
    let b_start = start / 4;
    let b_end = end / 4;
    let n_blk = b_end.saturating_sub(b_start);
    let mut off = 0usize;
    for kv in kv_caches.iter().flatten() {
        let sp = KvLayerSpec::from_kv(kv);
        match kv.mode {
            KvMode::Nvfp4 => {
                let (c_stride, s_stride) = sp.nvfp4_strides();
                let c_bytes = n_tok * c_stride;
                let s_bytes = n_tok * s_stride;
                let c_off = start * c_stride;
                let s_off = start * s_stride;
                if let Some(ref k_c) = kv.k_codes {
                    dst.copy_from_device_async(off, k_c, c_off, c_bytes, stream)?;
                    off += c_bytes;
                }
                if let Some(ref k_s) = kv.k_scales {
                    dst.copy_from_device_async(off, k_s, s_off, s_bytes, stream)?;
                    off += s_bytes;
                }
                if let Some(ref v_c) = kv.v_codes {
                    dst.copy_from_device_async(off, v_c, c_off, c_bytes, stream)?;
                    off += c_bytes;
                }
                if let Some(ref v_s) = kv.v_scales {
                    dst.copy_from_device_async(off, v_s, s_off, s_bytes, stream)?;
                    off += s_bytes;
                }
            }
            KvMode::Bf16 => {
                let b_stride = sp.bf16_stride();
                let b_bytes = n_tok * b_stride;
                let b_off = start * b_stride;
                if let Some(ref k_b) = kv.k_bf16 {
                    dst.copy_from_device_async(off, k_b, b_off, b_bytes, stream)?;
                    off += b_bytes;
                }
                if let Some(ref v_b) = kv.v_bf16 {
                    dst.copy_from_device_async(off, v_b, b_off, b_bytes, stream)?;
                    off += b_bytes;
                }
            }
        }
        let idx_bytes = n_blk * 128;
        dst.copy_from_device_async(off, &kv.idx_k_fp8, b_start * 128, idx_bytes, stream)?;
        off += idx_bytes;
    }
    Ok(())
}

/// Restore a `KvSlice` covering `[slice.start .. slice.end]` into a slot's GPU KV caches.
pub fn restore_kv_slice_async(
    kv_caches: &mut [Option<KvCacheGpu>],
    slice: &KvSlice,
    stream: &CudaStream,
) -> EngineResult<()> {
    let start = slice.start;
    let end = slice.end;
    let n_tok = end.saturating_sub(start);
    let b_start = start / 4;
    let b_end = end / 4;
    let n_blk = b_end.saturating_sub(b_start);
    let mut off = 0usize;
    for kv in kv_caches.iter_mut().flatten() {
        let sp = KvLayerSpec::from_kv(kv);
        match kv.mode {
            KvMode::Nvfp4 => {
                let (c_stride, s_stride) = sp.nvfp4_strides();
                let c_bytes = n_tok * c_stride;
                let s_bytes = n_tok * s_stride;
                let c_off = start * c_stride;
                let s_off = start * s_stride;
                if let Some(ref mut k_c) = kv.k_codes {
                    slice
                        .buf
                        .copy_to_device_async(off, k_c, c_off, c_bytes, stream)?;
                    off += c_bytes;
                }
                if let Some(ref mut k_s) = kv.k_scales {
                    slice
                        .buf
                        .copy_to_device_async(off, k_s, s_off, s_bytes, stream)?;
                    off += s_bytes;
                }
                if let Some(ref mut v_c) = kv.v_codes {
                    slice
                        .buf
                        .copy_to_device_async(off, v_c, c_off, c_bytes, stream)?;
                    off += c_bytes;
                }
                if let Some(ref mut v_s) = kv.v_scales {
                    slice
                        .buf
                        .copy_to_device_async(off, v_s, s_off, s_bytes, stream)?;
                    off += s_bytes;
                }
            }
            KvMode::Bf16 => {
                let b_stride = sp.bf16_stride();
                let b_bytes = n_tok * b_stride;
                let b_off = start * b_stride;
                if let Some(ref mut k_b) = kv.k_bf16 {
                    slice
                        .buf
                        .copy_to_device_async(off, k_b, b_off, b_bytes, stream)?;
                    off += b_bytes;
                }
                if let Some(ref mut v_b) = kv.v_bf16 {
                    slice
                        .buf
                        .copy_to_device_async(off, v_b, b_off, b_bytes, stream)?;
                    off += b_bytes;
                }
            }
        }
        let idx_bytes = n_blk * 128;
        slice
            .buf
            .copy_to_device_async(off, &mut kv.idx_k_fp8, b_start * 128, idx_bytes, stream)?;
        off += idx_bytes;
    }
    Ok(())
}

/// Split a `KvSlice` covering `[start .. end]` at `mid` into `[start .. mid]` and `[mid .. end]`.
fn split_kv_slice(
    specs: &[KvLayerSpec],
    orig: &KvSlice,
    mid: usize,
    stream: Option<&CudaStream>,
) -> EngineResult<(KvSlice, KvSlice)> {
    let start = orig.start;
    let end = orig.end;
    let left_bytes = kv_slice_total_bytes(specs, start, mid);
    let right_bytes = kv_slice_total_bytes(specs, mid, end);
    let left_toks = mid - start;
    let total_toks = end - start;
    let b_start = start / 4;
    let b_mid = mid / 4;
    let b_end = end / 4;
    let left_blks = b_mid - b_start;
    let total_blks = b_end - b_start;

    let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
    match &orig.buf {
        CacheBuf::Pinned(src_buf) => {
            let mut left_buf = phonon_kernels::alloc_pinned_bytes(left_bytes).map_err(map_err)?;
            let mut right_buf = phonon_kernels::alloc_pinned_bytes(right_bytes).map_err(map_err)?;
            let src = src_buf.as_slice();
            let ldst = left_buf.as_mut_slice();
            let rdst = right_buf.as_mut_slice();
            let mut soff = 0usize;
            let mut loff = 0usize;
            let mut roff = 0usize;
            let mut copy_part = |stride: usize,
                                 count_l: usize,
                                 count_tot: usize,
                                 soff: &mut usize,
                                 loff: &mut usize,
                                 roff: &mut usize| {
                let lb = count_l * stride;
                let rb = (count_tot - count_l) * stride;
                ldst[*loff..*loff + lb].copy_from_slice(&src[*soff..*soff + lb]);
                rdst[*roff..*roff + rb].copy_from_slice(&src[*soff + lb..*soff + lb + rb]);
                *soff += lb + rb;
                *loff += lb;
                *roff += rb;
            };
            for sp in specs {
                match sp.mode {
                    KvMode::Nvfp4 => {
                        let (cs, ss) = sp.nvfp4_strides();
                        copy_part(cs, left_toks, total_toks, &mut soff, &mut loff, &mut roff);
                        copy_part(ss, left_toks, total_toks, &mut soff, &mut loff, &mut roff);
                        copy_part(cs, left_toks, total_toks, &mut soff, &mut loff, &mut roff);
                        copy_part(ss, left_toks, total_toks, &mut soff, &mut loff, &mut roff);
                    }
                    KvMode::Bf16 => {
                        let bs = sp.bf16_stride();
                        copy_part(bs, left_toks, total_toks, &mut soff, &mut loff, &mut roff);
                        copy_part(bs, left_toks, total_toks, &mut soff, &mut loff, &mut roff);
                    }
                }
                copy_part(128, left_blks, total_blks, &mut soff, &mut loff, &mut roff);
            }
            Ok((
                KvSlice {
                    start,
                    end: mid,
                    buf: CacheBuf::Pinned(left_buf),
                },
                KvSlice {
                    start: mid,
                    end,
                    buf: CacheBuf::Pinned(right_buf),
                },
            ))
        }
        CacheBuf::Vram(src_dev) => {
            let stream = stream.ok_or_else(|| {
                EngineError::Invalid("splitting VRAM KV slice requires CUDA stream".into())
            })?;
            let mut left_dev = phonon_kernels::alloc_bytes(left_bytes).map_err(map_err)?;
            let mut right_dev = phonon_kernels::alloc_bytes(right_bytes).map_err(map_err)?;
            let mut soff = 0usize;
            let mut loff = 0usize;
            let mut roff = 0usize;
            let mut copy_part = |stride: usize,
                                 count_l: usize,
                                 count_tot: usize,
                                 soff: &mut usize,
                                 loff: &mut usize,
                                 roff: &mut usize|
             -> EngineResult<()> {
                let lb = count_l * stride;
                let rb = (count_tot - count_l) * stride;
                phonon_kernels::copy_d2d_async(&mut left_dev, *loff, src_dev, *soff, lb, stream)
                    .map_err(map_err)?;
                phonon_kernels::copy_d2d_async(
                    &mut right_dev,
                    *roff,
                    src_dev,
                    *soff + lb,
                    rb,
                    stream,
                )
                .map_err(map_err)?;
                *soff += lb + rb;
                *loff += lb;
                *roff += rb;
                Ok(())
            };
            for sp in specs {
                match sp.mode {
                    KvMode::Nvfp4 => {
                        let (cs, ss) = sp.nvfp4_strides();
                        copy_part(cs, left_toks, total_toks, &mut soff, &mut loff, &mut roff)?;
                        copy_part(ss, left_toks, total_toks, &mut soff, &mut loff, &mut roff)?;
                        copy_part(cs, left_toks, total_toks, &mut soff, &mut loff, &mut roff)?;
                        copy_part(ss, left_toks, total_toks, &mut soff, &mut loff, &mut roff)?;
                    }
                    KvMode::Bf16 => {
                        let bs = sp.bf16_stride();
                        copy_part(bs, left_toks, total_toks, &mut soff, &mut loff, &mut roff)?;
                        copy_part(bs, left_toks, total_toks, &mut soff, &mut loff, &mut roff)?;
                    }
                }
                copy_part(128, left_blks, total_blks, &mut soff, &mut loff, &mut roff)?;
            }
            phonon_kernels::stream_sync(stream).map_err(map_err)?;
            Ok((
                KvSlice {
                    start,
                    end: mid,
                    buf: CacheBuf::Vram(left_dev),
                },
                KvSlice {
                    start: mid,
                    end,
                    buf: CacheBuf::Vram(right_dev),
                },
            ))
        }
    }
}

/// Multi-conversation hybrid radix prefix cache.
pub struct RadixPrefixCache {
    nodes: Vec<Option<RadixNode>>,
    free_ids: Vec<NodeId>,
    free_rec_pinned: Vec<PinnedBuf>,
    clock: u64,
    ram_bytes: usize,
    vram_bytes: usize,
    ram_budget_bytes: usize,
    vram_budget_bytes: usize,
    max_snaps_override: Option<usize>,
    evictions: usize,
    /// Nodes whose KV edge slice has not been captured yet, tagged with the owning `slot_id`
    /// whose live VRAM KV cache currently holds the edge (capture is deferred until after the
    /// response, or before the slot's KV is overwritten, another slot restores the edge, or
    /// the edge is split).
    pending_kv: Vec<(usize, NodeId)>,
    /// KV slice buffers released by eviction, kept for reuse (bounded).
    free_kv_pinned: Vec<PinnedBuf>,
    /// Exact token prefix currently resident in each slot's VRAM KV cache.
    slot_resident_tokens: Vec<Vec<u32>>,
    /// Token sequence for each active slot currently being prefilled/decoded.
    slot_active_tokens: Vec<Vec<u32>>,
    /// Deepest cached node currently pinned by each active slot (prevents LRU eviction of
    /// in-use prefixes while concurrent slots run).
    slot_pin_tip: Vec<Option<NodeId>>,
}

impl Default for RadixPrefixCache {
    fn default() -> Self {
        Self::new(auto_host_ram_budget_bytes(), 0, max_snaps_env_override())
    }
}

impl RadixPrefixCache {
    pub fn new(
        ram_budget_bytes: usize,
        vram_budget_bytes: usize,
        max_snaps_override: Option<usize>,
    ) -> Self {
        Self {
            nodes: vec![Some(RadixNode::root())],
            free_ids: Vec::new(),
            free_rec_pinned: Vec::new(),
            clock: 1,
            ram_bytes: 0,
            vram_bytes: 0,
            ram_budget_bytes,
            vram_budget_bytes,
            max_snaps_override,
            evictions: 0,
            pending_kv: Vec::new(),
            free_kv_pinned: Vec::new(),
            slot_resident_tokens: vec![Vec::new()],
            slot_active_tokens: vec![Vec::new()],
            slot_pin_tip: vec![None],
        }
    }

    fn ensure_slot(&mut self, slot_id: usize) {
        if slot_id >= self.slot_resident_tokens.len() {
            let new_len = slot_id + 1;
            self.slot_resident_tokens.resize_with(new_len, Vec::new);
            self.slot_active_tokens.resize_with(new_len, Vec::new);
            self.slot_pin_tip.resize(new_len, None);
        }
    }

    pub fn slot_resident_tokens(&self, slot_id: usize) -> &[u32] {
        self.slot_resident_tokens
            .get(slot_id)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    pub fn take_slot_resident_tokens(&mut self, slot_id: usize) -> Vec<u32> {
        self.ensure_slot(slot_id);
        std::mem::take(&mut self.slot_resident_tokens[slot_id])
    }

    pub fn set_slot_resident_tokens(&mut self, slot_id: usize, tokens: Vec<u32>) {
        self.ensure_slot(slot_id);
        self.slot_resident_tokens[slot_id] = tokens;
    }

    pub fn clear_slot_resident_tokens(&mut self, slot_id: usize) {
        if let Some(v) = self.slot_resident_tokens.get_mut(slot_id) {
            v.clear();
        }
    }

    pub fn slot_active_tokens(&self, slot_id: usize) -> &[u32] {
        self.slot_active_tokens
            .get(slot_id)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    pub fn set_slot_active_tokens(&mut self, slot_id: usize, tokens: Vec<u32>) {
        self.ensure_slot(slot_id);
        self.slot_active_tokens[slot_id] = tokens;
    }

    pub fn clear_slot_active_tokens(&mut self, slot_id: usize) {
        if let Some(v) = self.slot_active_tokens.get_mut(slot_id) {
            v.clear();
        }
    }

    pub fn pin_slot(&mut self, slot_id: usize, tip: NodeId) {
        self.ensure_slot(slot_id);
        self.slot_pin_tip[slot_id] = Some(tip);
    }

    pub fn unpin_slot(&mut self, slot_id: usize) {
        if let Some(p) = self.slot_pin_tip.get_mut(slot_id) {
            *p = None;
        }
    }

    /// Clear per-slot tracking (residency, active tokens, pin, uncaptured pending KV) for one slot
    /// without invalidating the shared radix tree.
    pub fn clear_slot_tracking(&mut self, slot_id: usize) {
        self.clear_slot_resident_tokens(slot_id);
        self.clear_slot_active_tokens(slot_id);
        self.unpin_slot(slot_id);
        self.pending_kv.retain(|&(sid, _)| sid != slot_id);
    }

    /// Auto-size host RAM and spare VRAM budgets after model & expert pool initialization.
    pub fn configure_budgets(&mut self, vram_reserve_bytes: usize) {
        self.ram_budget_bytes = auto_host_ram_budget_bytes();
        self.vram_budget_bytes = auto_vram_budget_bytes(vram_reserve_bytes);
        self.max_snaps_override = max_snaps_env_override();
    }

    /// Explicitly override host RAM and VRAM budgets in bytes (e.g. for tests).
    pub fn set_budgets(&mut self, ram_budget_bytes: usize, vram_budget_bytes: usize) {
        self.ram_budget_bytes = ram_budget_bytes;
        self.vram_budget_bytes = vram_budget_bytes;
        self.evict_to_budget_with_pins(None, 1);
    }

    pub fn stats(&self) -> PrefixCacheStats {
        let mut nodes = 0usize;
        let mut snapshots = 0usize;
        for n in self.nodes.iter().skip(1).flatten() {
            nodes += 1;
            if n.recurrent.is_some() {
                snapshots += 1;
            }
        }
        PrefixCacheStats {
            nodes,
            snapshots,
            ram_bytes: self.ram_bytes,
            vram_bytes: self.vram_bytes,
            ram_budget_bytes: self.ram_budget_bytes,
            vram_budget_bytes: self.vram_budget_bytes,
            evictions: self.evictions,
        }
    }

    pub fn snapshot_count(&self) -> usize {
        self.nodes
            .iter()
            .skip(1)
            .flatten()
            .filter(|n| n.recurrent.is_some())
            .count()
    }

    pub fn is_disabled_by_budget(&self) -> bool {
        self.max_snaps_override == Some(0)
            || (self.ram_budget_bytes == 0 && self.vram_budget_bytes == 0)
    }

    /// Drop all cached nodes and clear slot 0 residency tracking.
    pub fn invalidate(&mut self) {
        for id in 1..self.nodes.len() {
            if let Some(n) = self.nodes[id].take() {
                self.account_remove_node(n);
            }
        }
        if let Some(root) = self.nodes[ROOT].as_mut() {
            root.children.clear();
        }
        self.free_ids.clear();
        self.pending_kv.clear();
        self.ram_bytes = 0;
        self.vram_bytes = 0;
        for v in &mut self.slot_resident_tokens {
            v.clear();
        }
        for v in &mut self.slot_active_tokens {
            v.clear();
        }
        self.slot_pin_tip.fill(None);
    }

    pub fn clear_free_pool(&mut self) {
        self.free_rec_pinned.clear();
        self.free_kv_pinned.clear();
    }

    /// Allocate a pinned host buffer for recurrent state (reusing from free list if available).
    pub fn alloc_recurrent_pinned(&mut self, bytes: usize) -> Option<PinnedBuf> {
        if let Some(b) = self.free_rec_pinned.pop()
            && b.len_bytes() >= bytes
        {
            return Some(b);
        }
        phonon_kernels::alloc_pinned_bytes(bytes).ok()
    }

    /// Return an unused pinned recurrent buffer to the bounded free list.
    pub fn recycle_recurrent_pinned(&mut self, buf: PinnedBuf) {
        if self.free_rec_pinned.len() < MAX_FREE_REC_BUFS {
            self.free_rec_pinned.push(buf);
        }
    }

    /// Allocate a recurrent-checkpoint buffer: a recycled pinned buffer first (cudaMallocHost
    /// of a fresh ~63 MiB buffer costs ~11 ms), then spare VRAM, then a fresh pinned buffer.
    pub fn alloc_recurrent_buf(&mut self, bytes: usize) -> Option<CacheBuf> {
        if let Some(b) = self.free_rec_pinned.pop()
            && b.len_bytes() >= bytes
        {
            return Some(CacheBuf::Pinned(b));
        }
        self.alloc_cache_buf(bytes)
    }

    /// Pre-allocate recurrent checkpoint buffers at load time so the first request's
    /// prompt-end snapshot does not pay cudaMallocHost on the critical path.
    pub fn prewarm_recurrent(&mut self, bytes: usize) {
        while self.free_rec_pinned.len() < MAX_FREE_REC_BUFS {
            match phonon_kernels::alloc_pinned_bytes(bytes) {
                Ok(b) => self.free_rec_pinned.push(b),
                Err(_) => break,
            }
        }
    }

    /// Refill the recurrent-buffer free list (call off the TTFT path, e.g. after a response).
    pub fn replenish_recurrent(&mut self, bytes: usize) {
        self.prewarm_recurrent(bytes);
    }

    pub fn free_recurrent_len(&self) -> usize {
        self.free_rec_pinned.len()
    }

    pub fn has_pending_kv(&self) -> bool {
        !self.pending_kv.is_empty()
    }

    pub fn has_pending_kv_for_slot(&self, slot_id: usize) -> bool {
        self.pending_kv.iter().any(|&(sid, _)| sid == slot_id)
    }

    pub fn has_pending_kv_on_path(&self, path: &[NodeId]) -> bool {
        self.pending_kv.iter().any(|&(_, nid)| path.contains(&nid))
    }

    fn alloc_kv_buf(&mut self, bytes: usize) -> Option<CacheBuf> {
        if bytes > 0
            && self.vram_bytes.saturating_add(bytes) <= self.vram_budget_bytes
            && let Ok(dev) = phonon_kernels::alloc_bytes(bytes)
        {
            return Some(CacheBuf::Vram(dev));
        }
        if let Some(i) = self
            .free_kv_pinned
            .iter()
            .position(|b| b.len_bytes() >= bytes && b.len_bytes() <= bytes.saturating_mul(2))
        {
            return Some(CacheBuf::Pinned(self.free_kv_pinned.swap_remove(i)));
        }
        phonon_kernels::alloc_pinned_bytes(bytes)
            .ok()
            .map(CacheBuf::Pinned)
    }

    /// Allocate a `CacheBuf` preferring VRAM if spare VRAM budget allows, else pinned RAM.
    pub fn alloc_cache_buf(&mut self, bytes: usize) -> Option<CacheBuf> {
        if bytes > 0
            && self.vram_bytes.saturating_add(bytes) <= self.vram_budget_bytes
            && let Ok(dev) = phonon_kernels::alloc_bytes(bytes)
        {
            return Some(CacheBuf::Vram(dev));
        }
        phonon_kernels::alloc_pinned_bytes(bytes)
            .ok()
            .map(CacheBuf::Pinned)
    }

    fn alloc_node_id(&mut self, node: RadixNode) -> NodeId {
        if let Some(id) = self.free_ids.pop() {
            self.nodes[id] = Some(node);
            id
        } else {
            let id = self.nodes.len();
            self.nodes.push(Some(node));
            id
        }
    }

    fn account_add_buf(&mut self, buf: &CacheBuf) {
        let b = buf.len_bytes();
        if buf.is_vram() {
            self.vram_bytes += b;
        } else {
            self.ram_bytes += b;
        }
    }

    fn account_sub_buf(&mut self, buf: &CacheBuf) {
        let b = buf.len_bytes();
        if buf.is_vram() {
            self.vram_bytes = self.vram_bytes.saturating_sub(b);
        } else {
            self.ram_bytes = self.ram_bytes.saturating_sub(b);
        }
    }

    fn account_remove_node(&mut self, node: RadixNode) {
        if let Some(kv) = node.kv {
            self.account_sub_buf(&kv.buf);
            if let CacheBuf::Pinned(pb) = kv.buf
                && self.free_kv_pinned.len() < MAX_FREE_KV_BUFS
            {
                self.free_kv_pinned.push(pb);
            }
        }
        if let Some(rec) = node.recurrent {
            self.account_sub_buf(&rec.buf);
            if let CacheBuf::Pinned(pb) = rec.buf {
                self.recycle_recurrent_pinned(pb);
            }
        }
    }

    /// Capture the KV edge of one node with deferred capture from its owning slot's live KV cache.
    fn capture_node_kv<F>(
        &mut self,
        id: NodeId,
        specs: &[KvLayerSpec],
        stream: Option<&CudaStream>,
        capture_kv: &mut F,
    ) -> EngineResult<()>
    where
        F: FnMut(usize, usize, usize, &mut CacheBuf) -> EngineResult<()>,
    {
        let owner_slot = self
            .pending_kv
            .iter()
            .find(|&&(_, nid)| nid == id)
            .map(|&(sid, _)| sid)
            .unwrap_or(0);
        self.pending_kv.retain(|&(_, nid)| nid != id);
        let Some(node) = self.nodes.get(id).and_then(|n| n.as_ref()) else {
            return Ok(());
        };
        if node.kv.is_some() {
            return Ok(());
        }
        let end = node.boundary;
        let start = node
            .parent
            .and_then(|pid| self.nodes[pid].as_ref())
            .map_or(0, |p| p.boundary);
        let bytes = kv_slice_total_bytes(specs, start, end);
        if bytes == 0 {
            return Ok(());
        }
        let Some(mut buf) = self.alloc_kv_buf(bytes) else {
            return Ok(());
        };
        capture_kv(owner_slot, start, end, &mut buf)?;
        let _ = stream;
        self.account_add_buf(&buf);
        if let Some(n) = self.nodes[id].as_mut() {
            n.kv = Some(KvSlice { start, end, buf });
        }
        Ok(())
    }

    /// Materialize deferred KV edges owned by `slot_id` from that slot's live KV cache.
    pub fn flush_pending_kv_for_slot<F>(
        &mut self,
        slot_id: usize,
        specs: &[KvLayerSpec],
        chunk: usize,
        stream: Option<&CudaStream>,
        mut capture_kv: F,
    ) -> EngineResult<()>
    where
        F: FnMut(usize, usize, usize, &mut CacheBuf) -> EngineResult<()>,
    {
        let to_flush: Vec<NodeId> = self
            .pending_kv
            .iter()
            .filter_map(|&(sid, nid)| (sid == slot_id).then_some(nid))
            .collect();
        if to_flush.is_empty() {
            return Ok(());
        }
        let last = to_flush.last().copied();
        for id in to_flush {
            self.capture_node_kv(id, specs, stream, &mut capture_kv)?;
        }
        self.evict_to_budget_with_pins(last, chunk);
        Ok(())
    }

    /// Materialize any deferred KV edges along `path` from whichever active slot owns each edge.
    pub fn flush_pending_kv_for_path<F>(
        &mut self,
        path: &[NodeId],
        specs: &[KvLayerSpec],
        chunk: usize,
        stream: Option<&CudaStream>,
        mut capture_kv: F,
    ) -> EngineResult<()>
    where
        F: FnMut(usize, usize, usize, &mut CacheBuf) -> EngineResult<()>,
    {
        let to_flush: Vec<NodeId> = self
            .pending_kv
            .iter()
            .filter_map(|&(_, nid)| path.contains(&nid).then_some(nid))
            .collect();
        if to_flush.is_empty() {
            return Ok(());
        }
        let protect_tip = path.last().copied();
        for id in to_flush {
            self.capture_node_kv(id, specs, stream, &mut capture_kv)?;
        }
        self.evict_to_budget_with_pins(protect_tip, chunk);
        Ok(())
    }

    /// Materialize every deferred KV edge from its owning slot's live KV cache.
    pub fn flush_pending_kv<F>(
        &mut self,
        specs: &[KvLayerSpec],
        chunk: usize,
        stream: Option<&CudaStream>,
        mut capture_kv: F,
    ) -> EngineResult<()>
    where
        F: FnMut(usize, usize, usize, &mut CacheBuf) -> EngineResult<()>,
    {
        let to_flush: Vec<NodeId> = self.pending_kv.iter().map(|&(_, nid)| nid).collect();
        let last = to_flush.last().copied();
        for id in to_flush {
            self.capture_node_kv(id, specs, stream, &mut capture_kv)?;
        }
        self.evict_to_budget_with_pins(last, chunk);
        Ok(())
    }

    /// Find the deepest restorable node whose token sequence is a strict prefix of `prompt`.
    pub fn match_prefix(
        &self,
        prompt: &[u32],
        chunk: usize,
        mode: PrefixCacheMode,
    ) -> Option<(NodeId, usize)> {
        if !mode.is_enabled() || prompt.len() <= 1 {
            return None;
        }
        let mut cur = ROOT;
        let mut pos = 0usize;
        let mut best: Option<(NodeId, usize)> = None;
        loop {
            if pos >= prompt.len() {
                break;
            }
            let first = prompt[pos];
            let children = &self.nodes[cur].as_ref()?.children;
            let next_id = children.iter().copied().find(|&cid| {
                self.nodes[cid]
                    .as_ref()
                    .and_then(|n| n.edge_tokens.first().copied())
                    == Some(first)
            });
            let Some(cid) = next_id else {
                break;
            };
            let child = self.nodes[cid].as_ref()?;
            let lcp = common_prefix_len(&child.edge_tokens, &prompt[pos..]);
            if lcp < child.edge_tokens.len() {
                break;
            }
            pos += lcp;
            if child.boundary < prompt.len()
                && child.recurrent.is_some()
                && prefix_restorable(child.boundary, chunk, mode)
            {
                best = Some((cid, child.boundary));
            }
            cur = cid;
        }
        best
    }

    /// Check whether a recurrent snapshot already exists for exact token prefix `tokens[..boundary]`.
    pub fn has_snapshot(&self, tokens: &[u32], boundary: usize) -> bool {
        if boundary == 0 || boundary > tokens.len() {
            return false;
        }
        let target = &tokens[..boundary];
        let mut cur = ROOT;
        let mut pos = 0usize;
        while pos < target.len() {
            let first = target[pos];
            let Some(node) = self.nodes[cur].as_ref() else {
                return false;
            };
            let Some(cid) = node.children.iter().copied().find(|&cid| {
                self.nodes[cid]
                    .as_ref()
                    .and_then(|n| n.edge_tokens.first().copied())
                    == Some(first)
            }) else {
                return false;
            };
            let child = self.nodes[cid].as_ref().unwrap();
            let lcp = common_prefix_len(&child.edge_tokens, &target[pos..]);
            if lcp < child.edge_tokens.len() {
                return false;
            }
            pos += lcp;
            cur = cid;
        }
        self.nodes[cur]
            .as_ref()
            .is_some_and(|n| n.boundary == boundary && n.recurrent.is_some())
    }

    /// Return the path of non-root `NodeId`s from root's child down to `target`.
    pub fn path_to(&self, target: NodeId) -> Vec<NodeId> {
        let mut path = Vec::new();
        let mut cur = target;
        while cur != ROOT {
            path.push(cur);
            cur = self.nodes[cur]
                .as_ref()
                .and_then(|n| n.parent)
                .unwrap_or(ROOT);
        }
        path.reverse();
        path
    }

    /// Mark every node along `path` as most recently used.
    pub fn touch_path(&mut self, path: &[NodeId]) {
        self.clock += 1;
        let t = self.clock;
        for &id in path {
            if let Some(n) = self.nodes[id].as_mut() {
                n.last_used = t;
            }
        }
    }

    pub fn node_kv(&self, id: NodeId) -> Option<&KvSlice> {
        self.nodes[id].as_ref().and_then(|n| n.kv.as_ref())
    }

    pub fn node_recurrent(&self, id: NodeId) -> Option<&RecurrentSnap> {
        self.nodes[id].as_ref().and_then(|n| n.recurrent.as_ref())
    }

    /// Return `(start, end)` token range for `id`'s KV edge.
    pub fn node_edge_range(&self, id: NodeId) -> Option<(usize, usize)> {
        let node = self.nodes.get(id)?.as_ref()?;
        let start = node
            .parent
            .and_then(|pid| self.nodes.get(pid)?.as_ref())
            .map_or(0, |p| p.boundary);
        Some((start, node.boundary))
    }

    /// Insert a recurrent checkpoint at `tokens[..boundary]`, capturing only the incremental KV
    /// edge `[parent.boundary .. boundary]` via `capture_kv`, splitting an existing edge if the
    /// prefix diverges mid-edge, and enforcing LRU memory budgets.
    pub fn insert_snapshot<F>(
        &mut self,
        slot_id: usize,
        tokens: &[u32],
        boundary: usize,
        rec: RecurrentSnap,
        specs: &[KvLayerSpec],
        chunk: usize,
        stream: Option<&CudaStream>,
        mut capture_kv: F,
    ) -> EngineResult<()>
    where
        F: FnMut(usize, usize, usize, &mut CacheBuf) -> EngineResult<()>,
    {
        if boundary == 0 || boundary > tokens.len() || self.is_disabled_by_budget() {
            if let CacheBuf::Pinned(pb) = rec.buf {
                self.recycle_recurrent_pinned(pb);
            }
            return Ok(());
        }
        let target = &tokens[..boundary];
        let mut cur = ROOT;
        let mut pos = 0usize;

        while pos < target.len() {
            let first = target[pos];
            let next_id = self.nodes[cur]
                .as_ref()
                .unwrap()
                .children
                .iter()
                .copied()
                .find(|&cid| {
                    self.nodes[cid]
                        .as_ref()
                        .and_then(|n| n.edge_tokens.first().copied())
                        == Some(first)
                });
            let Some(cid) = next_id else {
                break;
            };
            let lcp = {
                let child = self.nodes[cid].as_ref().unwrap();
                common_prefix_len(&child.edge_tokens, &target[pos..])
            };
            let child_edge_len = self.nodes[cid].as_ref().unwrap().edge_tokens.len();
            if lcp == child_edge_len {
                pos += lcp;
                cur = cid;
                continue;
            }
            // Diverged mid-edge (or `boundary` falls strictly inside `cid`'s edge): split `cid` at `pos + lcp`.
            let split_boundary = pos + lcp;
            if self.pending_kv.iter().any(|&(_, nid)| nid == cid) {
                self.capture_node_kv(cid, specs, stream, &mut capture_kv)?;
            }
            let (left_kv, right_kv) = {
                let child = self.nodes[cid].as_ref().unwrap();
                match child.kv.as_ref() {
                    Some(kv) => {
                        let (l, r) = split_kv_slice(specs, kv, split_boundary, stream)?;
                        (Some(l), Some(r))
                    }
                    None => (None, None),
                }
            };
            let (left_tokens, right_tokens, child_last_used) = {
                let child = self.nodes[cid].as_ref().unwrap();
                (
                    child.edge_tokens[..lcp].to_vec(),
                    child.edge_tokens[lcp..].to_vec(),
                    child.last_used,
                )
            };
            // Account for the old KV being replaced by left + right (same total bytes, possibly same tier).
            if let Some(old_kv) = self.nodes[cid].as_mut().unwrap().kv.take() {
                self.account_sub_buf(&old_kv.buf);
            }
            if let Some(ref lkv) = left_kv {
                self.account_add_buf(&lkv.buf);
            }
            if let Some(ref rkv) = right_kv {
                self.account_add_buf(&rkv.buf);
            }
            let mid_node = RadixNode {
                parent: Some(cur),
                children: vec![cid],
                edge_tokens: left_tokens,
                boundary: split_boundary,
                kv: left_kv,
                recurrent: None,
                last_used: child_last_used,
            };
            let mid_id = self.alloc_node_id(mid_node);
            // Re-parent `cid` under `mid_id`.
            {
                let child = self.nodes[cid].as_mut().unwrap();
                child.parent = Some(mid_id);
                child.edge_tokens = right_tokens;
                child.kv = right_kv;
            }
            // Replace `cid` with `mid_id` in `cur.children`.
            {
                let parent_children = &mut self.nodes[cur].as_mut().unwrap().children;
                if let Some(slot) = parent_children.iter_mut().find(|id| **id == cid) {
                    *slot = mid_id;
                }
            }
            pos = split_boundary;
            cur = mid_id;
            break;
        }

        let target_id = if pos == boundary {
            // Landed on an existing node `cur`: attach `rec` if missing.
            let already = self.nodes[cur].as_ref().unwrap().recurrent.is_some();
            if !already {
                self.account_add_buf(&rec.buf);
                self.nodes[cur].as_mut().unwrap().recurrent = Some(rec);
            } else if let CacheBuf::Pinned(pb) = rec.buf {
                self.recycle_recurrent_pinned(pb);
            }
            cur
        } else {
            // Create new leaf covering `[pos .. boundary]`.
            // KV edge capture is deferred (see `flush_pending_kv`): the slot keeps this KV
            // resident until the next request, so the copy can run after the response.
            let _ = (&specs, &capture_kv);
            self.account_add_buf(&rec.buf);
            let leaf = RadixNode {
                parent: Some(cur),
                children: Vec::new(),
                edge_tokens: target[pos..boundary].to_vec(),
                boundary,
                kv: None,
                recurrent: Some(rec),
                last_used: 0,
            };
            let leaf_id = self.alloc_node_id(leaf);
            self.nodes[cur].as_mut().unwrap().children.push(leaf_id);
            if boundary > pos && kv_slice_total_bytes(specs, pos, boundary) > 0 {
                self.pending_kv.push((slot_id, leaf_id));
            }
            leaf_id
        };

        let path = self.path_to(target_id);
        self.touch_path(&path);
        self.pin_slot(slot_id, target_id);
        self.evict_to_budget_with_pins(Some(target_id), chunk);
        Ok(())
    }

    fn over_budget(&self) -> bool {
        if self.ram_bytes > self.ram_budget_bytes || self.vram_bytes > self.vram_budget_bytes {
            return true;
        }
        if let Some(max_s) = self.max_snaps_override
            && self.snapshot_count() > max_s
        {
            return true;
        }
        false
    }

    fn collect_protected(&self, extra_target: Option<NodeId>) -> (Vec<NodeId>, Vec<NodeId>) {
        let mut pinned_tips: Vec<NodeId> = Vec::new();
        for tip in self.slot_pin_tip.iter().flatten().copied() {
            if self.nodes.get(tip).and_then(|n| n.as_ref()).is_some() && !pinned_tips.contains(&tip)
            {
                pinned_tips.push(tip);
            }
        }
        if let Some(tid) = extra_target
            && self.nodes.get(tid).and_then(|n| n.as_ref()).is_some()
            && !pinned_tips.contains(&tid)
        {
            pinned_tips.push(tid);
        }
        let mut protected: Vec<NodeId> = Vec::new();
        for &tip in &pinned_tips {
            for nid in self.path_to(tip) {
                if !protected.contains(&nid) {
                    protected.push(nid);
                }
            }
        }
        for &(_, nid) in &self.pending_kv {
            if self.nodes.get(nid).and_then(|n| n.as_ref()).is_some() {
                for aid in self.path_to(nid) {
                    if !protected.contains(&aid) {
                        protected.push(aid);
                    }
                }
            }
        }
        (protected, pinned_tips)
    }

    fn evict_to_budget_with_pins(&mut self, extra_target: Option<NodeId>, chunk: usize) {
        let (protected, pinned_tips) = self.collect_protected(extra_target);
        self.evict_to_budget(&protected, &pinned_tips, chunk);
    }

    fn evict_to_budget(&mut self, protected: &[NodeId], pinned_tips: &[NodeId], chunk: usize) {
        while self.over_budget() {
            // 1. Prefer evicting the least-recently-used unprotected leaf node.
            let mut victim: Option<(NodeId, u64)> = None;
            for (id, slot) in self.nodes.iter().enumerate().skip(1) {
                let Some(n) = slot else {
                    continue;
                };
                if !n.children.is_empty() || protected.contains(&id) {
                    continue;
                }
                if victim.is_none_or(|(_, lu)| n.last_used < lu) {
                    victim = Some((id, n.last_used));
                }
            }
            if let Some((vid, _)) = victim {
                self.remove_leaf_and_prune(vid, protected);
                self.evictions += 1;
                continue;
            }

            // 2. All remaining nodes are on protected paths: thin older internal recurrent
            //    snapshots (unaligned junctions first, then oldest internal snap), keeping every
            //    pinned tip snapshot and all KV slices intact so active branches stay restorable.
            let drop_id = protected
                .iter()
                .copied()
                .filter(|id| !pinned_tips.contains(id))
                .find(|&id| {
                    self.nodes[id]
                        .as_ref()
                        .is_some_and(|n| n.recurrent.is_some() && !n.boundary.is_multiple_of(chunk))
                })
                .or_else(|| {
                    protected
                        .iter()
                        .copied()
                        .filter(|id| !pinned_tips.contains(id))
                        .filter(|&id| {
                            self.nodes[id]
                                .as_ref()
                                .is_some_and(|n| n.recurrent.is_some())
                        })
                        .min_by_key(|&id| self.nodes[id].as_ref().map_or(u64::MAX, |n| n.last_used))
                });
            if let Some(id) = drop_id
                && let Some(rec) = self.nodes[id].as_mut().and_then(|n| n.recurrent.take())
            {
                self.account_sub_buf(&rec.buf);
                if let CacheBuf::Pinned(pb) = rec.buf {
                    self.recycle_recurrent_pinned(pb);
                }
                self.evictions += 1;
                continue;
            }

            // Cannot evict further without destroying an active slot's pinned state.
            break;
        }
    }

    fn remove_leaf_and_prune(&mut self, mut id: NodeId, protected: &[NodeId]) {
        while id != ROOT {
            let Some(node) = self.nodes[id].take() else {
                break;
            };
            let parent_id = node.parent.unwrap_or(ROOT);
            self.account_remove_node(node);
            self.pending_kv.retain(|&(_, nid)| nid != id);
            self.free_ids.push(id);

            let prune_parent = if let Some(parent) = self.nodes[parent_id].as_mut() {
                parent.children.retain(|&c| c != id);
                parent_id != ROOT
                    && parent.children.is_empty()
                    && parent.recurrent.is_none()
                    && !protected.contains(&parent_id)
            } else {
                false
            };
            if prune_parent {
                id = parent_id;
            } else {
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_rec(bytes: usize) -> RecurrentSnap {
        let buf = phonon_kernels::alloc_pinned_bytes(bytes).expect("pinned alloc");
        RecurrentSnap {
            buf: CacheBuf::Pinned(buf),
            ngram: vec![1, 2, 3],
        }
    }

    fn test_specs() -> Vec<KvLayerSpec> {
        // 10 QSA layers, NVFP4, 2 KV heads, 256 head_dim -> 6,080 B/tok.
        vec![
            KvLayerSpec {
                mode: KvMode::Nvfp4,
                num_kv_heads: 2,
                head_dim: 256,
            };
            10
        ]
    }

    #[test]
    fn kv_slice_byte_math_is_additive_across_splits() {
        let specs = test_specs();
        // Exact per-token math for 10 layers NVFP4 (5760 B/tok KV + 320 B/tok idx = 6080 B/tok).
        assert_eq!(kv_slice_total_bytes(&specs, 0, 100), 100 * 6080);
        // Non-multiple-of-4 split: [0..1001] + [1001..2050] == [0..2050].
        let a = kv_slice_total_bytes(&specs, 0, 1001);
        let b = kv_slice_total_bytes(&specs, 1001, 2050);
        let full = kv_slice_total_bytes(&specs, 0, 2050);
        assert_eq!(a + b, full);
    }

    #[test]
    fn interleaved_sessions_and_lru_eviction() {
        if !phonon_kernels::has_cuda() {
            return;
        }
        let specs = vec![KvLayerSpec {
            mode: KvMode::Nvfp4,
            num_kv_heads: 2,
            head_dim: 256,
        }];
        let mut cache = RadixPrefixCache::new(10 * MIB, 0, None);
        let sess_a: Vec<u32> = (1..=300).collect();
        let sess_b: Vec<u32> = (1001..=1300).collect();

        cache
            .insert_snapshot(
                0,
                &sess_a,
                200,
                dummy_rec(4096),
                &specs,
                100,
                None,
                |_, _, _, _| Ok(()),
            )
            .unwrap();
        cache
            .insert_snapshot(
                0,
                &sess_b,
                200,
                dummy_rec(4096),
                &specs,
                100,
                None,
                |_, _, _, _| Ok(()),
            )
            .unwrap();
        cache
            .flush_pending_kv(&specs, 100, None, |_, _, _, _| Ok(()))
            .unwrap();
        cache.unpin_slot(0);

        // Both A and B hit when interleaved.
        let mut a_follow = sess_a.clone();
        a_follow.push(999);
        let mut b_follow = sess_b.clone();
        b_follow.push(888);
        assert_eq!(
            cache
                .match_prefix(&a_follow, 100, PrefixCacheMode::Fast)
                .map(|(_, b)| b),
            Some(200)
        );
        assert_eq!(
            cache
                .match_prefix(&b_follow, 100, PrefixCacheMode::Fast)
                .map(|(_, b)| b),
            Some(200)
        );

        // Touch A so B becomes LRU, then tighten budget to fit only one session -> B evicted, A kept.
        let (aid, _) = cache
            .match_prefix(&a_follow, 100, PrefixCacheMode::Fast)
            .unwrap();
        let apath = cache.path_to(aid);
        cache.touch_path(&apath);

        let one_sess_bytes = kv_slice_total_bytes(&specs, 0, 200) + 4096;
        cache.set_budgets(one_sess_bytes + 1024, 0);
        assert!(cache.stats().evictions >= 1);
        assert_eq!(
            cache
                .match_prefix(&a_follow, 100, PrefixCacheMode::Fast)
                .map(|(_, b)| b),
            Some(200)
        );
        assert_eq!(
            cache.match_prefix(&b_follow, 100, PrefixCacheMode::Fast),
            None
        );
    }

    #[test]
    fn shared_prefix_mid_edge_split_preserves_both_branches() {
        if !phonon_kernels::has_cuda() {
            return;
        }
        let specs = vec![KvLayerSpec {
            mode: KvMode::Nvfp4,
            num_kv_heads: 2,
            head_dim: 256,
        }];
        let mut cache = RadixPrefixCache::new(10 * MIB, 0, None);
        // Shared prefix 0..100, then A diverges to 200, B diverges to 220.
        let mut a: Vec<u32> = (1..=100).collect();
        a.extend(1001..=1100);
        let mut b: Vec<u32> = (1..=100).collect();
        b.extend(2001..=2120);

        cache
            .insert_snapshot(
                0,
                &a,
                200,
                dummy_rec(1024),
                &specs,
                100,
                None,
                |_, _, _, _| Ok(()),
            )
            .unwrap();
        cache
            .insert_snapshot(
                0,
                &b,
                220,
                dummy_rec(1024),
                &specs,
                100,
                None,
                |_, _, _, _| Ok(()),
            )
            .unwrap();
        cache
            .flush_pending_kv(&specs, 100, None, |_, _, _, _| Ok(()))
            .unwrap();

        // Shared 100 tokens stored once: total KV bytes == 100 + 100 + 120 = 320 tokens, not 420!
        let expected_kv = kv_slice_total_bytes(&specs, 0, 100)
            + kv_slice_total_bytes(&specs, 100, 200)
            + kv_slice_total_bytes(&specs, 100, 220);
        assert_eq!(cache.stats().ram_bytes, expected_kv + 2048);

        let mut a2 = a.clone();
        a2.push(7);
        let mut b2 = b.clone();
        b2.push(8);
        assert_eq!(
            cache
                .match_prefix(&a2, 100, PrefixCacheMode::Fast)
                .map(|(_, b)| b),
            Some(200)
        );
        assert_eq!(
            cache
                .match_prefix(&b2, 100, PrefixCacheMode::Fast)
                .map(|(_, b)| b),
            Some(220)
        );
    }

    #[test]
    fn host_pinned_slot_nodes_survive_lru_eviction() {
        if !phonon_kernels::has_cuda() {
            return;
        }
        let specs = vec![KvLayerSpec {
            mode: KvMode::Nvfp4,
            num_kv_heads: 2,
            head_dim: 256,
        }];
        let mut cache = RadixPrefixCache::new(10 * MIB, 0, None);
        let sess_a: Vec<u32> = (1..=200).collect();
        let sess_b: Vec<u32> = (1001..=1200).collect();
        let sess_c: Vec<u32> = (2001..=2200).collect();

        // Slot 0 pins A, slot 1 pins B, slot 2 inserts C and finishes (unpinned).
        cache
            .insert_snapshot(
                0,
                &sess_a,
                200,
                dummy_rec(4096),
                &specs,
                100,
                None,
                |_, _, _, _| Ok(()),
            )
            .unwrap();
        cache
            .insert_snapshot(
                1,
                &sess_b,
                200,
                dummy_rec(4096),
                &specs,
                100,
                None,
                |_, _, _, _| Ok(()),
            )
            .unwrap();
        cache
            .insert_snapshot(
                2,
                &sess_c,
                200,
                dummy_rec(4096),
                &specs,
                100,
                None,
                |_, _, _, _| Ok(()),
            )
            .unwrap();
        cache
            .flush_pending_kv(&specs, 100, None, |_, _, _, _| Ok(()))
            .unwrap();
        // Make C most-recently-used, but unpin slot 2 while slots 0 and 1 remain pinned.
        cache.unpin_slot(2);

        // Tighten budget below 2 sessions: unpinned C must be evicted even though it is newer,
        // while pinned A and B survive.
        let one_sess = kv_slice_total_bytes(&specs, 0, 200) + 4096;
        cache.set_budgets(one_sess + 512, 0);

        let mut a_q = sess_a.clone();
        a_q.push(9);
        let mut b_q = sess_b.clone();
        b_q.push(9);
        let mut c_q = sess_c.clone();
        c_q.push(9);
        assert_eq!(
            cache
                .match_prefix(&a_q, 100, PrefixCacheMode::Fast)
                .map(|(_, b)| b),
            Some(200)
        );
        assert_eq!(
            cache
                .match_prefix(&b_q, 100, PrefixCacheMode::Fast)
                .map(|(_, b)| b),
            Some(200)
        );
        assert_eq!(cache.match_prefix(&c_q, 100, PrefixCacheMode::Fast), None);

        // Once slot 0 unpins A, tightening budget again evicts A (older than B).
        cache.unpin_slot(0);
        cache.set_budgets(one_sess + 512, 0);
        assert_eq!(cache.match_prefix(&a_q, 100, PrefixCacheMode::Fast), None);
        assert_eq!(
            cache
                .match_prefix(&b_q, 100, PrefixCacheMode::Fast)
                .map(|(_, b)| b),
            Some(200)
        );
    }

    #[test]
    fn host_pending_kv_per_slot_routes_capture_to_owner_slot() {
        if !phonon_kernels::has_cuda() {
            return;
        }
        let specs = vec![KvLayerSpec {
            mode: KvMode::Nvfp4,
            num_kv_heads: 2,
            head_dim: 256,
        }];
        let mut cache = RadixPrefixCache::new(10 * MIB, 0, None);
        let mut a: Vec<u32> = (1..=100).collect();
        a.extend(1001..=1100);
        let mut b: Vec<u32> = (1..=100).collect();
        b.extend(2001..=2120);

        // Slot 0 inserts A (deferred KV owned by slot 0).
        cache
            .insert_snapshot(
                0,
                &a,
                200,
                dummy_rec(1024),
                &specs,
                100,
                None,
                |_, _, _, _| Ok(()),
            )
            .unwrap();
        assert!(cache.has_pending_kv_for_slot(0));
        assert!(!cache.has_pending_kv_for_slot(1));

        // Slot 1 inserts B which splits A's deferred edge mid-edge: capture MUST read from slot 0!
        let mut captured_owners = Vec::new();
        cache
            .insert_snapshot(
                1,
                &b,
                220,
                dummy_rec(1024),
                &specs,
                100,
                None,
                |owner, s, e, _| {
                    captured_owners.push((owner, s, e));
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(captured_owners, vec![(0, 0, 200)]);
        assert!(!cache.has_pending_kv_for_slot(0));
        assert!(cache.has_pending_kv_for_slot(1));

        // Flushing slot 1's pending KV captures from slot 1 only.
        captured_owners.clear();
        cache
            .flush_pending_kv_for_slot(1, &specs, 100, None, |owner, s, e, _| {
                captured_owners.push((owner, s, e));
                Ok(())
            })
            .unwrap();
        assert_eq!(captured_owners, vec![(1, 100, 220)]);
        assert!(!cache.has_pending_kv());
    }
}
