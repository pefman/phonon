//! Prefix KV + GDN + PLE state cache for multi-turn prompt reuse.
//!
//! Two-tier design with zero extra VRAM overhead (never displaces VRAM-resident experts):
//! - **Tier 0 (in-place VRAM):** Each `SeqSlot` retains its live KV/GDN/PLE state and exact
//!   `cached_tokens` after a request completes. When the next request extends that exact prefix,
//!   zero bytes are copied (0.0 ms restore).
//! - **Tier 1 (bounded Host-RAM LRU):** Compact snapshots of `[0..len]` KV layers, GDN recurrent
//!   states, and PLE conv/n-gram state live in host RAM under a strict byte budget (default 2 GiB,
//!   configurable via `PHONON_PREFIX_CACHE_MIB`, `0` disables). If the slot's VRAM KV already
//!   covers `[0..len]`, only the ~63 MiB GDN + PLE state is restored (~2 ms); otherwise the full
//!   KV + GDN + PLE snapshot is restored (~10-25 ms at 64K vs ~30 s recompute).

use phonon_codecs::GROUP;

use crate::gdn::{GdnState, GdnStateGpu};
use crate::kv::{KvCache, KvCacheGpu};
use crate::loader::KvMode;
use crate::ple::{PleConvStateGpu, PleState};
use crate::{EngineError, EngineResult};

/// Default Host-RAM prefix cache budget in MiB (0 bytes of VRAM used).
pub const DEFAULT_PREFIX_CACHE_MIB: usize = 2048;

/// Minimum prefix length to snapshot into Host RAM.
pub const MIN_SNAPSHOT_TOKENS: usize = 4;

/// Runtime statistics for prefix cache behavior.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PrefixCacheStats {
    pub hits_inplace: u64,
    pub hits_partial_kv: u64,
    pub hits_host: u64,
    pub misses: u64,
    pub tokens_saved: u64,
    pub entries: usize,
    pub used_bytes: usize,
    pub max_bytes: usize,
    pub evictions: u64,
}

/// Host copy of one QSA layer's KV cache for positions `0..len`.
#[derive(Debug, Clone)]
pub enum KvLayerHost {
    Nvfp4 {
        k_codes: Vec<u8>,
        k_scales: Vec<u8>,
        v_codes: Vec<u8>,
        v_scales: Vec<u8>,
        idx_k_fp8: Vec<u8>,
        idx_k_raw_tail: Vec<u8>,
    },
    Bf16 {
        k_bf16: Vec<u8>,
        v_bf16: Vec<u8>,
        idx_k_fp8: Vec<u8>,
        idx_k_raw_tail: Vec<u8>,
    },
}

impl KvLayerHost {
    pub fn byte_len(&self) -> usize {
        match self {
            KvLayerHost::Nvfp4 {
                k_codes,
                k_scales,
                v_codes,
                v_scales,
                idx_k_fp8,
                idx_k_raw_tail,
            } => {
                k_codes.len()
                    + k_scales.len()
                    + v_codes.len()
                    + v_scales.len()
                    + idx_k_fp8.len()
                    + idx_k_raw_tail.len()
            }
            KvLayerHost::Bf16 {
                k_bf16,
                v_bf16,
                idx_k_fp8,
                idx_k_raw_tail,
            } => k_bf16.len() + v_bf16.len() + idx_k_fp8.len() + idx_k_raw_tail.len(),
        }
    }
}

/// Host copy of one GDN layer's recurrent state.
#[derive(Debug, Clone)]
pub struct GdnLayerHost {
    pub conv_state: Vec<u8>,
    pub ssm_state: Vec<u8>,
}

impl GdnLayerHost {
    pub fn byte_len(&self) -> usize {
        self.conv_state.len() + self.ssm_state.len()
    }
}

/// GPU-originated prefix snapshot stored in Host RAM.
#[derive(Debug, Clone)]
pub struct GpuPrefixSnapshot {
    pub kv_layers: Vec<Option<KvLayerHost>>,
    pub gdn_layers: Vec<Option<GdnLayerHost>>,
    pub ple_conv_state: Vec<u8>,
}

impl GpuPrefixSnapshot {
    pub fn byte_len(&self) -> usize {
        let kv: usize = self
            .kv_layers
            .iter()
            .flatten()
            .map(KvLayerHost::byte_len)
            .sum();
        let gdn: usize = self
            .gdn_layers
            .iter()
            .flatten()
            .map(GdnLayerHost::byte_len)
            .sum();
        kv + gdn + self.ple_conv_state.len()
    }
}

/// CPU fallback prefix snapshot (used when running without GPU workspaces).
#[derive(Debug, Clone)]
pub struct CpuPrefixSnapshot {
    pub kv_layers: Vec<Option<KvCache>>,
    pub gdn_layers: Vec<Option<GdnState>>,
    pub ple_conv_state: Vec<f32>,
}

impl CpuPrefixSnapshot {
    pub fn byte_len(&self) -> usize {
        let gdn: usize = self
            .gdn_layers
            .iter()
            .flatten()
            .map(|g| (g.conv_state.len() + g.ssm_state.len()) * 4)
            .sum();
        let kv: usize = self
            .kv_layers
            .iter()
            .flatten()
            .map(|k| {
                let per_tok = match k.mode {
                    KvMode::Nvfp4 => 2 * k.num_kv_heads * (k.head_dim / 2 + k.head_dim / GROUP),
                    KvMode::Bf16 => 2 * k.num_kv_heads * k.head_dim * 4,
                };
                k.seq_len * per_tok
            })
            .sum();
        kv + gdn + self.ple_conv_state.len() * 4
    }
}

/// One self-contained cached prefix entry.
#[derive(Debug, Clone)]
pub struct PrefixEntry {
    pub tokens: Vec<u32>,
    pub kv_mode: KvMode,
    pub ple_ngram_context: Vec<u32>,
    pub gpu: Option<GpuPrefixSnapshot>,
    pub cpu: Option<CpuPrefixSnapshot>,
    pub total_bytes: usize,
    pub last_used: u64,
}

impl PrefixEntry {
    pub fn new(
        tokens: Vec<u32>,
        kv_mode: KvMode,
        ple_ngram_context: Vec<u32>,
        gpu: Option<GpuPrefixSnapshot>,
        cpu: Option<CpuPrefixSnapshot>,
    ) -> Self {
        let meta = tokens.len() * 4 + ple_ngram_context.len() * 4;
        let gpu_b = gpu.as_ref().map_or(0, GpuPrefixSnapshot::byte_len);
        let cpu_b = cpu.as_ref().map_or(0, CpuPrefixSnapshot::byte_len);
        Self {
            tokens,
            kv_mode,
            ple_ngram_context,
            gpu,
            cpu,
            total_bytes: meta + gpu_b + cpu_b,
            last_used: 0,
        }
    }
}

/// Bounded-memory LRU store of prefix snapshots in Host RAM.
pub struct PrefixCache {
    enabled: bool,
    max_bytes: usize,
    used_bytes: usize,
    clock: u64,
    entries: Vec<PrefixEntry>,
    pub stats: PrefixCacheStats,
}

impl PrefixCache {
    pub fn new(max_mib: usize) -> Self {
        let max_bytes = max_mib.saturating_mul(1024 * 1024);
        let enabled = max_bytes > 0;
        Self {
            enabled,
            max_bytes,
            used_bytes: 0,
            clock: 0,
            entries: Vec::new(),
            stats: PrefixCacheStats {
                max_bytes,
                ..Default::default()
            },
        }
    }

    pub fn enabled(&self) -> bool {
        self.enabled
    }

    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.used_bytes = 0;
        self.stats.entries = 0;
        self.stats.used_bytes = 0;
    }

    pub fn contains_exact(&self, tokens: &[u32]) -> bool {
        self.entries.iter().any(|e| e.tokens.as_slice() == tokens)
    }

    pub fn stats(&self) -> PrefixCacheStats {
        let mut s = self.stats.clone();
        s.entries = self.entries.len();
        s.used_bytes = self.used_bytes;
        s.max_bytes = self.max_bytes;
        s
    }

    /// Insert a snapshot, evicting LRU entries as needed to stay within `max_bytes`.
    /// Returns `true` if inserted, `false` if disabled or single entry exceeds `max_bytes`.
    pub fn insert(&mut self, mut entry: PrefixEntry) -> bool {
        if !self.enabled || self.max_bytes == 0 || entry.tokens.is_empty() {
            return false;
        }
        if entry.total_bytes > self.max_bytes {
            return false;
        }
        // Replace existing entry with identical token sequence if present.
        if let Some(pos) = self.entries.iter().position(|e| e.tokens == entry.tokens) {
            let old = self.entries.swap_remove(pos);
            self.used_bytes = self.used_bytes.saturating_sub(old.total_bytes);
        }
        // Evict least-recently-used entries until the new entry fits.
        while self.used_bytes + entry.total_bytes > self.max_bytes && !self.entries.is_empty() {
            let lru_idx = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.last_used)
                .map(|(i, _)| i)
                .unwrap();
            let evicted = self.entries.swap_remove(lru_idx);
            self.used_bytes = self.used_bytes.saturating_sub(evicted.total_bytes);
            self.stats.evictions += 1;
        }
        self.clock = self.clock.wrapping_add(1);
        entry.last_used = self.clock;
        self.used_bytes += entry.total_bytes;
        self.entries.push(entry);
        self.stats.entries = self.entries.len();
        self.stats.used_bytes = self.used_bytes;
        true
    }

    /// Find the longest cached entry whose token sequence is a strict prefix of `prompt_ids`
    /// (leaving at least 1 token uncached so logits are produced for the final prompt token).
    pub fn find_longest_prefix(&mut self, prompt_ids: &[u32]) -> Option<&PrefixEntry> {
        if !self.enabled || prompt_ids.len() <= 1 {
            return None;
        }
        let max_len = prompt_ids.len() - 1;
        let best_idx = self
            .entries
            .iter()
            .enumerate()
            .filter(|(_, e)| !e.tokens.is_empty() && e.tokens.len() <= max_len)
            .filter(|(_, e)| prompt_ids.starts_with(&e.tokens))
            .max_by_key(|(_, e)| e.tokens.len())
            .map(|(i, _)| i)?;

        self.clock = self.clock.wrapping_add(1);
        self.entries[best_idx].last_used = self.clock;
        Some(&self.entries[best_idx])
    }
}

/// Compute the longest common prefix length of two token slices.
pub fn longest_common_prefix(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

/// Capture GPU KV + GDN + PLE state for positions `0..seq_len` into Host RAM.
pub fn capture_gpu_snapshot(
    kv_caches_gpu: &[Option<KvCacheGpu>],
    gdn_states_gpu: &[Option<GdnStateGpu>],
    ple_state_gpu: &PleConvStateGpu,
    seq_len: usize,
    stream: &phonon_kernels::CudaStream,
) -> EngineResult<GpuPrefixSnapshot> {
    let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());

    let mut kv_layers = Vec::with_capacity(kv_caches_gpu.len());
    for kv_opt in kv_caches_gpu {
        let Some(kv) = kv_opt else {
            kv_layers.push(None);
            continue;
        };
        let slots = seq_len * kv.num_kv_heads;
        let idx_fp8_bytes = (seq_len / 4) * 128;
        let mut idx_k_fp8 = vec![0u8; idx_fp8_bytes];
        let mut idx_k_raw_tail = vec![0u8; kv.idx_k_raw_tail.len_bytes()];
        if idx_fp8_bytes > 0 {
            phonon_kernels::copy_d2h_async(&kv.idx_k_fp8, 0, &mut idx_k_fp8, stream)
                .map_err(map_err)?;
        }
        phonon_kernels::copy_d2h_async(&kv.idx_k_raw_tail, 0, &mut idx_k_raw_tail, stream)
            .map_err(map_err)?;
        let host = match kv.mode {
            KvMode::Nvfp4 => {
                let c_bytes = slots * (kv.head_dim / 2);
                let s_bytes = slots * (kv.head_dim / GROUP);
                let mut k_codes = vec![0u8; c_bytes];
                let mut k_scales = vec![0u8; s_bytes];
                let mut v_codes = vec![0u8; c_bytes];
                let mut v_scales = vec![0u8; s_bytes];
                phonon_kernels::copy_d2h_async(
                    kv.k_codes.as_ref().unwrap(),
                    0,
                    &mut k_codes,
                    stream,
                )
                .map_err(map_err)?;
                phonon_kernels::copy_d2h_async(
                    kv.k_scales.as_ref().unwrap(),
                    0,
                    &mut k_scales,
                    stream,
                )
                .map_err(map_err)?;
                phonon_kernels::copy_d2h_async(
                    kv.v_codes.as_ref().unwrap(),
                    0,
                    &mut v_codes,
                    stream,
                )
                .map_err(map_err)?;
                phonon_kernels::copy_d2h_async(
                    kv.v_scales.as_ref().unwrap(),
                    0,
                    &mut v_scales,
                    stream,
                )
                .map_err(map_err)?;
                KvLayerHost::Nvfp4 {
                    k_codes,
                    k_scales,
                    v_codes,
                    v_scales,
                    idx_k_fp8,
                    idx_k_raw_tail,
                }
            }
            KvMode::Bf16 => {
                let b_bytes = slots * kv.head_dim * 2;
                let mut k_bf16 = vec![0u8; b_bytes];
                let mut v_bf16 = vec![0u8; b_bytes];
                phonon_kernels::copy_d2h_async(kv.k_bf16.as_ref().unwrap(), 0, &mut k_bf16, stream)
                    .map_err(map_err)?;
                phonon_kernels::copy_d2h_async(kv.v_bf16.as_ref().unwrap(), 0, &mut v_bf16, stream)
                    .map_err(map_err)?;
                KvLayerHost::Bf16 {
                    k_bf16,
                    v_bf16,
                    idx_k_fp8,
                    idx_k_raw_tail,
                }
            }
        };
        kv_layers.push(Some(host));
    }

    let mut gdn_layers = Vec::with_capacity(gdn_states_gpu.len());
    for gdn_opt in gdn_states_gpu {
        let Some(gdn) = gdn_opt else {
            gdn_layers.push(None);
            continue;
        };
        let mut conv_state = vec![0u8; gdn.conv_state.len_bytes()];
        let mut ssm_state = vec![0u8; gdn.ssm_state.len_bytes()];
        phonon_kernels::copy_d2h_async(&gdn.conv_state, 0, &mut conv_state, stream)
            .map_err(map_err)?;
        phonon_kernels::copy_d2h_async(&gdn.ssm_state, 0, &mut ssm_state, stream)
            .map_err(map_err)?;
        gdn_layers.push(Some(GdnLayerHost {
            conv_state,
            ssm_state,
        }));
    }

    let mut ple_conv_state = vec![0u8; ple_state_gpu.conv_state.len_bytes()];
    phonon_kernels::copy_d2h_async(&ple_state_gpu.conv_state, 0, &mut ple_conv_state, stream)
        .map_err(map_err)?;

    phonon_kernels::stream_sync(stream).map_err(map_err)?;

    Ok(GpuPrefixSnapshot {
        kv_layers,
        gdn_layers,
        ple_conv_state,
    })
}

/// Restore GPU KV + GDN + PLE state from a Host-RAM snapshot.
/// When `skip_kv` is true, the caller guarantees `kv_caches_gpu` already holds valid KV for
/// `0..seq_len` in VRAM, so only `seq_len` metadata + GDN + PLE are restored.
pub fn restore_gpu_snapshot(
    snap: &GpuPrefixSnapshot,
    seq_len: usize,
    skip_kv: bool,
    kv_caches_gpu: &mut [Option<KvCacheGpu>],
    gdn_states_gpu: &mut [Option<GdnStateGpu>],
    ple_state_gpu: &mut PleConvStateGpu,
    stream: &phonon_kernels::CudaStream,
) -> EngineResult<()> {
    let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());

    for (kv_opt, snap_opt) in kv_caches_gpu.iter_mut().zip(snap.kv_layers.iter()) {
        let Some(kv) = kv_opt else {
            continue;
        };
        if !skip_kv {
            let Some(host) = snap_opt else {
                return Err(EngineError::Invalid(
                    "prefix snapshot missing KV layer".into(),
                ));
            };
            match (kv.mode, host) {
                (
                    KvMode::Nvfp4,
                    KvLayerHost::Nvfp4 {
                        k_codes,
                        k_scales,
                        v_codes,
                        v_scales,
                        idx_k_fp8,
                        idx_k_raw_tail,
                    },
                ) => {
                    if !idx_k_fp8.is_empty() {
                        phonon_kernels::copy_h2d_async(&mut kv.idx_k_fp8, 0, idx_k_fp8, stream)
                            .map_err(map_err)?;
                    }
                    phonon_kernels::copy_h2d_async(
                        &mut kv.idx_k_raw_tail,
                        0,
                        idx_k_raw_tail,
                        stream,
                    )
                    .map_err(map_err)?;
                    phonon_kernels::copy_h2d_async(
                        kv.k_codes.as_mut().unwrap(),
                        0,
                        k_codes,
                        stream,
                    )
                    .map_err(map_err)?;
                    phonon_kernels::copy_h2d_async(
                        kv.k_scales.as_mut().unwrap(),
                        0,
                        k_scales,
                        stream,
                    )
                    .map_err(map_err)?;
                    phonon_kernels::copy_h2d_async(
                        kv.v_codes.as_mut().unwrap(),
                        0,
                        v_codes,
                        stream,
                    )
                    .map_err(map_err)?;
                    phonon_kernels::copy_h2d_async(
                        kv.v_scales.as_mut().unwrap(),
                        0,
                        v_scales,
                        stream,
                    )
                    .map_err(map_err)?;
                }
                (
                    KvMode::Bf16,
                    KvLayerHost::Bf16 {
                        k_bf16,
                        v_bf16,
                        idx_k_fp8,
                        idx_k_raw_tail,
                    },
                ) => {
                    if !idx_k_fp8.is_empty() {
                        phonon_kernels::copy_h2d_async(&mut kv.idx_k_fp8, 0, idx_k_fp8, stream)
                            .map_err(map_err)?;
                    }
                    phonon_kernels::copy_h2d_async(
                        &mut kv.idx_k_raw_tail,
                        0,
                        idx_k_raw_tail,
                        stream,
                    )
                    .map_err(map_err)?;
                    phonon_kernels::copy_h2d_async(kv.k_bf16.as_mut().unwrap(), 0, k_bf16, stream)
                        .map_err(map_err)?;
                    phonon_kernels::copy_h2d_async(kv.v_bf16.as_mut().unwrap(), 0, v_bf16, stream)
                        .map_err(map_err)?;
                }
                _ => {
                    return Err(EngineError::Invalid(
                        "prefix snapshot KV mode mismatch".into(),
                    ));
                }
            }
        }
        kv.seq_len = seq_len;
    }

    for (gdn_opt, snap_opt) in gdn_states_gpu.iter_mut().zip(snap.gdn_layers.iter()) {
        let Some(gdn) = gdn_opt else {
            continue;
        };
        let Some(host) = snap_opt else {
            return Err(EngineError::Invalid(
                "prefix snapshot missing GDN layer".into(),
            ));
        };
        phonon_kernels::copy_h2d_async(&mut gdn.conv_state, 0, &host.conv_state, stream)
            .map_err(map_err)?;
        phonon_kernels::copy_h2d_async(&mut gdn.ssm_state, 0, &host.ssm_state, stream)
            .map_err(map_err)?;
    }

    phonon_kernels::copy_h2d_async(
        &mut ple_state_gpu.conv_state,
        0,
        &snap.ple_conv_state,
        stream,
    )
    .map_err(map_err)?;

    phonon_kernels::stream_sync(stream).map_err(map_err)?;
    Ok(())
}

/// Capture CPU fallback state into a snapshot.
pub fn capture_cpu_snapshot(
    kv_caches: &[Option<KvCache>],
    gdn_states: &[Option<GdnState>],
    ple_state: &PleState,
) -> CpuPrefixSnapshot {
    CpuPrefixSnapshot {
        kv_layers: kv_caches.to_vec(),
        gdn_layers: gdn_states.to_vec(),
        ple_conv_state: ple_state.conv_state.clone(),
    }
}

/// Restore CPU fallback state from a snapshot.
pub fn restore_cpu_snapshot(
    snap: &CpuPrefixSnapshot,
    kv_caches: &mut [Option<KvCache>],
    gdn_states: &mut [Option<GdnState>],
    ple_state: &mut PleState,
) {
    for (dst, src) in kv_caches.iter_mut().zip(snap.kv_layers.iter()) {
        *dst = src.clone();
    }
    for (dst, src) in gdn_states.iter_mut().zip(snap.gdn_layers.iter()) {
        *dst = src.clone();
    }
    ple_state.conv_state.copy_from_slice(&snap.ple_conv_state);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_entry(tokens: Vec<u32>, payload_bytes: usize) -> PrefixEntry {
        let gpu = GpuPrefixSnapshot {
            kv_layers: vec![],
            gdn_layers: vec![],
            ple_conv_state: vec![0u8; payload_bytes],
        };
        PrefixEntry::new(tokens, KvMode::Nvfp4, vec![0, 0], Some(gpu), None)
    }

    #[test]
    fn longest_common_prefix_basic() {
        assert_eq!(longest_common_prefix(&[], &[1, 2]), 0);
        assert_eq!(longest_common_prefix(&[1, 2, 3], &[1, 2, 4]), 2);
        assert_eq!(longest_common_prefix(&[1, 2], &[1, 2, 3, 4]), 2);
        assert_eq!(longest_common_prefix(&[5, 6], &[1, 2]), 0);
    }

    #[test]
    fn prefix_cache_matches_longest_strict_prefix() {
        let mut cache = PrefixCache::new(16);
        assert!(cache.insert(dummy_entry(vec![1, 2, 3, 4], 1024)));
        assert!(cache.insert(dummy_entry(vec![1, 2, 3, 4, 5, 6], 1024)));

        // Must leave at least 1 token uncached: exact match of [1..=6] falls back to [1..=4].
        let hit = cache.find_longest_prefix(&[1, 2, 3, 4, 5, 6]).unwrap();
        assert_eq!(hit.tokens, vec![1, 2, 3, 4]);

        // Extending [1..=6] hits the 6-token entry.
        let hit2 = cache.find_longest_prefix(&[1, 2, 3, 4, 5, 6, 7]).unwrap();
        assert_eq!(hit2.tokens, vec![1, 2, 3, 4, 5, 6]);

        // Non-matching prompt misses.
        assert!(cache.find_longest_prefix(&[9, 9, 9, 9, 9]).is_none());
    }

    #[test]
    fn prefix_cache_lru_eviction_respects_budget() {
        // 1 MiB budget, each entry ~512 KiB -> fits at most 1 or 2 entries.
        let mut cache = PrefixCache::new(1);
        let half = 450 * 1024;
        assert!(cache.insert(dummy_entry(vec![1, 1, 1, 1], half)));
        assert!(cache.insert(dummy_entry(vec![2, 2, 2, 2], half)));
        assert_eq!(cache.stats().entries, 2);
        assert_eq!(cache.stats().evictions, 0);

        // Touch entry [1,1,1,1] so [2,2,2,2] becomes LRU.
        assert!(cache.find_longest_prefix(&[1, 1, 1, 1, 99]).is_some());

        // Inserting a third entry must evict [2,2,2,2] and keep [1,1,1,1].
        assert!(cache.insert(dummy_entry(vec![3, 3, 3, 3], half)));
        assert_eq!(cache.stats().evictions, 1);
        assert!(cache.contains_exact(&[1, 1, 1, 1]));
        assert!(!cache.contains_exact(&[2, 2, 2, 2]));
        assert!(cache.contains_exact(&[3, 3, 3, 3]));
        assert!(cache.stats().used_bytes <= cache.stats().max_bytes);
    }

    #[test]
    fn prefix_cache_disabled_when_zero_budget() {
        let mut cache = PrefixCache::new(0);
        assert!(!cache.enabled());
        assert!(!cache.insert(dummy_entry(vec![1, 2, 3, 4], 128)));
        assert!(cache.find_longest_prefix(&[1, 2, 3, 4, 5]).is_none());
    }

    #[test]
    fn prefix_cache_rejects_oversized_single_entry() {
        let mut cache = PrefixCache::new(1);
        assert!(!cache.insert(dummy_entry(vec![1, 2, 3, 4], 2 * 1024 * 1024)));
        assert_eq!(cache.stats().entries, 0);
        assert_eq!(cache.stats().used_bytes, 0);
    }
}
