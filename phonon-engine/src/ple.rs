//! Position-Learning Enhancement (PLE) + 128-shard FP8 N-gram lookup (layer 1 only).
//!
//! # Pinned Semantics (`nvidia/ple_layer.py`, `common/ops/ple.py`, `cpu/model_state.py`)
//! - `ngram_size = 3`, `heads_per_ngram = 8` -> `num_heads = (3 - 1) * 8 = 16`.
//! - Initial `ngram_context` (length 2) is filled with `eos_token_id = 248044`.
//! - Hash per token `t` and head `h in 0..16` (`order = h / 8 + 2` in {2, 3}):
//!   - Walk predecessors `shift = 1..=2`, clamping all older tokens to `eos_token_id`
//!     once an EOS boundary is crossed.
//!   - `mixed = (tok[t] * mult[0]) ^ xor_{shift < order}(pred[shift] * mult[shift])` (wrapping i64).
//!   - `id[h] = offset[h] + mixed.rem_euclid(vocab_size[h])`.
//! - Shard lookup: `shard = id / shard_rows`, `row = id % shard_rows`, decode 128 FP8 E4M3
//!   bytes * `embedding_weight_scale` -> `[T, 2048]` (hook `ple_ple_embedding`).
//! - `key_proj [8192, 2048]` + `value_proj [2048, 2048]` -> `kv [T, 10240]` (hook `ple_kv_proj`).
//! - `ple_gate`: per stream `s in 0..4`, `GemmaRMSNorm` on key & query, `d = dot / sqrt(H)`,
//!   `g = sigmoid(sign(d) * sqrt(max(|d|, 1e-6)))`, `gated = g * value`, `conv_in = GemmaRMSNorm(gated)`.
//! - Dilated causal depthwise `conv1d` (`kernel = 4`, `dilation = 3`, `state_len = 9`) + `SiLU`,
//!   added to `gated + hidden_states` -> `[T, 8192]` (hook `ple_ple`).

use phonon_codecs::{e4m3_to_f32, iq4_nl_dequant_row, iq4_nl_row_bytes};

use crate::dense::{gemma_rmsnorm_cpu, sigmoid, silu};

/// Persistent PLE state for one sequence.
#[derive(Debug, Clone)]
pub struct PleState {
    pub hc_hidden_size: usize,
    pub conv_kernel: usize,
    pub dilation: usize,
    pub conv_state_len: usize,
    pub eos_token_id: u32,
    pub ngram_context_len: usize,
    /// Last `ngram_context_len` tokens (oldest..newest), initialized to `eos_token_id`.
    pub ngram_context: Vec<u32>,
    /// Causal conv history: `[hc_hidden_size, conv_state_len]` (oldest..newest).
    pub conv_state: Vec<f32>,
}

impl PleState {
    pub fn new(
        hc_hidden_size: usize,
        conv_kernel: usize,
        ngram_size: usize,
        eos_token_id: u32,
    ) -> Self {
        let dilation = ngram_size;
        let conv_state_len = (conv_kernel - 1) * dilation;
        let ngram_context_len = ngram_size - 1;
        Self {
            hc_hidden_size,
            conv_kernel,
            dilation,
            conv_state_len,
            eos_token_id,
            ngram_context_len,
            ngram_context: vec![eos_token_id; ngram_context_len],
            conv_state: vec![0.0f32; hc_hidden_size * conv_state_len],
        }
    }

    pub fn reset(&mut self) {
        self.ngram_context.fill(self.eos_token_id);
        self.conv_state.fill(0.0);
    }

    /// Update `ngram_context` after processing a chunk of `input_ids`.
    pub fn advance_ngram_context(&mut self, input_ids: &[u32]) {
        let clen = self.ngram_context_len;
        if clen == 0 || input_ids.is_empty() {
            return;
        }
        if input_ids.len() >= clen {
            self.ngram_context
                .copy_from_slice(&input_ids[input_ids.len() - clen..]);
        } else {
            let keep = clen - input_ids.len();
            self.ngram_context.copy_within(input_ids.len().., 0);
            self.ngram_context[keep..].copy_from_slice(input_ids);
        }
    }
}

/// Compute global n-gram table row IDs `[T * num_heads]` for one sequence chunk.
#[allow(clippy::too_many_arguments)]
pub fn compute_ngram_ids(
    input_ids: &[u32],
    context: &[u32],
    eos_token_id: u32,
    heads_per_ngram: usize,
    multipliers: &[i64],
    vocab_sizes: &[i64],
    offsets: &[i64],
) -> Vec<u64> {
    let ctx_len = context.len();
    let num_heads = ctx_len * heads_per_ngram;
    assert_eq!(vocab_sizes.len(), num_heads);
    assert_eq!(offsets.len(), num_heads);
    assert!(multipliers.len() > ctx_len);

    let mut out = vec![0u64; input_ids.len() * num_heads];
    let eos_i64 = eos_token_id as i64;

    for (t, &tok) in input_ids.iter().enumerate() {
        let base_term = (tok as i64).wrapping_mul(multipliers[0]);
        let mut mixed = vec![base_term; num_heads];
        let mut crossed = false;

        for shift in 1..=ctx_len {
            let raw_cand = if t >= shift {
                input_ids[t - shift] as i64
            } else {
                context[ctx_len - shift + t] as i64
            };
            let cand = if crossed { eos_i64 } else { raw_cand };
            if cand == eos_i64 {
                crossed = true;
            }
            let term = cand.wrapping_mul(multipliers[shift]);
            for h in 0..num_heads {
                let order = h / heads_per_ngram + 2;
                if order > shift {
                    mixed[h] ^= term;
                }
            }
        }

        for h in 0..num_heads {
            let rem = mixed[h].rem_euclid(vocab_sizes[h]);
            out[t * num_heads + h] = (rem + offsets[h]) as u64;
        }
    }
    out
}

/// Look up FP8 E4M3 n-gram embeddings across sharded tables and dequantize by `weight_scale`.
/// Returns `[T * num_heads * head_dim]`.
pub fn lookup_ngram_embeddings<'a>(
    ids: &[u64],
    num_heads: usize,
    shard_rows: usize,
    head_dim: usize,
    weight_scale: f32,
    read_shard: impl Fn(usize) -> &'a [u8],
) -> Vec<f32> {
    assert_eq!(ids.len() % num_heads, 0);
    let mut out = vec![0.0f32; ids.len() * head_dim];
    for (idx, &gid) in ids.iter().enumerate() {
        let shard_idx = (gid as usize) / shard_rows;
        let row_in_shard = (gid as usize) % shard_rows;
        let shard = read_shard(shard_idx);
        let src = &shard[row_in_shard * head_dim..(row_in_shard + 1) * head_dim];
        let dst = &mut out[idx * head_dim..(idx + 1) * head_dim];
        for i in 0..head_dim {
            dst[i] = e4m3_to_f32(src[i]) * weight_scale;
        }
    }
    out
}

/// Look up IQ4_NL n-gram embeddings across sharded tables and dequantize by weight_scale.
pub fn lookup_ngram_embeddings_iq4_nl<'a>(
    ids: &[u64],
    num_heads: usize,
    shard_rows: usize,
    head_dim: usize,
    weight_scale: f32,
    read_shard: impl Fn(usize) -> &'a [u8],
) -> Vec<f32> {
    assert_eq!(ids.len() % num_heads, 0);
    let row_bytes = iq4_nl_row_bytes(head_dim);
    let mut out = vec![0.0f32; ids.len() * head_dim];
    for (idx, &gid) in ids.iter().enumerate() {
        let shard_idx = (gid as usize) / shard_rows;
        let row_in_shard = (gid as usize) % shard_rows;
        let shard = read_shard(shard_idx);
        let src = &shard[row_in_shard * row_bytes..(row_in_shard + 1) * row_bytes];
        let dst = &mut out[idx * head_dim..(idx + 1) * head_dim];
        iq4_nl_dequant_row(src, dst, weight_scale);
    }
    out
}

/// PLE gate (`common/ops/ple.py::_ple_gate_kernel`).
/// Returns `(gated_output [T, HC*H], conv_input [T, HC*H])`.
#[allow(clippy::too_many_arguments)]
pub fn ple_gate_cpu(
    key: &[f32],
    value: &[f32],
    hidden: &[f32],
    norm_key_w: &[f32],
    norm_query_w: &[f32],
    norm_conv_w: &[f32],
    t: usize,
    hc_count: usize,
    hidden_size: usize,
    eps: f32,
) -> (Vec<f32>, Vec<f32>) {
    let hdim = hc_count * hidden_size;
    assert_eq!(key.len(), t * hdim);
    assert_eq!(value.len(), t * hidden_size);
    assert_eq!(hidden.len(), t * hdim);

    let inv_sqrt_h = 1.0 / (hidden_size as f32).sqrt();
    let mut gated = vec![0.0f32; t * hdim];
    let mut conv_in = vec![0.0f32; t * hdim];

    for tok in 0..t {
        let v_tok = &value[tok * hidden_size..(tok + 1) * hidden_size];
        for s in 0..hc_count {
            let offs = s * hidden_size;
            let base = tok * hdim + offs;
            let k_n = gemma_rmsnorm_cpu(
                &key[base..base + hidden_size],
                &norm_key_w[offs..offs + hidden_size],
                1,
                hidden_size,
                eps,
            );
            let q_n = gemma_rmsnorm_cpu(
                &hidden[base..base + hidden_size],
                &norm_query_w[offs..offs + hidden_size],
                1,
                hidden_size,
                eps,
            );

            let mut dot = 0.0f32;
            for i in 0..hidden_size {
                dot += k_n[i] * q_n[i];
            }
            let d = dot * inv_sqrt_h;
            let sign = if d > 0.0 {
                1.0f32
            } else if d < 0.0 {
                -1.0f32
            } else {
                0.0f32
            };
            let g = sigmoid(sign * d.abs().max(1e-6).sqrt());

            let g_slice = &mut gated[base..base + hidden_size];
            for i in 0..hidden_size {
                g_slice[i] = g * v_tok[i];
            }

            let c_n = gemma_rmsnorm_cpu(
                g_slice,
                &norm_conv_w[offs..offs + hidden_size],
                1,
                hidden_size,
                eps,
            );
            conv_in[base..base + hidden_size].copy_from_slice(&c_n);
        }
    }

    (gated, conv_in)
}

/// Run `t` tokens through the PLE dilated causal depthwise conv1d (`kernel = 4`, `dilation = 3`)
/// and return `gated + silu(conv(conv_input)) + outer_residual` (`[T, HC*H]`).
pub fn ple_dilated_conv_seq(
    state: &mut PleState,
    conv_input: &[f32],
    conv_weight: &[f32],
    gated: &[f32],
    outer_residual: &[f32],
    t: usize,
) -> Vec<f32> {
    let ch = state.hc_hidden_size;
    let klen = state.conv_kernel;
    let dil = state.dilation;
    let slen = state.conv_state_len;
    assert_eq!(conv_input.len(), t * ch);
    assert_eq!(conv_weight.len(), ch * klen);
    assert_eq!(gated.len(), t * ch);
    assert_eq!(outer_residual.len(), t * ch);

    let mut out = vec![0.0f32; t * ch];
    for tok in 0..t {
        let base = tok * ch;
        for c in 0..ch {
            let w_row = &conv_weight[c * klen..(c + 1) * klen];
            let s_row = &mut state.conv_state[c * slen..(c + 1) * slen];
            let x_cur = conv_input[base + c];

            // History slots tapped at offsets 0, dil, 2*dil, ..., plus current token for klen-1.
            let mut acc = 0.0f32;
            for k in 0..(klen - 1) {
                acc += s_row[k * dil] * w_row[k];
            }
            acc += x_cur * w_row[klen - 1];

            out[base + c] = outer_residual[base + c] + gated[base + c] + silu(acc);

            // Shift conv_state left by 1 and push x_cur at the newest end.
            if slen > 0 {
                s_row.copy_within(1.., 0);
                s_row[slen - 1] = x_cur;
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Tiered N-gram store (v0.4.0): RAM mmap or SSD pread + bounded LRU row cache
// ---------------------------------------------------------------------------

use std::collections::HashMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::os::unix::io::AsRawFd;
use std::sync::Mutex;

use crate::loader::EngineWeights;
use crate::tiering::{MIB, NgramMode};
use crate::{EngineError, EngineResult};

struct LruSlot {
    key: u64,
    prev: usize,
    next: usize,
    data_off: usize,
}

const NONE_IDX: usize = usize::MAX;

/// Bounded O(1) LRU cache storing fixed-width FP8 n-gram rows in one contiguous byte slab.
struct NgramRowLru {
    head_dim: usize,
    max_rows: usize,
    map: HashMap<u64, usize>,
    slots: Vec<LruSlot>,
    data: Vec<u8>,
    head: usize, // MRU
    tail: usize, // LRU
    hits: u64,
    misses: u64,
}

impl NgramRowLru {
    fn new(head_dim: usize, max_bytes: usize) -> Self {
        let max_rows = (max_bytes / head_dim.max(1)).max(16);
        Self {
            head_dim,
            max_rows,
            map: HashMap::with_capacity(max_rows.min(65536)),
            slots: Vec::with_capacity(max_rows.min(65536)),
            data: Vec::with_capacity(max_rows.min(65536) * head_dim),
            head: NONE_IDX,
            tail: NONE_IDX,
            hits: 0,
            misses: 0,
        }
    }

    fn detach(&mut self, idx: usize) {
        let prev = self.slots[idx].prev;
        let next = self.slots[idx].next;
        if prev != NONE_IDX {
            self.slots[prev].next = next;
        } else {
            self.head = next;
        }
        if next != NONE_IDX {
            self.slots[next].prev = prev;
        } else {
            self.tail = prev;
        }
        self.slots[idx].prev = NONE_IDX;
        self.slots[idx].next = NONE_IDX;
    }

    fn push_front(&mut self, idx: usize) {
        self.slots[idx].prev = NONE_IDX;
        self.slots[idx].next = self.head;
        if self.head != NONE_IDX {
            self.slots[self.head].prev = idx;
        } else {
            self.tail = idx;
        }
        self.head = idx;
    }

    fn get_copy(&mut self, key: u64, dst: &mut [u8]) -> bool {
        if let Some(&idx) = self.map.get(&key) {
            self.hits += 1;
            if idx != self.head {
                self.detach(idx);
                self.push_front(idx);
            }
            let off = self.slots[idx].data_off;
            dst.copy_from_slice(&self.data[off..off + self.head_dim]);
            true
        } else {
            self.misses += 1;
            false
        }
    }

    fn insert(&mut self, key: u64, row: &[u8]) {
        debug_assert_eq!(row.len(), self.head_dim);
        if let Some(&idx) = self.map.get(&key) {
            let off = self.slots[idx].data_off;
            self.data[off..off + self.head_dim].copy_from_slice(row);
            if idx != self.head {
                self.detach(idx);
                self.push_front(idx);
            }
            return;
        }
        if self.slots.len() < self.max_rows {
            let idx = self.slots.len();
            let data_off = self.data.len();
            self.data.extend_from_slice(row);
            self.slots.push(LruSlot {
                key,
                prev: NONE_IDX,
                next: NONE_IDX,
                data_off,
            });
            self.map.insert(key, idx);
            self.push_front(idx);
        } else {
            // Evict LRU tail slot and reuse its byte slice in place.
            let victim = self.tail;
            debug_assert_ne!(victim, NONE_IDX);
            let old_key = self.slots[victim].key;
            self.map.remove(&old_key);
            self.detach(victim);
            self.slots[victim].key = key;
            let off = self.slots[victim].data_off;
            self.data[off..off + self.head_dim].copy_from_slice(row);
            self.map.insert(key, victim);
            self.push_front(victim);
        }
    }
}

/// Tiered n-gram lookup backend: either direct mmap (Ram) or pread + bounded LRU cache (Ssd).
enum NgramStoreInner {
    Ram,
    Ssd {
        shard_pack_offsets: Vec<u64>,
        shard_rows: usize,
        head_dim: usize,
        advise_dontneed: bool,
        cache: Mutex<NgramRowLru>,
    },
}

pub struct NgramStore {
    inner: NgramStoreInner,
    is_iq4_nl: bool,
}

impl NgramStore {
    /// Construct an NgramStore from EngineWeights and the chosen NgramMode.
    pub fn from_weights(
        weights: &EngineWeights,
        shard_names: &[String],
        shard_rows: usize,
        head_dim: usize,
        mode: NgramMode,
        cache_mib: usize,
        advise_dontneed: bool,
    ) -> EngineResult<Self> {
        let is_iq4_nl = shard_names
            .first()
            .and_then(|n| weights.pack().tensor(n).ok())
            .map(|r| r.codec == phonon_core::CODEC_IQ4_NL)
            .unwrap_or(false);
        match mode {
            NgramMode::Ram => Ok(Self {
                inner: NgramStoreInner::Ram,
                is_iq4_nl,
            }),
            NgramMode::Ssd => {
                if weights.pack_file().is_none() {
                    return Err(EngineError::Invalid(
                        "NgramStore::Ssd requires EngineWeights opened from a file path".into(),
                    ));
                }
                let base = weights.ngram_section_pack_offset();
                let mut shard_pack_offsets = Vec::with_capacity(shard_names.len());
                for name in shard_names {
                    let rec = weights.pack().tensor(name)?;
                    shard_pack_offsets.push((base + rec.offset) as u64);
                }
                weights.advise_dontneed_ngram();
                let cache_bytes = cache_mib.max(1) * MIB;
                let row_bytes = if is_iq4_nl {
                    iq4_nl_row_bytes(head_dim)
                } else {
                    head_dim
                };
                Ok(Self {
                    inner: NgramStoreInner::Ssd {
                        shard_pack_offsets,
                        shard_rows,
                        head_dim,
                        advise_dontneed,
                        cache: Mutex::new(NgramRowLru::new(row_bytes, cache_bytes)),
                    },
                    is_iq4_nl,
                })
            }
        }
    }

    /// Construct an SSD NgramStore directly from explicit shard offsets and byte cache limit (for unit tests).
    pub fn new_ssd_with_bytes(
        shard_pack_offsets: Vec<u64>,
        shard_rows: usize,
        head_dim: usize,
        cache_bytes: usize,
        advise_dontneed: bool,
    ) -> Self {
        Self {
            inner: NgramStoreInner::Ssd {
                shard_pack_offsets,
                shard_rows,
                head_dim,
                advise_dontneed,
                cache: Mutex::new(NgramRowLru::new(head_dim, cache_bytes)),
            },
            is_iq4_nl: false,
        }
    }

    pub fn mode(&self) -> NgramMode {
        match &self.inner {
            NgramStoreInner::Ram => NgramMode::Ram,
            NgramStoreInner::Ssd { .. } => NgramMode::Ssd,
        }
    }

    /// Look up FP8 E4M3 n-gram embeddings for ids and dequantize by weight_scale.
    pub fn lookup(
        &self,
        ids: &[u64],
        num_heads: usize,
        shard_rows: usize,
        head_dim: usize,
        weight_scale: f32,
        weights: &EngineWeights,
        shard_names: &[String],
    ) -> EngineResult<Vec<f32>> {
        match &self.inner {
            NgramStoreInner::Ram => {
                let read = |s: usize| {
                    weights
                        .tensor_bytes(&shard_names[s])
                        .expect("ngram shard")
                        .1
                };
                if self.is_iq4_nl {
                    Ok(lookup_ngram_embeddings_iq4_nl(
                        ids,
                        num_heads,
                        shard_rows,
                        head_dim,
                        weight_scale,
                        read,
                    ))
                } else {
                    Ok(lookup_ngram_embeddings(
                        ids,
                        num_heads,
                        shard_rows,
                        head_dim,
                        weight_scale,
                        read,
                    ))
                }
            }
            NgramStoreInner::Ssd { .. } => {
                let file = weights.pack_file().ok_or_else(|| {
                    EngineError::Invalid("missing pack File handle for SSD ngram lookup".into())
                })?;
                self.lookup_ssd_from_file(ids, num_heads, weight_scale, file)
            }
        }
    }

    /// Perform SSD lookup directly against file (used by lookup and unit tests).
    pub fn lookup_ssd_from_file(
        &self,
        ids: &[u64],
        num_heads: usize,
        weight_scale: f32,
        file: &File,
    ) -> EngineResult<Vec<f32>> {
        let NgramStoreInner::Ssd {
            shard_pack_offsets,
            shard_rows,
            head_dim,
            advise_dontneed,
            cache,
        } = &self.inner
        else {
            return Err(EngineError::Invalid(
                "lookup_ssd_from_file called on Ram store".into(),
            ));
        };
        assert_eq!(ids.len() % num_heads, 0);
        let hdim = *head_dim;
        let srows = *shard_rows;
        let row_bytes = if self.is_iq4_nl {
            iq4_nl_row_bytes(hdim)
        } else {
            hdim
        };
        let mut out = vec![0.0f32; ids.len() * hdim];
        let mut row_buf = vec![0u8; row_bytes];
        let mut guard = cache.lock().unwrap();
        let fd = file.as_raw_fd();

        for (idx, &gid) in ids.iter().enumerate() {
            if !guard.get_copy(gid, &mut row_buf) {
                let shard_idx = (gid as usize) / srows;
                let row_in_shard = (gid as usize) % srows;
                let file_off = shard_pack_offsets[shard_idx] + (row_in_shard * row_bytes) as u64;
                file.read_exact_at(&mut row_buf, file_off)?;
                if *advise_dontneed {
                    let page_off = (file_off & !4095) as libc::off_t;
                    unsafe {
                        libc::posix_fadvise(fd, page_off, 4096, libc::POSIX_FADV_DONTNEED);
                    }
                }
                guard.insert(gid, &row_buf);
            }
            let dst = &mut out[idx * hdim..(idx + 1) * hdim];
            if self.is_iq4_nl {
                iq4_nl_dequant_row(&row_buf, dst, weight_scale);
            } else {
                for i in 0..hdim {
                    dst[i] = e4m3_to_f32(row_buf[i]) * weight_scale;
                }
            }
        }
        Ok(out)
    }

    pub fn cache_stats(&self) -> (u64, u64) {
        match &self.inner {
            NgramStoreInner::Ram => (0, 0),
            NgramStoreInner::Ssd { cache, .. } => {
                let g = cache.lock().unwrap();
                (g.hits, g.misses)
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Resident GPU PLE state & weights (v0.6.0)
// ---------------------------------------------------------------------------

pub struct PleStateGpu {
    pub hc_hidden_size: usize,
    pub conv_kernel: usize,
    pub dilation: usize,
    pub conv_state_len: usize,
    pub conv_state: phonon_kernels::DeviceBuf,
    pub conv_snaps: Vec<phonon_kernels::DeviceBuf>,
    pub norm_key_w: phonon_kernels::DeviceBuf,
    pub norm_query_w: phonon_kernels::DeviceBuf,
    pub norm_conv_w: phonon_kernels::DeviceBuf,
    pub conv1d_weight: phonon_kernels::DeviceBuf,
}

impl PleStateGpu {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        hc_hidden_size: usize,
        conv_kernel: usize,
        ngram_size: usize,
        norm_key_w: &[f32],
        norm_query_w: &[f32],
        norm_conv_w: &[f32],
        conv1d_weight: &[f32],
        stream: &phonon_kernels::CudaStream,
    ) -> EngineResult<Self> {
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        let dilation = ngram_size;
        let conv_state_len = (conv_kernel - 1) * dilation;
        let mut conv_state =
            phonon_kernels::alloc_bytes(hc_hidden_size * conv_state_len * 4).map_err(map_err)?;
        let len = conv_state.len_bytes();
        phonon_kernels::memset_zero_async(&mut conv_state, 0, len, stream).map_err(map_err)?;
        Ok(Self {
            hc_hidden_size,
            conv_kernel,
            dilation,
            conv_state_len,
            conv_state,
            conv_snaps: Vec::new(),
            norm_key_w: phonon_kernels::upload_f32(norm_key_w).map_err(map_err)?,
            norm_query_w: phonon_kernels::upload_f32(norm_query_w).map_err(map_err)?,
            norm_conv_w: phonon_kernels::upload_f32(norm_conv_w).map_err(map_err)?,
            conv1d_weight: phonon_kernels::upload_f32(conv1d_weight).map_err(map_err)?,
        })
    }

    pub fn reset(&mut self, stream: &phonon_kernels::CudaStream) -> EngineResult<()> {
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        let len = self.conv_state.len_bytes();
        phonon_kernels::memset_zero_async(&mut self.conv_state, 0, len, stream).map_err(map_err)
    }

    pub fn alloc_mtp_snaps(
        &mut self,
        slots: usize,
        stream: &phonon_kernels::CudaStream,
    ) -> EngineResult<usize> {
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        let len = self.conv_state.len_bytes();
        self.conv_snaps.clear();
        let mut total = 0usize;
        for _ in 0..slots {
            let mut cs = phonon_kernels::alloc_bytes(len).map_err(map_err)?;
            phonon_kernels::memset_zero_async(&mut cs, 0, len, stream).map_err(map_err)?;
            total += len;
            self.conv_snaps.push(cs);
        }
        Ok(total)
    }

    pub fn commit_mtp_snap(&mut self, accepted_idx: usize) {
        std::mem::swap(&mut self.conv_state, &mut self.conv_snaps[accepted_idx]);
    }
}

/// Shared GPU weights for the layer-1 PLE block (uploaded once per Engine).
pub struct PleWeightsGpu {
    pub norm_key_w: phonon_kernels::DeviceBuf,
    pub norm_query_w: phonon_kernels::DeviceBuf,
    pub norm_conv_w: phonon_kernels::DeviceBuf,
    pub conv1d_weight: phonon_kernels::DeviceBuf,
}

impl PleWeightsGpu {
    pub fn new(
        norm_key_w: &[f32],
        norm_query_w: &[f32],
        norm_conv_w: &[f32],
        conv1d_weight: &[f32],
    ) -> EngineResult<Self> {
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        Ok(Self {
            norm_key_w: phonon_kernels::upload_f32(norm_key_w).map_err(map_err)?,
            norm_query_w: phonon_kernels::upload_f32(norm_query_w).map_err(map_err)?,
            norm_conv_w: phonon_kernels::upload_f32(norm_conv_w).map_err(map_err)?,
            conv1d_weight: phonon_kernels::upload_f32(conv1d_weight).map_err(map_err)?,
        })
    }

    pub fn vram_bytes(&self) -> usize {
        self.norm_key_w.len_bytes()
            + self.norm_query_w.len_bytes()
            + self.norm_conv_w.len_bytes()
            + self.conv1d_weight.len_bytes()
    }
}

/// Per-sequence GPU conv state for the layer-1 PLE block (~0.28 MiB per slot).
pub struct PleConvStateGpu {
    pub hc_hidden_size: usize,
    pub conv_kernel: usize,
    pub dilation: usize,
    pub conv_state_len: usize,
    pub conv_state: phonon_kernels::DeviceBuf,
}

impl PleConvStateGpu {
    pub fn new(
        hc_hidden_size: usize,
        conv_kernel: usize,
        ngram_size: usize,
        stream: &phonon_kernels::CudaStream,
    ) -> EngineResult<Self> {
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        let dilation = ngram_size;
        let conv_state_len = (conv_kernel - 1) * dilation;
        let mut conv_state =
            phonon_kernels::alloc_bytes(hc_hidden_size * conv_state_len * 4).map_err(map_err)?;
        let len = conv_state.len_bytes();
        phonon_kernels::memset_zero_async(&mut conv_state, 0, len, stream).map_err(map_err)?;
        Ok(Self {
            hc_hidden_size,
            conv_kernel,
            dilation,
            conv_state_len,
            conv_state,
        })
    }

    pub fn reset(&mut self, stream: &phonon_kernels::CudaStream) -> EngineResult<()> {
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        let len = self.conv_state.len_bytes();
        phonon_kernels::memset_zero_async(&mut self.conv_state, 0, len, stream).map_err(map_err)
    }

    pub fn alloc_snaps(
        &self,
        slots: usize,
        stream: &phonon_kernels::CudaStream,
    ) -> EngineResult<(Vec<phonon_kernels::DeviceBuf>, usize)> {
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        let len = self.conv_state.len_bytes();
        let mut snaps = Vec::with_capacity(slots);
        let mut total = 0usize;
        for _ in 0..slots {
            let mut cs = phonon_kernels::alloc_bytes(len).map_err(map_err)?;
            phonon_kernels::memset_zero_async(&mut cs, 0, len, stream).map_err(map_err)?;
            total += len;
            snaps.push(cs);
        }
        Ok((snaps, total))
    }
}
