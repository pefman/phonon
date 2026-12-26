//! DFlash 2 parallel block speculative decoding runtime (sm_120, Format v2).
//!
//! Uses Format v2's drafter section:
//! - 36 2D projections in INT8_ROW in VRAM (~245.5 MiB)
//! - 43 small BF16 tensors (convs, selector projection, norms) in VRAM (~21.3 MiB)
//! - 2 large selector codebooks [248320, 256] BF16 in pinned mapped host RAM (242.5 MiB, 0 MiB VRAM)
//! - 5-layer sliding-window (2048) BF16 draft KV ring in VRAM (10.0 MiB)
//! - Single-snapshot + prefix-replay GDN rollback (~69.6 MiB total vs 502 MiB for 8 snapshots)

use std::collections::HashMap;

use phonon_core::CODEC_INT8_ROW;
use phonon_core::header::DrafterInfo;
use phonon_kernels::dflash2::{
    DFlash2Params, DFlash2Workspace, DraftKvRing, Int8PerRowLinear,
    dflash2_forward_block_bounded_dev, dflash2_forward_block_bounded_devparams,
    dflash2_ingest_ctx_dev, dflash2_selector_greedy_dev, dflash2_selector_greedy_devparams,
    dflash2_topk_dev,
};
use phonon_kernels::{
    CudaEvent, CudaGraphExec, CudaStream, DeviceBuf, MappedPinnedBuf, alloc_bytes,
    alloc_pinned_mapped_bytes, copy_d2d_async, copy_d2h_async, copy_h2d_async, create_event,
    create_stream, event_record, graph_launch, linear_bf16_w_dev_async, memset_zero_async,
    stream_begin_capture, stream_end_capture_instantiate, stream_sync, stream_sync_poll,
    stream_wait_event, upload_bytes,
};

use crate::dense::DenseMat;
use crate::gdn::GdnConfig;
use crate::loader::EngineWeights;
use crate::{EngineError, EngineResult};

pub const DFLASH2_MIN_BLOCK: usize = 4;
pub const DFLASH2_MAX_BLOCK: usize = 8;
pub const DFLASH2_DEFAULT_BLOCK: usize = 4;
pub const DFLASH2_CTX_CHUNK: usize = 64;

/// Adaptive DFlash 2 cooldown constants.
pub const DFLASH2_COOLDOWN_INIT: usize = 32;
pub const DFLASH2_COOLDOWN_MAX: usize = 128;
pub const DFLASH2_COOLDOWN_WARM_TAPS: usize = 2;
/// Fallback AL threshold before any T=1 baseline step has been timed on this engine.
pub const DFLASH2_INITIAL_MIN_AL: f64 = 2.60;
/// Default draft vocab shortlist size (contiguous BPE frequency prefix 0..N).
/// Cuts draft lm_head + top-K bandwidth ~3.8x with zero extra VRAM; widens automatically
/// to full vocab if non-special target tokens outside the shortlist are emitted.
pub const DFLASH2_DEFAULT_SHORTLIST: usize = 65_536;

/// Cumulative statistics for DFlash 2 speculative decoding.
#[derive(Debug, Clone, Default)]
pub struct DFlash2Stats {
    pub draft_steps: usize,
    pub draft_tokens_proposed: usize,
    pub draft_tokens_accepted: usize,
    pub total_tokens_emitted: usize,
    pub t1_fallback_steps: usize,
    pub adaptive_pauses: usize,
    pub draft_ms: f64,
    pub verify_ms: f64,
    pub rollback_ms: f64,
}

impl DFlash2Stats {
    /// Average tokens emitted per verify step (1.0 = no drafts accepted, block_size = all accepted).
    pub fn mean_accept_len(&self) -> f64 {
        if self.draft_steps == 0 {
            0.0
        } else {
            (self.draft_steps + self.draft_tokens_accepted) as f64 / self.draft_steps as f64
        }
    }

    /// Fraction of proposed draft tokens accepted by the target model.
    pub fn accept_rate(&self) -> f64 {
        if self.draft_tokens_proposed == 0 {
            0.0
        } else {
            self.draft_tokens_accepted as f64 / self.draft_tokens_proposed as f64
        }
    }
}

/// Resident GPU + pinned-host weights for DFlash 2.
pub struct DFlash2WeightsGpu {
    pub info: DrafterInfo,
    pub params: DFlash2Params,
    /// 0-indexed target layer indices whose attn_in (block_in_dev) is tapped: [tid + 1].
    pub tap_attn_in_layers: Vec<usize>,
    pub proj: Int8PerRowLinear,
    pub bf16_small: HashMap<String, DeviceBuf>,
    pub pred_codebook_pinned: MappedPinnedBuf,
    pub succ_codebook_pinned: MappedPinnedBuf,
    pub vram_bytes: usize,
    pub host_pinned_bytes: usize,
}

impl DFlash2WeightsGpu {
    pub fn load(weights: &EngineWeights) -> EngineResult<Self> {
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        let info = weights
            .drafter_info()
            .ok_or_else(|| EngineError::Invalid("pack has no drafter metadata".into()))?
            .clone();
        if info.kind != "dflash2" {
            return Err(EngineError::Invalid(format!(
                "unsupported drafter kind '{}' (expected dflash2)",
                info.kind
            )));
        }

        let mut int8_map: HashMap<String, (DeviceBuf, usize)> = HashMap::new();
        let mut bf16_small: HashMap<String, DeviceBuf> = HashMap::new();
        let mut pred_cb: Option<MappedPinnedBuf> = None;
        let mut succ_cb: Option<MappedPinnedBuf> = None;
        let mut vram_bytes = 0usize;
        let mut host_pinned_bytes = 0usize;

        for (full_name, rec) in &weights.pack().header().tensors {
            if rec.section != "drafter" {
                continue;
            }
            let raw_name = full_name.strip_prefix("drafter.").ok_or_else(|| {
                EngineError::Invalid(format!("expected drafter. prefix on {full_name}"))
            })?;
            let (_, bytes) = weights.drafter_tensor_bytes(raw_name)?;

            if rec.codec == CODEC_INT8_ROW {
                if rec.shape.len() != 2 {
                    return Err(EngineError::Invalid(format!(
                        "drafter INT8_ROW tensor {raw_name} expected 2D, got {:?}",
                        rec.shape
                    )));
                }
                let scales_off = phonon_core::align_up(rec.shape[0] * rec.shape[1], 16);
                let buf = upload_bytes(bytes).map_err(map_err)?;
                vram_bytes += buf.len_bytes();
                int8_map.insert(raw_name.to_string(), (buf, scales_off));
            } else if raw_name == "candidate_selector.predecessor_codebook" {
                let mut pb = alloc_pinned_mapped_bytes(bytes.len()).map_err(map_err)?;
                pb.as_mut_slice().copy_from_slice(bytes);
                host_pinned_bytes += pb.len_bytes();
                pred_cb = Some(pb);
            } else if raw_name == "candidate_selector.successor_codebook" {
                let mut pb = alloc_pinned_mapped_bytes(bytes.len()).map_err(map_err)?;
                pb.as_mut_slice().copy_from_slice(bytes);
                host_pinned_bytes += pb.len_bytes();
                succ_cb = Some(pb);
            } else {
                let buf = upload_bytes(bytes).map_err(map_err)?;
                vram_bytes += buf.len_bytes();
                bf16_small.insert(raw_name.to_string(), buf);
            }
        }

        let pred_codebook_pinned = pred_cb.ok_or_else(|| {
            EngineError::Invalid("drafter.candidate_selector.predecessor_codebook".into())
        })?;
        let succ_codebook_pinned = succ_cb.ok_or_else(|| {
            EngineError::Invalid("drafter.candidate_selector.successor_codebook".into())
        })?;

        let tap_attn_in_layers: Vec<usize> =
            info.target_layer_ids.iter().map(|&id| id + 1).collect();
        let params = DFlash2Params {
            num_layers: info.num_hidden_layers,
            hidden_size: info.hidden_size,
            intermediate_size: info.intermediate_size,
            num_q_heads: info.num_attention_heads,
            num_kv_heads: info.num_key_value_heads,
            head_dim: info.head_dim,
            rms_norm_eps: info.rms_norm_eps,
            rope_theta: info.rope_theta,
            sliding_window: info.sliding_window,
            conv_kernel_size: info.conv_kernel_size,
            conv_group_size: info.conv_group_size,
            num_tap_layers: tap_attn_in_layers.len(),
        };

        Ok(Self {
            info,
            params,
            tap_attn_in_layers,
            proj: Int8PerRowLinear::new(int8_map),
            bf16_small,
            pred_codebook_pinned,
            succ_codebook_pinned,
            vram_bytes,
            host_pinned_bytes,
        })
    }

    #[inline]
    pub fn tap_slot_for_layer(&self, layer_idx: usize) -> Option<usize> {
        self.tap_attn_in_layers.iter().position(|&l| l == layer_idx)
    }
}

/// Per-solo-slot dynamic DFlash 2 cursor & adaptive gating state.
#[derive(Debug, Clone)]
pub struct SoloDFlashState {
    pub slot_id: usize,
    /// Number of context tokens already ingested into kv_ring.
    pub kv_pos: usize,
    /// Earliest position in kv_ring containing valid K/V for this slot (0 after full prefill,
    /// or resume position if resumed after a batch/adaptive pause).
    pub kv_valid_start: usize,
    /// Number of newly accepted target tokens sitting at taps_dev[0..pending_ctx_len]
    /// waiting to be ingested on the next draft pass.
    pub pending_ctx_len: usize,
    /// Remaining fast T=1 decode steps before re-probing DFlash 2 (0 = active drafting).
    pub cooldown_remaining: usize,
    /// Next cooldown window length on an unprofitable probe (exponential backoff up to DFLASH2_COOLDOWN_MAX).
    pub next_cooldown: usize,
    /// Consecutive draft+verify steps in the current active window.
    pub active_steps: usize,
    /// Exponential moving average of wall-clock ms per emitted token while drafting.
    pub ema_spec_ms_per_tok: f64,
    /// Exponential moving average of tokens emitted per draft+verify step.
    pub ema_al: f64,
    /// Count of trailing T=1 taps already ingested into kv_ring to warm the upcoming probe.
    pub ctx_ingested_during_cooldown: usize,
    /// True when the current active window is a post-cooldown re-probe (allows 1-step fast abort).
    pub is_probe: bool,
    /// Current dynamic draft block length (0 = use runtime default; widens 4 -> 6 -> 8 on high acceptance).
    pub cur_block: usize,
    /// Consecutive full-acceptance steps used to widen cur_block.
    pub wide_streak: usize,
    /// Active draft vocab shortlist limit (0 = use runtime default; widens to full vocab on OOB tokens).
    pub draft_vocab_limit: usize,
    /// Consecutive non-special emitted tokens outside draft_vocab_limit.
    pub shortlist_oob_streak: usize,
}

impl SoloDFlashState {
    pub fn new(slot_id: usize, kv_pos: usize, kv_valid_start: usize) -> Self {
        Self {
            slot_id,
            kv_pos,
            kv_valid_start,
            pending_ctx_len: 0,
            cooldown_remaining: 0,
            next_cooldown: DFLASH2_COOLDOWN_INIT,
            active_steps: 0,
            ema_spec_ms_per_tok: 0.0,
            ema_al: 0.0,
            ctx_ingested_during_cooldown: 0,
            is_probe: false,
            cur_block: 0,
            wide_streak: 0,
            draft_vocab_limit: 0,
            shortlist_oob_streak: 0,
        }
    }
}

/// Output of one DFlash 2 block draft pass, including per-position selector confidence
/// and top-K candidates/scores for adaptive verify windowing and stochastic rejection sampling.
#[derive(Debug, Clone)]
pub struct DraftBlockOut {
    pub greedy_ids: Vec<u32>,
    /// Per-position selector softmax probability of greedy_ids[pos] in [0, 1].
    pub conf: Vec<f32>,
    /// Flattened [m, top_k] candidate token IDs.
    pub cand_ids: Vec<u32>,
    /// Flattened [m, top_k] selector scores.
    pub cand_scores: Vec<f32>,
    pub top_k: usize,
}

/// Choose the optimal verify window T in 1..=max_t maximizing expected tokens per ms:
///   E[T] / (draft_ms + verify_ms[T])
/// where E[T] = 1 + sum_{i=0..T-2} prod_{j=0..=i} p_acc(conf[j]).
pub fn choose_verify_window(
    conf: &[f32],
    max_t: usize,
    draft_ms: f64,
    verify_ms: &[f64; DFLASH2_MAX_BLOCK + 1],
) -> usize {
    let max_t = max_t.clamp(1, (conf.len() + 1).min(DFLASH2_MAX_BLOCK));
    let mut best_t = 1usize;
    let mut best_rate = 1.0 / (draft_ms + verify_ms[1]).max(1e-3);
    let mut expected_toks = 1.0f64;
    let mut prod_p = 1.0f64;
    for t in 2..=max_t {
        // Concave calibration (0.35) maps selector top-16 softmax confidence to empirical acceptance rate.
        let c = (conf[t - 2] as f64).clamp(0.0, 1.0);
        prod_p *= c.powf(0.35);
        expected_toks += prod_p;
        let cost = (draft_ms + verify_ms[t]).max(1e-3);
        let rate = expected_toks / cost;
        if rate > best_rate {
            best_rate = rate;
            best_t = t;
        }
    }
    best_t
}

/// Full DFlash 2 runtime: weights, 10 MiB KV ring, scratch workspace, and
/// single-snapshot + prefix-replay GDN/PLE rollback state.
pub struct DFlash2Runtime {
    pub weights: DFlash2WeightsGpu,
    pub block_size: usize,
    pub kv_ring: DraftKvRing,
    pub ws: DFlash2Workspace,
    /// Concatenated target tap hidden states [max_taps_tokens, 5 * H] f32.
    pub taps_dev: DeviceBuf,
    pub max_taps_tokens: usize,
    /// Sub-chunk buffer [DFLASH2_CTX_CHUNK, 5 * H] f32 for chunked prefill ingest.
    pub taps_sub_dev: DeviceBuf,
    /// Noise embeddings [DFLASH2_MAX_BLOCK, H] f32.
    pub noise_emb_dev: DeviceBuf,
    /// Drafter final hidden states [DFLASH2_MAX_BLOCK, H] f32.
    pub final_out_dev: DeviceBuf,
    /// Slice final_out[1..q_len] [DFLASH2_MAX_BLOCK - 1, H] f32.
    pub mask_hidden_dev: DeviceBuf,
    /// Shared logits buffer [DFLASH2_MAX_BLOCK, vocab_size] f32 (draft lm_head + target verify).
    pub verify_logits_dev: DeviceBuf,
    pub verify_ids_dev: DeviceBuf,
    pub verify_lps_dev: DeviceBuf,
    /// Candidate selector scratch buffers.
    pub cand_ids_dev: DeviceBuf,
    pub cand_unary_dev: DeviceBuf,
    pub h_proj_dev: DeviceBuf,
    pub selected_ids_dev: DeviceBuf,
    pub selected_scores_dev: DeviceBuf,
    /// Precomputed target embedding of mask_token_id [H].
    pub mask_emb_host: Vec<f32>,
    /// Reusable pinned host buffers for zero-alloc async H2D anchor upload and D2H draft download.
    pub anchor_pinned: MappedPinnedBuf,
    pub selected_ids_pinned: MappedPinnedBuf,
    pub cand_ids_pinned: MappedPinnedBuf,
    pub selected_scores_pinned: MappedPinnedBuf,
    /// Measured EMA verify latency (ms) per verify window T in 1..=DFLASH2_MAX_BLOCK.
    pub verify_ms_ema: [f64; DFLASH2_MAX_BLOCK + 1],
    /// Sample count per verify window T (first sample is skipped to avoid CUDA graph capture spikes).
    pub verify_ms_samples: [u32; DFLASH2_MAX_BLOCK + 1],
    /// Measured EMA draft latency (ms).
    pub draft_ms_ema: f64,
    pub draft_ms_samples: u32,
    /// Mapped pinned [start_pos, min_valid_pos, anchor_id, 0] (i32) for CUDA-graphed draft_block.
    pub draft_params_pinned: MappedPinnedBuf,
    pub draft_done_ev: CudaEvent,
    /// Separate CUDA stream + events to overlap drafter tap KV commit with the tail of target verify.
    pub early_stream: CudaStream,
    pub taps_ready_ev: CudaEvent,
    pub early_done_ev: CudaEvent,
    pub early_tap_in_flight: bool,
    pub early_tap_end_pos: usize,
    pub draft_graphs: HashMap<(usize, usize, usize), CudaGraphExec>,
    pub use_cuda_graphs: bool,
    /// Configured default shortlist size (0 = disabled, use full vocab).
    pub default_shortlist: usize,
    /// Saved (qkv, a, b) for tokens 0..T during out-of-place verify for in-place commit (~7.8 MiB).
    pub gdn_replay_qkv: Vec<Option<DeviceBuf>>,
    pub gdn_replay_a: Vec<Option<DeviceBuf>>,
    pub gdn_replay_b: Vec<Option<DeviceBuf>>,
    /// PLE conv state snapshots (DFLASH2_MAX_BLOCK slots, ~1.5 MiB total).
    pub ple_snaps: Vec<DeviceBuf>,
    pub total_vram_bytes: usize,
}

impl DFlash2Runtime {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        weights: DFlash2WeightsGpu,
        block_size: usize,
        max_taps_tokens: usize,
        vocab_size: usize,
        mask_emb_host: Vec<f32>,
        gdn_layer_cfgs: &[Option<GdnConfig>],
        ple_conv_bytes: usize,
        stream: &CudaStream,
    ) -> EngineResult<Self> {
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        let p = &weights.params;
        let h = p.hidden_size;
        let num_taps = p.num_tap_layers;
        let max_b = DFLASH2_MAX_BLOCK;
        let max_m = max_b - 1;
        let top_k = weights.info.selector_top_k;
        let rank = weights.info.selector_rank;

        let kv_ring =
            DraftKvRing::alloc(p.num_layers, p.sliding_window, p.num_kv_heads, p.head_dim)
                .map_err(map_err)?;

        let ws = DFlash2Workspace::alloc(
            DFLASH2_CTX_CHUNK,
            max_b,
            h,
            p.intermediate_size,
            p.num_q_heads,
            p.num_kv_heads,
            p.head_dim,
            p.conv_kernel_size,
            p.conv_group_size,
        )
        .map_err(map_err)?;

        let taps_tokens = max_taps_tokens.max(max_b);
        let taps_dev = alloc_bytes(taps_tokens * num_taps * h * 4).map_err(map_err)?;
        let taps_sub_dev = alloc_bytes(DFLASH2_CTX_CHUNK * num_taps * h * 4).map_err(map_err)?;
        let mut noise_emb_dev = alloc_bytes(max_b * h * 4).map_err(map_err)?;
        // Pre-fill mask embeddings at slots 1..max_b once so draft_block only uploads slot 0 (anchor).
        {
            let mut mask_block = Vec::with_capacity((max_b - 1) * h);
            for _ in 1..max_b {
                mask_block.extend_from_slice(&mask_emb_host);
            }
            let mask_bytes = unsafe {
                std::slice::from_raw_parts(mask_block.as_ptr() as *const u8, mask_block.len() * 4)
            };
            copy_h2d_async(&mut noise_emb_dev, h * 4, mask_bytes, stream).map_err(map_err)?;
            stream_sync(stream).map_err(map_err)?;
        }
        let anchor_pinned = alloc_pinned_mapped_bytes(h * 4).map_err(map_err)?;
        let selected_ids_pinned = alloc_pinned_mapped_bytes(max_m * 4).map_err(map_err)?;
        let cand_ids_pinned = alloc_pinned_mapped_bytes(max_m * top_k * 4).map_err(map_err)?;
        let selected_scores_pinned =
            alloc_pinned_mapped_bytes(max_m * top_k * 4).map_err(map_err)?;
        let draft_params_pinned = alloc_pinned_mapped_bytes(16).map_err(map_err)?;
        let draft_done_ev = create_event().map_err(map_err)?;
        let early_stream = create_stream().map_err(map_err)?;
        let taps_ready_ev = create_event().map_err(map_err)?;
        let early_done_ev = create_event().map_err(map_err)?;
        let use_cuda_graphs = std::env::var("PHONON_CUDA_GRAPHS").ok().as_deref() != Some("0");
        let default_shortlist = std::env::var("PHONON_DFLASH_SHORTLIST")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(DFLASH2_DEFAULT_SHORTLIST);
        let final_out_dev = alloc_bytes(max_b * h * 4).map_err(map_err)?;
        let mask_hidden_dev = alloc_bytes(max_m * h * 4).map_err(map_err)?;
        let verify_logits_dev = alloc_bytes(max_b * vocab_size * 4).map_err(map_err)?;
        let verify_ids_dev = alloc_bytes(max_b * 5 * 4).map_err(map_err)?;
        let verify_lps_dev = alloc_bytes(max_b * 5 * 4).map_err(map_err)?;
        let cand_ids_dev = alloc_bytes(max_m * top_k * 4).map_err(map_err)?;
        let cand_unary_dev = alloc_bytes(max_m * top_k * 4).map_err(map_err)?;
        let h_proj_dev = alloc_bytes(max_m * rank * 4).map_err(map_err)?;
        let selected_ids_dev = alloc_bytes(max_m * 4).map_err(map_err)?;
        let selected_scores_dev = alloc_bytes(max_m * top_k * 4).map_err(map_err)?;

        let mut snap_vram = 0usize;
        let mut gdn_replay_qkv = Vec::with_capacity(gdn_layer_cfgs.len());
        let mut gdn_replay_a = Vec::with_capacity(gdn_layer_cfgs.len());
        let mut gdn_replay_b = Vec::with_capacity(gdn_layer_cfgs.len());

        for cfg_opt in gdn_layer_cfgs {
            if let Some(cfg) = cfg_opt {
                let rqkv = alloc_bytes(max_b * cfg.qkv_dim() * 4).map_err(map_err)?;
                let ra = alloc_bytes(max_b * cfg.num_v_heads * 4).map_err(map_err)?;
                let rb = alloc_bytes(max_b * cfg.num_v_heads * 4).map_err(map_err)?;
                snap_vram += rqkv.len_bytes() + ra.len_bytes() + rb.len_bytes();
                gdn_replay_qkv.push(Some(rqkv));
                gdn_replay_a.push(Some(ra));
                gdn_replay_b.push(Some(rb));
            } else {
                gdn_replay_qkv.push(None);
                gdn_replay_a.push(None);
                gdn_replay_b.push(None);
            }
        }

        let mut ple_snaps = Vec::with_capacity(max_b);
        if ple_conv_bytes > 0 {
            for _ in 0..max_b {
                let mut ps = alloc_bytes(ple_conv_bytes).map_err(map_err)?;
                memset_zero_async(&mut ps, 0, ple_conv_bytes, stream).map_err(map_err)?;
                snap_vram += ple_conv_bytes;
                ple_snaps.push(ps);
            }
        }

        let scratch_vram = taps_dev.len_bytes()
            + taps_sub_dev.len_bytes()
            + noise_emb_dev.len_bytes()
            + final_out_dev.len_bytes()
            + mask_hidden_dev.len_bytes()
            + verify_logits_dev.len_bytes()
            + verify_ids_dev.len_bytes()
            + verify_lps_dev.len_bytes()
            + cand_ids_dev.len_bytes()
            + cand_unary_dev.len_bytes()
            + h_proj_dev.len_bytes()
            + selected_ids_dev.len_bytes()
            + selected_scores_dev.len_bytes();
        let total_vram_bytes = weights.vram_bytes + kv_ring.vram_bytes() + scratch_vram + snap_vram;

        Ok(Self {
            weights,
            block_size: block_size.clamp(DFLASH2_MIN_BLOCK, DFLASH2_MAX_BLOCK),
            kv_ring,
            ws,
            taps_dev,
            max_taps_tokens: taps_tokens,
            taps_sub_dev,
            noise_emb_dev,
            final_out_dev,
            mask_hidden_dev,
            verify_logits_dev,
            verify_ids_dev,
            verify_lps_dev,
            cand_ids_dev,
            cand_unary_dev,
            h_proj_dev,
            selected_ids_dev,
            selected_scores_dev,
            mask_emb_host,
            anchor_pinned,
            selected_ids_pinned,
            cand_ids_pinned,
            selected_scores_pinned,
            verify_ms_ema: [0.0; DFLASH2_MAX_BLOCK + 1],
            verify_ms_samples: [0; DFLASH2_MAX_BLOCK + 1],
            draft_ms_ema: 2.5,
            draft_ms_samples: 0,
            draft_params_pinned,
            draft_done_ev,
            early_stream,
            taps_ready_ev,
            early_done_ev,
            early_tap_in_flight: false,
            early_tap_end_pos: 0,
            draft_graphs: HashMap::new(),
            use_cuda_graphs,
            default_shortlist,
            gdn_replay_qkv,
            gdn_replay_a,
            gdn_replay_b,
            ple_snaps,
            total_vram_bytes,
        })
    }

    /// Ensure any overlapped early tap KV commit on early_stream is ordered before work on stream.
    pub fn wait_early_tap(&mut self, stream: &CudaStream) -> EngineResult<()> {
        if self.early_tap_in_flight {
            stream_wait_event(stream, &self.early_done_ev)
                .map_err(|e| EngineError::Cuda(e.to_string()))?;
            self.early_tap_in_flight = false;
        }
        Ok(())
    }

    /// Launch drafter tap KV commit on early_stream immediately after the last tapped target layer,
    /// overlapping with the remaining target layers, final lm_head, and host verification.
    pub fn launch_early_tap_commit(
        &mut self,
        t: usize,
        end_pos: usize,
        compute_stream: &CudaStream,
    ) -> EngineResult<()> {
        if t == 0 || t > DFLASH2_CTX_CHUNK {
            return Ok(());
        }
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        event_record(&self.taps_ready_ev, compute_stream).map_err(map_err)?;
        stream_wait_event(&self.early_stream, &self.taps_ready_ev).map_err(map_err)?;
        dflash2_ingest_ctx_dev(
            &self.weights.params,
            &self.taps_dev,
            t,
            end_pos,
            &self.weights.proj,
            &self.weights.bf16_small,
            &mut self.kv_ring,
            &mut self.ws,
            &self.early_stream,
        )
        .map_err(map_err)?;
        event_record(&self.early_done_ev, &self.early_stream).map_err(map_err)?;
        self.early_tap_in_flight = true;
        self.early_tap_end_pos = end_pos;
        Ok(())
    }

    /// Ingest t target tap rows currently sitting in self.taps_dev[0..t] into kv_ring
    /// at absolute positions [end_pos - t .. end_pos).
    pub fn ingest_taps_from_buf(
        &mut self,
        t: usize,
        end_pos: usize,
        stream: &CudaStream,
    ) -> EngineResult<()> {
        self.wait_early_tap(stream)?;
        if t == 0 {
            return Ok(());
        }
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        let row_bytes = self.weights.params.num_tap_layers * self.weights.params.hidden_size * 4;
        let start_abs = end_pos - t;
        let mut off_tok = 0usize;
        while off_tok < t {
            let chunk = (t - off_tok).min(DFLASH2_CTX_CHUNK);
            copy_d2d_async(
                &mut self.taps_sub_dev,
                0,
                &self.taps_dev,
                off_tok * row_bytes,
                chunk * row_bytes,
                stream,
            )
            .map_err(map_err)?;
            dflash2_ingest_ctx_dev(
                &self.weights.params,
                &self.taps_sub_dev,
                chunk,
                start_abs + off_tok + chunk,
                &self.weights.proj,
                &self.weights.bf16_small,
                &mut self.kv_ring,
                &mut self.ws,
                stream,
            )
            .map_err(map_err)?;
            off_tok += chunk;
        }
        Ok(())
    }

    /// Run one DFlash 2 parallel block draft pass:
    /// - Optionally ingests ctx_len (0..=8) new target tap rows from self.taps_dev[0..ctx_len]
    ///   at positions [start_pos - ctx_len .. start_pos).
    /// - Drafts q_len - 1 candidate tokens (q_len in 2..=block_size) anchored at anchor_id.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_block(
        &mut self,
        anchor_id: u32,
        anchor_emb: &[f32],
        ctx_len: usize,
        q_len: usize,
        start_pos: usize,
        min_valid_pos: usize,
        lm_head: &DenseMat,
        vocab_size: usize,
        stream: &CudaStream,
    ) -> EngineResult<DraftBlockOut> {
        self.wait_early_tap(stream)?;
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        debug_assert!((2..=DFLASH2_MAX_BLOCK).contains(&q_len));
        debug_assert!(ctx_len <= DFLASH2_CTX_CHUNK);
        let h = self.weights.params.hidden_size;
        let m = q_len - 1;
        let top_k = self.weights.info.selector_top_k;
        let rank = self.weights.info.selector_rank;

        let anchor_bytes =
            unsafe { std::slice::from_raw_parts(anchor_emb.as_ptr() as *const u8, h * 4) };
        self.anchor_pinned.as_mut_slice()[..h * 4].copy_from_slice(anchor_bytes);

        let p_slice = self.draft_params_pinned.as_mut_slice();
        p_slice[0..4].copy_from_slice(&(start_pos as i32).to_le_bytes());
        p_slice[4..8].copy_from_slice(&(min_valid_pos as i32).to_le_bytes());
        p_slice[8..12].copy_from_slice(&(anchor_id as i32).to_le_bytes());

        let key = (q_len, ctx_len, vocab_size);
        if self.use_cuda_graphs && self.draft_graphs.contains_key(&key) {
            let exec = self.draft_graphs.get(&key).unwrap();
            graph_launch(exec, stream).map_err(map_err)?;
            stream_sync_poll(&self.draft_done_ev, stream).map_err(map_err)?;
        } else {
            let capturing = self.use_cuda_graphs;
            if capturing {
                stream_sync(stream).map_err(map_err)?;
                stream_begin_capture(stream).map_err(map_err)?;
            }

            copy_h2d_async(
                &mut self.noise_emb_dev,
                0,
                &self.anchor_pinned.as_mut_slice()[..h * 4],
                stream,
            )
            .map_err(map_err)?;

            if capturing {
                dflash2_forward_block_bounded_devparams(
                    &self.weights.params,
                    &self.taps_dev,
                    &self.noise_emb_dev,
                    ctx_len,
                    q_len,
                    &self.draft_params_pinned,
                    &self.weights.proj,
                    &self.weights.bf16_small,
                    &mut self.kv_ring,
                    &mut self.ws,
                    &mut self.final_out_dev,
                    stream,
                )
                .map_err(map_err)?;
            } else {
                dflash2_forward_block_bounded_dev(
                    &self.weights.params,
                    &self.taps_dev,
                    &self.noise_emb_dev,
                    ctx_len,
                    q_len,
                    start_pos,
                    min_valid_pos,
                    &self.weights.proj,
                    &self.weights.bf16_small,
                    &mut self.kv_ring,
                    &mut self.ws,
                    &mut self.final_out_dev,
                    stream,
                )
                .map_err(map_err)?;
            }

            copy_d2d_async(
                &mut self.mask_hidden_dev,
                0,
                &self.final_out_dev,
                h * 4,
                m * h * 4,
                stream,
            )
            .map_err(map_err)?;

            lm_head.linear_dev_async(
                &self.mask_hidden_dev,
                &mut self.verify_logits_dev,
                m,
                vocab_size,
                h,
                stream,
            )?;

            dflash2_topk_dev(
                &self.verify_logits_dev,
                &mut self.cand_ids_dev,
                &mut self.cand_unary_dev,
                m,
                vocab_size,
                top_k,
                stream,
            )
            .map_err(map_err)?;

            let h_proj_w = self
                .weights
                .bf16_small
                .get("candidate_selector.hidden_projection.weight")
                .ok_or_else(|| {
                    EngineError::Invalid(
                        "drafter.candidate_selector.hidden_projection.weight".into(),
                    )
                })?;
            linear_bf16_w_dev_async(
                &self.mask_hidden_dev,
                h_proj_w,
                &mut self.h_proj_dev,
                m,
                rank,
                h,
                stream,
            )
            .map_err(map_err)?;

            if capturing {
                dflash2_selector_greedy_devparams(
                    &self.h_proj_dev,
                    &self.cand_ids_dev,
                    &self.cand_unary_dev,
                    &self.weights.pred_codebook_pinned,
                    &self.weights.succ_codebook_pinned,
                    &mut self.selected_ids_dev,
                    Some(&mut self.selected_scores_dev),
                    m,
                    top_k,
                    rank,
                    &self.draft_params_pinned,
                    stream,
                )
                .map_err(map_err)?;
            } else {
                dflash2_selector_greedy_dev(
                    &self.h_proj_dev,
                    &self.cand_ids_dev,
                    &self.cand_unary_dev,
                    &self.weights.pred_codebook_pinned,
                    &self.weights.succ_codebook_pinned,
                    &mut self.selected_ids_dev,
                    Some(&mut self.selected_scores_dev),
                    m,
                    top_k,
                    rank,
                    anchor_id as i32,
                    stream,
                )
                .map_err(map_err)?;
            }

            copy_d2h_async(
                &self.selected_ids_dev,
                0,
                &mut self.selected_ids_pinned.as_mut_slice()[..m * 4],
                stream,
            )
            .map_err(map_err)?;
            copy_d2h_async(
                &self.cand_ids_dev,
                0,
                &mut self.cand_ids_pinned.as_mut_slice()[..m * top_k * 4],
                stream,
            )
            .map_err(map_err)?;
            copy_d2h_async(
                &self.selected_scores_dev,
                0,
                &mut self.selected_scores_pinned.as_mut_slice()[..m * top_k * 4],
                stream,
            )
            .map_err(map_err)?;

            if capturing {
                let exec = stream_end_capture_instantiate(stream).map_err(map_err)?;
                graph_launch(&exec, stream).map_err(map_err)?;
                self.draft_graphs.insert(key, exec);
            }
            stream_sync_poll(&self.draft_done_ev, stream).map_err(map_err)?;
        }
        let greedy_ids: Vec<u32> = self.selected_ids_pinned.as_mut_slice()[..m * 4]
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()) as u32)
            .collect();
        let cand_ids: Vec<u32> = self.cand_ids_pinned.as_mut_slice()[..m * top_k * 4]
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()) as u32)
            .collect();
        let cand_scores: Vec<f32> = self.selected_scores_pinned.as_mut_slice()[..m * top_k * 4]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let mut conf = Vec::with_capacity(m);
        for pos in 0..m {
            let row = &cand_scores[pos * top_k..(pos + 1) * top_k];
            let max_s = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum_exp: f32 = row.iter().map(|&v| (v - max_s).exp()).sum();
            let p_top = if sum_exp > 0.0 && sum_exp.is_finite() {
                (1.0 / sum_exp).clamp(0.0, 1.0)
            } else {
                0.0
            };
            conf.push(p_top);
        }
        Ok(DraftBlockOut {
            greedy_ids,
            conf,
            cand_ids,
            cand_scores,
            top_k,
        })
    }

    /// Update EMA verify latency for window size t (1..=DFLASH2_MAX_BLOCK), skipping the first
    /// call for each T so CUDA graph capture latency never poisons the cost model.
    pub fn record_verify_ms(&mut self, t: usize, ms: f64) {
        if (1..=DFLASH2_MAX_BLOCK).contains(&t) && ms > 0.0 {
            self.verify_ms_samples[t] = self.verify_ms_samples[t].saturating_add(1);
            if self.verify_ms_samples[t] <= 1 {
                return;
            }
            let cur = self.verify_ms_ema[t];
            self.verify_ms_ema[t] = if cur == 0.0 { ms } else { 0.7 * cur + 0.3 * ms };
        }
    }

    pub fn record_draft_ms(&mut self, ms: f64) {
        if ms > 0.0 {
            self.draft_ms_samples = self.draft_ms_samples.saturating_add(1);
            if self.draft_ms_samples <= 1 {
                return;
            }
            self.draft_ms_ema = 0.7 * self.draft_ms_ema + 0.3 * ms;
        }
    }

    /// Build a complete verify cost table for T=1..=DFLASH2_MAX_BLOCK using measured EMA entries
    /// and linear interpolation/extrapolation for unmeasured T values.
    pub fn estimate_verify_costs(
        &self,
        t1_hint_ms: f64,
        is_vram_tiered: bool,
    ) -> [f64; DFLASH2_MAX_BLOCK + 1] {
        let mut out = self.verify_ms_ema;
        let t1 = if out[1] > 0.0 {
            out[1]
        } else if t1_hint_ms > 0.0 {
            t1_hint_ms
        } else {
            6.7
        };
        out[1] = t1;
        let mut slope = if is_vram_tiered { 0.35 * t1 } else { 0.08 * t1 };
        for t in (2..=DFLASH2_MAX_BLOCK).rev() {
            if out[t] > 0.0 {
                slope = ((out[t] - t1) / ((t - 1) as f64)).max(0.02 * t1);
                break;
            }
        }
        for t in 2..=DFLASH2_MAX_BLOCK {
            if out[t] == 0.0 {
                out[t] = t1 + slope * ((t - 1) as f64);
            }
        }
        out
    }
}

/// Lossless speculative acceptance for a deterministic (greedy) drafter (q(d) = 1)
/// against any target distribution p at T > 0:
/// - Accept draft_tok with probability p[draft_tok].
/// - On reject, sample from p with p[draft_tok] = 0 renormalized by 1 - p[draft_tok].
///
/// Preserves the exact target distribution p for every token x.
pub fn speculative_accept_deterministic(
    p: &[f32],
    draft_tok: u32,
    rng_state: &mut u64,
) -> (bool, u32, f32) {
    let d = draft_tok as usize;
    let pd = p.get(d).copied().unwrap_or(0.0);
    let u = next_f32(rng_state);
    if u < pd {
        return (true, draft_tok, pd.max(1e-30).ln());
    }
    let rem = (1.0 - pd).max(0.0);
    if rem <= 1e-9 {
        return (true, draft_tok, pd.max(1e-30).ln());
    }
    let target_u = next_f32(rng_state) * rem;
    let mut acc = 0.0f32;
    let mut chosen = 0usize;
    for (i, &pi) in p.iter().enumerate() {
        if i == d || pi <= 0.0 {
            continue;
        }
        acc += pi;
        chosen = i;
        if acc >= target_u {
            break;
        }
    }
    let p_chosen = p.get(chosen).copied().unwrap_or(1e-30);
    (false, chosen as u32, p_chosen.max(1e-30).ln())
}

/// Sample draft tokens from the selector top-K candidate distribution at temperature T > 0.
/// Returns (sampled_token_ids[0..m], sparse_q_per_pos[0..m]) where each sparse_q sums to 1.0.
pub fn sample_draft_candidates(
    cand_ids: &[u32],
    cand_scores: &[f32],
    top_k: usize,
    temperature: f32,
    rng_state: &mut u64,
) -> (Vec<u32>, Vec<Vec<(u32, f32)>>) {
    let m = cand_ids.len().checked_div(top_k).unwrap_or(0);
    let inv_t = 1.0f32 / temperature.max(1e-4);
    let mut ids_out = Vec::with_capacity(m);
    let mut qs_out = Vec::with_capacity(m);
    for pos in 0..m {
        let id_row = &cand_ids[pos * top_k..(pos + 1) * top_k];
        let sc_row = &cand_scores[pos * top_k..(pos + 1) * top_k];
        let max_s = sc_row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut dist: Vec<(u32, f32)> = Vec::with_capacity(top_k);
        let mut sum = 0.0f32;
        for (&cid, &sc) in id_row.iter().zip(sc_row.iter()) {
            let w = ((sc - max_s) * inv_t).exp();
            if w > 0.0 && w.is_finite() {
                if let Some(entry) = dist.iter_mut().find(|(id, _)| *id == cid) {
                    entry.1 += w;
                } else {
                    dist.push((cid, w));
                }
                sum += w;
            }
        }
        if sum > 0.0 {
            let inv_sum = 1.0 / sum;
            for (_, pr) in &mut dist {
                *pr *= inv_sum;
            }
        } else if let Some(&first_id) = id_row.first() {
            dist.push((first_id, 1.0));
        }
        let u = next_f32(rng_state);
        let mut acc = 0.0f32;
        let mut chosen = dist.first().map(|&(id, _)| id).unwrap_or(0);
        for &(cid, pr) in &dist {
            acc += pr;
            chosen = cid;
            if acc >= u {
                break;
            }
        }
        ids_out.push(chosen);
        qs_out.push(dist);
    }
    (ids_out, qs_out)
}

/// Lossless Leviathan rejection sampling for a stochastic drafter with sparse proposal q:
/// - Accept draft_tok with probability min(1, p[draft_tok] / q[draft_tok]).
/// - On reject, sample from residual r(x) = max(0, p(x) - q(x)) / Z.
///
/// Preserves the exact target distribution p for every token x in the vocabulary.
pub fn speculative_accept_stochastic(
    p: &[f32],
    draft_tok: u32,
    q_sparse: &[(u32, f32)],
    rng_state: &mut u64,
) -> (bool, u32, f32) {
    let d = draft_tok as usize;
    let pd = p.get(d).copied().unwrap_or(0.0);
    let qd: f32 = q_sparse
        .iter()
        .filter(|&&(id, _)| id == draft_tok)
        .map(|&(_, pr)| pr)
        .sum();
    if qd <= 1e-12 {
        return speculative_accept_deterministic(p, draft_tok, rng_state);
    }
    if pd >= qd || next_f32(rng_state) * qd < pd {
        return (true, draft_tok, pd.max(1e-30).ln());
    }
    // Residual mass Z = sum_x max(0, p(x) - q(x)) = 1 - sum_{x in supp(q)} min(p(x), q(x)).
    let mut overlap = 0.0f32;
    for &(id, qi) in q_sparse {
        let pi = p.get(id as usize).copied().unwrap_or(0.0);
        overlap += pi.min(qi);
    }
    let z = (1.0 - overlap).max(0.0);
    if z <= 1e-9 {
        if pd > 0.0 {
            return (true, draft_tok, pd.max(1e-30).ln());
        }
        let (tok, lp) = crate::sampling::sample_from_probs(p, rng_state);
        return (false, tok, lp);
    }
    let target_u = next_f32(rng_state) * z;
    let mut acc = 0.0f32;
    let mut chosen = d;
    for (i, &pi) in p.iter().enumerate() {
        if pi <= 0.0 {
            continue;
        }
        let qi = q_sparse
            .iter()
            .find(|&&(id, _)| id as usize == i)
            .map(|&(_, pr)| pr)
            .unwrap_or(0.0);
        let r = pi - qi;
        if r <= 0.0 {
            continue;
        }
        acc += r;
        chosen = i;
        if acc >= target_u {
            break;
        }
    }
    let p_chosen = p.get(chosen).copied().unwrap_or(1e-30);
    (false, chosen as u32, p_chosen.max(1e-30).ln())
}

fn next_f32(state: &mut u64) -> f32 {
    let mut x = *state;
    if x == 0 {
        x = 0x9e3779b97f4a7c15;
    }
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    let r = x.wrapping_mul(0x2545f4914f6cdd1d);
    ((r >> 40) as f32) / ((1u32 << 24) as f32)
}

#[cfg(test)]
mod host_dflash_window_tests {
    use super::*;

    #[test]
    fn host_choose_verify_window_adapts_to_confidence() {
        let mut v = [0.0; DFLASH2_MAX_BLOCK + 1];
        for t in 1..=DFLASH2_MAX_BLOCK {
            v[t] = 6.7 + 4.2 * ((t - 1) as f64);
        }
        assert_eq!(choose_verify_window(&[0.02, 0.02, 0.02], 4, 2.5, &v), 1);
        assert_eq!(choose_verify_window(&[0.85, 0.02, 0.02], 4, 2.5, &v), 2);
        assert_eq!(choose_verify_window(&[0.98, 0.97, 0.96], 4, 2.5, &v), 4);
        assert_eq!(
            choose_verify_window(&[0.99, 0.98, 0.98, 0.97, 0.96, 0.96, 0.95], 8, 4.0, &v),
            8
        );
    }

    #[test]
    fn host_speculative_accept_stochastic_preserves_target_dist() {
        let p = [0.40f32, 0.25, 0.15, 0.10, 0.06, 0.04];
        // Sparse proposal supported on top-4 tokens
        let q_sparse = [(0u32, 0.45f32), (1, 0.30), (2, 0.15), (3, 0.10)];
        let mut rng = 0x1234_5678_9abc_def0u64;
        let n = 200_000usize;
        let mut counts = [0usize; 6];
        let mut acc_count = 0usize;
        for _ in 0..n {
            let u = next_f32(&mut rng);
            let mut acc = 0.0f32;
            let mut d = 0u32;
            for &(id, pr) in &q_sparse {
                acc += pr;
                d = id;
                if acc >= u {
                    break;
                }
            }
            let (accepted, tok, _) = speculative_accept_stochastic(&p, d, &q_sparse, &mut rng);
            if accepted {
                acc_count += 1;
            }
            counts[tok as usize] += 1;
        }
        for (i, &pi) in p.iter().enumerate() {
            let emp = (counts[i] as f32) / (n as f32);
            assert!(
                (emp - pi).abs() < 0.005,
                "token {i}: empirical {emp:.4} vs target {pi:.4}"
            );
        }
        // Expected acceptance rate = sum min(p, q) = 0.40 + 0.25 + 0.15 + 0.10 = 0.90 (vs 0.40 deterministic)
        let acc_rate = (acc_count as f32) / (n as f32);
        assert!(acc_rate > 0.88 && acc_rate < 0.92, "acc_rate={acc_rate:.4}");
    }
}
