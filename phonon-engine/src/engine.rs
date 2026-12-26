//! Full Qwen4-35B-A3B-NVFP4 forward pass and greedy decode loop (v0.2.0).

use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use phonon_codecs::bf16_to_f32;
use phonon_kernels::DeviceBuf;

use crate::constraint::TokenConstraint;
use crate::dense::{
    ChainWorkspace, DenseMat, HcWorkspace, LinearWorkspace, bf16_slice_to_f32, hc_combine_cpu,
    hc_mix_cpu, linear_bf16_cpu, linear_bf16_gpu_dev, shared_expert_gate_up_silu_sgate_mat_dev,
    sigmoid, silu_and_mul_cpu,
};
use crate::dflash2::{
    DFLASH2_COOLDOWN_INIT, DFLASH2_COOLDOWN_MAX, DFLASH2_COOLDOWN_WARM_TAPS, DFLASH2_DEFAULT_BLOCK,
    DFLASH2_INITIAL_MIN_AL, DFLASH2_MAX_BLOCK, DFLASH2_MIN_BLOCK, DFlash2Runtime, DFlash2Stats,
    DFlash2WeightsGpu, SoloDFlashState, choose_verify_window, sample_draft_candidates,
    speculative_accept_stochastic,
};
use crate::expert_pool::ExpertPool;
use crate::gdn::{
    GdnConfig, GdnGpuWorkspace, GdnState, GdnStateGpu, GdnWeights, GdnWeightsGpu, gdn_core_seq,
};
use crate::hooks::HookBus;
use crate::kv::{KvCache, KvCacheGpu};
use crate::loader::{EngineWeights, KvMode, PlacementOpts};
use crate::moe::{ExpertProjView, eval_w4a4_expert, topk_softmax};
use crate::moe_gpu::{ExpertSlotLayout, MoeWorkspace};
use crate::ple::{
    NgramStore, PleConvStateGpu, PleState, PleWeightsGpu, compute_ngram_ids, ple_dilated_conv_seq,
    ple_gate_cpu,
};
use crate::prefix_cache::{
    CacheBuf, KvLayerSpec, NodeId, RadixPrefixCache, RecurrentSnap, capture_kv_slice_async,
    prefix_restorable, restore_kv_slice_async,
};
pub use crate::prefix_cache::{PrefixCacheMode, PrefixCacheStats, common_prefix_len};
use crate::qsa::{QsaConfig, QsaGpuWorkspace, QsaWeightsGpu, qsa_core_forward};
use crate::registry::{LayerKind, Registry};
use crate::sampling::{logits_to_top_p_probs, sample_from_probs};
use crate::tiering::{
    ExpertProfile, MIB, ModelMemDims, NgramMode, SystemMemoryProbe, TierOpts, TierPlan,
    check_pre_dense_vram, kv_vram_budget_bytes, plan_tiers,
};
use crate::tokenizer::Tok;
use crate::{EngineError, EngineResult};

/// Engine construction options.
#[derive(Debug, Clone)]
pub struct EngineOpts {
    pub kv_mode: KvMode,
    pub max_seq_len: usize,
    pub mlock_host: bool,
    pub upload_dense_to_vram: bool,
    pub tier: TierOpts,
    /// Maximum concurrent sequences for continuous batching (1..=16, default 1).
    pub max_running: usize,
    /// DFlash 2 speculative decoding: None = auto (on when pack has drafter), Some(true) = force on, Some(false) = off.
    pub dflash: Option<bool>,
    /// DFlash 2 block size (4..=8, default 4).
    pub dflash_block: usize,
}

impl Default for EngineOpts {
    fn default() -> Self {
        Self {
            kv_mode: KvMode::Nvfp4,
            max_seq_len: 8192,
            mlock_host: false,
            upload_dense_to_vram: phonon_kernels::has_cuda(),
            tier: TierOpts::from_env().unwrap_or_default(),
            max_running: 1,
            dflash: None,
            dflash_block: DFLASH2_DEFAULT_BLOCK,
        }
    }
}

/// Realized 3-tier memory residency summary exposed for benchmarking and diagnostics.
#[derive(Debug, Clone, Copy)]
pub struct ResidencyStats {
    pub vram_experts: usize,
    pub ram_experts: usize,
    pub ssd_experts: usize,
    pub total_experts: usize,
    pub vram_expert_bytes: usize,
    pub ram_expert_bytes: usize,
    pub ngram_mode: NgramMode,
    pub vram_reserve_bytes: usize,
    pub dflash_active: bool,
    pub dflash_vram_bytes: usize,
    pub dflash_block: usize,
}

impl ResidencyStats {
    pub fn format_residency(&self) -> String {
        let tot = self.total_experts.max(1) as f64;
        let vp = 100.0 * self.vram_experts as f64 / tot;
        let rp = 100.0 * self.ram_experts as f64 / tot;
        let sp = 100.0 * self.ssd_experts as f64 / tot;
        let spec_part = if self.dflash_active {
            format!(
                ", dflash2(b={})={:.0} MiB VRAM",
                self.dflash_block,
                self.dflash_vram_bytes as f64 / (1024.0 * 1024.0)
            )
        } else {
            String::new()
        };
        format!(
            "{vp:.1}% VRAM / {rp:.1}% pinned RAM / {sp:.1}% SSD (ngram={}{spec_part})",
            self.ngram_mode.as_str()
        )
    }
}

/// Optional stochastic sampling options (PLAN.md §6 sampled benchmark run).
#[derive(Debug, Clone)]
pub struct SamplingOpts {
    pub temperature: f32,
    pub top_p: f32,
    pub seed: u64,
    /// Extra sampler controls (top_k, min_p, penalties, logit_bias). Default = no effect.
    pub controls: crate::sampling::SamplerControls,
}

impl SamplingOpts {
    pub fn new(temperature: f32, top_p: f32, seed: u64) -> Self {
        Self {
            temperature,
            top_p,
            seed,
            controls: crate::sampling::SamplerControls::default(),
        }
    }

    /// True when the extra controls change the output.
    pub fn has_controls(&self) -> bool {
        !self.controls.is_default()
    }

    /// True when this request samples (temperature > 0). Temperature 0 with controls is
    /// greedy over the adjusted logits.
    pub fn is_stochastic(&self) -> bool {
        self.temperature > 0.0
    }
}

/// Generation options.
#[derive(Debug, Clone)]
pub struct GenerateOpts {
    pub max_tokens: usize,
    pub stop_on_eos: bool,
    pub record_routed_experts: bool,
    pub sampling: Option<SamplingOpts>,
}

impl Default for GenerateOpts {
    fn default() -> Self {
        Self {
            max_tokens: 64,
            stop_on_eos: false,
            record_routed_experts: false,
            sampling: None,
        }
    }
}

/// Output of one `Engine::generate` call.
#[derive(Debug, Clone)]
pub struct Generation {
    pub token_ids: Vec<u32>,
    /// Rank-1 log-probability at each generated step.
    pub logprobs: Vec<f32>,
    /// Top-5 `(token_id, logprob)` at each generated step.
    pub top5: Vec<Vec<(u32, f32)>>,
    /// Routed top-8 expert IDs per processed token per layer: `[prompt_len + steps - 1][40][8]`.
    pub routed_experts: Vec<Vec<Vec<u32>>>,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub dflash_stats: Option<DFlash2Stats>,
}

// Cached dense weight: either resident BF16 in VRAM or raw mmap bytes (fallback).
// DenseMat is defined in crate::dense.

enum ForwardOut {
    Logits(Vec<f32>),
    GreedyTop5(u32, f32, Vec<(u32, f32)>),
    VerifyGreedy(Vec<(u32, f32, Vec<(u32, f32)>)>),
    VerifyLogits(Vec<Vec<f32>>),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ChainOutMode {
    LastToken {
        fast_greedy: bool,
    },
    DFlashVerify {
        fast_greedy: bool,
    },
    /// Non-final prefill chunk: advance all sequence state but skip the final mixer,
    /// lm_head, and logits D2H (their output would be discarded).
    SkipLogits,
}

/// Length of the common token prefix of two sequences.
/// Split prompt_ids[start..] into prefill chunks on the global chunk grid: after a restore
/// at an unaligned boundary the first chunk only runs up to the next chunk multiple.
fn prefill_spans(prompt_ids: &[u32], start: usize, chunk: usize) -> Vec<&[u32]> {
    let mut out = Vec::new();
    let mut a = start;
    while a < prompt_ids.len() {
        let b = ((a / chunk + 1) * chunk).min(prompt_ids.len());
        out.push(&prompt_ids[a..b]);
        a = b;
    }
    out
}

fn env_flag(name: &str, default: bool) -> bool {
    match std::env::var(name).ok().as_deref() {
        Some("0" | "off" | "false") => false,
        Some("1" | "on" | "true") => true,
        _ => default,
    }
}

fn prefix_trace() -> bool {
    env_flag("PHONON_PREFIX_TRACE", false)
}

/// Per-sequence mutable state (KV cache, GDN recurrent state, PLE conv state, cursor).
pub struct SeqSlot {
    pub(crate) gdn_states: Vec<Option<GdnState>>,
    pub(crate) kv_caches: Vec<Option<KvCache>>,
    pub(crate) gdn_states_gpu: Vec<Option<GdnStateGpu>>,
    pub(crate) kv_caches_gpu: Vec<Option<KvCacheGpu>>,
    pub(crate) ple_state: PleState,
    pub(crate) ple_state_gpu: Option<PleConvStateGpu>,
    pub(crate) pos_cursor: usize,
    /// Per-slot CUDA graph execs for T=1 decode (all 40 layers: GDN + QSA).
    pub(crate) decode_gdn_pre_router: Vec<Option<phonon_kernels::CudaGraphExec>>,
    /// Per-slot CUDA graph execs for T=4 DFlash verify (all 40 layers: GDN + QSA).
    pub(crate) verify_pre_router: HashMap<usize, Vec<Option<phonon_kernels::CudaGraphExec>>>,
    /// Full-model CUDA graphs keyed by (is_dflash_verify, fast_greedy, t) -> (exec, end_cur_is_a).
    pub(crate) full_decode_graphs:
        HashMap<(bool, bool, usize), (phonon_kernels::CudaGraphExec, bool)>,
}

struct MacroPrefillWorkspace {
    #[allow(dead_code)]
    max_tokens: usize,
    hidden_f32_dev: phonon_kernels::DeviceBuf, // [max_tokens, hc * h] FP32
    mlp_in_dev: phonon_kernels::DeviceBuf,     // [max_tokens, h] FP32
    moe_out_dev: phonon_kernels::DeviceBuf,    // [max_tokens, h] FP32 / fixed-point i32
    mlp_inj_dev: phonon_kernels::DeviceBuf, // [max_tokens, hc] FP32 precomputed MLP HC inject weights
}

impl MacroPrefillWorkspace {
    fn new(max_tokens: usize, hc: usize, h: usize) -> EngineResult<Self> {
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        let hidden_f32_dev =
            phonon_kernels::alloc_bytes(max_tokens * hc * h * 4).map_err(map_err)?;
        let mlp_in_dev = phonon_kernels::alloc_bytes(max_tokens * h * 4).map_err(map_err)?;
        let moe_out_dev = phonon_kernels::alloc_bytes(max_tokens * h * 4).map_err(map_err)?;
        let mlp_inj_dev = phonon_kernels::alloc_bytes(max_tokens * hc * 4).map_err(map_err)?;
        Ok(Self {
            max_tokens,
            hidden_f32_dev,
            mlp_in_dev,
            moe_out_dev,
            mlp_inj_dev,
        })
    }

    fn bytes_for(max_tokens: usize, hc: usize, h: usize) -> usize {
        max_tokens * ((hc + 2) * h + hc) * 4
    }
}

/// Loaded Qwen4-35B-A3B-NVFP4 inference engine.
pub struct Engine {
    reg: Registry,
    weights: EngineWeights,
    tok: Option<Tok>,
    opts: EngineOpts,
    /// Resident VRAM BF16 matrices for 2D projections (excluding embed_tokens).
    vram_mats: HashMap<String, DenseMat>,
    /// Pre-decoded f32 1D / small weights (norms, biases, conv1d, A_log, dt_bias, HC weights).
    f32_weights: HashMap<String, Vec<f32>>,
    /// Per-sequence slots (length == opts.max_running).
    slots: Vec<SeqSlot>,
    gdn_weights_gpu: Vec<Option<GdnWeightsGpu>>,
    gdn_ws: Option<GdnGpuWorkspace>,
    qsa_weights_gpu: Vec<Option<QsaWeightsGpu>>,
    qsa_ws: Option<QsaGpuWorkspace>,
    ple_weights_gpu: Option<PleWeightsGpu>,
    chain_ws: Option<ChainWorkspace>,
    macro_max_tokens: usize,
    moe_ws: Option<MoeWorkspace>,
    hc_ws: Option<HcWorkspace>,
    linear_ws: Option<std::cell::RefCell<LinearWorkspace>>,
    expert_pool: Option<ExpertPool>,
    ngram_store: NgramStore,
    tier_plan: TierPlan,
    observed_profile: ExpertProfile,
    prefill_chunk: usize,
    /// Optional progress sink: prompt tokens prefilled so far (bumped once per chunk).
    prefill_progress: Option<std::sync::Arc<std::sync::atomic::AtomicUsize>>,
    /// Optional cancellation flag checked between prefill chunks.
    cancel_flag: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    /// Sampler state (options + penalty history) of the request currently decoding in
    /// each slot. Only consulted when a request sets extra sampler controls.
    slot_samplers: Vec<SamplerCtx>,
    last_chain_cur_is_a: bool,
    dflash: Option<DFlash2Runtime>,
    dflash_last_captured_len: usize,
    dflash_last_captured_end_pos: usize,
    dflash_last_captured_slot: Option<usize>,
    /// Rolling steady-state T=1 decode step wall-clock time (ms) measured on this engine.
    dflash_t1_ms_ema: f64,
    /// Number of T=1 decode steps timed so far (first 2 skipped to avoid CUDA-graph capture noise).
    dflash_t1_samples: usize,
    /// Prompt-prefix cache (slot 0, solo generation path).
    prefix_cache: RadixPrefixCache,
    prefix_cache_mode: PrefixCacheMode,
    /// Tokens served from the prefix cache by the most recent solo generation.
    prefix_hit: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    prefix_last_usable: bool,
}

impl Engine {
    /// Report prefill progress (tokens done) into the counter after each prefill chunk.
    pub fn set_prefill_progress(
        &mut self,
        counter: Option<std::sync::Arc<std::sync::atomic::AtomicUsize>>,
    ) {
        self.prefill_progress = counter;
    }

    pub fn set_cancel_flag(&mut self, flag: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>) {
        self.cancel_flag = flag;
    }

    /// Record an emitted token in the penalty history of the request in the given slot.
    pub fn push_slot_sampler_token(&mut self, slot_id: usize, token: u32) {
        self.slot_sampler_push(slot_id, token);
    }

    /// Sample a batched-scheduler step output with the sampler state of the request in
    /// the given slot (extra controls and penalty history), recording logprobs if asked.
    pub fn sample_slot_step_out(
        &self,
        slot_id: usize,
        out: StepOut,
        rng_state: &mut u64,
    ) -> (u32, f32) {
        self.sample_slot_step_out_constrained(slot_id, out, rng_state, None)
    }

    /// Sample a batched-scheduler step output with both the slot's sampler state and an
    /// optional token constraint (e.g. JSON schema), recording logprobs if asked.
    pub fn sample_slot_step_out_constrained(
        &self,
        slot_id: usize,
        out: StepOut,
        rng_state: &mut u64,
        constraint: Option<&mut (dyn TokenConstraint + '_)>,
    ) -> (u32, f32) {
        let sc = self.slot_sampler(slot_id);
        let sampling = sc.sampling.clone();
        Self::sample_step_out_with_constrained(out, sampling, Some(&sc), rng_state, constraint)
    }

    /// Start tracking sampler state for a request in the given slot (prompt = penalty history start).
    pub fn begin_slot_sampler(
        &mut self,
        slot_id: usize,
        sampling: Option<SamplingOpts>,
        prompt_ids: &[u32],
    ) {
        if self.slot_samplers.len() < self.slots.len() {
            self.slot_samplers
                .resize(self.slots.len(), SamplerCtx::default());
        }
        if slot_id < self.slot_samplers.len() {
            self.slot_samplers[slot_id] = SamplerCtx::new(sampling, prompt_ids);
        }
    }

    fn slot_sampler(&self, slot_id: usize) -> SamplerCtx {
        self.slot_samplers.get(slot_id).cloned().unwrap_or_default()
    }

    fn slot_sampler_push(&mut self, slot_id: usize, token: u32) {
        if let Some(sc) = self.slot_samplers.get_mut(slot_id) {
            sc.push(token);
        }
    }

    /// Load pack + optional tokenizer and upload resident dense weights to VRAM.
    pub fn load(
        pack_path: &Path,
        tokenizer_dir: Option<&Path>,
        opts: EngineOpts,
    ) -> EngineResult<Self> {
        let t_dbg = Instant::now();
        let dbg = std::env::var("PHONON_STARTUP_TIMING").ok().as_deref() == Some("1");
        macro_rules! dbg_mark {
            ($name:expr) => {
                if dbg {
                    eprintln!(
                        "load timing: {} at {:.1} ms",
                        $name,
                        t_dbg.elapsed().as_secs_f64() * 1000.0
                    );
                }
            };
        }
        let reg = Registry::build();
        let placement = PlacementOpts {
            kv_mode: opts.kv_mode,
            mlock_host: opts.mlock_host,
        };
        let weights = EngineWeights::open(pack_path, &placement)?;
        dbg_mark!("pack open");
        weights.advise_willneed_section("dense");
        weights.advise_willneed_section("drafter");
        // Load the tokenizer on a background thread; it is only needed once the
        // engine is built (and by the optional --calibrate pass), so its parse
        // overlaps weight upload and expert loading.
        let tok_loader = tokenizer_dir.map(|dir| {
            let dir = dir.to_path_buf();
            std::thread::Builder::new()
                .name("phonon-tokenizer-load".into())
                .spawn(move || Tok::load(&dir))
        });
        let tok_loader = match tok_loader {
            Some(Ok(h)) => Some(Ok(h)),
            // Could not spawn: load inline later.
            Some(Err(_)) => Some(Err(tokenizer_dir.unwrap().to_path_buf())),
            None => None,
        };

        if opts.max_running == 0 || opts.max_running > 16 {
            return Err(EngineError::Invalid(format!(
                "--max-running must be between 1 and 16 (got {})",
                opts.max_running
            )));
        }
        let max_running = opts.max_running;

        let qsa_cfg_pre = QsaConfig::qwen4_default();
        let num_qsa_layers = reg
            .layers
            .iter()
            .filter(|l| l.kind == LayerKind::Qsa)
            .count();
        let num_gdn_layers = reg
            .layers
            .iter()
            .filter(|l| l.kind == LayerKind::Gdn)
            .count();
        let kv_budget = kv_vram_budget_bytes(
            num_qsa_layers,
            qsa_cfg_pre.num_kv_heads,
            qsa_cfg_pre.head_dim,
            opts.max_seq_len,
            opts.kv_mode,
        );
        let gdn_per_slot_bytes = num_gdn_layers * (8192 * 3 + 32 * 128 * 128) * 4;
        let ple_per_slot_bytes = (reg.dims.hc_count * reg.dims.hidden_size)
            * ((reg.dims.ple_conv_kernel_size - 1) * reg.dims.ngram_size)
            * 4;
        let per_slot_state_bytes = gdn_per_slot_bytes + ple_per_slot_bytes;
        let per_slot_total_bytes = kv_budget + per_slot_state_bytes;
        let total_kv_budget = kv_budget * max_running;
        let layout_pre =
            ExpertSlotLayout::for_dims(reg.dims.hidden_size, reg.dims.moe_intermediate_size);

        // Pre-dense VRAM check: ensure dense BF16 (~4.48 GiB) + slots + reserve + 1024-expert floor fit.
        if opts.upload_dense_to_vram
            && phonon_kernels::has_cuda()
            && let Ok((pre_free, pre_total)) = phonon_kernels::mem_get_info()
        {
            if max_running > 1 {
                let effective_total = opts.tier.max_vram_mib.map(|m| m * MIB).unwrap_or(pre_total);
                let ws_est_mib = if effective_total / MIB >= 14 * 1024 {
                    720
                } else {
                    290
                };
                let base_est = (4586 + ws_est_mib + 260) * MIB;
                let reserve = opts.tier.vram_reserve_mib * MIB;
                let avail = if opts.tier.max_vram_mib.is_some() {
                    effective_total.saturating_sub(base_est + reserve)
                } else {
                    pre_free.saturating_sub(base_est + reserve)
                };
                let min_experts = 1024usize;
                let experts_for = |n: usize| -> usize {
                    avail.saturating_sub(n * per_slot_total_bytes) / layout_pre.stride_bytes
                };
                if experts_for(max_running) < min_experts {
                    let max_fit = (1..max_running)
                        .rev()
                        .find(|&n| experts_for(n) >= min_experts)
                        .unwrap_or(1);
                    return Err(EngineError::Invalid(format!(
                        "--max-running {max_running} at --context {} needs {:.1} MiB/slot ({:.1} MiB total), leaving only {} VRAM experts (< {min_experts} floor with {} MiB reserve on {:.2} GiB VRAM); largest --max-running that fits is {max_fit} (or lower --context)",
                        opts.max_seq_len,
                        per_slot_total_bytes as f64 / MIB as f64,
                        (max_running * per_slot_total_bytes) as f64 / MIB as f64,
                        experts_for(max_running),
                        opts.tier.vram_reserve_mib,
                        effective_total as f64 / (1024.0 * 1024.0 * 1024.0),
                    )));
                }
            }
            check_pre_dense_vram(
                pre_free,
                4586 * MIB,
                total_kv_budget + per_slot_state_bytes * max_running.saturating_sub(1),
                &opts.tier,
            )?;
        }

        // Start the pinned expert arena allocation in the background so it overlaps
        // dense upload, drafter setup and tier planning. Skipped unless the arena
        // size can be predicted safely (see PinnedArenaPrealloc).
        let pinned_prealloc = crate::expert_pool::PinnedArenaPrealloc::start_if_predictable(
            &weights,
            &layout_pre,
            &ModelMemDims {
                num_layers: reg.dims.num_layers,
                experts_per_layer: reg.dims.num_experts,
                expert_stride_bytes: layout_pre.stride_bytes,
                kv_vram_budget_bytes: total_kv_budget,
                host_baseline_bytes: 1350 * MIB,
                ngram_section_bytes: weights.ngram_section_bytes(),
            },
            &opts.tier,
            opts.upload_dense_to_vram,
        );

        let mut vram_mats = HashMap::new();
        let mut f32_weights = HashMap::new();
        let mut dense_vram_bytes = 0usize;
        dbg_mark!("prealloc start");

        // Pre-decode small 1D/HC/conv weights to f32, and upload large 2D BF16 projections to VRAM.
        for name in reg.all_named_tensors() {
            if name == reg.embed_tokens || name.contains(".ngram_embedding.shard_") {
                continue;
            }
            let (rec, bytes) = weights.tensor_bytes(name)?;
            let is_hc_inject = name.ends_with("block_inject_weight.weight");
            let is_hc = name.contains("hyper_connection");
            let use_gpu_hc =
                (is_hc || is_hc_inject) && opts.upload_dense_to_vram && phonon_kernels::has_cuda();
            let is_small_f32 = (!use_gpu_hc)
                && (rec.shape.len() <= 1
                    || name.ends_with(".conv1d.weight")
                    || is_hc
                    || is_hc_inject);
            if is_small_f32 {
                let decoded = match rec.codec {
                    phonon_core::CODEC_INT8_ROW => {
                        phonon_codecs::dequant_int8_row(bytes, rec.shape[0], rec.shape[1])
                    }
                    phonon_core::CODEC_FP8_E4M3_ROW => {
                        phonon_codecs::dequant_fp8_row(bytes, rec.shape[0], rec.shape[1])
                    }
                    _ => bf16_slice_to_f32(bytes),
                };
                f32_weights.insert(name.to_string(), decoded);
            } else if opts.upload_dense_to_vram && phonon_kernels::has_cuda() {
                let buf = phonon_kernels::upload_bytes(bytes)
                    .map_err(|e| EngineError::Cuda(format!("upload {name}: {e}")))?;
                dense_vram_bytes += bytes.len();
                let mat = match rec.codec {
                    phonon_core::CODEC_INT8_ROW => DenseMat::VramInt8Row {
                        buf,
                        scales_off: phonon_codecs::int8_row_scales_offset(
                            rec.shape[0],
                            rec.shape[1],
                        ),
                    },
                    phonon_core::CODEC_FP8_E4M3_ROW => DenseMat::VramFp8Row {
                        buf,
                        scales_off: phonon_codecs::fp8_row_scales_offset(
                            rec.shape[0],
                            rec.shape[1],
                        ),
                    },
                    _ => DenseMat::Vram(buf),
                };
                vram_mats.insert(name.to_string(), mat);
            } else {
                vram_mats.insert(name.to_string(), DenseMat::HostOnly);
            }
        }

        let gdn_cfg = GdnConfig::qwen4_default();
        let qsa_cfg = QsaConfig::qwen4_default();
        let use_gpu_attn = opts.upload_dense_to_vram && phonon_kernels::has_cuda();
        let mut gdn_weights_gpu = Vec::with_capacity(reg.dims.num_layers);
        let mut qsa_weights_gpu = Vec::with_capacity(reg.dims.num_layers);
        let prefill_chunk = if let Ok(v) = std::env::var("PHONON_PREFILL_CHUNK") {
            v.parse::<usize>().unwrap_or(1024).clamp(64, 2048)
        } else if use_gpu_attn {
            let (_, vram_total_init) = phonon_kernels::mem_get_info().unwrap_or((0, 0));
            let effective_vram_mib = opts.tier.max_vram_mib.unwrap_or(vram_total_init / MIB);
            if effective_vram_mib >= 14 * 1024 {
                2048
            } else {
                1024
            }
        } else {
            1024
        };
        let gdn_ws = if use_gpu_attn {
            Some(GdnGpuWorkspace::new(gdn_cfg, prefill_chunk)?)
        } else {
            None
        };
        let qsa_ws = if use_gpu_attn {
            Some(QsaGpuWorkspace::new(qsa_cfg, prefill_chunk)?)
        } else {
            None
        };
        let mut attn_vram_bytes = 0usize;

        for l in &reg.layers {
            match l.kind {
                LayerKind::Gdn => {
                    if use_gpu_attn {
                        let g = l.gdn.as_ref().unwrap();
                        let gw_host = GdnWeights {
                            conv1d_weight: f32_weights.get(&g.conv1d_weight).unwrap(),
                            a_log: f32_weights.get(&g.a_log).unwrap(),
                            dt_bias: f32_weights.get(&g.dt_bias).unwrap(),
                            norm_weight: f32_weights.get(&g.norm_weight).unwrap(),
                        };
                        let gw = GdnWeightsGpu::upload(&gw_host)?;
                        gdn_weights_gpu.push(Some(gw));
                        qsa_weights_gpu.push(None);
                    } else {
                        gdn_weights_gpu.push(None);
                        qsa_weights_gpu.push(None);
                    }
                }
                LayerKind::Qsa => {
                    if use_gpu_attn {
                        let q = l.qsa.as_ref().unwrap();
                        let qw = match (
                            f32_weights.get(&q.indexer_q_layernorm),
                            f32_weights.get(&q.indexer_k_layernorm),
                        ) {
                            (Some(iq), Some(ik)) => QsaWeightsGpu::upload_with_indexer(
                                f32_weights.get(&q.q_norm).unwrap(),
                                f32_weights.get(&q.k_norm).unwrap(),
                                iq,
                                ik,
                            )?,
                            _ => QsaWeightsGpu::upload(
                                f32_weights.get(&q.q_norm).unwrap(),
                                f32_weights.get(&q.k_norm).unwrap(),
                            )?,
                        };
                        gdn_weights_gpu.push(None);
                        qsa_weights_gpu.push(Some(qw));
                    } else {
                        gdn_weights_gpu.push(None);
                        qsa_weights_gpu.push(None);
                    }
                }
            }
        }

        let moe_ws = if opts.upload_dense_to_vram && phonon_kernels::has_cuda() {
            Some(MoeWorkspace::new(
                reg.dims.hidden_size,
                reg.dims.moe_intermediate_size,
                reg.dims.num_experts_per_tok,
                prefill_chunk,
                16, // slot_experts (2 slots x 16 experts = 54 MiB VRAM + 54 MiB pinned)
            )?)
        } else {
            None
        };

        let hc_ws = if opts.upload_dense_to_vram && phonon_kernels::has_cuda() {
            Some(HcWorkspace::new(
                reg.dims.hc_count,
                reg.dims.hidden_size,
                reg.dims.hc_lowrank,
                prefill_chunk,
            )?)
        } else {
            None
        };

        let linear_ws = if opts.upload_dense_to_vram && phonon_kernels::has_cuda() {
            Some(std::cell::RefCell::new(LinearWorkspace::new(
                64 * reg.dims.hidden_size * 4,
                (reg.dims.vocab_size * 4).max(64 * 8192 * 4),
            )?))
        } else {
            None
        };

        let chain_ws = if opts.upload_dense_to_vram && phonon_kernels::has_cuda() {
            let mut ws = ChainWorkspace::new(
                prefill_chunk,
                reg.dims.hc_count,
                reg.dims.hidden_size,
                reg.dims.num_experts,
                reg.dims.num_experts_per_tok,
                reg.dims.shared_expert_intermediate_size,
                reg.dims.vocab_size,
            )?;
            if opts.max_running > 1 {
                ws.alloc_batch_buffers(opts.max_running, reg.dims.vocab_size)?;
            }
            Some(ws)
        } else {
            None
        };

        let macro_max_tokens = if chain_ws.is_some() {
            let default_macro = if prefill_chunk >= 2048 { 8192 } else { 2048 };
            let macro_max = std::env::var("PHONON_MACRO_CHUNK")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(default_macro);
            if macro_max > prefill_chunk {
                macro_max
            } else {
                0
            }
        } else {
            0
        };
        // MacroPrefillWorkspace is allocated ephemerally during multi-chunk prefill and freed
        // before decode starts, so it consumes 0 MiB of persistent VRAM from the expert pool.
        let macro_ws_mib = 0usize;

        let layout =
            ExpertSlotLayout::for_dims(reg.dims.hidden_size, reg.dims.moe_intermediate_size);
        let ple_layer = reg
            .layers
            .iter()
            .find_map(|l| l.ple.as_ref())
            .ok_or_else(|| EngineError::Invalid("missing PLE layer in registry".into()))?;
        let ple_weights_gpu = if chain_ws.is_some() {
            Some(PleWeightsGpu::new(
                f32_weights.get(&ple_layer.norm_key).unwrap(),
                f32_weights.get(&ple_layer.norm_query).unwrap(),
                f32_weights.get(&ple_layer.norm_conv).unwrap(),
                f32_weights.get(&ple_layer.conv1d_weight).unwrap(),
            )?)
        } else {
            None
        };

        // Exact post-workspace VRAM floor check for --max-running > 1 before allocating slots.
        if max_running > 1 && use_gpu_attn {
            let (pre_free, pre_total) = phonon_kernels::mem_get_info()
                .map_err(|e| EngineError::Cuda(format!("cudaMemGetInfo: {e}")))?;
            let effective_total = opts.tier.max_vram_mib.map(|m| m * MIB).unwrap_or(pre_total);
            let reserve = opts.tier.vram_reserve_mib * MIB;
            let ws_mib_pre = (if prefill_chunk > 1024 { 720 } else { 290 }) + macro_ws_mib;
            let base_without_slots = dense_vram_bytes + (ws_mib_pre + 260) * MIB;
            let avail = if opts.tier.max_vram_mib.is_some() {
                effective_total.saturating_sub(base_without_slots + reserve)
            } else {
                pre_free.saturating_sub(reserve)
            };
            let min_experts = 1024usize;
            let experts_for = |n: usize| -> usize {
                avail.saturating_sub(n * per_slot_total_bytes) / layout.stride_bytes
            };
            if experts_for(max_running) < min_experts {
                let max_fit = (1..max_running)
                    .rev()
                    .find(|&n| experts_for(n) >= min_experts)
                    .unwrap_or(1);
                return Err(EngineError::Invalid(format!(
                    "--max-running {max_running} at --context {} needs {:.1} MiB/slot ({:.1} MiB total), leaving only {} VRAM experts (< {min_experts} floor with {} MiB reserve on {:.2} GiB VRAM); largest --max-running that fits is {max_fit} (or lower --context)",
                    opts.max_seq_len,
                    per_slot_total_bytes as f64 / MIB as f64,
                    (max_running * per_slot_total_bytes) as f64 / MIB as f64,
                    experts_for(max_running),
                    opts.tier.vram_reserve_mib,
                    effective_total as f64 / (1024.0 * 1024.0 * 1024.0),
                )));
            }
        }

        // Allocate per-sequence GDN and PLE states for all max_running slots BEFORE mem_get_info().
        let mut slots: Vec<SeqSlot> = Vec::with_capacity(max_running);
        for _ in 0..max_running {
            let mut gdn_states = Vec::with_capacity(reg.dims.num_layers);
            let mut kv_caches = Vec::with_capacity(reg.dims.num_layers);
            let mut gdn_states_gpu = Vec::with_capacity(reg.dims.num_layers);
            for l in &reg.layers {
                match l.kind {
                    LayerKind::Gdn => {
                        if use_gpu_attn {
                            let st = GdnStateGpu::new(gdn_cfg, &gdn_ws.as_ref().unwrap().stream)?;
                            attn_vram_bytes += (8192 * 3 + 32 * 128 * 128) * 4;
                            gdn_states.push(None);
                            kv_caches.push(None);
                            gdn_states_gpu.push(Some(st));
                        } else {
                            gdn_states.push(Some(GdnState::new(GdnConfig::qwen4_default())));
                            kv_caches.push(None);
                            gdn_states_gpu.push(None);
                        }
                    }
                    LayerKind::Qsa => {
                        if use_gpu_attn {
                            gdn_states.push(None);
                            kv_caches.push(None);
                            gdn_states_gpu.push(None);
                        } else {
                            gdn_states.push(None);
                            kv_caches.push(Some(KvCache::new(
                                opts.kv_mode,
                                qsa_cfg.num_kv_heads,
                                qsa_cfg.head_dim,
                                opts.max_seq_len,
                                qsa_cfg.indexer_compress_ratio,
                                qsa_cfg.indexer_head_dim,
                            )));
                            gdn_states_gpu.push(None);
                        }
                    }
                }
            }
            let ple_state = PleState::new(
                reg.dims.hc_count * reg.dims.hidden_size,
                reg.dims.ple_conv_kernel_size,
                reg.dims.ngram_size,
                reg.dims.eos_token_id,
            );
            let ple_state_gpu = if let Some(ref cws) = chain_ws {
                let pg = PleConvStateGpu::new(
                    reg.dims.hc_count * reg.dims.hidden_size,
                    reg.dims.ple_conv_kernel_size,
                    reg.dims.ngram_size,
                    &cws.stream,
                )?;
                attn_vram_bytes += pg.conv_state.len_bytes();
                Some(pg)
            } else {
                None
            };
            slots.push(SeqSlot {
                gdn_states,
                kv_caches,
                gdn_states_gpu,
                kv_caches_gpu: Vec::with_capacity(reg.dims.num_layers),
                ple_state,
                ple_state_gpu,
                pos_cursor: 0,
                decode_gdn_pre_router: Vec::new(),
                verify_pre_router: HashMap::new(),
                full_decode_graphs: HashMap::new(),
            });
        }
        if let Some(ref ws) = gdn_ws {
            phonon_kernels::stream_sync(&ws.stream)
                .map_err(|e| EngineError::Cuda(e.to_string()))?;
        }
        if let Some(ref cws) = chain_ws {
            phonon_kernels::stream_sync(&cws.stream)
                .map_err(|e| EngineError::Cuda(e.to_string()))?;
        }

        dbg_mark!("dense+attn uploaded");
        let ngram_info = weights
            .ngram_info()
            .ok_or_else(|| EngineError::Invalid("missing ngram header info".into()))?
            .clone();
        let shard_rows = ngram_info.shard_shape[0];
        let head_dim = ngram_info.shard_shape[1];

        let dims = ModelMemDims {
            num_layers: reg.dims.num_layers,
            experts_per_layer: reg.dims.num_experts,
            expert_stride_bytes: layout.stride_bytes,
            kv_vram_budget_bytes: total_kv_budget,
            host_baseline_bytes: 1350 * MIB,
            ngram_section_bytes: weights.ngram_section_bytes(),
        };

        // Optional DFlash 2 parallel block speculative drafter (Format v2 drafter section).
        dbg_mark!("before drafter");
        let mut dflash_runtime: Option<DFlash2Runtime> = None;
        let mut dflash_total_vram_bytes: usize = 0;
        let want_dflash = match opts.dflash {
            Some(true) => true,
            Some(false) => false,
            None => weights.has_drafter(),
        };
        if want_dflash && weights.has_drafter() && use_gpu_attn && chain_ws.is_some() {
            let block_sz = opts
                .dflash_block
                .clamp(DFLASH2_MIN_BLOCK, DFLASH2_MAX_BLOCK);
            let (pre_free, pre_total) = phonon_kernels::mem_get_info()
                .map_err(|e| EngineError::Cuda(format!("cudaMemGetInfo: {e}")))?;
            let effective_total = opts.tier.max_vram_mib.map(|m| m * MIB).unwrap_or(pre_total);
            let reserve = opts.tier.vram_reserve_mib * MIB;
            let ws_mib_pre = (if prefill_chunk > 1024 { 720 } else { 290 }) + macro_ws_mib;
            let base_used_pre = dense_vram_bytes + attn_vram_bytes + (ws_mib_pre + 260) * MIB;
            let dflash_est = 305 * MIB;
            let avail_for_experts_with_df = if opts.tier.max_vram_mib.is_some() {
                effective_total
                    .saturating_sub(base_used_pre + total_kv_budget + reserve + dflash_est)
            } else {
                pre_free.saturating_sub(total_kv_budget + reserve + dflash_est)
            };
            let min_vram_experts_for_df = 1024usize;
            if avail_for_experts_with_df / layout.stride_bytes < min_vram_experts_for_df {
                eprintln!(
                    "dflash2: auto-disabled (would leave {} VRAM experts < {} floor on {:.1} GiB VRAM)",
                    avail_for_experts_with_df / layout.stride_bytes,
                    min_vram_experts_for_df,
                    effective_total as f64 / (1024.0 * 1024.0 * 1024.0),
                );
            } else {
                let df_w = DFlash2WeightsGpu::load(&weights)?;
                let mask_id = df_w.info.mask_token_id;
                let mask_emb = {
                    let (_, emb_bytes) = weights.tensor_bytes(&reg.embed_tokens)?;
                    let h_dim = reg.dims.hidden_size;
                    let row_off = (mask_id as usize) * h_dim * 2;
                    let mut out = vec![0.0f32; h_dim];
                    for c in 0..h_dim {
                        let bits = u16::from_le_bytes([
                            emb_bytes[row_off + c * 2],
                            emb_bytes[row_off + c * 2 + 1],
                        ]);
                        out[c] = phonon_codecs::bf16_to_f32(bits);
                    }
                    out
                };
                let gdn_layer_cfgs: Vec<Option<GdnConfig>> = reg
                    .layers
                    .iter()
                    .map(|l| {
                        if l.kind == LayerKind::Gdn {
                            Some(gdn_cfg)
                        } else {
                            None
                        }
                    })
                    .collect();
                let ple_conv_bytes = slots[0]
                    .ple_state_gpu
                    .as_ref()
                    .map(|pg| pg.conv_state.len_bytes())
                    .unwrap_or(0);
                #[allow(clippy::unnecessary_unwrap)]
                // guarded by chain_ws.is_some() in the enclosing if
                let cws_stream = &chain_ws.as_ref().unwrap().stream;
                let df_rt = DFlash2Runtime::new(
                    df_w,
                    block_sz,
                    64,
                    reg.dims.vocab_size,
                    mask_emb,
                    &gdn_layer_cfgs,
                    ple_conv_bytes,
                    cws_stream,
                )?;
                phonon_kernels::stream_sync(cws_stream)
                    .map_err(|e| EngineError::Cuda(e.to_string()))?;
                dflash_total_vram_bytes = df_rt.total_vram_bytes;
                eprintln!(
                    "dflash2: enabled (block={}, weights+kv+scratch+snaps={:.1} MiB VRAM, codebooks={:.1} MiB pinned RAM)",
                    block_sz,
                    dflash_total_vram_bytes as f64 / (1024.0 * 1024.0),
                    df_rt.weights.host_pinned_bytes as f64 / (1024.0 * 1024.0),
                );
                dflash_runtime = Some(df_rt);
            }
        } else if opts.dflash == Some(true) && !weights.has_drafter() {
            return Err(EngineError::Invalid(
                "--dflash on is not supported for this pack: pack has no drafter section".into(),
            ));
        }

        // Construct placeholder engine first (with all-SSD temp pool only if --calibrate is enabled).
        let (vram_free, vram_total) = if opts.upload_dense_to_vram && phonon_kernels::has_cuda() {
            phonon_kernels::mem_get_info()
                .map_err(|e| EngineError::Cuda(format!("cudaMemGetInfo: {e}")))?
        } else {
            (0, 0)
        };
        // Phonon's own VRAM baseline: uploaded dense + GDN/PLE GPU state (~63 MiB/slot) + workspaces + ~260 MiB CUDA ctx.
        let ws_mib = (if prefill_chunk > 1024 { 720 } else { 290 }) + macro_ws_mib;
        let phonon_vram_used =
            dense_vram_bytes + attn_vram_bytes + dflash_total_vram_bytes + (ws_mib + 260) * MIB;
        let probe = SystemMemoryProbe::probe_linux(vram_free, vram_total, phonon_vram_used);

        // Allocate GPU KV caches for all slots AFTER mem_get_info() so plan_tiers reserves total_kv_budget once.
        for slot in &mut slots {
            for l in &reg.layers {
                if use_gpu_attn && l.kind == LayerKind::Qsa {
                    slot.kv_caches_gpu.push(Some(KvCacheGpu::new(
                        opts.kv_mode,
                        qsa_cfg.num_kv_heads,
                        qsa_cfg.head_dim,
                        opts.max_seq_len,
                    )?));
                } else {
                    slot.kv_caches_gpu.push(None);
                }
            }
        }

        dbg_mark!("drafter+probe+kv done");
        let initial_profile: Option<ExpertProfile> = resolve_initial_profile(
            pack_path,
            weights.pack().header().expert_profile.as_ref(),
            &opts.tier,
            std::env::var_os("PHONON_NO_PACK_PROFILE").is_some(),
            std::env::var_os("PHONON_NO_SIDECAR_PROFILE").is_some(),
        )?;

        let dummy_plan = TierPlan {
            num_layers: dims.num_layers,
            experts_per_layer: dims.experts_per_layer,
            expert_stride_bytes: dims.expert_stride_bytes,
            assignments: Vec::new(),
            vram_order: Vec::new(),
            ram_order: Vec::new(),
            ssd_order: Vec::new(),
            n_vram_experts: 0,
            n_ram_experts: 0,
            n_ssd_experts: dims.total_experts(),
            vram_reserve_bytes: opts.tier.vram_reserve_mib * MIB,
            kv_vram_budget_bytes: total_kv_budget,
            ngram_mode: NgramMode::Ram,
            ngram_cache_mib: opts.tier.ngram_cache_mib,
            ram_capped: false,
            warnings: Vec::new(),
        };

        let ple_ngram_shards = ple_layer.ngram_shards.clone();
        let init_ngram = NgramStore::from_weights(
            &weights,
            &ple_ngram_shards,
            shard_rows,
            head_dim,
            NgramMode::Ram,
            16,
            false,
        )?;
        let mut engine = Self {
            reg,
            weights,
            tok: match tok_loader {
                Some(Ok(h)) => Some(h.join().map_err(|_| {
                    EngineError::Invalid("tokenizer loader thread panicked".into())
                })??),
                Some(Err(dir)) => Some(Tok::load(&dir)?),
                None => None,
            },
            opts,
            vram_mats,
            f32_weights,
            slots,
            gdn_weights_gpu,
            gdn_ws,
            qsa_weights_gpu,
            qsa_ws,
            ple_weights_gpu,
            chain_ws,
            macro_max_tokens,
            moe_ws,
            hc_ws,
            linear_ws,
            expert_pool: None,
            ngram_store: init_ngram,
            tier_plan: dummy_plan,
            observed_profile: ExpertProfile::new(dims.num_layers, dims.experts_per_layer),
            prefill_chunk,
            prefill_progress: None,
            cancel_flag: None,
            slot_samplers: Vec::new(),
            last_chain_cur_is_a: true,
            dflash: dflash_runtime,
            dflash_last_captured_len: 0,
            dflash_last_captured_end_pos: 0,
            dflash_last_captured_slot: None,
            dflash_t1_ms_ema: 0.0,
            dflash_t1_samples: 0,
            prefix_cache: RadixPrefixCache::default(),
            prefix_cache_mode: PrefixCacheMode::from_env(),
            prefix_hit: Default::default(),
            prefix_last_usable: false,
        };

        // Optional --calibrate startup pass (prefill-only on ~40 mixed tokens before allocating slabs).
        let final_profile = if initial_profile.is_some() {
            initial_profile
        } else if engine.opts.tier.calibrate
            && engine.opts.upload_dense_to_vram
            && phonon_kernels::has_cuda()
        {
            let cal_t0 = Instant::now();
            let temp_pool = ExpertPool::all_ssd(
                &engine.weights,
                dims.num_layers,
                dims.experts_per_layer,
                layout,
                true,
            )?;
            let temp_ngram = NgramStore::from_weights(
                &engine.weights,
                &ple_ngram_shards,
                shard_rows,
                head_dim,
                NgramMode::Ssd,
                16,
                true,
            )?;
            engine.expert_pool = Some(temp_pool);
            engine.ngram_store = temp_ngram;

            let cal_text = "Explain how a Rust memory allocator works. fn sum(xs: &[i32]) -> i32 { xs.iter().sum() } Solve: 17 * 23 + 42 =";
            let cal_ids: Vec<u32> = if let Some(ref t) = engine.tok {
                t.encode_ids(cal_text)
                    .unwrap_or_else(|_| vec![785, 6722, 315, 11432, 374, 30])
            } else {
                vec![785, 6722, 315, 11432, 374, 30]
            };
            let mut hooks = HookBus::disabled();
            let _ = engine.forward_chunk(&cal_ids, &mut hooks, false)?;
            let cal_profile = engine.observed_profile.clone();
            engine.reset_state();
            engine.observed_profile = ExpertProfile::new(dims.num_layers, dims.experts_per_layer);
            engine.expert_pool = None;
            let cal_ms = cal_t0.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "tiering: calibrated on {} tokens in {:.0} ms ({} expert hits)",
                cal_ids.len(),
                cal_ms,
                cal_profile.total_count()
            );
            Some(cal_profile)
        } else {
            None
        };

        // Plan 3-tier placement and build permanent ExpertPool + NgramStore.
        let tier_plan = if engine.opts.upload_dense_to_vram && phonon_kernels::has_cuda() {
            dbg_mark!("before plan");
            plan_tiers(&probe, &dims, &engine.opts.tier, final_profile.as_ref())?
        } else {
            // Host-only / non-CUDA build: all experts in SSD/mmap, ngram in Ram.
            let mut no_gpu_opts = engine.opts.tier.clone();
            no_gpu_opts.vram_experts = Some(0);
            no_gpu_opts.ram_experts = Some(0);
            let mut p = probe;
            p.vram_free_bytes = dims.kv_vram_budget_bytes + no_gpu_opts.vram_reserve_mib * MIB;
            p.vram_total_bytes = p.vram_free_bytes + p.phonon_vram_used_bytes;
            plan_tiers(&p, &dims, &no_gpu_opts, final_profile.as_ref())?
        };

        let expert_pool = if engine.opts.upload_dense_to_vram && phonon_kernels::has_cuda() {
            dbg_mark!("plan done");
            Some(ExpertPool::build_with_prealloc(
                &engine.weights,
                &tier_plan,
                layout,
                pinned_prealloc,
            )?)
        } else {
            None
        };

        let ngram_store = NgramStore::from_weights(
            &engine.weights,
            &ple_ngram_shards,
            shard_rows,
            head_dim,
            tier_plan.ngram_mode,
            tier_plan.ngram_cache_mib,
            tier_plan.ram_capped,
        )?;

        if let Some(ref pool) = expert_pool {
            for w in pool.warnings() {
                eprintln!("tiering warning: {w}");
            }
            eprintln!(
                "{}",
                pool.summary_line(tier_plan.vram_reserve_bytes, tier_plan.ngram_mode.as_str())
            );
        } else {
            eprintln!("{}", tier_plan.summary_line());
        }

        engine.expert_pool = expert_pool;
        engine.ngram_store = ngram_store;
        engine.tier_plan = tier_plan;
        engine
            .prefix_cache
            .configure_budgets(engine.tier_plan.vram_reserve_bytes);
        if engine.prefix_cache_mode.is_enabled() && engine.chain_ws.is_some() {
            let rec_bytes = engine.prefix_state_bytes();
            engine.prefix_cache.prewarm_recurrent(rec_bytes);
        }
        Ok(engine)
    }

    pub fn tokenizer(&self) -> Option<&Tok> {
        self.tok.as_ref()
    }

    pub fn opts(&self) -> &EngineOpts {
        &self.opts
    }

    /// Realized 3-tier residency counts after OOM-safe slab allocation.
    pub fn residency_stats(&self) -> ResidencyStats {
        let total = self.tier_plan.total_experts();
        if let Some(ref pool) = self.expert_pool {
            let st = pool.stats();
            ResidencyStats {
                vram_experts: st.n_vram,
                ram_experts: st.n_ram,
                ssd_experts: st.n_ssd,
                total_experts: total,
                vram_expert_bytes: st.vram_bytes,
                ram_expert_bytes: st.ram_bytes,
                ngram_mode: self.ngram_store.mode(),
                vram_reserve_bytes: self.tier_plan.vram_reserve_bytes,
                dflash_active: self.dflash.is_some(),
                dflash_vram_bytes: self
                    .dflash
                    .as_ref()
                    .map(|d| d.total_vram_bytes)
                    .unwrap_or(0),
                dflash_block: self.dflash.as_ref().map(|d| d.block_size).unwrap_or(0),
            }
        } else {
            ResidencyStats {
                vram_experts: 0,
                ram_experts: 0,
                ssd_experts: total,
                total_experts: total,
                vram_expert_bytes: 0,
                ram_expert_bytes: 0,
                ngram_mode: self.ngram_store.mode(),
                vram_reserve_bytes: self.tier_plan.vram_reserve_bytes,
                dflash_active: self.dflash.is_some(),
                dflash_vram_bytes: self
                    .dflash
                    .as_ref()
                    .map(|d| d.total_vram_bytes)
                    .unwrap_or(0),
                dflash_block: self.dflash.as_ref().map(|d| d.block_size).unwrap_or(0),
            }
        }
    }

    pub fn dflash_active(&self) -> bool {
        self.dflash.is_some()
    }

    pub fn dflash_enabled(&self) -> bool {
        self.dflash.is_some()
    }

    pub fn dflash_block(&self) -> usize {
        self.dflash.as_ref().map(|d| d.block_size).unwrap_or(0)
    }

    pub fn observed_expert_profile(&self) -> &ExpertProfile {
        &self.observed_profile
    }

    pub fn dump_expert_profile(&self, path: &Path) -> EngineResult<()> {
        self.observed_profile.save(path)
    }

    pub fn eos_token_id(&self) -> u32 {
        self.reg.dims.eos_token_id
    }

    pub fn max_seq_len(&self) -> usize {
        self.opts.max_seq_len
    }

    pub fn max_running(&self) -> usize {
        self.opts.max_running
    }

    /// Configure the prompt-prefix cache mode (default: Fast; env PHONON_PREFIX_CACHE=fast|exact|off).
    pub fn set_prefix_cache_mode(&mut self, mode: PrefixCacheMode) {
        self.prefix_cache_mode = mode;
        if !mode.is_enabled() {
            self.prefix_cache.invalidate();
            self.prefix_cache.clear_free_pool();
        }
    }

    pub fn prefix_cache_mode(&self) -> PrefixCacheMode {
        self.prefix_cache_mode
    }

    pub fn set_prefix_cache(&mut self, enabled: bool) {
        self.set_prefix_cache_mode(if enabled {
            PrefixCacheMode::Fast
        } else {
            PrefixCacheMode::Off
        });
    }

    pub fn prefix_cache_enabled(&self) -> bool {
        self.prefix_cache_mode.is_enabled()
    }

    /// Shared counter holding the prompt tokens served from the prefix cache by the
    /// most recent solo generation (0 on a miss).
    pub fn prefix_hit_counter(&self) -> std::sync::Arc<std::sync::atomic::AtomicUsize> {
        self.prefix_hit.clone()
    }

    pub fn last_cached_tokens(&self) -> usize {
        self.prefix_hit.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Number of prefix snapshots currently held in the radix prefix cache.
    pub fn prefix_snapshot_count(&self) -> usize {
        self.prefix_cache.snapshot_count()
    }

    /// Current prefix-cache occupancy, budgets, and eviction count.
    pub fn prefix_cache_stats(&self) -> PrefixCacheStats {
        self.prefix_cache.stats()
    }

    /// Override host RAM and VRAM budgets in bytes (triggers LRU eviction if over budget).
    pub fn set_prefix_cache_budgets(&mut self, ram_budget_bytes: usize, vram_budget_bytes: usize) {
        self.prefix_cache
            .set_budgets(ram_budget_bytes, vram_budget_bytes);
    }

    fn prefix_kv_specs(&self, slot_id: usize) -> Vec<KvLayerSpec> {
        self.slots[slot_id]
            .kv_caches_gpu
            .iter()
            .flatten()
            .map(KvLayerSpec::from_kv)
            .collect()
    }

    /// Whether the GPU chain and workspaces required by the prefix cache are active.
    pub fn prefix_usable(&self) -> bool {
        self.chain_ws.is_some()
            && self.expert_pool.is_some()
            && self
                .slots
                .first()
                .is_some_and(|s| s.ple_state_gpu.is_some())
            && self.ple_weights_gpu.is_some()
            && self.gdn_ws.is_some()
            && self.qsa_ws.is_some()
            && self.moe_ws.is_some()
            && self.hc_ws.is_some()
    }

    /// Capture every deferred KV edge owned by `slot_id` from its live KV cache.
    fn prefix_flush_kv_slot(&mut self, slot_id: usize) -> EngineResult<()> {
        if !self.prefix_cache.has_pending_kv_for_slot(slot_id) {
            return Ok(());
        }
        let Some(chain) = self.chain_ws.as_ref() else {
            return Ok(());
        };
        let stream = &chain.stream;
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        let specs = self.prefix_kv_specs(slot_id);
        let slots = &self.slots;
        self.prefix_cache.flush_pending_kv_for_slot(
            slot_id,
            &specs,
            self.prefill_chunk,
            Some(stream),
            |owner_sid, start, end, dst| {
                capture_kv_slice_async(&slots[owner_sid].kv_caches_gpu, start, end, dst, stream)?;
                phonon_kernels::stream_sync(stream).map_err(map_err)
            },
        )
    }

    /// Materialize any deferred KV edges along `path` from whichever active slot owns each edge.
    fn prefix_flush_kv_path(&mut self, path: &[NodeId]) -> EngineResult<()> {
        if !self.prefix_cache.has_pending_kv_on_path(path) {
            return Ok(());
        }
        let Some(chain) = self.chain_ws.as_ref() else {
            return Ok(());
        };
        let stream = &chain.stream;
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        let specs = self.prefix_kv_specs(0);
        let slots = &self.slots;
        self.prefix_cache.flush_pending_kv_for_path(
            path,
            &specs,
            self.prefill_chunk,
            Some(stream),
            |owner_sid, start, end, dst| {
                capture_kv_slice_async(&slots[owner_sid].kv_caches_gpu, start, end, dst, stream)?;
                phonon_kernels::stream_sync(stream).map_err(map_err)
            },
        )
    }

    /// Capture every deferred KV edge from slot 0's live KV cache (no-op when none pending).
    fn prefix_flush_kv(&mut self) -> EngineResult<()> {
        self.prefix_flush_kv_slot(0)
    }

    /// Reset `slot_id` for a new prompt and restore the deepest cached snapshot whose boundary
    /// lies within the matched radix prefix (and strictly before the prompt end). Returns the
    /// number of prompt tokens that no longer need prefill.
    fn prefix_begin_slot(
        &mut self,
        slot_id: usize,
        prompt: &[u32],
        usable: bool,
    ) -> EngineResult<usize> {
        // Materialize deferred KV edges owned by this slot before overwriting its KV cache.
        self.prefix_flush_kv_slot(slot_id)?;
        let prev_resident = self.prefix_cache.take_slot_resident_tokens(slot_id);
        self.prefix_cache.unpin_slot(slot_id);
        if slot_id == 0 && self.opts.max_running == 1 {
            self.reset_state_keep_prefix();
        } else {
            self.reset_slot_inner(slot_id, false);
        }
        let mut start = 0usize;
        let mode = self.prefix_cache_mode;
        if usable && mode.is_enabled() {
            if let Some((target_id, boundary)) =
                self.prefix_cache
                    .match_prefix(prompt, self.prefill_chunk, mode)
            {
                let path = self.prefix_cache.path_to(target_id);
                // If another active slot owns a deferred KV edge along this path, capture it now.
                self.prefix_flush_kv_path(&path)?;
                let resident = common_prefix_len(&prev_resident, prompt).min(boundary);
                let tr = Instant::now();
                match self.prefix_restore_node_slot(slot_id, target_id, boundary, resident) {
                    Ok(()) => {
                        let path = self.prefix_cache.path_to(target_id);
                        self.prefix_cache.touch_path(&path);
                        self.prefix_cache.pin_slot(slot_id, target_id);
                        start = boundary;
                        if prefix_trace() {
                            eprintln!(
                                "prefix-trace: slot={} restore boundary={} resident={} kv_dma_tok={} new_tok={} restore_ms={:.2}",
                                slot_id,
                                start,
                                resident,
                                start.saturating_sub(resident),
                                prompt.len() - start,
                                tr.elapsed().as_secs_f64() * 1000.0
                            );
                        }
                    }
                    Err(e) => {
                        if self.opts.max_running == 1 {
                            self.prefix_cache.invalidate();
                            self.reset_state_keep_prefix();
                            return Err(e);
                        }
                        // In batched mode, never invalidate the shared cache while other slots may
                        // be running; reset only this slot and fall back to cold prefill.
                        self.reset_slot_inner(slot_id, false);
                        start = 0;
                    }
                }
            }
            self.prefix_cache
                .set_slot_active_tokens(slot_id, prompt.to_vec());
            self.prefix_cache
                .set_slot_resident_tokens(slot_id, prompt[..start].to_vec());
        } else {
            self.prefix_cache.clear_slot_active_tokens(slot_id);
            self.prefix_cache.clear_slot_resident_tokens(slot_id);
        }
        self.prefix_hit
            .store(start, std::sync::atomic::Ordering::Relaxed);
        Ok(start)
    }

    fn prefix_begin(&mut self, prompt: &[u32], usable: bool) -> EngineResult<usize> {
        self.prefix_begin_slot(0, prompt, usable)
    }

    /// Public batched-scheduler entry: reset `slot_id` without invalidating the shared prefix
    /// cache, restore the longest cached prefix for `prompt_ids`, and return cached token count.
    pub fn begin_slot_prefix(&mut self, slot_id: usize, prompt_ids: &[u32]) -> EngineResult<usize> {
        if slot_id >= self.slots.len() {
            return Err(EngineError::Invalid(format!(
                "begin_slot_prefix: slot_id {slot_id} out of range (max_running={})",
                self.slots.len()
            )));
        }
        let usable = self.prefix_usable();
        self.prefix_begin_slot(slot_id, prompt_ids, usable)
    }

    /// Public batched-scheduler entry: record a prefix snapshot on `slot_id` at `boundary`
    /// when eligible under `prefix_cache_mode`, and keep slot-local KV residency up to date.
    pub fn snapshot_slot_prefix(&mut self, slot_id: usize, boundary: usize) -> EngineResult<()> {
        if slot_id >= self.slots.len() || !self.prefix_cache_mode.is_enabled() {
            return Ok(());
        }
        let usable = self.prefix_usable();
        if !usable {
            return Ok(());
        }
        if prefix_restorable(boundary, self.prefill_chunk, self.prefix_cache_mode) {
            self.prefix_snapshot_slot(slot_id, boundary)?;
        } else if boundary > 0 && boundary <= self.prefix_cache.slot_active_tokens(slot_id).len() {
            let toks = self.prefix_cache.slot_active_tokens(slot_id)[..boundary].to_vec();
            self.prefix_cache.set_slot_resident_tokens(slot_id, toks);
        }
        Ok(())
    }

    /// Public batched-scheduler entry: finalize `slot_id` on completion, cancellation, or error.
    /// In Fast mode on clean completion, captures a post-reply snapshot; then flushes deferred KV
    /// owned by `slot_id`, unpins `slot_id`, and resets only `slot_id` (preserving the cache).
    pub fn finish_slot_prefix(
        &mut self,
        slot_id: usize,
        full_tokens: Option<&[u32]>,
        had_error: bool,
    ) -> EngineResult<()> {
        if slot_id >= self.slots.len() {
            return Ok(());
        }
        if !had_error
            && self.prefix_usable()
            && self.prefix_cache_mode == PrefixCacheMode::Fast
            && let Some(toks) = full_tokens
        {
            let pos = self.slots[slot_id].pos_cursor;
            if pos > 0 && pos <= toks.len() {
                self.prefix_cache
                    .set_slot_active_tokens(slot_id, toks[..pos].to_vec());
                self.prefix_snapshot_slot(slot_id, pos)?;
            }
        }
        self.prefix_flush_kv_slot(slot_id)?;
        self.prefix_cache.unpin_slot(slot_id);
        self.prefix_cache.clear_slot_active_tokens(slot_id);
        if had_error {
            self.prefix_cache.clear_slot_resident_tokens(slot_id);
        }
        self.reset_slot_inner(slot_id, false);
        if self.prefix_cache_mode.is_enabled() {
            let rec_bytes = self.prefix_state_bytes();
            self.prefix_cache.replenish_recurrent(rec_bytes);
        }
        Ok(())
    }

    fn prefix_restore_node_slot(
        &mut self,
        slot_id: usize,
        target_id: NodeId,
        boundary: usize,
        resident: usize,
    ) -> EngineResult<()> {
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        let Some(chain) = self.chain_ws.as_ref() else {
            return Err(EngineError::Invalid(
                "prefix restore needs the GPU chain".into(),
            ));
        };
        let stream = &chain.stream;
        let path = self.prefix_cache.path_to(target_id);
        let specs = self.prefix_kv_specs(slot_id);

        // Verify recurrent snapshot and every required KV edge exist before mutating slot state.
        if self.prefix_cache.node_recurrent(target_id).is_none() {
            return Err(EngineError::Invalid(
                "missing recurrent snapshot on target node".into(),
            ));
        }
        for &nid in &path {
            if let Some((start, end)) = self.prefix_cache.node_edge_range(nid)
                && end > resident
                && crate::prefix_cache::kv_slice_total_bytes(&specs, start, end) > 0
                && self.prefix_cache.node_kv(nid).is_none()
            {
                return Err(EngineError::Invalid(
                    "missing KV slice on prefix path".into(),
                ));
            }
        }

        let slot = &mut self.slots[slot_id];

        // 1. Restore any KV edge along the radix path that is not already resident in this slot's VRAM.
        for &nid in &path {
            if let Some(kv_slice) = self.prefix_cache.node_kv(nid)
                && kv_slice.end > resident
            {
                restore_kv_slice_async(&mut slot.kv_caches_gpu, kv_slice, stream)?;
            }
        }

        // 2. Restore the recurrent-state checkpoint at target_id.
        let snap = self.prefix_cache.node_recurrent(target_id).ok_or_else(|| {
            EngineError::Invalid("missing recurrent snapshot on target node".into())
        })?;
        let mut off = 0usize;
        for s in slot.gdn_states_gpu.iter_mut().flatten() {
            let c = s.conv_state.len_bytes();
            snap.buf
                .copy_to_device_async(off, &mut s.conv_state, 0, c, stream)?;
            off += c;
            let n = s.ssm_state.len_bytes();
            snap.buf
                .copy_to_device_async(off, &mut s.ssm_state, 0, n, stream)?;
            off += n;
        }
        if let Some(p) = slot.ple_state_gpu.as_mut() {
            let c = p.conv_state.len_bytes();
            snap.buf
                .copy_to_device_async(off, &mut p.conv_state, 0, c, stream)?;
            off += c;
        }
        for kv in slot.kv_caches_gpu.iter_mut().flatten() {
            let c = kv.idx_k_raw_tail.len_bytes();
            snap.buf
                .copy_to_device_async(off, &mut kv.idx_k_raw_tail, 0, c, stream)?;
            off += c;
        }
        phonon_kernels::stream_sync(stream).map_err(map_err)?;
        slot.ple_state.ngram_context.copy_from_slice(&snap.ngram);
        for kv in slot.kv_caches_gpu.iter_mut().flatten() {
            kv.seq_len = boundary;
        }
        slot.pos_cursor = boundary;
        Ok(())
    }

    fn prefix_state_bytes(&self) -> usize {
        let slot = &self.slots[0];
        let mut n = 0usize;
        for s in slot.gdn_states_gpu.iter().flatten() {
            n += s.conv_state.len_bytes() + s.ssm_state.len_bytes();
        }
        if let Some(p) = slot.ple_state_gpu.as_ref() {
            n += p.conv_state.len_bytes();
        }
        for kv in slot.kv_caches_gpu.iter().flatten() {
            n += kv.idx_k_raw_tail.len_bytes();
        }
        n
    }

    /// Snapshot `slot_id`'s recurrent state and incremental KV edge at boundary into the radix
    /// prefix cache. Allocation failure only skips the snapshot (the cache is an optimization).
    fn prefix_snapshot_slot(&mut self, slot_id: usize, boundary: usize) -> EngineResult<()> {
        if !self.prefix_cache_mode.is_enabled() || self.prefix_cache.is_disabled_by_budget() {
            return Ok(());
        }
        if boundary == 0 || boundary > self.prefix_cache.slot_active_tokens(slot_id).len() {
            return Ok(());
        }
        // Slot VRAM KV now holds active_tokens[..boundary].
        let resident_toks = self.prefix_cache.slot_active_tokens(slot_id)[..boundary].to_vec();
        self.prefix_cache
            .set_slot_resident_tokens(slot_id, resident_toks);
        if self
            .prefix_cache
            .has_snapshot(self.prefix_cache.slot_active_tokens(slot_id), boundary)
        {
            return Ok(());
        }
        let bytes = self.prefix_state_bytes();
        let mut rec_buf = match self.prefix_cache.alloc_recurrent_buf(bytes) {
            Some(b) => b,
            None => match self.prefix_cache.alloc_recurrent_pinned(bytes) {
                Some(pb) => CacheBuf::Pinned(pb),
                None => return Ok(()),
            },
        };
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        let Some(chain) = self.chain_ws.as_ref() else {
            return Ok(());
        };
        let stream = &chain.stream;
        phonon_kernels::stream_sync(stream).map_err(map_err)?;
        let slot = &self.slots[slot_id];
        let mut off = 0usize;
        for s in slot.gdn_states_gpu.iter().flatten() {
            let c = s.conv_state.len_bytes();
            rec_buf.copy_from_device_async(off, &s.conv_state, 0, c, stream)?;
            off += c;
            let n = s.ssm_state.len_bytes();
            rec_buf.copy_from_device_async(off, &s.ssm_state, 0, n, stream)?;
            off += n;
        }
        if let Some(p) = slot.ple_state_gpu.as_ref() {
            let c = p.conv_state.len_bytes();
            rec_buf.copy_from_device_async(off, &p.conv_state, 0, c, stream)?;
            off += c;
        }
        for kv in slot.kv_caches_gpu.iter().flatten() {
            let c = kv.idx_k_raw_tail.len_bytes();
            rec_buf.copy_from_device_async(off, &kv.idx_k_raw_tail, 0, c, stream)?;
            off += c;
        }
        phonon_kernels::stream_sync(stream).map_err(map_err)?;
        let ngram = slot.ple_state.ngram_context.clone();
        let specs = self.prefix_kv_specs(slot_id);
        let tokens = self.prefix_cache.slot_active_tokens(slot_id).to_vec();
        let chunk = self.prefill_chunk;
        let slots = &self.slots;
        self.prefix_cache.insert_snapshot(
            slot_id,
            &tokens,
            boundary,
            RecurrentSnap {
                buf: rec_buf,
                ngram,
            },
            &specs,
            chunk,
            Some(stream),
            |owner_sid, start, end, dst| {
                capture_kv_slice_async(&slots[owner_sid].kv_caches_gpu, start, end, dst, stream)?;
                phonon_kernels::stream_sync(stream).map_err(map_err)
            },
        )
    }

    fn prefix_snapshot(&mut self, boundary: usize) -> EngineResult<()> {
        self.prefix_snapshot_slot(0, boundary)
    }

    pub fn prefill_chunk_size(&self) -> usize {
        self.prefill_chunk
    }

    pub fn slot_pos(&self, slot_id: usize) -> usize {
        self.slots[slot_id].pos_cursor
    }

    fn reset_state_keep_prefix(&mut self) {
        for sid in 0..self.slots.len() {
            self.reset_slot_inner(sid, false);
        }
    }

    fn reset_slot_inner(&mut self, slot_id: usize, invalidate_prefix: bool) {
        if invalidate_prefix {
            if slot_id == 0 {
                self.prefix_cache.invalidate();
            } else {
                self.prefix_cache.clear_slot_tracking(slot_id);
            }
        }
        let slot = &mut self.slots[slot_id];
        for s in slot.gdn_states.iter_mut().flatten() {
            s.reset();
        }
        for kv in slot.kv_caches.iter_mut().flatten() {
            kv.reset();
        }
        if let Some(ref ws) = self.gdn_ws {
            for s in slot.gdn_states_gpu.iter_mut().flatten() {
                let _ = s.reset(&ws.stream);
            }
            let _ = phonon_kernels::stream_sync(&ws.stream);
        }
        for kv in slot.kv_caches_gpu.iter_mut().flatten() {
            kv.reset();
        }
        if let (Some(cws), Some(pg)) = (&self.chain_ws, &mut slot.ple_state_gpu) {
            let _ = pg.reset(&cws.stream);
            let _ = phonon_kernels::stream_sync(&cws.stream);
        }
        slot.ple_state.reset();
        slot.pos_cursor = 0;
    }

    /// Startup warm-up: run one short greedy generation (prefill + DFlash decode/verify steps) so
    /// lazily captured CUDA graphs, kernel first-touch and tiered planner setup happen before the
    /// first client request instead of slowing its decode. Sequence state is reset afterwards;
    /// CUDA graphs and expert residency stay warm. Disable with PHONON_STARTUP_WARMUP=0.
    pub fn warmup_startup(&mut self) -> EngineResult<()> {
        if std::env::var("PHONON_STARTUP_WARMUP").ok().as_deref() == Some("0") {
            return Ok(());
        }
        if self.chain_ws.is_none() {
            return Ok(());
        }
        let t0 = Instant::now();
        let text = "Explain how a GPU memory controller schedules DRAM bank activations to maximize bandwidth.";
        let ids: Vec<u32> = match self.tok.as_ref() {
            Some(t) => t
                .encode_ids(text)
                .unwrap_or_else(|_| vec![785, 6722, 315, 11432, 374, 30]),
            None => vec![785, 6722, 315, 11432, 374, 30],
        };
        let opts = GenerateOpts {
            max_tokens: 48,
            stop_on_eos: false,
            record_routed_experts: false,
            sampling: None,
        };
        let mut hooks = HookBus::disabled();
        let res = self.generate(&ids, opts, &mut hooks);
        self.reset_state();
        // Leave the adaptive DFlash timing model as it is at a fresh start, so the warm-up
        // does not change drafting/pausing decisions of the first client request.
        self.dflash_t1_ms_ema = 0.0;
        self.dflash_t1_samples = 0;
        if let Some(df) = self.dflash.as_mut() {
            df.verify_ms_ema.fill(0.0);
            df.verify_ms_samples.fill(0);
            df.draft_ms_ema = 2.5;
            df.draft_ms_samples = 0;
        }
        res?;
        eprintln!(
            "warmup: decode/verify graphs primed in {:.0} ms",
            t0.elapsed().as_secs_f64() * 1000.0
        );
        Ok(())
    }

    /// Zero recurrent GDN, KV, and PLE states for a single sequence slot.
    pub fn reset_slot(&mut self, slot_id: usize) {
        self.reset_slot_inner(slot_id, true);
    }

    /// Reset all recurrent (GDN, PLE) and KV-cache states for all slots.
    /// Run a teacher-forced forward pass on token_ids and return the final-token
    /// full-vocabulary FP32 logits ([vocab_size]).
    /// Reset slot 0, restore the deepest cached prefix snapshot for `prompt_ids` according to
    /// `prefix_cache_mode`, prefill the remaining tokens, snapshot eligible boundaries, and
    /// return the final-token logits. Useful for teacher-forced warm-vs-cold logit checks.
    pub fn prefill_prompt_logits(&mut self, prompt_ids: &[u32]) -> EngineResult<Vec<f32>> {
        if prompt_ids.is_empty() {
            return Err(EngineError::Invalid("empty prompt".into()));
        }
        let usable = self.chain_ws.is_some()
            && self.expert_pool.is_some()
            && self.slots[0].ple_state_gpu.is_some()
            && self.ple_weights_gpu.is_some()
            && self.gdn_ws.is_some()
            && self.qsa_ws.is_some()
            && self.moe_ws.is_some()
            && self.hc_ws.is_some();
        let start = self.prefix_begin(prompt_ids, usable)?;
        let chunks = prefill_spans(prompt_ids, start, self.prefill_chunk);
        let mut hooks = HookBus::disabled();
        if usable {
            let (out, _) = self
                .prefill_chunks_chained(&chunks, start, usable, false, &mut hooks, false, false)?
                .expect("uncancellable prefill");
            self.prefix_flush_kv()?;
            return match out {
                ForwardOut::Logits(l) => Ok(l),
                _ => unreachable!(),
            };
        }
        let mut last_logits = Vec::new();
        for chunk in chunks {
            let (l, _) = self.forward_chunk(chunk, &mut hooks, false)?;
            last_logits = l;
        }
        Ok(last_logits)
    }

    pub fn forward_logits(&mut self, token_ids: &[u32]) -> EngineResult<Vec<f32>> {
        let mut hooks = HookBus::default();
        let (logits, _) = self.forward_chunk(token_ids, &mut hooks, false)?;
        Ok(logits)
    }

    pub fn reset_state(&mut self) {
        for sid in 0..self.slots.len() {
            self.reset_slot(sid);
        }
    }

    /// Run a BF16 linear projection `x [m, k] @ W[n, k]^T -> [m, n]` (VRAM if uploaded, else CPU).
    fn linear(
        &self,
        name: &str,
        x: &[f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> EngineResult<Vec<f32>> {
        if let Some(DenseMat::Vram(buf)) = self.vram_mats.get(name) {
            if let Some(lws) = &self.linear_ws {
                return lws.borrow_mut().linear_bf16(x, buf, m, n, k);
            }
            return linear_bf16_gpu_dev(x, buf, m, n, k);
        }
        let (rec, bytes) = self.weights.tensor_bytes(name)?;
        match rec.codec {
            phonon_core::CODEC_INT8_ROW => {
                let w = phonon_codecs::dequant_int8_row(bytes, n, k);
                let mut out = vec![0.0f32; m * n];
                for r in 0..m {
                    for c in 0..n {
                        let mut acc = 0.0f32;
                        for i in 0..k {
                            acc += x[r * k + i] * w[c * k + i];
                        }
                        out[r * n + c] = acc;
                    }
                }
                Ok(out)
            }
            phonon_core::CODEC_FP8_E4M3_ROW => {
                let w = phonon_codecs::dequant_fp8_row(bytes, n, k);
                let mut out = vec![0.0f32; m * n];
                for r in 0..m {
                    for c in 0..n {
                        let mut acc = 0.0f32;
                        for i in 0..k {
                            acc += x[r * k + i] * w[c * k + i];
                        }
                        out[r * n + c] = acc;
                    }
                }
                Ok(out)
            }
            _ => Ok(linear_bf16_cpu(x, bytes, m, n, k)),
        }
    }

    fn f32_w(&self, name: &str) -> &[f32] {
        self.f32_weights
            .get(name)
            .unwrap_or_else(|| panic!("missing pre-decoded f32 weight {name}"))
    }

    #[allow(clippy::too_many_arguments)]
    fn hc_mix(
        &mut self,
        hyper_input: &[f32],
        hc_norm: &str,
        mix_down: &str,
        mix_up: &str,
        t: usize,
    ) -> EngineResult<(Vec<f32>, Vec<f32>)> {
        let eps = self.reg.dims.rms_norm_eps;
        if let (
            Some(ws),
            Some(DenseMat::Vram(wn)),
            Some(DenseMat::Vram(wd)),
            Some(DenseMat::Vram(wu)),
        ) = (
            self.hc_ws.as_mut(),
            self.vram_mats.get(hc_norm),
            self.vram_mats.get(mix_down),
            self.vram_mats.get(mix_up),
        ) {
            return ws.hc_mix_gpu(hyper_input, wn, wd, wu, t, eps);
        }
        if let (
            Some(ws),
            Some(DenseMat::Vram(wn)),
            Some(DenseMat::VramFp8Row {
                buf: wd,
                scales_off: wdo,
            }),
            Some(DenseMat::VramFp8Row {
                buf: wu,
                scales_off: wuo,
            }),
        ) = (
            self.hc_ws.as_mut(),
            self.vram_mats.get(hc_norm),
            self.vram_mats.get(mix_down),
            self.vram_mats.get(mix_up),
        ) {
            return ws.hc_mix_fp8_gpu(hyper_input, wn, wd, *wdo, wu, *wuo, t, eps);
        }
        Ok(hc_mix_cpu(
            hyper_input,
            self.f32_w(hc_norm),
            self.f32_w(mix_down),
            self.f32_w(mix_up),
            t,
            self.reg.dims.hc_count,
            self.reg.dims.hidden_size,
            self.reg.dims.hc_lowrank,
            eps,
        ))
    }

    fn hc_combine(
        &mut self,
        hyper_input: &[f32],
        hyper_input_normed: &[f32],
        block_output: &[f32],
        block_inject: &str,
        t: usize,
    ) -> EngineResult<Vec<f32>> {
        if let (Some(ws), Some(DenseMat::Vram(wi))) =
            (self.hc_ws.as_mut(), self.vram_mats.get(block_inject))
        {
            return ws.hc_combine_gpu(hyper_input, hyper_input_normed, block_output, wi, t);
        }
        if let (
            Some(ws),
            Some(DenseMat::VramFp8Row {
                buf: wi,
                scales_off: wio,
            }),
        ) = (self.hc_ws.as_mut(), self.vram_mats.get(block_inject))
        {
            return ws.hc_combine_fp8_gpu(
                hyper_input,
                hyper_input_normed,
                block_output,
                wi,
                *wio,
                t,
            );
        }
        Ok(hc_combine_cpu(
            hyper_input,
            hyper_input_normed,
            block_output,
            self.f32_w(block_inject),
            t,
            self.reg.dims.hc_count,
            self.reg.dims.hidden_size,
        ))
    }

    /// Look up token embeddings `[t, hidden_size]` directly from the mmap'd `embed_tokens`.
    fn embed(&self, token_ids: &[u32]) -> EngineResult<Vec<f32>> {
        let h = self.reg.dims.hidden_size;
        let (_, bytes) = self.weights.tensor_bytes(&self.reg.embed_tokens)?;
        let mut out = vec![0.0f32; token_ids.len() * h];
        for (ti, &tid) in token_ids.iter().enumerate() {
            let row_off = (tid as usize) * h * 2;
            let row_bytes = &bytes[row_off..row_off + h * 2];
            let dst = &mut out[ti * h..(ti + 1) * h];
            for i in 0..h {
                dst[i] = bf16_to_f32(u16::from_le_bytes([row_bytes[2 * i], row_bytes[2 * i + 1]]));
            }
        }
        Ok(out)
    }

    /// Helper: copy a device f32 buffer to host for HookBus when hooks are enabled.
    fn download_dev_f32_for_hook(
        dev: &DeviceBuf,
        pinned: &mut phonon_kernels::PinnedBuf,
        elems: usize,
        stream: &phonon_kernels::CudaStream,
    ) -> EngineResult<Vec<f32>> {
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        let bytes = elems * 4;
        phonon_kernels::copy_d2h_async(dev, 0, &mut pinned.as_mut_slice()[..bytes], stream)
            .map_err(map_err)?;
        phonon_kernels::stream_sync(stream).map_err(map_err)?;
        let slice = unsafe { std::slice::from_raw_parts(pinned.as_ptr() as *const f32, elems) };
        Ok(slice.to_vec())
    }

    /// Expert-amortized macro-batch prefill across multiple 2K micro-chunks (layer-outer,
    /// chunk-inner). Each RAM-resident expert is streamed over PCIe at most ONCE per
    /// macro-batch instead of once per 2K chunk.
    fn forward_macro_chained(
        &mut self,
        slot_id: usize,
        chunks: &[&[u32]],
        out_mode: ChainOutMode,
        snap_boundaries: &[usize],
        macro_ws: &mut MacroPrefillWorkspace,
    ) -> EngineResult<ForwardOut> {
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        let fast_greedy = match out_mode {
            ChainOutMode::LastToken { fast_greedy } => fast_greedy,
            ChainOutMode::SkipLogits => false,
            ChainOutMode::DFlashVerify { .. } => {
                return Err(EngineError::Invalid(
                    "forward_macro_chained does not support DFlashVerify".into(),
                ));
            }
        };
        let total_m: usize = chunks.iter().map(|c| c.len()).sum();
        let h = self.reg.dims.hidden_size;
        let hc = self.reg.dims.hc_count;
        let hdim = hc * h;
        let eps = self.reg.dims.rms_norm_eps;
        let num_layers = self.reg.dims.num_layers;
        let num_experts = self.reg.dims.num_experts;
        let top_k = self.reg.dims.num_experts_per_tok;
        let sh_inter = self.reg.dims.shared_expert_intermediate_size;
        let vocab_size = self.reg.dims.vocab_size;
        let qsa_cfg = QsaConfig::qwen4_default();

        // Prepare snapshot buffers (only when prefix caching is active and boundaries requested).
        let snap_bytes = if !snap_boundaries.is_empty() {
            self.prefix_state_bytes()
        } else {
            0
        };
        let mut pending_snaps: Vec<(usize, phonon_kernels::PinnedBuf, Vec<u32>)> =
            Vec::with_capacity(snap_boundaries.len());
        if !self.prefix_cache.is_disabled_by_budget() {
            for &b in snap_boundaries {
                if self
                    .prefix_cache
                    .has_snapshot(self.prefix_cache.slot_active_tokens(slot_id), b)
                {
                    continue;
                }
                let Some(buf) = self.prefix_cache.alloc_recurrent_pinned(snap_bytes) else {
                    continue;
                };
                pending_snaps.push((b, buf, Vec::new()));
            }
        }

        // Precompute GDN/PLE/QSA-tail byte offsets in PrefixSnapshot layout (matches prefix_snapshot()).
        let mut gdn_snap_off: Vec<Option<(usize, usize)>> = vec![None; num_layers];
        let mut qsa_tail_snap_off: Vec<Option<usize>> = vec![None; num_layers];
        let ple_snap_off: usize;
        {
            let mut off = 0usize;
            for (li, s_opt) in self.slots[slot_id].gdn_states_gpu.iter().enumerate() {
                if let Some(s) = s_opt {
                    let c = s.conv_state.len_bytes();
                    let n = s.ssm_state.len_bytes();
                    gdn_snap_off[li] = Some((off, off + c));
                    off += c + n;
                }
            }
            ple_snap_off = off;
            if let Some(p) = self.slots[slot_id].ple_state_gpu.as_ref() {
                off += p.conv_state.len_bytes();
            }
            for (li, kv_opt) in self.slots[slot_id].kv_caches_gpu.iter().enumerate() {
                if let Some(kv) = kv_opt {
                    qsa_tail_snap_off[li] = Some(off);
                    off += kv.idx_k_raw_tail.len_bytes();
                }
            }
        }

        // Compute embeddings for all micro-chunks upfront (CPU embed table lookup).
        let mut chunk_embs: Vec<Vec<f32>> = Vec::with_capacity(chunks.len());
        for &chunk in chunks {
            chunk_embs.push(self.embed(chunk)?);
        }

        // Precompute PLE n-gram lookups sequentially before layer loop so ngram_context advances cleanly.
        let mut ple_embs_per_chunk: Vec<Option<(Vec<f32>, Vec<u32>)>> =
            Vec::with_capacity(chunks.len());
        let ple_layer_idx = self.reg.layers.iter().position(|l| l.ple.is_some());
        if let Some(pli) = ple_layer_idx {
            let ple = self.reg.layers[pli].ple.as_ref().unwrap();
            let ngram_info = self
                .weights
                .ngram_info()
                .ok_or_else(|| EngineError::Invalid("missing ngram header info".into()))?
                .clone();
            let num_heads = (self.reg.dims.ngram_size - 1) * self.reg.dims.heads_per_ngram;
            let shard_rows = ngram_info.shard_shape[0];
            let head_dim = ngram_info.shard_shape[1];
            for &chunk in chunks {
                let ids = compute_ngram_ids(
                    chunk,
                    &self.slots[slot_id].ple_state.ngram_context,
                    self.reg.dims.eos_token_id,
                    self.reg.dims.heads_per_ngram,
                    &ngram_info.layer_multipliers,
                    &ngram_info.heads_vocab_sizes,
                    &ngram_info.heads_offsets,
                );
                let ple_emb = self.ngram_store.lookup(
                    &ids,
                    num_heads,
                    shard_rows,
                    head_dim,
                    ngram_info.embedding_weight_scale,
                    &self.weights,
                    &ple.ngram_shards,
                )?;
                self.slots[slot_id].ple_state.advance_ngram_context(chunk);
                let ctx_after = self.slots[slot_id].ple_state.ngram_context.clone();
                ple_embs_per_chunk.push(Some((ple_emb, ctx_after)));
            }
        } else {
            for _ in chunks {
                ple_embs_per_chunk.push(None);
            }
        }

        // Borrow disjoint fields of self cleanly.

        let chain = self.chain_ws.as_mut().expect("chain_ws");
        let hc_ws = self.hc_ws.as_mut().expect("hc_ws");
        let gdn_ws = self.gdn_ws.as_mut().expect("gdn_ws");
        let qsa_ws = self.qsa_ws.as_mut().expect("qsa_ws");
        let moe_ws = self.moe_ws.as_mut().expect("moe_ws");
        let pool = self.expert_pool.as_ref().expect("expert_pool");
        let slot = &mut self.slots[slot_id];
        let ple_gpu = slot.ple_state_gpu.as_mut().expect("ple_state_gpu");
        let ple_w = self.ple_weights_gpu.as_ref().expect("ple_weights_gpu");
        let vram_mats = &self.vram_mats;
        let start_pos = slot.pos_cursor;

        let get_mat = |name: &str| -> EngineResult<&DenseMat> {
            match vram_mats.get(name) {
                Some(
                    m @ (DenseMat::Vram(_)
                    | DenseMat::VramInt8Row { .. }
                    | DenseMat::VramFp8Row { .. }),
                ) => Ok(m),
                _ => Err(EngineError::Invalid(format!("missing VRAM mat {name}"))),
            }
        };

        if let Some(df) = self.dflash.as_mut() {
            df.wait_early_tap(&chain.stream)?;
        }

        // Step 0: Upload embeddings -> repeat across 4 HC streams -> store BF16 in macro_ws.hidden_f32_dev.
        {
            let mut tok_off = 0usize;
            for (ci, &chunk) in chunks.iter().enumerate() {
                let t = chunk.len();
                let emb = &chunk_embs[ci];
                let emb_bytes = t * h * 4;
                let emb_u8 =
                    unsafe { std::slice::from_raw_parts(emb.as_ptr() as *const u8, emb_bytes) };
                chain.pinned_io.as_mut_slice()[..emb_bytes].copy_from_slice(emb_u8);
                phonon_kernels::copy_h2d_async(
                    &mut chain.emb_dev,
                    0,
                    &chain.pinned_io.as_slice()[..emb_bytes],
                    &chain.stream,
                )
                .map_err(map_err)?;
                phonon_kernels::embed_repeat_hc_dev(
                    &chain.emb_dev,
                    &mut chain.hidden_a_dev,
                    t,
                    hc,
                    h,
                    &chain.stream,
                )
                .map_err(map_err)?;
                phonon_kernels::copy_d2d_async(
                    &mut macro_ws.hidden_f32_dev,
                    tok_off * hdim * 4,
                    &chain.hidden_a_dev,
                    0,
                    t * hdim * 4,
                    &chain.stream,
                )
                .map_err(map_err)?;
                // Wait before reusing chain.pinned_io for the next chunk's embeddings.
                phonon_kernels::stream_sync(&chain.stream).map_err(map_err)?;
                tok_off += t;
            }
        }

        let prof_enabled = std::env::var("PHONON_PREFILL_PROFILE").ok().as_deref() == Some("1");
        let mut t_hc_ms = 0.0f64;
        let mut t_gdn_proj_ms = 0.0f64;
        let mut t_gdn_core_ms = 0.0f64;
        let mut t_qsa_proj_ms = 0.0f64;
        let mut t_qsa_core_ms = 0.0f64;
        let mut t_shared_ms = 0.0f64;
        let mut t_moe_ms = 0.0f64;
        let prof_t0 = std::time::Instant::now();
        macro_rules! prof_tick {
            ($acc:expr, $t:expr) => {
                if prof_enabled {
                    let _ = phonon_kernels::stream_sync(&chain.stream);
                    $acc += $t.elapsed().as_secs_f64() * 1000.0;
                }
            };
        }
        let mut routed_ids_all: Vec<u32> = Vec::with_capacity(total_m * top_k);
        let mut routed_weights_all: Vec<f32> = Vec::with_capacity(total_m * top_k);
        let last_chunk_len = chunks.last().map(|c| c.len()).unwrap_or(0);

        // Step 1: 40 decoder layers (layer-outer, micro-chunk-inner for attn/HC, macro-batch for MoE!).
        for li in 0..num_layers {
            let layer = &self.reg.layers[li];
            moe_ws.prefetch_layer_ram_experts_macro(pool, li)?;
            routed_ids_all.clear();
            routed_weights_all.clear();

            // Phase A: Attention + MLP HC mix + Router + Shared Expert per micro-chunk.
            let mut tok_off = 0usize;
            for (ci, &chunk) in chunks.iter().enumerate() {
                let t = chunk.len();
                let pos_c = start_pos + tok_off;
                let end_c = pos_c + t;

                let attn_inj_mat = get_mat(layer.attn_hc.block_inject_weight.as_ref().unwrap())?;
                let mlp_inj_mat = get_mat(layer.mlp_hc.block_inject_weight.as_ref().unwrap())?;
                let zero_copy_hc = layer.ple.is_none()
                    && hc == 4
                    && matches!(attn_inj_mat, DenseMat::VramFp8Row { .. });
                let fast_mlp_phase_c =
                    hc == 4 && matches!(mlp_inj_mat, DenseMat::VramFp8Row { .. });

                if !zero_copy_hc {
                    phonon_kernels::copy_d2d_async(
                        &mut chain.hidden_a_dev,
                        0,
                        &macro_ws.hidden_f32_dev,
                        tok_off * hdim * 4,
                        t * hdim * 4,
                        &chain.stream,
                    )
                    .map_err(map_err)?;
                }
                let mut cur_is_a = true;

                // PLE injection at layer 1.
                if let Some(ple) = &layer.ple {
                    let (ple_emb, ctx_after) = ple_embs_per_chunk[ci].as_ref().expect("ple_emb");
                    let ple_bytes = t * h * 4;
                    let ple_u8 = unsafe {
                        std::slice::from_raw_parts(ple_emb.as_ptr() as *const u8, ple_bytes)
                    };
                    chain.pinned_io.as_mut_slice()[..ple_bytes].copy_from_slice(ple_u8);
                    phonon_kernels::copy_h2d_async(
                        &mut chain.ple_emb_dev,
                        0,
                        &chain.pinned_io.as_slice()[..ple_bytes],
                        &chain.stream,
                    )
                    .map_err(map_err)?;
                    get_mat(&ple.key_proj)?.linear_dev_async(
                        &chain.ple_emb_dev,
                        &mut chain.ple_key_dev,
                        t,
                        hdim,
                        h,
                        &chain.stream,
                    )?;
                    get_mat(&ple.value_proj)?.linear_dev_async(
                        &chain.ple_emb_dev,
                        &mut chain.ple_val_dev,
                        t,
                        h,
                        h,
                        &chain.stream,
                    )?;
                    let (h_cur, h_nxt) = (&chain.hidden_a_dev, &mut chain.hidden_b_dev);
                    phonon_kernels::ple_gate_dev(
                        &chain.ple_key_dev,
                        &chain.ple_val_dev,
                        h_cur,
                        &ple_w.norm_key_w,
                        &ple_w.norm_query_w,
                        &ple_w.norm_conv_w,
                        &mut chain.ple_gated_dev,
                        &mut chain.ple_conv_in_dev,
                        t,
                        hc,
                        h,
                        eps,
                        &chain.stream,
                    )
                    .map_err(map_err)?;
                    phonon_kernels::ple_dilated_conv_dev(
                        &mut ple_gpu.conv_state,
                        &chain.ple_conv_in_dev,
                        &ple_w.conv1d_weight,
                        &chain.ple_gated_dev,
                        h_cur,
                        h_nxt,
                        t,
                        ple_gpu.hc_hidden_size,
                        ple_gpu.conv_kernel,
                        ple_gpu.dilation,
                        ple_gpu.conv_state_len,
                        &chain.stream,
                    )
                    .map_err(map_err)?;
                    cur_is_a = false;

                    // Capture PLE state into any snapshot ending at end_c.
                    for (sb, sbuf, sngram) in &mut pending_snaps {
                        if *sb == end_c {
                            let c = ple_gpu.conv_state.len_bytes();
                            phonon_kernels::copy_d2h_async(
                                &ple_gpu.conv_state,
                                0,
                                &mut sbuf.as_mut_slice()[ple_snap_off..ple_snap_off + c],
                                &chain.stream,
                            )
                            .map_err(map_err)?;
                            *sngram = ctx_after.clone();
                        }
                    }
                }

                let pt = std::time::Instant::now();
                // Attention HC mix.
                if zero_copy_hc {
                    hc_ws.hc_mix_mat_offset_dev(
                        &macro_ws.hidden_f32_dev,
                        tok_off * hdim,
                        get_mat(&layer.attn_hc.hc_norm)?,
                        get_mat(&layer.attn_hc.input_mix_weight_down)?,
                        get_mat(&layer.attn_hc.input_mix_weight_up)?,
                        &mut chain.normed_dev,
                        &mut chain.block_in_dev,
                        t,
                        eps,
                        &chain.stream,
                    )?;
                } else {
                    let h_cur = if cur_is_a {
                        &chain.hidden_a_dev
                    } else {
                        &chain.hidden_b_dev
                    };
                    hc_ws.hc_mix_mat_dev(
                        h_cur,
                        get_mat(&layer.attn_hc.hc_norm)?,
                        get_mat(&layer.attn_hc.input_mix_weight_down)?,
                        get_mat(&layer.attn_hc.input_mix_weight_up)?,
                        &mut chain.normed_dev,
                        &mut chain.block_in_dev,
                        t,
                        eps,
                        &chain.stream,
                    )?;
                }

                // DFlash tap capture on the last micro-chunk only.
                if ci + 1 == chunks.len()
                    && let Some(df) = self.dflash.as_mut()
                    && let Some(tap_idx) = df.weights.tap_slot_for_layer(li)
                {
                    let n_cap = t.min(df.max_taps_tokens);
                    let src_off = t - n_cap;
                    phonon_kernels::dflash2::dflash2_scatter_tap_dev(
                        &chain.block_in_dev,
                        &mut df.taps_dev,
                        src_off,
                        n_cap,
                        h,
                        tap_idx,
                        df.weights.params.num_tap_layers,
                        &chain.stream,
                    )
                    .map_err(map_err)?;
                }

                prof_tick!(t_hc_ms, pt);
                // Attention block: GDN or QSA.
                match layer.kind {
                    LayerKind::Gdn => {
                        let pt_g = std::time::Instant::now();
                        let g = layer.gdn.as_ref().unwrap();
                        crate::dense::linear_fused4_dev_async(
                            &chain.block_in_dev,
                            (get_mat(&g.in_proj_qkv)?, &mut chain.attn_qkv_dev, 8192),
                            (get_mat(&g.in_proj_a)?, &mut chain.attn_a_dev, 32),
                            (get_mat(&g.in_proj_b)?, &mut chain.attn_b_dev, 32),
                            (get_mat(&g.in_proj_z)?, &mut chain.attn_z_dev, 4096),
                            t,
                            h,
                            &chain.stream,
                        )?;
                        prof_tick!(t_gdn_proj_ms, pt_g);
                        let pt_gc = std::time::Instant::now();
                        gdn_ws.forward_seq_dev(
                            slot.gdn_states_gpu[li].as_mut().unwrap(),
                            self.gdn_weights_gpu[li].as_ref().unwrap(),
                            &chain.attn_qkv_dev,
                            &chain.attn_a_dev,
                            &chain.attn_b_dev,
                            &chain.attn_z_dev,
                            &mut chain.attn_core_dev,
                            t,
                            &chain.stream,
                        )?;
                        // Capture GDN state into any snapshot ending at end_c.
                        if let Some((conv_off, ssm_off)) = gdn_snap_off[li] {
                            let gs = slot.gdn_states_gpu[li].as_ref().unwrap();
                            let c = gs.conv_state.len_bytes();
                            let n = gs.ssm_state.len_bytes();
                            for (sb, sbuf, _) in &mut pending_snaps {
                                if *sb == end_c {
                                    let dst = sbuf.as_mut_slice();
                                    phonon_kernels::copy_d2h_async(
                                        &gs.conv_state,
                                        0,
                                        &mut dst[conv_off..conv_off + c],
                                        &chain.stream,
                                    )
                                    .map_err(map_err)?;
                                    phonon_kernels::copy_d2h_async(
                                        &gs.ssm_state,
                                        0,
                                        &mut dst[ssm_off..ssm_off + n],
                                        &chain.stream,
                                    )
                                    .map_err(map_err)?;
                                }
                            }
                        }
                        prof_tick!(t_gdn_core_ms, pt_gc);
                        let pt_go = std::time::Instant::now();
                        get_mat(&g.out_proj)?.linear_dev_async(
                            &chain.attn_core_dev,
                            &mut chain.block_out_dev,
                            t,
                            h,
                            4096,
                            &chain.stream,
                        )?;
                        prof_tick!(t_gdn_proj_ms, pt_go);
                    }
                    LayerKind::Qsa => {
                        let pt_q = std::time::Instant::now();
                        let q = layer.qsa.as_ref().unwrap();
                        crate::dense::linear_fused3_dev_async(
                            &chain.block_in_dev,
                            (get_mat(&q.q_proj)?, &mut chain.attn_qkv_dev, 8192),
                            (get_mat(&q.k_proj)?, &mut chain.attn_a_dev, 512),
                            (get_mat(&q.v_proj)?, &mut chain.attn_b_dev, 512),
                            t,
                            h,
                            &chain.stream,
                        )?;
                        let idx_mat = if qsa_ws.indexer_enabled() {
                            get_mat(&q.indexer_qk_proj).ok()
                        } else {
                            None
                        };
                        if let Some(im) = idx_mat {
                            let idx_buf = qsa_ws.ensure_indexer_qk_buf(&qsa_cfg)?;
                            im.linear_dev_async(
                                &chain.block_in_dev,
                                idx_buf,
                                t,
                                (qsa_cfg.indexer_n_heads + 1) * qsa_cfg.indexer_head_dim,
                                h,
                                &chain.stream,
                            )?;
                        }
                        prof_tick!(t_qsa_proj_ms, pt_q);
                        let pt_qc = std::time::Instant::now();
                        if idx_mat.is_some() {
                            qsa_ws.forward_chunk_indexed_dev(
                                &qsa_cfg,
                                slot.kv_caches_gpu[li].as_mut().unwrap(),
                                self.qsa_weights_gpu[li].as_ref().unwrap(),
                                &chain.attn_qkv_dev,
                                &chain.attn_a_dev,
                                &chain.attn_b_dev,
                                &mut chain.attn_core_dev,
                                pos_c,
                                t,
                                &chain.stream,
                            )?;
                        } else {
                            qsa_ws.forward_chunk_dev(
                                &qsa_cfg,
                                slot.kv_caches_gpu[li].as_mut().unwrap(),
                                self.qsa_weights_gpu[li].as_ref().unwrap(),
                                &chain.attn_qkv_dev,
                                &chain.attn_a_dev,
                                &chain.attn_b_dev,
                                &mut chain.attn_core_dev,
                                pos_c,
                                t,
                                &chain.stream,
                            )?;
                        }
                        if let Some(tail_off) = qsa_tail_snap_off[li] {
                            let kv = slot.kv_caches_gpu[li].as_ref().unwrap();
                            let c = kv.idx_k_raw_tail.len_bytes();
                            for (sb, sbuf, _) in &mut pending_snaps {
                                if *sb == end_c {
                                    phonon_kernels::copy_d2h_async(
                                        &kv.idx_k_raw_tail,
                                        0,
                                        &mut sbuf.as_mut_slice()[tail_off..tail_off + c],
                                        &chain.stream,
                                    )
                                    .map_err(map_err)?;
                                }
                            }
                        }
                        prof_tick!(t_qsa_core_ms, pt_qc);
                        let pt_qo = std::time::Instant::now();
                        get_mat(&q.o_proj)?.linear_dev_async(
                            &chain.attn_core_dev,
                            &mut chain.block_out_dev,
                            t,
                            h,
                            4096,
                            &chain.stream,
                        )?;
                        prof_tick!(t_qsa_proj_ms, pt_qo);
                    }
                }

                let pt_hc2 = std::time::Instant::now();
                // Attention HC combine -> post-attn hidden in macro_ws.hidden_f32_dev + MLP HC mix.
                let mut fused_mlp_inj = false;
                if zero_copy_hc {
                    let mlp_inj_opt = if fast_mlp_phase_c {
                        Some((mlp_inj_mat, &mut macro_ws.mlp_inj_dev, tok_off))
                    } else {
                        None
                    };
                    let fused = hc_ws.hc_combine_and_mix_mat_offset_inplace_dev(
                        &mut macro_ws.hidden_f32_dev,
                        tok_off * hdim,
                        &mut chain.normed_dev,
                        &chain.block_out_dev,
                        attn_inj_mat,
                        get_mat(&layer.mlp_hc.hc_norm)?,
                        get_mat(&layer.mlp_hc.input_mix_weight_down)?,
                        get_mat(&layer.mlp_hc.input_mix_weight_up)?,
                        &mut chain.block_in_dev,
                        mlp_inj_opt,
                        t,
                        eps,
                        &chain.stream,
                    )?;
                    if fused {
                        fused_mlp_inj = fast_mlp_phase_c;
                    } else {
                        hc_ws.hc_combine_mat_offset_inplace_dev(
                            &mut macro_ws.hidden_f32_dev,
                            tok_off * hdim,
                            &chain.normed_dev,
                            &chain.block_out_dev,
                            attn_inj_mat,
                            t,
                            &chain.stream,
                        )?;
                        hc_ws.hc_mix_mat_offset_dev(
                            &macro_ws.hidden_f32_dev,
                            tok_off * hdim,
                            get_mat(&layer.mlp_hc.hc_norm)?,
                            get_mat(&layer.mlp_hc.input_mix_weight_down)?,
                            get_mat(&layer.mlp_hc.input_mix_weight_up)?,
                            &mut chain.normed_dev,
                            &mut chain.block_in_dev,
                            t,
                            eps,
                            &chain.stream,
                        )?;
                    }
                } else {
                    {
                        let (h_cur, h_nxt) = if cur_is_a {
                            (&chain.hidden_a_dev, &mut chain.hidden_b_dev)
                        } else {
                            (&chain.hidden_b_dev, &mut chain.hidden_a_dev)
                        };
                        hc_ws.hc_combine_mat_dev(
                            h_cur,
                            &chain.normed_dev,
                            &chain.block_out_dev,
                            attn_inj_mat,
                            h_nxt,
                            t,
                            &chain.stream,
                        )?;
                        cur_is_a = !cur_is_a;
                    }
                    let h_post_attn = if cur_is_a {
                        &chain.hidden_a_dev
                    } else {
                        &chain.hidden_b_dev
                    };
                    phonon_kernels::copy_d2d_async(
                        &mut macro_ws.hidden_f32_dev,
                        tok_off * hdim * 4,
                        h_post_attn,
                        0,
                        t * hdim * 4,
                        &chain.stream,
                    )
                    .map_err(map_err)?;

                    hc_ws.hc_mix_mat_dev(
                        h_post_attn,
                        get_mat(&layer.mlp_hc.hc_norm)?,
                        get_mat(&layer.mlp_hc.input_mix_weight_down)?,
                        get_mat(&layer.mlp_hc.input_mix_weight_up)?,
                        &mut chain.normed_dev,
                        &mut chain.block_in_dev,
                        t,
                        eps,
                        &chain.stream,
                    )?;
                }
                if fast_mlp_phase_c && !fused_mlp_inj {
                    hc_ws.hc_compute_inj_mat_dev(
                        &chain.normed_dev,
                        mlp_inj_mat,
                        &mut macro_ws.mlp_inj_dev,
                        tok_off,
                        t,
                        &chain.stream,
                    )?;
                }
                phonon_kernels::copy_d2d_async(
                    &mut macro_ws.mlp_in_dev,
                    tok_off * h * 4,
                    &chain.block_in_dev,
                    0,
                    t * h * 4,
                    &chain.stream,
                )
                .map_err(map_err)?;

                // Router gate + GPU topk_softmax.
                get_mat(&layer.moe_dense.router_gate)?.linear_dev_async(
                    &chain.block_in_dev,
                    &mut chain.router_logits_dev,
                    t,
                    num_experts,
                    h,
                    &chain.stream,
                )?;
                phonon_kernels::router_topk_softmax_mapped_dev(
                    &chain.router_logits_dev,
                    &mut chain.pinned_router_ids,
                    &mut chain.pinned_router_weights,
                    t,
                    num_experts,
                    top_k,
                    true,
                    &chain.stream,
                )
                .map_err(map_err)?;

                prof_tick!(t_hc_ms, pt_hc2);
                let pt_sh = std::time::Instant::now();
                // Shared expert -> initialize macro_ws.moe_out_dev[tok_off..tok_off+t].
                get_mat(&layer.moe_dense.shared_gate_proj)?.linear_dev_async(
                    &chain.block_in_dev,
                    &mut chain.shared_gate_dev,
                    t,
                    sh_inter,
                    h,
                    &chain.stream,
                )?;
                get_mat(&layer.moe_dense.shared_up_proj)?.linear_dev_async(
                    &chain.block_in_dev,
                    &mut chain.shared_up_dev,
                    t,
                    sh_inter,
                    h,
                    &chain.stream,
                )?;
                phonon_kernels::silu_mul_dev(
                    &chain.shared_gate_dev,
                    &chain.shared_up_dev,
                    &mut chain.shared_mid_dev,
                    t * sh_inter,
                    &chain.stream,
                )
                .map_err(map_err)?;
                get_mat(&layer.moe_dense.shared_down_proj)?.linear_dev_async(
                    &chain.shared_mid_dev,
                    &mut chain.shared_down_dev,
                    t,
                    h,
                    sh_inter,
                    &chain.stream,
                )?;
                get_mat(&layer.moe_dense.shared_expert_gate)?.linear_dev_async(
                    &chain.block_in_dev,
                    &mut chain.shared_sgate_dev,
                    t,
                    1,
                    h,
                    &chain.stream,
                )?;
                phonon_kernels::moe_init_from_shared_dev(
                    &chain.shared_down_dev,
                    &chain.shared_sgate_dev,
                    &mut macro_ws.moe_out_dev,
                    tok_off,
                    t,
                    h,
                    &chain.stream,
                )
                .map_err(map_err)?;

                prof_tick!(t_shared_ms, pt_sh);
                // Sync to read this micro-chunk's routed_ids/weights before next micro-chunk overwrites pinned_router_*.
                phonon_kernels::stream_sync(&chain.stream).map_err(map_err)?;
                let rids = unsafe {
                    std::slice::from_raw_parts(
                        chain.pinned_router_ids.as_ptr() as *const u32,
                        t * top_k,
                    )
                };
                let rwts = unsafe {
                    std::slice::from_raw_parts(
                        chain.pinned_router_weights.as_ptr() as *const f32,
                        t * top_k,
                    )
                };
                for &eid in rids {
                    self.observed_profile.record(li, eid as usize, 1);
                }
                routed_ids_all.extend_from_slice(rids);
                routed_weights_all.extend_from_slice(rwts);

                tok_off += t;
            }

            let pt_moe = std::time::Instant::now();
            // Phase B: Expert-amortized MoE across ALL total_m tokens at once!
            moe_ws.forward_layer_macro_dev(
                &self.weights,
                pool,
                li,
                &macro_ws.mlp_in_dev,
                &routed_ids_all,
                &routed_weights_all,
                &mut macro_ws.moe_out_dev,
                total_m,
                &chain.stream,
            )?;

            prof_tick!(t_moe_ms, pt_moe);
            let pt_hc3 = std::time::Instant::now();
            // Phase C: MLP HC combine.
            let mlp_inj_mat_c = get_mat(layer.mlp_hc.block_inject_weight.as_ref().unwrap())?;
            if hc == 4 && matches!(mlp_inj_mat_c, DenseMat::VramFp8Row { .. }) {
                phonon_kernels::hc_combine_precomp_inj_fixed_inplace_dev(
                    &mut macro_ws.hidden_f32_dev,
                    &macro_ws.moe_out_dev,
                    &macro_ws.mlp_inj_dev,
                    total_m,
                    hc,
                    h,
                    &chain.stream,
                )
                .map_err(map_err)?;
                if li + 1 == num_layers {
                    // Copy just the final token (32 KB) to hidden_b_dev for final_hc_mixer compatibility.
                    phonon_kernels::copy_d2d_async(
                        &mut chain.hidden_b_dev,
                        (last_chunk_len - 1) * hdim * 4,
                        &macro_ws.hidden_f32_dev,
                        (total_m - 1) * hdim * 4,
                        hdim * 4,
                        &chain.stream,
                    )
                    .map_err(map_err)?;
                    self.last_chain_cur_is_a = false;
                }
            } else {
                let mut tok_off_c = 0usize;
                for (ci, &chunk) in chunks.iter().enumerate() {
                    let t = chunk.len();
                    phonon_kernels::copy_d2d_async(
                        &mut chain.hidden_a_dev,
                        0,
                        &macro_ws.hidden_f32_dev,
                        tok_off_c * hdim * 4,
                        t * hdim * 4,
                        &chain.stream,
                    )
                    .map_err(map_err)?;
                    phonon_kernels::grouped_gemma_rmsnorm_bf16w_dev(
                        &chain.hidden_a_dev,
                        get_mat(&layer.mlp_hc.hc_norm)?.bf16_buf()?,
                        &mut chain.normed_dev,
                        t,
                        hc,
                        h,
                        eps,
                        &chain.stream,
                    )
                    .map_err(map_err)?;
                    phonon_kernels::moe_fixed_to_f32_slice_dev(
                        &macro_ws.moe_out_dev,
                        tok_off_c * h,
                        &mut chain.block_out_dev,
                        t * h,
                        &chain.stream,
                    )
                    .map_err(map_err)?;
                    hc_ws.hc_combine_mat_dev(
                        &chain.hidden_a_dev,
                        &chain.normed_dev,
                        &chain.block_out_dev,
                        mlp_inj_mat_c,
                        &mut chain.hidden_b_dev,
                        t,
                        &chain.stream,
                    )?;
                    if li + 1 < num_layers {
                        phonon_kernels::copy_d2d_async(
                            &mut macro_ws.hidden_f32_dev,
                            tok_off_c * hdim * 4,
                            &chain.hidden_b_dev,
                            0,
                            t * hdim * 4,
                            &chain.stream,
                        )
                        .map_err(map_err)?;
                    } else if ci + 1 == chunks.len() {
                        self.last_chain_cur_is_a = false;
                    }
                    tok_off_c += t;
                }
            }
            prof_tick!(t_hc_ms, pt_hc3);
        }

        if prof_enabled {
            let total_ms = prof_t0.elapsed().as_secs_f64() * 1000.0;
            let accounted = t_hc_ms
                + t_gdn_proj_ms
                + t_gdn_core_ms
                + t_qsa_proj_ms
                + t_qsa_core_ms
                + t_shared_ms
                + t_moe_ms;
            let t_other_ms = (total_ms - accounted).max(0.0);
            eprintln!(
                "[prefill-profile] pos={}..{} (M={}): total={:.1}ms | moe={:.1}ms ({:.1}%) | qsa_core={:.1}ms ({:.1}%) | gdn_core={:.1}ms ({:.1}%) | hc={:.1}ms ({:.1}%) | gdn_proj={:.1}ms ({:.1}%) | qsa_proj={:.1}ms ({:.1}%) | shared={:.1}ms ({:.1}%) | other={:.1}ms ({:.1}%)",
                slot.pos_cursor,
                slot.pos_cursor + total_m,
                total_m,
                total_ms,
                t_moe_ms,
                100.0 * t_moe_ms / total_ms,
                t_qsa_core_ms,
                100.0 * t_qsa_core_ms / total_ms,
                t_gdn_core_ms,
                100.0 * t_gdn_core_ms / total_ms,
                t_hc_ms,
                100.0 * t_hc_ms / total_ms,
                t_gdn_proj_ms,
                100.0 * t_gdn_proj_ms / total_ms,
                t_qsa_proj_ms,
                100.0 * t_qsa_proj_ms / total_ms,
                t_shared_ms,
                100.0 * t_shared_ms / total_ms,
                t_other_ms,
                100.0 * t_other_ms / total_ms,
            );
        }

        slot.pos_cursor += total_m;
        if let Some(df) = self.dflash.as_ref() {
            self.dflash_last_captured_len = last_chunk_len.min(df.max_taps_tokens);
            self.dflash_last_captured_end_pos = slot.pos_cursor;
            self.dflash_last_captured_slot = Some(slot_id);
        }

        // Finalize any captured prefix snapshots (KV is append-only across micro-chunks,
        // so we capture each new edge's KV slice now after all layers finished).
        if !pending_snaps.is_empty() {
            phonon_kernels::stream_sync(&chain.stream).map_err(map_err)?;
            let specs: Vec<KvLayerSpec> = self.slots[slot_id]
                .kv_caches_gpu
                .iter()
                .flatten()
                .map(KvLayerSpec::from_kv)
                .collect();
            let tokens = self.prefix_cache.slot_active_tokens(slot_id).to_vec();
            let chunk_grid = self.prefill_chunk;
            let stream = &chain.stream;
            let slots = &self.slots;
            for (boundary, buf, ngram) in pending_snaps {
                if boundary <= tokens.len() {
                    self.prefix_cache
                        .set_slot_resident_tokens(slot_id, tokens[..boundary].to_vec());
                }
                self.prefix_cache.insert_snapshot(
                    slot_id,
                    &tokens,
                    boundary,
                    RecurrentSnap {
                        buf: CacheBuf::Pinned(buf),
                        ngram,
                    },
                    &specs,
                    chunk_grid,
                    Some(stream),
                    |owner_sid, start, end, dst| {
                        capture_kv_slice_async(
                            &slots[owner_sid].kv_caches_gpu,
                            start,
                            end,
                            dst,
                            stream,
                        )?;
                        phonon_kernels::stream_sync(stream).map_err(map_err)
                    },
                )?;
            }
        }

        if matches!(out_mode, ChainOutMode::SkipLogits) {
            return Ok(ForwardOut::Logits(Vec::new()));
        }

        // Final HC mixer + LM head on the last token of hidden_b_dev.
        hc_ws.hc_mix_mat_offset_dev(
            &chain.hidden_b_dev,
            (last_chunk_len - 1) * hdim,
            get_mat(&self.reg.final_hc_mixer.hc_norm)?,
            get_mat(&self.reg.final_hc_mixer.input_mix_weight_down)?,
            get_mat(&self.reg.final_hc_mixer.input_mix_weight_up)?,
            &mut chain.normed_dev,
            &mut chain.block_in_dev,
            1,
            eps,
            &chain.stream,
        )?;

        if fast_greedy {
            let lm_mat = get_mat(&self.reg.lm_head)?;
            if let DenseMat::VramInt8Row { buf, scales_off } = lm_mat
                && (h & 15) == 0
            {
                phonon_kernels::lm_head_int8_row_argmax_top5_dev(
                    &chain.block_in_dev,
                    buf,
                    *scales_off,
                    &mut chain.argmax_scratch_dev,
                    &mut chain.argmax_ids_dev,
                    &mut chain.argmax_lps_dev,
                    1,
                    vocab_size,
                    h,
                    &chain.stream,
                )
                .map_err(map_err)?;
            } else {
                lm_mat.linear_dev_async(
                    &chain.block_in_dev,
                    &mut chain.logits_dev,
                    1,
                    vocab_size,
                    h,
                    &chain.stream,
                )?;
                phonon_kernels::argmax_top5_dev(
                    &chain.logits_dev,
                    &mut chain.argmax_scratch_dev,
                    &mut chain.argmax_ids_dev,
                    &mut chain.argmax_lps_dev,
                    vocab_size,
                    &chain.stream,
                )
                .map_err(map_err)?;
            }
            phonon_kernels::copy_d2h_async(
                &chain.argmax_ids_dev,
                0,
                &mut chain.pinned_top5.as_mut_slice()[0..20],
                &chain.stream,
            )
            .map_err(map_err)?;
            phonon_kernels::copy_d2h_async(
                &chain.argmax_lps_dev,
                0,
                &mut chain.pinned_top5.as_mut_slice()[20..40],
                &chain.stream,
            )
            .map_err(map_err)?;
            phonon_kernels::stream_sync_poll(&chain.router_done_ev, &chain.stream)
                .map_err(map_err)?;
            let ids =
                unsafe { std::slice::from_raw_parts(chain.pinned_top5.as_ptr() as *const u32, 5) };
            let lps = unsafe {
                std::slice::from_raw_parts(chain.pinned_top5.as_ptr().add(20) as *const f32, 5)
            };
            let top5: Vec<(u32, f32)> = (0..5).map(|i| (ids[i], lps[i])).collect();
            Ok(ForwardOut::GreedyTop5(ids[0], lps[0], top5))
        } else {
            get_mat(&self.reg.lm_head)?.linear_dev_async(
                &chain.block_in_dev,
                &mut chain.logits_dev,
                1,
                vocab_size,
                h,
                &chain.stream,
            )?;
            let lbytes = vocab_size * 4;
            phonon_kernels::copy_d2h_async(
                &chain.logits_dev,
                0,
                &mut chain.pinned_io.as_mut_slice()[..lbytes],
                &chain.stream,
            )
            .map_err(map_err)?;
            phonon_kernels::stream_sync(&chain.stream).map_err(map_err)?;
            let lslice = unsafe {
                std::slice::from_raw_parts(chain.pinned_io.as_ptr() as *const f32, vocab_size)
            };
            Ok(ForwardOut::Logits(lslice.to_vec()))
        }
    }

    /// Run a sequence of prefill chunks, batching consecutive chunks into expert-amortized
    /// macro-batches when enabled and eligible. Returns `Ok(None)` if cancelled.
    #[allow(clippy::too_many_arguments)]
    fn prefill_chunks_chained(
        &mut self,
        chunks: &[&[u32]],
        start: usize,
        prefix_usable: bool,
        fast_greedy: bool,
        hooks: &mut HookBus,
        record_routed: bool,
        check_cancel: bool,
    ) -> EngineResult<Option<(ForwardOut, Vec<Vec<Vec<u32>>>)>> {
        let mut last_out = ForwardOut::Logits(Vec::new());
        let mut routed_all: Vec<Vec<Vec<u32>>> = Vec::new();
        let can_macro_base = self.macro_max_tokens > self.prefill_chunk
            && chunks.len() >= 2
            && !hooks.is_enabled()
            && !record_routed
            && self.prefix_cache_mode != PrefixCacheMode::Exact;

        // Ephemerally allocate MacroPrefillWorkspace for the duration of this multi-chunk prefill
        // only, leaving >=256 MiB VRAM headroom, then sync + free it before decode starts.
        let (mut ephemeral_macro_ws, macro_max) = if can_macro_base {
            let hc = self.reg.dims.hc_count;
            let h = self.reg.dims.hidden_size;
            let total_toks: usize = chunks.iter().map(|c| c.len()).sum();
            let desired = self.macro_max_tokens.min(total_toks);
            let free_vram = phonon_kernels::mem_get_info().map(|(f, _)| f).unwrap_or(0);
            let headroom = 192 * MIB;
            let budget = free_vram.saturating_sub(headroom);
            let bytes_per_tok = MacroPrefillWorkspace::bytes_for(1, hc, h);
            let max_fit = budget.checked_div(bytes_per_tok).unwrap_or(0).min(desired);
            // Need enough capacity for at least the first two chunks to amortize experts.
            let min_two = chunks[0].len() + chunks[1].len();
            if max_fit >= min_two {
                match MacroPrefillWorkspace::new(max_fit, hc, h) {
                    Ok(ws) => (Some(ws), max_fit),
                    Err(_) => (None, 0),
                }
            } else {
                (None, 0)
            }
        } else {
            (None, 0)
        };

        let mut ci = 0usize;
        let mut chunk_end = start;
        while ci < chunks.len() {
            if check_cancel
                && let Some(ref cf) = self.cancel_flag
                && cf.load(std::sync::atomic::Ordering::Relaxed)
            {
                if ephemeral_macro_ws.is_some()
                    && let Some(chain) = self.chain_ws.as_ref()
                {
                    let _ = phonon_kernels::stream_sync(&chain.stream);
                }
                drop(ephemeral_macro_ws);
                return Ok(None);
            }

            if let Some(macro_ws) = ephemeral_macro_ws.as_mut() {
                // Group consecutive chunks whose total length <= macro_max.
                let mut end_ci = ci;
                let mut batch_toks = 0usize;
                while end_ci < chunks.len() && batch_toks + chunks[end_ci].len() <= macro_max {
                    batch_toks += chunks[end_ci].len();
                    end_ci += 1;
                }
                if end_ci - ci >= 2 {
                    let batch = &chunks[ci..end_ci];
                    let is_last = end_ci == chunks.len();
                    let mode = if is_last {
                        ChainOutMode::LastToken { fast_greedy }
                    } else {
                        ChainOutMode::SkipLogits
                    };
                    let mut snap_bounds = Vec::new();
                    if prefix_usable && self.prefix_cache_mode.is_enabled() {
                        let mut b = chunk_end;
                        for &c in batch {
                            b += c.len();
                            if prefix_restorable(b, self.prefill_chunk, self.prefix_cache_mode) {
                                snap_bounds.push(b);
                            }
                        }
                    }
                    last_out =
                        self.forward_macro_chained(0, batch, mode, &snap_bounds, macro_ws)?;
                    if let Some(p) = &self.prefill_progress {
                        p.fetch_add(batch_toks, std::sync::atomic::Ordering::Relaxed);
                    }
                    chunk_end += batch_toks;
                    ci = end_ci;
                    continue;
                }
            }

            let chunk = chunks[ci];
            let is_last = ci + 1 == chunks.len();
            let mode = if is_last {
                ChainOutMode::LastToken { fast_greedy }
            } else {
                ChainOutMode::SkipLogits
            };
            let (out, rc) = self.forward_chunk_chained_ex(0, chunk, hooks, record_routed, mode)?;
            last_out = out;
            if record_routed {
                routed_all.extend(rc);
            }
            if let Some(p) = &self.prefill_progress {
                p.fetch_add(chunk.len(), std::sync::atomic::Ordering::Relaxed);
            }
            chunk_end += chunk.len();
            if prefix_usable
                && prefix_restorable(chunk_end, self.prefill_chunk, self.prefix_cache_mode)
            {
                self.prefix_snapshot(chunk_end)?;
            }
            ci += 1;
        }
        if ephemeral_macro_ws.is_some()
            && let Some(chain) = self.chain_ws.as_ref()
        {
            phonon_kernels::stream_sync(&chain.stream)
                .map_err(|e| EngineError::Cuda(e.to_string()))?;
        }
        drop(ephemeral_macro_ws);
        if prefix_usable
            && self.prefix_cache_mode.is_enabled()
            && chunk_end <= self.prefix_cache.slot_active_tokens(0).len()
        {
            let toks = self.prefix_cache.slot_active_tokens(0)[..chunk_end].to_vec();
            self.prefix_cache.set_slot_resident_tokens(0, toks);
        }
        Ok(Some((last_out, routed_all)))
    }

    fn forward_chunk_chained(
        &mut self,
        slot_id: usize,
        token_ids: &[u32],
        hooks: &mut HookBus,
        record_routed: bool,
        fast_greedy: bool,
    ) -> EngineResult<(ForwardOut, Vec<Vec<Vec<u32>>>)> {
        self.forward_chunk_chained_ex(
            slot_id,
            token_ids,
            hooks,
            record_routed,
            ChainOutMode::LastToken { fast_greedy },
        )
    }

    fn forward_chunk_chained_ex(
        &mut self,
        slot_id: usize,
        token_ids: &[u32],
        hooks: &mut HookBus,
        record_routed: bool,
        out_mode: ChainOutMode,
    ) -> EngineResult<(ForwardOut, Vec<Vec<Vec<u32>>>)> {
        let is_dflash_verify = matches!(out_mode, ChainOutMode::DFlashVerify { .. });
        let fast_greedy = match out_mode {
            ChainOutMode::LastToken { fast_greedy }
            | ChainOutMode::DFlashVerify { fast_greedy } => fast_greedy,
            ChainOutMode::SkipLogits => false,
        };
        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        let t = token_ids.len();
        let h = self.reg.dims.hidden_size;
        let hc = self.reg.dims.hc_count;
        let hdim = hc * h;
        let eps = self.reg.dims.rms_norm_eps;
        let num_layers = self.reg.dims.num_layers;
        let num_experts = self.reg.dims.num_experts;
        let top_k = self.reg.dims.num_experts_per_tok;
        let sh_inter = self.reg.dims.shared_expert_intermediate_size;
        let vocab_size = self.reg.dims.vocab_size;

        let emb = self.embed(token_ids)?;
        hooks.record("embed", &[t, h], &emb);

        let mut routed_chunk = if record_routed {
            vec![vec![Vec::new(); num_layers]; t]
        } else {
            Vec::new()
        };

        let layer_dump_set = [0usize, 1, 2, 3, 39];
        let qsa_cfg = QsaConfig::qwen4_default();

        // Borrow disjoint fields of self cleanly
        let chain = self.chain_ws.as_mut().expect("chain_ws");
        let hc_ws = self.hc_ws.as_mut().expect("hc_ws");
        let gdn_ws = self.gdn_ws.as_mut().expect("gdn_ws");
        let qsa_ws = self.qsa_ws.as_mut().expect("qsa_ws");
        let moe_ws = self.moe_ws.as_mut().expect("moe_ws");
        let pool = self.expert_pool.as_ref().expect("expert_pool");
        let slot = &mut self.slots[slot_id];
        let ple_gpu = slot.ple_state_gpu.as_mut().expect("ple_state_gpu");
        let ple_w = self.ple_weights_gpu.as_ref().expect("ple_weights_gpu");
        let vram_mats = &self.vram_mats;

        let get_mat = |name: &str| -> EngineResult<&DenseMat> {
            match vram_mats.get(name) {
                Some(
                    m @ (DenseMat::Vram(_)
                    | DenseMat::VramInt8Row { .. }
                    | DenseMat::VramFp8Row { .. }),
                ) => Ok(m),
                _ => Err(EngineError::Invalid(format!("missing VRAM mat {name}"))),
            }
        };

        if let Some(df) = self.dflash.as_mut() {
            df.wait_early_tap(&chain.stream)?;
        }

        // Fast path: device-side MoE routing + 0 per-layer host syncs + full-model CUDA graph (T = 1..=8).
        let use_dev_moe = t <= 8
            && !hooks.is_enabled()
            && !record_routed
            && chain.dev_moe_enabled
            && pool.can_device_plan()
            && (!is_dflash_verify || self.dflash.is_some());
        if use_dev_moe {
            // Upload token embeddings H2D
            let emb_bytes = t * h * 4;
            let emb_u8 =
                unsafe { std::slice::from_raw_parts(emb.as_ptr() as *const u8, emb_bytes) };
            chain.pinned_io.as_mut_slice()[..emb_bytes].copy_from_slice(emb_u8);
            phonon_kernels::copy_h2d_async(
                &mut chain.emb_dev,
                0,
                &chain.pinned_io.as_slice()[..emb_bytes],
                &chain.stream,
            )
            .map_err(map_err)?;

            // Pre-compute PLE n-gram lookup on CPU and upload H2D before graph launch
            let mut has_ple_layer = false;
            for layer in &self.reg.layers {
                if let Some(ple) = &layer.ple {
                    has_ple_layer = true;
                    let ngram_info = self
                        .weights
                        .ngram_info()
                        .ok_or_else(|| EngineError::Invalid("missing ngram header info".into()))?
                        .clone();
                    let ids = compute_ngram_ids(
                        token_ids,
                        &slot.ple_state.ngram_context,
                        self.reg.dims.eos_token_id,
                        self.reg.dims.heads_per_ngram,
                        &ngram_info.layer_multipliers,
                        &ngram_info.heads_vocab_sizes,
                        &ngram_info.heads_offsets,
                    );
                    let num_heads = (self.reg.dims.ngram_size - 1) * self.reg.dims.heads_per_ngram;
                    let shard_rows = ngram_info.shard_shape[0];
                    let head_dim = ngram_info.shard_shape[1];
                    let ple_emb = self.ngram_store.lookup(
                        &ids,
                        num_heads,
                        shard_rows,
                        head_dim,
                        ngram_info.embedding_weight_scale,
                        &self.weights,
                        &ple.ngram_shards,
                    )?;
                    let ple_bytes = t * h * 4;
                    let ple_u8 = unsafe {
                        std::slice::from_raw_parts(ple_emb.as_ptr() as *const u8, ple_bytes)
                    };
                    chain.pinned_ple_io.as_mut_slice()[..ple_bytes].copy_from_slice(ple_u8);
                    phonon_kernels::copy_h2d_async(
                        &mut chain.ple_emb_dev,
                        0,
                        &chain.pinned_ple_io.as_slice()[..ple_bytes],
                        &chain.stream,
                    )
                    .map_err(map_err)?;
                    break;
                }
            }

            // Upload pos_cursor to pos_dev
            let pos_i32 = slot.pos_cursor as i32;
            chain.pinned_pos.as_mut_slice()[..4].copy_from_slice(&pos_i32.to_ne_bytes());
            phonon_kernels::copy_h2d_async(
                &mut chain.pos_dev,
                0,
                &chain.pinned_pos.as_slice()[..4],
                &chain.stream,
            )
            .map_err(map_err)?;

            let graph_key = (is_dflash_verify, fast_greedy, t);
            let can_capture_full = chain.cuda_graphs_enabled;

            let end_cur_is_a = if can_capture_full
                && slot.full_decode_graphs.contains_key(&graph_key)
            {
                for li in 0..num_layers {
                    if self.reg.layers[li].kind == LayerKind::Qsa {
                        let kv = slot.kv_caches_gpu[li].as_mut().unwrap();
                        if slot.pos_cursor + t > kv.max_seq_len {
                            return Err(EngineError::Invalid(format!(
                                "QSA KV cache overflow: pos {} + {} > max_seq_len {}",
                                slot.pos_cursor, t, kv.max_seq_len
                            )));
                        }
                        kv.seq_len = slot.pos_cursor + t;
                    }
                }
                let (exec, end_a) = slot.full_decode_graphs.get(&graph_key).unwrap();
                phonon_kernels::graph_launch(exec, &chain.stream).map_err(map_err)?;
                *end_a
            } else {
                if can_capture_full {
                    phonon_kernels::stream_sync(&chain.stream).map_err(map_err)?;
                    phonon_kernels::stream_begin_capture(&chain.stream).map_err(map_err)?;
                }

                phonon_kernels::embed_repeat_hc_dev(
                    &chain.emb_dev,
                    &mut chain.hidden_a_dev,
                    t,
                    hc,
                    h,
                    &chain.stream,
                )
                .map_err(map_err)?;
                let mut cur_is_a = true;

                for li in 0..num_layers {
                    let layer = &self.reg.layers[li];

                    if let Some(ple) = &layer.ple {
                        get_mat(&ple.key_proj)?.linear_dev_async(
                            &chain.ple_emb_dev,
                            &mut chain.ple_key_dev,
                            t,
                            hdim,
                            h,
                            &chain.stream,
                        )?;
                        get_mat(&ple.value_proj)?.linear_dev_async(
                            &chain.ple_emb_dev,
                            &mut chain.ple_val_dev,
                            t,
                            h,
                            h,
                            &chain.stream,
                        )?;
                        let (h_cur, h_nxt) = if cur_is_a {
                            (&chain.hidden_a_dev, &mut chain.hidden_b_dev)
                        } else {
                            (&chain.hidden_b_dev, &mut chain.hidden_a_dev)
                        };
                        phonon_kernels::ple_gate_dev(
                            &chain.ple_key_dev,
                            &chain.ple_val_dev,
                            h_cur,
                            &ple_w.norm_key_w,
                            &ple_w.norm_query_w,
                            &ple_w.norm_conv_w,
                            &mut chain.ple_gated_dev,
                            &mut chain.ple_conv_in_dev,
                            t,
                            hc,
                            h,
                            eps,
                            &chain.stream,
                        )
                        .map_err(map_err)?;
                        if is_dflash_verify {
                            let df = self.dflash.as_mut().unwrap();
                            for tok in 0..t {
                                if tok == 0 {
                                    phonon_kernels::ple_dilated_conv_step_dev(
                                        &ple_gpu.conv_state,
                                        &mut df.ple_snaps[0],
                                        &chain.ple_conv_in_dev,
                                        &ple_w.conv1d_weight,
                                        &chain.ple_gated_dev,
                                        h_cur,
                                        h_nxt,
                                        0,
                                        ple_gpu.hc_hidden_size,
                                        ple_gpu.conv_kernel,
                                        ple_gpu.dilation,
                                        ple_gpu.conv_state_len,
                                        &chain.stream,
                                    )
                                    .map_err(map_err)?;
                                } else {
                                    let (left, right) = df.ple_snaps.split_at_mut(tok);
                                    phonon_kernels::ple_dilated_conv_step_dev(
                                        &left[tok - 1],
                                        &mut right[0],
                                        &chain.ple_conv_in_dev,
                                        &ple_w.conv1d_weight,
                                        &chain.ple_gated_dev,
                                        h_cur,
                                        h_nxt,
                                        tok,
                                        ple_gpu.hc_hidden_size,
                                        ple_gpu.conv_kernel,
                                        ple_gpu.dilation,
                                        ple_gpu.conv_state_len,
                                        &chain.stream,
                                    )
                                    .map_err(map_err)?;
                                }
                            }
                            let last_bytes = ple_gpu.conv_state.len_bytes();
                            phonon_kernels::copy_d2d_async(
                                &mut ple_gpu.conv_state,
                                0,
                                &df.ple_snaps[t - 1],
                                0,
                                last_bytes,
                                &chain.stream,
                            )
                            .map_err(map_err)?;
                        } else {
                            phonon_kernels::ple_dilated_conv_dev(
                                &mut ple_gpu.conv_state,
                                &chain.ple_conv_in_dev,
                                &ple_w.conv1d_weight,
                                &chain.ple_gated_dev,
                                h_cur,
                                h_nxt,
                                t,
                                ple_gpu.hc_hidden_size,
                                ple_gpu.conv_kernel,
                                ple_gpu.dilation,
                                ple_gpu.conv_state_len,
                                &chain.stream,
                            )
                            .map_err(map_err)?;
                        }
                        cur_is_a = !cur_is_a;
                    }

                    // Attention HC mix
                    {
                        let h_cur = if cur_is_a {
                            &chain.hidden_a_dev
                        } else {
                            &chain.hidden_b_dev
                        };
                        hc_ws.hc_mix_mat_dev(
                            h_cur,
                            get_mat(&layer.attn_hc.hc_norm)?,
                            get_mat(&layer.attn_hc.input_mix_weight_down)?,
                            get_mat(&layer.attn_hc.input_mix_weight_up)?,
                            &mut chain.normed_dev,
                            &mut chain.block_in_dev,
                            t,
                            eps,
                            &chain.stream,
                        )?;
                    }

                    if let Some(df) = self.dflash.as_mut()
                        && let Some(tap_idx) = df.weights.tap_slot_for_layer(li)
                    {
                        let n_cap = t.min(df.max_taps_tokens);
                        let src_off = t - n_cap;
                        phonon_kernels::dflash2::dflash2_scatter_tap_dev(
                            &chain.block_in_dev,
                            &mut df.taps_dev,
                            src_off,
                            n_cap,
                            h,
                            tap_idx,
                            df.weights.params.num_tap_layers,
                            &chain.stream,
                        )
                        .map_err(map_err)?;
                    }

                    // Attention block: GDN or QSA
                    match layer.kind {
                        LayerKind::Gdn => {
                            let g = layer.gdn.as_ref().unwrap();
                            crate::dense::linear_fused4_dev_async(
                                &chain.block_in_dev,
                                (get_mat(&g.in_proj_qkv)?, &mut chain.attn_qkv_dev, 8192),
                                (get_mat(&g.in_proj_a)?, &mut chain.attn_a_dev, 32),
                                (get_mat(&g.in_proj_b)?, &mut chain.attn_b_dev, 32),
                                (get_mat(&g.in_proj_z)?, &mut chain.attn_z_dev, 4096),
                                t,
                                h,
                                &chain.stream,
                            )?;
                            if is_dflash_verify {
                                {
                                    let df = self.dflash.as_mut().unwrap();
                                    let n_save = t;
                                    let qkv_dim =
                                        slot.gdn_states_gpu[li].as_ref().unwrap().cfg.qkv_dim();
                                    let nv =
                                        slot.gdn_states_gpu[li].as_ref().unwrap().cfg.num_v_heads;
                                    phonon_kernels::copy_d2d_async(
                                        df.gdn_replay_qkv[li].as_mut().unwrap(),
                                        0,
                                        &chain.attn_qkv_dev,
                                        0,
                                        n_save * qkv_dim * 4,
                                        &chain.stream,
                                    )
                                    .map_err(map_err)?;
                                    phonon_kernels::copy_d2d_async(
                                        df.gdn_replay_a[li].as_mut().unwrap(),
                                        0,
                                        &chain.attn_a_dev,
                                        0,
                                        n_save * nv * 4,
                                        &chain.stream,
                                    )
                                    .map_err(map_err)?;
                                    phonon_kernels::copy_d2d_async(
                                        df.gdn_replay_b[li].as_mut().unwrap(),
                                        0,
                                        &chain.attn_b_dev,
                                        0,
                                        n_save * nv * 4,
                                        &chain.stream,
                                    )
                                    .map_err(map_err)?;
                                }
                                gdn_ws.forward_seq_verify_ro_dev(
                                    slot.gdn_states_gpu[li].as_ref().unwrap(),
                                    self.gdn_weights_gpu[li].as_ref().unwrap(),
                                    &chain.attn_qkv_dev,
                                    &chain.attn_a_dev,
                                    &chain.attn_b_dev,
                                    &chain.attn_z_dev,
                                    &mut chain.attn_core_dev,
                                    t,
                                    &chain.stream,
                                )?;
                            } else {
                                gdn_ws.forward_seq_dev(
                                    slot.gdn_states_gpu[li].as_mut().unwrap(),
                                    self.gdn_weights_gpu[li].as_ref().unwrap(),
                                    &chain.attn_qkv_dev,
                                    &chain.attn_a_dev,
                                    &chain.attn_b_dev,
                                    &chain.attn_z_dev,
                                    &mut chain.attn_core_dev,
                                    t,
                                    &chain.stream,
                                )?;
                            }
                            get_mat(&g.out_proj)?.linear_dev_async(
                                &chain.attn_core_dev,
                                &mut chain.block_out_dev,
                                t,
                                h,
                                4096,
                                &chain.stream,
                            )?;
                        }
                        LayerKind::Qsa => {
                            let q = layer.qsa.as_ref().unwrap();
                            crate::dense::linear_fused3_dev_async(
                                &chain.block_in_dev,
                                (get_mat(&q.q_proj)?, &mut chain.attn_qkv_dev, 8192),
                                (get_mat(&q.k_proj)?, &mut chain.attn_a_dev, 512),
                                (get_mat(&q.v_proj)?, &mut chain.attn_b_dev, 512),
                                t,
                                h,
                                &chain.stream,
                            )?;
                            qsa_ws.forward_chunk_pos_dev(
                                &qsa_cfg,
                                slot.kv_caches_gpu[li].as_mut().unwrap(),
                                self.qsa_weights_gpu[li].as_ref().unwrap(),
                                &chain.attn_qkv_dev,
                                &chain.attn_a_dev,
                                &chain.attn_b_dev,
                                &mut chain.attn_core_dev,
                                &chain.pos_dev,
                                slot.pos_cursor,
                                t,
                                &chain.stream,
                            )?;
                            get_mat(&q.o_proj)?.linear_dev_async(
                                &chain.attn_core_dev,
                                &mut chain.block_out_dev,
                                t,
                                h,
                                4096,
                                &chain.stream,
                            )?;
                        }
                    }

                    // Attention HC combine
                    {
                        let (h_cur, h_nxt) = if cur_is_a {
                            (&chain.hidden_a_dev, &mut chain.hidden_b_dev)
                        } else {
                            (&chain.hidden_b_dev, &mut chain.hidden_a_dev)
                        };
                        hc_ws.hc_combine_mat_dev(
                            h_cur,
                            &chain.normed_dev,
                            &chain.block_out_dev,
                            get_mat(layer.attn_hc.block_inject_weight.as_ref().unwrap())?,
                            h_nxt,
                            t,
                            &chain.stream,
                        )?;
                        cur_is_a = !cur_is_a;
                    }

                    // MLP HC mix
                    {
                        let h_cur = if cur_is_a {
                            &chain.hidden_a_dev
                        } else {
                            &chain.hidden_b_dev
                        };
                        hc_ws.hc_mix_mat_dev(
                            h_cur,
                            get_mat(&layer.mlp_hc.hc_norm)?,
                            get_mat(&layer.mlp_hc.input_mix_weight_down)?,
                            get_mat(&layer.mlp_hc.input_mix_weight_up)?,
                            &mut chain.normed_dev,
                            &mut chain.block_in_dev,
                            t,
                            eps,
                            &chain.stream,
                        )?;
                    }

                    // Router gate + device-only topk_softmax (0 host syncs)
                    get_mat(&layer.moe_dense.router_gate)?.linear_dev_async(
                        &chain.block_in_dev,
                        &mut chain.router_logits_dev,
                        t,
                        num_experts,
                        h,
                        &chain.stream,
                    )?;
                    phonon_kernels::router_topk_softmax_dev(
                        &chain.router_logits_dev,
                        &mut chain.routed_ids_dev,
                        &mut chain.routed_weights_dev,
                        t,
                        num_experts,
                        top_k,
                        true,
                        &chain.stream,
                    )
                    .map_err(map_err)?;

                    // Shared expert
                    if (h & 7) == 0 {
                        shared_expert_gate_up_silu_sgate_mat_dev(
                            &chain.block_in_dev,
                            get_mat(&layer.moe_dense.shared_gate_proj)?,
                            get_mat(&layer.moe_dense.shared_up_proj)?,
                            get_mat(&layer.moe_dense.shared_expert_gate)?,
                            &mut chain.shared_mid_dev,
                            &mut chain.shared_sgate_dev,
                            t,
                            sh_inter,
                            h,
                            &chain.stream,
                        )?;
                        get_mat(&layer.moe_dense.shared_down_proj)?.linear_dev_async(
                            &chain.shared_mid_dev,
                            &mut chain.shared_down_dev,
                            t,
                            h,
                            sh_inter,
                            &chain.stream,
                        )?;
                    } else {
                        get_mat(&layer.moe_dense.shared_gate_proj)?.linear_dev_async(
                            &chain.block_in_dev,
                            &mut chain.shared_gate_dev,
                            t,
                            sh_inter,
                            h,
                            &chain.stream,
                        )?;
                        get_mat(&layer.moe_dense.shared_up_proj)?.linear_dev_async(
                            &chain.block_in_dev,
                            &mut chain.shared_up_dev,
                            t,
                            sh_inter,
                            h,
                            &chain.stream,
                        )?;
                        phonon_kernels::silu_mul_dev(
                            &chain.shared_gate_dev,
                            &chain.shared_up_dev,
                            &mut chain.shared_mid_dev,
                            t * sh_inter,
                            &chain.stream,
                        )
                        .map_err(map_err)?;
                        get_mat(&layer.moe_dense.shared_down_proj)?.linear_dev_async(
                            &chain.shared_mid_dev,
                            &mut chain.shared_down_dev,
                            t,
                            h,
                            sh_inter,
                            &chain.stream,
                        )?;
                        get_mat(&layer.moe_dense.shared_expert_gate)?.linear_dev_async(
                            &chain.block_in_dev,
                            &mut chain.shared_sgate_dev,
                            t,
                            1,
                            h,
                            &chain.stream,
                        )?;
                    }

                    // Device-planned NVFP4 routed MoE (0 host syncs)
                    moe_ws.forward_layer_device_planned_dev(
                        pool,
                        li,
                        &chain.block_in_dev,
                        &chain.routed_ids_dev,
                        &chain.routed_weights_dev,
                        std::ptr::null(),
                        &mut chain.block_out_dev,
                        t,
                        &chain.stream,
                    )?;

                    // Fused shared_expert_add + MLP HC combine
                    {
                        let (h_cur, h_nxt) = if cur_is_a {
                            (&chain.hidden_a_dev, &mut chain.hidden_b_dev)
                        } else {
                            (&chain.hidden_b_dev, &mut chain.hidden_a_dev)
                        };
                        hc_ws.shared_add_hc_combine_mat_dev(
                            h_cur,
                            &chain.normed_dev,
                            &mut chain.block_out_dev,
                            &chain.shared_down_dev,
                            &chain.shared_sgate_dev,
                            get_mat(layer.mlp_hc.block_inject_weight.as_ref().unwrap())?,
                            h_nxt,
                            t,
                            &chain.stream,
                        )?;
                        cur_is_a = !cur_is_a;
                    }
                }

                // Final HC mix + LM head + output D2H inside the same full-model graph
                let h_cur = if cur_is_a {
                    &chain.hidden_a_dev
                } else {
                    &chain.hidden_b_dev
                };
                if is_dflash_verify {
                    let df = self.dflash.as_mut().unwrap();
                    hc_ws.hc_mix_mat_dev(
                        h_cur,
                        get_mat(&self.reg.final_hc_mixer.hc_norm)?,
                        get_mat(&self.reg.final_hc_mixer.input_mix_weight_down)?,
                        get_mat(&self.reg.final_hc_mixer.input_mix_weight_up)?,
                        &mut chain.normed_dev,
                        &mut chain.block_in_dev,
                        t,
                        eps,
                        &chain.stream,
                    )?;
                    if fast_greedy {
                        let lm_mat = get_mat(&self.reg.lm_head)?;
                        if let DenseMat::VramInt8Row { buf, scales_off } = lm_mat
                            && (h & 15) == 0
                        {
                            phonon_kernels::lm_head_int8_row_argmax_top5_dev(
                                &chain.block_in_dev,
                                buf,
                                *scales_off,
                                &mut chain.argmax_scratch_dev,
                                &mut df.verify_ids_dev,
                                &mut df.verify_lps_dev,
                                t,
                                vocab_size,
                                h,
                                &chain.stream,
                            )
                            .map_err(map_err)?;
                        } else {
                            lm_mat.linear_dev_async(
                                &chain.block_in_dev,
                                &mut df.verify_logits_dev,
                                t,
                                vocab_size,
                                h,
                                &chain.stream,
                            )?;
                            for tok in 0..t {
                                phonon_kernels::argmax_top5_row_dev(
                                    &df.verify_logits_dev,
                                    tok * vocab_size,
                                    &mut chain.argmax_scratch_dev,
                                    &mut df.verify_ids_dev,
                                    tok * 5,
                                    &mut df.verify_lps_dev,
                                    vocab_size,
                                    &chain.stream,
                                )
                                .map_err(map_err)?;
                            }
                        }
                        let ids_bytes = t * 5 * 4;
                        let lps_bytes = t * 5 * 4;
                        phonon_kernels::copy_d2h_async(
                            &df.verify_ids_dev,
                            0,
                            &mut chain.pinned_verify_top5.as_mut_slice()[..ids_bytes],
                            &chain.stream,
                        )
                        .map_err(map_err)?;
                        phonon_kernels::copy_d2h_async(
                            &df.verify_lps_dev,
                            0,
                            &mut chain.pinned_verify_top5.as_mut_slice()
                                [ids_bytes..ids_bytes + lps_bytes],
                            &chain.stream,
                        )
                        .map_err(map_err)?;
                    } else {
                        get_mat(&self.reg.lm_head)?.linear_dev_async(
                            &chain.block_in_dev,
                            &mut df.verify_logits_dev,
                            t,
                            vocab_size,
                            h,
                            &chain.stream,
                        )?;
                    }
                } else {
                    hc_ws.hc_mix_mat_offset_dev(
                        h_cur,
                        (t - 1) * hdim,
                        get_mat(&self.reg.final_hc_mixer.hc_norm)?,
                        get_mat(&self.reg.final_hc_mixer.input_mix_weight_down)?,
                        get_mat(&self.reg.final_hc_mixer.input_mix_weight_up)?,
                        &mut chain.normed_dev,
                        &mut chain.block_in_dev,
                        1,
                        eps,
                        &chain.stream,
                    )?;
                    if fast_greedy {
                        let lm_mat = get_mat(&self.reg.lm_head)?;
                        if let DenseMat::VramInt8Row { buf, scales_off } = lm_mat
                            && (h & 15) == 0
                        {
                            phonon_kernels::lm_head_int8_row_argmax_top5_dev(
                                &chain.block_in_dev,
                                buf,
                                *scales_off,
                                &mut chain.argmax_scratch_dev,
                                &mut chain.argmax_ids_dev,
                                &mut chain.argmax_lps_dev,
                                1,
                                vocab_size,
                                h,
                                &chain.stream,
                            )
                            .map_err(map_err)?;
                        } else {
                            lm_mat.linear_dev_async(
                                &chain.block_in_dev,
                                &mut chain.logits_dev,
                                1,
                                vocab_size,
                                h,
                                &chain.stream,
                            )?;
                            phonon_kernels::argmax_top5_dev(
                                &chain.logits_dev,
                                &mut chain.argmax_scratch_dev,
                                &mut chain.argmax_ids_dev,
                                &mut chain.argmax_lps_dev,
                                vocab_size,
                                &chain.stream,
                            )
                            .map_err(map_err)?;
                        }
                        phonon_kernels::copy_d2h_async(
                            &chain.argmax_ids_dev,
                            0,
                            &mut chain.pinned_top5.as_mut_slice()[..20],
                            &chain.stream,
                        )
                        .map_err(map_err)?;
                        phonon_kernels::copy_d2h_async(
                            &chain.argmax_lps_dev,
                            0,
                            &mut chain.pinned_top5.as_mut_slice()[20..40],
                            &chain.stream,
                        )
                        .map_err(map_err)?;
                    } else {
                        get_mat(&self.reg.lm_head)?.linear_dev_async(
                            &chain.block_in_dev,
                            &mut chain.logits_dev,
                            1,
                            vocab_size,
                            h,
                            &chain.stream,
                        )?;
                        let logits_bytes = vocab_size * 4;
                        phonon_kernels::copy_d2h_async(
                            &chain.logits_dev,
                            0,
                            &mut chain.pinned_io.as_mut_slice()[..logits_bytes],
                            &chain.stream,
                        )
                        .map_err(map_err)?;
                    }
                }

                if can_capture_full {
                    let exec = phonon_kernels::stream_end_capture_instantiate(&chain.stream)
                        .map_err(map_err)?;
                    phonon_kernels::graph_launch(&exec, &chain.stream).map_err(map_err)?;
                    slot.full_decode_graphs.insert(graph_key, (exec, cur_is_a));
                }
                cur_is_a
            };

            self.last_chain_cur_is_a = end_cur_is_a;
            if let Some(df) = self.dflash.as_ref() {
                self.dflash_last_captured_len = t.min(df.max_taps_tokens);
                self.dflash_last_captured_end_pos = slot.pos_cursor + t;
                self.dflash_last_captured_slot = Some(slot_id);
            }

            if is_dflash_verify {
                if fast_greedy {
                    phonon_kernels::stream_sync_poll(&chain.router_done_ev, &chain.stream)
                        .map_err(map_err)?;
                    let ids_bytes = t * 5 * 4;
                    let ids_u32 = unsafe {
                        std::slice::from_raw_parts(
                            chain.pinned_verify_top5.as_ptr() as *const u32,
                            t * 5,
                        )
                    };
                    let lps_f32 = unsafe {
                        std::slice::from_raw_parts(
                            chain.pinned_verify_top5.as_ptr().add(ids_bytes) as *const f32,
                            t * 5,
                        )
                    };
                    let mut out_rows = Vec::with_capacity(t);
                    for tok in 0..t {
                        let base = tok * 5;
                        let top5: Vec<(u32, f32)> = (0..5)
                            .map(|i| (ids_u32[base + i], lps_f32[base + i]))
                            .collect();
                        out_rows.push((ids_u32[base], lps_f32[base], top5));
                    }
                    return Ok((ForwardOut::VerifyGreedy(out_rows), routed_chunk));
                } else {
                    let df = self.dflash.as_ref().unwrap();
                    let mut all_logits = vec![0.0f32; t * vocab_size];
                    let dst_u8 = unsafe {
                        std::slice::from_raw_parts_mut(
                            all_logits.as_mut_ptr() as *mut u8,
                            t * vocab_size * 4,
                        )
                    };
                    phonon_kernels::copy_d2h_async(&df.verify_logits_dev, 0, dst_u8, &chain.stream)
                        .map_err(map_err)?;
                    phonon_kernels::stream_sync(&chain.stream).map_err(map_err)?;
                    let mut rows = Vec::with_capacity(t);
                    for tok in 0..t {
                        rows.push(all_logits[tok * vocab_size..(tok + 1) * vocab_size].to_vec());
                    }
                    return Ok((ForwardOut::VerifyLogits(rows), routed_chunk));
                }
            } else {
                if has_ple_layer {
                    slot.ple_state.advance_ngram_context(token_ids);
                }
                slot.pos_cursor += t;
                phonon_kernels::stream_sync_poll(&chain.router_done_ev, &chain.stream)
                    .map_err(map_err)?;
                if fast_greedy {
                    let ids = unsafe {
                        std::slice::from_raw_parts(chain.pinned_top5.as_ptr() as *const u32, 5)
                    };
                    let lps = unsafe {
                        std::slice::from_raw_parts(
                            chain.pinned_top5.as_ptr().add(20) as *const f32,
                            5,
                        )
                    };
                    let top5: Vec<(u32, f32)> = (0..5).map(|i| (ids[i], lps[i])).collect();
                    return Ok((ForwardOut::GreedyTop5(ids[0], lps[0], top5), routed_chunk));
                } else {
                    let logits_f32 = unsafe {
                        std::slice::from_raw_parts(
                            chain.pinned_io.as_ptr() as *const f32,
                            vocab_size,
                        )
                    };
                    return Ok((ForwardOut::Logits(logits_f32.to_vec()), routed_chunk));
                }
            }
        }

        // 1. Upload emb [t, h] once via pinned_io -> repeat x4 across HC streams into hidden_a_dev
        let emb_bytes = t * h * 4;
        let emb_u8 = unsafe { std::slice::from_raw_parts(emb.as_ptr() as *const u8, emb_bytes) };
        chain.pinned_io.as_mut_slice()[..emb_bytes].copy_from_slice(emb_u8);
        phonon_kernels::copy_h2d_async(
            &mut chain.emb_dev,
            0,
            &chain.pinned_io.as_slice()[..emb_bytes],
            &chain.stream,
        )
        .map_err(map_err)?;
        phonon_kernels::embed_repeat_hc_dev(
            &chain.emb_dev,
            &mut chain.hidden_a_dev,
            t,
            hc,
            h,
            &chain.stream,
        )
        .map_err(map_err)?;

        let mut cur_is_a = true;

        let graph_t1 =
            t == 1 && !is_dflash_verify && !hooks.is_enabled() && chain.cuda_graphs_enabled;
        // Tiered verify breaks out of CUDA graphs at every layer for host-side MoE staging;
        // 121 tiny per-layer graphs per T cost VRAM (evicting resident experts) and capture/launch
        // overhead, regressing DFlash verify vs direct PDL launches. Keep T=1 graphs and all-VRAM
        // full_decode_graphs enabled.
        let graph_t4 = t == 4
            && !hooks.is_enabled()
            && chain.cuda_graphs_enabled
            && pool.can_tiered_device_plan()
            && std::env::var("PHONON_GRAPH_T4").ok().as_deref() == Some("1");
        let use_graphs = graph_t1 || graph_t4;
        if graph_t1 {
            if slot.decode_gdn_pre_router.len() < num_layers {
                slot.decode_gdn_pre_router.resize_with(num_layers, || None);
            }
            if chain.decode_shared.len() < num_layers {
                chain.decode_shared.resize_with(num_layers, || None);
                chain.decode_post_moe.resize_with(num_layers, || None);
            }
        } else if graph_t4 {
            let v = slot.verify_pre_router.entry(t).or_default();
            if v.len() < num_layers {
                v.resize_with(num_layers, || None);
            }
            let vs = chain.verify_shared.entry(t).or_default();
            if vs.len() < num_layers {
                vs.resize_with(num_layers, || None);
            }
            let vp = chain.verify_post_moe.entry(t).or_default();
            if vp.len() < num_layers {
                vp.resize_with(num_layers, || None);
            }
        }
        if use_graphs {
            let pos_i32 = slot.pos_cursor as i32;
            chain.pinned_pos.as_mut_slice()[..4].copy_from_slice(&pos_i32.to_ne_bytes());
            phonon_kernels::copy_h2d_async(
                &mut chain.pos_dev,
                0,
                &chain.pinned_pos.as_slice()[..4],
                &chain.stream,
            )
            .map_err(map_err)?;
        }

        let use_tiered_nosync = t <= 8
            && !hooks.is_enabled()
            && pool.can_tiered_device_plan()
            && moe_ws.can_use_tiered_nosync(t);
        // Run the GPU hit planner on a side stream so it overlaps the shared expert.
        let plan_side =
            use_tiered_nosync && std::env::var("PHONON_PLAN_SIDE").ok().as_deref() != Some("0");
        if use_tiered_nosync {
            pool.flush_vram_ptr_patches(&chain.stream)?;
        }

        // 2. 40 decoder layers — all activations stay resident on GPU
        for li in 0..num_layers {
            let layer = &self.reg.layers[li];

            // Layer 1 PLE injection (n-gram lookup on CPU, projections + gate + dilated conv on GPU)
            if let Some(ple) = &layer.ple {
                let ngram_info = self
                    .weights
                    .ngram_info()
                    .ok_or_else(|| EngineError::Invalid("missing ngram header info".into()))?
                    .clone();
                let ids = compute_ngram_ids(
                    token_ids,
                    &slot.ple_state.ngram_context,
                    self.reg.dims.eos_token_id,
                    self.reg.dims.heads_per_ngram,
                    &ngram_info.layer_multipliers,
                    &ngram_info.heads_vocab_sizes,
                    &ngram_info.heads_offsets,
                );
                let num_heads = (self.reg.dims.ngram_size - 1) * self.reg.dims.heads_per_ngram;
                let shard_rows = ngram_info.shard_shape[0];
                let head_dim = ngram_info.shard_shape[1];
                let ple_emb = self.ngram_store.lookup(
                    &ids,
                    num_heads,
                    shard_rows,
                    head_dim,
                    ngram_info.embedding_weight_scale,
                    &self.weights,
                    &ple.ngram_shards,
                )?;
                hooks.record("ple_ple_embedding", &[t, h], &ple_emb);

                let ple_bytes = t * h * 4;
                let ple_u8 =
                    unsafe { std::slice::from_raw_parts(ple_emb.as_ptr() as *const u8, ple_bytes) };
                // Safe to use pinned_io: layer 0 router sync already drained emb_dev H2D.
                chain.pinned_io.as_mut_slice()[..ple_bytes].copy_from_slice(ple_u8);
                phonon_kernels::copy_h2d_async(
                    &mut chain.ple_emb_dev,
                    0,
                    &chain.pinned_io.as_slice()[..ple_bytes],
                    &chain.stream,
                )
                .map_err(map_err)?;

                get_mat(&ple.key_proj)?.linear_dev_async(
                    &chain.ple_emb_dev,
                    &mut chain.ple_key_dev,
                    t,
                    hdim,
                    h,
                    &chain.stream,
                )?;
                get_mat(&ple.value_proj)?.linear_dev_async(
                    &chain.ple_emb_dev,
                    &mut chain.ple_val_dev,
                    t,
                    h,
                    h,
                    &chain.stream,
                )?;

                if hooks.is_enabled() {
                    let key_h = Self::download_dev_f32_for_hook(
                        &chain.ple_key_dev,
                        &mut chain.pinned_io,
                        t * hdim,
                        &chain.stream,
                    )?;
                    let val_h = Self::download_dev_f32_for_hook(
                        &chain.ple_val_dev,
                        &mut chain.pinned_io,
                        t * h,
                        &chain.stream,
                    )?;
                    let mut kv_cat = Vec::with_capacity(t * (hdim + h));
                    for tok in 0..t {
                        kv_cat.extend_from_slice(&key_h[tok * hdim..(tok + 1) * hdim]);
                        kv_cat.extend_from_slice(&val_h[tok * h..(tok + 1) * h]);
                    }
                    hooks.record("ple_kv_proj", &[t, hdim + h], &kv_cat);
                }

                let (h_cur, h_nxt) = if cur_is_a {
                    (&chain.hidden_a_dev, &mut chain.hidden_b_dev)
                } else {
                    (&chain.hidden_b_dev, &mut chain.hidden_a_dev)
                };
                phonon_kernels::ple_gate_dev(
                    &chain.ple_key_dev,
                    &chain.ple_val_dev,
                    h_cur,
                    &ple_w.norm_key_w,
                    &ple_w.norm_query_w,
                    &ple_w.norm_conv_w,
                    &mut chain.ple_gated_dev,
                    &mut chain.ple_conv_in_dev,
                    t,
                    hc,
                    h,
                    eps,
                    &chain.stream,
                )
                .map_err(map_err)?;
                if is_dflash_verify {
                    let df = self.dflash.as_mut().unwrap();
                    for tok in 0..t {
                        if tok == 0 {
                            phonon_kernels::ple_dilated_conv_step_dev(
                                &ple_gpu.conv_state,
                                &mut df.ple_snaps[0],
                                &chain.ple_conv_in_dev,
                                &ple_w.conv1d_weight,
                                &chain.ple_gated_dev,
                                h_cur,
                                h_nxt,
                                0,
                                ple_gpu.hc_hidden_size,
                                ple_gpu.conv_kernel,
                                ple_gpu.dilation,
                                ple_gpu.conv_state_len,
                                &chain.stream,
                            )
                            .map_err(map_err)?;
                        } else {
                            let (left, right) = df.ple_snaps.split_at_mut(tok);
                            phonon_kernels::ple_dilated_conv_step_dev(
                                &left[tok - 1],
                                &mut right[0],
                                &chain.ple_conv_in_dev,
                                &ple_w.conv1d_weight,
                                &chain.ple_gated_dev,
                                h_cur,
                                h_nxt,
                                tok,
                                ple_gpu.hc_hidden_size,
                                ple_gpu.conv_kernel,
                                ple_gpu.dilation,
                                ple_gpu.conv_state_len,
                                &chain.stream,
                            )
                            .map_err(map_err)?;
                        }
                    }
                    let last_bytes = ple_gpu.conv_state.len_bytes();
                    phonon_kernels::copy_d2d_async(
                        &mut ple_gpu.conv_state,
                        0,
                        &df.ple_snaps[t - 1],
                        0,
                        last_bytes,
                        &chain.stream,
                    )
                    .map_err(map_err)?;
                    cur_is_a = !cur_is_a;
                } else {
                    phonon_kernels::ple_dilated_conv_dev(
                        &mut ple_gpu.conv_state,
                        &chain.ple_conv_in_dev,
                        &ple_w.conv1d_weight,
                        &chain.ple_gated_dev,
                        h_cur,
                        h_nxt,
                        t,
                        ple_gpu.hc_hidden_size,
                        ple_gpu.conv_kernel,
                        ple_gpu.dilation,
                        ple_gpu.conv_state_len,
                        &chain.stream,
                    )
                    .map_err(map_err)?;
                    cur_is_a = !cur_is_a;
                    slot.ple_state.advance_ngram_context(token_ids);
                }

                if hooks.is_enabled() {
                    let h_now = if cur_is_a {
                        &chain.hidden_a_dev
                    } else {
                        &chain.hidden_b_dev
                    };
                    let ple_h = Self::download_dev_f32_for_hook(
                        h_now,
                        &mut chain.pinned_io,
                        t * hdim,
                        &chain.stream,
                    )?;
                    hooks.record("ple_ple", &[t, hdim], &ple_h);
                }
            }

            let pre_graph_hit = if graph_t1 {
                slot.decode_gdn_pre_router[li].is_some()
            } else if graph_t4 {
                slot.verify_pre_router
                    .get(&t)
                    .is_some_and(|v| v[li].is_some())
            } else {
                false
            };
            if pre_graph_hit {
                if layer.kind == LayerKind::Qsa {
                    let kv = slot.kv_caches_gpu[li].as_mut().unwrap();
                    if slot.pos_cursor + t > kv.max_seq_len {
                        return Err(EngineError::Invalid(format!(
                            "QSA KV cache overflow: pos {} + {} > max_seq_len {}",
                            slot.pos_cursor, t, kv.max_seq_len
                        )));
                    }
                    kv.seq_len = slot.pos_cursor + t;
                }
                let exec = if graph_t1 {
                    slot.decode_gdn_pre_router[li].as_ref().unwrap()
                } else {
                    slot.verify_pre_router.get(&t).unwrap()[li]
                        .as_ref()
                        .unwrap()
                };
                phonon_kernels::graph_launch(exec, &chain.stream).map_err(map_err)?;
                cur_is_a = !cur_is_a;
            } else {
                let capturing_pre = use_graphs;
                if capturing_pre {
                    phonon_kernels::stream_sync(&chain.stream).map_err(map_err)?;
                    phonon_kernels::stream_begin_capture(&chain.stream).map_err(map_err)?;
                }
                // Attention HC mix (GPU -> block_in_dev, normed_dev)
                {
                    let h_cur = if cur_is_a {
                        &chain.hidden_a_dev
                    } else {
                        &chain.hidden_b_dev
                    };
                    hc_ws.hc_mix_mat_dev(
                        h_cur,
                        get_mat(&layer.attn_hc.hc_norm)?,
                        get_mat(&layer.attn_hc.input_mix_weight_down)?,
                        get_mat(&layer.attn_hc.input_mix_weight_up)?,
                        &mut chain.normed_dev,
                        &mut chain.block_in_dev,
                        t,
                        eps,
                        &chain.stream,
                    )?;
                }
                if let Some(df) = self.dflash.as_mut()
                    && let Some(tap_idx) = df.weights.tap_slot_for_layer(li)
                {
                    let n_cap = t.min(df.max_taps_tokens);
                    let src_off = t - n_cap;
                    phonon_kernels::dflash2::dflash2_scatter_tap_dev(
                        &chain.block_in_dev,
                        &mut df.taps_dev,
                        src_off,
                        n_cap,
                        h,
                        tap_idx,
                        df.weights.params.num_tap_layers,
                        &chain.stream,
                    )
                    .map_err(map_err)?;
                }
                if hooks.is_enabled()
                    && matches!(li, 19 | 20 | 23 | 24 | 27 | 28 | 31 | 32 | 35 | 36)
                {
                    let dump = Self::download_dev_f32_for_hook(
                        &chain.block_in_dev,
                        &mut chain.pinned_io,
                        t * h,
                        &chain.stream,
                    )?;
                    hooks.record(&format!("l{li:03}_attn_in"), &[t, h], &dump);
                }

                // Attention block: GDN or QSA (all on chain.stream)
                match layer.kind {
                    LayerKind::Gdn => {
                        let g = layer.gdn.as_ref().unwrap();
                        crate::dense::linear_fused4_dev_async(
                            &chain.block_in_dev,
                            (get_mat(&g.in_proj_qkv)?, &mut chain.attn_qkv_dev, 8192),
                            (get_mat(&g.in_proj_a)?, &mut chain.attn_a_dev, 32),
                            (get_mat(&g.in_proj_b)?, &mut chain.attn_b_dev, 32),
                            (get_mat(&g.in_proj_z)?, &mut chain.attn_z_dev, 4096),
                            t,
                            h,
                            &chain.stream,
                        )?;
                        if is_dflash_verify {
                            {
                                let df = self.dflash.as_mut().unwrap();
                                let n_save = t;
                                let qkv_dim =
                                    slot.gdn_states_gpu[li].as_ref().unwrap().cfg.qkv_dim();
                                let nv = slot.gdn_states_gpu[li].as_ref().unwrap().cfg.num_v_heads;
                                phonon_kernels::copy_d2d_async(
                                    df.gdn_replay_qkv[li].as_mut().unwrap(),
                                    0,
                                    &chain.attn_qkv_dev,
                                    0,
                                    n_save * qkv_dim * 4,
                                    &chain.stream,
                                )
                                .map_err(map_err)?;
                                phonon_kernels::copy_d2d_async(
                                    df.gdn_replay_a[li].as_mut().unwrap(),
                                    0,
                                    &chain.attn_a_dev,
                                    0,
                                    n_save * nv * 4,
                                    &chain.stream,
                                )
                                .map_err(map_err)?;
                                phonon_kernels::copy_d2d_async(
                                    df.gdn_replay_b[li].as_mut().unwrap(),
                                    0,
                                    &chain.attn_b_dev,
                                    0,
                                    n_save * nv * 4,
                                    &chain.stream,
                                )
                                .map_err(map_err)?;
                            }
                            gdn_ws.forward_seq_verify_ro_dev(
                                slot.gdn_states_gpu[li].as_ref().unwrap(),
                                self.gdn_weights_gpu[li].as_ref().unwrap(),
                                &chain.attn_qkv_dev,
                                &chain.attn_a_dev,
                                &chain.attn_b_dev,
                                &chain.attn_z_dev,
                                &mut chain.attn_core_dev,
                                t,
                                &chain.stream,
                            )?;
                        } else {
                            gdn_ws.forward_seq_dev(
                                slot.gdn_states_gpu[li].as_mut().unwrap(),
                                self.gdn_weights_gpu[li].as_ref().unwrap(),
                                &chain.attn_qkv_dev,
                                &chain.attn_a_dev,
                                &chain.attn_b_dev,
                                &chain.attn_z_dev,
                                &mut chain.attn_core_dev,
                                t,
                                &chain.stream,
                            )?;
                        }
                        get_mat(&g.out_proj)?.linear_dev_async(
                            &chain.attn_core_dev,
                            &mut chain.block_out_dev,
                            t,
                            h,
                            4096,
                            &chain.stream,
                        )?;
                    }
                    LayerKind::Qsa => {
                        let q = layer.qsa.as_ref().unwrap();
                        crate::dense::linear_fused3_dev_async(
                            &chain.block_in_dev,
                            (get_mat(&q.q_proj)?, &mut chain.attn_qkv_dev, 8192),
                            (get_mat(&q.k_proj)?, &mut chain.attn_a_dev, 512),
                            (get_mat(&q.v_proj)?, &mut chain.attn_b_dev, 512),
                            t,
                            h,
                            &chain.stream,
                        )?;
                        if capturing_pre {
                            qsa_ws.forward_chunk_pos_dev(
                                &qsa_cfg,
                                slot.kv_caches_gpu[li].as_mut().unwrap(),
                                self.qsa_weights_gpu[li].as_ref().unwrap(),
                                &chain.attn_qkv_dev,
                                &chain.attn_a_dev,
                                &chain.attn_b_dev,
                                &mut chain.attn_core_dev,
                                &chain.pos_dev,
                                slot.pos_cursor,
                                t,
                                &chain.stream,
                            )?;
                        } else if qsa_ws.indexer_enabled()
                            && let Ok(im) = get_mat(&q.indexer_qk_proj)
                        {
                            let idx_buf = qsa_ws.ensure_indexer_qk_buf(&qsa_cfg)?;
                            im.linear_dev_async(
                                &chain.block_in_dev,
                                idx_buf,
                                t,
                                (qsa_cfg.indexer_n_heads + 1) * qsa_cfg.indexer_head_dim,
                                h,
                                &chain.stream,
                            )?;
                            qsa_ws.forward_chunk_indexed_dev(
                                &qsa_cfg,
                                slot.kv_caches_gpu[li].as_mut().unwrap(),
                                self.qsa_weights_gpu[li].as_ref().unwrap(),
                                &chain.attn_qkv_dev,
                                &chain.attn_a_dev,
                                &chain.attn_b_dev,
                                &mut chain.attn_core_dev,
                                slot.pos_cursor,
                                t,
                                &chain.stream,
                            )?;
                        } else {
                            qsa_ws.forward_chunk_dev(
                                &qsa_cfg,
                                slot.kv_caches_gpu[li].as_mut().unwrap(),
                                self.qsa_weights_gpu[li].as_ref().unwrap(),
                                &chain.attn_qkv_dev,
                                &chain.attn_a_dev,
                                &chain.attn_b_dev,
                                &mut chain.attn_core_dev,
                                slot.pos_cursor,
                                t,
                                &chain.stream,
                            )?;
                        }
                        get_mat(&q.o_proj)?.linear_dev_async(
                            &chain.attn_core_dev,
                            &mut chain.block_out_dev,
                            t,
                            h,
                            4096,
                            &chain.stream,
                        )?;
                    }
                }

                // Attention HC combine (GPU, ping-pong hidden_a <-> hidden_b)
                {
                    let (h_cur, h_nxt) = if cur_is_a {
                        (&chain.hidden_a_dev, &mut chain.hidden_b_dev)
                    } else {
                        (&chain.hidden_b_dev, &mut chain.hidden_a_dev)
                    };
                    hc_ws.hc_combine_mat_dev(
                        h_cur,
                        &chain.normed_dev,
                        &chain.block_out_dev,
                        get_mat(layer.attn_hc.block_inject_weight.as_ref().unwrap())?,
                        h_nxt,
                        t,
                        &chain.stream,
                    )?;
                    cur_is_a = !cur_is_a;
                }

                if hooks.is_enabled() && layer_dump_set.contains(&li) {
                    let h_now = if cur_is_a {
                        &chain.hidden_a_dev
                    } else {
                        &chain.hidden_b_dev
                    };
                    let dump = Self::download_dev_f32_for_hook(
                        h_now,
                        &mut chain.pinned_io,
                        t * hdim,
                        &chain.stream,
                    )?;
                    hooks.record(&format!("l{li:03}_out"), &[t, hdim], &dump);
                }

                // MLP HC mix (GPU -> block_in_dev, normed_dev)
                {
                    let h_cur = if cur_is_a {
                        &chain.hidden_a_dev
                    } else {
                        &chain.hidden_b_dev
                    };
                    hc_ws.hc_mix_mat_dev(
                        h_cur,
                        get_mat(&layer.mlp_hc.hc_norm)?,
                        get_mat(&layer.mlp_hc.input_mix_weight_down)?,
                        get_mat(&layer.mlp_hc.input_mix_weight_up)?,
                        &mut chain.normed_dev,
                        &mut chain.block_in_dev,
                        t,
                        eps,
                        &chain.stream,
                    )?;
                }

                // Router gate + GPU topk_softmax (16x smaller D2H: [t, 8] u32 + [t, 8] f32)
                get_mat(&layer.moe_dense.router_gate)?.linear_dev_async(
                    &chain.block_in_dev,
                    &mut chain.router_logits_dev,
                    t,
                    num_experts,
                    h,
                    &chain.stream,
                )?;

                if hooks.is_enabled() {
                    let rdump = Self::download_dev_f32_for_hook(
                        &chain.router_logits_dev,
                        &mut chain.pinned_io,
                        t * num_experts,
                        &chain.stream,
                    )?;
                    hooks.record(&format!("router_l{li:03}"), &[t, num_experts], &rdump);
                }

                if use_tiered_nosync {
                    phonon_kernels::router_topk_softmax_dev(
                        &chain.router_logits_dev,
                        &mut chain.routed_ids_dev,
                        &mut chain.routed_weights_dev,
                        t,
                        num_experts,
                        top_k,
                        true,
                        &chain.stream,
                    )
                    .map_err(map_err)?;
                    // GPU-side hit planner writes VRAM hit descriptors + mapped host status (seq)
                    // WITHOUT stopping the GPU; immediately enqueue shared_expert + hit MoE!
                    if plan_side {
                        moe_ws.fork_tiered_hit_plan(
                            pool,
                            li,
                            &chain.routed_ids_dev,
                            t,
                            &chain.stream,
                        )?;
                    } else {
                        moe_ws.launch_tiered_hit_plan_dev(
                            pool,
                            li,
                            &chain.routed_ids_dev,
                            t,
                            &chain.stream,
                        )?;
                    }
                    if t <= 16 && (h & 7) == 0 {
                        shared_expert_gate_up_silu_sgate_mat_dev(
                            &chain.block_in_dev,
                            get_mat(&layer.moe_dense.shared_gate_proj)?,
                            get_mat(&layer.moe_dense.shared_up_proj)?,
                            get_mat(&layer.moe_dense.shared_expert_gate)?,
                            &mut chain.shared_mid_dev,
                            &mut chain.shared_sgate_dev,
                            t,
                            sh_inter,
                            h,
                            &chain.stream,
                        )?;
                        get_mat(&layer.moe_dense.shared_down_proj)?.linear_dev_async(
                            &chain.shared_mid_dev,
                            &mut chain.shared_down_dev,
                            t,
                            h,
                            sh_inter,
                            &chain.stream,
                        )?;
                    } else {
                        get_mat(&layer.moe_dense.shared_gate_proj)?.linear_dev_async(
                            &chain.block_in_dev,
                            &mut chain.shared_gate_dev,
                            t,
                            sh_inter,
                            h,
                            &chain.stream,
                        )?;
                        get_mat(&layer.moe_dense.shared_up_proj)?.linear_dev_async(
                            &chain.block_in_dev,
                            &mut chain.shared_up_dev,
                            t,
                            sh_inter,
                            h,
                            &chain.stream,
                        )?;
                        phonon_kernels::silu_mul_dev(
                            &chain.shared_gate_dev,
                            &chain.shared_up_dev,
                            &mut chain.shared_mid_dev,
                            t * sh_inter,
                            &chain.stream,
                        )
                        .map_err(map_err)?;
                        get_mat(&layer.moe_dense.shared_down_proj)?.linear_dev_async(
                            &chain.shared_mid_dev,
                            &mut chain.shared_down_dev,
                            t,
                            h,
                            sh_inter,
                            &chain.stream,
                        )?;
                        get_mat(&layer.moe_dense.shared_expert_gate)?.linear_dev_async(
                            &chain.block_in_dev,
                            &mut chain.shared_sgate_dev,
                            t,
                            1,
                            h,
                            &chain.stream,
                        )?;
                    }
                    if plan_side {
                        moe_ws.join_tiered_hit_plan(&chain.stream)?;
                    }
                    moe_ws.launch_tiered_hit_moe_dev(
                        &chain.block_in_dev,
                        pool.all_gate_up_same_in_scale(),
                        t,
                        &chain.stream,
                    )?;
                } else {
                    phonon_kernels::router_topk_softmax_mapped_dev(
                        &chain.router_logits_dev,
                        &mut chain.pinned_router_ids,
                        &mut chain.pinned_router_weights,
                        t,
                        num_experts,
                        top_k,
                        true,
                        &chain.stream,
                    )
                    .map_err(map_err)?;
                }

                if capturing_pre {
                    let exec = phonon_kernels::stream_end_capture_instantiate(&chain.stream)
                        .map_err(map_err)?;
                    phonon_kernels::graph_launch(&exec, &chain.stream).map_err(map_err)?;
                    if graph_t1 {
                        slot.decode_gdn_pre_router[li] = Some(exec);
                    } else {
                        slot.verify_pre_router.get_mut(&t).unwrap()[li] = Some(exec);
                    }
                }
            }
            if is_dflash_verify
                && let Some(df) = self.dflash.as_mut()
                && df.weights.tap_slot_for_layer(li)
                    == Some(df.weights.params.num_tap_layers.saturating_sub(1))
            {
                let n_cap = t.min(df.max_taps_tokens);
                if n_cap == t {
                    df.launch_early_tap_commit(n_cap, slot.pos_cursor + t, &chain.stream)?;
                }
            }

            if use_tiered_nosync {
                // Spin-poll mapped host status[li].seq while GPU executes shared_expert + hit MoE.
                let (num_misses, num_hit_pairs, routed_ids_arr) =
                    moe_ws.wait_tiered_plan_status(li, t, &chain.stream)?;
                let routed_ids_slice = &routed_ids_arr[..t * top_k];
                for tok in 0..t {
                    let row_ids = &routed_ids_slice[tok * top_k..(tok + 1) * top_k];
                    for &eid in row_ids {
                        self.observed_profile.record(li, eid as usize, 1);
                    }
                    if record_routed {
                        routed_chunk[tok][li] = row_ids.to_vec();
                    }
                }
                if num_misses == 0 {
                    pool.touch_vram_hits(li, routed_ids_slice);
                } else {
                    moe_ws.run_tiered_miss_pass_dev(
                        pool,
                        li,
                        &chain.block_in_dev,
                        &chain.routed_ids_dev,
                        routed_ids_slice,
                        num_hit_pairs,
                        num_misses,
                        t,
                        &chain.stream,
                    )?;
                }
            } else {
                // Fast event-query poll for small decode/verify chunks; blocking sync for prefill (t > 4)
                // so concurrent server/HTTP threads are not starved during multi-millisecond prefill layers.
                if t <= 8 {
                    phonon_kernels::stream_sync_poll(&chain.router_done_ev, &chain.stream)
                        .map_err(map_err)?;
                } else {
                    phonon_kernels::stream_sync(&chain.stream).map_err(map_err)?;
                }

                let routed_ids_slice = unsafe {
                    std::slice::from_raw_parts(
                        chain.pinned_router_ids.as_ptr() as *const u32,
                        t * top_k,
                    )
                };
                let routed_weights_slice = unsafe {
                    std::slice::from_raw_parts(
                        chain.pinned_router_weights.as_ptr() as *const f32,
                        t * top_k,
                    )
                };

                // Immediately enqueue shared-expert BF16 projections on chain.stream so they OVERLAP
                // with host ExpertPool bucketing and copy_stream RAM-expert H2D!
                let sh_graph_hit = if graph_t1 {
                    chain.decode_shared[li].is_some()
                } else if graph_t4 {
                    chain.verify_shared.get(&t).is_some_and(|v| v[li].is_some())
                } else {
                    false
                };
                if sh_graph_hit {
                    let exec = if graph_t1 {
                        chain.decode_shared[li].as_ref().unwrap()
                    } else {
                        chain.verify_shared.get(&t).unwrap()[li].as_ref().unwrap()
                    };
                    phonon_kernels::graph_launch(exec, &chain.stream).map_err(map_err)?;
                } else {
                    if use_graphs {
                        phonon_kernels::stream_begin_capture(&chain.stream).map_err(map_err)?;
                    }
                    if t <= 16 && (h & 7) == 0 {
                        shared_expert_gate_up_silu_sgate_mat_dev(
                            &chain.block_in_dev,
                            get_mat(&layer.moe_dense.shared_gate_proj)?,
                            get_mat(&layer.moe_dense.shared_up_proj)?,
                            get_mat(&layer.moe_dense.shared_expert_gate)?,
                            &mut chain.shared_mid_dev,
                            &mut chain.shared_sgate_dev,
                            t,
                            sh_inter,
                            h,
                            &chain.stream,
                        )?;
                        get_mat(&layer.moe_dense.shared_down_proj)?.linear_dev_async(
                            &chain.shared_mid_dev,
                            &mut chain.shared_down_dev,
                            t,
                            h,
                            sh_inter,
                            &chain.stream,
                        )?;
                    } else {
                        get_mat(&layer.moe_dense.shared_gate_proj)?.linear_dev_async(
                            &chain.block_in_dev,
                            &mut chain.shared_gate_dev,
                            t,
                            sh_inter,
                            h,
                            &chain.stream,
                        )?;
                        get_mat(&layer.moe_dense.shared_up_proj)?.linear_dev_async(
                            &chain.block_in_dev,
                            &mut chain.shared_up_dev,
                            t,
                            sh_inter,
                            h,
                            &chain.stream,
                        )?;
                        phonon_kernels::silu_mul_dev(
                            &chain.shared_gate_dev,
                            &chain.shared_up_dev,
                            &mut chain.shared_mid_dev,
                            t * sh_inter,
                            &chain.stream,
                        )
                        .map_err(map_err)?;
                        get_mat(&layer.moe_dense.shared_down_proj)?.linear_dev_async(
                            &chain.shared_mid_dev,
                            &mut chain.shared_down_dev,
                            t,
                            h,
                            sh_inter,
                            &chain.stream,
                        )?;
                        get_mat(&layer.moe_dense.shared_expert_gate)?.linear_dev_async(
                            &chain.block_in_dev,
                            &mut chain.shared_sgate_dev,
                            t,
                            1,
                            h,
                            &chain.stream,
                        )?;
                    }
                    if use_graphs {
                        let exec = phonon_kernels::stream_end_capture_instantiate(&chain.stream)
                            .map_err(map_err)?;
                        phonon_kernels::graph_launch(&exec, &chain.stream).map_err(map_err)?;
                        if graph_t1 {
                            chain.decode_shared[li] = Some(exec);
                        } else {
                            chain.verify_shared.get_mut(&t).unwrap()[li] = Some(exec);
                        }
                    }
                }

                // Routed W4A4 experts (all on chain.stream, overlapped with copy_stream)
                moe_ws.forward_layer_tiered_dev(
                    &self.weights,
                    pool,
                    li,
                    &chain.block_in_dev,
                    routed_ids_slice,
                    routed_weights_slice,
                    &mut chain.block_out_dev,
                    t,
                    &chain.stream,
                )?;

                for tok in 0..t {
                    let row_ids = &routed_ids_slice[tok * top_k..(tok + 1) * top_k];
                    for &eid in row_ids {
                        self.observed_profile.record(li, eid as usize, 1);
                    }
                    if record_routed {
                        routed_chunk[tok][li] = row_ids.to_vec();
                    }
                }
            }

            let pm_graph_hit = if graph_t1 {
                chain.decode_post_moe[li].is_some()
            } else if graph_t4 {
                chain
                    .verify_post_moe
                    .get(&t)
                    .is_some_and(|v| v[li].is_some())
            } else {
                false
            };
            if pm_graph_hit {
                let exec = if graph_t1 {
                    chain.decode_post_moe[li].as_ref().unwrap()
                } else {
                    chain.verify_post_moe.get(&t).unwrap()[li].as_ref().unwrap()
                };
                phonon_kernels::graph_launch(exec, &chain.stream).map_err(map_err)?;
                cur_is_a = !cur_is_a;
            } else {
                if use_graphs {
                    phonon_kernels::stream_sync(&chain.stream).map_err(map_err)?;
                    phonon_kernels::stream_begin_capture(&chain.stream).map_err(map_err)?;
                }
                if use_tiered_nosync {
                    moe_ws.launch_tiered_reduce_dev(
                        &chain.routed_weights_dev,
                        &mut chain.block_out_dev,
                        t,
                        &chain.stream,
                    )?;
                }
                // Fused shared_expert_add + MLP HC combine (GPU, ping-pong)
                {
                    let (h_cur, h_nxt) = if cur_is_a {
                        (&chain.hidden_a_dev, &mut chain.hidden_b_dev)
                    } else {
                        (&chain.hidden_b_dev, &mut chain.hidden_a_dev)
                    };
                    hc_ws.shared_add_hc_combine_mat_dev(
                        h_cur,
                        &chain.normed_dev,
                        &mut chain.block_out_dev,
                        &chain.shared_down_dev,
                        &chain.shared_sgate_dev,
                        get_mat(layer.mlp_hc.block_inject_weight.as_ref().unwrap())?,
                        h_nxt,
                        t,
                        &chain.stream,
                    )?;
                    cur_is_a = !cur_is_a;
                }
                if use_graphs {
                    let exec = phonon_kernels::stream_end_capture_instantiate(&chain.stream)
                        .map_err(map_err)?;
                    phonon_kernels::graph_launch(&exec, &chain.stream).map_err(map_err)?;
                    if graph_t1 {
                        chain.decode_post_moe[li] = Some(exec);
                    } else {
                        chain.verify_post_moe.get_mut(&t).unwrap()[li] = Some(exec);
                    }
                }
            }
        }

        self.last_chain_cur_is_a = cur_is_a;
        if let Some(df) = self.dflash.as_ref() {
            self.dflash_last_captured_len = t.min(df.max_taps_tokens);
            self.dflash_last_captured_end_pos = slot.pos_cursor + t;
            self.dflash_last_captured_slot = Some(slot_id);
        }

        if is_dflash_verify {
            let df = self
                .dflash
                .as_mut()
                .expect("DFlash runtime must be initialized for DFlashVerify");
            if fast_greedy && graph_t4 && chain.verify_final_fast.contains_key(&t) {
                phonon_kernels::graph_launch(
                    chain.verify_final_fast.get(&t).unwrap(),
                    &chain.stream,
                )
                .map_err(map_err)?;
                phonon_kernels::stream_sync_poll(&chain.router_done_ev, &chain.stream)
                    .map_err(map_err)?;
                let ids_bytes = t * 5 * 4;
                let ids_u32 = unsafe {
                    std::slice::from_raw_parts(
                        chain.pinned_verify_top5.as_ptr() as *const u32,
                        t * 5,
                    )
                };
                let lps_f32 = unsafe {
                    std::slice::from_raw_parts(
                        chain.pinned_verify_top5.as_ptr().add(ids_bytes) as *const f32,
                        t * 5,
                    )
                };
                let mut out_rows = Vec::with_capacity(t);
                for tok in 0..t {
                    let base = tok * 5;
                    let top5: Vec<(u32, f32)> = (0..5)
                        .map(|i| (ids_u32[base + i], lps_f32[base + i]))
                        .collect();
                    out_rows.push((ids_u32[base], lps_f32[base], top5));
                }
                return Ok((ForwardOut::VerifyGreedy(out_rows), routed_chunk));
            }
            let capturing_vfinal = fast_greedy && graph_t4;
            if capturing_vfinal {
                phonon_kernels::stream_sync(&chain.stream).map_err(map_err)?;
                phonon_kernels::stream_begin_capture(&chain.stream).map_err(map_err)?;
            }
            let h_cur = if cur_is_a {
                &chain.hidden_a_dev
            } else {
                &chain.hidden_b_dev
            };
            hc_ws.hc_mix_mat_dev(
                h_cur,
                get_mat(&self.reg.final_hc_mixer.hc_norm)?,
                get_mat(&self.reg.final_hc_mixer.input_mix_weight_down)?,
                get_mat(&self.reg.final_hc_mixer.input_mix_weight_up)?,
                &mut chain.normed_dev,
                &mut chain.block_in_dev,
                t,
                eps,
                &chain.stream,
            )?;
            if fast_greedy {
                let lm_mat = get_mat(&self.reg.lm_head)?;
                if let DenseMat::VramInt8Row { buf, scales_off } = lm_mat
                    && t <= 8
                    && (h & 15) == 0
                {
                    phonon_kernels::lm_head_int8_row_argmax_top5_dev(
                        &chain.block_in_dev,
                        buf,
                        *scales_off,
                        &mut chain.argmax_scratch_dev,
                        &mut df.verify_ids_dev,
                        &mut df.verify_lps_dev,
                        t,
                        vocab_size,
                        h,
                        &chain.stream,
                    )
                    .map_err(map_err)?;
                } else {
                    lm_mat.linear_dev_async(
                        &chain.block_in_dev,
                        &mut df.verify_logits_dev,
                        t,
                        vocab_size,
                        h,
                        &chain.stream,
                    )?;
                    for tok in 0..t {
                        phonon_kernels::argmax_top5_row_dev(
                            &df.verify_logits_dev,
                            tok * vocab_size,
                            &mut chain.argmax_scratch_dev,
                            &mut df.verify_ids_dev,
                            tok * 5,
                            &mut df.verify_lps_dev,
                            vocab_size,
                            &chain.stream,
                        )
                        .map_err(map_err)?;
                    }
                }
                let ids_bytes = t * 5 * 4;
                let lps_bytes = t * 5 * 4;
                phonon_kernels::copy_d2h_async(
                    &df.verify_ids_dev,
                    0,
                    &mut chain.pinned_verify_top5.as_mut_slice()[..ids_bytes],
                    &chain.stream,
                )
                .map_err(map_err)?;
                phonon_kernels::copy_d2h_async(
                    &df.verify_lps_dev,
                    0,
                    &mut chain.pinned_verify_top5.as_mut_slice()[ids_bytes..ids_bytes + lps_bytes],
                    &chain.stream,
                )
                .map_err(map_err)?;
                if capturing_vfinal {
                    let exec = phonon_kernels::stream_end_capture_instantiate(&chain.stream)
                        .map_err(map_err)?;
                    phonon_kernels::graph_launch(&exec, &chain.stream).map_err(map_err)?;
                    chain.verify_final_fast.insert(t, exec);
                }
                phonon_kernels::stream_sync_poll(&chain.router_done_ev, &chain.stream)
                    .map_err(map_err)?;

                let ids_u32 = unsafe {
                    std::slice::from_raw_parts(
                        chain.pinned_verify_top5.as_ptr() as *const u32,
                        t * 5,
                    )
                };
                let lps_f32 = unsafe {
                    std::slice::from_raw_parts(
                        chain.pinned_verify_top5.as_ptr().add(ids_bytes) as *const f32,
                        t * 5,
                    )
                };
                let mut out_rows = Vec::with_capacity(t);
                for tok in 0..t {
                    let base = tok * 5;
                    let top5: Vec<(u32, f32)> = (0..5)
                        .map(|i| (ids_u32[base + i], lps_f32[base + i]))
                        .collect();
                    out_rows.push((ids_u32[base], lps_f32[base], top5));
                }
                return Ok((ForwardOut::VerifyGreedy(out_rows), routed_chunk));
            } else {
                get_mat(&self.reg.lm_head)?.linear_dev_async(
                    &chain.block_in_dev,
                    &mut df.verify_logits_dev,
                    t,
                    vocab_size,
                    h,
                    &chain.stream,
                )?;
                let mut all_logits = vec![0.0f32; t * vocab_size];
                let dst_u8 = unsafe {
                    std::slice::from_raw_parts_mut(
                        all_logits.as_mut_ptr() as *mut u8,
                        t * vocab_size * 4,
                    )
                };
                phonon_kernels::copy_d2h_async(&df.verify_logits_dev, 0, dst_u8, &chain.stream)
                    .map_err(map_err)?;
                phonon_kernels::stream_sync(&chain.stream).map_err(map_err)?;
                let mut rows = Vec::with_capacity(t);
                for tok in 0..t {
                    rows.push(all_logits[tok * vocab_size..(tok + 1) * vocab_size].to_vec());
                }
                return Ok((ForwardOut::VerifyLogits(rows), routed_chunk));
            }
        }

        slot.pos_cursor += t;

        if matches!(out_mode, ChainOutMode::SkipLogits) {
            return Ok((ForwardOut::Logits(Vec::new()), routed_chunk));
        }

        if fast_greedy
            && graph_t1
            && let Some(ref final_fast_graph) = chain.decode_final_fast
        {
            phonon_kernels::graph_launch(final_fast_graph, &chain.stream).map_err(map_err)?;
            phonon_kernels::stream_sync_poll(&chain.router_done_ev, &chain.stream)
                .map_err(map_err)?;
            let ids =
                unsafe { std::slice::from_raw_parts(chain.pinned_top5.as_ptr() as *const u32, 5) };
            let lps = unsafe {
                std::slice::from_raw_parts(chain.pinned_top5.as_ptr().add(20) as *const f32, 5)
            };
            let top5: Vec<(u32, f32)> = (0..5).map(|i| (ids[i], lps[i])).collect();
            return Ok((ForwardOut::GreedyTop5(ids[0], lps[0], top5), routed_chunk));
        }

        let capturing_t1_final = fast_greedy && graph_t1;
        if capturing_t1_final {
            phonon_kernels::stream_sync(&chain.stream).map_err(map_err)?;
            phonon_kernels::stream_begin_capture(&chain.stream).map_err(map_err)?;
        }

        // 3. Final hyper_connection_mixer (last token only, zero copy via offset)
        {
            let h_cur = if cur_is_a {
                &chain.hidden_a_dev
            } else {
                &chain.hidden_b_dev
            };
            hc_ws.hc_mix_mat_offset_dev(
                h_cur,
                (t - 1) * hdim,
                get_mat(&self.reg.final_hc_mixer.hc_norm)?,
                get_mat(&self.reg.final_hc_mixer.input_mix_weight_down)?,
                get_mat(&self.reg.final_hc_mixer.input_mix_weight_up)?,
                &mut chain.normed_dev,
                &mut chain.block_in_dev,
                1,
                eps,
                &chain.stream,
            )?;
        }

        // 4. LM head -> vocab logits [248320] (fused with argmax_top5 for INT8_ROW fast_greedy)
        if fast_greedy {
            let lm_mat = get_mat(&self.reg.lm_head)?;
            if let DenseMat::VramInt8Row { buf, scales_off } = lm_mat
                && (h & 15) == 0
            {
                phonon_kernels::lm_head_int8_row_argmax_top5_dev(
                    &chain.block_in_dev,
                    buf,
                    *scales_off,
                    &mut chain.argmax_scratch_dev,
                    &mut chain.argmax_ids_dev,
                    &mut chain.argmax_lps_dev,
                    1,
                    vocab_size,
                    h,
                    &chain.stream,
                )
                .map_err(map_err)?;
            } else {
                lm_mat.linear_dev_async(
                    &chain.block_in_dev,
                    &mut chain.logits_dev,
                    1,
                    vocab_size,
                    h,
                    &chain.stream,
                )?;
                phonon_kernels::argmax_top5_dev(
                    &chain.logits_dev,
                    &mut chain.argmax_scratch_dev,
                    &mut chain.argmax_ids_dev,
                    &mut chain.argmax_lps_dev,
                    vocab_size,
                    &chain.stream,
                )
                .map_err(map_err)?;
            }
            phonon_kernels::copy_d2h_async(
                &chain.argmax_ids_dev,
                0,
                &mut chain.pinned_top5.as_mut_slice()[0..20],
                &chain.stream,
            )
            .map_err(map_err)?;
            phonon_kernels::copy_d2h_async(
                &chain.argmax_lps_dev,
                0,
                &mut chain.pinned_top5.as_mut_slice()[20..40],
                &chain.stream,
            )
            .map_err(map_err)?;
            if capturing_t1_final {
                let exec = phonon_kernels::stream_end_capture_instantiate(&chain.stream)
                    .map_err(map_err)?;
                phonon_kernels::graph_launch(&exec, &chain.stream).map_err(map_err)?;
                chain.decode_final_fast = Some(exec);
            }
            phonon_kernels::stream_sync_poll(&chain.router_done_ev, &chain.stream)
                .map_err(map_err)?;

            let ids =
                unsafe { std::slice::from_raw_parts(chain.pinned_top5.as_ptr() as *const u32, 5) };
            let lps = unsafe {
                std::slice::from_raw_parts(chain.pinned_top5.as_ptr().add(20) as *const f32, 5)
            };
            let top5: Vec<(u32, f32)> = (0..5).map(|i| (ids[i], lps[i])).collect();
            Ok((ForwardOut::GreedyTop5(ids[0], lps[0], top5), routed_chunk))
        } else {
            get_mat(&self.reg.lm_head)?.linear_dev_async(
                &chain.block_in_dev,
                &mut chain.logits_dev,
                1,
                vocab_size,
                h,
                &chain.stream,
            )?;
            let lbytes = vocab_size * 4;
            phonon_kernels::copy_d2h_async(
                &chain.logits_dev,
                0,
                &mut chain.pinned_io.as_mut_slice()[..lbytes],
                &chain.stream,
            )
            .map_err(map_err)?;
            phonon_kernels::stream_sync(&chain.stream).map_err(map_err)?;
            let lslice = unsafe {
                std::slice::from_raw_parts(chain.pinned_io.as_ptr() as *const f32, vocab_size)
            };
            Ok((ForwardOut::Logits(lslice.to_vec()), routed_chunk))
        }
    }

    fn commit_verify_dflash(
        &mut self,
        slot_id: usize,
        start_pos: usize,
        accepted_idx: usize,
        verify_t: usize,
        ngram_ctx: &[u32],
    ) -> EngineResult<()> {
        let n_kept = accepted_idx + 1;
        let new_len = start_pos + n_kept;
        let slot = &mut self.slots[slot_id];
        slot.pos_cursor = new_len;
        slot.ple_state.ngram_context.copy_from_slice(ngram_ctx);

        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        let chain = self.chain_ws.as_mut().unwrap();
        let gdn_ws = self.gdn_ws.as_mut().unwrap();
        let df = self.dflash.as_mut().unwrap();

        if n_kept < verify_t {
            for kv in slot.kv_caches_gpu.iter_mut().flatten() {
                kv.seq_len = new_len;
            }
            if let Some(ple_gpu) = slot.ple_state_gpu.as_mut() {
                let len = ple_gpu.conv_state.len_bytes();
                phonon_kernels::copy_d2d_async(
                    &mut ple_gpu.conv_state,
                    0,
                    &df.ple_snaps[accepted_idx],
                    0,
                    len,
                    &chain.stream,
                )
                .map_err(map_err)?;
            }
        }

        // Out-of-place verify left GDN states untouched; commit the n_kept accepted steps in-place.
        for (li, st_opt) in slot.gdn_states_gpu.iter_mut().enumerate() {
            if let (Some(st), Some(rqkv), Some(ra), Some(rb)) = (
                st_opt.as_mut(),
                df.gdn_replay_qkv[li].as_ref(),
                df.gdn_replay_a[li].as_ref(),
                df.gdn_replay_b[li].as_ref(),
            ) {
                gdn_ws.commit_seq_dev(
                    st,
                    self.gdn_weights_gpu[li].as_ref().unwrap(),
                    rqkv,
                    ra,
                    rb,
                    n_kept,
                    &chain.stream,
                )?;
            }
        }
        Ok(())
    }

    fn forward_chunk(
        &mut self,
        token_ids: &[u32],
        hooks: &mut HookBus,
        record_routed: bool,
    ) -> EngineResult<(Vec<f32>, Vec<Vec<Vec<u32>>>)> {
        if std::env::var("PHONON_NO_CHAIN").is_err()
            && self.chain_ws.is_some()
            && self.expert_pool.is_some()
            && self.slots[0].ple_state_gpu.is_some()
            && self.ple_weights_gpu.is_some()
            && self.gdn_ws.is_some()
            && self.qsa_ws.is_some()
            && self.moe_ws.is_some()
            && self.hc_ws.is_some()
        {
            let (out, rc) =
                self.forward_chunk_chained(0, token_ids, hooks, record_routed, false)?;
            let logits = match out {
                ForwardOut::Logits(v) => v,
                ForwardOut::GreedyTop5(..)
                | ForwardOut::VerifyGreedy(..)
                | ForwardOut::VerifyLogits(..) => unreachable!(),
            };
            return Ok((logits, rc));
        }
        let t = token_ids.len();
        let h = self.reg.dims.hidden_size;
        let hc = self.reg.dims.hc_count;
        let hdim = hc * h;
        let eps = self.reg.dims.rms_norm_eps;
        let num_layers = self.reg.dims.num_layers;

        // 1. Embeddings + repeat across 4 hyper-connection streams.
        let emb = self.embed(token_ids)?;
        hooks.record("embed", &[t, h], &emb);

        let mut hidden = vec![0.0f32; t * hdim];
        for tok in 0..t {
            let src = &emb[tok * h..(tok + 1) * h];
            for s in 0..hc {
                let dst = &mut hidden[tok * hdim + s * h..tok * hdim + (s + 1) * h];
                dst.copy_from_slice(src);
            }
        }

        // Positions for mRoPE (text-only: all 3 axes equal the 1D sequence position).
        let positions_3d: Vec<[u32; 3]> = (0..t)
            .map(|i| {
                let p = (self.slots[0].pos_cursor + i) as u32;
                [p, p, p]
            })
            .collect();

        let mut routed_chunk = if record_routed {
            vec![vec![Vec::new(); num_layers]; t]
        } else {
            Vec::new()
        };

        let layer_dump_set = [0usize, 1, 2, 3, 39];
        let qsa_cfg = QsaConfig::qwen4_default();

        // 2. 40 decoder layers.
        for li in 0..num_layers {
            let layer = self.reg.layers[li].clone();

            // PLE injection at layer 1 (before attn_hc.mix).
            if let Some(ple) = &layer.ple {
                let ngram_info = self
                    .weights
                    .ngram_info()
                    .ok_or_else(|| EngineError::Invalid("missing ngram header info".into()))?
                    .clone();
                let ids = compute_ngram_ids(
                    token_ids,
                    &self.slots[0].ple_state.ngram_context,
                    self.reg.dims.eos_token_id,
                    self.reg.dims.heads_per_ngram,
                    &ngram_info.layer_multipliers,
                    &ngram_info.heads_vocab_sizes,
                    &ngram_info.heads_offsets,
                );
                let num_heads = (self.reg.dims.ngram_size - 1) * self.reg.dims.heads_per_ngram;
                let shard_rows = ngram_info.shard_shape[0];
                let head_dim = ngram_info.shard_shape[1];
                let ple_emb = self.ngram_store.lookup(
                    &ids,
                    num_heads,
                    shard_rows,
                    head_dim,
                    ngram_info.embedding_weight_scale,
                    &self.weights,
                    &ple.ngram_shards,
                )?;
                hooks.record("ple_ple_embedding", &[t, h], &ple_emb);

                let key = self.linear(&ple.key_proj, &ple_emb, t, hdim, h)?;
                let val = self.linear(&ple.value_proj, &ple_emb, t, h, h)?;
                if hooks.is_enabled() {
                    let mut kv_cat = Vec::with_capacity(t * (hdim + h));
                    for tok in 0..t {
                        kv_cat.extend_from_slice(&key[tok * hdim..(tok + 1) * hdim]);
                        kv_cat.extend_from_slice(&val[tok * h..(tok + 1) * h]);
                    }
                    hooks.record("ple_kv_proj", &[t, hdim + h], &kv_cat);
                }

                let (gated, conv_in) = ple_gate_cpu(
                    &key,
                    &val,
                    &hidden,
                    self.f32_w(&ple.norm_key),
                    self.f32_w(&ple.norm_query),
                    self.f32_w(&ple.norm_conv),
                    t,
                    hc,
                    h,
                    eps,
                );
                let conv_w = self.f32_w(&ple.conv1d_weight).to_vec();
                hidden = ple_dilated_conv_seq(
                    &mut self.slots[0].ple_state,
                    &conv_in,
                    &conv_w,
                    &gated,
                    &hidden,
                    t,
                );
                self.slots[0].ple_state.advance_ngram_context(token_ids);
                hooks.record("ple_ple", &[t, hdim], &hidden);
            }

            // Attention hyper-connection mix.
            let (attn_in, attn_normed) = self.hc_mix(
                &hidden,
                &layer.attn_hc.hc_norm,
                &layer.attn_hc.input_mix_weight_down,
                &layer.attn_hc.input_mix_weight_up,
                t,
            )?;

            // Attention block: GDN or QSA.
            let attn_out = match layer.kind {
                LayerKind::Gdn => {
                    let g = layer.gdn.as_ref().unwrap();
                    let qkv = self.linear(&g.in_proj_qkv, &attn_in, t, 8192, h)?;
                    let a = self.linear(&g.in_proj_a, &attn_in, t, 32, h)?;
                    let b = self.linear(&g.in_proj_b, &attn_in, t, 32, h)?;
                    let z = self.linear(&g.in_proj_z, &attn_in, t, 4096, h)?;
                    let core = if let (Some(ws), Some(st), Some(gw)) = (
                        self.gdn_ws.as_mut(),
                        self.slots[0].gdn_states_gpu[li].as_mut(),
                        self.gdn_weights_gpu[li].as_ref(),
                    ) {
                        ws.forward_seq(st, gw, &qkv, &a, &b, &z, t)?
                    } else {
                        let conv_w = self.f32_weights.get(&g.conv1d_weight).unwrap().to_vec();
                        let a_log = self.f32_weights.get(&g.a_log).unwrap().to_vec();
                        let dt_bias = self.f32_weights.get(&g.dt_bias).unwrap().to_vec();
                        let norm_w = self.f32_weights.get(&g.norm_weight).unwrap().to_vec();
                        let gw = GdnWeights {
                            conv1d_weight: &conv_w,
                            a_log: &a_log,
                            dt_bias: &dt_bias,
                            norm_weight: &norm_w,
                        };
                        gdn_core_seq(
                            self.slots[0].gdn_states[li].as_mut().unwrap(),
                            &qkv,
                            &a,
                            &b,
                            &z,
                            t,
                            &gw,
                        )
                    };
                    self.linear(&g.out_proj, &core, t, h, 4096)?
                }
                LayerKind::Qsa => {
                    let q = layer.qsa.as_ref().unwrap();
                    let q_gate = self.linear(&q.q_proj, &attn_in, t, 8192, h)?;
                    let k = self.linear(&q.k_proj, &attn_in, t, 512, h)?;
                    let v = self.linear(&q.v_proj, &attn_in, t, 512, h)?;
                    let slot0_pos = self.slots[0].pos_cursor;
                    let core = if let (Some(ws), Some(kv), Some(qw)) = (
                        self.qsa_ws.as_mut(),
                        self.slots[0].kv_caches_gpu[li].as_mut(),
                        self.qsa_weights_gpu[li].as_ref(),
                    ) {
                        ws.forward_chunk(&qsa_cfg, kv, qw, &q_gate, &k, &v, slot0_pos, t)?
                    } else {
                        let q_norm_w = self.f32_weights.get(&q.q_norm).unwrap().to_vec();
                        let k_norm_w = self.f32_weights.get(&q.k_norm).unwrap().to_vec();
                        qsa_core_forward(
                            &qsa_cfg,
                            self.slots[0].kv_caches[li].as_mut().unwrap(),
                            &q_gate,
                            &k,
                            &v,
                            &q_norm_w,
                            &k_norm_w,
                            &positions_3d,
                            t,
                        )
                    };
                    self.linear(&q.o_proj, &core, t, h, 4096)?
                }
            };

            // Attention hyper-connection combine.
            hidden = self.hc_combine(
                &hidden,
                &attn_normed,
                &attn_out,
                layer.attn_hc.block_inject_weight.as_ref().unwrap(),
                t,
            )?;

            // Hook l{NNN}_out matches nvidia/model.py:450 (post-attn_hc.combine, pre-mlp_hc.combine).
            if hooks.is_enabled() && layer_dump_set.contains(&li) {
                hooks.record(&format!("l{li:03}_out"), &[t, hdim], &hidden);
            }

            // MLP hyper-connection mix.
            let (mlp_in, mlp_normed) = self.hc_mix(
                &hidden,
                &layer.mlp_hc.hc_norm,
                &layer.mlp_hc.input_mix_weight_down,
                &layer.mlp_hc.input_mix_weight_up,
                t,
            )?;

            // MoE router logits [t, 256] (hook router_l{NNN}).
            let rlogits = self.linear(
                &layer.moe_dense.router_gate,
                &mlp_in,
                t,
                self.reg.dims.num_experts,
                h,
            )?;
            if hooks.is_enabled() {
                hooks.record(
                    &format!("router_l{li:03}"),
                    &[t, self.reg.dims.num_experts],
                    &rlogits,
                );
            }

            // Routed W4A4 experts (sm_120a NVFP4 grouped GEMM when CUDA is enabled, CPU oracle otherwise).
            let inter = self.reg.dims.moe_intermediate_size;
            let top_k = self.reg.dims.num_experts_per_tok;
            let mut routed_ids_flat = Vec::with_capacity(t * top_k);
            let mut routed_weights_flat = Vec::with_capacity(t * top_k);
            for tok in 0..t {
                let row_logits = &rlogits
                    [tok * self.reg.dims.num_experts..(tok + 1) * self.reg.dims.num_experts];
                let (eids, eweights) = topk_softmax(row_logits, top_k, true);
                for &eid in &eids {
                    self.observed_profile.record(li, eid as usize, 1);
                }
                if record_routed {
                    routed_chunk[tok][li] = eids.clone();
                }
                routed_ids_flat.extend_from_slice(&eids);
                routed_weights_flat.extend_from_slice(&eweights);
            }

            let mut mlp_out = if let Some(ws) = self.moe_ws.as_mut() {
                ws.forward_layer_tiered(
                    &self.weights,
                    self.expert_pool.as_ref(),
                    li,
                    &mlp_in,
                    &routed_ids_flat,
                    &routed_weights_flat,
                    t,
                )?
            } else {
                let mut out = vec![0.0f32; t * h];
                for tok in 0..t {
                    let x_tok = &mlp_in[tok * h..(tok + 1) * h];
                    let out_tok = &mut out[tok * h..(tok + 1) * h];
                    for slot in 0..top_k {
                        let eid = routed_ids_flat[tok * top_k + slot];
                        let ew = routed_weights_flat[tok * top_k + slot];
                        let erec =
                            self.weights
                                .expert_record(li, eid as usize)
                                .ok_or_else(|| {
                                    EngineError::Invalid(format!("missing expert ({li}, {eid})"))
                                })?;
                        let (gc, gs) = self.weights.expert_slices(&erec.gate)?;
                        let (uc, us) = self.weights.expert_slices(&erec.up)?;
                        let (dc, ds) = self.weights.expert_slices(&erec.down)?;
                        let e_out = eval_w4a4_expert(
                            x_tok,
                            &ExpertProjView {
                                codes: gc,
                                scales_tiled: gs,
                                scale2: erec.gate.scale2,
                                input_scale: erec.gate.input_scale,
                            },
                            &ExpertProjView {
                                codes: uc,
                                scales_tiled: us,
                                scale2: erec.up.scale2,
                                input_scale: erec.up.input_scale,
                            },
                            &ExpertProjView {
                                codes: dc,
                                scales_tiled: ds,
                                scale2: erec.down.scale2,
                                input_scale: erec.down.input_scale,
                            },
                            h,
                            inter,
                        )?;
                        for i in 0..h {
                            out_tok[i] += ew * e_out[i];
                        }
                    }
                }
                out
            };

            // Shared expert (VRAM BF16 linear) + sigmoid scalar gate.
            let sh_inter = self.reg.dims.shared_expert_intermediate_size;
            let sg = self.linear(&layer.moe_dense.shared_gate_proj, &mlp_in, t, sh_inter, h)?;
            let su = self.linear(&layer.moe_dense.shared_up_proj, &mlp_in, t, sh_inter, h)?;
            let smid = silu_and_mul_cpu(&sg, &su);
            let sd = self.linear(&layer.moe_dense.shared_down_proj, &smid, t, h, sh_inter)?;
            let sgate = self.linear(&layer.moe_dense.shared_expert_gate, &mlp_in, t, 1, h)?;
            for tok in 0..t {
                let g_val = sigmoid(sgate[tok]);
                for i in 0..h {
                    mlp_out[tok * h + i] += g_val * sd[tok * h + i];
                }
            }

            // MLP hyper-connection combine.
            hidden = self.hc_combine(
                &hidden,
                &mlp_normed,
                &mlp_out,
                layer.mlp_hc.block_inject_weight.as_ref().unwrap(),
                t,
            )?;
        }

        // 3. Final hyper_connection_mixer (only need the last token for lm_head!).
        let last_hidden = &hidden[(t - 1) * hdim..t * hdim];
        let (final_h, _) = self.hc_mix(
            last_hidden,
            &self.reg.final_hc_mixer.hc_norm.clone(),
            &self.reg.final_hc_mixer.input_mix_weight_down.clone(),
            &self.reg.final_hc_mixer.input_mix_weight_up.clone(),
            1,
        )?;

        // 4. LM head -> vocab logits [248320].
        let logits = self.linear(&self.reg.lm_head, &final_h, 1, self.reg.dims.vocab_size, h)?;
        self.slots[0].pos_cursor += t;

        Ok((logits, routed_chunk))
    }

    /// Greedy-generate up to `gen_opts.max_tokens` tokens starting from `prompt_ids`.
    /// Resets KV/GDN/PLE state before prefill so each call is an independent sequence.
    pub fn generate(
        &mut self,
        prompt_ids: &[u32],
        gen_opts: GenerateOpts,
        hooks: &mut HookBus,
    ) -> EngineResult<Generation> {
        self.generate_streaming(prompt_ids, gen_opts, hooks, |_, _| true)
    }

    /// Stream generated tokens via on_token(token_id, logprob).
    /// Prefills in 512-token chunks so long contexts (up to max_seq_len, e.g. 128K)
    /// fit comfortably within fixed GPU workspaces. Returning false from on_token
    /// stops generation early (e.g. client disconnect).
    /// Generate for one prompt; afterwards snapshot the full conversation state (prompt plus
    /// fed generated tokens) so a follow-up turn only prefills its truly new tokens.
    pub fn generate_streaming<F>(
        &mut self,
        prompt_ids: &[u32],
        gen_opts: GenerateOpts,
        hooks: &mut HookBus,
        on_token: F,
    ) -> EngineResult<Generation>
    where
        F: FnMut(u32, f32) -> bool,
    {
        self.generate_streaming_constrained(prompt_ids, gen_opts, None, hooks, on_token)
    }

    /// Stream generated tokens with an optional per-request TokenConstraint
    /// (e.g. JSON / JSON Schema structured output). Passing None executes the exact
    /// default path with zero overhead.
    pub fn generate_streaming_constrained<F>(
        &mut self,
        prompt_ids: &[u32],
        gen_opts: GenerateOpts,
        constraint: Option<&mut (dyn TokenConstraint + '_)>,
        hooks: &mut HookBus,
        on_token: F,
    ) -> EngineResult<Generation>
    where
        F: FnMut(u32, f32) -> bool,
    {
        self.prefix_last_usable = false;
        let t = Instant::now();
        let mut first_ms = None;
        let mut on_token = on_token;
        let g =
            self.generate_streaming_inner(prompt_ids, gen_opts, constraint, hooks, |id, lp| {
                if first_ms.is_none() {
                    first_ms = Some(t.elapsed().as_secs_f64() * 1000.0);
                }
                on_token(id, lp)
            })?;
        if prefix_trace() {
            eprintln!(
                "prefix-trace: first_token_ms={:.2} prefill_ms={:.2}",
                first_ms.unwrap_or(0.0),
                g.prefill_ms
            );
        }
        if self.prefix_last_usable && self.prefix_cache_mode == PrefixCacheMode::Fast {
            let pos = self.slots[0].pos_cursor;
            if pos > prompt_ids.len() && pos <= prompt_ids.len() + g.token_ids.len() {
                let mut toks = prompt_ids.to_vec();
                toks.extend_from_slice(&g.token_ids[..pos - prompt_ids.len()]);
                self.prefix_cache.set_slot_active_tokens(0, toks);
                self.prefix_snapshot(pos)?;
            }
        }
        // Deferred KV capture and recurrent-buffer replenishment run after the response,
        // off the TTFT critical path.
        self.prefix_flush_kv()?;
        if self.prefix_cache_mode.is_enabled() {
            let rec_bytes = self.prefix_state_bytes();
            self.prefix_cache.replenish_recurrent(rec_bytes);
        }
        Ok(g)
    }

    fn generate_streaming_inner<F>(
        &mut self,
        prompt_ids: &[u32],
        gen_opts: GenerateOpts,
        mut constraint: Option<&mut (dyn TokenConstraint + '_)>,
        hooks: &mut HookBus,
        mut on_token: F,
    ) -> EngineResult<Generation>
    where
        F: FnMut(u32, f32) -> bool,
    {
        if prompt_ids.is_empty() {
            return Err(EngineError::Invalid("prompt_ids must not be empty".into()));
        }
        if prompt_ids.len() > self.opts.max_seq_len {
            return Err(EngineError::Invalid(format!(
                "prompt length {} exceeds max_seq_len {}",
                prompt_ids.len(),
                self.opts.max_seq_len
            )));
        }
        let mut token_ids = Vec::with_capacity(gen_opts.max_tokens);
        let mut logprobs = Vec::with_capacity(gen_opts.max_tokens);
        let mut top5 = Vec::with_capacity(gen_opts.max_tokens);
        let mut routed_experts = Vec::new();

        let sampler = SamplerCtx::new(gen_opts.sampling.clone(), prompt_ids);
        let use_fast_greedy = std::env::var("PHONON_NO_CHAIN").is_err()
            && self.chain_ws.is_some()
            && self.expert_pool.is_some()
            && self.slots[0].ple_state_gpu.is_some()
            && self.ple_weights_gpu.is_some()
            && self.gdn_ws.is_some()
            && self.qsa_ws.is_some()
            && self.moe_ws.is_some()
            && self.hc_ws.is_some()
            && !hooks.is_enabled()
            && std::env::var("PHONON_NO_FAST_GREEDY").is_err()
            && gen_opts.sampling.is_none()
            && crate::sampling::logprob_capture().is_none();

        let use_dflash_spec = self.dflash.is_some()
            && gen_opts.max_tokens > 1
            && !hooks.is_enabled()
            && !gen_opts.record_routed_experts
            && std::env::var("PHONON_NO_CHAIN").is_err()
            && self.chain_ws.is_some()
            && self.expert_pool.is_some()
            && self.slots[0].ple_state_gpu.is_some()
            && self.ple_weights_gpu.is_some()
            && self.gdn_ws.is_some()
            && self.qsa_ws.is_some()
            && self.moe_ws.is_some()
            && self.hc_ws.is_some();

        // Prefix cache: only on the fully chained GPU prefill paths without hooks/routing capture.
        let prefix_usable = (use_fast_greedy || use_dflash_spec)
            && !hooks.is_enabled()
            && !gen_opts.record_routed_experts;
        let start = self.prefix_begin(prompt_ids, prefix_usable)?;
        self.prefix_last_usable = prefix_usable && self.prefix_cache_mode.is_enabled();
        if start > 0
            && let Some(p) = &self.prefill_progress
        {
            p.fetch_add(start, std::sync::atomic::Ordering::Relaxed);
        }

        if use_dflash_spec {
            return self.generate_streaming_dflash(
                prompt_ids,
                start,
                prefix_usable,
                gen_opts,
                constraint,
                hooks,
                on_token,
            );
        }

        // Chunked prefill sized to GPU workspace capacity (2048 on >=14 GiB VRAM, 1024 on 12 GiB floor).
        if let Some(m) = self.moe_ws.as_mut() {
            m.last_vram_experts = 0;
            m.last_stream_experts = 0;
        }
        let t0 = Instant::now();
        let mut last_out = ForwardOut::Logits(Vec::new());
        let chunks: Vec<&[u32]> = prefill_spans(prompt_ids, start, self.prefill_chunk);
        if prefix_usable {
            let prefill_fast_greedy =
                use_fast_greedy && !constraint.as_deref().is_some_and(|c| c.is_active());
            let Some((out, mut rchunk)) = self.prefill_chunks_chained(
                &chunks,
                start,
                prefix_usable,
                prefill_fast_greedy,
                hooks,
                gen_opts.record_routed_experts,
                true,
            )?
            else {
                return Ok(Generation {
                    token_ids: Vec::new(),
                    logprobs: Vec::new(),
                    top5: Vec::new(),
                    routed_experts: Vec::new(),
                    prefill_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    decode_ms: 0.0,
                    dflash_stats: None,
                });
            };
            last_out = out;
            if gen_opts.record_routed_experts {
                routed_experts.append(&mut rchunk);
            }
        } else {
            for chunk in chunks {
                if let Some(ref cf) = self.cancel_flag
                    && cf.load(std::sync::atomic::Ordering::Relaxed)
                {
                    return Ok(Generation {
                        token_ids: Vec::new(),
                        logprobs: Vec::new(),
                        top5: Vec::new(),
                        routed_experts: Vec::new(),
                        prefill_ms: t0.elapsed().as_secs_f64() * 1000.0,
                        decode_ms: 0.0,
                        dflash_stats: None,
                    });
                }
                let (chunk_logits, mut rchunk) =
                    self.forward_chunk(chunk, hooks, gen_opts.record_routed_experts)?;
                last_out = ForwardOut::Logits(chunk_logits);
                if gen_opts.record_routed_experts {
                    routed_experts.append(&mut rchunk);
                }
                if let Some(p) = &self.prefill_progress {
                    p.fetch_add(chunk.len(), std::sync::atomic::Ordering::Relaxed);
                }
            }
        }
        let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if prefix_trace() {
            let (ve, se, h2d_ms) = self
                .moe_ws
                .as_mut()
                .map(|m| {
                    let w = m.prof_h2d_wait_ms;
                    m.prof_h2d_wait_ms = 0.0;
                    m.prof_tokens = 0;
                    (m.last_vram_experts, m.last_stream_experts, w)
                })
                .unwrap_or((0, 0, 0.0));
            let mb = se as f64 * (1728.0 * 1024.0) / (1024.0 * 1024.0);
            let ntok = prompt_ids.len() - start;
            let h2d_per_2k = if ntok > 0 {
                h2d_ms / (ntok as f64 / 2048.0)
            } else {
                0.0
            };
            eprintln!(
                "prefix-trace: prefill new_tok={} prefill_ms={:.2} vram_exp={} stream_exp={} stream_mib={:.1} moe_h2d_wait_ms={:.2} ({:.2}ms/2K)",
                ntok, prefill_ms, ve, se, mb, h2d_ms, h2d_per_2k
            );
        }

        let mut sampler = sampler;
        let mut rng_state = gen_opts
            .sampling
            .as_ref()
            .map(|s| s.seed.max(1))
            .unwrap_or(1);
        let t_dec = Instant::now();
        for step in 0..gen_opts.max_tokens {
            let (next_id, lp, t5) = match &mut last_out {
                ForwardOut::GreedyTop5(id, lp, gt5) => {
                    crate::sampling::record_token_logprobs_top5(gt5, *id, *lp);
                    (*id, *lp, gt5.clone())
                }
                ForwardOut::VerifyGreedy(..) | ForwardOut::VerifyLogits(..) => unreachable!(),
                ForwardOut::Logits(logits) => {
                    if let Some(c) = constraint.as_deref_mut()
                        && c.is_active()
                    {
                        c.mask_logits(logits);
                    }
                    if sampler.sampling.is_some() || crate::sampling::logprob_capture().is_some() {
                        let (sid, slp) = sampler.pick(logits, &[], &mut rng_state);
                        let (_, _, gt5) = sample_greedy_top5(logits);
                        (sid, slp, gt5)
                    } else {
                        sample_greedy_top5(logits)
                    }
                }
            };
            sampler.push(next_id);
            if let Some(c) = constraint.as_deref_mut() {
                c.accept_token(next_id);
            }
            token_ids.push(next_id);
            logprobs.push(lp);
            top5.push(t5);

            let keep_going = on_token(next_id, lp);
            if !keep_going {
                break;
            }
            if gen_opts.stop_on_eos && next_id == self.reg.dims.eos_token_id {
                break;
            }
            if step + 1 < gen_opts.max_tokens {
                if self.slots[0].pos_cursor >= self.opts.max_seq_len {
                    break;
                }
                if use_fast_greedy {
                    let step_fast_greedy = !constraint.as_deref().is_some_and(|c| c.is_active());
                    let (out, mut rc) = self.forward_chunk_chained(
                        0,
                        &[next_id],
                        hooks,
                        gen_opts.record_routed_experts,
                        step_fast_greedy,
                    )?;
                    last_out = out;
                    if gen_opts.record_routed_experts {
                        routed_experts.append(&mut rc);
                    }
                } else {
                    let (next_logits, mut rc) =
                        self.forward_chunk(&[next_id], hooks, gen_opts.record_routed_experts)?;
                    last_out = ForwardOut::Logits(next_logits);
                    if gen_opts.record_routed_experts {
                        routed_experts.append(&mut rc);
                    }
                }
            }
        }
        let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;

        Ok(Generation {
            token_ids,
            logprobs,
            top5,
            routed_experts,
            prefill_ms,
            decode_ms,
            dflash_stats: None,
        })
    }
}

/// Per-request sampling state shared by the decode paths: options plus the token
/// history used by repetition / presence / frequency penalties.
#[derive(Debug, Clone, Default)]
pub(crate) struct SamplerCtx {
    pub sampling: Option<SamplingOpts>,
    history: crate::sampling::TokenHistory,
    track_history: bool,
}

impl SamplerCtx {
    pub fn new(sampling: Option<SamplingOpts>, prompt_ids: &[u32]) -> Self {
        let track_history = sampling
            .as_ref()
            .is_some_and(|s| s.controls.needs_history());
        let history = if track_history {
            crate::sampling::TokenHistory::from_tokens(prompt_ids)
        } else {
            crate::sampling::TokenHistory::default()
        };
        Self {
            sampling,
            history,
            track_history,
        }
    }

    /// True when the extra sampler controls are active.
    pub fn has_controls(&self) -> bool {
        self.sampling.as_ref().is_some_and(|s| s.has_controls())
    }

    /// Record an emitted token in the penalty history.
    pub fn push(&mut self, token: u32) {
        if self.track_history {
            self.history.push(token);
        }
    }

    fn adjusted(&self, logits: &[f32], extra: &[u32]) -> Option<Vec<f32>> {
        let s = self.sampling.as_ref()?;
        if !s.has_controls() {
            return None;
        }
        if self.track_history && !extra.is_empty() {
            let mut h = self.history.clone();
            h.extend(extra);
            Some(crate::sampling::adjust_logits(
                logits,
                &s.controls,
                Some(&h),
            ))
        } else {
            Some(crate::sampling::adjust_logits(
                logits,
                &s.controls,
                self.track_history.then_some(&self.history),
            ))
        }
    }

    /// Pick the next token from full logits.
    ///
    /// Without extra controls this is exactly the previous behaviour: `sample_top_p`
    /// for stochastic requests, greedy top-5 otherwise. `extra` lists draft tokens
    /// already accepted earlier in the current speculative window (penalty history).
    pub fn pick(&self, logits: &[f32], extra: &[u32], rng_state: &mut u64) -> (u32, f32) {
        crate::sampling::record_token_logprobs_pending(logits);
        let out = match self.sampling.as_ref() {
            Some(s) if s.has_controls() => {
                let adj = self
                    .adjusted(logits, extra)
                    .unwrap_or_else(|| logits.to_vec());
                if s.is_stochastic() {
                    let p = crate::sampling::logits_to_sampling_probs(
                        &adj,
                        s.temperature,
                        s.top_p,
                        &s.controls,
                    );
                    crate::sampling::sample_from_probs(&p, rng_state)
                } else {
                    let id = crate::sampling::argmax_adjusted(&adj);
                    let lp = crate::sampling::raw_logprobs_for(&adj, &[id])[0];
                    (id, lp)
                }
            }
            Some(s) => sample_top_p(logits, s.temperature, s.top_p, rng_state),
            None => {
                let (id, lp, _) = sample_greedy_top5(logits);
                (id, lp)
            }
        };
        crate::sampling::finish_token_logprobs(out.0);
        out
    }

    /// Target distribution for speculative verification of one row.
    /// `None` when the request is greedy with active controls (handled by argmax instead).
    pub fn verify_probs(&self, logits: &[f32], extra: &[u32]) -> Option<Vec<f32>> {
        let s = self.sampling.as_ref()?;
        if !s.has_controls() {
            return Some(crate::sampling::logits_to_top_p_probs(
                logits,
                s.temperature,
                s.top_p,
            ));
        }
        if !s.is_stochastic() {
            return None;
        }
        let adj = self
            .adjusted(logits, extra)
            .unwrap_or_else(|| logits.to_vec());
        Some(crate::sampling::logits_to_sampling_probs(
            &adj,
            s.temperature,
            s.top_p,
            &s.controls,
        ))
    }

    /// Greedy choice for speculative verification with active controls.
    pub fn verify_greedy(&self, logits: &[f32], extra: &[u32]) -> (u32, f32) {
        let adj = self
            .adjusted(logits, extra)
            .unwrap_or_else(|| logits.to_vec());
        let id = crate::sampling::argmax_adjusted(&adj);
        let lp = crate::sampling::raw_logprobs_for(&adj, &[id])[0];
        (id, lp)
    }
}

/// Output of a single prefill-end or decode step for one sequence slot.
#[derive(Debug, Clone)]
pub enum StepOut {
    Greedy { token_id: u32, logprob: f32 },
    Logits(Vec<f32>),
}

impl Engine {
    /// Number of VRAM-resident experts in the active tier plan.
    pub fn vram_experts(&self) -> usize {
        self.tier_plan.n_vram_experts
    }

    /// Resolve a StepOut into (token_id, logprob) using greedy or top-p sampling.
    pub fn sample_step_out(
        out: StepOut,
        sampling: Option<SamplingOpts>,
        rng_state: &mut u64,
    ) -> (u32, f32) {
        Self::sample_step_out_constrained(out, sampling, rng_state, None)
    }

    pub fn sample_step_out_constrained(
        out: StepOut,
        sampling: Option<SamplingOpts>,
        rng_state: &mut u64,
        mut constraint: Option<&mut (dyn TokenConstraint + '_)>,
    ) -> (u32, f32) {
        let (tid, lp) = match out {
            StepOut::Greedy { token_id, logprob } => (token_id, logprob),
            StepOut::Logits(mut logits) => {
                if let Some(c) = constraint.as_deref_mut()
                    && c.is_active()
                {
                    c.mask_logits(&mut logits);
                }
                if let Some(samp) = sampling {
                    sample_top_p(&logits, samp.temperature, samp.top_p, rng_state)
                } else {
                    let (id, lp, _) = sample_greedy_top5(&logits);
                    (id, lp)
                }
            }
        };
        if let Some(c) = constraint {
            c.accept_token(tid);
        }
        (tid, lp)
    }

    /// Like Engine::sample_step_out, but applies the extra sampler controls of
    /// the given sampler context (with its penalty history) and an optional token constraint.
    pub(crate) fn sample_step_out_with_constrained(
        out: StepOut,
        sampling: Option<SamplingOpts>,
        sampler: Option<&SamplerCtx>,
        rng_state: &mut u64,
        mut constraint: Option<&mut (dyn TokenConstraint + '_)>,
    ) -> (u32, f32) {
        let (tid, lp) = match out {
            StepOut::Greedy { token_id, logprob } => {
                crate::sampling::record_token_logprobs_top5(&[], token_id, logprob);
                (token_id, logprob)
            }
            StepOut::Logits(mut logits) => {
                if let Some(c) = constraint.as_deref_mut()
                    && c.is_active()
                {
                    c.mask_logits(&mut logits);
                }
                if let Some(sc) = sampler
                    && (sc.sampling.is_some() || crate::sampling::logprob_capture().is_some())
                {
                    sc.pick(&logits, &[], rng_state)
                } else if sampling.is_some() || crate::sampling::logprob_capture().is_some() {
                    let sc = SamplerCtx::new(sampling, &[]);
                    sc.pick(&logits, &[], rng_state)
                } else {
                    let (id, lp, _) = sample_greedy_top5(&logits);
                    (id, lp)
                }
            }
        };
        if let Some(c) = constraint {
            c.accept_token(tid);
        }
        (tid, lp)
    }

    /// Run one prefill chunk for slot_id.
    /// When is_last is true, returns Some(StepOut) for sampling the first generated token.
    pub fn prefill_slot_chunk(
        &mut self,
        slot_id: usize,
        token_ids: &[u32],
        is_last: bool,
        fast_greedy: bool,
    ) -> EngineResult<Option<StepOut>> {
        if token_ids.is_empty() {
            return Err(EngineError::Invalid(
                "prefill_slot_chunk: empty chunk".into(),
            ));
        }
        let mut hooks = HookBus::disabled();
        if self.chain_ws.is_some() {
            let mode = if is_last {
                ChainOutMode::LastToken { fast_greedy }
            } else {
                ChainOutMode::SkipLogits
            };
            let (out, _) =
                self.forward_chunk_chained_ex(slot_id, token_ids, &mut hooks, false, mode)?;
            if !is_last {
                return Ok(None);
            }
            match out {
                ForwardOut::GreedyTop5(token_id, logprob, _) => {
                    Ok(Some(StepOut::Greedy { token_id, logprob }))
                }
                ForwardOut::Logits(logits) => Ok(Some(StepOut::Logits(logits))),
                _ => unreachable!(),
            }
        } else {
            let _ = slot_id;
            let (logits, _) = self.forward_chunk(token_ids, &mut hooks, false)?;
            if !is_last {
                return Ok(None);
            }
            if fast_greedy {
                let (token_id, logprob, _) = sample_greedy_top5(&logits);
                Ok(Some(StepOut::Greedy { token_id, logprob }))
            } else {
                Ok(Some(StepOut::Logits(logits)))
            }
        }
    }

    /// Run one decode step across B active slots (items = &[(slot_id, input_token_id)]).
    /// - B == 1 delegates directly to forward_chunk_chained (full CUDA graphs, bit-identical to N=1).
    /// - B >= 2 runs a single batched GPU pass over all B rows (dense/HC/shared/MoE amortized,
    ///   per-slot PLE/GDN/QSA at t=1) producing output bitwise-identical to solo greedy decode.
    pub fn decode_batch_step(
        &mut self,
        items: &[(usize, u32)],
        fast_greedy: bool,
    ) -> EngineResult<Vec<StepOut>> {
        let t = items.len();
        if t == 0 {
            return Ok(Vec::new());
        }
        if t > self.opts.max_running {
            return Err(EngineError::Invalid(format!(
                "decode_batch_step: batch size {} exceeds max_running {}",
                t, self.opts.max_running
            )));
        }

        // Fast path: B == 1 stays on the exact solo forward_chunk_chained path (with CUDA graphs).
        if t == 1 {
            let (slot_id, tok) = items[0];
            let mut hooks = HookBus::disabled();
            if self.chain_ws.is_some() {
                let (out, _) =
                    self.forward_chunk_chained(slot_id, &[tok], &mut hooks, false, fast_greedy)?;
                let step = match out {
                    ForwardOut::GreedyTop5(token_id, logprob, _) => {
                        StepOut::Greedy { token_id, logprob }
                    }
                    ForwardOut::Logits(logits) => StepOut::Logits(logits),
                    _ => unreachable!(),
                };
                return Ok(vec![step]);
            } else {
                let _ = slot_id;
                let (logits, _) = self.forward_chunk(&[tok], &mut hooks, false)?;
                let step = if fast_greedy {
                    let (token_id, logprob, _) = sample_greedy_top5(&logits);
                    StepOut::Greedy { token_id, logprob }
                } else {
                    StepOut::Logits(logits)
                };
                return Ok(vec![step]);
            }
        }

        // CPU fallback when GPU chaining is unavailable.
        if self.chain_ws.is_none() {
            let mut hooks = HookBus::disabled();
            let mut outs = Vec::with_capacity(t);
            for &(slot_id, tok) in items {
                let _ = slot_id;
                let (logits, _) = self.forward_chunk(&[tok], &mut hooks, false)?;
                if fast_greedy {
                    let (token_id, logprob, _) = sample_greedy_top5(&logits);
                    outs.push(StepOut::Greedy { token_id, logprob });
                } else {
                    outs.push(StepOut::Logits(logits));
                }
            }
            return Ok(outs);
        }

        // Batched GPU decode path (B = 2..=max_running).
        for &(slot_id, _) in items {
            if slot_id >= self.slots.len() {
                return Err(EngineError::Invalid(format!(
                    "decode_batch_step: slot_id {} out of range (max_running={})",
                    slot_id,
                    self.slots.len()
                )));
            }
            if self.slots[slot_id].pos_cursor >= self.opts.max_seq_len {
                return Err(EngineError::Invalid(format!(
                    "decode_batch_step: slot {} pos {} >= max_seq_len {}",
                    slot_id, self.slots[slot_id].pos_cursor, self.opts.max_seq_len
                )));
            }
        }

        let map_err = |e: phonon_kernels::CudaError| EngineError::Cuda(e.to_string());
        let h = self.reg.dims.hidden_size;
        let hc = self.reg.dims.hc_count;
        let hdim = hc * h;
        let eps = self.reg.dims.rms_norm_eps;
        let num_experts = self.reg.dims.num_experts;
        let top_k = self.reg.dims.num_experts_per_tok;
        let sh_inter = self.reg.dims.shared_expert_intermediate_size;
        let vocab_size = self.reg.dims.vocab_size;
        let qsa_cfg = QsaConfig::qwen4_default();
        let vram_mats = &self.vram_mats;
        let get_mat = |name: &str| -> EngineResult<&DenseMat> {
            match vram_mats.get(name) {
                Some(
                    m @ (DenseMat::Vram(_)
                    | DenseMat::VramInt8Row { .. }
                    | DenseMat::VramFp8Row { .. }),
                ) => Ok(m),
                _ => Err(EngineError::Invalid(format!("missing VRAM mat {name}"))),
            }
        };

        // 1. Embed all B tokens on host -> upload [B, h] -> repeat_hc -> hidden_a_dev [B, hc*h].
        let batch_toks: Vec<u32> = items.iter().map(|&(_, tok)| tok).collect();
        let emb_host = self.embed(&batch_toks)?;
        let emb_bytes = t * h * 4;
        let emb_u8 =
            unsafe { std::slice::from_raw_parts(emb_host.as_ptr() as *const u8, emb_bytes) };

        let chain = self.chain_ws.as_mut().unwrap();
        let hc_ws = self.hc_ws.as_mut().unwrap();
        let gdn_ws = self.gdn_ws.as_mut().unwrap();
        let qsa_ws = self.qsa_ws.as_mut().unwrap();
        let moe_ws = self.moe_ws.as_mut().unwrap();
        let pool = self.expert_pool.as_ref().unwrap();

        chain.pinned_io.as_mut_slice()[..emb_bytes].copy_from_slice(emb_u8);
        phonon_kernels::copy_h2d_async(
            &mut chain.emb_dev,
            0,
            &chain.pinned_io.as_slice()[..emb_bytes],
            &chain.stream,
        )
        .map_err(map_err)?;
        phonon_kernels::embed_repeat_hc_dev(
            &chain.emb_dev,
            &mut chain.hidden_a_dev,
            t,
            hc,
            h,
            &chain.stream,
        )
        .map_err(map_err)?;

        let mut cur_is_a = true;
        let num_layers = self.reg.layers.len();

        for li in 0..num_layers {
            let layer = &self.reg.layers[li];

            // Layer 1 PLE injection: per-slot n-gram lookup, batched projections & gate, per-slot dilated conv.
            if let Some(ple) = &layer.ple {
                let ngram_info = self
                    .weights
                    .ngram_info()
                    .ok_or_else(|| EngineError::Invalid("missing ngram header info".into()))?
                    .clone();
                let num_heads = (self.reg.dims.ngram_size - 1) * self.reg.dims.heads_per_ngram;
                let shard_rows = ngram_info.shard_shape[0];
                let head_dim = ngram_info.shard_shape[1];

                let mut ple_emb = Vec::with_capacity(t * h);
                for &(slot_id, tok) in items {
                    let ids = compute_ngram_ids(
                        &[tok],
                        &self.slots[slot_id].ple_state.ngram_context,
                        self.reg.dims.eos_token_id,
                        self.reg.dims.heads_per_ngram,
                        &ngram_info.layer_multipliers,
                        &ngram_info.heads_vocab_sizes,
                        &ngram_info.heads_offsets,
                    );
                    let row_emb = self.ngram_store.lookup(
                        &ids,
                        num_heads,
                        shard_rows,
                        head_dim,
                        ngram_info.embedding_weight_scale,
                        &self.weights,
                        &ple.ngram_shards,
                    )?;
                    ple_emb.extend_from_slice(&row_emb);
                }

                let ple_bytes = t * h * 4;
                let ple_u8 =
                    unsafe { std::slice::from_raw_parts(ple_emb.as_ptr() as *const u8, ple_bytes) };
                chain.pinned_io.as_mut_slice()[..ple_bytes].copy_from_slice(ple_u8);
                phonon_kernels::copy_h2d_async(
                    &mut chain.ple_emb_dev,
                    0,
                    &chain.pinned_io.as_slice()[..ple_bytes],
                    &chain.stream,
                )
                .map_err(map_err)?;

                get_mat(&ple.key_proj)?.linear_dev_async(
                    &chain.ple_emb_dev,
                    &mut chain.ple_key_dev,
                    t,
                    hdim,
                    h,
                    &chain.stream,
                )?;
                get_mat(&ple.value_proj)?.linear_dev_async(
                    &chain.ple_emb_dev,
                    &mut chain.ple_val_dev,
                    t,
                    h,
                    h,
                    &chain.stream,
                )?;

                let ple_w = self.ple_weights_gpu.as_ref().unwrap();
                let (h_cur, h_nxt) = if cur_is_a {
                    (&chain.hidden_a_dev, &mut chain.hidden_b_dev)
                } else {
                    (&chain.hidden_b_dev, &mut chain.hidden_a_dev)
                };
                phonon_kernels::ple_gate_dev(
                    &chain.ple_key_dev,
                    &chain.ple_val_dev,
                    h_cur,
                    &ple_w.norm_key_w,
                    &ple_w.norm_query_w,
                    &ple_w.norm_conv_w,
                    &mut chain.ple_gated_dev,
                    &mut chain.ple_conv_in_dev,
                    t,
                    hc,
                    h,
                    eps,
                    &chain.stream,
                )
                .map_err(map_err)?;

                for (row_idx, &(slot_id, tok)) in items.iter().enumerate() {
                    let ple_gpu = self.slots[slot_id].ple_state_gpu.as_mut().unwrap();
                    phonon_kernels::ple_dilated_conv_row_dev(
                        &mut ple_gpu.conv_state,
                        &chain.ple_conv_in_dev,
                        &ple_w.conv1d_weight,
                        &chain.ple_gated_dev,
                        h_cur,
                        h_nxt,
                        row_idx,
                        ple_gpu.hc_hidden_size,
                        ple_gpu.conv_kernel,
                        ple_gpu.dilation,
                        ple_gpu.conv_state_len,
                        &chain.stream,
                    )
                    .map_err(map_err)?;
                    self.slots[slot_id].ple_state.advance_ngram_context(&[tok]);
                }
                cur_is_a = !cur_is_a;
            }

            // Attention HC mix (batched B rows)
            {
                let h_cur = if cur_is_a {
                    &chain.hidden_a_dev
                } else {
                    &chain.hidden_b_dev
                };
                hc_ws.hc_mix_mat_dev(
                    h_cur,
                    get_mat(&layer.attn_hc.hc_norm)?,
                    get_mat(&layer.attn_hc.input_mix_weight_down)?,
                    get_mat(&layer.attn_hc.input_mix_weight_up)?,
                    &mut chain.normed_dev,
                    &mut chain.block_in_dev,
                    t,
                    eps,
                    &chain.stream,
                )?;
            }

            // Attention block: batched projections + per-slot t=1 GDN or QSA core
            match layer.kind {
                LayerKind::Gdn => {
                    let g = layer.gdn.as_ref().unwrap();
                    crate::dense::linear_fused4_dev_async(
                        &chain.block_in_dev,
                        (get_mat(&g.in_proj_qkv)?, &mut chain.attn_qkv_dev, 8192),
                        (get_mat(&g.in_proj_a)?, &mut chain.attn_a_dev, 32),
                        (get_mat(&g.in_proj_b)?, &mut chain.attn_b_dev, 32),
                        (get_mat(&g.in_proj_z)?, &mut chain.attn_z_dev, 4096),
                        t,
                        h,
                        &chain.stream,
                    )?;
                    let gdn_w = self.gdn_weights_gpu[li].as_ref().unwrap();
                    for (row_idx, &(slot_id, _)) in items.iter().enumerate() {
                        gdn_ws.forward_step_row_dev(
                            self.slots[slot_id].gdn_states_gpu[li].as_mut().unwrap(),
                            gdn_w,
                            &chain.attn_qkv_dev,
                            &chain.attn_a_dev,
                            &chain.attn_b_dev,
                            &chain.attn_z_dev,
                            &mut chain.attn_core_dev,
                            row_idx,
                            &chain.stream,
                        )?;
                    }
                    get_mat(&g.out_proj)?.linear_dev_async(
                        &chain.attn_core_dev,
                        &mut chain.block_out_dev,
                        t,
                        h,
                        4096,
                        &chain.stream,
                    )?;
                }
                LayerKind::Qsa => {
                    let q = layer.qsa.as_ref().unwrap();
                    crate::dense::linear_fused3_dev_async(
                        &chain.block_in_dev,
                        (get_mat(&q.q_proj)?, &mut chain.attn_qkv_dev, 8192),
                        (get_mat(&q.k_proj)?, &mut chain.attn_a_dev, 512),
                        (get_mat(&q.v_proj)?, &mut chain.attn_b_dev, 512),
                        t,
                        h,
                        &chain.stream,
                    )?;
                    let qsa_w = self.qsa_weights_gpu[li].as_ref().unwrap();
                    for (row_idx, &(slot_id, _)) in items.iter().enumerate() {
                        let start_pos = self.slots[slot_id].pos_cursor;
                        qsa_ws.forward_step_row_dev(
                            &qsa_cfg,
                            self.slots[slot_id].kv_caches_gpu[li].as_mut().unwrap(),
                            qsa_w,
                            &chain.attn_qkv_dev,
                            &chain.attn_a_dev,
                            &chain.attn_b_dev,
                            &mut chain.attn_core_dev,
                            start_pos,
                            row_idx,
                            &chain.stream,
                        )?;
                    }
                    get_mat(&q.o_proj)?.linear_dev_async(
                        &chain.attn_core_dev,
                        &mut chain.block_out_dev,
                        t,
                        h,
                        4096,
                        &chain.stream,
                    )?;
                }
            }

            // Attention HC combine (batched B rows)
            {
                let (h_cur, h_nxt) = if cur_is_a {
                    (&chain.hidden_a_dev, &mut chain.hidden_b_dev)
                } else {
                    (&chain.hidden_b_dev, &mut chain.hidden_a_dev)
                };
                hc_ws.hc_combine_mat_dev(
                    h_cur,
                    &chain.normed_dev,
                    &chain.block_out_dev,
                    get_mat(layer.attn_hc.block_inject_weight.as_ref().unwrap())?,
                    h_nxt,
                    t,
                    &chain.stream,
                )?;
                cur_is_a = !cur_is_a;
            }

            // MLP HC mix (batched B rows)
            {
                let h_cur = if cur_is_a {
                    &chain.hidden_a_dev
                } else {
                    &chain.hidden_b_dev
                };
                hc_ws.hc_mix_mat_dev(
                    h_cur,
                    get_mat(&layer.mlp_hc.hc_norm)?,
                    get_mat(&layer.mlp_hc.input_mix_weight_down)?,
                    get_mat(&layer.mlp_hc.input_mix_weight_up)?,
                    &mut chain.normed_dev,
                    &mut chain.block_in_dev,
                    t,
                    eps,
                    &chain.stream,
                )?;
            }

            // Router gate + GPU topk_softmax + single sync
            get_mat(&layer.moe_dense.router_gate)?.linear_dev_async(
                &chain.block_in_dev,
                &mut chain.router_logits_dev,
                t,
                num_experts,
                h,
                &chain.stream,
            )?;
            phonon_kernels::router_topk_softmax_dev(
                &chain.router_logits_dev,
                &mut chain.routed_ids_dev,
                &mut chain.routed_weights_dev,
                t,
                num_experts,
                top_k,
                true,
                &chain.stream,
            )
            .map_err(map_err)?;

            let rbytes = t * top_k * 4;
            phonon_kernels::copy_d2h_async(
                &chain.routed_ids_dev,
                0,
                &mut chain.pinned_router_ids.as_mut_slice()[..rbytes],
                &chain.stream,
            )
            .map_err(map_err)?;
            phonon_kernels::copy_d2h_async(
                &chain.routed_weights_dev,
                0,
                &mut chain.pinned_router_weights.as_mut_slice()[..rbytes],
                &chain.stream,
            )
            .map_err(map_err)?;
            if t <= 4 {
                phonon_kernels::stream_sync_poll(&chain.router_done_ev, &chain.stream)
                    .map_err(map_err)?;
            } else {
                phonon_kernels::stream_sync(&chain.stream).map_err(map_err)?;
            }

            let routed_ids_slice = unsafe {
                std::slice::from_raw_parts(
                    chain.pinned_router_ids.as_ptr() as *const u32,
                    t * top_k,
                )
            };
            let routed_weights_slice = unsafe {
                std::slice::from_raw_parts(
                    chain.pinned_router_weights.as_ptr() as *const f32,
                    t * top_k,
                )
            };

            // Shared expert (batched B rows, overlaps with ExpertPool H2D)
            if t <= 16 && (h & 7) == 0 {
                shared_expert_gate_up_silu_sgate_mat_dev(
                    &chain.block_in_dev,
                    get_mat(&layer.moe_dense.shared_gate_proj)?,
                    get_mat(&layer.moe_dense.shared_up_proj)?,
                    get_mat(&layer.moe_dense.shared_expert_gate)?,
                    &mut chain.shared_mid_dev,
                    &mut chain.shared_sgate_dev,
                    t,
                    sh_inter,
                    h,
                    &chain.stream,
                )?;
                get_mat(&layer.moe_dense.shared_down_proj)?.linear_dev_async(
                    &chain.shared_mid_dev,
                    &mut chain.shared_down_dev,
                    t,
                    h,
                    sh_inter,
                    &chain.stream,
                )?;
            } else {
                get_mat(&layer.moe_dense.shared_gate_proj)?.linear_dev_async(
                    &chain.block_in_dev,
                    &mut chain.shared_gate_dev,
                    t,
                    sh_inter,
                    h,
                    &chain.stream,
                )?;
                get_mat(&layer.moe_dense.shared_up_proj)?.linear_dev_async(
                    &chain.block_in_dev,
                    &mut chain.shared_up_dev,
                    t,
                    sh_inter,
                    h,
                    &chain.stream,
                )?;
                phonon_kernels::silu_mul_dev(
                    &chain.shared_gate_dev,
                    &chain.shared_up_dev,
                    &mut chain.shared_mid_dev,
                    t * sh_inter,
                    &chain.stream,
                )
                .map_err(map_err)?;
                get_mat(&layer.moe_dense.shared_down_proj)?.linear_dev_async(
                    &chain.shared_mid_dev,
                    &mut chain.shared_down_dev,
                    t,
                    h,
                    sh_inter,
                    &chain.stream,
                )?;
                get_mat(&layer.moe_dense.shared_expert_gate)?.linear_dev_async(
                    &chain.block_in_dev,
                    &mut chain.shared_sgate_dev,
                    t,
                    1,
                    h,
                    &chain.stream,
                )?;
            }

            for &eid in routed_ids_slice {
                self.observed_profile.record(li, eid as usize, 1);
            }

            // Routed W4A4 experts (batched across all B*top_k pairs)
            moe_ws.forward_layer_tiered_dev(
                &self.weights,
                pool,
                li,
                &chain.block_in_dev,
                routed_ids_slice,
                routed_weights_slice,
                &mut chain.block_out_dev,
                t,
                &chain.stream,
            )?;

            // Fused shared_expert_add + MLP HC combine
            {
                let (h_cur, h_nxt) = if cur_is_a {
                    (&chain.hidden_a_dev, &mut chain.hidden_b_dev)
                } else {
                    (&chain.hidden_b_dev, &mut chain.hidden_a_dev)
                };
                hc_ws.shared_add_hc_combine_mat_dev(
                    h_cur,
                    &chain.normed_dev,
                    &mut chain.block_out_dev,
                    &chain.shared_down_dev,
                    &chain.shared_sgate_dev,
                    get_mat(layer.mlp_hc.block_inject_weight.as_ref().unwrap())?,
                    h_nxt,
                    t,
                    &chain.stream,
                )?;
                cur_is_a = !cur_is_a;
            }
        }

        self.last_chain_cur_is_a = cur_is_a;
        for &(slot_id, _) in items {
            self.slots[slot_id].pos_cursor += 1;
        }

        // Final HC mix + batched LM head [B, vocab_size]
        let h_cur = if cur_is_a {
            &chain.hidden_a_dev
        } else {
            &chain.hidden_b_dev
        };
        hc_ws.hc_mix_mat_dev(
            h_cur,
            get_mat(&self.reg.final_hc_mixer.hc_norm)?,
            get_mat(&self.reg.final_hc_mixer.input_mix_weight_down)?,
            get_mat(&self.reg.final_hc_mixer.input_mix_weight_up)?,
            &mut chain.normed_dev,
            &mut chain.block_in_dev,
            t,
            eps,
            &chain.stream,
        )?;

        let batch_logits = chain
            .batch_logits_dev
            .as_mut()
            .ok_or_else(|| EngineError::Invalid("batch_logits_dev not allocated".into()))?;
        let lm_mat = get_mat(&self.reg.lm_head)?;
        if fast_greedy {
            let batch_ids = chain.batch_ids_dev.as_mut().unwrap();
            let batch_lps = chain.batch_lps_dev.as_mut().unwrap();
            if let DenseMat::VramInt8Row { buf, scales_off } = lm_mat
                && t <= 4
                && (h & 15) == 0
            {
                phonon_kernels::lm_head_int8_row_argmax_top5_dev(
                    &chain.block_in_dev,
                    buf,
                    *scales_off,
                    &mut chain.argmax_scratch_dev,
                    batch_ids,
                    batch_lps,
                    t,
                    vocab_size,
                    h,
                    &chain.stream,
                )
                .map_err(map_err)?;
            } else {
                lm_mat.linear_dev_async(
                    &chain.block_in_dev,
                    batch_logits,
                    t,
                    vocab_size,
                    h,
                    &chain.stream,
                )?;
                for row in 0..t {
                    phonon_kernels::argmax_top5_row_dev(
                        batch_logits,
                        row * vocab_size,
                        &mut chain.argmax_scratch_dev,
                        batch_ids,
                        row * 5,
                        batch_lps,
                        vocab_size,
                        &chain.stream,
                    )
                    .map_err(map_err)?;
                }
            }
            let ids_bytes = t * 5 * 4;
            let lps_bytes = t * 5 * 4;
            if t <= DFLASH2_MAX_BLOCK {
                phonon_kernels::copy_d2h_async(
                    batch_ids,
                    0,
                    &mut chain.pinned_verify_top5.as_mut_slice()[..ids_bytes],
                    &chain.stream,
                )
                .map_err(map_err)?;
                phonon_kernels::copy_d2h_async(
                    batch_lps,
                    0,
                    &mut chain.pinned_verify_top5.as_mut_slice()[ids_bytes..ids_bytes + lps_bytes],
                    &chain.stream,
                )
                .map_err(map_err)?;
                phonon_kernels::stream_sync_poll(&chain.router_done_ev, &chain.stream)
                    .map_err(map_err)?;
                let ids_u32 = unsafe {
                    std::slice::from_raw_parts(
                        chain.pinned_verify_top5.as_ptr() as *const u32,
                        t * 5,
                    )
                };
                let lps_f32 = unsafe {
                    std::slice::from_raw_parts(
                        chain.pinned_verify_top5.as_ptr().add(ids_bytes) as *const f32,
                        t * 5,
                    )
                };
                let mut outs = Vec::with_capacity(t);
                for row in 0..t {
                    outs.push(StepOut::Greedy {
                        token_id: ids_u32[row * 5],
                        logprob: lps_f32[row * 5],
                    });
                }
                Ok(outs)
            } else {
                let mut host_ids = vec![0u8; ids_bytes];
                let mut host_lps = vec![0u8; lps_bytes];
                phonon_kernels::copy_d2h_async(batch_ids, 0, &mut host_ids, &chain.stream)
                    .map_err(map_err)?;
                phonon_kernels::copy_d2h_async(batch_lps, 0, &mut host_lps, &chain.stream)
                    .map_err(map_err)?;
                phonon_kernels::stream_sync(&chain.stream).map_err(map_err)?;
                let ids_u32 =
                    unsafe { std::slice::from_raw_parts(host_ids.as_ptr() as *const u32, t * 5) };
                let lps_f32 =
                    unsafe { std::slice::from_raw_parts(host_lps.as_ptr() as *const f32, t * 5) };
                let mut outs = Vec::with_capacity(t);
                for row in 0..t {
                    outs.push(StepOut::Greedy {
                        token_id: ids_u32[row * 5],
                        logprob: lps_f32[row * 5],
                    });
                }
                Ok(outs)
            }
        } else {
            lm_mat.linear_dev_async(
                &chain.block_in_dev,
                batch_logits,
                t,
                vocab_size,
                h,
                &chain.stream,
            )?;
            let mut all_logits = vec![0.0f32; t * vocab_size];
            let dst_u8 = unsafe {
                std::slice::from_raw_parts_mut(
                    all_logits.as_mut_ptr() as *mut u8,
                    t * vocab_size * 4,
                )
            };
            phonon_kernels::copy_d2h_async(batch_logits, 0, dst_u8, &chain.stream)
                .map_err(map_err)?;
            phonon_kernels::stream_sync(&chain.stream).map_err(map_err)?;
            Ok(all_logits
                .chunks_exact(vocab_size)
                .map(|c| StepOut::Logits(c.to_vec()))
                .collect())
        }
    }
}

/// Outputs of isolated single-op / single-layer probes fed with golden reference inputs
/// (`docs/TESTING.md` gates G1b, G1d, G1e).
#[derive(Debug, Clone)]
pub struct IsolatedGoldenProbes {
    /// G1b: layer-0 router logits `[t, 256]` from golden `c000_l000_out`.
    pub router_l000: Vec<f32>,
    /// G1d: `ple_ple` `[t, 8192]` from golden `c000_l000_out` + golden `c000_router_l000`
    /// through L0 W4A4 MoE + L1 PLE.
    pub ple_ple: Vec<f32>,
    /// G1e: `l003_out` `[t, 8192]` from golden `c000_l002_out` + golden `c000_router_l002`
    /// through L2 W4A4 MoE + L3 QSA.
    pub l003_out: Vec<f32>,
}

impl Engine {
    fn generate_streaming_dflash<F>(
        &mut self,
        prompt_ids: &[u32],
        start: usize,
        prefix_usable: bool,
        gen_opts: GenerateOpts,
        mut constraint: Option<&mut (dyn TokenConstraint + '_)>,
        hooks: &mut HookBus,
        mut on_token: F,
    ) -> EngineResult<Generation>
    where
        F: FnMut(u32, f32) -> bool,
    {
        self.begin_slot_sampler(0, gen_opts.sampling.clone(), prompt_ids);
        let is_greedy = gen_opts.sampling.is_none() && crate::sampling::logprob_capture().is_none();
        let mut rng_state = gen_opts.sampling.as_ref().map(|s| s.seed).unwrap_or(0);
        let mut token_ids = Vec::with_capacity(gen_opts.max_tokens);
        let mut logprobs = Vec::with_capacity(gen_opts.max_tokens);
        let mut top5 = Vec::with_capacity(gen_opts.max_tokens);
        let mut stats = DFlash2Stats::default();

        if let Some(m) = self.moe_ws.as_mut() {
            m.last_vram_experts = 0;
            m.last_stream_experts = 0;
        }
        let t0 = Instant::now();
        let chunks: Vec<&[u32]> = prefill_spans(prompt_ids, start, self.prefill_chunk);
        let prefill_fast_greedy =
            is_greedy && !constraint.as_deref().is_some_and(|c| c.is_active());
        let Some((last_out, _)) = self.prefill_chunks_chained(
            &chunks,
            start,
            prefix_usable,
            prefill_fast_greedy,
            hooks,
            false,
            true,
        )?
        else {
            return Ok(Generation {
                token_ids: Vec::new(),
                logprobs: Vec::new(),
                top5: Vec::new(),
                routed_experts: Vec::new(),
                prefill_ms: t0.elapsed().as_secs_f64() * 1000.0,
                decode_ms: 0.0,
                dflash_stats: Some(stats),
            });
        };
        let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if prefix_trace() {
            let (ve, se, h2d_ms) = self
                .moe_ws
                .as_mut()
                .map(|m| {
                    let w = m.prof_h2d_wait_ms;
                    m.prof_h2d_wait_ms = 0.0;
                    m.prof_tokens = 0;
                    (m.last_vram_experts, m.last_stream_experts, w)
                })
                .unwrap_or((0, 0, 0.0));
            let mb = se as f64 * (1728.0 * 1024.0) / (1024.0 * 1024.0);
            let ntok = prompt_ids.len() - start;
            let h2d_per_2k = if ntok > 0 {
                h2d_ms / (ntok as f64 / 2048.0)
            } else {
                0.0
            };
            eprintln!(
                "prefix-trace: prefill new_tok={} prefill_ms={:.2} vram_exp={} stream_exp={} stream_mib={:.1} moe_h2d_wait_ms={:.2} ({:.2}ms/2K)",
                ntok, prefill_ms, ve, se, mb, h2d_ms, h2d_per_2k
            );
        }

        let (first_id, first_lp, first_top5) = match last_out {
            ForwardOut::GreedyTop5(id, lp, t5) => {
                crate::sampling::record_token_logprobs_top5(&t5, id, lp);
                (id, lp, t5)
            }
            ForwardOut::Logits(mut logits) => {
                if let Some(c) = constraint.as_deref_mut()
                    && c.is_active()
                {
                    c.mask_logits(&mut logits);
                }
                let (gid, glp, gt5) = sample_greedy_top5(&logits);
                if gen_opts.sampling.is_some() || crate::sampling::logprob_capture().is_some() {
                    let sc = self.slot_sampler(0);
                    let (sid, slp) = sc.pick(&logits, &[], &mut rng_state);
                    (sid, slp, gt5)
                } else {
                    (gid, glp, gt5)
                }
            }
            _ => unreachable!(),
        };
        self.slot_sampler_push(0, first_id);
        if let Some(c) = constraint.as_deref_mut() {
            c.accept_token(first_id);
        }

        token_ids.push(first_id);
        logprobs.push(first_lp);
        top5.push(first_top5);
        if !on_token(first_id, first_lp)
            || (gen_opts.stop_on_eos && first_id == self.reg.dims.eos_token_id)
            || token_ids.len() >= gen_opts.max_tokens
            || self.slots[0].pos_cursor >= self.opts.max_seq_len
        {
            return Ok(Generation {
                token_ids,
                logprobs,
                top5,
                routed_experts: Vec::new(),
                prefill_ms,
                decode_ms: 0.0,
                dflash_stats: Some(stats),
            });
        }

        let t_dec = Instant::now();
        let mut df_st = self.dflash_prime_from_last_capture(0)?;
        let mut last_emitted = first_id;

        while token_ids.len() < gen_opts.max_tokens
            && self.slots[0].pos_cursor < self.opts.max_seq_len
        {
            if let Some(ref cf) = self.cancel_flag
                && cf.load(std::sync::atomic::Ordering::Relaxed)
            {
                break;
            }
            let remaining = gen_opts.max_tokens - token_ids.len();
            let step_emitted = self.dflash_solo_decode_step_ex(
                &mut df_st,
                last_emitted,
                remaining,
                gen_opts.sampling.clone(),
                &mut rng_state,
                &mut stats,
                constraint
                    .as_mut()
                    .map(|c| &mut **c as &mut dyn TokenConstraint),
            )?;

            let mut stopped = false;
            for (eid, elp, et5) in step_emitted {
                if token_ids.len() >= gen_opts.max_tokens {
                    stopped = true;
                    break;
                }
                self.slot_sampler_push(0, eid);
                token_ids.push(eid);
                logprobs.push(elp);
                top5.push(et5);
                last_emitted = eid;
                if !on_token(eid, elp) {
                    stopped = true;
                    break;
                }
                if gen_opts.stop_on_eos && eid == self.reg.dims.eos_token_id {
                    stopped = true;
                    break;
                }
            }
            if stopped {
                break;
            }
        }

        let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
        Ok(Generation {
            token_ids,
            logprobs,
            top5,
            routed_experts: Vec::new(),
            prefill_ms,
            decode_ms,
            dflash_stats: Some(stats),
        })
    }

    pub fn dflash_prime_from_last_capture(
        &mut self,
        slot_id: usize,
    ) -> EngineResult<SoloDFlashState> {
        if self.dflash_last_captured_slot != Some(slot_id)
            || self.dflash_last_captured_end_pos != self.slots[slot_id].pos_cursor
        {
            return Err(EngineError::Invalid(
                "dflash tap capture does not match slot".into(),
            ));
        }
        let cap_len = self.dflash_last_captured_len;
        let end_pos = self.dflash_last_captured_end_pos;
        if cap_len > 0 {
            let chain = self.chain_ws.as_ref().unwrap();
            let df = self.dflash.as_mut().unwrap();
            df.ingest_taps_from_buf(cap_len, end_pos, &chain.stream)?;
        }
        Ok(SoloDFlashState::new(
            slot_id,
            end_pos,
            end_pos.saturating_sub(cap_len),
        ))
    }

    pub fn dflash_solo_decode_step(
        &mut self,
        state: &mut SoloDFlashState,
        last_emitted: u32,
        max_emit: usize,
        sampling: Option<SamplingOpts>,
        rng_state: &mut u64,
    ) -> EngineResult<Vec<(u32, f32)>> {
        self.dflash_solo_decode_step_constrained(
            state,
            last_emitted,
            max_emit,
            sampling,
            rng_state,
            None,
        )
    }

    pub fn dflash_solo_decode_step_constrained(
        &mut self,
        state: &mut SoloDFlashState,
        last_emitted: u32,
        max_emit: usize,
        sampling: Option<SamplingOpts>,
        rng_state: &mut u64,
        constraint: Option<&mut (dyn TokenConstraint + '_)>,
    ) -> EngineResult<Vec<(u32, f32)>> {
        let mut dummy_stats = DFlash2Stats::default();
        let rows = self.dflash_solo_decode_step_ex(
            state,
            last_emitted,
            max_emit,
            sampling,
            rng_state,
            &mut dummy_stats,
            constraint,
        )?;
        Ok(rows.into_iter().map(|(id, lp, _)| (id, lp)).collect())
    }

    fn dflash_solo_decode_step_ex(
        &mut self,
        state: &mut SoloDFlashState,
        last_emitted: u32,
        max_emit: usize,
        sampling: Option<SamplingOpts>,
        rng_state: &mut u64,
        stats: &mut DFlash2Stats,
        mut constraint: Option<&mut (dyn TokenConstraint + '_)>,
    ) -> EngineResult<Vec<(u32, f32, Vec<(u32, f32)>)>> {
        let slot_id = state.slot_id;
        let sc = {
            let mut sc = self.slot_sampler(slot_id);
            if sc.sampling.is_none() {
                sc.sampling = sampling.clone();
            }
            sc
        };
        let want_logits = sampling.is_some() || crate::sampling::logprob_capture().is_some();
        let is_greedy = !want_logits;
        let use_fast_greedy = is_greedy && !constraint.as_deref().is_some_and(|c| c.is_active());
        let stochastic = sampling
            .as_ref()
            .is_some_and(|s| s.is_stochastic() || !s.has_controls());
        let block_cfg = self.dflash.as_ref().unwrap().block_size;
        if state.cur_block == 0 {
            state.cur_block = block_cfg;
        }
        let seq_room = self
            .opts
            .max_seq_len
            .saturating_sub(self.slots[slot_id].pos_cursor);
        let q_len = state.cur_block.min(max_emit).min(seq_room);

        if q_len <= 1 || state.cooldown_remaining > 0 {
            let t1_start = Instant::now();
            let outs = self.decode_batch_step(&[(slot_id, last_emitted)], use_fast_greedy)?;
            let t1_ms = t1_start.elapsed().as_secs_f64() * 1000.0;
            self.dflash_t1_samples += 1;
            if self.dflash_t1_samples >= 3 {
                if self.dflash_t1_ms_ema == 0.0 {
                    self.dflash_t1_ms_ema = t1_ms;
                } else {
                    self.dflash_t1_ms_ema = 0.8 * self.dflash_t1_ms_ema + 0.2 * t1_ms;
                }
            }
            let (tid, lp) = Self::sample_step_out_with_constrained(
                outs.into_iter().next().unwrap(),
                sampling,
                Some(&sc),
                rng_state,
                constraint
                    .as_mut()
                    .map(|c| &mut **c as &mut dyn TokenConstraint),
            );
            let end_pos = self.slots[slot_id].pos_cursor;
            state.pending_ctx_len = 0;
            state.kv_pos = end_pos;
            stats.t1_fallback_steps += 1;
            stats.total_tokens_emitted += 1;

            if state.cooldown_remaining > 0 {
                state.cooldown_remaining -= 1;
                // Warm the drafter KV ring with the last few T=1 taps right before re-probing.
                if state.cooldown_remaining < DFLASH2_COOLDOWN_WARM_TAPS
                    && let (Some(chain), Some(df)) = (self.chain_ws.as_ref(), self.dflash.as_mut())
                {
                    df.ingest_taps_from_buf(1, end_pos, &chain.stream)?;
                    if state.ctx_ingested_during_cooldown == 0 {
                        state.kv_valid_start = end_pos.saturating_sub(1);
                    }
                    state.ctx_ingested_during_cooldown += 1;
                }
                if state.cooldown_remaining == 0 {
                    state.active_steps = 0;
                    state.ema_spec_ms_per_tok = 0.0;
                    state.ema_al = 0.0;
                    state.ctx_ingested_during_cooldown = 0;
                    state.is_probe = true;
                }
            }
            return Ok(vec![(tid, lp, vec![(tid, lp)])]);
        }

        let step_t0 = Instant::now();
        let anchor_emb = self.embed(&[last_emitted])?;
        let vocab_size = self.reg.dims.vocab_size;

        let td = Instant::now();
        let start_pos = self.slots[slot_id].pos_cursor;
        let draft_vocab = {
            let df = self.dflash.as_ref().unwrap();
            if state.draft_vocab_limit == 0 {
                state.draft_vocab_limit = if df.default_shortlist > 0 {
                    df.default_shortlist.min(vocab_size)
                } else {
                    vocab_size
                };
            }
            if (last_emitted as usize) >= state.draft_vocab_limit
                && (last_emitted as usize) < 248_000
            {
                state.shortlist_oob_streak += 1;
                if state.shortlist_oob_streak >= 2 {
                    state.draft_vocab_limit = vocab_size;
                }
            } else {
                state.shortlist_oob_streak = 0;
            }
            state.draft_vocab_limit
        };
        let draft_out = {
            let lm_head = self
                .vram_mats
                .get(&self.reg.lm_head)
                .ok_or_else(|| EngineError::Invalid("lm_head not in VRAM for DFlash 2".into()))?;
            let chain = self.chain_ws.as_ref().unwrap();
            let df = self.dflash.as_mut().unwrap();
            df.draft_block(
                last_emitted,
                &anchor_emb,
                state.pending_ctx_len,
                q_len,
                start_pos,
                state.kv_valid_start,
                lm_head,
                draft_vocab,
                &chain.stream,
            )?
        };
        let draft_step_ms = td.elapsed().as_secs_f64() * 1000.0;
        stats.draft_ms += draft_step_ms;
        state.kv_pos = start_pos;
        state.pending_ctx_len = 0;

        let is_vram_tiered = self.tier_plan.n_vram_experts < self.tier_plan.total_experts();
        let verify_t = {
            let df = self.dflash.as_mut().unwrap();
            df.record_draft_ms(draft_step_ms);
            if q_len > block_cfg {
                let costs = df.estimate_verify_costs(self.dflash_t1_ms_ema, is_vram_tiered);
                choose_verify_window(&draft_out.conf, q_len, df.draft_ms_ema, &costs)
                    .max(block_cfg.min(q_len))
            } else {
                q_len
            }
        };
        let k = verify_t - 1;
        let (stochastic_ids, stochastic_qs) = if let Some(samp) = sampling.as_ref()
            && stochastic
        {
            if k > 0 {
                let (ids, qs) = sample_draft_candidates(
                    &draft_out.cand_ids[..k * draft_out.top_k],
                    &draft_out.cand_scores[..k * draft_out.top_k],
                    draft_out.top_k,
                    samp.temperature,
                    rng_state,
                );
                (Some(ids), Some(qs))
            } else {
                (None, None)
            }
        } else {
            (None, None)
        };
        let drafts: &[u32] = match stochastic_ids.as_deref() {
            Some(ids) => ids,
            None => &draft_out.greedy_ids[..k],
        };

        let mut accepted = 0usize;
        let mut emitted: Vec<(u32, f32, Vec<(u32, f32)>)> = Vec::with_capacity(verify_t);

        if verify_t == 1 {
            // Confidence too low to justify multi-token verify: run fast T=1 decode (skips GDN/PLE snapshots).
            let tv = Instant::now();
            let outs = self.decode_batch_step(&[(slot_id, last_emitted)], use_fast_greedy)?;
            let v_ms = tv.elapsed().as_secs_f64() * 1000.0;
            stats.verify_ms += v_ms;
            if let Some(df) = self.dflash.as_mut() {
                df.record_verify_ms(1, v_ms);
            }
            let (tid, lp) = Self::sample_step_out_with_constrained(
                outs.into_iter().next().unwrap(),
                sampling,
                Some(&sc),
                rng_state,
                constraint
                    .as_mut()
                    .map(|c| &mut **c as &mut dyn TokenConstraint),
            );
            emitted.push((tid, lp, vec![(tid, lp)]));
            state.pending_ctx_len = 1;
        } else {
            let mut verify_toks = Vec::with_capacity(verify_t);
            verify_toks.push(last_emitted);
            verify_toks.extend_from_slice(drafts);

            let mut ngram_snaps: Vec<Vec<u32>> = Vec::with_capacity(verify_t);
            {
                let mut ctx = self.slots[slot_id].ple_state.ngram_context.clone();
                for &vt in &verify_toks {
                    if !ctx.is_empty() {
                        ctx.rotate_left(1);
                        *ctx.last_mut().unwrap() = vt;
                    }
                    ngram_snaps.push(ctx.clone());
                }
            }

            let verify_start_pos = self.slots[slot_id].pos_cursor;
            let mut hooks = HookBus::disabled();
            let tv = Instant::now();
            let (vout, _) = self.forward_chunk_chained_ex(
                slot_id,
                &verify_toks,
                &mut hooks,
                false,
                ChainOutMode::DFlashVerify {
                    fast_greedy: use_fast_greedy,
                },
            )?;
            let v_ms = tv.elapsed().as_secs_f64() * 1000.0;
            stats.verify_ms += v_ms;
            if let Some(df) = self.dflash.as_mut() {
                df.record_verify_ms(verify_t, v_ms);
            }

            match vout {
                ForwardOut::VerifyGreedy(rows) => {
                    let mut stopped_on_activation = false;
                    for j in 0..k {
                        let (tid, tlp, ref t5) = rows[j];
                        crate::sampling::record_token_logprobs_top5(t5, tid, tlp);
                        emitted.push((tid, tlp, t5.clone()));
                        let just_activated = if let Some(c) = constraint.as_deref_mut() {
                            let was = c.is_active();
                            c.accept_token(tid);
                            !was && c.is_active()
                        } else {
                            false
                        };
                        if just_activated {
                            // Constraint activated mid-window (e.g. '</think>'): stop here
                            // without incrementing accepted so emitted.len() == accepted + 1
                            // and the next step masks the first constrained token with full logits.
                            stopped_on_activation = true;
                            break;
                        }
                        if tid == drafts[j] {
                            accepted += 1;
                        } else {
                            break;
                        }
                    }
                    if !stopped_on_activation && accepted == k {
                        let (bid, blp, ref bt5) = rows[k];
                        crate::sampling::record_token_logprobs_top5(bt5, bid, blp);
                        emitted.push((bid, blp, bt5.clone()));
                        if let Some(c) = constraint.as_deref_mut() {
                            c.accept_token(bid);
                        }
                    }
                }
                ForwardOut::VerifyLogits(mut rows) if !stochastic => {
                    // Greedy verification that needs full logits: active sampler controls,
                    // logprobs requested, or an active token constraint.
                    for j in 0..=k {
                        if let Some(c) = constraint.as_deref_mut()
                            && c.is_active()
                        {
                            c.mask_logits(&mut rows[j]);
                        }
                        let (gid, glp, gt5) = sample_greedy_top5(&rows[j]);
                        let (tid, tlp) = if sc.has_controls() {
                            let r = sc.verify_greedy(&rows[j], &drafts[..j]);
                            crate::sampling::record_token_logprobs(&rows[j], r.0);
                            r
                        } else {
                            crate::sampling::record_token_logprobs(&rows[j], gid);
                            (gid, glp)
                        };
                        emitted.push((tid, tlp, gt5));
                        if let Some(c) = constraint.as_deref_mut() {
                            c.accept_token(tid);
                        }
                        if j == k {
                            break;
                        }
                        if tid == drafts[j] {
                            accepted += 1;
                        } else {
                            break;
                        }
                    }
                }
                ForwardOut::VerifyLogits(mut rows) => {
                    let samp = sampling.clone().unwrap();
                    let controlled = samp.has_controls();
                    for j in 0..k {
                        if let Some(c) = constraint.as_deref_mut()
                            && c.is_active()
                        {
                            c.mask_logits(&mut rows[j]);
                        }
                        let p = if controlled {
                            sc.verify_probs(&rows[j], &drafts[..j]).unwrap_or_else(|| {
                                logits_to_top_p_probs(&rows[j], samp.temperature, samp.top_p)
                            })
                        } else {
                            logits_to_top_p_probs(&rows[j], samp.temperature, samp.top_p)
                        };
                        let (_, _, gt5) = sample_greedy_top5(&rows[j]);
                        let q_sparse = stochastic_qs
                            .as_ref()
                            .and_then(|qs| qs.get(j))
                            .map(|v| v.as_slice())
                            .unwrap_or(&[]);
                        let (acc, tok, lp) =
                            speculative_accept_stochastic(&p, drafts[j], q_sparse, rng_state);
                        crate::sampling::record_token_logprobs(&rows[j], tok);
                        emitted.push((tok, lp, gt5));
                        if let Some(c) = constraint.as_deref_mut() {
                            c.accept_token(tok);
                        }
                        if acc {
                            accepted += 1;
                        } else {
                            break;
                        }
                    }
                    if accepted == k {
                        if let Some(c) = constraint.as_deref_mut()
                            && c.is_active()
                        {
                            c.mask_logits(&mut rows[k]);
                        }
                        let p = if controlled {
                            sc.verify_probs(&rows[k], &drafts[..k]).unwrap_or_else(|| {
                                logits_to_top_p_probs(&rows[k], samp.temperature, samp.top_p)
                            })
                        } else {
                            logits_to_top_p_probs(&rows[k], samp.temperature, samp.top_p)
                        };
                        let (_, _, gt5) = sample_greedy_top5(&rows[k]);
                        let (btok, blp) = sample_from_probs(&p, rng_state);
                        crate::sampling::record_token_logprobs(&rows[k], btok);
                        emitted.push((btok, blp, gt5));
                        if let Some(c) = constraint.as_deref_mut() {
                            c.accept_token(btok);
                        }
                    }
                }
                _ => unreachable!(),
            }

            let tr = Instant::now();
            self.commit_verify_dflash(
                slot_id,
                verify_start_pos,
                accepted,
                verify_t,
                &ngram_snaps[accepted],
            )?;
            stats.rollback_ms += tr.elapsed().as_secs_f64() * 1000.0;

            let n_kept = accepted + 1;
            if let Some(df) = self.dflash.as_ref()
                && df.early_tap_in_flight
                && df.early_tap_end_pos == verify_start_pos + verify_t
            {
                state.pending_ctx_len = 0;
                state.kv_valid_start = state.kv_valid_start.max(
                    df.early_tap_end_pos
                        .saturating_sub(df.weights.params.sliding_window),
                );
            } else {
                state.pending_ctx_len = n_kept;
            }
        }

        // Dynamic draft block length (block_cfg -> 6 -> 8): widen on consecutive full-acceptance
        // streaks (structured code/JSON) and shrink back when confidence or acceptance drops.
        if block_cfg < DFLASH2_MAX_BLOCK && q_len == state.cur_block {
            if verify_t == q_len && accepted == k {
                state.wide_streak += 1;
                if state.wide_streak >= 2 && state.cur_block < DFLASH2_MAX_BLOCK {
                    state.cur_block = (state.cur_block + 2).min(DFLASH2_MAX_BLOCK);
                    state.wide_streak = 0;
                }
            } else if verify_t < q_len || accepted + 2 < k {
                state.wide_streak = 0;
                if state.cur_block > block_cfg {
                    state.cur_block = state.cur_block.saturating_sub(2).max(block_cfg);
                }
            } else {
                state.wide_streak = 0;
            }
        }

        let step_ms = step_t0.elapsed().as_secs_f64() * 1000.0;
        let n_emit = emitted.len().max(1);
        let ms_per_tok = step_ms / (n_emit as f64);
        let is_graph_warmup = self
            .dflash
            .as_ref()
            .is_some_and(|df| df.verify_ms_samples[verify_t] <= 1);

        if state.draft_vocab_limit < vocab_size {
            for &(tid, _, _) in &emitted {
                if (tid as usize) >= state.draft_vocab_limit && (tid as usize) < 248_000 {
                    state.shortlist_oob_streak += 1;
                    if state.shortlist_oob_streak >= 2 {
                        state.draft_vocab_limit = vocab_size;
                        break;
                    }
                } else {
                    state.shortlist_oob_streak = 0;
                }
            }
        }

        stats.draft_steps += 1;
        stats.draft_tokens_proposed += k;
        stats.draft_tokens_accepted += accepted;
        stats.total_tokens_emitted += emitted.len();

        if !is_graph_warmup {
            state.active_steps += 1;
            if state.active_steps == 1 {
                state.ema_spec_ms_per_tok = ms_per_tok;
                state.ema_al = n_emit as f64;
            } else {
                state.ema_spec_ms_per_tok = 0.65 * state.ema_spec_ms_per_tok + 0.35 * ms_per_tok;
                state.ema_al = 0.65 * state.ema_al + 0.35 * (n_emit as f64);
            }
        }

        // Adaptive gating: if drafting is slower than fast T=1 decode, pause and re-probe later.
        let should_pause = if self.dflash_t1_ms_ema > 0.0 {
            if state.is_probe && state.active_steps == 1 {
                // Fast 1-step abort on post-cooldown probes that clearly lose to T=1.
                ms_per_tok > self.dflash_t1_ms_ema * 1.12
            } else if state.active_steps == 1 {
                // Immediate abort on a catastrophic first step (e.g. 0 accepted tokens at >1.75x T=1).
                ms_per_tok > self.dflash_t1_ms_ema * 1.75
            } else if state.active_steps == 2 {
                // Early abort at step 2 only when clearly slower than T=1.
                state.ema_spec_ms_per_tok > self.dflash_t1_ms_ema * 1.18
            } else if state.active_steps >= 3 {
                // Steady-state check with small hysteresis margin so profitable workloads stay on.
                state.ema_spec_ms_per_tok > self.dflash_t1_ms_ema * 1.06
            } else {
                false
            }
        } else {
            // Before any T=1 baseline has been timed on this engine: pause only if AL is clearly low
            // (and never pause on a step that achieved full acceptance on a confidence-truncated window).
            // Before any T=1 baseline has been timed on this engine: pause only if AL is clearly low.
            (state.active_steps == 2 && state.ema_al < 2.35)
                || (state.active_steps >= 3 && state.ema_al < DFLASH2_INITIAL_MIN_AL)
        };

        // While a grammar constraint is active, never pause speculation: isolated
        // zero-accept steps at grammar boundaries (e.g. inside numbers) made the
        // gating park DFlash in long T=1 cooldowns (doubling up to 128 steps) even
        // though acceptance stayed high (~0.85-0.9) and speculation was ~1.5x faster
        // than T=1, which halved constrained decode speed on some requests.
        let should_pause = should_pause && !constraint.as_deref().is_some_and(|c| c.is_active());
        if should_pause {
            if self.dflash_t1_ms_ema == 0.0 {
                // First calibration cooldown: 16 T=1 steps measures steady-state T=1 speed.
                state.cooldown_remaining = 16;
                state.next_cooldown = DFLASH2_COOLDOWN_INIT;
            } else {
                state.cooldown_remaining = state.next_cooldown;
                state.next_cooldown = (state.next_cooldown * 2).min(DFLASH2_COOLDOWN_MAX);
            }
            state.ctx_ingested_during_cooldown = 0;
            state.pending_ctx_len = 0;
            state.is_probe = false;
            stats.adaptive_pauses += 1;
        } else if state.active_steps >= 4 {
            state.is_probe = false;
            state.next_cooldown = DFLASH2_COOLDOWN_INIT;
        }

        Ok(emitted)
    }

    pub fn probe_isolated_layers(
        &mut self,
        prompt_ids: &[u32],
        golden_l000_out: &[f32],
        golden_router_l000: &[f32],
        golden_l002_out: &[f32],
        golden_router_l002: &[f32],
    ) -> EngineResult<IsolatedGoldenProbes> {
        let t = prompt_ids.len();
        let h = self.reg.dims.hidden_size;
        let hc = self.reg.dims.hc_count;
        let hdim = hc * h;
        let eps = self.reg.dims.rms_norm_eps;
        let inter = self.reg.dims.moe_intermediate_size;
        let sh_inter = self.reg.dims.shared_expert_intermediate_size;
        let num_experts = self.reg.dims.num_experts;
        let top_k = self.reg.dims.num_experts_per_tok;

        // Helper: run MLP block (HC mix + W4A4 routed experts using forced router logits + shared expert + HC combine).
        let run_mlp_from_golden = |engine: &mut Self,
                                   li: usize,
                                   hidden_in: &[f32],
                                   forced_rlogits: &[f32]|
         -> EngineResult<(Vec<f32>, Vec<f32>)> {
            let layer = engine.reg.layers[li].clone();
            let (mlp_in, mlp_normed) = engine.hc_mix(
                hidden_in,
                &layer.mlp_hc.hc_norm,
                &layer.mlp_hc.input_mix_weight_down,
                &layer.mlp_hc.input_mix_weight_up,
                t,
            )?;
            let rlogits =
                engine.linear(&layer.moe_dense.router_gate, &mlp_in, t, num_experts, h)?;

            let mut routed_ids_flat = Vec::with_capacity(t * top_k);
            let mut routed_weights_flat = Vec::with_capacity(t * top_k);
            for tok in 0..t {
                let row_logits = &forced_rlogits[tok * num_experts..(tok + 1) * num_experts];
                let (eids, eweights) = topk_softmax(row_logits, top_k, true);
                routed_ids_flat.extend_from_slice(&eids);
                routed_weights_flat.extend_from_slice(&eweights);
            }

            let mut mlp_out =
                if let Some(ws) = engine.moe_ws.as_mut() {
                    ws.forward_layer_tiered(
                        &engine.weights,
                        engine.expert_pool.as_ref(),
                        li,
                        &mlp_in,
                        &routed_ids_flat,
                        &routed_weights_flat,
                        t,
                    )?
                } else {
                    let mut out = vec![0.0f32; t * h];
                    for tok in 0..t {
                        let x_tok = &mlp_in[tok * h..(tok + 1) * h];
                        let out_tok = &mut out[tok * h..(tok + 1) * h];
                        for slot in 0..top_k {
                            let eid = routed_ids_flat[tok * top_k + slot];
                            let ew = routed_weights_flat[tok * top_k + slot];
                            let erec = engine.weights.expert_record(li, eid as usize).ok_or_else(
                                || EngineError::Invalid(format!("missing expert ({li}, {eid})")),
                            )?;
                            let (gc, gs) = engine.weights.expert_slices(&erec.gate)?;
                            let (uc, us) = engine.weights.expert_slices(&erec.up)?;
                            let (dc, ds) = engine.weights.expert_slices(&erec.down)?;
                            let e_out = eval_w4a4_expert(
                                x_tok,
                                &ExpertProjView {
                                    codes: gc,
                                    scales_tiled: gs,
                                    scale2: erec.gate.scale2,
                                    input_scale: erec.gate.input_scale,
                                },
                                &ExpertProjView {
                                    codes: uc,
                                    scales_tiled: us,
                                    scale2: erec.up.scale2,
                                    input_scale: erec.up.input_scale,
                                },
                                &ExpertProjView {
                                    codes: dc,
                                    scales_tiled: ds,
                                    scale2: erec.down.scale2,
                                    input_scale: erec.down.input_scale,
                                },
                                h,
                                inter,
                            )?;
                            for i in 0..h {
                                out_tok[i] += ew * e_out[i];
                            }
                        }
                    }
                    out
                };

            let sg = engine.linear(&layer.moe_dense.shared_gate_proj, &mlp_in, t, sh_inter, h)?;
            let su = engine.linear(&layer.moe_dense.shared_up_proj, &mlp_in, t, sh_inter, h)?;
            let smid = silu_and_mul_cpu(&sg, &su);
            let sd = engine.linear(&layer.moe_dense.shared_down_proj, &smid, t, h, sh_inter)?;
            let sgate = engine.linear(&layer.moe_dense.shared_expert_gate, &mlp_in, t, 1, h)?;
            for tok in 0..t {
                let g_val = sigmoid(sgate[tok]);
                for i in 0..h {
                    mlp_out[tok * h + i] += g_val * sd[tok * h + i];
                }
            }

            let hidden_out = engine.hc_combine(
                hidden_in,
                &mlp_normed,
                &mlp_out,
                layer.mlp_hc.block_inject_weight.as_ref().unwrap(),
                t,
            )?;
            Ok((rlogits, hidden_out))
        };

        // G1b + G1d: L0 hc_mix + router + W4A4 MoE -> L1 PLE
        let (router_l000, h_after_l0) =
            run_mlp_from_golden(self, 0, golden_l000_out, golden_router_l000)?;
        let ple = self.reg.layers[1]
            .ple
            .as_ref()
            .ok_or_else(|| EngineError::Invalid("missing PLE at layer 1".into()))?;
        let mut ple_state = PleState::new(
            hdim,
            self.reg.dims.ple_conv_kernel_size,
            self.reg.dims.ngram_size,
            self.reg.dims.eos_token_id,
        );
        let ngram_info = self
            .weights
            .ngram_info()
            .ok_or_else(|| EngineError::Invalid("missing ngram header info".into()))?
            .clone();
        let ids = compute_ngram_ids(
            prompt_ids,
            &ple_state.ngram_context,
            self.reg.dims.eos_token_id,
            self.reg.dims.heads_per_ngram,
            &ngram_info.layer_multipliers,
            &ngram_info.heads_vocab_sizes,
            &ngram_info.heads_offsets,
        );
        let num_heads = (self.reg.dims.ngram_size - 1) * self.reg.dims.heads_per_ngram;
        let shard_rows = ngram_info.shard_shape[0];
        let head_dim = ngram_info.shard_shape[1];
        let ple_emb = self.ngram_store.lookup(
            &ids,
            num_heads,
            shard_rows,
            head_dim,
            ngram_info.embedding_weight_scale,
            &self.weights,
            &ple.ngram_shards,
        )?;
        let key = self.linear(&ple.key_proj, &ple_emb, t, hdim, h)?;
        let val = self.linear(&ple.value_proj, &ple_emb, t, h, h)?;
        let (gated, conv_in) = ple_gate_cpu(
            &key,
            &val,
            &h_after_l0,
            self.f32_w(&ple.norm_key),
            self.f32_w(&ple.norm_query),
            self.f32_w(&ple.norm_conv),
            t,
            hc,
            h,
            eps,
        );
        let conv_w = self.f32_w(&ple.conv1d_weight).to_vec();
        let ple_ple =
            ple_dilated_conv_seq(&mut ple_state, &conv_in, &conv_w, &gated, &h_after_l0, t);

        // G1e: L2 W4A4 MoE -> L3 QSA
        let (_router_l002, h_after_l2) =
            run_mlp_from_golden(self, 2, golden_l002_out, golden_router_l002)?;
        let l3 = self.reg.layers[3].clone();
        let (attn_in, attn_normed) = self.hc_mix(
            &h_after_l2,
            &l3.attn_hc.hc_norm,
            &l3.attn_hc.input_mix_weight_down,
            &l3.attn_hc.input_mix_weight_up,
            t,
        )?;
        let q = l3
            .qsa
            .as_ref()
            .ok_or_else(|| EngineError::Invalid("missing QSA at layer 3".into()))?;
        let qsa_cfg = QsaConfig::qwen4_default();
        let mut kv = KvCache::new(
            self.opts.kv_mode,
            qsa_cfg.num_kv_heads,
            qsa_cfg.head_dim,
            self.opts.max_seq_len,
            qsa_cfg.indexer_compress_ratio,
            qsa_cfg.indexer_head_dim,
        );
        let positions_3d: Vec<[u32; 3]> = (0..t).map(|p| [p as u32, p as u32, p as u32]).collect();
        let q_gate = self.linear(&q.q_proj, &attn_in, t, 8192, h)?;
        let k = self.linear(&q.k_proj, &attn_in, t, 512, h)?;
        let v = self.linear(&q.v_proj, &attn_in, t, 512, h)?;
        let q_norm_w = self.f32_weights.get(&q.q_norm).unwrap().to_vec();
        let k_norm_w = self.f32_weights.get(&q.k_norm).unwrap().to_vec();
        let core = qsa_core_forward(
            &qsa_cfg,
            &mut kv,
            &q_gate,
            &k,
            &v,
            &q_norm_w,
            &k_norm_w,
            &positions_3d,
            t,
        );
        let attn_out = self.linear(&q.o_proj, &core, t, h, 4096)?;
        let l003_out = self.hc_combine(
            &h_after_l2,
            &attn_normed,
            &attn_out,
            l3.attn_hc.block_inject_weight.as_ref().unwrap(),
            t,
        )?;

        Ok(IsolatedGoldenProbes {
            router_l000,
            ple_ple,
            l003_out,
        })
    }
}

pub fn sample_greedy_top5(logits: &[f32]) -> (u32, f32, Vec<(u32, f32)>) {
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum_exp = 0.0f64;
    for &l in logits {
        if l != f32::NEG_INFINITY {
            sum_exp += ((l - max_l) as f64).exp();
        }
    }
    let lse = (max_l as f64) + sum_exp.ln();

    // Maintain top-5 (id, logit) in descending order.
    let mut best: Vec<(u32, f32)> = Vec::with_capacity(6);
    for (id, &l) in logits.iter().enumerate() {
        if best.len() < 5 || l > best[4].1 {
            best.push((id as u32, l));
            best.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            if best.len() > 5 {
                best.truncate(5);
            }
        }
    }
    let top5: Vec<(u32, f32)> = best
        .into_iter()
        .map(|(id, l)| (id, ((l as f64) - lse) as f32))
        .collect();
    let (best_id, best_lp) = top5[0];
    (best_id, best_lp, top5)
}

/// Deterministic fixed-seed top-p (nucleus) + temperature sampler (PLAN.md §6 sampled run).
pub fn sample_top_p(
    logits: &[f32],
    temperature: f32,
    top_p: f32,
    rng_state: &mut u64,
) -> (u32, f32) {
    let temp = temperature.max(1e-5);
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut pairs: Vec<(u32, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (i as u32, ((v - max_l) / temp).exp()))
        .collect();
    let sum: f32 = pairs.iter().map(|(_, p)| *p).sum();
    let inv = if sum > 0.0 { 1.0 / sum } else { 1.0 };
    for (_, p) in &mut pairs {
        *p *= inv;
    }
    pairs.sort_by(|a, b| b.1.total_cmp(&a.1));

    let mut cdf = 0.0f32;
    let mut cutoff = pairs.len().min(1);
    for (idx, (_, p)) in pairs.iter().enumerate() {
        cdf += *p;
        cutoff = idx + 1;
        if cdf >= top_p {
            break;
        }
    }
    let slice = &pairs[..cutoff];
    let norm: f32 = slice.iter().map(|(_, p)| *p).sum();

    // xorshift64*
    let mut x = *rng_state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *rng_state = x;
    let u = ((x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32) / ((1u32 << 24) as f32);
    let target = u * norm;

    let mut acc = 0.0f32;
    for &(id, p) in slice {
        acc += p;
        if acc >= target {
            return (id, (p.max(1e-30)).ln());
        }
    }
    let (id, p) = slice[slice.len() - 1];
    (id, (p.max(1e-30)).ln())
}

#[cfg(test)]
mod sampling_tests {
    use super::sample_top_p;

    #[test]
    fn host_sample_top_p_is_deterministic_for_fixed_seed() {
        let logits = vec![0.1f32, 2.5, 2.4, -1.0, 1.8, 0.0];
        let mut s1 = 42u64;
        let mut s2 = 42u64;
        let seq1: Vec<u32> = (0..8)
            .map(|_| sample_top_p(&logits, 0.7, 0.9, &mut s1).0)
            .collect();
        let seq2: Vec<u32> = (0..8)
            .map(|_| sample_top_p(&logits, 0.7, 0.9, &mut s2).0)
            .collect();
        assert_eq!(seq1, seq2);
    }
}

/// Resolve the initial expert hotness profile for tier planning.
///
/// Precedence:
/// 1. Explicit `--expert-profile` / `PHONON_EXPERT_PROFILE`.
/// 2. Embedded Format v3 `expert_profile` header (unless `--calibrate` or `PHONON_NO_PACK_PROFILE`).
/// 3. Sidecar `<pack>.profile.json` (unless `--calibrate` or `PHONON_NO_SIDECAR_PROFILE`).
/// 4. None.
pub fn resolve_initial_profile(
    pack_path: &Path,
    embedded: Option<&phonon_core::ExpertProfileHeader>,
    tier: &TierOpts,
    no_pack_profile: bool,
    no_sidecar_profile: bool,
) -> EngineResult<Option<ExpertProfile>> {
    if let Some(ref p) = tier.expert_profile {
        return Ok(Some(ExpertProfile::load(p)?));
    }
    if !tier.calibrate && !no_pack_profile {
        if let Some(prof) = embedded {
            match prof.verify() {
                Ok(()) => {
                    let ep = ExpertProfile {
                        layers: prof.layers,
                        experts_per_layer: prof.experts_per_layer,
                        counts: prof.counts.clone(),
                    };
                    eprintln!(
                        "tiering: loaded embedded expert profile ({} hits, {} calibration tokens)",
                        ep.total_count(),
                        prof.calibration.tokens
                    );
                    return Ok(Some(ep));
                }
                Err(e) => {
                    eprintln!("tiering warning: ignoring invalid embedded expert profile: {e}");
                }
            }
        }
    }
    if !tier.calibrate && !no_sidecar_profile {
        let mut sidecar = pack_path.as_os_str().to_os_string();
        sidecar.push(".profile.json");
        let sidecar_path = std::path::PathBuf::from(sidecar);
        if sidecar_path.is_file() {
            match ExpertProfile::load(&sidecar_path) {
                Ok(prof) => {
                    eprintln!(
                        "tiering: loaded sidecar expert profile {} ({} hits)",
                        sidecar_path.display(),
                        prof.total_count()
                    );
                    return Ok(Some(prof));
                }
                Err(e) => {
                    eprintln!(
                        "tiering warning: ignoring invalid sidecar profile {}: {e}",
                        sidecar_path.display()
                    );
                }
            }
        }
    }
    Ok(None)
}
