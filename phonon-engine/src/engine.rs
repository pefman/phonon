//! Full Qwen4-35B-A3B-NVFP4 forward pass and greedy decode loop (v0.2.0).

use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use phonon_codecs::bf16_to_f32;
use phonon_kernels::DeviceBuf;

use crate::expert_pool::ExpertPool;
use crate::dense::{
    bf16_slice_to_f32, hc_combine_cpu, hc_mix_cpu, linear_bf16_cpu, linear_bf16_gpu_dev, sigmoid,
    silu_and_mul_cpu, ChainWorkspace, HcWorkspace, LinearWorkspace,
};
use crate::gdn::{
    gdn_core_seq, GdnConfig, GdnGpuWorkspace, GdnState, GdnStateGpu, GdnWeights, GdnWeightsGpu,
};
use crate::hooks::HookBus;
use crate::kv::{KvCache, KvCacheGpu};
use crate::loader::{EngineWeights, KvMode, PlacementOpts};
use crate::moe::{eval_w4a4_expert, topk_softmax, ExpertProjView};
use crate::moe_gpu::{ExpertSlotLayout, MoeWorkspace};
use crate::ple::{
    compute_ngram_ids, ple_dilated_conv_seq, ple_gate_cpu, NgramStore, PleState, PleStateGpu,
};
use crate::qsa::{qsa_core_forward, QsaConfig, QsaGpuWorkspace, QsaWeightsGpu};
use crate::registry::{LayerKind, Registry};
use crate::tiering::{
    check_pre_dense_vram, kv_vram_budget_bytes, plan_tiers, ExpertProfile, ModelMemDims,
    NgramMode, SystemMemoryProbe, TierOpts, TierPlan, MIB,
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
}

impl Default for EngineOpts {
    fn default() -> Self {
        Self {
            kv_mode: KvMode::Nvfp4,
            max_seq_len: 8192,
            mlock_host: false,
            upload_dense_to_vram: phonon_kernels::has_cuda(),
            tier: TierOpts::from_env().unwrap_or_default(),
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
}

impl ResidencyStats {
    pub fn format_residency(&self) -> String {
        let tot = self.total_experts.max(1) as f64;
        let vp = 100.0 * self.vram_experts as f64 / tot;
        let rp = 100.0 * self.ram_experts as f64 / tot;
        let sp = 100.0 * self.ssd_experts as f64 / tot;
        format!(
            "{vp:.1}% VRAM / {rp:.1}% pinned RAM / {sp:.1}% SSD (ngram={})",
            self.ngram_mode.as_str()
        )
    }
}

/// Optional stochastic sampling options (PLAN.md §6 sampled benchmark run).
#[derive(Debug, Clone, Copy)]
pub struct SamplingOpts {
    pub temperature: f32,
    pub top_p: f32,
    pub seed: u64,
}

/// Generation options.
#[derive(Debug, Clone, Copy)]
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
}

/// Cached dense weight: either resident BF16 in VRAM or raw mmap bytes (fallback).
enum DenseMat {
    Vram(DeviceBuf),
    HostOnly,
}

enum ForwardOut {
    Logits(Vec<f32>),
    GreedyTop5(u32, f32, Vec<(u32, f32)>),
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
    // Per-sequence recurrent / KV states (reset between prompts).
    gdn_states: Vec<Option<GdnState>>,
    kv_caches: Vec<Option<KvCache>>,
    gdn_states_gpu: Vec<Option<GdnStateGpu>>,
    gdn_weights_gpu: Vec<Option<GdnWeightsGpu>>,
    gdn_ws: Option<GdnGpuWorkspace>,
    kv_caches_gpu: Vec<Option<KvCacheGpu>>,
    qsa_weights_gpu: Vec<Option<QsaWeightsGpu>>,
    qsa_ws: Option<QsaGpuWorkspace>,
    ple_state: PleState,
    ple_state_gpu: Option<PleStateGpu>,
    chain_ws: Option<ChainWorkspace>,
    moe_ws: Option<MoeWorkspace>,
    hc_ws: Option<HcWorkspace>,
    linear_ws: Option<std::cell::RefCell<LinearWorkspace>>,
    expert_pool: Option<ExpertPool>,
    ngram_store: NgramStore,
    tier_plan: TierPlan,
    observed_profile: ExpertProfile,
    pos_cursor: usize,
    prefill_chunk: usize,
    /// Optional progress sink: prompt tokens prefilled so far (bumped once per chunk).
    prefill_progress: Option<std::sync::Arc<std::sync::atomic::AtomicUsize>>,
}

impl Engine {
    /// Report prefill progress (tokens done) into the counter after each prefill chunk.
    pub fn set_prefill_progress(&mut self, counter: Option<std::sync::Arc<std::sync::atomic::AtomicUsize>>) {
        self.prefill_progress = counter;
    }

    /// Load pack + optional tokenizer and upload resident dense weights to VRAM.
    pub fn load(
        pack_path: &Path,
        tokenizer_dir: Option<&Path>,
        opts: EngineOpts,
    ) -> EngineResult<Self> {
        let reg = Registry::build();
        let placement = PlacementOpts {
            kv_mode: opts.kv_mode,
            mlock_host: opts.mlock_host,
        };
        let weights = EngineWeights::open(pack_path, &placement)?;
        let tok = match tokenizer_dir {
            Some(dir) => Some(Tok::load(dir)?),
            None => None,
        };

        let qsa_cfg_pre = QsaConfig::qwen4_default();
        let num_qsa_layers = reg.layers.iter().filter(|l| l.kind == LayerKind::Qsa).count();
        let kv_budget = kv_vram_budget_bytes(
            num_qsa_layers,
            qsa_cfg_pre.num_kv_heads,
            qsa_cfg_pre.head_dim,
            opts.max_seq_len,
            opts.kv_mode,
        );

        // Pre-dense VRAM check: ensure dense BF16 (~4.48 GiB) + KV + reserve fit before uploading.
        if opts.upload_dense_to_vram && phonon_kernels::has_cuda() {
            if let Ok((pre_free, _)) = phonon_kernels::mem_get_info() {
                check_pre_dense_vram(pre_free, 4586 * MIB, kv_budget, &opts.tier)?;
            }
        }

        let mut vram_mats = HashMap::new();
        let mut f32_weights = HashMap::new();
        let mut dense_vram_bytes = 0usize;

        // Pre-decode small 1D/HC/conv weights to f32, and upload large 2D BF16 projections to VRAM.
        for name in reg.all_named_tensors() {
            if name == reg.embed_tokens || name.contains(".ngram_embedding.shard_") {
                continue;
            }
            let (rec, bytes) = weights.tensor_bytes(name)?;
            let is_hc_inject = name.ends_with("block_inject_weight.weight");
            let is_hc = name.contains("hyper_connection");
            let use_gpu_hc = (is_hc || is_hc_inject) && opts.upload_dense_to_vram && phonon_kernels::has_cuda();
            let is_small_f32 = (!use_gpu_hc)
                && (rec.shape.len() <= 1 || name.ends_with(".conv1d.weight") || is_hc || is_hc_inject);
            if is_small_f32 {
                f32_weights.insert(name.to_string(), bf16_slice_to_f32(bytes));
            } else if opts.upload_dense_to_vram && phonon_kernels::has_cuda() {
                let buf = phonon_kernels::upload_bytes(bytes)
                    .map_err(|e| EngineError::Cuda(format!("upload {name}: {e}")))?;
                dense_vram_bytes += bytes.len();
                vram_mats.insert(name.to_string(), DenseMat::Vram(buf));
            } else {
                vram_mats.insert(name.to_string(), DenseMat::HostOnly);
            }
        }

        let gdn_cfg = GdnConfig::qwen4_default();
        let qsa_cfg = QsaConfig::qwen4_default();
        let use_gpu_attn = opts.upload_dense_to_vram && phonon_kernels::has_cuda();
        let mut gdn_states = Vec::with_capacity(reg.dims.num_layers);
        let mut kv_caches = Vec::with_capacity(reg.dims.num_layers);
        let mut gdn_states_gpu = Vec::with_capacity(reg.dims.num_layers);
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
                        let st = GdnStateGpu::new(gdn_cfg, &gdn_ws.as_ref().unwrap().stream)?;
                        attn_vram_bytes += (8192 * 3 + 32 * 128 * 128) * 4;
                        let gw_host = GdnWeights {
                            conv1d_weight: f32_weights.get(&g.conv1d_weight).unwrap(),
                            a_log: f32_weights.get(&g.a_log).unwrap(),
                            dt_bias: f32_weights.get(&g.dt_bias).unwrap(),
                            norm_weight: f32_weights.get(&g.norm_weight).unwrap(),
                        };
                        let gw = GdnWeightsGpu::upload(&gw_host)?;
                        gdn_states.push(None);
                        kv_caches.push(None);
                        gdn_states_gpu.push(Some(st));
                        gdn_weights_gpu.push(Some(gw));
                        qsa_weights_gpu.push(None);
                    } else {
                        gdn_states.push(Some(GdnState::new(GdnConfig::qwen4_default())));
                        kv_caches.push(None);
                        gdn_states_gpu.push(None);
                        gdn_weights_gpu.push(None);
                        qsa_weights_gpu.push(None);
                    }
                }
                LayerKind::Qsa => {
                    if use_gpu_attn {
                        let q = l.qsa.as_ref().unwrap();
                        let qw = QsaWeightsGpu::upload(
                            f32_weights.get(&q.q_norm).unwrap(),
                            f32_weights.get(&q.k_norm).unwrap(),
                        )?;
                        gdn_states.push(None);
                        kv_caches.push(None);
                        gdn_states_gpu.push(None);
                        gdn_weights_gpu.push(None);
                        qsa_weights_gpu.push(Some(qw));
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
                        gdn_weights_gpu.push(None);
                        qsa_weights_gpu.push(None);
                    }
                }
            }
        }
        if let Some(ref ws) = gdn_ws {
            phonon_kernels::stream_sync(&ws.stream)
                .map_err(|e| EngineError::Cuda(e.to_string()))?;
        }

        let ple_state = PleState::new(
            reg.dims.hc_count * reg.dims.hidden_size,
            reg.dims.ple_conv_kernel_size,
            reg.dims.ngram_size,
            reg.dims.eos_token_id,
        );

        let moe_ws = if opts.upload_dense_to_vram && phonon_kernels::has_cuda() {
            Some(MoeWorkspace::new(
                reg.dims.hidden_size,
                reg.dims.moe_intermediate_size,
                reg.dims.num_experts_per_tok,
                prefill_chunk,
                16,  // slot_experts (2 slots x 16 experts = 54 MiB VRAM + 54 MiB pinned)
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
            Some(ChainWorkspace::new(
                prefill_chunk,
                reg.dims.hc_count,
                reg.dims.hidden_size,
                reg.dims.num_experts,
                reg.dims.num_experts_per_tok,
                reg.dims.shared_expert_intermediate_size,
                reg.dims.vocab_size,
            )?)
        } else {
            None
        };

        let layout = ExpertSlotLayout::for_dims(
            reg.dims.hidden_size,
            reg.dims.moe_intermediate_size,
        );
        let ple_layer = reg
            .layers
            .iter()
            .find_map(|l| l.ple.as_ref())
            .ok_or_else(|| EngineError::Invalid("missing PLE layer in registry".into()))?;
        let ple_state_gpu = if let Some(ref cws) = chain_ws {
            let pg = PleStateGpu::new(
                reg.dims.hc_count * reg.dims.hidden_size,
                reg.dims.ple_conv_kernel_size,
                reg.dims.ngram_size,
                f32_weights.get(&ple_layer.norm_key).unwrap(),
                f32_weights.get(&ple_layer.norm_query).unwrap(),
                f32_weights.get(&ple_layer.norm_conv).unwrap(),
                f32_weights.get(&ple_layer.conv1d_weight).unwrap(),
                &cws.stream,
            )?;
            phonon_kernels::stream_sync(&cws.stream).map_err(|e| EngineError::Cuda(e.to_string()))?;
            Some(pg)
        } else {
            None
        };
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
            kv_vram_budget_bytes: kv_budget,
            host_baseline_bytes: 1350 * MIB,
            ngram_section_bytes: weights.ngram_section_bytes(),
        };

        // Construct placeholder engine first (with all-SSD temp pool only if --calibrate is enabled).
        let (vram_free, vram_total) = if opts.upload_dense_to_vram && phonon_kernels::has_cuda() {
            phonon_kernels::mem_get_info()
                .map_err(|e| EngineError::Cuda(format!("cudaMemGetInfo: {e}")))?
        } else {
            (0, 0)
        };
        // Phonon's own VRAM baseline: uploaded dense + GDN GPU state (~63 MiB) + workspaces (~290 MiB) + ~260 MiB CUDA ctx.
        let ws_mib = if prefill_chunk > 1024 { 720 } else { 290 };
        let phonon_vram_used = dense_vram_bytes + attn_vram_bytes + (ws_mib + 260) * MIB;
        let probe = SystemMemoryProbe::probe_linux(vram_free, vram_total, phonon_vram_used);

        // Allocate GPU KV caches AFTER mem_get_info() so plan_tiers reserves kv_vram_budget_bytes once.
        let mut kv_caches_gpu = Vec::with_capacity(reg.dims.num_layers);
        for l in &reg.layers {
            if use_gpu_attn && l.kind == LayerKind::Qsa {
                kv_caches_gpu.push(Some(KvCacheGpu::new(
                    opts.kv_mode,
                    qsa_cfg.num_kv_heads,
                    qsa_cfg.head_dim,
                    opts.max_seq_len,
                )?));
            } else {
                kv_caches_gpu.push(None);
            }
        }

        let initial_profile: Option<ExpertProfile> = if let Some(ref p) = opts.tier.expert_profile {
            Some(ExpertProfile::load(p)?)
        } else {
            None
        };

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
            kv_vram_budget_bytes: kv_budget,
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
            tok,
            opts,
            vram_mats,
            f32_weights,
            gdn_states,
            kv_caches,
            gdn_states_gpu,
            gdn_weights_gpu,
            gdn_ws,
            kv_caches_gpu,
            qsa_weights_gpu,
            qsa_ws,
            ple_state,
            ple_state_gpu,
            chain_ws,
            moe_ws,
            hc_ws,
            linear_ws,
            expert_pool: None,
            ngram_store: init_ngram,
            tier_plan: dummy_plan,
            observed_profile: ExpertProfile::new(dims.num_layers, dims.experts_per_layer),
            pos_cursor: 0,
            prefill_chunk,
            prefill_progress: None,
        };

        // Optional --calibrate startup pass (prefill-only on ~40 mixed tokens before allocating slabs).
        let final_profile = if initial_profile.is_some() {
            initial_profile
        } else if engine.opts.tier.calibrate && engine.opts.upload_dense_to_vram && phonon_kernels::has_cuda() {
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
                t.encode_ids(cal_text).unwrap_or_else(|_| vec![785, 6722, 315, 11432, 374, 30])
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
            Some(ExpertPool::build(&engine.weights, &tier_plan, layout)?)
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
            }
        }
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

    /// Reset all recurrent (GDN, PLE) and KV-cache states for a new prompt.
    pub fn reset_state(&mut self) {
        for s in self.gdn_states.iter_mut().flatten() {
            s.reset();
        }
        for kv in self.kv_caches.iter_mut().flatten() {
            kv.reset();
        }
        if let Some(ref ws) = self.gdn_ws {
            for s in self.gdn_states_gpu.iter_mut().flatten() {
                let _ = s.reset(&ws.stream);
            }
            let _ = phonon_kernels::stream_sync(&ws.stream);
        }
        for kv in self.kv_caches_gpu.iter_mut().flatten() {
            kv.reset();
        }
        if let (Some(cws), Some(pg)) = (&self.chain_ws, &mut self.ple_state_gpu) {
            let _ = pg.reset(&cws.stream);
            let _ = phonon_kernels::stream_sync(&cws.stream);
        }
        self.ple_state.reset();
        self.pos_cursor = 0;
    }

    /// Run a BF16 linear projection `x [m, k] @ W[n, k]^T -> [m, n]` (VRAM if uploaded, else CPU).
    fn linear(&self, name: &str, x: &[f32], m: usize, n: usize, k: usize) -> EngineResult<Vec<f32>> {
        if let Some(DenseMat::Vram(buf)) = self.vram_mats.get(name) {
            if let Some(lws) = &self.linear_ws {
                return lws.borrow_mut().linear_bf16(x, buf, m, n, k);
            }
            return linear_bf16_gpu_dev(x, buf, m, n, k);
        }
        let (_, bytes) = self.weights.tensor_bytes(name)?;
        Ok(linear_bf16_cpu(x, bytes, m, n, k))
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

    /// Run one forward step over `token_ids` (prefill: `t = prompt_len`, decode: `t = 1`).
    /// Returns the vocab logits `[vocab_size]` for the **last** token in `token_ids`,
    /// plus optional routed expert IDs `[t][40][8]`.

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

    /// Fully GPU-chained forward pass (v0.6.0): keeps activations resident on a single
    /// compute_stream from embedding upload through lm_head, reducing syncs from 635 -> 41/chunk.
    fn forward_chunk_chained(
        &mut self,
        token_ids: &[u32],
        hooks: &mut HookBus,
        record_routed: bool,
        fast_greedy: bool,
    ) -> EngineResult<(ForwardOut, Vec<Vec<Vec<u32>>>)> {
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
        let ple_gpu = self.ple_state_gpu.as_mut().expect("ple_state_gpu");
        let vram_mats = &self.vram_mats;

        let get_vram = |name: &str| -> EngineResult<&DeviceBuf> {
            match vram_mats.get(name) {
                Some(DenseMat::Vram(b)) => Ok(b),
                _ => Err(EngineError::Invalid(format!("missing VRAM mat {name}"))),
            }
        };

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

        let use_graphs = t == 1 && !hooks.is_enabled() && chain.cuda_graphs_enabled;
        if use_graphs && chain.decode_gdn_pre_router.len() < num_layers {
            chain.decode_gdn_pre_router.resize_with(num_layers, || None);
            chain.decode_shared.resize_with(num_layers, || None);
            chain.decode_post_moe.resize_with(num_layers, || None);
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
                    &self.ple_state.ngram_context,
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
                let ple_u8 = unsafe {
                    std::slice::from_raw_parts(ple_emb.as_ptr() as *const u8, ple_bytes)
                };
                // Safe to use pinned_io: layer 0 router sync already drained emb_dev H2D.
                chain.pinned_io.as_mut_slice()[..ple_bytes].copy_from_slice(ple_u8);
                phonon_kernels::copy_h2d_async(
                    &mut chain.ple_emb_dev,
                    0,
                    &chain.pinned_io.as_slice()[..ple_bytes],
                    &chain.stream,
                )
                .map_err(map_err)?;

                phonon_kernels::linear_bf16_w_dev_async(
                    &chain.ple_emb_dev,
                    get_vram(&ple.key_proj)?,
                    &mut chain.ple_key_dev,
                    t,
                    hdim,
                    h,
                    &chain.stream,
                )
                .map_err(map_err)?;
                phonon_kernels::linear_bf16_w_dev_async(
                    &chain.ple_emb_dev,
                    get_vram(&ple.value_proj)?,
                    &mut chain.ple_val_dev,
                    t,
                    h,
                    h,
                    &chain.stream,
                )
                .map_err(map_err)?;

                if hooks.is_enabled() {
                    let key_h = Self::download_dev_f32_for_hook(&chain.ple_key_dev, &mut chain.pinned_io, t * hdim, &chain.stream)?;
                    let val_h = Self::download_dev_f32_for_hook(&chain.ple_val_dev, &mut chain.pinned_io, t * h, &chain.stream)?;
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
                    &ple_gpu.norm_key_w,
                    &ple_gpu.norm_query_w,
                    &ple_gpu.norm_conv_w,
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
                    &ple_gpu.conv1d_weight,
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
                self.ple_state.advance_ngram_context(token_ids);

                if hooks.is_enabled() {
                    let h_now = if cur_is_a { &chain.hidden_a_dev } else { &chain.hidden_b_dev };
                    let ple_h = Self::download_dev_f32_for_hook(h_now, &mut chain.pinned_io, t * hdim, &chain.stream)?;
                    hooks.record("ple_ple", &[t, hdim], &ple_h);
                }
            }

            let gdn_graph_hit = use_graphs
                && layer.kind == LayerKind::Gdn
                && chain.decode_gdn_pre_router[li].is_some();
            if gdn_graph_hit {
                phonon_kernels::graph_launch(
                    chain.decode_gdn_pre_router[li].as_ref().unwrap(),
                    &chain.stream,
                )
                .map_err(map_err)?;
                cur_is_a = !cur_is_a;
            } else {
                let capturing_gdn = use_graphs && layer.kind == LayerKind::Gdn;
                if capturing_gdn {
                    phonon_kernels::stream_sync(&chain.stream).map_err(map_err)?;
                    phonon_kernels::stream_begin_capture(&chain.stream).map_err(map_err)?;
                }
            // Attention HC mix (GPU -> block_in_dev, normed_dev)
            {
                let h_cur = if cur_is_a { &chain.hidden_a_dev } else { &chain.hidden_b_dev };
                hc_ws.hc_mix_dev(
                    h_cur,
                    get_vram(&layer.attn_hc.hc_norm)?,
                    get_vram(&layer.attn_hc.input_mix_weight_down)?,
                    get_vram(&layer.attn_hc.input_mix_weight_up)?,
                    &mut chain.normed_dev,
                    &mut chain.block_in_dev,
                    t,
                    eps,
                    &chain.stream,
                )?;
            }

            // Attention block: GDN or QSA (all on chain.stream)
            match layer.kind {
                LayerKind::Gdn => {
                    let g = layer.gdn.as_ref().unwrap();
                    phonon_kernels::linear_bf16_w_dev_async(&chain.block_in_dev, get_vram(&g.in_proj_qkv)?, &mut chain.attn_qkv_dev, t, 8192, h, &chain.stream).map_err(map_err)?;
                    phonon_kernels::linear_bf16_w_dev_async(&chain.block_in_dev, get_vram(&g.in_proj_a)?, &mut chain.attn_a_dev, t, 32, h, &chain.stream).map_err(map_err)?;
                    phonon_kernels::linear_bf16_w_dev_async(&chain.block_in_dev, get_vram(&g.in_proj_b)?, &mut chain.attn_b_dev, t, 32, h, &chain.stream).map_err(map_err)?;
                    phonon_kernels::linear_bf16_w_dev_async(&chain.block_in_dev, get_vram(&g.in_proj_z)?, &mut chain.attn_z_dev, t, 4096, h, &chain.stream).map_err(map_err)?;
                    gdn_ws.forward_seq_dev(
                        self.gdn_states_gpu[li].as_mut().unwrap(),
                        self.gdn_weights_gpu[li].as_ref().unwrap(),
                        &chain.attn_qkv_dev,
                        &chain.attn_a_dev,
                        &chain.attn_b_dev,
                        &chain.attn_z_dev,
                        &mut chain.attn_core_dev,
                        t,
                        &chain.stream,
                    )?;
                    phonon_kernels::linear_bf16_w_dev_async(&chain.attn_core_dev, get_vram(&g.out_proj)?, &mut chain.block_out_dev, t, h, 4096, &chain.stream).map_err(map_err)?;
                }
                LayerKind::Qsa => {
                    let q = layer.qsa.as_ref().unwrap();
                    phonon_kernels::linear_bf16_w_dev_async(&chain.block_in_dev, get_vram(&q.q_proj)?, &mut chain.attn_qkv_dev, t, 8192, h, &chain.stream).map_err(map_err)?;
                    phonon_kernels::linear_bf16_w_dev_async(&chain.block_in_dev, get_vram(&q.k_proj)?, &mut chain.attn_a_dev, t, 512, h, &chain.stream).map_err(map_err)?;
                    phonon_kernels::linear_bf16_w_dev_async(&chain.block_in_dev, get_vram(&q.v_proj)?, &mut chain.attn_b_dev, t, 512, h, &chain.stream).map_err(map_err)?;
                    qsa_ws.forward_chunk_dev(
                        &qsa_cfg,
                        self.kv_caches_gpu[li].as_mut().unwrap(),
                        self.qsa_weights_gpu[li].as_ref().unwrap(),
                        &chain.attn_qkv_dev,
                        &chain.attn_a_dev,
                        &chain.attn_b_dev,
                        &mut chain.attn_core_dev,
                        self.pos_cursor,
                        t,
                        &chain.stream,
                    )?;
                    phonon_kernels::linear_bf16_w_dev_async(&chain.attn_core_dev, get_vram(&q.o_proj)?, &mut chain.block_out_dev, t, h, 4096, &chain.stream).map_err(map_err)?;
                }
            }

            // Attention HC combine (GPU, ping-pong hidden_a <-> hidden_b)
            {
                let (h_cur, h_nxt) = if cur_is_a {
                    (&chain.hidden_a_dev, &mut chain.hidden_b_dev)
                } else {
                    (&chain.hidden_b_dev, &mut chain.hidden_a_dev)
                };
                hc_ws.hc_combine_dev(
                    h_cur,
                    &chain.normed_dev,
                    &chain.block_out_dev,
                    get_vram(layer.attn_hc.block_inject_weight.as_ref().unwrap())?,
                    h_nxt,
                    t,
                    &chain.stream,
                )?;
                cur_is_a = !cur_is_a;
            }

            if hooks.is_enabled() && layer_dump_set.contains(&li) {
                let h_now = if cur_is_a { &chain.hidden_a_dev } else { &chain.hidden_b_dev };
                let dump = Self::download_dev_f32_for_hook(h_now, &mut chain.pinned_io, t * hdim, &chain.stream)?;
                hooks.record(&format!("l{li:03}_out"), &[t, hdim], &dump);
            }

            // MLP HC mix (GPU -> block_in_dev, normed_dev)
            {
                let h_cur = if cur_is_a { &chain.hidden_a_dev } else { &chain.hidden_b_dev };
                hc_ws.hc_mix_dev(
                    h_cur,
                    get_vram(&layer.mlp_hc.hc_norm)?,
                    get_vram(&layer.mlp_hc.input_mix_weight_down)?,
                    get_vram(&layer.mlp_hc.input_mix_weight_up)?,
                    &mut chain.normed_dev,
                    &mut chain.block_in_dev,
                    t,
                    eps,
                    &chain.stream,
                )?;
            }

            // Router gate + GPU topk_softmax (16x smaller D2H: [t, 8] u32 + [t, 8] f32)
            phonon_kernels::linear_bf16_w_dev_async(
                &chain.block_in_dev,
                get_vram(&layer.moe_dense.router_gate)?,
                &mut chain.router_logits_dev,
                t,
                num_experts,
                h,
                &chain.stream,
            )
            .map_err(map_err)?;

            if hooks.is_enabled() {
                let rdump = Self::download_dev_f32_for_hook(&chain.router_logits_dev, &mut chain.pinned_io, t * num_experts, &chain.stream)?;
                hooks.record(&format!("router_l{li:03}"), &[t, num_experts], &rdump);
            }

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

                if capturing_gdn {
                    let exec = phonon_kernels::stream_end_capture_instantiate(&chain.stream).map_err(map_err)?;
                    phonon_kernels::graph_launch(&exec, &chain.stream).map_err(map_err)?;
                    chain.decode_gdn_pre_router[li] = Some(exec);
                }
            }
            // The ONE host sync per layer: read top-8 expert IDs so ExpertPool can schedule tiered H2D.
            phonon_kernels::stream_sync(&chain.stream).map_err(map_err)?;

            let routed_ids_slice = unsafe {
                std::slice::from_raw_parts(chain.pinned_router_ids.as_ptr() as *const u32, t * top_k)
            };
            let routed_weights_slice = unsafe {
                std::slice::from_raw_parts(chain.pinned_router_weights.as_ptr() as *const f32, t * top_k)
            };

            // Immediately enqueue shared-expert BF16 projections on chain.stream so they OVERLAP
            // with host ExpertPool bucketing and copy_stream RAM-expert H2D!
            if use_graphs && chain.decode_shared[li].is_some() {
                phonon_kernels::graph_launch(chain.decode_shared[li].as_ref().unwrap(), &chain.stream).map_err(map_err)?;
            } else {
                if use_graphs {
                    phonon_kernels::stream_begin_capture(&chain.stream).map_err(map_err)?;
                }
                if t < 16 && (h & 7) == 0 {
                    phonon_kernels::shared_expert_gate_up_silu_sgate_dev(
                        &chain.block_in_dev,
                        get_vram(&layer.moe_dense.shared_gate_proj)?,
                        get_vram(&layer.moe_dense.shared_up_proj)?,
                        get_vram(&layer.moe_dense.shared_expert_gate)?,
                        &mut chain.shared_mid_dev,
                        &mut chain.shared_sgate_dev,
                        t,
                        sh_inter,
                        h,
                        &chain.stream,
                    )
                    .map_err(map_err)?;
                    phonon_kernels::linear_bf16_w_dev_async(&chain.shared_mid_dev, get_vram(&layer.moe_dense.shared_down_proj)?, &mut chain.shared_down_dev, t, h, sh_inter, &chain.stream).map_err(map_err)?;
                } else {
                    phonon_kernels::linear_bf16_w_dev_async(&chain.block_in_dev, get_vram(&layer.moe_dense.shared_gate_proj)?, &mut chain.shared_gate_dev, t, sh_inter, h, &chain.stream).map_err(map_err)?;
                    phonon_kernels::linear_bf16_w_dev_async(&chain.block_in_dev, get_vram(&layer.moe_dense.shared_up_proj)?, &mut chain.shared_up_dev, t, sh_inter, h, &chain.stream).map_err(map_err)?;
                    phonon_kernels::silu_mul_dev(&chain.shared_gate_dev, &chain.shared_up_dev, &mut chain.shared_mid_dev, t * sh_inter, &chain.stream).map_err(map_err)?;
                    phonon_kernels::linear_bf16_w_dev_async(&chain.shared_mid_dev, get_vram(&layer.moe_dense.shared_down_proj)?, &mut chain.shared_down_dev, t, h, sh_inter, &chain.stream).map_err(map_err)?;
                    phonon_kernels::linear_bf16_w_dev_async(&chain.block_in_dev, get_vram(&layer.moe_dense.shared_expert_gate)?, &mut chain.shared_sgate_dev, t, 1, h, &chain.stream).map_err(map_err)?;
                }
                if use_graphs {
                    let exec = phonon_kernels::stream_end_capture_instantiate(&chain.stream).map_err(map_err)?;
                    phonon_kernels::graph_launch(&exec, &chain.stream).map_err(map_err)?;
                    chain.decode_shared[li] = Some(exec);
                }
            }

            for tok in 0..t {
                let row_ids = &routed_ids_slice[tok * top_k..(tok + 1) * top_k];
                for &eid in row_ids {
                    self.observed_profile.record(li, eid as usize, 1);
                }
                if record_routed {
                    routed_chunk[tok][li] = row_ids.to_vec();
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

            if use_graphs && chain.decode_post_moe[li].is_some() {
                phonon_kernels::graph_launch(chain.decode_post_moe[li].as_ref().unwrap(), &chain.stream).map_err(map_err)?;
                cur_is_a = !cur_is_a;
            } else {
                if use_graphs {
                    phonon_kernels::stream_sync(&chain.stream).map_err(map_err)?;
                    phonon_kernels::stream_begin_capture(&chain.stream).map_err(map_err)?;
                }
                // Fused shared_expert_add + MLP HC combine (GPU, ping-pong)
                {
                    let (h_cur, h_nxt) = if cur_is_a {
                        (&chain.hidden_a_dev, &mut chain.hidden_b_dev)
                    } else {
                        (&chain.hidden_b_dev, &mut chain.hidden_a_dev)
                    };
                    hc_ws.shared_add_hc_combine_dev(
                        h_cur,
                        &chain.normed_dev,
                        &mut chain.block_out_dev,
                        &chain.shared_down_dev,
                        &chain.shared_sgate_dev,
                        get_vram(layer.mlp_hc.block_inject_weight.as_ref().unwrap())?,
                        h_nxt,
                        t,
                        &chain.stream,
                    )?;
                    cur_is_a = !cur_is_a;
                }
                if use_graphs {
                    let exec = phonon_kernels::stream_end_capture_instantiate(&chain.stream).map_err(map_err)?;
                    phonon_kernels::graph_launch(&exec, &chain.stream).map_err(map_err)?;
                    chain.decode_post_moe[li] = Some(exec);
                }
            }
        }

        // 3. Final hyper_connection_mixer (last token only, zero copy via offset)
        {
            let h_cur = if cur_is_a { &chain.hidden_a_dev } else { &chain.hidden_b_dev };
            hc_ws.hc_mix_offset_dev(
                h_cur,
                (t - 1) * hdim,
                get_vram(&self.reg.final_hc_mixer.hc_norm)?,
                get_vram(&self.reg.final_hc_mixer.input_mix_weight_down)?,
                get_vram(&self.reg.final_hc_mixer.input_mix_weight_up)?,
                &mut chain.normed_dev,
                &mut chain.block_in_dev,
                1,
                eps,
                &chain.stream,
            )?;
        }

        // 4. LM head -> vocab logits [248320]
        phonon_kernels::linear_bf16_w_dev_async(
            &chain.block_in_dev,
            get_vram(&self.reg.lm_head)?,
            &mut chain.logits_dev,
            1,
            vocab_size,
            h,
            &chain.stream,
        )
        .map_err(map_err)?;

        self.pos_cursor += t;

        if fast_greedy {
            phonon_kernels::argmax_top5_dev(
                &chain.logits_dev,
                &mut chain.argmax_scratch_dev,
                &mut chain.argmax_ids_dev,
                &mut chain.argmax_lps_dev,
                vocab_size,
                &chain.stream,
            )
            .map_err(map_err)?;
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
            phonon_kernels::stream_sync(&chain.stream).map_err(map_err)?;

            let ids = unsafe { std::slice::from_raw_parts(chain.pinned_top5.as_ptr() as *const u32, 5) };
            let lps = unsafe { std::slice::from_raw_parts(chain.pinned_top5.as_ptr().add(20) as *const f32, 5) };
            let top5: Vec<(u32, f32)> = (0..5).map(|i| (ids[i], lps[i])).collect();
            Ok((ForwardOut::GreedyTop5(ids[0], lps[0], top5), routed_chunk))
        } else {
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

    fn forward_chunk(
        &mut self,
        token_ids: &[u32],
        hooks: &mut HookBus,
        record_routed: bool,
    ) -> EngineResult<(Vec<f32>, Vec<Vec<Vec<u32>>>)> {
        if std::env::var("PHONON_NO_CHAIN").is_err() && self.chain_ws.is_some()
            && self.expert_pool.is_some()
            && self.ple_state_gpu.is_some()
            && self.gdn_ws.is_some()
            && self.qsa_ws.is_some()
            && self.moe_ws.is_some()
            && self.hc_ws.is_some()
        {
            let (out, rc) = self.forward_chunk_chained(token_ids, hooks, record_routed, false)?;
            let logits = match out {
                ForwardOut::Logits(v) => v,
                ForwardOut::GreedyTop5(..) => unreachable!(),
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
                let p = (self.pos_cursor + i) as u32;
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
                    &self.ple_state.ngram_context,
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
                    &mut self.ple_state,
                    &conv_in,
                    &conv_w,
                    &gated,
                    &hidden,
                    t,
                );
                self.ple_state.advance_ngram_context(token_ids);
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
                        self.gdn_states_gpu[li].as_mut(),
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
                            self.gdn_states[li].as_mut().unwrap(),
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
                    let core = if let (Some(ws), Some(kv), Some(qw)) = (
                        self.qsa_ws.as_mut(),
                        self.kv_caches_gpu[li].as_mut(),
                        self.qsa_weights_gpu[li].as_ref(),
                    ) {
                        ws.forward_chunk(&qsa_cfg, kv, qw, &q_gate, &k, &v, self.pos_cursor, t)?
                    } else {
                        let q_norm_w = self.f32_weights.get(&q.q_norm).unwrap().to_vec();
                        let k_norm_w = self.f32_weights.get(&q.k_norm).unwrap().to_vec();
                        qsa_core_forward(
                            &qsa_cfg,
                            self.kv_caches[li].as_mut().unwrap(),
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
                        let erec = self
                            .weights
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
        self.pos_cursor += t;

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
    pub fn generate_streaming<F>(
        &mut self,
        prompt_ids: &[u32],
        gen_opts: GenerateOpts,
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
        self.reset_state();

        let mut token_ids = Vec::with_capacity(gen_opts.max_tokens);
        let mut logprobs = Vec::with_capacity(gen_opts.max_tokens);
        let mut top5 = Vec::with_capacity(gen_opts.max_tokens);
        let mut routed_experts = Vec::new();

        let use_fast_greedy = std::env::var("PHONON_NO_CHAIN").is_err() && self.chain_ws.is_some()
            && self.expert_pool.is_some()
            && self.ple_state_gpu.is_some()
            && self.gdn_ws.is_some()
            && self.qsa_ws.is_some()
            && self.moe_ws.is_some()
            && self.hc_ws.is_some()
            && !hooks.is_enabled() && std::env::var("PHONON_NO_FAST_GREEDY").is_err()
            && gen_opts.sampling.is_none();

        // Chunked prefill sized to GPU workspace capacity (2048 on >=14 GiB VRAM, 1024 on 12 GiB floor).
        let t0 = Instant::now();
        let mut last_out = ForwardOut::Logits(Vec::new());
        let chunks: Vec<&[u32]> = prompt_ids.chunks(self.prefill_chunk).collect();
        for (ci, chunk) in chunks.iter().enumerate() {
            let is_last = ci + 1 == chunks.len();
            if use_fast_greedy {
                let (out, mut rchunk) = self.forward_chunk_chained(
                    chunk,
                    hooks,
                    gen_opts.record_routed_experts,
                    is_last,
                )?;
                last_out = out;
                if gen_opts.record_routed_experts {
                    routed_experts.append(&mut rchunk);
                }
            } else {
                let (chunk_logits, mut rchunk) =
                    self.forward_chunk(chunk, hooks, gen_opts.record_routed_experts)?;
                last_out = ForwardOut::Logits(chunk_logits);
                if gen_opts.record_routed_experts {
                    routed_experts.append(&mut rchunk);
                }
            }
            if let Some(p) = &self.prefill_progress {
                p.fetch_add(chunk.len(), std::sync::atomic::Ordering::Relaxed);
            }
        }
        let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let mut rng_state = gen_opts.sampling.map(|s| s.seed.max(1)).unwrap_or(1);
        let t_dec = Instant::now();
        for step in 0..gen_opts.max_tokens {
            let (next_id, lp, t5) = match &last_out {
                ForwardOut::GreedyTop5(id, lp, gt5) => (*id, *lp, gt5.clone()),
                ForwardOut::Logits(logits) => {
                    if let Some(s) = gen_opts.sampling {
                        let (sid, slp) = sample_top_p(logits, s.temperature, s.top_p, &mut rng_state);
                        let (_, _, gt5) = sample_greedy_top5(logits);
                        (sid, slp, gt5)
                    } else {
                        sample_greedy_top5(logits)
                    }
                }
            };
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
                if self.pos_cursor >= self.opts.max_seq_len {
                    break;
                }
                if use_fast_greedy {
                    let (out, mut rc) = self.forward_chunk_chained(
                        &[next_id],
                        hooks,
                        gen_opts.record_routed_experts,
                        true,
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
        })
    }
}

/// Compute exact log_softmax over `logits` and return `(argmax_id, rank1_logprob, top5)`.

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
    /// Run isolated single-layer golden probes (G1b, G1d, G1e) without mutating engine state.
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
        let run_mlp_from_golden = |engine: &mut Self, li: usize, hidden_in: &[f32], forced_rlogits: &[f32]| -> EngineResult<(Vec<f32>, Vec<f32>)> {
            let layer = engine.reg.layers[li].clone();
            let (mlp_in, mlp_normed) = engine.hc_mix(
                hidden_in,
                &layer.mlp_hc.hc_norm,
                &layer.mlp_hc.input_mix_weight_down,
                &layer.mlp_hc.input_mix_weight_up,
                t,
            )?;
            let rlogits = engine.linear(&layer.moe_dense.router_gate, &mlp_in, t, num_experts, h)?;

            let mut routed_ids_flat = Vec::with_capacity(t * top_k);
            let mut routed_weights_flat = Vec::with_capacity(t * top_k);
            for tok in 0..t {
                let row_logits = &forced_rlogits[tok * num_experts..(tok + 1) * num_experts];
                let (eids, eweights) = topk_softmax(row_logits, top_k, true);
                routed_ids_flat.extend_from_slice(&eids);
                routed_weights_flat.extend_from_slice(&eweights);
            }

            let mut mlp_out = if let Some(ws) = engine.moe_ws.as_mut() {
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
                        let erec = engine
                            .weights
                            .expert_record(li, eid as usize)
                            .ok_or_else(|| EngineError::Invalid(format!("missing expert ({li}, {eid})")))?;
                        let (gc, gs) = engine.weights.expert_slices(&erec.gate)?;
                        let (uc, us) = engine.weights.expert_slices(&erec.up)?;
                        let (dc, ds) = engine.weights.expert_slices(&erec.down)?;
                        let e_out = eval_w4a4_expert(
                            x_tok,
                            &ExpertProjView { codes: gc, scales_tiled: gs, scale2: erec.gate.scale2, input_scale: erec.gate.input_scale },
                            &ExpertProjView { codes: uc, scales_tiled: us, scale2: erec.up.scale2, input_scale: erec.up.input_scale },
                            &ExpertProjView { codes: dc, scales_tiled: ds, scale2: erec.down.scale2, input_scale: erec.down.input_scale },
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
        let (router_l000, h_after_l0) = run_mlp_from_golden(self, 0, golden_l000_out, golden_router_l000)?;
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
        let ple_ple = ple_dilated_conv_seq(&mut ple_state, &conv_in, &conv_w, &gated, &h_after_l0, t);

        // G1e: L2 W4A4 MoE -> L3 QSA
        let (_router_l002, h_after_l2) = run_mlp_from_golden(self, 2, golden_l002_out, golden_router_l002)?;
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
        sum_exp += ((l - max_l) as f64).exp();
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
pub fn sample_top_p(logits: &[f32], temperature: f32, top_p: f32, rng_state: &mut u64) -> (u32, f32) {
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
    fn sample_top_p_is_deterministic_for_fixed_seed() {
        let logits = vec![0.1f32, 2.5, 2.4, -1.0, 1.8, 0.0];
        let mut s1 = 42u64;
        let mut s2 = 42u64;
        let seq1: Vec<u32> = (0..8).map(|_| sample_top_p(&logits, 0.7, 0.9, &mut s1).0).collect();
        let seq2: Vec<u32> = (0..8).map(|_| sample_top_p(&logits, 0.7, 0.9, &mut s2).0).collect();
        assert_eq!(seq1, seq2);
    }
}
