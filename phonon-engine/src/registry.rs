//! Architecture registry for Qwen4-35B-A3B-NVFP4 on Phonon format v1.
//!
//! Maps engine components to verbatim Phonon format v1 tensor names (source safetensors
//! names, spec §4) and pins the model semantics derived from the pinned vLLM
//! reference checkout `models/vllm-ref/` at commit `dd32042a1eaee37a59056c49033ba84fb7de9552`.
//!
//! # Pinned Semantics (from `vllm/models/qwen4_exp/`)
//!
//! ## 1. Hyper-Connections (`common/hyperconnection.py`, `nvidia/model.py`)
//! - Between layers, hidden states carry `hc_count = 4` parallel streams:
//!   `[T, HC * H] = [T, 8192]` (HC outer, H=2048 inner).
//! - After `embed_tokens` (`[T, 2048]`), the embedding is repeated 4x across
//!   streams: `hidden_states = embed.repeat(1, 4)`.
//! - `hc_per_branch_norm = true` on every layer's `attn_hyper_connection`,
//!   `mlp_hyper_connection`, and the final `hyper_connection_mixer`.
//! - `GroupedGemmaRMSNorm`: normalizes each 2048-element stream independently
//!   in f32 (`x * rsqrt(mean(x^2) + eps)`), then scales by `(1.0 + weight)`
//!   (Gemma-style offset-by-1 affine weight, shape `[8192]`).
//! - `mix(hyper_input)`:
//!   1. `normed = hc_norm(hyper_input)` (`[T, 8192]`)
//!   2. `g = silu((normed @ input_mix_weight_down^T) / hc_count)` (`[T, 256]`)
//!   3. `gate = sigmoid(g @ input_mix_weight_up^T)` reshaped `[T, 4, 2048]`
//!   4. `mixed = mean_over_hc(gate * normed.reshape(T, 4, 2048))` (`[T, 2048]`)
//! - `combine(block_output, hyper_input, normed)`:
//!   1. `inj = 2.0 * sigmoid((normed @ block_inject_weight^T) / hc_count)` (`[T, 4]`)
//!   2. `out = hyper_input.reshape(T, 4, 2048) + block_output.unsqueeze(1) * inj.unsqueeze(2)`
//! - **Final path to `lm_head`**: there is NO `model.language_model.norm`.
//!   After layer 39's `mlp_hyper_connection.combine`, the top-level
//!   `model.language_model.hyper_connection_mixer` (`GatedResidual` with
//!   `use_combine = false`) runs `mix(hidden_states)` -> `[T, 2048]`, which
//!   feeds directly into `lm_head.weight [248320, 2048]`.
//! - **Hook `l{NNN}_out`**: `Qwen4ExpDecoderLayer.forward` fuses the previous
//!   layer's `mlp_hc.combine` into the next layer's `attn_hc.mix`, returning
//!   `(hidden_states, mlp_out, injection)`. Thus `first_tensor(output)` is the
//!   post-`attn_hc.combine` / pre-`mlp_hc.combine` 4-stream state `[T, 8192]`.
//!
//! ## 2. QSA + QSA Indexer (`cpu/qsa_indexer.py`, `nvidia/qsa.py`, `nvidia/ops/qsa_nvfp4.py`)
//! - Full attention layers at indices `{3, 7, 11, 15, 19, 23, 27, 31, 35, 39}`
//!   (`full_attention_interval = 4`, 10 layers total).
//! - `q_proj [8192, 2048]` produces `[Q (16 * 256 = 4096), output_gate (4096)]`
//!   (`output_gate_type = "sigmoid"`); `k_proj` and `v_proj` are `[512, 2048]`
//!   (2 KV heads * 256 head_dim). `q_norm [256]` and `k_norm [256]` are
//!   GemmaRMSNorm applied per head before partial mRoPE (`partial_rotary_factor = 0.25`
//!   -> 64 rotary dims of 256, `rope_theta = 1e7`, `mrope_section = [11, 11, 10]`
//!   interleaved; for text-only positions, all 3 mRoPE axes equal the 1D token pos).
//! - **Indexer**: `n_heads = 4`, `kv_heads = 1`, `head_dim = 128`,
//!   `compress_ratio = 4` (blocks of 4 tokens), `budget = 2048` tokens
//!   (`block_topk = 512` blocks), `indexer_kv_dtype = "fp8"` (plain E4M3 without
//!   per-block scales because Q and pooled K are GemmaRMSNormed before casting).
//!   Dataflow: `index_qk_proj [640, 2048]` -> `q_raw [4, 128]`, `k_raw [1, 128]`;
//!   `q = rope(q_layernorm(q_raw))` -> fp8; raw keys are mean-pooled in groups of
//!   4 -> `k = rope(k_layernorm(k_pooled), first_pos_in_group)` -> fp8;
//!   indexer scores select top-`block_topk` compressed groups (for seq_len <= 2048
//!   all causal positions fit within budget).
//!
//! ## 3. Gated DeltaNet (GDN) (`cpu/gdn.py`, `mamba/gdn/qwen_gdn_linear_attn.py`)
//! - 30 linear-attention layers (all layers except QSA indices).
//! - `in_proj_qkv [8192, 2048]` = Q(2048) + K(2048) + V(4096) where
//!   `num_k_heads = 16, head_k_dim = 128` and `num_v_heads = 32, head_v_dim = 128`.
//! - Causal depthwise `conv1d [8192, 1, 4]` + SiLU on `qkv`.
//! - `in_proj_a [32, 2048]`, `in_proj_b [32, 2048]`, `A_log [32]`, `dt_bias [32]`
//!   drive the gated delta-rule recurrence on persistent state `[32, 128, 128]` (f32).
//! - `in_proj_z [4096, 2048]` + `norm [128]` (gated RMSNorm) -> `out_proj [2048, 4096]`.
//!
//! ## 4. PLE + N-gram Embedding (layer 1 only) (`nvidia/ple_layer.py`, `common/ops/ple.py`)
//! - `ple_layer_ids: [2]` in config.json is 1-based -> layer index 1 in the pack.
//! - N-gram order 2 and 3 (`ngram_size = 3`), `heads_per_ngram = 8` -> 16 heads.
//! - Hash: `id[h] = offset[h] + rem_euclid(xor_{i=0..order-1}(tok[t-i] * mult[i]), size[h])`
//!   with EOS boundary clamping. Lookup from 128 FP8 E4M3 shards `[1250028, 128]`,
//!   dequantized by `embedding_weight_scale` -> `[T, 2048]` (hook `ple_ple_embedding`).
//! - `key_proj [8192, 2048]` + `value_proj [2048, 2048]` -> concatenated `[T, 10240]`
//!   (hook `ple_kv_proj`).
//! - `ple_gate`: GroupedGemmaRMSNorm on key/query, dot/sqrt(H), signed-sqrt sigmoid
//!   gate on value; dilated depthwise `conv1d [8192, 1, 4]` with `dilation = 3`
//!   (`conv_state_len = 9`) + SiLU added with outer residual `hidden_states`
//!   (hook `ple_ple`, width 8192).
//!
//! ## 5. MoE + Shared Expert (`nvidia/model.py`, `qwen3_next`)
//! - `mlp.gate.weight [256, 2048]` -> raw router logits `[T, 256]` (hook `router_l{NNN}`).
//! - Sigmoid top-8 of 256 experts (W4A4 NVFP4, `moe_intermediate = 512`).
//! - Shared expert (`gate/up [512, 2048]`, `down [2048, 512]`) gated by
//!   `sigmoid(x @ shared_expert_gate.weight^T)` (`[1, 2048]`).

/// Model architecture constants pinned from `config.json` -> `text_config`.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelDims {
    pub hidden_size: usize,
    pub num_layers: usize,
    pub full_attention_interval: usize,
    pub hc_count: usize,
    pub hc_lowrank: usize,
    pub rms_norm_eps: f32,
    pub vocab_size: usize,
    pub eos_token_id: u32,
    pub bos_token_id: u32,
    // QSA
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub partial_rotary_factor: f32,
    pub rope_theta: f64,
    pub mrope_section: [usize; 3],
    pub mrope_interleaved: bool,
    // GDN
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel_dim: usize,
    // MoE
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    // PLE
    pub ple_layer_index: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub ple_conv_kernel_size: usize,
    pub ple_embed_dim: usize,
    pub split_ngram_parts: usize,
}

/// QSA indexer semantics constants (discharges PLAN.md §11).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QsaIndexerConfig {
    pub n_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub compress_ratio: usize,
    pub budget: usize,
    pub block_topk: usize,
    pub kv_dtype: &'static str,
}

impl QsaIndexerConfig {
    pub const fn qwen4_35b_a3b() -> Self {
        Self {
            n_heads: 4,
            kv_heads: 1,
            head_dim: 128,
            compress_ratio: 4,
            budget: 2048,
            block_topk: 512,
            kv_dtype: "fp8",
        }
    }
}

/// Attention mechanism of a decoder layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    Gdn,
    Qsa,
}

/// Verbatim tensor names for a GatedResidual hyper-connection module.
#[derive(Debug, Clone)]
pub struct HyperConnNames {
    pub hc_norm: String,
    pub input_mix_weight_down: String,
    pub input_mix_weight_up: String,
    /// Present on per-layer HCs; `None` on the final `hyper_connection_mixer`.
    pub block_inject_weight: Option<String>,
}

/// Verbatim tensor names for a GDN linear-attention block.
#[derive(Debug, Clone)]
pub struct GdnNames {
    pub a_log: String,
    pub dt_bias: String,
    pub conv1d_weight: String,
    pub in_proj_qkv: String,
    pub in_proj_a: String,
    pub in_proj_b: String,
    pub in_proj_z: String,
    pub norm_weight: String,
    pub out_proj: String,
}

/// Verbatim tensor names for a QSA self-attention + indexer block.
#[derive(Debug, Clone)]
pub struct QsaNames {
    pub q_proj: String,
    pub k_proj: String,
    pub v_proj: String,
    pub o_proj: String,
    pub q_norm: String,
    pub k_norm: String,
    pub indexer_qk_proj: String,
    pub indexer_q_layernorm: String,
    pub indexer_k_layernorm: String,
}

/// Verbatim tensor names for the PLE module (layer 1 only).
#[derive(Debug, Clone)]
pub struct PleNames {
    pub conv1d_weight: String,
    pub key_proj: String,
    pub value_proj: String,
    pub norm_conv: String,
    pub norm_key: String,
    pub norm_query: String,
    pub ngram_shards: Vec<String>,
}

/// Verbatim tensor names for the dense (non-expert) part of MoE.
#[derive(Debug, Clone)]
pub struct MoeDenseNames {
    pub router_gate: String,
    pub shared_gate_proj: String,
    pub shared_up_proj: String,
    pub shared_down_proj: String,
    pub shared_expert_gate: String,
}

/// Complete tensor-name registry for one decoder layer.
#[derive(Debug, Clone)]
pub struct LayerNames {
    pub index: usize,
    pub kind: LayerKind,
    pub attn_hc: HyperConnNames,
    pub mlp_hc: HyperConnNames,
    pub gdn: Option<GdnNames>,
    pub qsa: Option<QsaNames>,
    pub ple: Option<PleNames>,
    pub moe_dense: MoeDenseNames,
}

/// Expected hook tag + output width mirroring `captures/manifest.jsonl`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HookSpec {
    pub tag: String,
    pub width: usize,
}

/// Complete set of golden-trace hook points.
#[derive(Debug, Clone)]
pub struct HookTags {
    pub specs: Vec<HookSpec>,
}

impl HookTags {
    pub fn qwen4_golden() -> Self {
        let mut specs = Vec::new();
        specs.push(HookSpec {
            tag: "embed".into(),
            width: 2048,
        });
        for l in 0..40 {
            specs.push(HookSpec {
                tag: format!("router_l{l:03}"),
                width: 256,
            });
        }
        for l in [0usize, 1, 2, 3, 39] {
            specs.push(HookSpec {
                tag: format!("l{l:03}_out"),
                width: 8192,
            });
        }
        specs.push(HookSpec {
            tag: "ple_ple".into(),
            width: 8192,
        });
        specs.push(HookSpec {
            tag: "ple_ple_embedding".into(),
            width: 2048,
        });
        specs.push(HookSpec {
            tag: "ple_kv_proj".into(),
            width: 10240,
        });
        Self { specs }
    }

    pub fn width_for(&self, tag: &str) -> Option<usize> {
        self.specs.iter().find(|s| s.tag == tag).map(|s| s.width)
    }
}

/// Full architecture registry for Qwen4-35B-A3B-NVFP4.
#[derive(Debug, Clone)]
pub struct Registry {
    pub dims: ModelDims,
    pub qsa_indexer: QsaIndexerConfig,
    pub embed_tokens: String,
    pub lm_head: String,
    pub final_hc_mixer: HyperConnNames,
    pub layers: Vec<LayerNames>,
    pub hooks: HookTags,
}

impl Registry {
    /// Build the canonical registry for `nvidia/Qwen4-35B-A3B-NVFP4`.
    pub fn build() -> Self {
        let dims = ModelDims {
            hidden_size: 2048,
            num_layers: 40,
            full_attention_interval: 4,
            hc_count: 4,
            hc_lowrank: 256,
            rms_norm_eps: 1e-6,
            vocab_size: 248_320,
            eos_token_id: 248_044,
            bos_token_id: 248_044,
            num_attention_heads: 16,
            num_key_value_heads: 2,
            head_dim: 256,
            partial_rotary_factor: 0.25,
            rope_theta: 1e7,
            mrope_section: [11, 11, 10],
            mrope_interleaved: true,
            linear_num_key_heads: 16,
            linear_num_value_heads: 32,
            linear_key_head_dim: 128,
            linear_value_head_dim: 128,
            linear_conv_kernel_dim: 4,
            num_experts: 256,
            num_experts_per_tok: 8,
            moe_intermediate_size: 512,
            shared_expert_intermediate_size: 512,
            ple_layer_index: 1,
            ngram_size: 3,
            heads_per_ngram: 8,
            ple_conv_kernel_size: 4,
            ple_embed_dim: 2048,
            split_ngram_parts: 128,
        };

        let mut layers = Vec::with_capacity(dims.num_layers);
        for i in 0..dims.num_layers {
            let p = format!("model.language_model.layers.{i}");
            let is_qsa = (i + 1) % dims.full_attention_interval == 0;
            let kind = if is_qsa {
                LayerKind::Qsa
            } else {
                LayerKind::Gdn
            };

            let attn_hc = HyperConnNames {
                hc_norm: format!("{p}.attn_hyper_connection.hc_norm.weight"),
                input_mix_weight_down: format!(
                    "{p}.attn_hyper_connection.input_mix_weight_down.weight"
                ),
                input_mix_weight_up: format!(
                    "{p}.attn_hyper_connection.input_mix_weight_up.weight"
                ),
                block_inject_weight: Some(format!(
                    "{p}.attn_hyper_connection.block_inject_weight.weight"
                )),
            };
            let mlp_hc = HyperConnNames {
                hc_norm: format!("{p}.mlp_hyper_connection.hc_norm.weight"),
                input_mix_weight_down: format!(
                    "{p}.mlp_hyper_connection.input_mix_weight_down.weight"
                ),
                input_mix_weight_up: format!(
                    "{p}.mlp_hyper_connection.input_mix_weight_up.weight"
                ),
                block_inject_weight: Some(format!(
                    "{p}.mlp_hyper_connection.block_inject_weight.weight"
                )),
            };

            let gdn = (!is_qsa).then(|| GdnNames {
                a_log: format!("{p}.linear_attn.A_log"),
                dt_bias: format!("{p}.linear_attn.dt_bias"),
                conv1d_weight: format!("{p}.linear_attn.conv1d.weight"),
                in_proj_qkv: format!("{p}.linear_attn.in_proj_qkv.weight"),
                in_proj_a: format!("{p}.linear_attn.in_proj_a.weight"),
                in_proj_b: format!("{p}.linear_attn.in_proj_b.weight"),
                in_proj_z: format!("{p}.linear_attn.in_proj_z.weight"),
                norm_weight: format!("{p}.linear_attn.norm.weight"),
                out_proj: format!("{p}.linear_attn.out_proj.weight"),
            });

            let qsa = is_qsa.then(|| QsaNames {
                q_proj: format!("{p}.self_attn.q_proj.weight"),
                k_proj: format!("{p}.self_attn.k_proj.weight"),
                v_proj: format!("{p}.self_attn.v_proj.weight"),
                o_proj: format!("{p}.self_attn.o_proj.weight"),
                q_norm: format!("{p}.self_attn.q_norm.weight"),
                k_norm: format!("{p}.self_attn.k_norm.weight"),
                indexer_qk_proj: format!("{p}.self_attn.indexer.index_qk_proj.weight"),
                indexer_q_layernorm: format!("{p}.self_attn.indexer.q_layernorm.weight"),
                indexer_k_layernorm: format!("{p}.self_attn.indexer.k_layernorm.weight"),
            });

            let ple = (i == dims.ple_layer_index).then(|| {
                let mut shards = Vec::with_capacity(dims.split_ngram_parts);
                for s in 0..dims.split_ngram_parts {
                    shards.push(format!(
                        "{p}.ple.ple_embedding.ngram_embedding.shard_{s}.weight"
                    ));
                }
                PleNames {
                    conv1d_weight: format!("{p}.ple.conv1d.weight"),
                    key_proj: format!("{p}.ple.key_proj.weight"),
                    value_proj: format!("{p}.ple.value_proj.weight"),
                    norm_conv: format!("{p}.ple.norm_conv.weight"),
                    norm_key: format!("{p}.ple.norm_key.weight"),
                    norm_query: format!("{p}.ple.norm_query.weight"),
                    ngram_shards: shards,
                }
            });

            let moe_dense = MoeDenseNames {
                router_gate: format!("{p}.mlp.gate.weight"),
                shared_gate_proj: format!("{p}.mlp.shared_expert.gate_proj.weight"),
                shared_up_proj: format!("{p}.mlp.shared_expert.up_proj.weight"),
                shared_down_proj: format!("{p}.mlp.shared_expert.down_proj.weight"),
                shared_expert_gate: format!("{p}.mlp.shared_expert_gate.weight"),
            };

            layers.push(LayerNames {
                index: i,
                kind,
                attn_hc,
                mlp_hc,
                gdn,
                qsa,
                ple,
                moe_dense,
            });
        }

        Self {
            dims,
            qsa_indexer: QsaIndexerConfig::qwen4_35b_a3b(),
            embed_tokens: "model.language_model.embed_tokens.weight".into(),
            lm_head: "lm_head.weight".into(),
            final_hc_mixer: HyperConnNames {
                hc_norm: "model.language_model.hyper_connection_mixer.hc_norm.weight".into(),
                input_mix_weight_down:
                    "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight"
                        .into(),
                input_mix_weight_up:
                    "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight".into(),
                block_inject_weight: None,
            },
            layers,
            hooks: HookTags::qwen4_golden(),
        }
    }

    /// All non-expert, non-MTP tensor names required by the engine (dense + ngram).
    pub fn all_named_tensors(&self) -> Vec<&str> {
        let mut names: Vec<&str> = Vec::with_capacity(1100);
        names.push(&self.embed_tokens);
        names.push(&self.lm_head);
        push_hc(&mut names, &self.final_hc_mixer);
        for l in &self.layers {
            push_hc(&mut names, &l.attn_hc);
            push_hc(&mut names, &l.mlp_hc);
            if let Some(g) = &l.gdn {
                names.extend([
                    g.a_log.as_str(),
                    g.dt_bias.as_str(),
                    g.conv1d_weight.as_str(),
                    g.in_proj_qkv.as_str(),
                    g.in_proj_a.as_str(),
                    g.in_proj_b.as_str(),
                    g.in_proj_z.as_str(),
                    g.norm_weight.as_str(),
                    g.out_proj.as_str(),
                ]);
            }
            if let Some(q) = &l.qsa {
                names.extend([
                    q.q_proj.as_str(),
                    q.k_proj.as_str(),
                    q.v_proj.as_str(),
                    q.o_proj.as_str(),
                    q.q_norm.as_str(),
                    q.k_norm.as_str(),
                    q.indexer_qk_proj.as_str(),
                    q.indexer_q_layernorm.as_str(),
                    q.indexer_k_layernorm.as_str(),
                ]);
            }
            if let Some(p) = &l.ple {
                names.extend([
                    p.conv1d_weight.as_str(),
                    p.key_proj.as_str(),
                    p.value_proj.as_str(),
                    p.norm_conv.as_str(),
                    p.norm_key.as_str(),
                    p.norm_query.as_str(),
                ]);
                for s in &p.ngram_shards {
                    names.push(s.as_str());
                }
            }
            names.extend([
                l.moe_dense.router_gate.as_str(),
                l.moe_dense.shared_gate_proj.as_str(),
                l.moe_dense.shared_up_proj.as_str(),
                l.moe_dense.shared_down_proj.as_str(),
                l.moe_dense.shared_expert_gate.as_str(),
            ]);
        }
        names
    }
}

fn push_hc<'a>(out: &mut Vec<&'a str>, hc: &'a HyperConnNames) {
    out.push(&hc.hc_norm);
    out.push(&hc.input_mix_weight_down);
    out.push(&hc.input_mix_weight_up);
    if let Some(inj) = &hc.block_inject_weight {
        out.push(inj);
    }
}
