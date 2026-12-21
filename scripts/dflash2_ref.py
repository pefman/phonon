#!/usr/bin/env python3
"""PyTorch reference implementation of DFlash2DraftModel (RadixArk/Qwen4-35B-A3B-Dflash2).

Matches z-lab/dflash (model.py) and SGLang commit c19e9c7d19a873498c4fee1d789596c1a2b6e6f0.
Runs on CPU in float32 (or bfloat16) for deterministic reference traces, tap-point
verification, and CUDA kernel parity tests.
"""

import argparse
import json
import math
import struct
from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from safetensors import safe_open


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    var = xf.pow(2).mean(dim=-1, keepdim=True)
    y = xf * torch.rsqrt(var + eps)
    return (y * weight.float()).to(x.dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def compute_rope_cos_sin(
    position_ids: torch.Tensor,
    head_dim: int = 128,
    rope_theta: float = 10_000_000.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute NeoX RoPE cos/sin for 1D position_ids [L]. Returns [L, head_dim]."""
    inv_freq = 1.0 / (
        rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
    )
    freqs = torch.outer(position_ids.float(), inv_freq)  # [L, head_dim/2]
    emb = torch.cat((freqs, freqs), dim=-1)  # [L, head_dim]
    return emb.cos(), emb.sin()


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """q: [H_q, q_len, D], k: [H_kv, k_len, D], cos/sin: [k_len, D]."""
    q_len = q.shape[1]
    cos_q = cos[-q_len:].unsqueeze(0)
    sin_q = sin[-q_len:].unsqueeze(0)
    cos_k = cos.unsqueeze(0)
    sin_k = sin.unsqueeze(0)
    q_out = (q.float() * cos_q + rotate_half(q.float()) * sin_q).to(q.dtype)
    k_out = (k.float() * cos_k + rotate_half(k.float()) * sin_k).to(k.dtype)
    return q_out, k_out


def grouped_dynamic_convolve(
    hidden: torch.Tensor,
    dynamic: torch.Tensor,
    base: torch.Tensor,
    group_size: int = 16,
) -> torch.Tensor:
    """Two-tap (or K-tap) causal grouped dynamic convolution.

    hidden:  [T, H]
    dynamic: [T, kernel_size, groups]
    base:    [kernel_size, H]
    """
    t_len, h = hidden.shape
    groups = h // group_size
    k_size = base.shape[0]
    blocks = hidden.float().view(t_len, groups, group_size)
    dyn = dynamic.float().view(t_len, k_size, groups, 1)
    out = torch.zeros_like(blocks)
    for offset in range(min(k_size, t_len)):
        if offset == 0:
            vals = blocks
        else:
            vals = F.pad(blocks[:-offset], (0, 0, 0, 0, offset, 0))
        b = base[offset].float().view(1, groups, group_size)
        out = out + (b + dyn[:, offset]) * vals
    return out.view(t_len, h).to(hidden.dtype)


class DraftKvCache:
    """Per-layer 2048-token sliding-window KV cache (ring or list up to window)."""

    def __init__(self, num_layers: int = 5, sliding_window: int = 2048):
        self.num_layers = num_layers
        self.sliding_window = sliding_window
        # Each entry is [H_kv, seq_len, D]
        self.k = [None for _ in range(num_layers)]
        self.v = [None for _ in range(num_layers)]

    def seq_len(self) -> int:
        return 0 if self.k[0] is None else int(self.k[0].shape[1])

    def append_context(self, layer_idx: int, k_ctx: torch.Tensor, v_ctx: torch.Tensor):
        if self.k[layer_idx] is None:
            self.k[layer_idx] = k_ctx
            self.v[layer_idx] = v_ctx
        else:
            self.k[layer_idx] = torch.cat([self.k[layer_idx], k_ctx], dim=1)
            self.v[layer_idx] = torch.cat([self.v[layer_idx], v_ctx], dim=1)
        if self.k[layer_idx].shape[1] > self.sliding_window:
            self.k[layer_idx] = self.k[layer_idx][:, -self.sliding_window :, :]
            self.v[layer_idx] = self.v[layer_idx][:, -self.sliding_window :, :]


class DFlash2Reference:
    def __init__(self, model_dir: Path, dtype: torch.dtype = torch.float32):
        self.model_dir = Path(model_dir)
        with open(self.model_dir / "config.json", "r") as f:
            self.cfg = json.load(f)
        self.dcfg = self.cfg["dflash_config"]
        self.hidden_size = int(self.cfg["hidden_size"])
        self.intermediate_size = int(self.cfg["intermediate_size"])
        self.num_layers = int(self.cfg["num_hidden_layers"])
        self.num_q_heads = int(self.cfg["num_attention_heads"])
        self.num_kv_heads = int(self.cfg["num_key_value_heads"])
        self.head_dim = int(self.cfg["head_dim"])
        self.rms_eps = float(self.cfg["rms_norm_eps"])
        self.rope_theta = float(self.cfg["rope_theta"])
        self.sliding_window = int(self.cfg["sliding_window"])
        self.block_size = int(self.dcfg["block_size"])
        self.mask_token_id = int(self.dcfg["mask_token_id"])
        self.target_layer_ids = list(self.dcfg["target_layer_ids"])
        self.conv_kernel_size = int(self.dcfg["conv_kernel_size"])
        self.conv_group_size = int(self.dcfg["conv_group_size"])
        self.selector_rank = int(self.dcfg["selector_rank"])
        self.selector_top_k = int(self.dcfg["selector_top_k"])
        self.dtype = dtype

        self.weights = {}
        with safe_open(self.model_dir / "model.safetensors", framework="pt", device="cpu") as f:
            for k in f.keys():
                t = f.get_tensor(k)
                # Keep codebooks in bf16 to save RAM, cast others to dtype
                if "codebook" in k:
                    self.weights[k] = t
                else:
                    self.weights[k] = t.to(dtype)

    def _linear(self, x: torch.Tensor, name: str) -> torch.Tensor:
        w = self.weights[name]
        return F.linear(x.float(), w.float()).to(self.dtype)

    def _conv_prepare(self, x: torch.Tensor, prefix: str) -> Tuple[torch.Tensor, torch.Tensor]:
        groups = self.hidden_size // self.conv_group_size
        dyn = self._linear(x, f"{prefix}.kernel_projection.weight")
        dyn = dyn.view(x.shape[0], 2, self.conv_kernel_size, groups)
        base = self.weights[f"{prefix}.base_kernel"]
        y = grouped_dynamic_convolve(x, dyn[:, 0], base[0], self.conv_group_size)
        return y, dyn[:, 1]

    def _conv_finish(self, x: torch.Tensor, dyn_finish: torch.Tensor, prefix: str) -> torch.Tensor:
        base = self.weights[f"{prefix}.base_kernel"]
        return grouped_dynamic_convolve(x, dyn_finish, base[1], self.conv_group_size)

    def forward_block(
        self,
        target_hidden: torch.Tensor,
        noise_embedding: torch.Tensor,
        start_pos: int,
        kv_cache: DraftKvCache,
        return_debug: bool = False,
    ):
        """Run one parallel DFlash 2 block pass.

        target_hidden:   [ctx_len, 5 * 2048] (newly accepted context tokens at positions start_pos - ctx_len .. start_pos)
        noise_embedding: [q_len, 2048]       (1 anchor + (q_len - 1) <|MASK|> at positions start_pos .. start_pos + q_len)
        start_pos:       position id of the anchor token (== total accepted tokens so far)
        """
        ctx_len = target_hidden.shape[0]
        q_len = noise_embedding.shape[0]
        debug = {}

        # 1. Project & norm target hidden features
        ctx_feat = rms_norm(
            self._linear(target_hidden.to(self.dtype), "fc.weight"),
            self.weights["hidden_norm.weight"],
            self.rms_eps,
        )
        if return_debug:
            debug["ctx_feat"] = ctx_feat.float().clone()

        # 2. RoPE for positions [start_pos - ctx_len .. start_pos + q_len)
        pos_ids = torch.arange(start_pos - ctx_len, start_pos + q_len, dtype=torch.long)
        cos, sin = compute_rope_cos_sin(pos_ids, self.head_dim, self.rope_theta)

        hidden = noise_embedding.to(self.dtype)
        kv_groups = self.num_q_heads // self.num_kv_heads
        scale = self.head_dim ** -0.5

        for li in range(self.num_layers):
            p = f"layers.{li}"
            residual = hidden
            h_in = rms_norm(hidden, self.weights[f"{p}.input_layernorm.weight"], self.rms_eps)
            h_in, attn_dyn_finish = self._conv_prepare(h_in, f"{p}.attention_conv")
            if return_debug and li == 0:
                debug["l0_attn_conv_pre"] = h_in.float().clone()

            # Q, K, V projections
            q = self._linear(h_in, f"{p}.self_attn.q_proj.weight").view(q_len, self.num_q_heads, self.head_dim)
            q = rms_norm(q, self.weights[f"{p}.self_attn.q_norm.weight"], self.rms_eps).transpose(0, 1)

            k_ctx = self._linear(ctx_feat, f"{p}.self_attn.k_proj.weight")
            k_noise = self._linear(h_in, f"{p}.self_attn.k_proj.weight")
            v_ctx = self._linear(ctx_feat, f"{p}.self_attn.v_proj.weight")
            v_noise = self._linear(h_in, f"{p}.self_attn.v_proj.weight")

            k = torch.cat([k_ctx, k_noise], dim=0).view(ctx_len + q_len, self.num_kv_heads, self.head_dim)
            v = torch.cat([v_ctx, v_noise], dim=0).view(ctx_len + q_len, self.num_kv_heads, self.head_dim)
            k = rms_norm(k, self.weights[f"{p}.self_attn.k_norm.weight"], self.rms_eps).transpose(0, 1)
            v = v.transpose(0, 1)

            q, k = apply_rope(q, k, cos, sin)

            # Commit context K/V to cache; attend over [cached_past + k_ctx, k_noise]
            k_ctx_roped = k[:, :ctx_len, :]
            v_ctx_new = v[:, :ctx_len, :]
            k_noise_roped = k[:, ctx_len:, :]
            v_noise_new = v[:, ctx_len:, :]

            kv_cache.append_context(li, k_ctx_roped, v_ctx_new)
            k_all = torch.cat([kv_cache.k[li], k_noise_roped], dim=1)
            v_all = torch.cat([kv_cache.v[li], v_noise_new], dim=1)

            # Causal + sliding_window attention mask
            total_k = k_all.shape[1]
            q_pos = (total_k - q_len) + torch.arange(q_len)[:, None]
            k_pos = torch.arange(total_k)[None, :]
            visible = (k_pos <= q_pos) & ((q_pos - k_pos) < self.sliding_window)

            # GQA expand
            k_exp = k_all.repeat_interleave(kv_groups, dim=0).float()
            v_exp = v_all.repeat_interleave(kv_groups, dim=0).float()
            scores = torch.matmul(q.float(), k_exp.transpose(-2, -1)) * scale
            scores = scores.masked_fill(~visible.unsqueeze(0), float("-inf"))
            probs = torch.softmax(scores, dim=-1)
            attn_out = torch.matmul(probs, v_exp)  # [H_q, q_len, D]
            attn_out = attn_out.transpose(0, 1).contiguous().view(q_len, self.num_q_heads * self.head_dim).to(self.dtype)
            attn_out = self._linear(attn_out, f"{p}.self_attn.o_proj.weight")
            attn_out = self._conv_finish(attn_out, attn_dyn_finish, f"{p}.attention_conv")
            hidden = residual + attn_out

            # MLP
            residual = hidden
            m_in = rms_norm(hidden, self.weights[f"{p}.post_attention_layernorm.weight"], self.rms_eps)
            m_in, mlp_dyn_finish = self._conv_prepare(m_in, f"{p}.mlp_conv")
            gate = self._linear(m_in, f"{p}.mlp.gate_proj.weight")
            up = self._linear(m_in, f"{p}.mlp.up_proj.weight")
            mlp_mid = (F.silu(gate.float()) * up.float()).to(self.dtype)
            mlp_out = self._linear(mlp_mid, f"{p}.mlp.down_proj.weight")
            mlp_out = self._conv_finish(mlp_out, mlp_dyn_finish, f"{p}.mlp_conv")
            hidden = residual + mlp_out

            if return_debug:
                debug[f"l{li}_out"] = hidden.float().clone()

        out = rms_norm(hidden, self.weights["norm.weight"], self.rms_eps)
        if return_debug:
            debug["final_hidden"] = out.float().clone()
            return out, debug
        return out

    def select_greedy(
        self,
        draft_hidden: torch.Tensor,
        logits: torch.Tensor,
        anchor_id: int,
    ):
        """Run DFlash 2 CandidateSelector (greedy).

        draft_hidden: [M, 2048] (M = block_size - 1 = 7, positions 1..block_size-1)
        logits:       [M, vocab_size] (from target lm_head)
        anchor_id:    int (verified anchor token at position 0)
        Returns: (selected_ids [M], cand_ids [M, 16], cand_unary [M, 16], step_scores [M, 16])
        """
        m = draft_hidden.shape[0]
        unary, cand_ids = torch.topk(logits.float(), self.selector_top_k, dim=-1, sorted=True)
        h_proj = self._linear(draft_hidden.to(self.dtype), "candidate_selector.hidden_projection.weight").float()
        pred_cb = self.weights["candidate_selector.predecessor_codebook"]
        succ_cb = self.weights["candidate_selector.successor_codebook"]

        pred = int(anchor_id)
        selected = []
        all_scores = []
        for pos in range(m):
            a_vec = pred_cb[pred].float() * h_proj[pos]  # [256]
            b_mat = succ_cb[cand_ids[pos]].float()  # [16, 256]
            scores = unary[pos] + torch.matmul(b_mat, a_vec)  # [16]
            idx = int(torch.argmax(scores).item())
            pred = int(cand_ids[pos, idx].item())
            selected.append(pred)
            all_scores.append(scores)
        return selected, cand_ids, unary, torch.stack(all_scores, dim=0)


def export_parity_fixture(model_dir: Path, out_path: Path, seed: int = 42):
    """Export a deterministic 2-step parity fixture with real DFlash 2 weights.

    Step 0: ctx_len=4, start_pos=4, q_len=8 (prefill context + first draft block)
    Step 1: ctx_len=3, start_pos=7, q_len=8 (incremental KV cache + second draft block)
    Plus synthetic top-16 candidates & greedy selector walk using real codebooks.
    """
    torch.manual_seed(seed)
    ref = DFlash2Reference(model_dir, dtype=torch.float32)
    kv = DraftKvCache(ref.num_layers, ref.sliding_window)

    steps = []
    for step_idx, (ctx_len, start_pos) in enumerate([(4, 4), (3, 7)]):
        q_len = ref.block_size
        target_hidden = (torch.randn(ctx_len, 5 * ref.hidden_size) * 0.1).to(torch.bfloat16).float()
        noise_emb = (torch.randn(q_len, ref.hidden_size) * 0.1).to(torch.bfloat16).float()
        out, dbg = ref.forward_block(target_hidden, noise_emb, start_pos, kv, return_debug=True)

        # Synthetic top-16 candidate logits over a small set of real vocab IDs for selector parity
        m = q_len - 1
        cand_ids = torch.randint(0, 248320, (m, ref.selector_top_k), dtype=torch.long)
        unary = torch.randn(m, ref.selector_top_k, dtype=torch.float32) * 2.0
        anchor_id = int(torch.randint(0, 248320, (1,)).item())

        # Run selector directly from cand_ids & unary
        h_proj = ref._linear(out[1:], "candidate_selector.hidden_projection.weight").float()
        pred_cb = ref.weights["candidate_selector.predecessor_codebook"]
        succ_cb = ref.weights["candidate_selector.successor_codebook"]
        pred = anchor_id
        selected = []
        scores_list = []
        for pos in range(m):
            a_vec = pred_cb[pred].float() * h_proj[pos]
            b_mat = succ_cb[cand_ids[pos]].float()
            sc = unary[pos] + torch.matmul(b_mat, a_vec)
            idx = int(torch.argmax(sc).item())
            pred = int(cand_ids[pos, idx].item())
            selected.append(pred)
            scores_list.append(sc)
        scores_t = torch.stack(scores_list, dim=0)

        steps.append({
            "ctx_len": ctx_len,
            "start_pos": start_pos,
            "q_len": q_len,
            "target_hidden": target_hidden,
            "noise_emb": noise_emb,
            "ctx_feat": dbg["ctx_feat"],
            "l0_attn_conv_pre": dbg["l0_attn_conv_pre"],
            "l0_out": dbg["l0_out"],
            "final_hidden": out.float(),
            "anchor_id": anchor_id,
            "cand_ids": cand_ids.to(torch.int32),
            "unary": unary.float(),
            "selected": selected,
            "selector_scores": scores_t.float(),
        })

    # Write compact binary format (magic "DF2P", version 1, num_steps)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(b"DF2P")
        f.write(struct.pack("<II", 1, len(steps)))
        for s in steps:
            f.write(struct.pack("<IIII", s["ctx_len"], s["start_pos"], s["q_len"], s["anchor_id"]))
            for key in ("target_hidden", "noise_emb", "ctx_feat", "l0_attn_conv_pre", "l0_out", "final_hidden"):
                arr = s[key].contiguous().float().numpy().tobytes()
                f.write(struct.pack("<Q", len(arr)))
                f.write(arr)
            c_bytes = s["cand_ids"].contiguous().to(torch.int32).numpy().tobytes()
            u_bytes = s["unary"].contiguous().float().numpy().tobytes()
            sc_bytes = s["selector_scores"].contiguous().float().numpy().tobytes()
            sel_bytes = struct.pack(f"<{len(s['selected'])}i", *s["selected"])
            for b in (c_bytes, u_bytes, sc_bytes, sel_bytes):
                f.write(struct.pack("<Q", len(b)))
                f.write(b)
    print(f"Wrote DFlash 2 parity fixture to {out_path} ({out_path.stat().st_size:,} bytes)")
    for i, s in enumerate(steps):
        print(
            f"  step {i}: ctx_len={s['ctx_len']} start_pos={s['start_pos']} "
            f"final_hidden_norm={s['final_hidden'].norm().item():.4f} "
            f"selected={s['selected']}"
        )



def load_target_embed_and_lm_head(nvfp4_dir: Path):
    """Load target embed_tokens and lm_head (BF16) from models/source/nvfp4-official."""
    with open(nvfp4_dir / "model.safetensors.index.json") as f:
        wm = json.load(f)["weight_map"]
    emb_key = next(k for k in wm if k.endswith("embed_tokens.weight"))
    lm_key = next(k for k in wm if k.endswith("lm_head.weight"))
    with safe_open(nvfp4_dir / wm[emb_key], framework="pt", device="cpu") as f:
        embed_w = f.get_tensor(emb_key)
    with safe_open(nvfp4_dir / wm[lm_key], framework="pt", device="cpu") as f:
        lm_w = f.get_tensor(lm_key)
    return embed_w, lm_w


def verify_taps(model_dir: Path, taps_bin: Path, nvfp4_dir: Path):
    """Empirically verify which target tap layers ([19,23,27,31,35] vs [20,24,28,32,36])
    produce high real greedy acceptance length with RadixArk/Qwen4-35B-A3B-Dflash2."""
    ref = DFlash2Reference(model_dir, dtype=torch.float32)
    embed_w, lm_w = load_target_embed_and_lm_head(nvfp4_dir)
    print(f"Loaded target embed_tokens {list(embed_w.shape)} and lm_head {list(lm_w.shape)}")

    with open(taps_bin, "rb") as f:
        assert f.read(4) == b"DF2T"
        ver, num_prompts, num_tap_layers = struct.unpack("<III", f.read(12))
        tap_layers = list(struct.unpack(f"<{num_tap_layers}I", f.read(4 * num_tap_layers)))
        prompts = []
        for _ in range(num_prompts):
            plen = struct.unpack("<I", f.read(4))[0]
            pids = list(struct.unpack(f"<{plen}I", f.read(4 * plen)))
            glen = struct.unpack("<I", f.read(4))[0]
            gids = list(struct.unpack(f"<{glen}I", f.read(4 * glen)))
            layer_taps = {}
            for li in tap_layers:
                nrows = struct.unpack("<I", f.read(4))[0]
                raw = f.read(nrows * 2048 * 4)
                layer_taps[li] = torch.frombuffer(bytearray(raw), dtype=torch.float32).view(nrows, 2048)
            prompts.append((pids, gids, layer_taps))

    for label, candidate_ids in [
        ("Set A [19,23,27,31,35] (attn_in at layer_id)", [19, 23, 27, 31, 35]),
        ("Set B [20,24,28,32,36] (attn_in at layer_id+1)", [20, 24, 28, 32, 36]),
    ]:
        print(f"\n=== {label} ===")
        all_al = []
        for pi, (pids, gids, layer_taps) in enumerate(prompts):
            # Simulate DFlash 2 greedy speculative decode over the captured 16-token target trace
            kv = DraftKvCache(ref.num_layers, ref.sliding_window)
            plen = len(pids)
            cat_taps = torch.cat([layer_taps[li] for li in candidate_ids], dim=-1)  # [plen + glen - 1, 10240]

            # Start right after prefill: anchor is gids[0] at position plen
            pos = plen
            ctx_start = 0
            ctx_end = plen
            step_als = []
            while pos - plen + 1 < len(gids):
                rem = len(gids) - (pos - plen)
                verify_size = min(ref.block_size, rem)
                if verify_size <= 1:
                    break
                anchor_id = gids[pos - plen]
                block_ids = [anchor_id] + [ref.mask_token_id] * (verify_size - 1)
                noise_emb = embed_w[torch.tensor(block_ids, dtype=torch.long)].float()
                target_hidden = cat_taps[ctx_start:ctx_end]

                draft_hidden = ref.forward_block(target_hidden, noise_emb, pos, kv)
                mask_hidden = draft_hidden[1:]  # [verify_size - 1, 2048]
                logits = F.linear(mask_hidden.float(), lm_w.float())
                selected, _, _, _ = ref.select_greedy(mask_hidden, logits, anchor_id)

                # Compare selected 7 proposals against true target greedy tokens gids[pos-plen+1 ..]
                gold = gids[pos - plen + 1 : pos - plen + verify_size]
                acc = 0
                for s_id, g_id in zip(selected, gold):
                    if s_id == g_id:
                        acc += 1
                    else:
                        break
                produced = acc + 1  # accepted drafts + 1 bonus token
                step_als.append(produced)
                all_al.append(produced)
                ctx_start = pos
                ctx_end = min(pos + produced, cat_taps.shape[0])
                pos += produced
                if ctx_end <= ctx_start:
                    break
            mean_p = sum(step_als) / max(1, len(step_als))
            print(f"  Prompt {pi}: step_ALs={step_als} mean_AL={mean_p:.2f}")
        print(f"  OVERALL Mean AL ({label}): {sum(all_al) / max(1, len(all_al)):.2f} / 8.00")


def main():
    ap = argparse.ArgumentParser(description="DFlash 2 PyTorch reference implementation")
    ap.add_argument("--model-dir", type=Path, default=Path("models/source/dflash2"))
    ap.add_argument("--export-parity", type=Path, default=None, help="Export binary parity fixture")
    ap.add_argument("--verify-taps", type=Path, default=None, help="Verify target tap points against v1 dump")
    ap.add_argument("--nvfp4-dir", type=Path, default=Path("models/source/nvfp4-official"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.verify_taps is not None:
        verify_taps(args.model_dir, args.verify_taps, args.nvfp4_dir)
    elif args.export_parity is not None:
        export_parity_fixture(args.model_dir, args.export_parity, args.seed)
    else:
        # Quick smoke test
        ref = DFlash2Reference(args.model_dir)
        kv = DraftKvCache(ref.num_layers, ref.sliding_window)
        th = torch.randn(4, 5 * ref.hidden_size) * 0.1
        ne = torch.randn(ref.block_size, ref.hidden_size) * 0.1
        out = ref.forward_block(th, ne, 4, kv)
        print("Smoke OK! out.shape=", list(out.shape), "norm=", f"{out.norm().item():.4f}", "kv_len=", kv.seq_len())


if __name__ == "__main__":
    main()

