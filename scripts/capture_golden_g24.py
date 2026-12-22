#!/usr/bin/env python3
"""Capture the frozen G-24 golden reference trace (24 prompts x 128 greedy tokens, top-20 logprobs).

Designed as a single-command run on a rented RTX 5090 (32 GB VRAM, no offload)
using the pinned vLLM build (0.36.0rc1.dev461+gdd32042a1) and nvidia/Qwen4-35B-A3B-NVFP4.
"""
import argparse
import hashlib
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default="tests/golden/g24-prompts.json")
    ap.add_argument("--model", default="nvidia/Qwen4-35B-A3B-NVFP4")
    ap.add_argument("--out", default="tests/golden/vllm-0.36.0rc1.dev461-qwen4-nvfp4-g24")
    ap.add_argument("--max-model-len", type=int, default=36864)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.92)
    args = ap.parse_args()

    import torch
    import vllm
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    spec = json.loads(Path(args.prompts).read_text(encoding="utf-8"))
    prompts = spec["prompts"]
    max_tokens = int(spec["max_new_tokens"])
    top_k = int(spec["top_logprobs"])
    seed = int(spec["seed"])

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    llm = LLM(
        model=args.model,
        trust_remote_code=True,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=False,
        seed=seed,
    )
    sp = SamplingParams(temperature=0.0, max_tokens=max_tokens, logprobs=top_k, seed=seed)

    results = []
    for item in prompts:
        raw_prompt = item["prompt"]
        if item.get("chat_template", False):
            rendered = tok.apply_chat_template(
                [{"role": "user", "content": raw_prompt}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        else:
            rendered = raw_prompt
        o = llm.generate([rendered], sp)[0]
        seq = o.outputs[0]
        steps = []
        for step_idx, lp_dict in enumerate(seq.logprobs or []):
            ranked = sorted(((int(tid), float(e.logprob)) for tid, e in lp_dict.items()), key=lambda x: -x[1])[:top_k]
            steps.append({"step": step_idx, "token_id": int(seq.token_ids[step_idx]), "top_logprobs": [[tid, round(lp, 6)] for tid, lp in ranked]})
        results.append({
            "id": item["id"],
            "domain": item["domain"],
            "chat_template": bool(item.get("chat_template", False)),
            "prompt": raw_prompt,
            "rendered_prompt": rendered,
            "prompt_token_ids": [int(x) for x in o.prompt_token_ids],
            "token_ids": [int(x) for x in seq.token_ids],
            "text": seq.text,
            "finish_reason": seq.finish_reason,
            "steps": steps,
        })
        print(f"[g24] {item['id']} ({item['domain']}): prompt_tok={len(o.prompt_token_ids)} gen_tok={len(seq.token_ids)}")

    trace = {
        "schema": "phonon-golden-g24-trace/1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "vllm": getattr(vllm, "__version__", "unknown"),
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
        "platform": platform.platform(),
        "model": args.model,
        "max_new_tokens": max_tokens,
        "top_logprobs": top_k,
        "seed": seed,
        "wall_seconds": round(time.time() - t0, 2),
        "results": results,
    }
    trace_path = out_dir / "trace.json"
    trace_path.write_text(json.dumps(trace, ensure_ascii=False) + "\n", encoding="utf-8")
    manifest_path = out_dir / "MANIFEST.sha256"
    manifest_path.write_text(f"{sha256_file(trace_path)}  trace.json\n", encoding="utf-8")
    print(f"Wrote {trace_path} and {manifest_path} in {trace['wall_seconds']}s")

if __name__ == "__main__":
    main()
