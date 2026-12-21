# Settings sweep: v1-context-validation

- Recorded: 2026-12-21 22:00 UTC
- GPU: NVIDIA GeForce RTX 5080 (16303 MiB), driver 620.85.02, CUDA 13.5
- Mode: quick subset per combination; KV cache nvfp4; seed 42
- Axes: `model` = qwen4-35b-a3b-nvfp4.phonon; `context` = 16k, 64k; `max-running` = 1
- Ranked by: tg128 decode tok/s (higher is better)
- Wall time: 2m 40.2s (160.2 s)

| # | Setting | tg128 tok/s | tg128@d8192 tok/s | chat c | chat TTFT p50 ms | chat out tok/s (agg) | pp2048 tok/s | Peak VRAM MiB | VRAM experts | Load s | Status |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | context=16k | 70.0 | 68.6 | 1 | 540.2 | 60.9 | 2700.2 | 14829 | 4228/10240 | 14.2 | ok |
| 2 | context=64k | 61.5 | 64.6 | 1 | 550.2 | 61.0 | 2697.9 | 14843 | 4077/10240 | 8.2 | ok |

**Suggested best setting:** context=16k (tg128 decode tok/s 70.0).

```bash
phonon serve --model qwen4-35b-a3b-nvfp4.phonon --tokenizer <tokenizer-dir> --context 16384 --kv-cache nvfp4
```

Quick mode: tg128 (1 warmup + 3 runs), tg128@d8192 (1 + 2; only when the context holds it), pp2048 (1 + 3), chat-1k/256 (1 + 5 at c=1, or 2×c requests at concurrency c = max-running). Medians. Peak VRAM is whole-GPU usage sampled during the run. Quick numbers are for comparing settings, not for the speed history.
