# Settings sweep: dflash2-block-sweep

- Recorded: 2026-12-22 00:27 UTC
- GPU: NVIDIA GeForce RTX 5080 (16303 MiB), driver 620.85.02, CUDA 13.5
- Mode: quick subset per combination; KV cache nvfp4; seed 42
- Axes: `model` = qwen4-35b-a3b-nvfp4-v2.phonon; `context` = 16k; `max-running` = 1; `--dflash` = on; `--dflash-block` = 4, 5, 6, 7, 8
- Ranked by: tg128 decode tok/s (higher is better)
- Wall time: 5m 39.8s (339.8 s)

| # | Setting | tg128 tok/s | tg128@d8192 tok/s | chat c | chat TTFT p50 ms | chat out tok/s (agg) | pp2048 tok/s | Peak VRAM MiB | VRAM experts | Load s | Status |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | --dflash-block=4 | 101.9 | 88.4 | 1 | 399.7 | 75.6 | 3363.7 | 14961 | 5134/10240 | 7.6 | ok |
| 2 | --dflash-block=5 | 85.5 | 71.8 | 1 | 400.9 | 66.7 | 3320.4 | 14961 | 5134/10240 | 7.4 | ok |
| 3 | --dflash-block=6 | 76.7 | 65.7 | 1 | 402.9 | 60.6 | 3350.7 | 14961 | 5134/10240 | 7.4 | ok |
| 4 | --dflash-block=7 | 72.2 | 63.3 | 1 | 397.5 | 55.4 | 3366.1 | 14961 | 5134/10240 | 7.6 | ok |
| 5 | --dflash-block=8 | 64.2 | 50.5 | 1 | 401.2 | 50.8 | 3372.6 | 14960 | 5134/10240 | 7.4 | ok |

**Suggested best setting:** --dflash-block=4 (tg128 decode tok/s 101.9).

```bash
phonon serve --model qwen4-35b-a3b-nvfp4-v2.phonon --tokenizer <tokenizer-dir> --context 16384 --kv-cache nvfp4 --dflash on --dflash-block 4
```

Quick mode: tg128 (1 warmup + 3 runs), tg128@d8192 (1 + 2; only when the context holds it), pp2048 (1 + 3), chat-1k/256 (1 + 5 at c=1, or 2×c requests at concurrency c = max-running). Medians. Peak VRAM is whole-GPU usage sampled during the run. Quick numbers are for comparing settings, not for the speed history.
