# Benchmark Comparison — DFlash 2 Off vs On (Format v2)

> **Date:** 2026-12-22 · **GPU:** NVIDIA GeForce RTX 5080 (16 GB) · **Pack:** `qwen4-35b-a3b-nvfp4-v2.phonon` (31.27 GiB with bundled INT8 DFlash 2 drafter) · **KV cache:** `nvfp4` · **Decoding:** greedy (`temperature=0`, `seed=42`)

## Standard suite (`--context 16384`, `N = 1`, adaptive `--dflash-block 4`)

Sources: [dflash2-off-standard-2026-12-22.md](dflash2-off-standard-2026-12-22.md), [dflash2-on-b4-standard-2026-12-22.md](dflash2-on-b4-standard-2026-12-22.md).

| Workload | `--dflash off` | `--dflash on` (`block=4`, adaptive) | Delta |
|---|---:|---:|---:|
| `tg128` decode | 116.40 tok/s | **121.54 tok/s** | **+4.4%** |
| `tg128@d8192` decode | 113.01 tok/s | 104.42 tok/s | −7.6% |
| `chat-1k/256` decode (real template) | 114.74 tok/s | 111.30 tok/s | −3.0% |
| `chat-1k/256` TTFT p50 | 378.3 ms | 388.4 ms | +10.1 ms |
| `pp512` prefill | 1,707.3 tok/s | 1,681.3 tok/s | −1.5% |
| `pp2048` prefill | 3,458.0 tok/s | 3,382.3 tok/s | −2.2% |
| `pp8192` prefill | 3,362.4 tok/s | 3,306.8 tok/s | −1.7% |
| Legacy golden continuity (3 prompts, 64 tok) | 120.18 tok/s | **157.95 tok/s** | **+31.4%** |
| Load → first token | 7.69 s | 7.93 s | +0.24 s |
| Peak VRAM | 15,011 MiB | 15,170 MiB | +159 MiB |
| VRAM experts | 5,436 / 10,240 | 5,285 / 10,240 | −151 |

## Code & structured JSON workloads (`--context 16384`, `N = 1`, 256 tok, bit-exact)

Measured via `/v1/chat/completions` (real chat template, 1 warmup + median of 3 runs, greedy `seed=42`):

| Workload | `--dflash off` | `--dflash on` (`block=4`, adaptive) | Delta | Greedy exact |
|---|---:|---:|---:|---|
| Rust LRU cache (`code_rust`, chat template) | 113.01 tok/s (TTFT 136.5 ms) | **114.35 tok/s** (TTFT 142.6 ms) | **+1.2%** | Yes |
| Structured JSON cities (`json_cities`, chat template) | 119.17 tok/s (TTFT 127.6 ms) | **126.76 tok/s** (TTFT 130.6 ms) | **+6.4%** | Yes |
| Rust completion (`dflash2_e2e`, raw prompt, 128 tok) | 95.6 tok/s | **138.6 tok/s** (AL 3.85/4) | **+45.0%** | Yes |

## Continuous batching concurrency (`--max-running 4`, `--context 36864`, `chat-1k/256`)

Sources: [dflash2-off-n4-2026-12-22.md](dflash2-off-n4-2026-12-22.md), [dflash2-on-b4-n4-2026-12-22.md](dflash2-on-b4-n4-2026-12-22.md). DFlash 2 automatically pauses when 2+ requests are active and resumes at 1 active request.

| Concurrency | `--dflash off` agg tok/s (per-user) | `--dflash on` agg tok/s (per-user) | Delta |
|---:|---:|---:|---:|
| `c = 1` | 90.28 (107.04) | 87.48 (104.35) | −3.1% |
| `c = 2` | 119.50 (72.56) | 116.05 (71.53) | −2.9% |
| `c = 4` | 138.31 (38.92) | 133.49 (37.98) | −3.5% |

## Block size sweep (`block = 4..8`, non-adaptive baseline)

Source: [sweeps/2026-12-22-dflash2-block-sweep.md](sweeps/2026-12-22-dflash2-block-sweep.md). On 16 GB VRAM (~50% of MoE experts in RAM), `block = 4` is strictly fastest across every block size (`tg128`: 101.9 → 64.2 tok/s from `block=4` to `block=8`; `chat-1k/256`: 75.6 → 50.8 tok/s). Adding self-calibrating adaptive gating lifted `tg128` from 101.9 to **121.54 tok/s** and `chat-1k/256` from 75.6 to **111.30 tok/s**.
