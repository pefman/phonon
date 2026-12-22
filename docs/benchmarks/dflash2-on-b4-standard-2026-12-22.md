# Benchmark log — dflash2-on-b4-standard-2026-12-22

> **Suite:** `standard` · **Wall time:** 1m 46.3s (106.3 s) · **KV cache:** `nvfp4` · **Context:** `16384` · **Max running:** `1` · **Decoding:** greedy (`temperature=0`, `seed=42`)

## Hardware snapshot

| Field | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 5080 (16303 MiB) |
| Driver / CUDA | 620.85.02 / 13.5 |
| PCIe (max) | Gen5 x16 |
| CPU | Intel(R) Core(TM) i7-14700K (28 threads) |
| Host memory | 62.5 GiB DDR4 (3200 MT/s) |
| Recorded | 2026-12-22 00:53 UTC |

## Headline metrics (standard suite)

| Workload | Prompt tok | Gen tok | Prefill tok/s (med, min–max, ±σ) | Decode tok/s (med, min–max, ±σ) | TTFT p50 / p99 (ms) | ITL p50 / p99 (ms) |
|---|---:|---:|---|---|---|---|
| `pp512` | 512 | 1 | **1681.3** (1650.2–1698.3, ±17.4) | — | 304.5 / 310.1 | — |
| `tg128` | 62 | 128 | **547.0** (535.9–551.2, ±5.8) | **121.54** (121.46–121.57, ±0.04) | 113.4 / 115.6 | 8.19 / 22.87 |
| `pp2048` | 2048 | 1 | **3382.3** (3321.8–3397.3, ±31.5) | — | 605.5 / 616.3 | — |
| `pp8192` | 8192 | 1 | **3306.8** (3214.1–3349.9, ±69.4) | — | 2477.3 / 2547.4 | — |
| `tg128@d8192` | 8192 | 128 | **3352.6** (3327.6–3356.6, ±15.7) | **104.42** (102.99–109.88, ±3.64) | 2443.5 / 2461.5 | 8.79 / 25.38 |
| `chat-1k/256` | 1024 | 256 | **2636.4** (2494.1–2688.8, ±57.9) | **111.30** (109.83–116.40, ±1.86) | 388.4 / 409.8 | 8.49 / 23.16 |

## Server latency percentiles (`chat-1k/256`, streaming)

| Metric | p50 (ms) | p90 (ms) | p99 (ms) | Mean (ms) |
|---|---:|---:|---:|---:|
| TTFT | 388.41 | 402.99 | 409.81 | 391.10 |
| TPOT | 8.98 | 9.06 | 9.10 | 8.96 |
| ITL (per-gap) | 8.49 | 9.85 | 23.16 | 8.96 |
| E2E latency | 2679.1 | 2713.7 | 2715.7 | 2674.9 |

## System stats

| Metric | Value |
|---|---|
| Load → first token | 7925.6 ms (7.93 s) |
| Cold vs warm first decode | cold 88.59 tok/s vs warm 121.54 tok/s |
| VRAM high-water | 15170 MiB (14.81 GiB) |
| RAM high-water (process / host) | 37.80 GiB / 27.08 GiB |
| Expert residency | `tiering: VRAM 5285/10240 (8.71 GiB, reserve 1.00 GiB) | RAM 4955/10240 (8.17 GiB pinned) | SSD 0/10240 | ngram=ram` |
| Expert cache hit rate | `not exposed by server` |


## Legacy golden continuity (3 prompts, 64 tok each, 3 warmups + median of 5)

- **Prefill:** 355.38 tok/s (min–max 354.20–359.81)
- **Decode:** 157.95 tok/s (min–max 157.53–158.11)
- **Mean TTFT:** 90.0 ms

| Prompt | Prompt tok | Gen tok | Median TTFT (ms) | Median decode (tok/s) |
|---|---:|---:|---:|---:|
| prompt 0 | 34 | 64 | 89.1 | 147.30 |
| prompt 1 | 28 | 64 | 81.0 | 208.65 |
| prompt 2 | 34 | 64 | 97.5 | 167.49 |

## Metric definitions

- **TTFT**: Time to First Token (ms), from HTTP request send to the first SSE chunk with non-empty content.
- **E2E latency**: End-to-end request latency (ms), from request send to stream completion.
- **TPOT**: Time Per Output Token (ms/tok) = `(E2E - TTFT) / (output_tokens - 1)`.
- **ITL**: Inter-Token Latency (ms), distribution of time gaps between consecutive emitted token chunks (`t[i] - t[i-1]`).
- **Prefill tok/s**: `prompt_tokens / (TTFT / 1000)`.
- **Decode tok/s**: `1000 / TPOT` = `(output_tokens - 1) / ((E2E - TTFT) / 1000)`.
