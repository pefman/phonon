# Benchmark log — post-cleanup-2026-12-22

> **Suite:** `standard` · **Wall time:** 1m 47.9s (107.9 s) · **KV cache:** `nvfp4` · **Context:** `16384` · **Max running:** `1` · **Decoding:** greedy (`temperature=0`, `seed=42`)

## Hardware snapshot

| Field | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 5080 (16303 MiB) |
| Driver / CUDA | 620.85.02 / 13.5 |
| PCIe (max) | Gen5 x16 |
| CPU | Intel(R) Core(TM) i7-14700K (28 threads) |
| Host memory | 62.5 GiB DDR4 (3200 MT/s) |
| Recorded | 2026-12-22 08:30 UTC |

## Headline metrics (standard suite)

| Workload | Prompt tok | Gen tok | Prefill tok/s (med, min–max, ±σ) | Decode tok/s (med, min–max, ±σ) | TTFT p50 / p99 (ms) | ITL p50 / p99 (ms) |
|---|---:|---:|---|---|---|---|
| `pp512` | 512 | 1 | **1678.3** (1669.0–1699.1, ±11.7) | — | 305.1 / 306.7 | — |
| `tg128` | 62 | 128 | **538.7** (526.9–542.6, ±5.9) | **121.47** (121.22–121.88, ±0.26) | 115.1 / 117.6 | 8.19 / 22.94 |
| `pp2048` | 2048 | 1 | **3340.2** (3302.8–3410.8, ±40.9) | — | 613.1 / 619.9 | — |
| `pp8192` | 8192 | 1 | **3318.5** (3292.0–3324.1, ±17.2) | — | 2468.6 / 2488.1 | — |
| `tg128@d8192` | 8192 | 128 | **3332.7** (3310.2–3333.1, ±13.1) | **104.66** (102.80–105.55, ±1.40) | 2458.0 / 2474.4 | 9.42 / 26.23 |
| `chat-1k/256` | 1024 | 256 | **2635.5** (2526.9–2688.5, ±47.9) | **109.14** (106.82–110.31, ±1.06) | 388.5 / 404.8 | 8.87 / 23.55 |

## Server latency percentiles (`chat-1k/256`, streaming)

| Metric | p50 (ms) | p90 (ms) | p99 (ms) | Mean (ms) |
|---|---:|---:|---:|---:|
| TTFT | 388.54 | 400.94 | 404.81 | 390.58 |
| TPOT | 9.16 | 9.29 | 9.35 | 9.19 |
| ITL (per-gap) | 8.87 | 9.77 | 23.55 | 9.19 |
| E2E latency | 2725.1 | 2758.6 | 2789.1 | 2733.5 |

## System stats

| Metric | Value |
|---|---|
| Load → first token | 8222.0 ms (8.22 s) |
| Cold vs warm first decode | cold 78.54 tok/s vs warm 121.47 tok/s |
| VRAM high-water | 15173 MiB (14.82 GiB) |
| RAM high-water (process / host) | 37.80 GiB / 26.14 GiB |
| Expert residency | `tiering: VRAM 5285/10240 (8.71 GiB, reserve 1.00 GiB) | RAM 4955/10240 (8.17 GiB pinned) | SSD 0/10240 | ngram=ram` |
| Expert cache hit rate | `not exposed by server` |


## Legacy golden continuity (3 prompts, 64 tok each, 3 warmups + median of 5)

- **Prefill:** 354.57 tok/s (min–max 350.03–359.24)
- **Decode:** 157.68 tok/s (min–max 157.56–157.82)
- **Mean TTFT:** 90.2 ms

| Prompt | Prompt tok | Gen tok | Median TTFT (ms) | Median decode (tok/s) |
|---|---:|---:|---:|---:|
| prompt 0 | 34 | 64 | 91.2 | 146.91 |
| prompt 1 | 28 | 64 | 81.3 | 208.99 |
| prompt 2 | 34 | 64 | 97.9 | 167.43 |

## Metric definitions

- **TTFT**: Time to First Token (ms), from HTTP request send to the first SSE chunk with non-empty content.
- **E2E latency**: End-to-end request latency (ms), from request send to stream completion.
- **TPOT**: Time Per Output Token (ms/tok) = `(E2E - TTFT) / (output_tokens - 1)`.
- **ITL**: Inter-Token Latency (ms), distribution of time gaps between consecutive emitted token chunks (`t[i] - t[i-1]`).
- **Prefill tok/s**: `prompt_tokens / (TTFT / 1000)`.
- **Decode tok/s**: `1000 / TPOT` = `(output_tokens - 1) / ((E2E - TTFT) / 1000)`.
