# Benchmark log — format-v1-standard-2026-12-22

> **Suite:** `standard` · **Wall time:** 2m 13.5s (133.5 s) · **KV cache:** `nvfp4` · **Context:** `16384` · **Max running:** `1` · **Decoding:** greedy (`temperature=0`, `seed=42`)

## Hardware snapshot

| Field | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 5080 (16303 MiB) |
| Driver / CUDA | 620.85.02 / 13.5 |
| PCIe (max) | Gen5 x16 |
| CPU | Intel(R) Core(TM) i7-14700K (28 threads) |
| Host memory | 62.5 GiB DDR4 (3200 MT/s) |
| Recorded | 2026-12-21 23:43 UTC |

## Headline metrics (standard suite)

| Workload | Prompt tok | Gen tok | Prefill tok/s (med, min–max, ±σ) | Decode tok/s (med, min–max, ±σ) | TTFT p50 / p99 (ms) | ITL p50 / p99 (ms) |
|---|---:|---:|---|---|---|---|
| `pp512` | 512 | 1 | **1483.6** (1435.6–1492.0, ±23.4) | — | 345.1 / 356.2 | — |
| `tg128` | 62 | 128 | **442.1** (438.3–444.9, ±2.7) | **76.65** (76.44–76.81, ±0.14) | 140.3 / 141.4 | 12.99 / 15.19 |
| `pp2048` | 2048 | 1 | **2995.9** (2932.1–3009.3, ±31.6) | — | 683.6 / 697.9 | — |
| `pp8192` | 8192 | 1 | **2999.1** (2992.7–3017.1, ±12.6) | — | 2731.5 / 2737.2 | — |
| `tg128@d8192` | 8192 | 128 | **2975.8** (2969.7–2992.1, ±11.6) | **71.96** (71.69–73.15, ±0.78) | 2752.9 / 2758.4 | 13.69 / 20.47 |
| `chat-1k/256` | 1024 | 256 | **2241.8** (2208.7–2261.8, ±16.3) | **75.73** (74.88–76.72, ±0.68) | 456.8 / 463.4 | 13.07 / 19.83 |

## Server latency percentiles (`chat-1k/256`, streaming)

| Metric | p50 (ms) | p90 (ms) | p99 (ms) | Mean (ms) |
|---|---:|---:|---:|---:|
| TTFT | 456.77 | 461.67 | 463.42 | 457.22 |
| TPOT | 13.20 | 13.35 | 13.36 | 13.21 |
| ITL (per-gap) | 13.07 | 14.04 | 19.83 | 13.21 |
| E2E latency | 3823.5 | 3861.4 | 3868.5 | 3827.1 |

## System stats

| Metric | Value |
|---|---|
| Load → first token | 9964.5 ms (9.96 s) |
| Cold vs warm first decode | cold 52.07 tok/s vs warm 76.65 tok/s |
| VRAM high-water | 14842 MiB (14.49 GiB) |
| RAM high-water (process / host) | 38.67 GiB / 26.00 GiB |
| Expert residency | `tiering: VRAM 4530/10240 (7.47 GiB, reserve 1.00 GiB) | RAM 5710/10240 (9.41 GiB pinned) | SSD 0/10240 | ngram=ram` |
| Expert cache hit rate | `not exposed by server` |


## Legacy golden continuity (3 prompts, 64 tok each, 3 warmups + median of 5)

- **Prefill:** 284.74 tok/s (min–max 279.29–285.89)
- **Decode:** 79.17 tok/s (min–max 79.16–79.53)
- **Mean TTFT:** 112.4 ms

| Prompt | Prompt tok | Gen tok | Median TTFT (ms) | Median decode (tok/s) |
|---|---:|---:|---:|---:|
| prompt 0 | 34 | 64 | 112.0 | 79.45 |
| prompt 1 | 28 | 64 | 103.2 | 79.01 |
| prompt 2 | 34 | 64 | 121.6 | 78.53 |

## Metric definitions

- **TTFT**: Time to First Token (ms), from HTTP request send to the first SSE chunk with non-empty content.
- **E2E latency**: End-to-end request latency (ms), from request send to stream completion.
- **TPOT**: Time Per Output Token (ms/tok) = `(E2E - TTFT) / (output_tokens - 1)`.
- **ITL**: Inter-Token Latency (ms), distribution of time gaps between consecutive emitted token chunks (`t[i] - t[i-1]`).
- **Prefill tok/s**: `prompt_tokens / (TTFT / 1000)`.
- **Decode tok/s**: `1000 / TPOT` = `(output_tokens - 1) / ((E2E - TTFT) / 1000)`.
