# Benchmark log — mtp-removed-default-2026-12-22

> **Suite:** `standard` · **Wall time:** 1m 47.2s (107.2 s) · **KV cache:** `nvfp4` · **Context:** `16384` · **Max running:** `1` · **Decoding:** greedy (`temperature=0`, `seed=42`)

## Hardware snapshot

| Field | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 5080 (16303 MiB) |
| Driver / CUDA | 620.85.02 / 13.5 |
| PCIe (max) | Gen5 x16 |
| CPU | Intel(R) Core(TM) i7-14700K (28 threads) |
| Host memory | 62.5 GiB DDR4 (3200 MT/s) |
| Recorded | 2026-12-22 01:35 UTC |

## Headline metrics (standard suite)

| Workload | Prompt tok | Gen tok | Prefill tok/s (med, min–max, ±σ) | Decode tok/s (med, min–max, ±σ) | TTFT p50 / p99 (ms) | ITL p50 / p99 (ms) |
|---|---:|---:|---|---|---|---|
| `pp512` | 512 | 1 | **1688.1** (1672.5–1699.8, ±9.8) | — | 303.3 / 306.0 | — |
| `tg128` | 62 | 128 | **542.3** (460.1–547.2, ±37.3) | **121.01** (120.62–121.14, ±0.21) | 114.3 / 134.0 | 8.24 / 23.09 |
| `pp2048` | 2048 | 1 | **3407.4** (3382.5–3412.8, ±12.5) | — | 601.1 / 605.4 | — |
| `pp8192` | 8192 | 1 | **3324.5** (3313.2–3336.1, ±11.4) | — | 2464.1 / 2472.4 | — |
| `tg128@d8192` | 8192 | 128 | **3357.8** (3297.4–3358.5, ±35.1) | **106.20** (103.22–107.73, ±2.29) | 2439.7 / 2483.5 | 9.13 / 24.45 |
| `chat-1k/256` | 1024 | 256 | **2632.4** (2510.5–2670.7, ±42.7) | **108.88** (107.10–110.66, ±1.10) | 389.0 / 406.5 | 8.85 / 23.92 |

## Server latency percentiles (`chat-1k/256`, streaming)

| Metric | p50 (ms) | p90 (ms) | p99 (ms) | Mean (ms) |
|---|---:|---:|---:|---:|
| TTFT | 389.00 | 393.83 | 406.48 | 390.62 |
| TPOT | 9.18 | 9.29 | 9.33 | 9.19 |
| ITL (per-gap) | 8.85 | 9.80 | 23.92 | 9.19 |
| E2E latency | 2729.7 | 2770.5 | 2773.3 | 2734.9 |

## System stats

| Metric | Value |
|---|---|
| Load → first token | 7961.8 ms (7.96 s) |
| Cold vs warm first decode | cold 81.82 tok/s vs warm 121.01 tok/s |
| VRAM high-water | 15167 MiB (14.81 GiB) |
| RAM high-water (process / host) | 37.80 GiB / 26.75 GiB |
| Expert residency | `tiering: VRAM 5285/10240 (8.71 GiB, reserve 1.00 GiB) | RAM 4955/10240 (8.17 GiB pinned) | SSD 0/10240 | ngram=ram` |
| Expert cache hit rate | `not exposed by server` |


## Legacy golden continuity (3 prompts, 64 tok each, 3 warmups + median of 5)

- **Prefill:** 360.71 tok/s (min–max 358.17–365.31)
- **Decode:** 157.50 tok/s (min–max 157.40–157.76)
- **Mean TTFT:** 88.7 ms

| Prompt | Prompt tok | Gen tok | Median TTFT (ms) | Median decode (tok/s) |
|---|---:|---:|---:|---:|
| prompt 0 | 34 | 64 | 88.5 | 146.84 |
| prompt 1 | 28 | 64 | 80.8 | 209.08 |
| prompt 2 | 34 | 64 | 96.6 | 166.95 |

## Metric definitions

- **TTFT**: Time to First Token (ms), from HTTP request send to the first SSE chunk with non-empty content.
- **E2E latency**: End-to-end request latency (ms), from request send to stream completion.
- **TPOT**: Time Per Output Token (ms/tok) = `(E2E - TTFT) / (output_tokens - 1)`.
- **ITL**: Inter-Token Latency (ms), distribution of time gaps between consecutive emitted token chunks (`t[i] - t[i-1]`).
- **Prefill tok/s**: `prompt_tokens / (TTFT / 1000)`.
- **Decode tok/s**: `1000 / TPOT` = `(output_tokens - 1) / ((E2E - TTFT) / 1000)`.
