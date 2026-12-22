# Benchmark log — dflash2-off-standard-2026-12-22

> **Suite:** `standard` · **Wall time:** 1m 45.2s (105.2 s) · **KV cache:** `nvfp4` · **Context:** `16384` · **Max running:** `1` · **Decoding:** greedy (`temperature=0`, `seed=42`)

## Hardware snapshot

| Field | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 5080 (16303 MiB) |
| Driver / CUDA | 620.85.02 / 13.5 |
| PCIe (max) | Gen5 x16 |
| CPU | Intel(R) Core(TM) i7-14700K (28 threads) |
| Host memory | 62.5 GiB DDR4 (3200 MT/s) |
| Recorded | 2026-12-22 00:40 UTC |

## Headline metrics (standard suite)

| Workload | Prompt tok | Gen tok | Prefill tok/s (med, min–max, ±σ) | Decode tok/s (med, min–max, ±σ) | TTFT p50 / p99 (ms) | ITL p50 / p99 (ms) |
|---|---:|---:|---|---|---|---|
| `pp512` | 512 | 1 | **1707.3** (1344.0–1727.5, ±162.5) | — | 299.9 / 378.1 | — |
| `tg128` | 62 | 128 | **460.5** (416.8–519.2, ±37.9) | **116.40** (115.95–117.38, ±0.54) | 134.6 / 148.4 | 8.55 / 9.77 |
| `pp2048` | 2048 | 1 | **3458.0** (3354.0–3472.3, ±48.1) | — | 592.3 / 610.0 | — |
| `pp8192` | 8192 | 1 | **3362.4** (3327.9–3363.7, ±20.3) | — | 2436.4 / 2461.1 | — |
| `tg128@d8192` | 8192 | 128 | **3420.3** (3400.4–3429.6, ±14.9) | **113.01** (109.96–114.74, ±2.42) | 2395.1 / 2408.9 | 8.60 / 12.05 |
| `chat-1k/256` | 1024 | 256 | **2707.1** (2610.0–2731.3, ±43.9) | **114.74** (113.17–116.19, ±0.92) | 378.3 / 392.3 | 8.45 / 15.45 |

## Server latency percentiles (`chat-1k/256`, streaming)

| Metric | p50 (ms) | p90 (ms) | p99 (ms) | Mean (ms) |
|---|---:|---:|---:|---:|
| TTFT | 378.26 | 392.13 | 392.32 | 380.96 |
| TPOT | 8.72 | 8.81 | 8.83 | 8.73 |
| ITL (per-gap) | 8.45 | 9.56 | 15.45 | 8.73 |
| E2E latency | 2606.9 | 2628.8 | 2633.8 | 2606.1 |

## System stats

| Metric | Value |
|---|---|
| Load → first token | 7685.3 ms (7.69 s) |
| Cold vs warm first decode | cold 77.84 tok/s vs warm 116.40 tok/s |
| VRAM high-water | 15011 MiB (14.66 GiB) |
| RAM high-water (process / host) | 36.83 GiB / 26.89 GiB |
| Expert residency | `tiering: VRAM 5436/10240 (8.96 GiB, reserve 1.00 GiB) | RAM 4804/10240 (7.92 GiB pinned) | SSD 0/10240 | ngram=ram` |
| Expert cache hit rate | `not exposed by server` |


## Legacy golden continuity (3 prompts, 64 tok each, 3 warmups + median of 5)

- **Prefill:** 344.07 tok/s (min–max 343.34–345.42)
- **Decode:** 120.18 tok/s (min–max 119.89–120.55)
- **Mean TTFT:** 93.0 ms

| Prompt | Prompt tok | Gen tok | Median TTFT (ms) | Median decode (tok/s) |
|---|---:|---:|---:|---:|
| prompt 0 | 34 | 64 | 92.6 | 119.39 |
| prompt 1 | 28 | 64 | 85.9 | 122.65 |
| prompt 2 | 34 | 64 | 100.1 | 121.73 |

## Metric definitions

- **TTFT**: Time to First Token (ms), from HTTP request send to the first SSE chunk with non-empty content.
- **E2E latency**: End-to-end request latency (ms), from request send to stream completion.
- **TPOT**: Time Per Output Token (ms/tok) = `(E2E - TTFT) / (output_tokens - 1)`.
- **ITL**: Inter-Token Latency (ms), distribution of time gaps between consecutive emitted token chunks (`t[i] - t[i-1]`).
- **Prefill tok/s**: `prompt_tokens / (TTFT / 1000)`.
- **Decode tok/s**: `1000 / TPOT` = `(output_tokens - 1) / ((E2E - TTFT) / 1000)`.
