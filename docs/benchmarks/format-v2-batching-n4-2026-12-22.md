# Benchmark log — format-v2-batching-n4-2026-12-22

> **Suite:** `extended` · **Wall time:** 1m 23.5s (83.5 s) · **KV cache:** `nvfp4` · **Context:** `16384` · **Max running:** `4` · **Decoding:** greedy (`temperature=0`, `seed=42`)

## Hardware snapshot

| Field | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 5080 (16303 MiB) |
| Driver / CUDA | 620.85.02 / 13.5 |
| PCIe (max) | Gen5 x16 |
| CPU | Intel(R) Core(TM) i7-14700K (28 threads) |
| Host memory | 62.5 GiB DDR4 (3200 MT/s) |
| Recorded | 2026-12-21 23:49 UTC |

## Headline metrics (standard suite)

| Workload | Prompt tok | Gen tok | Prefill tok/s (med, min–max, ±σ) | Decode tok/s (med, min–max, ±σ) | TTFT p50 / p99 (ms) | ITL p50 / p99 (ms) |
|---|---:|---:|---|---|---|---|

## System stats

| Metric | Value |
|---|---|
| Load → first token | 10791.0 ms (10.79 s) |
| Cold vs warm first decode | cold 75.34 tok/s vs warm 0.00 tok/s |
| VRAM high-water | 15214 MiB (14.86 GiB) |
| RAM high-water (process / host) | 35.86 GiB / 25.53 GiB |
| Expert residency | `tiering: VRAM 5266/10240 (8.68 GiB, reserve 1.00 GiB) | RAM 4974/10240 (8.20 GiB pinned) | SSD 0/10240 | ngram=ram` |
| Expert cache hit rate | `not exposed by server` |


## Extended suite


### Server concurrency (`chat-1k/256`)

| Concurrency | Requests | Agg output tok/s | Per-user decode med (tok/s) | TTFT p50 / p99 (ms) | E2E p99 (ms) |
|---:|---:|---:|---:|---:|---:|
| 1 | 5 | 92.72 | 109.06 | 424.9 / 432.6 | 2871.1 |
| 2 | 10 | 125.43 | 75.11 | 726.3 / 953.5 | 4193.8 |
| 4 | 20 | 146.89 | 41.69 | 893.0 / 2039.8 | 8151.7 |

## Metric definitions

- **TTFT**: Time to First Token (ms), from HTTP request send to the first SSE chunk with non-empty content.
- **E2E latency**: End-to-end request latency (ms), from request send to stream completion.
- **TPOT**: Time Per Output Token (ms/tok) = `(E2E - TTFT) / (output_tokens - 1)`.
- **ITL**: Inter-Token Latency (ms), distribution of time gaps between consecutive emitted token chunks (`t[i] - t[i-1]`).
- **Prefill tok/s**: `prompt_tokens / (TTFT / 1000)`.
- **Decode tok/s**: `1000 / TPOT` = `(output_tokens - 1) / ((E2E - TTFT) / 1000)`.
