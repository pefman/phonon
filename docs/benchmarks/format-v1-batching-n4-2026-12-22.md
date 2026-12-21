# Benchmark log — format-v1-batching-n4-2026-12-22

> **Suite:** `extended` · **Wall time:** 1m 43.0s (103.0 s) · **KV cache:** `nvfp4` · **Context:** `16384` · **Max running:** `4` · **Decoding:** greedy (`temperature=0`, `seed=42`)

## Hardware snapshot

| Field | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 5080 (16303 MiB) |
| Driver / CUDA | 620.85.02 / 13.5 |
| PCIe (max) | Gen5 x16 |
| CPU | Intel(R) Core(TM) i7-14700K (28 threads) |
| Host memory | 62.5 GiB DDR4 (3200 MT/s) |
| Recorded | 2026-12-21 23:48 UTC |

## Headline metrics (standard suite)

| Workload | Prompt tok | Gen tok | Prefill tok/s (med, min–max, ±σ) | Decode tok/s (med, min–max, ±σ) | TTFT p50 / p99 (ms) | ITL p50 / p99 (ms) |
|---|---:|---:|---|---|---|---|

## System stats

| Metric | Value |
|---|---|
| Load → first token | 8622.6 ms (8.62 s) |
| Cold vs warm first decode | cold 54.45 tok/s vs warm 0.00 tok/s |
| VRAM high-water | 14786 MiB (14.44 GiB) |
| RAM high-water (process / host) | 38.94 GiB / 26.09 GiB |
| Expert residency | `tiering: VRAM 4228/10240 (6.97 GiB, reserve 1.00 GiB) | RAM 6012/10240 (9.91 GiB pinned) | SSD 0/10240 | ngram=ram` |
| Expert cache hit rate | `not exposed by server` |


## Extended suite


### Server concurrency (`chat-1k/256`)

| Concurrency | Requests | Agg output tok/s | Per-user decode med (tok/s) | TTFT p50 / p99 (ms) | E2E p99 (ms) |
|---:|---:|---:|---:|---:|---:|
| 1 | 5 | 64.57 | 73.65 | 479.0 / 515.0 | 4044.1 |
| 2 | 10 | 91.18 | 53.78 | 926.6 / 1207.6 | 5836.6 |
| 4 | 20 | 120.93 | 34.40 | 1115.2 / 2558.1 | 9963.2 |

## Metric definitions

- **TTFT**: Time to First Token (ms), from HTTP request send to the first SSE chunk with non-empty content.
- **E2E latency**: End-to-end request latency (ms), from request send to stream completion.
- **TPOT**: Time Per Output Token (ms/tok) = `(E2E - TTFT) / (output_tokens - 1)`.
- **ITL**: Inter-Token Latency (ms), distribution of time gaps between consecutive emitted token chunks (`t[i] - t[i-1]`).
- **Prefill tok/s**: `prompt_tokens / (TTFT / 1000)`.
- **Decode tok/s**: `1000 / TPOT` = `(output_tokens - 1) / ((E2E - TTFT) / 1000)`.
