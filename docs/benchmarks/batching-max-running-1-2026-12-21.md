# Benchmark log — batching-max-running-1-2026-12-21

> **Suite:** `extended` · **Wall time:** 2m 50.4s (170.4 s) · **KV cache:** `nvfp4` · **Context:** `16384` · **Max running:** `1` · **Decoding:** greedy (`temperature=0`, `seed=42`)

## Hardware snapshot

| Field | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 5080 (16303 MiB) |
| Driver / CUDA | 620.85.02 / 13.5 |
| PCIe (max) | Gen5 x16 |
| CPU | Intel(R) Core(TM) i7-14700K (28 threads) |
| Host memory | 62.5 GiB DDR4 (3200 MT/s) |
| Recorded | 2026-12-21 21:06 UTC |

## Headline metrics (standard suite)

| Workload | Prompt tok | Gen tok | Prefill tok/s (med, min–max, ±σ) | Decode tok/s (med, min–max, ±σ) | TTFT p50 / p99 (ms) | ITL p50 / p99 (ms) |
|---|---:|---:|---|---|---|---|

## System stats

| Metric | Value |
|---|---|
| Load → first token | 8592.9 ms (8.59 s) |
| Cold vs warm first decode | cold 48.41 tok/s vs warm 0.00 tok/s |
| VRAM high-water | 15193 MiB (14.84 GiB) |
| RAM high-water (process / host) | 39.00 GiB / 28.36 GiB |
| Expert residency | `tiering: VRAM 4127/10240 (6.80 GiB, reserve 1.00 GiB) | RAM 6113/10240 (10.07 GiB pinned) | SSD 0/10240 | ngram=ram` |
| Expert cache hit rate | `not exposed by server` |


## Extended suite


### Server concurrency (`chat-1k/256`)

| Concurrency | Requests | Agg output tok/s | Per-user decode med (tok/s) | TTFT p50 / p99 (ms) | E2E p99 (ms) |
|---:|---:|---:|---:|---:|---:|
| 1 | 5 | 54.92 | 62.11 | 567.8 / 594.5 | 4706.5 |
| 2 | 10 | 56.21 | 63.25 | 5125.4 / 5198.1 | 9264.9 |
| 4 | 20 | 57.66 | 63.75 | 14176.5 / 14480.9 | 18517.0 |

## Metric definitions

- **TTFT**: Time to First Token (ms), from HTTP request send to the first SSE chunk with non-empty content.
- **E2E latency**: End-to-end request latency (ms), from request send to stream completion.
- **TPOT**: Time Per Output Token (ms/tok) = `(E2E - TTFT) / (output_tokens - 1)`.
- **ITL**: Inter-Token Latency (ms), distribution of time gaps between consecutive emitted token chunks (`t[i] - t[i-1]`).
- **Prefill tok/s**: `prompt_tokens / (TTFT / 1000)`.
- **Decode tok/s**: `1000 / TPOT` = `(output_tokens - 1) / ((E2E - TTFT) / 1000)`.
