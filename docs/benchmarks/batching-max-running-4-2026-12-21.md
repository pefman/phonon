# Benchmark log — batching-max-running-4-2026-12-21

> **Suite:** `extended` · **Wall time:** 1m 47.2s (107.2 s) · **KV cache:** `nvfp4` · **Context:** `16384` · **Max running:** `4` · **Decoding:** greedy (`temperature=0`, `seed=42`)

## Hardware snapshot

| Field | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 5080 (16303 MiB) |
| Driver / CUDA | 620.85.02 / 13.5 |
| PCIe (max) | Gen5 x16 |
| CPU | Intel(R) Core(TM) i7-14700K (28 threads) |
| Host memory | 62.5 GiB DDR4 (3200 MT/s) |
| Recorded | 2026-12-21 21:11 UTC |

## Headline metrics (standard suite)

| Workload | Prompt tok | Gen tok | Prefill tok/s (med, min–max, ±σ) | Decode tok/s (med, min–max, ±σ) | TTFT p50 / p99 (ms) | ITL p50 / p99 (ms) |
|---|---:|---:|---|---|---|---|

## System stats

| Metric | Value |
|---|---|
| Load → first token | 8150.3 ms (8.15 s) |
| Cold vs warm first decode | cold 52.86 tok/s vs warm 0.00 tok/s |
| VRAM high-water | 15074 MiB (14.72 GiB) |
| RAM high-water (process / host) | 38.94 GiB / 27.67 GiB |
| Expert residency | `tiering: VRAM 3926/10240 (6.47 GiB, reserve 1.00 GiB) | RAM 6314/10240 (10.41 GiB pinned) | SSD 0/10240 | ngram=ram` |
| Expert cache hit rate | `not exposed by server` |


## Extended suite


### Server concurrency (`chat-1k/256`)

| Concurrency | Requests | Agg output tok/s | Per-user decode med (tok/s) | TTFT p50 / p99 (ms) | E2E p99 (ms) |
|---:|---:|---:|---:|---:|---:|
| 1 | 5 | 59.06 | 65.91 | 544.4 / 641.5 | 4540.2 |
| 2 | 10 | 87.84 | 52.22 | 984.4 / 1321.2 | 6071.9 |
| 4 | 20 | 115.76 | 32.98 | 1175.9 / 2796.0 | 10604.1 |

## Metric definitions

- **TTFT**: Time to First Token (ms), from HTTP request send to the first SSE chunk with non-empty content.
- **E2E latency**: End-to-end request latency (ms), from request send to stream completion.
- **TPOT**: Time Per Output Token (ms/tok) = `(E2E - TTFT) / (output_tokens - 1)`.
- **ITL**: Inter-Token Latency (ms), distribution of time gaps between consecutive emitted token chunks (`t[i] - t[i-1]`).
- **Prefill tok/s**: `prompt_tokens / (TTFT / 1000)`.
- **Decode tok/s**: `1000 / TPOT` = `(output_tokens - 1) / ((E2E - TTFT) / 1000)`.
