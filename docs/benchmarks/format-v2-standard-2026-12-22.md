# Benchmark log — format-v2-standard-2026-12-22

> **Suite:** `standard` · **Wall time:** 2m 5.1s (125.1 s) · **KV cache:** `nvfp4` · **Context:** `16384` · **Max running:** `1` · **Decoding:** greedy (`temperature=0`, `seed=42`)

## Hardware snapshot

| Field | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 5080 (16303 MiB) |
| Driver / CUDA | 620.85.02 / 13.5 |
| PCIe (max) | Gen5 x16 |
| CPU | Intel(R) Core(TM) i7-14700K (28 threads) |
| Host memory | 62.5 GiB DDR4 (3200 MT/s) |
| Recorded | 2026-12-21 23:46 UTC |

## Headline metrics (standard suite)

| Workload | Prompt tok | Gen tok | Prefill tok/s (med, min–max, ±σ) | Decode tok/s (med, min–max, ±σ) | TTFT p50 / p99 (ms) | ITL p50 / p99 (ms) |
|---|---:|---:|---|---|---|---|
| `pp512` | 512 | 1 | **1754.5** (1614.4–1766.2, ±63.7) | — | 291.8 / 316.2 | — |
| `tg128` | 62 | 128 | **602.7** (571.2–603.3, ±14.1) | **117.33** (116.77–117.53, ±0.30) | 102.9 / 108.3 | 8.49 / 9.56 |
| `pp2048` | 2048 | 1 | **3204.4** (3035.0–3260.7, ±89.9) | — | 639.1 / 673.9 | — |
| `pp8192` | 8192 | 1 | **3362.9** (3329.2–3380.8, ±26.2) | — | 2436.0 / 2460.1 | — |
| `tg128@d8192` | 8192 | 128 | **3437.9** (3396.1–3466.2, ±35.3) | **102.75** (97.36–115.86, ±9.52) | 2382.8 / 2411.6 | 9.52 / 13.44 |
| `chat-1k/256` | 1024 | 256 | **2695.9** (1839.0–2733.8, ±279.9) | **111.32** (102.89–113.59, ±3.03) | 379.8 / 545.4 | 8.94 / 13.57 |

## Server latency percentiles (`chat-1k/256`, streaming)

| Metric | p50 (ms) | p90 (ms) | p99 (ms) | Mean (ms) |
|---|---:|---:|---:|---:|
| TTFT | 379.84 | 442.89 | 545.42 | 403.94 |
| TPOT | 8.98 | 9.21 | 9.67 | 9.04 |
| ITL (per-gap) | 8.94 | 9.85 | 13.57 | 9.04 |
| E2E latency | 2676.8 | 2823.4 | 2851.9 | 2709.6 |

## System stats

| Metric | Value |
|---|---|
| Load → first token | 27433.8 ms (27.43 s) |
| Cold vs warm first decode | cold 73.22 tok/s vs warm 117.33 tok/s |
| VRAM high-water | 15055 MiB (14.70 GiB) |
| RAM high-water (process / host) | 35.99 GiB / 25.78 GiB |
| Expert residency | `tiering: VRAM 5436/10240 (8.96 GiB, reserve 1.00 GiB) | RAM 4804/10240 (7.92 GiB pinned) | SSD 0/10240 | ngram=ram` |
| Expert cache hit rate | `not exposed by server` |


## Legacy golden continuity (3 prompts, 64 tok each, 3 warmups + median of 5)

- **Prefill:** 348.79 tok/s (min–max 346.56–353.07)
- **Decode:** 120.67 tok/s (min–max 120.04–120.91)
- **Mean TTFT:** 91.7 ms

| Prompt | Prompt tok | Gen tok | Median TTFT (ms) | Median decode (tok/s) |
|---|---:|---:|---:|---:|
| prompt 0 | 34 | 64 | 91.5 | 119.87 |
| prompt 1 | 28 | 64 | 83.5 | 123.13 |
| prompt 2 | 34 | 64 | 100.2 | 121.44 |

## Metric definitions

- **TTFT**: Time to First Token (ms), from HTTP request send to the first SSE chunk with non-empty content.
- **E2E latency**: End-to-end request latency (ms), from request send to stream completion.
- **TPOT**: Time Per Output Token (ms/tok) = `(E2E - TTFT) / (output_tokens - 1)`.
- **ITL**: Inter-Token Latency (ms), distribution of time gaps between consecutive emitted token chunks (`t[i] - t[i-1]`).
- **Prefill tok/s**: `prompt_tokens / (TTFT / 1000)`.
- **Decode tok/s**: `1000 / TPOT` = `(output_tokens - 1) / ((E2E - TTFT) / 1000)`.
