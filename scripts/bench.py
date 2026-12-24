#!/usr/bin/env python3
"""Phonon standard and extended benchmark suite runner.

Works with both the unified CLI (`phonon serve` / `phonon run`, v1.2.0+) and the
legacy v1.0.0 CLI (`phonon-server` / `phonon --model ... run`).

Outputs both JSON (<out>/<label>.json) and public-safe Markdown (<out>/<label>.md).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import http.client

import json
import math
import os
import random
import re
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hwinfo  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent

GOLDEN_PROMPTS = [
    ("prompt 0", "Explain in one sentence what a phonon is.", 64),
    ("prompt 1", "The capital of France is", 64),
    ("prompt 2", "List the first five prime numbers, one per line.", 64),
]

CORPUS_PARAGRAPHS = [
    (
        "In a Mixture-of-Experts transformer, each token routes to a small subset of "
        "feed-forward experts while dense attention and mixing layers run on every token. "
        "Keeping expert weights quantized in NVFP4 with per-16-element E4M3 scales reduces "
        "memory footprint and PCIe transfer volume by nearly fourfold compared to BF16."
    ),
    (
        "Modern GPU memory hierarchies separate high-bandwidth device memory from host DRAM "
        "connected over PCIe. When active expert weights fit in a per-layer VRAM cache and "
        "cold experts reside in pinned host memory, steady-state decode latency depends on "
        "both kernel launch efficiency and cache hit rate."
    ),
    (
        "During prefill, attention scales quadratically with sequence length unless tiled "
        "kernels keep intermediate blocks in on-chip SRAM. Chunked prefill bounds peak "
        "activation memory while allowing matrix multiplications to saturate tensor cores."
    ),
    (
        "Reproducible inference benchmarks separate prompt processing from token generation, "
        "fix prompt lengths by exact token count, use greedy decoding with a fixed seed, "
        "and report medians alongside spread and tail latency percentiles."
    ),
]

TG_INSTRUCTION = (
    "Write a long, detailed, continuous technical essay explaining how GPU memory "
    "hierarchies, caches, tensor cores, and quantization interact during transformer "
    "inference. Use full paragraphs and do not stop early."
)


def percentile(values: list[float], p: float) -> float:
    """Linear-interpolated percentile (0..100)."""
    if not values:
        return 0.0
    xs = sorted(values)
    if len(xs) == 1:
        return xs[0]
    k = (len(xs) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return xs[int(k)]
    return xs[f] + (xs[c] - xs[f]) * (k - f)


def summarize_throughput(values: list[float]) -> dict[str, float]:
    if not values:
        return {"median": 0.0, "mean": 0.0, "min": 0.0, "max": 0.0, "stddev": 0.0, "cv_pct": 0.0}
    med = statistics.median(values)
    mean = statistics.fmean(values)
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    cv = (sd / mean * 100.0) if mean > 0 else 0.0
    return {
        "median": round(med, 3),
        "mean": round(mean, 3),
        "min": round(min(values), 3),
        "max": round(max(values), 3),
        "stddev": round(sd, 3),
        "cv_pct": round(cv, 2),
    }


def summarize_latency(values: list[float]) -> dict[str, float]:
    if not values:
        return {"p50": 0.0, "p90": 0.0, "p99": 0.0, "mean": 0.0, "min": 0.0, "max": 0.0}
    return {
        "p50": round(percentile(values, 50), 3),
        "p90": round(percentile(values, 90), 3),
        "p99": round(percentile(values, 99), 3),
        "mean": round(statistics.fmean(values), 3),
        "min": round(min(values), 3),
        "max": round(max(values), 3),
    }


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def detect_cli_style(bin_path: Path, server_bin: Path | None) -> tuple[str, Path, Path | None]:
    """Detect whether bin_path is unified (`phonon serve`) or legacy (`phonon-server`)."""
    if server_bin is not None:
        s_name = server_bin.name
        if "server" in s_name:
            return ("legacy", server_bin, bin_path if bin_path != server_bin else None)
        return ("unified", server_bin, bin_path)

    if "server" in bin_path.name:
        sibling = bin_path.with_name("phonon")
        return ("legacy", bin_path, sibling if sibling.is_file() else None)

    try:
        out = subprocess.run(
            [str(bin_path), "--help"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        help_text = (out.stdout or "") + "\n" + (out.stderr or "")
    except Exception:
        help_text = ""

    if re.search(r"\bserve\b", help_text):
        return ("unified", bin_path, bin_path)

    sibling_srv = bin_path.with_name("phonon-server")
    if sibling_srv.is_file():
        return ("legacy", sibling_srv, bin_path)
    raise RuntimeError(
        f"{bin_path} does not support `serve` and sibling `phonon-server` was not found; pass --server-bin"
    )


def server_supports_flag(server_bin: Path, style: str, flag: str) -> bool:
    """Return True when the server's --help output mentions the given flag."""
    cmd = [str(server_bin)] + (["serve"] if style == "unified" else []) + ["--help"]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=False)
    except Exception:
        return False
    return flag in ((out.stdout or "") + (out.stderr or ""))


def build_server_cmd(
    style: str,
    server_bin: Path,
    model: Path,
    tokenizer: Path | None,
    port: int,
    context: int,
    kv_cache: str,
    dflash: str | None = None,
    max_running: int = 1,
    serve_args: list[str] | None = None,
) -> list[str]:
    cmd = [str(server_bin)]
    if style == "unified":
        cmd.append("serve")
    cmd += [
        "--model", str(model),
        "--host", "127.0.0.1",
        "--port", str(port),
        "--context", str(context),
        "--kv-cache", kv_cache,
        "--thinking", "off",
    ]
    if tokenizer is not None:
        cmd += ["--tokenizer", str(tokenizer)]
    if dflash is not None:
        cmd += ["--dflash", dflash]
    if max_running > 1:
        cmd += ["--max-running", str(max_running)]
    serve_args = list(serve_args or [])
    # Benchmarks repeat identical prompts; disable prompt-prefix reuse so prefill numbers
    # measure cold prefill (pass --serve-arg=--prefix-cache --serve-arg=fast to override).
    if "--prefix-cache" not in serve_args and server_supports_flag(server_bin, style, "--prefix-cache"):
        cmd += ["--prefix-cache", "off"]
    cmd += serve_args
    return cmd


def query_vram_used_mib() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        )
        return max((int(line.strip()) for line in out.splitlines() if line.strip().isdigit()), default=0)
    except Exception:
        return 0


def query_proc_rss_hwm_gib(pid: int) -> float:
    try:
        txt = Path(f"/proc/{pid}/status").read_text()
        for key in ("VmHWM:", "VmRSS:"):
            m = re.search(rf"^{key}\s+(\d+)\s+kB", txt, re.M)
            if m:
                return round(int(m.group(1)) / (1024.0 * 1024.0), 3)
    except Exception:
        pass
    return 0.0


def query_host_ram_used_gib() -> float:
    try:
        info = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            parts = line.split()
            if len(parts) >= 2:
                info[parts[0].rstrip(":")] = int(parts[1])
        total = info.get("MemTotal", 0)
        avail = info.get("MemAvailable", 0)
        return round(max(0, total - avail) / (1024.0 * 1024.0), 3)
    except Exception:
        return 0.0


def collect_hardware_snapshot() -> dict[str, Any]:
    """Collect a public-safe hardware snapshot (no hostname, serial numbers, usernames, MACs, or paths)."""
    snap: dict[str, Any] = {
        "recorded_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "gpu": "unknown",
        "vram_mib": 0,
        "driver": "unknown",
        "cuda": "unknown",
        "pcie_max": "unknown",
        "cpu": "unknown",
        "cpu_threads": os.cpu_count() or 0,
        "ram_gib": 0.0,
        "ram_type": "RAM",
    }
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version,pcie.link.gen.max,pcie.link.width.max",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip().splitlines()[0]
        parts = [p.strip() for p in out.split(",")]
        if len(parts) >= 5:
            snap["gpu"] = parts[0]
            snap["vram_mib"] = int(parts[1])
            snap["driver"] = parts[2]
            snap["pcie_max"] = f"Gen{parts[3]} x{parts[4]}"
    except Exception:
        pass

    try:
        out = subprocess.check_output(["nvcc", "--version"], text=True, timeout=5)
        m = re.search(r"release\s+([\d.]+)", out)
        if m:
            snap["cuda"] = m.group(1)
    except Exception:
        try:
            out = subprocess.check_output(["nvidia-smi"], text=True, timeout=5)
            m = re.search(r"CUDA Version:\s*([\d.]+)", out)
            if m:
                snap["cuda"] = m.group(1)
        except Exception:
            pass

    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                snap["cpu"] = line.split(":", 1)[1].strip()
                break
    except Exception:
        pass

    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                kb = int(line.split()[1])
                snap["ram_gib"] = round(kb / (1024.0 * 1024.0), 1)
                break
    except Exception:
        pass

    # Detect DDR generation/speed without root if inxi is available.
    try:
        out = subprocess.check_output(["inxi", "-m", "-c", "0"], text=True, timeout=5, stderr=subprocess.DEVNULL)
        m_type = re.search(r"\btype:\s*(DDR[345])\b", out, re.I)
        m_spd = re.search(r"\bspeed:\s*(\d+\s*MT/s)\b", out, re.I)
        if m_type:
            snap["ram_type"] = m_type.group(1).upper() + (f" ({m_spd.group(1)})" if m_spd else "")
    except Exception:
        pass

    return snap


def make_seeded_text(target_words: int, seed: int, suffix: str = "") -> str:
    rng = random.Random(seed)
    words: list[str] = []
    paras = list(CORPUS_PARAGRAPHS)
    while len(words) < target_words:
        rng.shuffle(paras)
        for p in paras:
            words.extend(p.split())
            if len(words) >= target_words:
                break
    body = " ".join(words[:target_words])
    return f"{body}\n\n{suffix}".strip() if suffix else body


class LocalTokenizer:
    """Optional fast local token counter using Hugging Face tokenizers."""

    def __init__(self, tok_dir: Path | None):
        self.tok = None
        if tok_dir is None:
            return
        tj = tok_dir / "tokenizer.json"
        if tj.is_file():
            try:
                from tokenizers import Tokenizer  # type: ignore

                self.tok = Tokenizer.from_file(str(tj))
            except Exception:
                self.tok = None

    def count(self, text: str) -> int | None:
        if self.tok is None:
            return None
        return len(self.tok.encode(text, add_special_tokens=False).ids)


def stream_chat_request(
    port: int,
    prompt: str,
    max_tokens: int,
    seed: int = 42,
    timeout_s: float = 300.0,
    system: str | None = None,
) -> dict[str, Any]:
    """Send one streaming greedy chat completion request and measure exact timings."""
    payload = json.dumps(
        {
            "model": "qwen4-35b-a3b-nvfp4",
            "messages": ([{"role": "system", "content": system}] if system else [])
            + [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "seed": seed,
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False},
        }
    ).encode("utf-8")

    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout_s)
    t_start = time.perf_counter()
    conn.request("POST", "/v1/chat/completions", body=payload, headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    if resp.status != 200:
        body = resp.read().decode("utf-8", errors="replace")
        conn.close()
        raise RuntimeError(f"HTTP {resp.status}: {body[:400]}")

    tok_times: list[float] = []
    content_parts: list[str] = []
    prompt_tokens = 0
    cached_tokens = 0
    completion_tokens = 0
    finish_reason = None

    while True:
        raw_line = resp.readline()
        if not raw_line:
            break
        line = raw_line.decode("utf-8", errors="replace").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        try:
            obj = json.loads(data)
        except json.JSONDecodeError:
            continue
        now = time.perf_counter()
        if obj.get("usage"):
            prompt_tokens = int(obj["usage"].get("prompt_tokens", prompt_tokens))
            completion_tokens = int(obj["usage"].get("completion_tokens", completion_tokens))
            details = obj["usage"].get("prompt_tokens_details") or {}
            cached_tokens = int(details.get("cached_tokens", cached_tokens) or 0)
        choices = obj.get("choices") or []
        if choices:
            delta = choices[0].get("delta") or {}
            if choices[0].get("finish_reason"):
                finish_reason = choices[0]["finish_reason"]
            if delta.get("content"):
                content_parts.append(delta["content"])
                tok_times.append(now)
            elif delta.get("reasoning_content"):
                tok_times.append(now)

    t_end = time.perf_counter()
    conn.close()

    if not tok_times:
        raise RuntimeError("server returned zero output token chunks")

    ttft_ms = (tok_times[0] - t_start) * 1000.0
    e2e_ms = (t_end - t_start) * 1000.0
    out_toks = completion_tokens if completion_tokens > 0 else len(tok_times)
    itls_ms = [(tok_times[i] - tok_times[i - 1]) * 1000.0 for i in range(1, len(tok_times))]
    tpot_ms = ((e2e_ms - ttft_ms) / (out_toks - 1)) if out_toks > 1 else 0.0
    prefill_tok_s = (prompt_tokens / (ttft_ms / 1000.0)) if ttft_ms > 0 else 0.0
    decode_tok_s = (1000.0 / tpot_ms) if tpot_ms > 0 else 0.0

    return {
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "completion_tokens": out_toks,
        "emitted_chunks": len(tok_times),
        "ttft_ms": ttft_ms,
        "e2e_ms": e2e_ms,
        "tpot_ms": tpot_ms,
        "itls_ms": itls_ms,
        "prefill_tok_s": prefill_tok_s,
        "decode_tok_s": decode_tok_s,
        "finish_reason": finish_reason,
        "text": "".join(content_parts),
        "chunks": content_parts,
    }


def calibrate_exact_prompt(
    port: int,
    target_tokens: int,
    seed: int,
    suffix: str,
    local_tok: LocalTokenizer,
) -> tuple[str, int]:
    """Produce a deterministic prompt whose server-reported prompt_tokens == target_tokens."""
    words = max(1, int(target_tokens * 0.78))
    if local_tok.tok is not None:
        target_raw = max(1, target_tokens - 14)
        lo, hi = 1, max(32, target_tokens * 2)
        for _ in range(14):
            mid = (lo + hi) // 2
            c = local_tok.count(make_seeded_text(mid, seed, suffix)) or mid
            if c < target_raw:
                lo = mid + 1
            elif c > target_raw:
                hi = mid - 1
            else:
                lo = hi = mid
                break
        words = lo

    prompt = make_seeded_text(words, seed, suffix)
    for _ in range(8):
        res = stream_chat_request(port, prompt, max_tokens=1, seed=seed)
        got = res["prompt_tokens"]
        diff = target_tokens - got
        if diff == 0:
            return prompt, got
        if abs(diff) > 12:
            ratio = words / max(1, got)
            words = max(1, int(round(words + diff * ratio)))
            prompt = make_seeded_text(words, seed, suffix)
        elif diff > 0:
            prompt = prompt + (" a" * diff)
        else:
            parts = prompt.split(" ")
            cut = min(len(parts) - 1, max(1, -diff))
            prompt = " ".join(parts[cut:])

    res = stream_chat_request(port, prompt, max_tokens=1, seed=seed)
    return prompt, res["prompt_tokens"]


def run_workload(
    port: int,
    name: str,
    prompt: str,
    max_tokens: int,
    warmups: int,
    runs: int,
    seed: int,
    vram_tracker: list[int],
) -> dict[str, Any]:
    for _ in range(warmups):
        stream_chat_request(port, prompt, max_tokens=max_tokens, seed=seed)
        vram_tracker[0] = max(vram_tracker[0], query_vram_used_mib())

    samples = []
    all_itls: list[float] = []
    for _ in range(runs):
        r = stream_chat_request(port, prompt, max_tokens=max_tokens, seed=seed)
        samples.append(r)
        all_itls.extend(r["itls_ms"])
        vram_tracker[0] = max(vram_tracker[0], query_vram_used_mib())

    return {
        "name": name,
        "prompt_tokens": samples[0]["prompt_tokens"],
        "completion_tokens_median": int(round(statistics.median([s["completion_tokens"] for s in samples]))),
        "warmups": warmups,
        "runs": runs,
        "prefill_tok_s": summarize_throughput([s["prefill_tok_s"] for s in samples]),
        "decode_tok_s": summarize_throughput([s["decode_tok_s"] for s in samples if s["decode_tok_s"] > 0]),
        "ttft_ms": summarize_latency([s["ttft_ms"] for s in samples]),
        "tpot_ms": summarize_latency([s["tpot_ms"] for s in samples if s["tpot_ms"] > 0]),
        "itl_ms": summarize_latency(all_itls),
        "e2e_ms": summarize_latency([s["e2e_ms"] for s in samples]),
        "raw_prefill_tok_s": [round(s["prefill_tok_s"], 3) for s in samples],
        "raw_decode_tok_s": [round(s["decode_tok_s"], 3) for s in samples],
        "raw_ttft_ms": [round(s["ttft_ms"], 3) for s in samples],
    }


def run_concurrency_workload(
    port: int,
    prompt: str,
    max_tokens: int,
    concurrency: int,
    num_requests: int,
    seed: int,
    vram_tracker: list[int],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = [
            ex.submit(stream_chat_request, port, prompt, max_tokens, seed + i)
            for i in range(num_requests)
        ]
        for f in concurrent.futures.as_completed(futs):
            results.append(f.result())
            vram_tracker[0] = max(vram_tracker[0], query_vram_used_mib())
    wall_s = time.perf_counter() - t0
    tot_out = sum(r["completion_tokens"] for r in results)
    all_itls = [x for r in results for x in r["itls_ms"]]
    return {
        "name": f"chat-1k/256-c{concurrency}",
        "concurrency": concurrency,
        "requests": num_requests,
        "wall_s": round(wall_s, 3),
        "agg_output_tok_s": round(tot_out / max(wall_s, 1e-9), 3),
        "per_user_decode_tok_s": summarize_throughput([r["decode_tok_s"] for r in results if r["decode_tok_s"] > 0]),
        "ttft_ms": summarize_latency([r["ttft_ms"] for r in results]),
        "tpot_ms": summarize_latency([r["tpot_ms"] for r in results if r["tpot_ms"] > 0]),
        "itl_ms": summarize_latency(all_itls),
        "e2e_ms": summarize_latency([r["e2e_ms"] for r in results]),
    }


def run_golden_legacy(
    port: int,
    warmups: int,
    runs: int,
    seed: int,
    vram_tracker: list[int],
) -> dict[str, Any]:
    for _ in range(warmups):
        for _, text, max_tok in GOLDEN_PROMPTS:
            stream_chat_request(port, text, max_tokens=max_tok, seed=seed)
            vram_tracker[0] = max(vram_tracker[0], query_vram_used_mib())

    per_run_prefill: list[float] = []
    per_run_decode: list[float] = []
    per_run_ttft: list[float] = []
    per_prompt: list[dict[str, Any]] = [
        {"name": name, "prompt_tokens": 0, "gen_tokens": max_tok, "ttft_ms": [], "decode_tok_s": []}
        for name, _, max_tok in GOLDEN_PROMPTS
    ]

    for _ in range(runs):
        tot_ptoks = 0
        tot_pms = 0.0
        tot_dsteps = 0
        tot_dms = 0.0
        for idx, (_, text, max_tok) in enumerate(GOLDEN_PROMPTS):
            r = stream_chat_request(port, text, max_tokens=max_tok, seed=seed)
            vram_tracker[0] = max(vram_tracker[0], query_vram_used_mib())
            dsteps = max(0, r["completion_tokens"] - 1)
            dms = max(0.0, r["e2e_ms"] - r["ttft_ms"])
            tot_ptoks += r["prompt_tokens"]
            tot_pms += r["ttft_ms"]
            tot_dsteps += dsteps
            tot_dms += dms
            per_prompt[idx]["prompt_tokens"] = r["prompt_tokens"]
            per_prompt[idx]["ttft_ms"].append(r["ttft_ms"])
            per_prompt[idx]["decode_tok_s"].append(r["decode_tok_s"])
        per_run_prefill.append(tot_ptoks / (tot_pms / 1000.0) if tot_pms > 0 else 0.0)
        per_run_decode.append(tot_dsteps / (tot_dms / 1000.0) if tot_dms > 0 else 0.0)
        per_run_ttft.append(tot_pms / len(GOLDEN_PROMPTS))

    return {
        "warmups": warmups,
        "runs": runs,
        "prefill_tok_s": summarize_throughput(per_run_prefill),
        "decode_tok_s": summarize_throughput(per_run_decode),
        "ttft_ms": summarize_latency(per_run_ttft),
        "per_prompt": [
            {
                "name": p["name"],
                "prompt_tokens": p["prompt_tokens"],
                "gen_tokens": p["gen_tokens"],
                "ttft_ms_median": round(statistics.median(p["ttft_ms"]), 2),
                "decode_tok_s_median": round(statistics.median(p["decode_tok_s"]), 2),
            }
            for p in per_prompt
        ],
    }


def make_server_log_path(run_label: str) -> Path:
    """Return logs/server/<YYYY-MM-DD_HHMMSS>-<run-label>.log under the repo root."""
    log_dir = Path(os.environ.get('PHONON_SERVER_LOG_DIR', str(REPO_ROOT / 'logs' / 'server')))
    log_dir.mkdir(parents=True, exist_ok=True)
    safe_label = re.sub(r'[^A-Za-z0-9._-]+', '-', run_label).strip('-') or 'server'
    ts = time.strftime('%Y-%m-%d_%H%M%S')
    return log_dir / f'{ts}-{safe_label}.log'


def record_server_log_path(log_path: Path) -> str:
    """Return display path and append it to $PHONON_SERVER_LOG_MANIFEST if set."""
    try:
        display = str(log_path.resolve().relative_to(REPO_ROOT.resolve()))
    except ValueError:
        display = str(log_path)
    manifest = os.environ.get('PHONON_SERVER_LOG_MANIFEST')
    if manifest:
        try:
            with open(manifest, 'a', encoding='utf-8') as mf:
                mf.write(display + '\n')
        except OSError:
            pass
    return display


def start_server(
    cmd: list[str],
    port: int,
    extra_env: dict[str, str],
    run_label: str = 'bench',
) -> tuple[subprocess.Popen[str], list[str], float]:
    """Spawn server, log timestamped stdout+stderr line-buffered to logs/server/, wait for /health."""
    env = os.environ.copy()
    env.update(extra_env)
    stderr_lines: list[str] = []
    log_path = make_server_log_path(run_label)
    display_log = record_server_log_path(log_path)
    print(f'[bench] server log: {display_log}', flush=True)
    log_file = open(log_path, 'a', encoding='utf-8', buffering=1)
    t_launch = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )

    def _drain() -> None:
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                stripped = line.rstrip('\r\n')
                stderr_lines.append(stripped)
                ts = time.strftime('%H:%M:%S')
                log_file.write(f'[{ts}] {stripped}\n')
                log_file.flush()
        finally:
            log_file.close()

    t = threading.Thread(target=_drain, daemon=True)
    t.start()

    deadline = time.perf_counter() + 180.0
    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            time.sleep(0.1)
            tail = "\n".join(stderr_lines[-20:])
            raise RuntimeError(f"server exited early (code {proc.returncode}):\n{tail}")
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2.0)
            conn.request("GET", "/health")
            resp = conn.getresponse()
            resp.read()
            conn.close()
            if resp.status == 200:
                return proc, stderr_lines, t_launch
        except Exception:
            time.sleep(0.2)

    proc.terminate()
    raise RuntimeError("timed out waiting for server /health")


def parse_server_stderr(lines: list[str]) -> dict[str, str]:
    residency = "not reported"
    cache_hit = "not exposed by server"
    for line in lines:
        if "VRAM" in line and ("RAM" in line or "SSD" in line) and ("/" in line or "%" in line):
            residency = line.strip()
        if re.search(r"hit.?rate|cache.?hit", line, re.I):
            cache_hit = line.strip()
    return {"expert_residency": residency, "expert_cache_hit_rate": cache_hit}


def format_wall(seconds: float) -> str:
    mins = int(seconds // 60)
    secs = seconds - mins * 60
    return f"{mins}m {secs:.1f}s ({seconds:.1f} s)"


WARM_PREFIX_WORDS = (("warm-8k+turn/64", 6090), ("warm-28k+turn/64", 21300))
WARM_TURNS = (
    "In two sentences, what is the main risk described above?",
    "List three concrete next steps based on the context.",
    "Which detail above matters most for latency, and why?",
    "Summarize the context in one short paragraph.",
    "What question would you ask the author first?",
    "Name one assumption above that could be wrong.",
)


def run_warm_prefix_workload(port: int, name: str, words: int, seed: int, runs: int, vram_tracker: list[int]) -> dict[str, Any]:
    """Shared long system prefix + a short new user turn per request (agent-style follow-ups).

    The first request primes the prompt-prefix cache and is recorded as the cold reference;
    the following requests each send a different short turn and measure warm TTFT."""
    system = make_seeded_text(words, seed, "You are a coding agent. Use the context above.")
    cold = stream_chat_request(port, WARM_TURNS[0], max_tokens=64, seed=seed, system=system)
    vram_tracker[0] = max(vram_tracker[0], query_vram_used_mib())
    samples = []
    for i in range(runs):
        turn = WARM_TURNS[1 + i % (len(WARM_TURNS) - 1)]
        samples.append(stream_chat_request(port, turn, max_tokens=64, seed=seed, system=system))
        vram_tracker[0] = max(vram_tracker[0], query_vram_used_mib())
    return {
        "name": name,
        "label": "warm (prefix cached)",
        "prompt_tokens": samples[0]["prompt_tokens"],
        "cached_tokens_median": int(round(statistics.median([s["cached_tokens"] for s in samples]))),
        "runs": runs,
        "cold_ttft_ms": round(cold["ttft_ms"], 3),
        "cold_cached_tokens": cold["cached_tokens"],
        "ttft_ms": summarize_latency([s["ttft_ms"] for s in samples]),
        "decode_tok_s": summarize_throughput([s["decode_tok_s"] for s in samples if s["decode_tok_s"] > 0]),
        "raw_ttft_ms": [round(s["ttft_ms"], 3) for s in samples],
        "raw_cached_tokens": [s["cached_tokens"] for s in samples],
    }


def run_warm_pass(args: Any, style: str, server_bin: Path, model_path: Path, tok_path: Path | None, extra_env: dict[str, str], vram_hwm: list[int]) -> dict[str, Any] | None:
    """Second server pass with --prefix-cache fast. Skipped for binaries without the flag."""
    if not server_supports_flag(server_bin, style, "--prefix-cache"):
        print("[bench] server has no --prefix-cache flag; skipping warm rows", flush=True)
        return None
    port = find_free_port()
    serve_args = [a for a in args.serve_arg]
    if "--prefix-cache" not in serve_args:
        serve_args += ["--prefix-cache", "fast"]
    cmd = build_server_cmd(style, server_bin, model_path, tok_path, port, 32768, args.kv_cache, args.dflash, 1, serve_args)
    print(f"[bench] warm pass ({style}): {' '.join(cmd)}", flush=True)
    proc, _lines, _t = start_server(cmd, port, extra_env, run_label=f"{args.label}-warm")
    out: dict[str, Any] = {}
    try:
        stream_chat_request(port, TG_INSTRUCTION, max_tokens=8, seed=args.seed)
        for k, (name, words) in enumerate(WARM_PREFIX_WORDS):
            w = run_warm_prefix_workload(port, name, words, args.seed + 20 + k, 5, vram_hwm)
            out[name] = w
            print(
                f"[bench] {name}: prompt={w['prompt_tokens']} cached_tok={w['cached_tokens_median']} "
                f"cold TTFT {w['cold_ttft_ms']:.1f} ms -> warm TTFT p50 {w['ttft_ms']['p50']:.1f} ms",
                flush=True,
            )
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
    return out


def render_warm_markdown(warm: dict[str, Any] | None) -> list[str]:
    if not warm:
        return []
    lines = [
        "",
        "## Warm (prefix cached): agent-style follow-up turns",
        "",
        "All rows above are **cold** (prompt-prefix cache off). These rows run in a separate server pass with "
        "`--prefix-cache fast` (default): a shared long system prompt, then a different short user turn per request. "
        "Cold TTFT is the first request of the pass (cache empty); warm TTFT is the median of the follow-ups.",
        "",
        "| Workload | Prompt tok | cached_tok | Cold TTFT (ms) | Warm TTFT p50 / p99 (ms) | Speed-up |",
        "|---|---:|---:|---:|---|---:|",
    ]
    for name, w in warm.items():
        tt = w["ttft_ms"]
        sp = w["cold_ttft_ms"] / tt["p50"] if tt["p50"] > 0 else 0.0
        lines.append(
            f"| `{name}` warm (prefix cached) | {w['prompt_tokens']} | {w['cached_tokens_median']} | "
            f"{w['cold_ttft_ms']:.1f} | {tt['p50']:.1f} / {tt['p99']:.1f} | {sp:.1f}x |"
        )
    return lines


def _fmt(v: Any, unit: str = "") -> str:
    if v is None or v == hwinfo.UNKNOWN:
        return "unknown"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, list):
        return ", ".join(str(x) for x in v) if v else "none"
    return f"{v}{unit}"


def render_hardware_details(d: dict[str, Any] | None) -> list[str]:
    if not d:
        return []
    g = d.get("gpu", {})
    t = d.get("gpu_telemetry", {})
    c = d.get("cpu", {})
    r = d.get("ram", {})
    b = d.get("bandwidth", {})
    sy = d.get("system", {})
    rows = [
        ("GPU compute capability", _fmt(g.get("compute_capability"))),
        ("GPU max clocks (SM / memory)", f"{_fmt(g.get('max_sm_clock_mhz'), ' MHz')} / {_fmt(g.get('max_memory_clock_mhz'), ' MHz')}"),
        ("GPU power limit", _fmt(g.get("power_limit_w"), " W")),
        ("PCIe link in use (under load)", _fmt(g.get("pcie_link_in_use"))),
        ("GPU power during run (avg / peak)", f"{_fmt(t.get('power_avg_w'), ' W')} / {_fmt(t.get('power_peak_w'), ' W')}"),
        ("GPU max temperature during run", _fmt(t.get("temp_max_c"), " °C")),
        ("GPU clocks during run, median (SM / memory)", f"{_fmt(t.get('sm_clock_median_mhz'), ' MHz')} / {_fmt(t.get('memory_clock_median_mhz'), ' MHz')}"),
        ("GPU throttle reasons during run (other than idle)", _fmt(t.get("throttle_reasons_other_than_idle"))),
        ("CPU cores / threads", f"{_fmt(c.get('physical_cores'))} / {_fmt(c.get('threads'))}"),
        ("CPU max boost", _fmt(c.get("max_boost_mhz"), " MHz")),
        ("CPU L3 cache", _fmt(c.get("l3_cache"))),
        ("CPU AVX2 / AVX-512", f"{_fmt(c.get('avx2'))} / {_fmt(c.get('avx512'))}"),
        ("RAM type / speed", f"{_fmt(r.get('type'))} / {_fmt(r.get('speed_mt_s'), ' MT/s')}"),
        ("RAM populated DIMMs / channels", f"{_fmt(r.get('populated_dimms'))} / {_fmt(r.get('channels'))}"),
        ("RAM bandwidth, multi-threaded copy / read", f"{_fmt(b.get('ram_copy_gb_s'), ' GB/s')} / {_fmt(b.get('ram_read_gb_s'), ' GB/s')}"),
        ("Pinned PCIe bandwidth H2D / D2H", f"{_fmt(b.get('pcie_h2d_pinned_gb_s'), ' GB/s')} / {_fmt(b.get('pcie_d2h_pinned_gb_s'), ' GB/s')}"),
        ("OS / kernel", f"{_fmt(sy.get('distro'))} / {_fmt(sy.get('kernel'))}"),
        ("Phonon version / commit", f"{_fmt(sy.get('phonon_version'))} / {_fmt(sy.get('git_commit'))}"),
        ("CUDA driver / runtime", f"{_fmt(sy.get('cuda_driver'))} / {_fmt(sy.get('cuda_runtime'))}"),
        ("Model storage", _fmt(sy.get("model_storage"))),
    ]
    out = ["## Hardware details", "", "| Field | Value |", "|---|---|"]
    out += [f"| {k} | {v} |" for k, v in rows]
    out.append("")
    return out


def render_markdown(report: dict[str, Any]) -> str:
    hw = report["hardware"]
    wl = report["workloads"]
    sys_s = report["system"]
    gold = report["golden_legacy"]

    lines = [
        f"# Benchmark log — {report['label']}",
        "",
        f"> **Suite:** `{report['suite']}` · **Wall time:** {format_wall(report['wall_time_s'])} · "
        f"**KV cache:** `{report['kv_cache']}` · **Context:** `{report['context']}` · **Max running:** `{report.get('max_running', 1)}` · "
        f"**Decoding:** greedy (`temperature=0`, `seed={report['seed']}`)",
        "",
        "## Hardware snapshot",
        "",
        "| Field | Value |",
        "|---|---|",
        f"| GPU | {hw['gpu']} ({hw['vram_mib']} MiB) |",
        f"| Driver / CUDA | {hw['driver']} / {hw['cuda']} |",
        f"| PCIe (max) | {hw['pcie_max']} |",
        f"| CPU | {hw['cpu']} ({hw['cpu_threads']} threads) |",
        f"| Host memory | {hw['ram_gib']} GiB {hw['ram_type']} |",
        f"| Recorded | {hw['recorded_utc']} |",
        "",
    ]
    lines += render_hardware_details(hw.get("details"))
    lines += [
        "## Headline metrics (standard suite, cold: prefix cache off)",
        "",
        "| Workload | Prompt tok | Gen tok | Prefill tok/s (med, min–max, ±σ) | Decode tok/s (med, min–max, ±σ) | TTFT p50 / p99 (ms) | ITL p50 / p99 (ms) |",
        "|---|---:|---:|---|---|---|---|",
    ]

    for key in ("pp512", "tg128", "pp2048", "pp8192", "tg128@d8192", "chat-1k/256"):
        if key not in wl:
            continue
        w = wl[key]
        pf = w["prefill_tok_s"]
        dc = w["decode_tok_s"]
        tt = w["ttft_ms"]
        itl = w["itl_ms"]
        pf_s = f"**{pf['median']:.1f}** ({pf['min']:.1f}–{pf['max']:.1f}, ±{pf['stddev']:.1f})"
        dc_s = (
            f"**{dc['median']:.2f}** ({dc['min']:.2f}–{dc['max']:.2f}, ±{dc['stddev']:.2f})"
            if dc["median"] > 0
            else "—"
        )
        itl_s = f"{itl['p50']:.2f} / {itl['p99']:.2f}" if itl["p50"] > 0 else "—"
        lines.append(
            f"| `{key}` | {w['prompt_tokens']} | {w['completion_tokens_median']} | {pf_s} | {dc_s} | "
            f"{tt['p50']:.1f} / {tt['p99']:.1f} | {itl_s} |"
        )

    lines += render_warm_markdown(report.get("warm"))

    if "chat-1k/256" in wl:
        c = wl["chat-1k/256"]
        lines += [
            "",
            "## Server latency percentiles (`chat-1k/256`, streaming)",
            "",
            "| Metric | p50 (ms) | p90 (ms) | p99 (ms) | Mean (ms) |",
            "|---|---:|---:|---:|---:|",
            f"| TTFT | {c['ttft_ms']['p50']:.2f} | {c['ttft_ms']['p90']:.2f} | {c['ttft_ms']['p99']:.2f} | {c['ttft_ms']['mean']:.2f} |",
            f"| TPOT | {c['tpot_ms']['p50']:.2f} | {c['tpot_ms']['p90']:.2f} | {c['tpot_ms']['p99']:.2f} | {c['tpot_ms']['mean']:.2f} |",
            f"| ITL (per-gap) | {c['itl_ms']['p50']:.2f} | {c['itl_ms']['p90']:.2f} | {c['itl_ms']['p99']:.2f} | {c['itl_ms']['mean']:.2f} |",
            f"| E2E latency | {c['e2e_ms']['p50']:.1f} | {c['e2e_ms']['p90']:.1f} | {c['e2e_ms']['p99']:.1f} | {c['e2e_ms']['mean']:.1f} |",
        ]

    lines += [
        "",
        "## System stats",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Load → first token | {sys_s['load_to_first_token_ms']:.1f} ms ({sys_s['load_to_first_token_ms']/1000.0:.2f} s) |",
        f"| Cold vs warm first decode | cold {sys_s['cold_first_decode_tok_s']:.2f} tok/s vs warm {sys_s['warm_tg128_decode_tok_s']:.2f} tok/s |",
        f"| VRAM high-water | {sys_s['vram_hwm_mib']} MiB ({sys_s['vram_hwm_mib']/1024.0:.2f} GiB) |",
        f"| RAM high-water (process / host) | {sys_s['proc_ram_hwm_gib']:.2f} GiB / {sys_s['host_ram_used_gib']:.2f} GiB |",
        f"| Expert residency | `{sys_s['expert_residency']}` |",
        f"| Expert cache hit rate | `{sys_s['expert_cache_hit_rate']}` |",
        "",
    ]
    if gold.get("per_prompt"):
        lines += [
            "",
            "## Legacy golden continuity (3 prompts, 64 tok each, 3 warmups + median of 5)",
            "",
            f"- **Prefill:** {gold['prefill_tok_s']['median']:.2f} tok/s (min–max {gold['prefill_tok_s']['min']:.2f}–{gold['prefill_tok_s']['max']:.2f})",
            f"- **Decode:** {gold['decode_tok_s']['median']:.2f} tok/s (min–max {gold['decode_tok_s']['min']:.2f}–{gold['decode_tok_s']['max']:.2f})",
            f"- **Mean TTFT:** {gold['ttft_ms']['p50']:.1f} ms",
            "",
            "| Prompt | Prompt tok | Gen tok | Median TTFT (ms) | Median decode (tok/s) |",
            "|---|---:|---:|---:|---:|",
        ]
        for p in gold["per_prompt"]:
            lines.append(
                f"| {p['name']} | {p['prompt_tokens']} | {p['gen_tokens']} | {p['ttft_ms_median']:.1f} | {p['decode_tok_s_median']:.2f} |"
            )

    ext = report.get("extended")
    if ext:
        lines += ["", "## Extended suite", ""]
        if ext.get("workloads"):
            lines += [
                "| Workload | Prompt tok | Gen tok | Prefill tok/s (med) | Decode tok/s (med) | TTFT p50 / p99 (ms) | ITL p99 (ms) |",
                "|---|---:|---:|---:|---:|---|---|",
            ]
            for key, w in ext["workloads"].items():
                dc_s = f"{w['decode_tok_s']['median']:.2f}" if w["decode_tok_s"]["median"] > 0 else "—"
                itl_s = f"{w['itl_ms']['p99']:.2f}" if w["itl_ms"]["p99"] > 0 else "—"
                lines.append(
                    f"| `{key}` | {w['prompt_tokens']} | {w['completion_tokens_median']} | "
                    f"{w['prefill_tok_s']['median']:.1f} | {dc_s} | "
                    f"{w['ttft_ms']['p50']:.1f} / {w['ttft_ms']['p99']:.1f} | {itl_s} |"
                )
        if ext.get("concurrency"):
            lines += [
                "",
                "### Server concurrency (`chat-1k/256`)",
                "",
                "| Concurrency | Requests | Agg output tok/s | Per-user decode med (tok/s) | TTFT p50 / p99 (ms) | E2E p99 (ms) |",
                "|---:|---:|---:|---:|---:|---:|",
            ]
            for c in ext["concurrency"]:
                lines.append(
                    f"| {c['concurrency']} | {c['requests']} | {c['agg_output_tok_s']:.2f} | "
                    f"{c['per_user_decode_tok_s']['median']:.2f} | {c['ttft_ms']['p50']:.1f} / {c['ttft_ms']['p99']:.1f} | {c['e2e_ms']['p99']:.1f} |"
                )

    lines += [
        "",
        "## Metric definitions",
        "",
        "- **TTFT**: Time to First Token (ms), from HTTP request send to the first SSE chunk with non-empty content.",
        "- **E2E latency**: End-to-end request latency (ms), from request send to stream completion.",
        "- **TPOT**: Time Per Output Token (ms/tok) = `(E2E - TTFT) / (output_tokens - 1)`.",
        "- **ITL**: Inter-Token Latency (ms), distribution of time gaps between consecutive emitted token chunks (`t[i] - t[i-1]`).",
        "- **Prefill tok/s**: `prompt_tokens / (TTFT / 1000)`.",
        "- **Decode tok/s**: `1000 / TPOT` = `(output_tokens - 1) / ((E2E - TTFT) / 1000)`.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bin", default=str(REPO_ROOT / "bin" / "phonon"), help="Path to phonon (or phonon-server) binary")
    p.add_argument("--server-bin", help="Explicit server binary path (optional; auto-detected from --bin)")
    p.add_argument("--model", required=True, help="Path to .phonon model pack")
    p.add_argument("--tokenizer", help="Tokenizer directory (optional if tokenizer.json is next to model)")
    p.add_argument("--suite", choices=("standard", "extended"), default="standard")
    p.add_argument("--label", default=None, help="Output file stem (writes <out>/<label>.md and .json)")
    p.add_argument("--out", default=str(REPO_ROOT / "docs/benchmarks"), help="Output directory")
    p.add_argument("--kv-cache", choices=("nvfp4", "bf16"), default="nvfp4")
    p.add_argument("--dflash", choices=("on", "off"), default=None, help="DFlash 2 speculative decoding (default: the server default, on)")
    p.add_argument("--max-running", type=int, default=1, help="Concurrent sequence slots (--max-running N, default: 1)")
    p.add_argument("--concurrency-only", action="store_true", help="With --suite extended, run only the c=1,2,4 concurrency matrix")
    p.add_argument("--context", type=int, default=0, help="Context length (default: 16384 standard, 36864 extended)")
    p.add_argument("--port", type=int, default=0, help="Local HTTP port (0 = auto ephemeral)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--extra-env", action="append", default=[], help="Extra KEY=VAL env var for the server")
    p.add_argument("--serve-arg", action="append", default=[], help="Extra argument passed to the server as-is (repeatable, e.g. --serve-arg=--flag --serve-arg=value)")
    p.add_argument("--dry-run", action="store_true", help="Validate CLI detection and print plan without running")
    p.add_argument("--submit", action="store_true", help="Run the fixed community-1 profile + correctness checks and write a community submission JSON")
    p.add_argument("--no-hw-bandwidth", action="store_true", help="Skip the short RAM and pinned PCIe bandwidth tests in the hardware details")
    p.add_argument("--ram-channels", type=int, default=None, help="Override RAM channel count for --submit (sets channels_source=user)")
    p.add_argument("--notes", default="", help="Optional free-text note for --submit (max 200 chars, shown in review)")
    p.add_argument("--yes", action="store_true", help="Skip interactive confirmation when writing the --submit JSON")
    p.add_argument("--release-tag", default=None, help="Verify Rust sources match this release tag (vX.Y.Z) for --submit")
    p.add_argument("--capture-reference", action="store_true", help="With --submit, capture benchmarks/community/reference/v<version>.json and exit")
    args = p.parse_args(argv)
    if args.submit:
        disallowed = [
            ('--dflash', args.dflash is not None),
            ('--context', args.context not in (None, 0)),
            ('--max-running', args.max_running != 1),
            ('--kv-cache', args.kv_cache != 'nvfp4'),
            ('--serve-arg', bool(args.serve_arg)),
            ('--extra-env', bool(args.extra_env)),
            ('--suite', args.suite != 'standard'),
        ]
        bad = [flag for flag, used in disallowed if used]
        if bad:
            print(f'error: --submit uses the pinned community-1 profile and does not allow: {", ".join(bad)}', file=sys.stderr)
            return 2
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import community_submit
        return community_submit.run_community_submit(sys.modules[__name__], args)
    if not args.label:
        p.error('the following arguments are required: --label')

    bin_path = Path(args.bin).resolve()
    srv_arg = Path(args.server_bin).resolve() if args.server_bin else None
    model_path = Path(args.model).resolve()
    tok_path = Path(args.tokenizer).resolve() if args.tokenizer else None
    out_dir = Path(args.out).resolve()
    context = args.context or (36864 if args.suite == "extended" else 16384)
    port = args.port or find_free_port()

    style, server_bin, cli_bin = detect_cli_style(bin_path, srv_arg)
    server_cmd = build_server_cmd(style, server_bin, model_path, tok_path, port, context, args.kv_cache, args.dflash, args.max_running, args.serve_arg)

    if args.dry_run:
        plan = {
            "cli_style": style,
            "server_bin": str(server_bin),
            "cli_bin": str(cli_bin) if cli_bin else None,
            "server_cmd": server_cmd,
            "suite": args.suite,
            "context": context,
            "workloads": ["pp512", "tg128", "pp2048", "pp8192", "tg128@d8192", "chat-1k/256", "golden"],
        }
        print(json.dumps(plan, indent=2))
        return 0

    if not model_path.is_file():
        print(f"error: model not found: {model_path}", file=sys.stderr)
        return 2

    extra_env: dict[str, str] = {}
    for kv in args.extra_env:
        if "=" not in kv:
            print(f"error: bad --extra-env {kv!r} (expected KEY=VAL)", file=sys.stderr)
            return 2
        k, v = kv.split("=", 1)
        extra_env[k] = v

    t_suite_start = time.perf_counter()
    hw = collect_hardware_snapshot()
    print("[bench] collecting extended hardware info...", flush=True)
    # Static inventory only here; the bandwidth tests run after the timed suite so they
    # cannot evict the model from the page cache or warm up the GPU before loading.
    details = hwinfo.collect_details(model_path, bandwidth=False)
    hw["details"] = details
    telemetry = hwinfo.GpuTelemetry(interval_s=1.0).start()
    local_tok = LocalTokenizer(tok_path or model_path.parent)
    vram_hwm = [query_vram_used_mib()]

    print(f"[bench] launching ({style}): {' '.join(server_cmd)}", flush=True)
    proc, stderr_lines, t_launch = start_server(server_cmd, port, extra_env, run_label=args.label)
    proc_ram_hwm = 0.0

    try:
        cold_res = stream_chat_request(port, TG_INSTRUCTION, max_tokens=32, seed=args.seed)
        load_to_first_ms = (time.perf_counter() - t_launch) * 1000.0 - (cold_res["e2e_ms"] - cold_res["ttft_ms"])
        cold_decode_tps = cold_res["decode_tok_s"]
        vram_hwm[0] = max(vram_hwm[0], query_vram_used_mib())
        print(
            f"[bench] cold load->first-token: {load_to_first_ms:.1f} ms | cold decode: {cold_decode_tps:.2f} tok/s",
            flush=True,
        )

        print("[bench] calibrating exact-length prompts...", flush=True)
        p1024, n1024 = calibrate_exact_prompt(port, 1024, args.seed + 2, TG_INSTRUCTION, local_tok)
        if args.concurrency_only:
            p512 = p2048 = p8192_pp = p8192_tg = p1024
            print(f"[bench] calibrated tokens: chat1k={n1024}", flush=True)
        else:
            p512, n512 = calibrate_exact_prompt(port, 512, args.seed + 1, "Summarize the key point.", local_tok)
            p2048, n2048 = calibrate_exact_prompt(port, 2048, args.seed + 3, "Summarize the key systems trade-off.", local_tok)
            p8192_pp, n8192_pp = calibrate_exact_prompt(port, 8192, args.seed + 4, "State the main conclusion.", local_tok)
            p8192_tg, n8192_tg = calibrate_exact_prompt(port, 8192, args.seed + 5, TG_INSTRUCTION, local_tok)
            print(
                f"[bench] calibrated tokens: pp512={n512}, chat1k={n1024}, pp2048={n2048}, pp8192={n8192_pp}, d8192={n8192_tg}",
                flush=True,
            )

        workloads: dict[str, Any] = {}
        std_list = [] if args.concurrency_only else [
            ("pp512", p512, 1, 2, 5),
            ("tg128", TG_INSTRUCTION, 128, 2, 5),
            ("pp2048", p2048, 1, 1, 5),
            ("pp8192", p8192_pp, 1, 1, 3),
            ("tg128@d8192", p8192_tg, 128, 1, 3),
            ("chat-1k/256", p1024, 256, 1, 10),
        ]
        for name, prompt, max_tok, wu, rn in std_list:
            print(f"[bench] running {name} (warmup={wu}, runs={rn})...", flush=True)
            workloads[name] = run_workload(port, name, prompt, max_tok, wu, rn, args.seed, vram_hwm)
            w = workloads[name]
            print(
                f"[bench]   {name}: pp={w['prefill_tok_s']['median']:.1f} tok/s | "
                f"tg={w['decode_tok_s']['median']:.2f} tok/s | ttft_p50={w['ttft_ms']['p50']:.1f} ms",
                flush=True,
            )

        if args.concurrency_only:
            golden = {"prefill_tok_s": {"median": 0.0}, "decode_tok_s": {"median": 0.0}, "ttft_ms": {"p50": 0.0, "p99": 0.0}}
        else:
            print("[bench] running legacy golden continuity set (3 warmups + 5 runs)...", flush=True)
            golden = run_golden_legacy(port, warmups=3, runs=5, seed=args.seed, vram_tracker=vram_hwm)
            print(
                f"[bench]   golden: pp={golden['prefill_tok_s']['median']:.2f} | "
                f"tg={golden['decode_tok_s']['median']:.2f} | ttft={golden['ttft_ms']['p50']:.1f} ms",
                flush=True,
            )

        extended: dict[str, Any] | None = None
        if args.suite == "extended":
            ext_wls: dict[str, Any] = {}
            ext_list = [] if args.concurrency_only else [
                ("pp4096", 4096, 1, "Summarize.", 1, 3),
                ("tg128@d4096", 4096, 128, TG_INSTRUCTION, 1, 3),
                ("pp16384", 16384, 1, "Summarize.", 1, 3),
                ("tg128@d16384", 16384, 128, TG_INSTRUCTION, 1, 3),
                ("pp32768", 32768, 1, "Summarize.", 1, 2),
                ("tg128@d32768", 32768, 128, TG_INSTRUCTION, 1, 2),
                ("isl128/osl128", 128, 128, TG_INSTRUCTION, 1, 3),
                ("isl128/osl2048", 128, 2048, TG_INSTRUCTION, 1, 2),
                ("isl2048/osl128", 2048, 128, TG_INSTRUCTION, 1, 3),
                ("isl2048/osl2048", 2048, 2048, TG_INSTRUCTION, 1, 2),
                ("isl8192/osl1024", 8192, 1024, TG_INSTRUCTION, 1, 2),
            ]
            for name, p_len, g_len, suf, wu, rn in ext_list:
                if p_len + g_len > context:
                    continue
                print(f"[bench:ext] calibrating & running {name}...", flush=True)
                pr, _ = calibrate_exact_prompt(port, p_len, args.seed + p_len + g_len, suf, local_tok)
                ext_wls[name] = run_workload(port, name, pr, g_len, wu, rn, args.seed, vram_hwm)

            conc_results = []
            for c_level in (1, 2, 4):
                n_req = max(5, 5 * c_level)
                print(f"[bench:ext] concurrency c={c_level} ({n_req} requests)...", flush=True)
                conc_results.append(
                    run_concurrency_workload(port, p1024, 256, c_level, n_req, args.seed, vram_hwm)
                )
            extended = {"workloads": ext_wls, "concurrency": conc_results}

        proc_ram_hwm = query_proc_rss_hwm_gib(proc.pid)
        host_ram_used = query_host_ram_used_gib()
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)

    warm = None
    if args.suite == "standard" and not args.concurrency_only:
        warm = run_warm_pass(args, style, server_bin, model_path, tok_path, extra_env, vram_hwm)

    telemetry.stop()
    if not args.no_hw_bandwidth:
        print("[bench] running short RAM and pinned PCIe bandwidth tests...", flush=True)
        bw = hwinfo.run_bandwidth_tests()
        details["bandwidth"] = bw["bandwidth"]
        details["system"] = hwinfo.system_details(model_path, bw["cuda_versions"])
    tel = telemetry.summary()
    details["gpu_telemetry"] = tel
    details["gpu"]["pcie_link_in_use"] = (
        tel["pcie_link_under_load"]
        if tel["pcie_link_under_load"] != hwinfo.UNKNOWN
        else details.get("bandwidth", {}).get("pcie_link_during_transfer", hwinfo.UNKNOWN)
    )

    stderr_info = parse_server_stderr(stderr_lines)
    wall_s = time.perf_counter() - t_suite_start

    report: dict[str, Any] = {
        "schema_version": 1,
        "label": args.label,
        "suite": args.suite,
        "cli_style": style,
        "kv_cache": args.kv_cache,
        "context": context,
        "max_running": args.max_running,
        "seed": args.seed,
        "wall_time_s": round(wall_s, 2),
        "hardware": hw,
        "workloads": workloads,
        "golden_legacy": golden,
        "system": {
            "load_to_first_token_ms": round(load_to_first_ms, 2),
            "cold_first_decode_tok_s": round(cold_decode_tps, 3),
            "warm_tg128_decode_tok_s": workloads["tg128"]["decode_tok_s"]["median"] if "tg128" in workloads else 0.0,
            "vram_hwm_mib": vram_hwm[0],
            "proc_ram_hwm_gib": proc_ram_hwm,
            "host_ram_used_gib": host_ram_used,
            **stderr_info,
        },
        "extended": extended,
        "warm": warm,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{args.label}.json"
    md_path = out_dir / f"{args.label}.md"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    print(f"[bench] wrote {md_path} and {json_path} in {format_wall(wall_s)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
