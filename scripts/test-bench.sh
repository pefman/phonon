#!/usr/bin/env bash
# Offline unit tests for scripts/bench.py (no GPU required).
set -euo pipefail
cd "$(dirname "$0")/.."

python3 - <<'PY'
import json
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path("scripts").resolve()))
import bench

assert bench.percentile([10.0, 20.0, 30.0, 40.0, 50.0], 50) == 30.0
assert bench.percentile([10.0, 20.0, 30.0, 40.0, 50.0], 90) == 46.0
s = bench.summarize_throughput([100.0, 102.0, 98.0, 101.0, 99.0])
assert s["median"] == 100.0 and s["min"] == 98.0 and s["max"] == 102.0

with tempfile.TemporaryDirectory() as td:
    td_p = Path(td)
    uni = td_p / "phonon-uni"
    uni.write_text("#!/bin/sh\necho 'Usage: phonon serve [OPTIONS]'\n")
    uni.chmod(uni.stat().st_mode | stat.S_IEXEC)
    style, srv, cli = bench.detect_cli_style(uni, None)
    assert style == "unified" and srv == uni and cli == uni
    cmd = bench.build_server_cmd(style, srv, Path("/m.phonon"), None, 9999, 16384, "nvfp4")
    assert cmd[1] == "serve" and "--thinking" in cmd

    leg_dir = td_p / "v100"
    leg_dir.mkdir()
    leg_cli = leg_dir / "phonon"
    leg_srv = leg_dir / "phonon-server"
    leg_cli.write_text("#!/bin/sh\necho 'Usage: phonon --model <PATH> run <prompt>'\n")
    leg_srv.write_text("#!/bin/sh\necho 'Usage: phonon-server --model <PATH>'\n")
    leg_cli.chmod(leg_cli.stat().st_mode | stat.S_IEXEC)
    leg_srv.chmod(leg_srv.stat().st_mode | stat.S_IEXEC)
    style2, srv2, cli2 = bench.detect_cli_style(leg_cli, None)
    assert style2 == "legacy" and srv2 == leg_srv and cli2 == leg_cli
    cmd2 = bench.build_server_cmd(style2, srv2, Path("/m.phonon"), Path("/tok"), 9999, 16384, "nvfp4")
    assert cmd2[0] == str(leg_srv) and "serve" not in cmd2

    out = subprocess.check_output(
        [sys.executable, "scripts/bench.py", "--bin", str(uni), "--model", "/m.phonon", "--label", "dry", "--dry-run"],
        text=True,
    )
    plan = json.loads(out)
    assert plan["cli_style"] == "unified" and "pp512" in plan["workloads"]

sample = {
    "schema_version": 1,
    "label": "v1.0.0-test",
    "suite": "standard",
    "cli_style": "legacy",
    "kv_cache": "nvfp4",
    "context": 16384,
    "seed": 42,
    "wall_time_s": 185.4,
    "hardware": {
        "recorded_utc": "2026-12-21 18:00 UTC",
        "gpu": "NVIDIA GeForce RTX 5080",
        "vram_mib": 16303,
        "driver": "620.85.02",
        "cuda": "13.5",
        "pcie_max": "Gen4 x16",
        "cpu": "Intel Core i7-14700K",
        "cpu_threads": 28,
        "ram_gib": 62.5,
        "ram_type": "DDR4 (3200 MT/s)",
    },
    "workloads": {
        "pp512": {
            "prompt_tokens": 512, "completion_tokens_median": 1,
            "prefill_tok_s": s, "decode_tok_s": bench.summarize_throughput([]),
            "ttft_ms": bench.summarize_latency([400.0]), "tpot_ms": bench.summarize_latency([]),
            "itl_ms": bench.summarize_latency([]), "e2e_ms": bench.summarize_latency([400.0]),
        },
        "chat-1k/256": {
            "prompt_tokens": 1024, "completion_tokens_median": 256,
            "prefill_tok_s": s, "decode_tok_s": s,
            "ttft_ms": bench.summarize_latency([800.0, 810.0]), "tpot_ms": bench.summarize_latency([17.5, 18.0]),
            "itl_ms": bench.summarize_latency([17.0, 17.5, 18.5]), "e2e_ms": bench.summarize_latency([5300.0]),
        },
    },
    "golden_legacy": {
        "prefill_tok_s": s, "decode_tok_s": s, "ttft_ms": bench.summarize_latency([63.0]),
        "per_prompt": [{"name": "prompt 0", "prompt_tokens": 11, "gen_tokens": 64, "ttft_ms_median": 70.0, "decode_tok_s_median": 56.0}],
    },
    "system": {
        "load_to_first_token_ms": 7800.0, "cold_first_decode_tok_s": 50.0,
        "warm_tg128_decode_tok_s": 56.0, "vram_hwm_mib": 14781,
        "proc_ram_hwm_gib": 26.8, "host_ram_used_gib": 30.1,
        "expert_residency": "45.7% VRAM / 54.3% RAM", "expert_cache_hit_rate": "not exposed",
    },
    "extended": None,
}
md = bench.render_markdown(sample)
assert "pp512" in md and "TPOT" in md and "Wall time:" in md
print("bench.py offline tests: all passed")
PY
