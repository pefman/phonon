#!/usr/bin/env python3
"""Phonon settings sweep: benchmark every combination of serve settings, then rank them.

For each combination the sweep starts `phonon serve` once, runs a quick workload subset
(or the full standard suite with --full), records the results, and ends with one ranked
table and a suggested best setting. Reuses the measurement code in scripts/bench.py.

Outputs docs/benchmarks/sweeps/<date>-<name>.md and .json.
"""
from __future__ import annotations

import argparse
import datetime as dt
import itertools
import json
import re
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402

REPO_ROOT = bench.REPO_ROOT

# Rough per-combination wall-time estimates (seconds), used by --dry-run.
EST_LOAD_S = 45.0
EST_QUICK_S = 60.0
EST_FULL_S = 420.0

FIT_PATTERNS = re.compile(
    r"that fits|does not fit|doesn't fit|out of memory|OUT_OF_MEMORY|insufficient VRAM|VRAM experts \(<",
    re.I,
)

RANK_KEYS = {
    "tg128": ("tg128 decode tok/s", True),
    "d8192": ("tg128@d8192 decode tok/s", True),
    "agg": ("chat aggregate output tok/s", True),
    "ttft": ("chat TTFT p50 ms", False),
    "pp2048": ("pp2048 prefill tok/s", True),
}
RANK_FIELDS = {
    "tg128": "tg128_tok_s",
    "d8192": "tg128_d8192_tok_s",
    "agg": "chat_agg_tok_s",
    "ttft": "chat_ttft_p50_ms",
    "pp2048": "pp2048_tok_s",
}


def parse_size(v: str) -> int:
    """'16k' -> 16384, '1m' -> 1048576, '8192' -> 8192."""
    s = v.strip().lower()
    mult = 1
    if s.endswith("k"):
        mult, s = 1024, s[:-1]
    elif s.endswith("m"):
        mult, s = 1024 * 1024, s[:-1]
    return int(float(s) * mult)


def split_values(spec: str) -> list[str]:
    vals = [x.strip() for x in spec.split(",") if x.strip()]
    if not vals:
        raise ValueError(f"empty value list in {spec!r}")
    return vals


def parse_named(spec: str, what: str) -> tuple[str, list[str]]:
    if "=" not in spec:
        raise ValueError(f"bad {what} {spec!r} (expected NAME=v1,v2,...)")
    name, vals = spec.split("=", 1)
    name = name.strip()
    if not name:
        raise ValueError(f"bad {what} {spec!r} (empty name)")
    return name, split_values(vals)


def parse_kv(s: str) -> tuple[str, str]:
    if "=" not in s:
        raise ValueError(f"bad --extra-env {s!r} (expected KEY=VAL)")
    k, v = s.split("=", 1)
    return k, v


def build_axes(args: argparse.Namespace) -> list[tuple[str, list[str]]]:
    """Ordered axes as (key, values). Keys: model, context, max-running, flag:--x, env:X."""
    axes: list[tuple[str, list[str]]] = [
        ("model", split_values(args.model)),
        ("context", [str(parse_size(v)) for v in split_values(args.context)]),
        ("max-running", [str(int(v)) for v in split_values(args.max_running)]),
    ]
    extra: list[tuple[str, list[str]]] = []
    for spec in args.axis:
        name, vals = parse_named(spec, "--axis")
        if name == "model":
            axes[0] = ("model", vals)
        elif name == "context":
            axes[1] = ("context", [str(parse_size(v)) for v in vals])
        elif name in ("max-running", "max_running"):
            axes[2] = ("max-running", [str(int(v)) for v in vals])
        else:
            extra.append((f"flag:{name if name.startswith('--') else '--' + name}", vals))
    for spec in args.serve_flag:
        name, vals = parse_named(spec, "--serve-flag")
        extra.append((f"flag:{name if name.startswith('--') else '--' + name}", vals))
    for spec in args.env_axis:
        name, vals = parse_named(spec, "--env-axis")
        extra.append((f"env:{name}", vals))
    axes += extra
    seen: set[str] = set()
    for k, _ in axes:
        if k in seen:
            raise ValueError(f"axis {k!r} given twice")
        seen.add(k)
    for k, _ in extra:
        if k in ("flag:--model", "flag:--context", "flag:--max-running", "flag:--port", "flag:--host"):
            raise ValueError(f"{k[5:]} is a built-in axis; use --{k[7:]} instead")
    return axes


def combinations(axes: list[tuple[str, list[str]]]) -> list[dict[str, str]]:
    keys = [k for k, _ in axes]
    return [dict(zip(keys, vals)) for vals in itertools.product(*[v for _, v in axes])]


def axis_label(key: str) -> str:
    if key.startswith("flag:"):
        return key[5:]
    if key.startswith("env:"):
        return key[4:]
    return key


def value_label(key: str, val: str) -> str:
    if key == "model":
        return Path(val).name
    if key == "context":
        n = int(val)
        return f"{n // 1024}k" if n % 1024 == 0 else str(n)
    return val


def combo_label(combo: dict[str, str], varying: list[str]) -> str:
    keys = varying or list(combo)
    return " ".join(f"{axis_label(k)}={value_label(k, combo[k])}" for k in keys)


def serve_args(combo: dict[str, str]) -> list[str]:
    out: list[str] = []
    for k, v in combo.items():
        if k.startswith("flag:"):
            out += [k[5:], v]
    return out


def server_cmd_for(style: str, server_bin: Path, combo: dict[str, str], tokenizer: Path | None,
                   port: int, kv_cache: str) -> list[str]:
    cmd = bench.build_server_cmd(
        style, server_bin, Path(combo["model"]).resolve(), tokenizer, port,
        int(combo["context"]), kv_cache, max_running=int(combo["max-running"]),
    )
    return cmd + serve_args(combo)


def env_for(combo: dict[str, str], fixed_env: dict[str, str]) -> dict[str, str]:
    env = dict(fixed_env)
    for k, v in combo.items():
        if k.startswith("env:"):
            env[k[4:]] = v
    return env


def parse_vram_experts(text: str) -> tuple[int | None, int | None]:
    found = re.findall(r"VRAM\s+(\d+)/(\d+)", text)
    if not found:
        return None, None
    a, b = found[-1]
    return int(a), int(b)


def classify_failure(text: str) -> str:
    return "doesn't fit" if FIT_PATTERNS.search(text) else "error"


def last_line(text: str) -> str:
    lines = [x for x in text.strip().splitlines() if x.strip()]
    return lines[-1][:300] if lines else ""


def run_quick(port: int, combo: dict[str, str], seed: int, tok: Any, vram: list[int]) -> dict[str, Any]:
    ctx = int(combo["context"])
    conc = int(combo["max-running"])
    res: dict[str, Any] = {}
    w = bench.run_workload(port, "tg128", bench.TG_INSTRUCTION, 128, 1, 3, seed, vram)
    res["tg128_tok_s"] = w["decode_tok_s"]["median"]
    if ctx >= 8192 + 128 + 64:
        p, _ = bench.calibrate_exact_prompt(port, 8192, seed + 5, bench.TG_INSTRUCTION, tok)
        w = bench.run_workload(port, "tg128@d8192", p, 128, 1, 2, seed, vram)
        res["tg128_d8192_tok_s"] = w["decode_tok_s"]["median"]
    p2k, _ = bench.calibrate_exact_prompt(port, 2048, seed + 3, "Summarize the key systems trade-off.", tok)
    w = bench.run_workload(port, "pp2048", p2k, 1, 1, 3, seed, vram)
    res["pp2048_tok_s"] = w["prefill_tok_s"]["median"]
    p1k, _ = bench.calibrate_exact_prompt(port, 1024, seed + 2, bench.TG_INSTRUCTION, tok)
    if conc <= 1:
        w = bench.run_workload(port, "chat-1k/256", p1k, 256, 1, 5, seed, vram)
        res["chat_ttft_p50_ms"] = w["ttft_ms"]["p50"]
        res["chat_decode_tok_s"] = w["decode_tok_s"]["median"]
        e2e_s = w["e2e_ms"]["p50"] / 1000.0
        res["chat_agg_tok_s"] = round(w["completion_tokens_median"] / e2e_s, 3) if e2e_s > 0 else None
    else:
        bench.stream_chat_request(port, p1k, max_tokens=16, seed=seed)  # warmup
        w = bench.run_concurrency_workload(port, p1k, 256, conc, 2 * conc, seed, vram)
        res["chat_ttft_p50_ms"] = w["ttft_ms"]["p50"]
        res["chat_decode_tok_s"] = w["per_user_decode_tok_s"]["median"]
        res["chat_agg_tok_s"] = w["agg_output_tok_s"]
    res["chat_concurrency"] = conc
    return res


def stop(proc: subprocess.Popen[str]) -> None:
    proc.send_signal(signal.SIGTERM)
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


def run_combo_quick(style: str, server_bin: Path, combo: dict[str, str], args: argparse.Namespace,
                    tokenizer: Path | None, fixed_env: dict[str, str]) -> dict[str, Any]:
    port = bench.find_free_port()
    cmd = server_cmd_for(style, server_bin, combo, tokenizer, port, args.kv_cache)
    print(f"[sweep] launching: {' '.join(cmd)}", flush=True)
    base_vram = bench.query_vram_used_mib()
    vram = [base_vram]
    try:
        proc, lines, t_launch = bench.start_server(cmd, port, env_for(combo, fixed_env))
    except RuntimeError as e:
        return {"status": classify_failure(str(e)), "detail": last_line(str(e))}
    out: dict[str, Any] = {"status": "ok", "load_s": round(time.perf_counter() - t_launch, 2)}
    try:
        tok = bench.LocalTokenizer(tokenizer or Path(combo["model"]).resolve().parent)
        bench.stream_chat_request(port, bench.TG_INSTRUCTION, max_tokens=16, seed=args.seed)
        out.update(run_quick(port, combo, args.seed, tok, vram))
    except Exception as e:  # keep the sweep going
        out = {"status": "error", "detail": f"{type(e).__name__}: {e}"[:300], "load_s": out["load_s"]}
    finally:
        stop(proc)
    ve, vt = parse_vram_experts("\n".join(lines))
    out.update({"vram_peak_mib": vram[0], "vram_baseline_mib": base_vram, "vram_experts": ve, "experts_total": vt})
    return out


def run_combo_full(bin_path: Path, combo: dict[str, str], args: argparse.Namespace, raw_dir: Path,
                   idx: int, fixed_env: dict[str, str]) -> dict[str, Any]:
    label = f"combo-{idx:02d}"
    argv = [
        "--bin", str(bin_path), "--model", str(Path(combo["model"]).resolve()),
        "--suite", "standard", "--label", label, "--out", str(raw_dir),
        "--kv-cache", args.kv_cache, "--context", combo["context"],
        "--max-running", combo["max-running"], "--seed", str(args.seed),
    ]
    if args.server_bin:
        argv += ["--server-bin", args.server_bin]
    if args.tokenizer:
        argv += ["--tokenizer", args.tokenizer]
    for a in serve_args(combo):
        argv.append(f"--serve-arg={a}")
    for k, v in env_for(combo, fixed_env).items():
        argv += ["--extra-env", f"{k}={v}"]
    try:
        rc = bench.main(argv)
    except RuntimeError as e:
        return {"status": classify_failure(str(e)), "detail": last_line(str(e))}
    except Exception as e:
        return {"status": "error", "detail": f"{type(e).__name__}: {e}"[:300]}
    if rc != 0:
        return {"status": "error", "detail": f"bench.py exit {rc}"}
    rep = json.loads((raw_dir / f"{label}.json").read_text())
    wl = rep.get("workloads", {})
    sysd = rep.get("system", {})
    ve, vt = parse_vram_experts(str(sysd.get("expert_residency", "")))
    chat = wl.get("chat-1k/256", {})
    e2e_s = chat.get("e2e_ms", {}).get("p50", 0.0) / 1000.0
    return {
        "status": "ok",
        "load_s": round(sysd.get("load_to_first_token_ms", 0.0) / 1000.0, 2),
        "tg128_tok_s": wl.get("tg128", {}).get("decode_tok_s", {}).get("median"),
        "tg128_d8192_tok_s": wl.get("tg128@d8192", {}).get("decode_tok_s", {}).get("median"),
        "pp2048_tok_s": wl.get("pp2048", {}).get("prefill_tok_s", {}).get("median"),
        "chat_ttft_p50_ms": chat.get("ttft_ms", {}).get("p50"),
        "chat_decode_tok_s": chat.get("decode_tok_s", {}).get("median"),
        "chat_agg_tok_s": round(chat.get("completion_tokens_median", 0) / e2e_s, 3) if e2e_s > 0 else None,
        "chat_concurrency": 1,
        "vram_peak_mib": sysd.get("vram_hwm_mib"),
        "vram_experts": ve,
        "experts_total": vt,
        "full_report": f"{raw_dir.name}/{label}.md",
    }


def rank_value(r: dict[str, Any], key: str) -> float | None:
    v = r.get(RANK_FIELDS[key])
    return float(v) if isinstance(v, (int, float)) and v else None


def rank_results(rows: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
    higher = RANK_KEYS[key][1]
    ok = [r for r in rows if r["result"].get("status") == "ok" and rank_value(r["result"], key) is not None]
    ok.sort(key=lambda r: rank_value(r["result"], key) or 0.0, reverse=higher)
    return ok + [r for r in rows if r not in ok]


def default_rank_key(axes: list[tuple[str, list[str]]]) -> str:
    for k, vals in axes:
        if k == "max-running" and len(vals) > 1:
            return "agg"
    return "tg128"


def fmt(v: Any, nd: int = 1) -> str:
    if v is None or v == "":
        return "–"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def best_command(combo: dict[str, str], tokenizer: str | None, kv_cache: str) -> str:
    parts = ["phonon serve", f"--model {Path(combo['model']).name}"]
    if tokenizer:
        parts.append("--tokenizer <tokenizer-dir>")
    parts.append(f"--context {combo['context']}")
    if int(combo["max-running"]) > 1:
        parts.append(f"--max-running {combo['max-running']}")
    parts.append(f"--kv-cache {kv_cache}")
    parts += [f"{a}" for a in serve_args(combo)]
    env = " ".join(f"{k[4:]}={v}" for k, v in combo.items() if k.startswith("env:"))
    return (env + " " if env else "") + " ".join(parts)


def render_markdown(rep: dict[str, Any]) -> str:
    key = rep["rank_by"]
    hw = rep["hardware"]
    L: list[str] = [f"# Settings sweep: {rep['name']}", ""]
    L.append(f"- Recorded: {hw.get('recorded_utc', rep['date'])}")
    L.append(f"- GPU: {hw.get('gpu', 'unknown')} ({hw.get('vram_mib', '?')} MiB), driver {hw.get('driver', '?')}, CUDA {hw.get('cuda', '?')}")
    L.append(f"- Mode: {'full standard suite' if rep['full'] else 'quick subset'} per combination; KV cache {rep['kv_cache']}; seed {rep['seed']}")
    L.append("- Axes: " + "; ".join(
        f"`{axis_label(k)}` = {', '.join(value_label(k, v) for v in vals)}" for k, vals in rep["axes"]))
    L.append(f"- Ranked by: {RANK_KEYS[key][0]} ({'higher' if RANK_KEYS[key][1] else 'lower'} is better)")
    L.append(f"- Wall time: {bench.format_wall(rep['wall_time_s'])}")
    L.append("")
    L.append("| # | Setting | tg128 tok/s | tg128@d8192 tok/s | chat c | chat TTFT p50 ms | chat out tok/s (agg) | pp2048 tok/s | Peak VRAM MiB | VRAM experts | Load s | Status |")
    L.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    rank = 0
    for row in rep["results"]:
        r = row["result"]
        ok = r.get("status") == "ok"
        if ok:
            rank += 1
        ve = f"{r['vram_experts']}/{r['experts_total']}" if r.get("vram_experts") is not None else "–"
        L.append(
            f"| {rank if ok else '–'} | {row['label']} | {fmt(r.get('tg128_tok_s'))} | {fmt(r.get('tg128_d8192_tok_s'))} | "
            f"{fmt(r.get('chat_concurrency'))} | {fmt(r.get('chat_ttft_p50_ms'))} | {fmt(r.get('chat_agg_tok_s'))} | "
            f"{fmt(r.get('pp2048_tok_s'))} | {fmt(r.get('vram_peak_mib'))} | {ve} | {fmt(r.get('load_s'))} | {r.get('status')} |"
        )
    L.append("")
    best = rep.get("best")
    if best:
        L.append(f"**Suggested best setting:** {best['label']} ({RANK_KEYS[key][0]} {fmt(best['value'])}).")
        L += ["", "```bash", best["command"], "```"]
    else:
        L.append("**No combination completed, so there is no suggestion.**")
    bad = [r for r in rep["results"] if r["result"].get("status") != "ok"]
    if bad:
        L += ["", "Skipped or failed:"]
        L += [f"- {r['label']}: {r['result'].get('status')} — {r['result'].get('detail', '')}" for r in bad]
    L.append("")
    if not rep["full"]:
        L.append(
            "Quick mode: tg128 (1 warmup + 3 runs), tg128@d8192 (1 + 2; only when the context holds it), "
            "pp2048 (1 + 3), chat-1k/256 (1 + 5 at c=1, or 2×c requests at concurrency c = max-running). "
            "Medians. Peak VRAM is whole-GPU usage sampled during the run. "
            "Quick numbers are for comparing settings, not for the speed history."
        )
        L.append("")
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Benchmark every combination of phonon serve settings and rank them.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Every axis takes comma-separated values; the sweep runs their cartesian product.\n"
            "  --context 16k,64k,128k --max-running 1,2,4\n"
            "  --serve-flag 'dflash-block=4,5,6,7,8' --serve-flag 'dflash=on,off'\n"
            "  --model a.phonon,b.phonon --env-axis PHONON_MAX_VRAM=12G,16G\n"
        ),
    )
    p.add_argument("--bin", default=str(REPO_ROOT / "target/release/phonon"), help="phonon binary (default: target/release/phonon)")
    p.add_argument("--server-bin", help="Explicit server binary (optional)")
    p.add_argument("--model", required=True, help="Model pack axis; comma-separate packs to compare them")
    p.add_argument("--tokenizer", help="Tokenizer directory (optional if tokenizer.json is next to the pack)")
    p.add_argument("--context", default="16k", help="Context axis, e.g. 16k,64k,128k (default: 16k)")
    p.add_argument("--max-running", default="1", help="Max-running axis, e.g. 1,2,4; chat runs at concurrency c = max-running (default: 1)")
    p.add_argument("--serve-flag", action="append", default=[], metavar="NAME=V1,V2", help="Axis over any serve flag, passed as --NAME <v> (repeatable)")
    p.add_argument("--axis", action="append", default=[], metavar="NAME=V1,V2", help="Generic axis: model, context, max-running, or any serve flag (repeatable)")
    p.add_argument("--env-axis", action="append", default=[], metavar="KEY=V1,V2", help="Axis over a server environment variable (repeatable)")
    p.add_argument("--extra-env", action="append", default=[], metavar="KEY=VAL", help="Fixed server env var for every combination")
    p.add_argument("--kv-cache", choices=("nvfp4", "bf16"), default="nvfp4")
    p.add_argument("--name", default="sweep", help="Output name: writes <out>/<date>-<name>.md and .json")
    p.add_argument("--out", default=str(REPO_ROOT / "docs/benchmarks/sweeps"), help="Output directory")
    p.add_argument("--rank-by", choices=sorted(RANK_KEYS), help="Ranking metric (default: agg when max-running varies, else tg128)")
    p.add_argument("--full", action="store_true", help="Run the full standard suite per combination (~7 min each)")
    p.add_argument("--dry-run", action="store_true", help="Print the plan and estimated time; run nothing")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)

    try:
        axes = build_axes(args)
        fixed_env = dict(parse_kv(s) for s in args.extra_env)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    combos = combinations(axes)
    varying = [k for k, vals in axes if len(vals) > 1]
    rank_key = args.rank_by or default_rank_key(axes)
    per = EST_LOAD_S + (EST_FULL_S if args.full else EST_QUICK_S)
    date = dt.date.today().isoformat()
    out_dir = Path(args.out).resolve()
    stem = f"{date}-{args.name}"

    if args.dry_run:
        print(f"[sweep] plan: {len(combos)} combination(s), {'full' if args.full else 'quick'} mode, "
              f"ranked by {RANK_KEYS[rank_key][0]}")
        for i, c in enumerate(combos, 1):
            print(f"  {i:2d}. {combo_label(c, varying)}")
        print(f"[sweep] estimated time: ~{per * len(combos) / 60:.0f} min "
              f"(~{per / 60:.1f} min per combination; ones that don't fit end within seconds)")
        print(f"[sweep] output: {out_dir / (stem + '.md')} and .json")
        return 0

    for m in {c["model"] for c in combos}:
        if not Path(m).is_file():
            print(f"error: model not found: {m}", file=sys.stderr)
            return 2
    bin_path = Path(args.bin).resolve()
    srv = Path(args.server_bin).resolve() if args.server_bin else None
    style, server_bin, _ = bench.detect_cli_style(bin_path, srv)
    tokenizer = Path(args.tokenizer).resolve() if args.tokenizer else None
    raw_dir = out_dir / f"{stem}-raw"

    t0 = time.perf_counter()
    hw = bench.collect_hardware_snapshot()
    rows: list[dict[str, Any]] = []
    for i, combo in enumerate(combos, 1):
        label = combo_label(combo, varying)
        print(f"[sweep] [{i}/{len(combos)}] {label}", flush=True)
        if args.full:
            raw_dir.mkdir(parents=True, exist_ok=True)
            res = run_combo_full(bin_path, combo, args, raw_dir, i, fixed_env)
        else:
            res = run_combo_quick(style, server_bin, combo, args, tokenizer, fixed_env)
        print(f"[sweep]   -> {json.dumps(res)}", flush=True)
        rows.append({"label": label, "combo": combo, "result": res})

    ranked = rank_results(rows, rank_key)
    best = None
    if ranked and ranked[0]["result"].get("status") == "ok":
        b = ranked[0]
        best = {"label": b["label"], "value": rank_value(b["result"], rank_key),
                "command": best_command(b["combo"], args.tokenizer, args.kv_cache)}

    def public(combo: dict[str, str]) -> dict[str, str]:
        return {k: (Path(v).name if k == "model" else v) for k, v in combo.items()}

    report = {
        "schema_version": 1,
        "name": args.name,
        "date": date,
        "full": args.full,
        "kv_cache": args.kv_cache,
        "seed": args.seed,
        "rank_by": rank_key,
        "axes": [[k, [Path(v).name if k == "model" else v for v in vals]] for k, vals in axes],
        "hardware": hw,
        "wall_time_s": round(time.perf_counter() - t0, 2),
        "results": [{"label": r["label"], "combo": public(r["combo"]), "result": r["result"]} for r in ranked],
        "best": best,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{stem}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md = render_markdown(report)
    (out_dir / f"{stem}.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"[sweep] wrote {out_dir / (stem + '.md')} and .json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

