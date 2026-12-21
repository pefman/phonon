#!/usr/bin/env python3
"""Run the Phonon standard benchmark on a rented Vast.ai GPU.

Picks a Blackwell (sm_120) offer, asks for an explicit "yes" before renting,
builds Phonon on the instance, downloads the pinned model pack, runs the
standard benchmark suite and copies the results to
docs/benchmarks/cloud/<date>-<gpu>/. The instance is always destroyed.

See docs/BENCHMARKING.md, "Cloud runs".
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

REPO_URL = "https://github.com/pefman/phonon"
HF_REPO = "pefman/qwen4-35b-a3b-nvfp4-v1-phonon"
HF_REVISION = "6001f316e6f97db43d30c3f2079ffd668645daf0"
PACK_FILE = "qwen4-35b-a3b-nvfp4.phonon"
PACK_GB = 45.0  # download size, GB
IMAGE = "nvidia/cuda:12.8.1-devel-ubuntu24.04"
MIN_RAM_GB = 64
MIN_DISK_GB = 120
MIN_CUDA = 12.8  # first CUDA with sm_120
SUPPORTED = re.compile(r"^RTX (50[5-9]0( Ti)?|PRO 6000( Blackwell)?( (Server|Workstation|Max-Q)( Edition)?)?)$", re.IGNORECASE)
REPO_ROOT = Path(__file__).resolve().parent.parent

# TODO(standard-suite): switch to the standard-suite runner from
# docs/BENCHMARKING.md once it is on main. Override with --bench-cmd.
DEFAULT_BENCH_CMD = (
    "cargo run --release -p xtask -- bench --engine --full --label cloud-$PHONON_GPU_SLUG "
    "--model $PHONON_PACK --kv-cache nvfp4 --out $PHONON_RESULTS"
)


def gb(value: float) -> float:
    """Vast reports RAM in MB in --raw output; tolerate GB too."""
    return value / 1024 if value > 1024 else value


def eligible(offer: dict, args) -> bool:
    name = str(offer.get("gpu_name", "")).strip()
    if args.gpu and name.lower() != args.gpu.lower():
        return False
    if not SUPPORTED.match(name):
        return False
    if int(offer.get("compute_cap", 0)) != 1200:
        return False
    if gb(float(offer.get("cpu_ram", 0))) < MIN_RAM_GB:
        return False
    if float(offer.get("disk_space", 0)) < MIN_DISK_GB:
        return False
    if float(offer.get("cuda_max_good", 0)) < MIN_CUDA:
        return False
    if float(offer.get("dph_total", 1e9)) > args.max_price:
        return False
    return int(offer.get("num_gpus", 1)) == 1


def rank(offers: list[dict], args) -> list[dict]:
    ok = [o for o in offers if eligible(o, args)]
    return sorted(ok, key=lambda o: (-float(o.get("inet_down", 0)), float(o.get("dph_total", 0))))


def describe(o: dict, max_minutes: int) -> str:
    down = float(o.get("inet_down", 0))
    dl_min = PACK_GB * 8000 / max(down, 1) / 60
    dph = float(o["dph_total"])
    return "\n".join([
        f"  Offer        {o.get('id')}",
        f"  GPU          {o.get('gpu_name')}, {gb(float(o.get('gpu_ram', 0))):.0f} GB VRAM",
        f"  System RAM   {gb(float(o.get('cpu_ram', 0))):.0f} GB",
        f"  Disk         {float(o.get('disk_space', 0)):.0f} GB",
        f"  CUDA max     {o.get('cuda_max_good')}",
        f"  Download     {down:.0f} Mbit/s (model download ~{dl_min:.0f} min)",
        f"  Price        \x24{dph:.3f}/h",
        f"  Est. cost    ~\x24{dph * (dl_min + 30) / 60:.2f} typical, at most \x24{dph * max_minutes / 60:.2f} (time limit {max_minutes} min)",
    ])


def approve(stdin=sys.stdin) -> bool:
    """Interactive approval. There is deliberately no flag to skip it."""
    if not stdin.isatty() and os.environ.get("CLOUDBENCH_TEST_STDIN") != "1":
        print("Refusing: approval needs an interactive terminal.", file=sys.stderr)
        return False
    print('Type "yes" to rent this machine: ', end="", flush=True)
    return stdin.readline().strip() == "yes"


def vast(*argv: str, key: str | None = None) -> str:
    cmd = ["vastai", *argv, "--raw"]
    if key:
        cmd += ["--api-key", key]
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


def search_query(args) -> str:
    q = (f"compute_cap=1200 num_gpus=1 cpu_ram>={MIN_RAM_GB * 1024} disk_space>={MIN_DISK_GB} "
         f"cuda_vers>={MIN_CUDA} dph<={args.max_price} rentable=true")
    if args.gpu:
        q += f" gpu_name={args.gpu.replace(' ', '_')}"
    return q


REMOTE = r'''set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq && apt-get install -y -qq git curl build-essential pkg-config python3-pip pciutils >/dev/null
command -v cargo >/dev/null || curl -sSf https://sh.rustup.rs | sh -s -- -y -q
. "$HOME/.cargo/env"
pip install -q --break-system-packages -U "huggingface_hub[cli]"
cd /root && rm -rf phonon && git clone -q {repo} phonon && cd phonon && git checkout -q {ref}
cargo build --release -q
hf download {hf} --revision {rev} --local-dir /root/model
export PHONON_PACK=/root/model/{pack} PHONON_RESULTS=/root/results PHONON_GPU_SLUG={slug}
mkdir -p "$PHONON_RESULTS"
{{
  echo "# Hardware snapshot"; date -u; echo "phonon ref: $(git rev-parse HEAD)"
  nvidia-smi --query-gpu=name,memory.total,driver_version,pcie.link.gen.max,pcie.link.gen.current,pcie.link.width.current --format=csv
  lscpu | grep -E "Model name|^CPU\(s\)|Thread|Socket"
  free -g; (dmidecode -t memory 2>/dev/null | grep -E "Speed|Type:" | sort | uniq -c || true)
  df -h /root; nproc; uname -r; nvcc --version | tail -1
}} > "$PHONON_RESULTS/hardware.txt" 2>&1
{bench} 2>&1 | tee "$PHONON_RESULTS/bench.log"
'''


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gpu", help='exact GPU name, e.g. "RTX 5070" for the 12 GB floor test')
    p.add_argument("--max-price", type=float, default=1.0, help="max USD/hour (default 1.0)")
    p.add_argument("--max-minutes", type=int, default=120, help="hard time limit before destroy (default 120)")
    p.add_argument("--ref", default="main", help="git ref of Phonon to benchmark (default main)")
    p.add_argument("--bench-cmd", default=DEFAULT_BENCH_CMD, help="benchmark command run on the instance")
    p.add_argument("--dry-run", action="store_true", help="show the chosen offer; rent nothing, never call Vast")
    p.add_argument("--offers-json", help="read offers from this file instead of searching (testing)")
    args = p.parse_args(argv)

    if args.offers_json:
        offers = json.loads(Path(args.offers_json).read_text())
    elif args.dry_run:
        print("--dry-run needs --offers-json (a dry run never calls Vast).", file=sys.stderr)
        return 2
    else:
        offers = json.loads(vast("search", "offers", search_query(args), "-o", "inet_down-,dph_total"))
    ranked = rank(offers, args)
    if not ranked:
        print("No offer matches (Blackwell sm_120, >=64 GB RAM, >=120 GB disk, price cap).", file=sys.stderr)
        return 1
    best = ranked[0]
    print(f"{len(ranked)} matching offer(s). Best by download speed, then price:")
    print(describe(best, args.max_minutes))
    if args.dry_run:
        print("Dry run: nothing rented.")
        return 0
    if not approve():
        print("Not approved. Nothing rented.")
        return 1
    key = os.environ.get("VAST_API_KEY")
    if not key:
        print("VAST_API_KEY is not set. Nothing rented.", file=sys.stderr)
        return 2
    return run(best, args, key)


def run(offer: dict, args, key: str) -> int:
    slug = re.sub(r"[^a-z0-9]+", "-", str(offer["gpu_name"]).lower()).strip("-")
    outdir = REPO_ROOT / "docs/benchmarks/cloud" / f"{dt.date.today().isoformat()}-{slug}"
    instance: dict = {}

    def destroy() -> None:
        iid = instance.pop("id", None)
        if iid is None:
            return
        for attempt in range(5):
            try:
                vast("destroy", "instance", str(iid), "-y", key=key)
                print(f"Destroyed instance {iid}.")
                return
            except Exception as e:  # noqa: BLE001
                print(f"destroy attempt {attempt + 1} failed: {e}", file=sys.stderr)
                time.sleep(5)
        print(f"WARNING: could not destroy instance {iid}; destroy it by hand on vast.ai NOW.", file=sys.stderr)

    def stop(signum, _frame):
        if signum == signal.SIGALRM:
            raise SystemExit(f"Time limit of {args.max_minutes} min reached.")
        raise SystemExit(f"Stopped by signal {signum}.")

    for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGALRM):
        signal.signal(s, stop)
    signal.alarm(args.max_minutes * 60)
    try:
        res = json.loads(vast("create", "instance", str(offer["id"]), "--image", IMAGE, "--disk", str(MIN_DISK_GB + 10),
                              "--ssh", "--direct", "--label", "phonon-cloudbench", key=key))
        instance["id"] = res["new_contract"]
        print(f"Rented instance {instance['id']}; waiting for it to start...")
        while json.loads(vast("show", "instance", str(instance["id"]), key=key)).get("actual_status") != "running":
            time.sleep(15)
        url = subprocess.run(["vastai", "ssh-url", str(instance["id"]), "--api-key", key],
                             check=True, capture_output=True, text=True).stdout.strip()
        m = re.match(r"ssh://(\S+)@(\S+):(\d+)", url)
        if not m:
            raise RuntimeError(f"unexpected ssh url: {url}")
        user, host, port = m.groups()
        ssh = ["ssh", "-p", port, "-o", "StrictHostKeyChecking=no", "-o", "ServerAliveInterval=30", f"{user}@{host}"]
        for _ in range(20):
            if subprocess.run([*ssh, "true"], check=False, capture_output=True).returncode == 0:
                break
            time.sleep(15)
        script = REMOTE.format(repo=REPO_URL, ref=shlex.quote(args.ref), hf=HF_REPO, rev=HF_REVISION,
                               pack=PACK_FILE, slug=slug, bench=args.bench_cmd)
        subprocess.run([*ssh, "bash -s"], input=script, text=True, check=True)
        outdir.mkdir(parents=True, exist_ok=True)
        subprocess.run(["scp", "-r", "-P", port, "-o", "StrictHostKeyChecking=no",
                        f"{user}@{host}:/root/results/.", str(outdir)], check=True)
        (outdir / "offer.json").write_text(json.dumps(offer, indent=2) + "\n")
        print(f"Results in {outdir.relative_to(REPO_ROOT)}")
        return 0
    finally:
        signal.alarm(0)
        destroy()


if __name__ == "__main__":
    sys.exit(main())
