#!/usr/bin/env bash
# Offline unit tests for scripts/sweep.py (no GPU required).
set -euo pipefail
cd "$(dirname "$0")/.."

python3 - <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, str(Path("scripts").resolve()))
import sweep

assert sweep.parse_size("16k") == 16384 and sweep.parse_size("128K") == 131072 and sweep.parse_size("8192") == 8192
ns = sweep.argparse.Namespace(
    model="a.phonon,b.phonon", context="16k,64k", max_running="1,2",
    axis=["dflash=on,off"], serve_flag=["--dflash-block=4,8"], env_axis=["PHONON_MAX_VRAM=12G"],
)
axes = sweep.build_axes(ns)
keys = [k for k, _ in axes]
assert keys == ["model", "context", "max-running", "flag:--dflash", "flag:--dflash-block", "env:PHONON_MAX_VRAM"], keys
combos = sweep.combinations(axes)
assert len(combos) == 2 * 2 * 2 * 2 * 2 * 1
c = combos[0]
assert sweep.serve_args(c) == ["--dflash", "on", "--dflash-block", "4"]
assert sweep.env_for(c, {"X": "1"}) == {"X": "1", "PHONON_MAX_VRAM": "12G"}
assert sweep.combo_label(c, ["context", "flag:--dflash"]) == "context=16k --dflash=on"
assert sweep.default_rank_key(axes) == "agg"

# --axis can override a built-in axis; duplicates are rejected
ns2 = sweep.argparse.Namespace(model="a.phonon", context="16k", max_running="1",
                               axis=["context=32k,64k"], serve_flag=[], env_axis=[])
assert sweep.build_axes(ns2)[1] == ("context", ["32768", "65536"])
ns3 = sweep.argparse.Namespace(model="a.phonon", context="16k", max_running="1",
                               axis=["foo=1"], serve_flag=["foo=2"], env_axis=[])
try:
    sweep.build_axes(ns3); raise SystemExit("duplicate axis not rejected")
except ValueError:
    pass

cmd = sweep.server_cmd_for("unified", Path("/bin/phonon"), c, None, 9999, "nvfp4")
assert cmd[1] == "serve" and cmd[-4:] == ["--dflash", "on", "--dflash-block", "4"] and "--max-running" not in cmd

assert sweep.classify_failure("--max-running 4 at --context 131072 needs ...; largest --max-running that fits is 2") == "doesn't fit"
assert sweep.classify_failure("segfault") == "error"
assert sweep.parse_vram_experts("tiering: VRAM 4681/10240 (7.71 GiB) | RAM 5559/10240") == (4681, 10240)

rows = [
    {"label": "a", "combo": {}, "result": {"status": "ok", "tg128_tok_s": 70.0}},
    {"label": "b", "combo": {}, "result": {"status": "doesn't fit"}},
    {"label": "c", "combo": {}, "result": {"status": "ok", "tg128_tok_s": 72.0}},
]
assert [r["label"] for r in sweep.rank_results(rows, "tg128")] == ["c", "a", "b"]

rc = sweep.main(["--model", "x.phonon", "--context", "16k,64k", "--max-running", "1,2,4",
                 "--serve-flag", "dflash-block=4,5", "--dry-run"])
assert rc == 0
print("sweep offline tests: OK")
PY
