#!/usr/bin/env bash
# Offline tests for scripts/cloudbench.py. Never calls Vast.
set -euo pipefail
cd "$(dirname "$0")/.."
F=scripts/testdata/vast-offers.json
S=scripts/cloudbench.py
fail() { echo "FAIL: $*"; exit 1; }
# Ranking: fastest download first, then cheaper (3 beats 2); Hopper/Ada, low RAM/disk, old CUDA, over-cap excluded
out=$(python3 "$S" --dry-run --offers-json "$F")
grep -q "Offer        3" <<<"$out" || fail "default pick should be offer 3"
grep -q "^4 matching" <<<"$out" || fail "expected 4 eligible offers: $out"
grep -q "Dry run: nothing rented" <<<"$out" || fail "dry run message"
out=$(python3 "$S" --dry-run --offers-json "$F" --gpu "RTX 5070")
grep -q "Offer        7" <<<"$out" || fail "--gpu RTX 5070 should pick offer 7"
if python3 "$S" --dry-run --offers-json "$F" --max-price 0.1 >/dev/null 2>&1; then fail "no offer under 0.1 expected"; fi
if python3 "$S" --dry-run >/dev/null 2>&1; then fail "dry run without fixtures must refuse"; fi
# Approval gate, with a fake vastai that records calls
fake=$(mktemp -d)
printf '#!/bin/sh\necho CALLED >> %s/calls\nexit 1\n' "$fake" > "$fake/vastai"
chmod +x "$fake/vastai"
if PATH="$fake:$PATH" VAST_API_KEY=dummy python3 "$S" --offers-json "$F" </dev/null >/dev/null 2>&1; then fail "non-tty must refuse"; fi
if echo y | PATH="$fake:$PATH" CLOUDBENCH_TEST_STDIN=1 VAST_API_KEY=dummy python3 "$S" --offers-json "$F" >/dev/null 2>&1; then fail "'y' must not approve"; fi
[ ! -e "$fake/calls" ] || fail "vastai was called before approval"
if echo yes | PATH="$fake:$PATH" CLOUDBENCH_TEST_STDIN=1 env -u VAST_API_KEY python3 "$S" --offers-json "$F" >/dev/null 2>&1; then fail "missing key must refuse"; fi
[ ! -e "$fake/calls" ] || fail "vastai was called without a key"
if echo yes | PATH="$fake:$PATH" CLOUDBENCH_TEST_STDIN=1 VAST_API_KEY=dummy python3 "$S" --offers-json "$F" >/dev/null 2>&1; then fail "fake create should fail"; fi
[ -e "$fake/calls" ] || fail "vastai should be called after approval"
rm -rf "$fake"
echo "cloudbench tests: all passed"
