#!/usr/bin/env bash
# End-to-end agent harness test runner (pi + opencode + thinking on/off) against phonon serve.
# Usage: scripts/harness-test.sh [--full-prompt]
#   Default uses a minimal system prompt and core tools (read, edit, bash/shell) for fast prefill.
#   Pass --full-prompt to run with each harness's stock system prompt and default tool set.
# Optional env vars:
#   PHONON_BIN              phonon program, started as "phonon serve" (default: target/release/phonon)
#   PHONON_MODEL            Path to .phonon model file (default: models/packs/qwen4-35b-a3b-nvfp4.phonon)
#   PHONON_TOKENIZER        Path to tokenizer dir (default: models/source/nvfp4-official/tokenizer-compat)
#   PHONON_HARNESS_PORT     Server port (default: 18082)
#   PHONON_HARNESS_CONTEXT  Context length (default: 131072)
#   PHONON_HARNESS_MODES    Comma-separated thinking modes (default: on,off)
#   PHONON_HARNESS_TIMEOUT  Per-task timeout in seconds (default: 300)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PHONON_REPO_ROOT="$REPO_ROOT"

if pgrep -af 'other-gpu-server' >/dev/null 2>&1; then
  echo "ERROR: another GPU server is running; stop it before running GPU harness tests." >&2
  exit 1
fi

exec python3 "$REPO_ROOT/tests/harness/run_harness.py" "$@"
