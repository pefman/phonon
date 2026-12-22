#!/usr/bin/env bash
# Usage: scripts/logrun.sh "<title>" <command...>
# Runs <command...> with stdout+stderr merged, prefixes every output line with
# [HH:MM:SS], tees live output to logs/test-runs.log (or $PHONON_TEST_LOG),
# writes the standard header/footer, and preserves the command's exit code.
# Any Phonon server launched by bench/harness scripts writes its own separate
# timestamped log under logs/server/ and records its path in the manifest so
# this script logs a short pointer line here without mixing server output.
set -u

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 \"<title>\" <command...>" >&2
  exit 2
fi

title="$1"
shift

# Always log to the main checkout's logs/, even when run from a git worktree,
# so every run lands in one file Peter can watch.
main_root="$(cd "$(git rev-parse --git-common-dir 2>/dev/null || echo .git)/.." 2>/dev/null && pwd)"
logfile="${PHONON_TEST_LOG:-${main_root:-.}/logs/test-runs.log}"
mkdir -p "$(dirname "$logfile")"

export PHONON_SERVER_LOG_DIR="${PHONON_SERVER_LOG_DIR:-${main_root:-.}/logs/server}"
mkdir -p "$PHONON_SERVER_LOG_DIR"
manifest="$(mktemp)"
export PHONON_SERVER_LOG_MANIFEST="$manifest"
cleanup_manifest() { rm -f "$manifest"; }
trap cleanup_manifest EXIT

{
  printf '\n===== %s | %s =====\n' "$(date '+%Y-%m-%d %H:%M %Z')" "$title"
} | tee -a "$logfile"

set +e
"$@" 2>&1 | while IFS= read -r line || [[ -n "$line" ]]; do
  printf '[%(%H:%M:%S)T] %s\n' -1 "$line"
done | tee -a "$logfile"
rc=${PIPESTATUS[0]}

if [[ -s "$manifest" ]]; then
  while IFS= read -r slog || [[ -n "$slog" ]]; do
    [[ -n "$slog" ]] && printf 'server log: %s\n' "$slog" | tee -a "$logfile"
  done < "$manifest"
fi

printf -- '----- exit code: %d -----\n' "$rc" | tee -a "$logfile"
exit "$rc"
