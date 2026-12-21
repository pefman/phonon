#!/usr/bin/env bash
# Usage: scripts/logrun.sh "<title>" <command...>
# Runs <command...> with stdout+stderr merged, prefixes every output line with
# [HH:MM:SS], tees live output to logs/test-runs.log (or $PHONON_TEST_LOG),
# writes the standard header/footer, and preserves the command's exit code.
set -u

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 "<title>" <command...>" >&2
  exit 2
fi

title="$1"
shift

# Always log to the main checkout's logs/, even when run from a git worktree,
# so every run lands in one file Peter can watch.
main_root="$(cd "$(git rev-parse --git-common-dir 2>/dev/null || echo .git)/.." 2>/dev/null && pwd)"
logfile="${PHONON_TEST_LOG:-${main_root:-.}/logs/test-runs.log}"
mkdir -p "$(dirname "$logfile")"

{
  printf '
===== %s | %s =====
' "$(date '+%Y-%m-%d %H:%M %Z')" "$title"
} | tee -a "$logfile"

set +e
"$@" 2>&1 | while IFS= read -r line || [[ -n "$line" ]]; do
  printf '[%(%H:%M:%S)T] %s
' -1 "$line"
done | tee -a "$logfile"
rc=${PIPESTATUS[0]}

printf -- '----- exit code: %d -----
' "$rc" | tee -a "$logfile"
exit "$rc"
