#!/bin/bash
# Day 6 locked test. Run once. Safe to restart: finished runs are skipped.
set -eo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python
mkdir -p reports/day6_private/lockbox
if [ "$1" != "inner" ]; then
  if pgrep -f "day6_lockbox.py|day6_run.py" >/dev/null; then echo "Something is already running"; exit 1; fi
  if command -v caffeinate >/dev/null; then WRAP="caffeinate -is"; else WRAP=""; fi
  nohup $WRAP ./run_lockbox.sh inner </dev/null >>reports/day6_private/lockbox/console.log 2>&1 &
  echo "Locked test started in the background. Progress:"
  echo "  tail -3 ~/Research/glioma-research/reports/day6_private/lockbox/console.log"
  exit 0
fi
echo "=== Locked test start $(date) ==="
for stage in cache train report; do $PY src/day6_lockbox.py --stage $stage; done
echo "Done. Open reports/day6_lockbox.md"
