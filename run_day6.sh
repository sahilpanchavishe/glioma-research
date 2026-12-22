#!/bin/bash
# Day 6 on the Mac. Safe to stop and rerun: finished work is skipped.
set -eo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python
[ -x "$PY" ] || { echo "No .venv here; follow README local setup first"; exit 1; }
mkdir -p reports/day6_private
if [ "$1" != "inner" ]; then
  if pgrep -f "day6_run.py" >/dev/null; then echo "Day 6 is already running"; exit 1; fi
  if command -v caffeinate >/dev/null; then WRAP="caffeinate -is"; else WRAP=""; fi
  nohup $WRAP ./run_day6.sh inner </dev/null >>reports/day6_private/console.log 2>&1 &
  echo "Day 6 started in the background. You can close Terminal. Progress:"
  echo "  tail -3 ~/Research/glioma-research/reports/day6_private/console.log"
  exit 0
fi
echo "=== Day 6 start $(date) ==="
$PY -m unittest discover -s tests
for stage in prepare cache bench train; do $PY src/day6_run.py --stage $stage; done
$PY src/day6_report.py
echo "Done. Open reports/day6_cv.md"
