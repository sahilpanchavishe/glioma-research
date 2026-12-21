#!/bin/bash
# Day 5 on the Mac. Safe to stop (Ctrl-C) and rerun: finished runs are skipped.
set -eo pipefail
exec </dev/null  # Python cannot start if the launching Terminal has closed
cd "$(dirname "$0")"
PY=.venv/bin/python
[ -x "$PY" ] || { echo "No .venv here; follow README local setup first"; exit 1; }
for f in splits.json pairs.json; do
  [ -f "reports/day2_private/$f" ] || { echo "Missing reports/day2_private/$f (frozen Day 2 files)"; exit 1; }
done
mkdir -p reports/day5_private
$PY -m unittest discover -s tests
for stage in check diagnose temporal; do
  if command -v caffeinate >/dev/null; then RUN="caffeinate -i $PY"; else RUN=$PY; fi
  $RUN src/day5_run.py --stage $stage 2>&1 | tee -a reports/day5_private/run.log
done
$PY src/day5_report.py
echo "Done. Open reports/day5_temporal.md"
