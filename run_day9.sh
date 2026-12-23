#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
py=.venv/bin/python
if [[ ! -x "$py" ]]; then echo "Missing project Python. See README.md for setup." >&2; exit 1; fi
"$py" -m unittest discover -s tests -p 'test_day[89].py'
"$py" src/day9.py
