#!/bin/bash
# Runs Tests 1A then 1B: for each design dev -> select -> eval (rules F2 order).  Usage: bash scripts/chain_test1.sh
export PYTHONDONTWRITEBYTECODE=1
cd "$(dirname "$0")/.."
for d in 1 1b 3 2 4 5 6a 6b; do
  echo "=== design $d: dev $(date)"; python scripts/run_test1.py dev $d || exit 1
  echo "=== design $d: select $(date)"; python scripts/run_test1.py select $d || exit 1
  echo "=== design $d: eval $(date)"; python scripts/run_test1.py eval $d || exit 1
  python scripts/analyze_test1.py $d --check-ext
done
echo "=== chain finished $(date)"
