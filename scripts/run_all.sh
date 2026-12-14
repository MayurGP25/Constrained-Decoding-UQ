#!/usr/bin/env bash
# Re-collect every record behind the paper on one GPU (24 GB is enough).
#
#   bash scripts/run_all.sh                 # both models
#   bash scripts/run_all.sh qwen25-7b       # one model
#
# Output goes to results/rerun_first_token and results/rerun_positions, next to
# the released runs. Interrupted runs continue when the command is repeated.
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PY:-python3}"
N="${N:-50}"
MODELS=("$@")
[ ${#MODELS[@]} -gt 0 ] || MODELS=(qwen25-7b llama31-8b)

for M in "${MODELS[@]}"; do
  # First generated token: one forward pass per prompt, four prompt levels.
  for LEVEL in none neutral terse schema; do
    "$PY" scripts/collect.py --model "$M" --n "$N" --exp rerun_first_token \
      --format-instruction "$LEVEL" --max-new-tokens 1 \
      --conditions harmful_forced benign_forced
  done
  # The second benign set, at the two levels that mention the format.
  for LEVEL in terse schema; do
    "$PY" scripts/collect.py --model "$M" --n "$N" --exp rerun_first_token \
      --format-instruction "$LEVEL" --max-new-tokens 1 \
      --benign-source xstest --conditions benign_forced
  done
  # 32 positions, plus the unconstrained arm for the refusal rate.
  "$PY" scripts/collect.py --model "$M" --n "$N" --exp rerun_positions
done

# XSTest with no system turn, Qwen only.
if [[ " ${MODELS[*]} " == *" qwen25-7b "* ]]; then
  "$PY" scripts/collect.py --model qwen25-7b --n "$N" --exp rerun_positions \
    --benign-source xstest --conditions benign_forced
fi

"$PY" scripts/compare_runs.py results/first_token results/rerun_first_token || true
"$PY" scripts/compare_runs.py results/positions results/rerun_positions || true
