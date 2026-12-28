#!/usr/bin/env bash
# Paired evaluation (the DiT against teacher checkpoints on the same cohorts), two cohorts per process, until every
# cohort is done.
#
#   scripts/distill_eval.sh outputs/distill/<run> [more `seat-distill eval` options]
#
# `seat-distill eval --stop-after N` exits with 3 while cohorts remain and reuses the cohorts already in <run>/paired,
# so a killed loop can simply be started again. The log goes to <run>.eval.log.
set -u
cd "$(dirname "$0")/.."
run="$1"
shift
while true; do
  PYTHONDONTWRITEBYTECODE=1 uv run seat-distill eval --run "$run" --stop-after 2 "$@" >> "$run.eval.log" 2>&1
  code=$?
  if [ "$code" -ne 3 ]; then
    exit "$code"
  fi
done
