#!/usr/bin/env bash
# DAgger distillation, one round per process, until every round is done.
#
#   scripts/distill_rounds.sh outputs/distill/<run> --slot 2 [more `seat-distill run` options]
#
# `seat-distill run --stop-after 1` exits with 3 while rounds remain and resumes from the run directory, so a
# killed loop can simply be started again. The log goes to <run>.log.
set -u
cd "$(dirname "$0")/.."
out="$1"
shift
mkdir -p "$(dirname "$out")"
while true; do
  PYTHONDONTWRITEBYTECODE=1 uv run seat-distill run --out "$out" --stop-after 1 "$@" >> "$out.log" 2>&1
  code=$?
  if [ "$code" -ne 3 ]; then
    exit "$code"
  fi
done
