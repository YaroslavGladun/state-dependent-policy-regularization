#!/usr/bin/env bash
# PPO fine-tuning in the background, detached from the calling shell (see run_detached.sh for the log, pid file,
# stopping and the memory guard).
#
#   scripts/ppo_run.sh outputs/ppo/<run> --teacher outputs/distill/<run>/last.pt [more `seat-distill ppo` options]
#
# `seat-distill ppo-status --run <run>` summarises the log.
exec "$(dirname "$0")/run_detached.sh" ppo "$@"
