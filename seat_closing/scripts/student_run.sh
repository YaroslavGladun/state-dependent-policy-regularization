#!/usr/bin/env bash
# Depth-student DAgger in the background, detached from the calling shell (see run_detached.sh for the log, pid file,
# stopping and the memory guard).
#
#   scripts/student_run.sh outputs/student/<run> --teacher <tcp_state_teacher.pt> [more `seat-distill student` options]
#
# `seat-distill student-status --run <run>` summarises the metrics.
exec "$(dirname "$0")/run_detached.sh" student "$@"
