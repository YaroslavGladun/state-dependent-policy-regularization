#!/usr/bin/env bash
# A long `seat-distill` run in the background, detached from the calling shell.
#
#   scripts/run_detached.sh <command> <out> [options of `seat-distill <command>`]      (ppo_run.sh, student_run.sh)
#
# The log goes to <out>.log and the id of the run's session to <out>.pid. Stop it with
#   pkill -TERM -s "$(cat <out>.pid)" seat-distill
# The trainer then saves its checkpoint and exits. A memory guard stops the run the same way if it holds more than
# RUN_MEMORY_LIMIT_GB (default 24) of memory.
set -eu
cd "$(dirname "$0")/.."
command="$1"
out="$2"
shift 2
mkdir -p "$(dirname "$out")"
rm -f "$out.pid"
# the run writes its own pid (the leader of its new session, whether or not setsid had to fork to make one)
PYTHONDONTWRITEBYTECODE=1 nohup setsid bash -c 'echo $$ > "$1.pid"; exec uv run seat-distill "$0" --out "$1" "${@:2}"' \
  "$command" "$out" "$@" > "$out.log" 2>&1 < /dev/null &
for _ in $(seq 50); do
  [ -s "$out.pid" ] && break
  sleep 0.1
done
nohup setsid scripts/memory_guard.sh "$(cat "$out.pid")" "${RUN_MEMORY_LIMIT_GB:-${PPO_MEMORY_LIMIT_GB:-24}}" "$out.log" \
  > /dev/null 2>&1 < /dev/null &
echo "started $out (pid $(cat "$out.pid"))"
