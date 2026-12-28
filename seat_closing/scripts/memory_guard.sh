#!/usr/bin/env bash
# Stop a detached run before it exhausts the machine's memory.
#
#   scripts/memory_guard.sh <session id> <limit in GB> <log file> [<seconds between checks>]
#
# Every process of the session (the `setsid` group a launcher started) is counted. Above the limit the largest one
# gets SIGTERM, which a trainer answers by saving its checkpoint and exiting; the reason is appended to the log.
# The guard ends with the session. On 2026-11-11 a PPO run without it grew to 67 GB and was killed by the kernel.
set -u
session="$1"; limit_gb="$2"; log="$3"; every="${4:-30}"
limit_kb=$(( limit_gb * 1024 * 1024 ))
while [ -n "$(ps -o pid= --sid "$session" 2>/dev/null)" ]; do
  total_kb=$(ps -o rss= --sid "$session" | awk '{ sum += $1 } END { print sum + 0 }')
  if [ "$total_kb" -gt "$limit_kb" ]; then
    largest=$(ps -o pid=,rss= --sid "$session" | sort -k2,2nr | awk 'NR == 1 { print $1 }')
    echo "memory guard: $(( total_kb / 1024 )) MB resident, over the ${limit_gb} GB limit: SIGTERM to pid $largest" >> "$log"
    kill -TERM "$largest"
    exit 0
  fi
  sleep "$every"
done
