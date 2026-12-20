#!/usr/bin/env bash
# Wait until no process uses the GPU for QUIET_S seconds in a row, then run the given command.
# For the shared HANDS PC GPU (RTX 3060, 12 GB): other people's evaluation queues start their next job ~5 s after the
# last one ends, so a short gap is not "free". Nothing is stopped or changed: nvidia-smi is only read.
#
#   scripts/gpu_wait.sh [--quiet_s 300] [--poll_s 30] [--log FILE] -- command args...
set -u
QUIET=300
POLL=30
LOG=""
while [ $# -gt 0 ]; do
  case "$1" in
    --quiet_s) QUIET=$2; shift 2 ;;
    --poll_s) POLL=$2; shift 2 ;;
    --log) LOG=$2; shift 2 ;;
    --) shift; break ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done
[ $# -gt 0 ] || { echo "no command given (after --)" >&2; exit 2; }

say() {
  local m
  m="$(date '+%F %T') $*"
  echo "$m"
  if [ -n "$LOG" ]; then echo "$m" >> "$LOG"; fi
}

say "waiting for the GPU: no compute process for ${QUIET}s (poll ${POLL}s), then: $*"
free_since=""
while true; do
  if apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); then
    n=$(printf '%s\n' "$apps" | grep -c '[0-9]')
  else
    n=-1  # nvidia-smi failed: never read that as free
  fi
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)
  if [ "$n" -eq 0 ]; then
    if [ -z "$free_since" ]; then
      free_since=$(date +%s)
      say "GPU free (memory used ${used} MiB), watching for ${QUIET}s"
    fi
    if [ $(( $(date +%s) - free_since )) -ge "$QUIET" ]; then
      say "GPU free for ${QUIET}s (memory used ${used} MiB) -> start"
      break
    fi
  else
    if [ -n "$free_since" ]; then say "GPU busy again (${n} processes, ${used} MiB)"; fi
    free_since=""
  fi
  sleep "$POLL"
done
"$@"
rc=$?
say "command exited with ${rc}"
exit "$rc"
