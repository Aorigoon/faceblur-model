#!/bin/bash
# Monitor agent poll loop for face-blur v4 training kernel.
# Polls status every 15 min until terminal (COMPLETE/FAILED/ERROR/CANCELLED)
# or 429 (hard stop) or 7 iterations (~1h45m — runtime SIGTERMs background
# exec at ~2h, so the monitor restarts this loop each cycle).
echo "POLL-RESTART $(date -u +%F\ %H:%M:%S) UTC" >> "$LOG"
K=~/.local/bin/kaggle
LOG=~/workspace/faceblur-model/scratch/poll-v4.log
KERNEL=zainislamicstudio/faceblur-v4-person-upper-part-train
echo "POLL-START $(date -u +%F\ %H:%M:%S) UTC (push ~00:07 PKT 23 Nov; RUNNING confirmed 00:14 PKT)" >> "$LOG"
S=UNKNOWN
for i in $(seq 1 7); do
  OUT=$($K kernels status "$KERNEL" 2>&1)
  S=$(echo "$OUT" | grep -o 'KernelWorkerStatus\.[A-Z]*' || echo UNKNOWN)
  echo "$(date -u +%F\ %H:%M:%S) $S" >> "$LOG"
  if echo "$OUT" | grep -qi '429\|rate limit\|too many requests'; then
    echo "$(date -u +%F\ %H:%M:%S) RATE_LIMIT_429_HARD_STOP" >> "$LOG"
    break
  fi
  case "$S" in *COMPLETE*|*FAILED*|*ERROR*|*CANCELLED*) break;; esac
  sleep 900
done
echo "POLL-DONE $(date -u +%F\ %H:%M:%S) UTC terminal=$S" >> "$LOG"
echo "TERMINAL_STATUS=$S"
