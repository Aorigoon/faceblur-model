#!/bin/bash
K=~/.local/bin/kaggle
LOG=~/workspace/faceblur-model/scratch/ablation-poll.log
B=zainislamicstudio/faceblur-v2-ablation-b-fix
echo "POLL-B-START $(date -u +%H:%M:%S) UTC" >> "$LOG"
for i in $(seq 1 10); do
  S=$($K kernels status "$B" 2>&1 | grep -o 'KernelWorkerStatus\.[A-Z]*' || echo UNKNOWN)
  echo "$(date -u +%H:%M:%S) B $S" >> "$LOG"
  case "$S" in *COMPLETE*|*FAILED*|*CANCELLED*) break;; esac
  sleep 240
done
echo "POLL-B-DONE $(date -u +%H:%M:%S) UTC" >> "$LOG"
