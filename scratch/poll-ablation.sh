#!/bin/bash
# Poll ablation A until terminal, then push B and poll it. Logs timestamps.
K=~/.local/bin/kaggle
LOG=~/workspace/faceblur-model/scratch/ablation-poll.log
A=zainislamicstudio/faceblur-v2-ablation-a-control
echo "POLL-START $(date -u +%H:%M:%S) UTC" >> "$LOG"
for i in $(seq 1 12); do
  S=$($K kernels status "$A" 2>&1 | grep -o 'KernelWorkerStatus\.[A-Z]*' || echo UNKNOWN)
  echo "$(date -u +%H:%M:%S) A $S" >> "$LOG"
  case "$S" in *COMPLETE*|*FAILED*|*CANCELLED*) break;; esac
  sleep 240
done
echo "$(date -u +%H:%M:%S) A terminal: $S — pushing B" >> "$LOG"
cd ~/workspace/faceblur-model/kaggle
$K kernels push -p ablation-b >> "$LOG" 2>&1
B=$($K kernels list --user zainislamicstudio --sort-by dateRun --page-size 5 2>/dev/null | grep -i "ablation-b\|ablation b" | awk '{print $1}' | head -1)
echo "$(date -u +%H:%M:%S) B slug: $B" >> "$LOG"
for i in $(seq 1 12); do
  S=$($K kernels status "$B" 2>&1 | grep -o 'KernelWorkerStatus\.[A-Z]*' || echo UNKNOWN)
  echo "$(date -u +%H:%M:%S) B $S" >> "$LOG"
  case "$S" in *COMPLETE*|*FAILED*|*CANCELLED*) break;; esac
  sleep 240
done
echo "POLL-DONE $(date -u +%H:%M:%S) UTC" >> "$LOG"
