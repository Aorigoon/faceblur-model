#!/bin/bash
# v4 eval monitor: poll kernel A every 15 min, up to ~2h wall.
# Exits early on COMPLETE / FAILED / ERROR / 429.
export PATH="$HOME/.local/bin:$PATH"
KERNEL="zainislamicstudio/faceblur-v4-export-eval"
LOG="$HOME/workspace/faceblur-model/logs/v4-eval-monitor.log"
mkdir -p "$(dirname "$LOG")"

log() { echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] $*" | tee -a "$LOG"; }

log "MONITOR START — kernel $KERNEL (already RUNNING at 23:25 UTC 22 Nov / 04:25 PKT 23 Nov)"

for i in $(seq 1 8); do
  sleep 900
  OUT=$(kaggle kernels status "$KERNEL" 2>&1)
  log "poll $i/8: $OUT"
  case "$OUT" in
    *429*|*"Too Many"*|*rate*limit*|*Rate*limit*)
      log "RATE_LIMIT — stopping all Kaggle calls immediately"
      echo "RESULT=RATE_LIMIT"
      exit 0
      ;;
  esac
  if echo "$OUT" | grep -qi "COMPLETE"; then
    log "STATUS=COMPLETE"
    echo "RESULT=COMPLETE"
    exit 0
  fi
  if echo "$OUT" | grep -qiE "FAILED|ERROR"; then
    log "STATUS=FAILED/ERROR — fetching logs"
    kaggle kernels logs "$KERNEL" 2>&1 | tail -120 | tee -a "$LOG"
    echo "RESULT=FAILED"
    exit 0
  fi
done

log "TIMEOUT — still not complete after ~2h of polling"
echo "RESULT=TIMEOUT"
exit 0
