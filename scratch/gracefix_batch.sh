#!/bin/bash
# Grace-fix experiment batch — all runs from eval/vlog_tflite_cache
# (10fps TFLite detections, NO re-inference, CPU only).
# Run AFTER the grace-2.0 regression re-run reproduces the saved
# baseline exactly. Sequential: the VM has ~1.5 shared CPUs.
set -u
cd ~/workspace/faceblur-model || exit 1
PY=.venv-track/bin/python
BASE="$PY code/eval_vlog_tflite.py --cache-dir eval/vlog_tflite_cache --detect-fps 10 --score-thresh 0.15 --cls-only"
LOG=/tmp/gracefix_batch.log
: > "$LOG"

run() {  # $1 = label, $2... = extra args
  local label="$1"; shift
  echo "=== $label  $(date +%H:%M:%S) ===" | tee -a "$LOG"
  # shellcheck disable=SC2086
  $BASE "$@" >> "$LOG" 2>&1
  echo "=== $label done $(date +%H:%M:%S) rc=$? ===" | tee -a "$LOG"
}

# 1) grace-1.0 baseline regression (must reproduce eval/vlog_tflite_best)
run rerun_g10 --out /tmp/gracefix_rerun_g10 --grace 1.0
# 2) fix (a) re-ID last-det @ 2.0s
run g20_reidld --out eval/vlog_tflite_g20_reidld --grace 2.0 --reid-last-det
# 3) fix (b) freeze @ 2.0s
run g20_freeze --out eval/vlog_tflite_g20_freeze --grace 2.0 --freeze-grace
# 4) combined @ 2.0s
run g20_both --out eval/vlog_tflite_g20_both --grace 2.0 --reid-last-det --freeze-grace
# 5) fix (a) @ 1.0s (control)
run g10_reidld --out eval/vlog_tflite_g10_reidld --grace 1.0 --reid-last-det
# 6) fix (b) @ 1.0s (control)
run g10_freeze --out eval/vlog_tflite_g10_freeze --grace 1.0 --freeze-grace
# 7) combined @ 1.0s (control)
run g10_both --out eval/vlog_tflite_g10_both --grace 1.0 --reid-last-det --freeze-grace

echo "=== BATCH COMPLETE $(date +%H:%M:%S) ===" | tee -a "$LOG"
