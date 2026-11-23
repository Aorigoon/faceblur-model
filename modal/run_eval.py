#!/usr/bin/env python3
"""Run a FaceBlur eval script with CLS-ONLY scoring (v2-adopted rule).

Patches train.CFG["score_thresh"] and the target module's
decode_detections binding to the cls-only decoder
(cls_decode.decode_detections_cls), then calls the target's main().
code/train.py is NOT modified — the patch lives only in this process.

Usage (run from the code dir, e.g. /data/code on Modal):
  python run_eval.py train --eval-only --data-dir ... --ckpt-dir ...
  python run_eval.py eval_vlog --ckpt ... --clips-dir ... --out ...
  python run_eval.py eval_tflite_map --tflite ... --ckpt ... --out ...

Score threshold: FB_SCORE_THRESH env (default 0.25). Note eval_vlog
overrides the threshold from its own --score-thresh arg, so pass
--score-thresh 0.25 explicitly there too.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train  # noqa: E402
from cls_decode import decode_detections_cls  # noqa: E402


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        raise SystemExit(
            "usage: run_eval.py {train|eval_vlog|eval_tflite_map} "
            "[target args...]")
    target, rest = argv[0], argv[1:]
    thresh = float(os.environ.get("FB_SCORE_THRESH", "0.25"))
    # train.CFG is the SAME dict object the eval scripts imported, so
    # this patch reaches train.main() and eval_tflite_map.main().
    train.CFG["score_thresh"] = thresh
    # train.evaluate_map looks up decode_detections in train's own
    # namespace at call time, so patching the module attribute works.
    train.decode_detections = decode_detections_cls
    print(f"[run_eval] cls-only scoring, score_thresh={thresh}, "
          f"target={target}", flush=True)
    if target == "train":
        train.main(rest)
    elif target == "eval_vlog":
        import eval_vlog
        # eval_vlog bound decode_detections at import time; patch
        # ITS namespace too (and pass --score-thresh on the CLI —
        # eval_vlog overrides cfg from its own arg).
        eval_vlog.decode_detections = decode_detections_cls
        eval_vlog.main(rest)
    elif target == "eval_tflite_map":
        import eval_tflite_map
        eval_tflite_map.decode_detections = decode_detections_cls
        eval_tflite_map.main(rest)
    else:
        raise SystemExit(f"unknown target: {target} "
                         "(want train|eval_vlog|eval_tflite_map)")


if __name__ == "__main__":
    main()
