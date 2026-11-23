#!/usr/bin/env python3
"""Local v4 test for eval_vlog.py changes (NO Kaggle, NO real clips).

The 4 eval clips live on Kaggle, so this tests what CAN be tested
locally:
  (A) detect_frame with --cls-only vs prod scoring on real WIDER
      images with v4 best.pt — cls-only must return a superset-ish
      count (score_cls >= score_cls*score_ctr at the same thresh).
  (B) Full eval_clip end-to-end on a synthetic 6s clip (model load,
      5fps detect, tracker with --max-box-frac 0.9, demo frames,
      vlog_eval.json with the new verdict fields).
  (C) --max-box-frac plumbing: FaceTracker receives the value.

Run: ~/workspace/bg-removal-venv/bin/python scratch/test_v4_eval_vlog.py
"""
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "code"))
import torch  # noqa: E402
import eval_vlog  # noqa: E402
from train import CFG  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
CKPT = os.path.join(ROOT, "kaggle/train-v4/output/checkpoints/best.pt")
WIDER = os.path.join(ROOT, "scratch/wider-val/images")


def main():
    device = torch.device("cpu")
    model = eval_vlog.load_model(CKPT, device)
    cfg = dict(CFG)
    cfg.update(img_size=384, score_thresh=0.15)

    # (A) cls-only vs prod on 3 real WIDER images.
    print("=== (A) detect_frame cls-only vs prod @0.15 ===")
    imgs = []
    for root, _, names in os.walk(WIDER):
        for n in sorted(names):
            if n.lower().endswith(".jpg"):
                imgs.append(os.path.join(root, n))
        if len(imgs) >= 3:
            break
    imgs = imgs[:3]
    for path in imgs:
        frame = cv2.imread(path)
        d_prod = eval_vlog.detect_frame(model, frame, cfg, device, 384,
                                        cls_only=False)
        d_cls = eval_vlog.detect_frame(model, frame, cfg, device, 384,
                                       cls_only=True)
        print(f"{os.path.basename(path)}: prod={len(d_prod)} "
              f"cls-only={len(d_cls)}")
        assert len(d_cls) >= len(d_prod), \
            "cls-only must not detect FEWER than prod at same thresh"
    print("(A) PASS: cls-only >= prod detections on all 3 images")

    # (B) synthetic clip end-to-end.
    print("=== (B) eval_clip on synthetic 6s clip ===")
    out_dir = os.path.join(ROOT, "scratch/v4_vlog_smoke")
    os.makedirs(os.path.join(out_dir, "demo-frames"), exist_ok=True)
    clip_path = os.path.join(out_dir, "synth_test.mp4")
    w, h, fps = 640, 360, 30.0
    writer = cv2.VideoWriter(clip_path,
                             cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (w, h))
    # 6 s (180 frames): demo_times [5, 20, 35]s hit frame 150 only,
    # so exactly one before/after demo-frame pair is saved.
    for i in range(180):
        frame = np.full((h, w, 3), 60, dtype=np.uint8)
        cx = 100 + i * 2
        cv2.ellipse(frame, (cx, 180), (40, 90), 0, 0, 360,
                    (200, 180, 160), -1)
        cv2.circle(frame, (cx, 110), 25, (210, 190, 170), -1)
        writer.write(frame)
    writer.release()

    class Args:
        detect_fps = 5.0
        grace = 0.6
        cls_only = True
        max_box_frac = 0.9
        img_size = 384
        demo_clip = "synth_test"
        demo_clip_secs = 5

    metrics = eval_vlog.eval_clip(clip_path, model, cfg, device,
                                  out_dir, Args())
    print(json.dumps({k: metrics[k] for k in (
        "clip", "decoder", "max_box_frac", "score_thresh",
        "n_detect_frames", "n_detections", "tracks_formed",
        "flicker_rate", "any_face_visible_unblurred",
        "dropped_oversize", "demo_frames")}, indent=2))
    assert metrics["decoder"] == "cls-only"
    assert metrics["max_box_frac"] == 0.9
    assert "any_face_visible_unblurred" in metrics
    assert metrics["n_detect_frames"] == 30, metrics["n_detect_frames"]
    assert len(metrics["demo_frames"]) == 2, metrics["demo_frames"]
    demo_clip = os.path.join(out_dir, "demo_clip_synth_test_5s.mp4")
    assert os.path.exists(demo_clip), "demo clip not written"
    print(f"(B) PASS: demo clip {os.path.getsize(demo_clip)} B, "
          "verdict fields present")

    # (C) tracker plumbing check (max_box_frac reaches FaceTracker).
    from tracker import FaceTracker
    tr = FaceTracker(fps=30.0, max_box_frac=0.9)
    assert tr.max_box_frac == 0.9
    print("(C) PASS: FaceTracker(max_box_frac=0.9) plumbed")
    print("ALL V4 EVAL_VLOG TESTS PASSED")


if __name__ == "__main__":
    main()
