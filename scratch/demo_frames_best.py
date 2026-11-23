#!/usr/bin/env python3
"""Eye-check demo frames for the best TFLite tracker config.

Replays the tracker (10fps detect, 1.0s grace, no gate, no
reid-predict) over the cached TFLite detections up to a target
time, then paints the blur onto that frame — the same before/after
evidence as eval_vlog.py's demo frames, but for the shipped TFLite
pipeline + best tracker config.

Run: .venv-track/bin/python scratch/demo_frames_best.py
"""
import json
import os
import subprocess
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "code"))
from tracker import FaceTracker  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
CLIPS = os.path.join(ROOT, "data/vlog-clips/clips")
CACHE = os.path.join(ROOT, "eval/vlog_tflite_cache")
OUT = os.path.join(ROOT, "eval/vlog_tflite_best/demo-frames")
TARGETS = [("london_oxford", 19.0), ("tokyo_shibuya", 20.0),
           ("istanbul_istiklal", 20.0), ("nyc_times_square", 19.0)]
DETECT_FPS = 10.0
GRACE = 1.0


def main():
    os.makedirs(OUT, exist_ok=True)
    for slug, t_sec in TARGETS:
        with open(os.path.join(CACHE, f"{slug}.json")) as f:
            cached = json.load(f)
        fps, w, h = cached["fps"], cached["width"], cached["height"]
        target = int(t_sec * fps)
        eval_every = max(1, int(round(fps / DETECT_FPS)))
        dets_by_frame = {int(k): v
                         for k, v in cached["detections"].items()}
        tracker = FaceTracker(fps=fps, grace_period_s=GRACE,
                              max_box_frac=0.9)
        blur_boxes = []
        for frame_idx in range(target + 1):
            dets = dets_by_frame.get(frame_idx, []) \
                if frame_idx % eval_every == 0 else []
            blur_boxes = tracker.update(
                dets, t=frame_idx / fps, frame_idx=frame_idx,
                frame_size=(w, h))
        # Extract the target frame with ffmpeg.
        before = os.path.join(OUT, f"{slug}_t{int(t_sec)}s_before.jpg")
        subprocess.run(
            ["ffmpeg", "-v", "error", "-ss", str(t_sec), "-i",
             os.path.join(CLIPS, f"{slug}.mp4"), "-frames:v", "1",
             "-q:v", "2", before], check=True)
        pil = Image.open(before).convert("RGB")
        after = os.path.join(OUT, f"{slug}_t{int(t_sec)}s_after.jpg")
        tracker.apply_blur(pil, blur_boxes).save(after, quality=90)
        print(f"{slug} t={int(t_sec)}s frame {target}: "
              f"{len(blur_boxes)} blur boxes -> {after}")


if __name__ == "__main__":
    main()
