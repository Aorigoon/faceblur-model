#!/usr/bin/env python3
"""Blur-clipping experiment on the v5 cache (CPU only, no re-inference).

IDEA: v5's tight-box training barely shrank predictions (median area
0.99x v4) but cost 10.5% recall. Instead of training smaller boxes,
keep detection LOOSE (good recall) and paint the blur only on the
TOP portion of each tracked box (the head region).

Replays the best tracker config (TFLite INT8 v5, cls-only, 10fps,
2.0s grace, freeze_grace, reid_last_det, plain IoU, max_box_frac
0.9, @0.15) over the cached v5 detections
(eval/vlog_tflite_cache_v5/) — NO re-inference. The clip is applied
in THIS script only (tracker.py untouched): each blur box is cut to
its top frac before painting. The tracker's 15% pad then extends a
small margin below the clip line, and the feather softens the edge.

Part A (--frames): before/after demo frames at clip fractions 0.55
and 0.65 for london t19s, vlogger t20s, nyc t19s, tokyo t20s.
Part B (--clip FRAC): ONE 10s H.264 London clip at the chosen
fraction (run after eye-checking Part A).

Run: .venv-track/bin/python scratch/demo_v5_clip.py --frames
     .venv-track/bin/python scratch/demo_v5_clip.py --clip 0.55
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np  # noqa: F401  (tracker imports numpy)
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "code"))
from tracker import FaceTracker  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
CLIPS = os.path.join(ROOT, "data/vlog-clips/clips")
CACHE = os.path.join(ROOT, "eval/vlog_tflite_cache_v5")
OUT = os.path.join(ROOT, "eval/vlog_tflite_v5_clip")
FRAMES_OUT = os.path.join(OUT, "demo-frames")
TARGETS = [("london_oxford", 19.0), ("vlogger_saopaulo", 20.0),
           ("nyc_times_square", 19.0), ("tokyo_shibuya", 20.0)]
FRACS = [0.55, 0.65]
GRACE = 2.0
SCRATCH = os.path.join(os.path.dirname(__file__), "demo_clip_v5_clip")


def load_cache(slug):
    with open(os.path.join(CACHE, f"{slug}.json")) as f:
        return json.load(f)


def make_tracker(fps):
    return FaceTracker(fps=fps, grace_period_s=GRACE,
                       max_box_frac=0.9, reid_last_det=True,
                       freeze_grace=True, freeze_after_s=0.15)


def clip_boxes_top(blur_boxes, frac):
    """Cut each blur box to its top `frac` (head region). The
    tracker's 15% pad + feather then extend a small margin below
    the cut line. Returns NEW dicts; input untouched."""
    out = []
    for b in blur_boxes:
        x1, y1, x2, y2 = [float(v) for v in b["box"]]
        nb = dict(b)
        nb["box"] = [x1, y1, x2, y1 + frac * (y2 - y1)]
        out.append(nb)
    return out


def replay_to_target(slug, t_sec):
    """Replay the tracker to the target frame; return (blur_boxes,
    fps, w, h). Tracking is independent of the clip fraction."""
    cached = load_cache(slug)
    fps, w, h = cached["fps"], cached["width"], cached["height"]
    detect_every = cached["detect_every"]
    target = int(t_sec * fps)
    dets_by_frame = {int(k): v
                     for k, v in cached["detections"].items()}
    tracker = make_tracker(fps)
    blur_boxes = []
    for frame_idx in range(target + 1):
        dets = dets_by_frame.get(frame_idx, []) \
            if frame_idx % detect_every == 0 else []
        blur_boxes = tracker.update(
            dets, t=frame_idx / fps, frame_idx=frame_idx,
            frame_size=(w, h))
    return blur_boxes, tracker, fps, w, h


def demo_frames():
    os.makedirs(FRAMES_OUT, exist_ok=True)
    for slug, t_sec in TARGETS:
        t0 = time.time()
        blur_boxes, tracker, fps, w, h = replay_to_target(slug, t_sec)
        before = os.path.join(
            FRAMES_OUT, f"{slug}_t{int(t_sec)}s_before.jpg")
        subprocess.run(
            ["ffmpeg", "-v", "error", "-ss", str(t_sec), "-i",
             os.path.join(CLIPS, f"{slug}.mp4"), "-frames:v", "1",
             "-q:v", "2", before], check=True)
        pil = Image.open(before).convert("RGB")
        for frac in FRACS:
            tag = f"clip{int(frac * 100)}"
            after = os.path.join(
                FRAMES_OUT,
                f"{slug}_t{int(t_sec)}s_after_{tag}.jpg")
            clipped = clip_boxes_top(blur_boxes, frac)
            tracker.apply_blur(pil, clipped).save(after, quality=90)
            print(f"[frames] {slug} t={int(t_sec)}s {tag}: "
                  f"{len(clipped)} blur boxes -> {after}",
                  flush=True)
        print(f"[frames] {slug} done in {time.time() - t0:.1f}s",
              flush=True)


def demo_clip(frac):
    slug = "london_oxford"
    tag = f"clip{int(frac * 100)}"
    cached = load_cache(slug)
    fps, w, h = cached["fps"], cached["width"], cached["height"]
    detect_every = cached["detect_every"]
    n_clip_frames = int(10.0 * fps)  # 599 at 59.94fps
    raw_dir = os.path.join(SCRATCH, "raw")
    blur_dir = os.path.join(SCRATCH, "blurred")
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(blur_dir, exist_ok=True)
    print(f"[clip] extracting first {n_clip_frames} frames "
          f"({w}x{h} @ {fps:.2f}fps)...", flush=True)
    t0 = time.time()
    subprocess.run(
        ["ffmpeg", "-v", "error", "-i",
         os.path.join(CLIPS, f"{slug}.mp4"),
         "-frames:v", str(n_clip_frames), "-q:v", "2",
         os.path.join(raw_dir, "%04d.jpg")], check=True)
    print(f"[clip] extracted in {time.time() - t0:.1f}s", flush=True)

    dets_by_frame = {int(k): v
                     for k, v in cached["detections"].items()}
    tracker = make_tracker(fps)
    t0 = time.time()
    n_boxes_total = 0
    for frame_idx in range(n_clip_frames):
        dets = dets_by_frame.get(frame_idx, []) \
            if frame_idx % detect_every == 0 else []
        blur_boxes = tracker.update(
            dets, t=frame_idx / fps, frame_idx=frame_idx,
            frame_size=(w, h))
        clipped = clip_boxes_top(blur_boxes, frac)
        n_boxes_total += len(clipped)
        pil = Image.open(
            os.path.join(raw_dir, f"{frame_idx + 1:04d}.jpg")
        ).convert("RGB")
        tracker.apply_blur(pil, clipped).save(
            os.path.join(blur_dir, f"{frame_idx + 1:04d}.jpg"),
            quality=90)
        if (frame_idx + 1) % 150 == 0:
            print(f"[clip] blurred {frame_idx + 1}/{n_clip_frames} "
                  f"frames ({time.time() - t0:.1f}s)", flush=True)
    print(f"[clip] all frames blurred in {time.time() - t0:.1f}s, "
          f"mean {n_boxes_total / n_clip_frames:.1f} boxes/frame",
          flush=True)

    clip_out = os.path.join(
        OUT, f"demo_clip_london_oxford_10s_{tag}.mp4")
    t0 = time.time()
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y",
         "-framerate", "60000/1001", "-i",
         os.path.join(blur_dir, "%04d.jpg"),
         "-c:v", "libx264",
         "-vf", "scale=in_range=pc:out_range=tv,format=yuv420p",
         "-crf", "20", "-movflags", "+faststart", clip_out],
        check=True)
    print(f"[clip] encoded in {time.time() - t0:.1f}s -> {clip_out} "
          f"({os.path.getsize(clip_out)} bytes)", flush=True)
    shutil.rmtree(SCRATCH)
    print("[clip] scratch frames cleaned up", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", action="store_true")
    ap.add_argument("--clip", type=float, default=None,
                    help="clip fraction for the London 10s clip")
    args = ap.parse_args()
    t0 = time.time()
    if args.frames:
        demo_frames()
    if args.clip is not None:
        assert 0.0 < args.clip <= 1.0, "clip fraction must be (0, 1]"
        demo_clip(args.clip)
    if not args.frames and args.clip is None:
        ap.print_help()
        sys.exit(1)
    print(f"DONE in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
