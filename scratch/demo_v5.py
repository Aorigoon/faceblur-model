#!/usr/bin/env python3
"""V5 demo frames + clips (best tracker config, fresh v5 cache).

Config (eval/vlog_tflite_v5/vlog_eval.json): TFLite INT8 v5,
cls-only, 10fps detect, 2.0s grace, freeze_grace, reid_last_det,
plain IoU, max_box_frac 0.9, @0.15.

Replays the tracker over the cached v5 TFLite detections
(eval/vlog_tflite_cache_v5/) — NO re-inference.

Part A: before/after frames — street clips at the same timestamps
as before (london t19s, tokyo t20s, istanbul t20s, nyc t19s) +
vlogger at t5s/t20s/t35s.
Part B: demo clips — London 10s + vlogger 10s (first 10s each),
H.264 + yuv420p + faststart, explicit range conversion (JPEG
frames are full-range; plain -pix_fmt yuv420p comes out yuvj420p).

Run: .venv-track/bin/python scratch/demo_v5.py
"""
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
OUT = os.path.join(ROOT, "eval/vlog_tflite_v5")
FRAMES_OUT = os.path.join(OUT, "demo-frames")
TARGETS = [("london_oxford", 19.0), ("tokyo_shibuya", 20.0),
           ("istanbul_istiklal", 20.0), ("nyc_times_square", 19.0),
           ("vlogger_saopaulo", 5.0), ("vlogger_saopaulo", 20.0),
           ("vlogger_saopaulo", 35.0)]
CLIP_SLUGS = ["london_oxford", "vlogger_saopaulo"]
GRACE = 2.0
SCRATCH = os.path.join(os.path.dirname(__file__), "demo_clip_v5")


def load_cache(slug):
    with open(os.path.join(CACHE, f"{slug}.json")) as f:
        return json.load(f)


def make_tracker(fps):
    return FaceTracker(fps=fps, grace_period_s=GRACE,
                       max_box_frac=0.9, reid_last_det=True,
                       freeze_grace=True, freeze_after_s=0.15)


def demo_frames():
    os.makedirs(FRAMES_OUT, exist_ok=True)
    for slug, t_sec in TARGETS:
        t0 = time.time()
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
        before = os.path.join(
            FRAMES_OUT, f"{slug}_t{int(t_sec)}s_before.jpg")
        subprocess.run(
            ["ffmpeg", "-v", "error", "-ss", str(t_sec), "-i",
             os.path.join(CLIPS, f"{slug}.mp4"), "-frames:v", "1",
             "-q:v", "2", before], check=True)
        pil = Image.open(before).convert("RGB")
        after = os.path.join(
            FRAMES_OUT, f"{slug}_t{int(t_sec)}s_after.jpg")
        tracker.apply_blur(pil, blur_boxes).save(after, quality=90)
        print(f"[frames] {slug} t={int(t_sec)}s frame {target}: "
              f"{len(blur_boxes)} blur boxes -> {after} "
              f"({time.time() - t0:.1f}s)", flush=True)


def demo_clip(slug):
    cached = load_cache(slug)
    fps, w, h = cached["fps"], cached["width"], cached["height"]
    detect_every = cached["detect_every"]
    n_clip_frames = int(10.0 * fps)
    raw_dir = os.path.join(SCRATCH, slug, "raw")
    blur_dir = os.path.join(SCRATCH, slug, "blurred")
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(blur_dir, exist_ok=True)
    print(f"[clip] {slug}: extracting first {n_clip_frames} frames "
          f"({w}x{h} @ {fps:.2f}fps)...", flush=True)
    t0 = time.time()
    subprocess.run(
        ["ffmpeg", "-v", "error", "-i",
         os.path.join(CLIPS, f"{slug}.mp4"),
         "-frames:v", str(n_clip_frames), "-q:v", "2",
         os.path.join(raw_dir, "%04d.jpg")], check=True)
    print(f"[clip] {slug}: extracted in {time.time() - t0:.1f}s",
          flush=True)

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
        n_boxes_total += len(blur_boxes)
        pil = Image.open(
            os.path.join(raw_dir, f"{frame_idx + 1:04d}.jpg")
        ).convert("RGB")
        tracker.apply_blur(pil, blur_boxes).save(
            os.path.join(blur_dir, f"{frame_idx + 1:04d}.jpg"),
            quality=90)
        if (frame_idx + 1) % 150 == 0:
            print(f"[clip] {slug}: blurred {frame_idx + 1}/"
                  f"{n_clip_frames} frames ({time.time() - t0:.1f}s)",
                  flush=True)
    print(f"[clip] {slug}: all frames blurred in "
          f"{time.time() - t0:.1f}s, mean "
          f"{n_boxes_total / n_clip_frames:.1f} boxes/frame",
          flush=True)

    clip_out = os.path.join(OUT, f"demo_clip_{slug}_10s.mp4")
    t0 = time.time()
    framerate = "60000/1001" if abs(fps - 59.94) < 0.1 else str(fps)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y",
         "-framerate", framerate, "-i",
         os.path.join(blur_dir, "%04d.jpg"),
         "-c:v", "libx264",
         "-vf", "scale=in_range=pc:out_range=tv,format=yuv420p",
         "-crf", "20", "-movflags", "+faststart", clip_out],
        check=True)
    print(f"[clip] {slug}: encoded in {time.time() - t0:.1f}s -> "
          f"{clip_out} ({os.path.getsize(clip_out)} bytes)", flush=True)


def main():
    t0 = time.time()
    demo_frames()
    for slug in CLIP_SLUGS:
        demo_clip(slug)
    shutil.rmtree(SCRATCH)
    print("[clip] scratch frames cleaned up", flush=True)
    print(f"DONE in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
