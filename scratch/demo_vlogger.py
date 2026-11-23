#!/usr/bin/env python3
"""Demo frames + 10s demo clip for the vlogger-style eval clip.

Clip: data/vlog-clips/clips/vlogger_saopaulo.mp4 — 40s trim
(t=235-275s) of the Raja Bhaiya Travels Sao Paulo vlog
(https://www.youtube.com/watch?v=qB-LJ2t5YjI), EVAL-ONLY.
Vlogger selfie on a busy street, 1280x720 @ 25fps.

Config (same best config as eval/vlog_tflite_g20_both):
TFLite INT8, cls-only, 10fps nominal detect (25fps source ->
detect_every=2 -> 12.5fps actual), 2.0s grace, freeze_grace,
reid_last_det, plain IoU, max_box_frac 0.9, @0.15.

Replays the tracker over the cached TFLite detections
(eval/vlog_tflite_cache_vlogger/) — NO re-inference.

Part A: before/after demo frames at t=5s, 20s, 35s (in-clip).
Part B: demo_clip_vlogger_saopaulo_10s.mp4 — the FIRST 10s of the
clip with blur painted on every frame (same convention as the
London clip), H.264 + yuv420p + faststart. The encode uses an
explicit range conversion (JPEG frames are full-range) so the
output pix_fmt is yuv420p, not yuvj420p.

Run: .venv-track/bin/python scratch/demo_vlogger.py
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
CACHE = os.path.join(ROOT, "eval/vlog_tflite_cache_vlogger")
OUT = os.path.join(ROOT, "eval/vlog_tflite_vlogger")
FRAMES_OUT = os.path.join(OUT, "demo-frames")
SLUG = "vlogger_saopaulo"
TARGETS = [5.0, 20.0, 35.0]
GRACE = 2.0
SCRATCH = os.path.join(os.path.dirname(__file__), "demo_clip_vlogger")


def load_cache(slug):
    with open(os.path.join(CACHE, f"{slug}.json")) as f:
        return json.load(f)


def make_tracker(fps):
    return FaceTracker(fps=fps, grace_period_s=GRACE,
                       max_box_frac=0.9, reid_last_det=True,
                       freeze_grace=True, freeze_after_s=0.15)


def demo_frames():
    os.makedirs(FRAMES_OUT, exist_ok=True)
    cached = load_cache(SLUG)
    fps, w, h = cached["fps"], cached["width"], cached["height"]
    detect_every = cached["detect_every"]
    dets_by_frame = {int(k): v
                     for k, v in cached["detections"].items()}
    for t_sec in TARGETS:
        t0 = time.time()
        target = int(t_sec * fps)
        tracker = make_tracker(fps)
        blur_boxes = []
        for frame_idx in range(target + 1):
            dets = dets_by_frame.get(frame_idx, []) \
                if frame_idx % detect_every == 0 else []
            blur_boxes = tracker.update(
                dets, t=frame_idx / fps, frame_idx=frame_idx,
                frame_size=(w, h))
        before = os.path.join(
            FRAMES_OUT, f"{SLUG}_t{int(t_sec)}s_before.jpg")
        subprocess.run(
            ["ffmpeg", "-v", "error", "-ss", str(t_sec), "-i",
             os.path.join(CLIPS, f"{SLUG}.mp4"), "-frames:v", "1",
             "-q:v", "2", before], check=True)
        pil = Image.open(before).convert("RGB")
        after = os.path.join(
            FRAMES_OUT, f"{SLUG}_t{int(t_sec)}s_after.jpg")
        tracker.apply_blur(pil, blur_boxes).save(after, quality=90)
        print(f"[frames] {SLUG} t={int(t_sec)}s frame {target}: "
              f"{len(blur_boxes)} blur boxes -> {after} "
              f"({time.time() - t0:.1f}s)", flush=True)


def demo_clip():
    cached = load_cache(SLUG)
    fps, w, h = cached["fps"], cached["width"], cached["height"]
    detect_every = cached["detect_every"]
    n_clip_frames = int(10.0 * fps)  # 250 at 25fps
    raw_dir = os.path.join(SCRATCH, "raw")
    blur_dir = os.path.join(SCRATCH, "blurred")
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(blur_dir, exist_ok=True)
    print(f"[clip] extracting first {n_clip_frames} frames "
          f"({w}x{h} @ {fps:.2f}fps)...", flush=True)
    t0 = time.time()
    subprocess.run(
        ["ffmpeg", "-v", "error", "-i",
         os.path.join(CLIPS, f"{SLUG}.mp4"),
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
        n_boxes_total += len(blur_boxes)
        pil = Image.open(
            os.path.join(raw_dir, f"{frame_idx + 1:04d}.jpg")
        ).convert("RGB")
        tracker.apply_blur(pil, blur_boxes).save(
            os.path.join(blur_dir, f"{frame_idx + 1:04d}.jpg"),
            quality=90)
        if (frame_idx + 1) % 100 == 0:
            print(f"[clip] blurred {frame_idx + 1}/{n_clip_frames} "
                  f"frames ({time.time() - t0:.1f}s)", flush=True)
    print(f"[clip] all frames blurred in {time.time() - t0:.1f}s, "
          f"mean {n_boxes_total / n_clip_frames:.1f} boxes/frame",
          flush=True)

    clip_out = os.path.join(OUT, "demo_clip_vlogger_saopaulo_10s.mp4")
    t0 = time.time()
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y",
         "-framerate", str(fps), "-i",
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
    t0 = time.time()
    demo_frames()
    demo_clip()
    print(f"DONE in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
