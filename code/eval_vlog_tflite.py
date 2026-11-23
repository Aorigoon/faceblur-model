#!/usr/bin/env python3
"""Vlog eval for FaceBlur v4 on the INT8 TFLite model (the SHIPPED
pipeline) — CPU ONLY, no torch forward needed for inference.

Same metric definitions as eval_vlog.py (flicker, any_face_visible_
unblurred, max gap, ID switches) and same tracker (tracker.py), but:
  * detection runs through the .tflite via ai_edge_litert (LiteRT
    runtime; tflite-runtime has no cp312 wheel on this VM) with the
    numpy decode from eval_coverage_tflite.py (decode parity fixed
    in this round — see eval/TRACKING-REPORT.md),
  * video frames come from ffmpeg (no cv2 dependency): detect
    frames are extracted at the detect cadence, tracker.update()
    runs per frame index (empty dets on non-detect frames),
  * detections are CACHED per clip (--cache-dir): tracker variants
    (cadence / grace / association) re-run from the cache with NO
    re-inference. The cache is decoded once at the LOWEST threshold
    (0.15); higher thresholds filter by score — exactly equivalent
    to separate decodes (greedy NMS is score-ordered).

Cadence subsampling: a 10fps cache serves a 5fps eval exactly —
detect_every(5fps) == 2 * detect_every(10fps) for every clip fps
(50/59.94/29.97/60), so the 5fps detect frames are a subset of the
10fps frames (frame 0, 12, 24... vs 0, 6, 12, 18...).

Usage:
  # 1) build the detection cache (10fps, thr 0.15) — inference once
  .venv-track/bin/python code/eval_vlog_tflite.py --tflite exports-v4/faceblur-v4-int8-v4.tflite \
      --checkpoint kaggle/train-v4/output/checkpoints/best.pt \
      --clips-dir data/vlog-clips/clips --cache-dir eval/vlog_tflite_cache \
      --detect-fps 10 --score-thresh 0.15 --cls-only --build-cache-only
  # 2) run tracker variants from the cache (no inference)
  .venv-track/bin/python code/eval_vlog_tflite.py --cache-dir eval/vlog_tflite_cache \
      --out eval/vlog_tflite_5fps --detect-fps 5 --grace 0.6 --cls-only
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tracker import FaceTracker, box_iou  # noqa: E402
import eval_coverage_tflite as ect  # noqa: E402
from export import ExportWrapper, load_model  # noqa: E402
from model import FaceBlurNet  # noqa: E402
import torch  # noqa: E402  (only for output matching + analyse import)

from eval_vlog import (analyse_events, analyse_grace_linger,  # noqa: E402
                     analyse_hidden_flicker)


def ffprobe_clip(clip_path):
    """(fps, n_frames, width, height) via ffprobe."""
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0",
           "-show_entries", "stream=width,height,r_frame_rate,"
           "nb_frames,duration",
           "-of", "json", clip_path]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True)
    st = json.loads(out.stdout)["streams"][0]
    num, den = st["r_frame_rate"].split("/")
    fps = float(num) / float(den)
    n_frames = int(st.get("nb_frames") or
                   round(float(st["duration"]) * fps))
    return fps, n_frames, int(st["width"]), int(st["height"])


def extract_detect_frames(clip_path, detect_every, tmp_dir, slug):
    """Extract frames 0, detect_every, 2*detect_every, ... as JPEGs.
    Returns {frame_idx: path}. Uses ffmpeg select (exact frame
    indices, same as eval_vlog.py's frame_idx % detect_every == 0)."""
    os.makedirs(tmp_dir, exist_ok=True)
    pattern = os.path.join(tmp_dir, f"{slug}_%06d.jpg")
    cmd = ["ffmpeg", "-v", "error", "-i", clip_path,
           "-vf", f"select='not(mod(n\\,{detect_every}))'",
           "-vsync", "0", pattern]
    subprocess.run(cmd, check=True)
    # ffmpeg numbers extracted frames sequentially from 1; map back
    # to source frame indices (0, K, 2K, ...).
    files = sorted(f for f in os.listdir(tmp_dir)
                   if f.startswith(slug + "_") and f.endswith(".jpg"))
    return {i * detect_every: os.path.join(tmp_dir, f)
            for i, f in enumerate(files)}


class TFLiteDetector:
    """INT8 .tflite + numpy cls-only decode (parity-fixed path)."""

    def __init__(self, tflite_path, checkpoint, img_size=384,
                 nms_thresh=0.5, max_detections=100):
        # LiteRT first (the shipped runtime), then tflite_runtime,
        # then tensorflow — same fallback as eval_coverage_tflite.
        # (TF's interpreter is known to mis-report this model: it
        # gave 10.03 preds/img where LiteRT gives 62.75 on the same
        # images — see eval/TRACKING-REPORT.md §1.)
        itp_mod = None
        for mod_name in ("ai_edge_litert.interpreter",
                         "tflite_runtime.interpreter"):
            try:
                itp_mod = __import__(mod_name,
                                     fromlist=["Interpreter"])
                break
            except ImportError:
                continue
        if itp_mod is None:
            import tensorflow as tf
            itp_mod = tf.lite
        self.img_size = img_size
        self.nms_thresh = nms_thresh
        self.max_detections = max_detections
        self.itp = itp_mod.Interpreter(model_path=tflite_path)
        self.itp.allocate_tensors()
        self.inp = self.itp.get_input_details()[0]
        self.outs = self.itp.get_output_details()
        self.scale, self.zp = self.inp["quantization"]
        # Empirical output mapping (same method as the kernel):
        # same random input through torch and TFLite, greedy
        # min-diff matching — no assumption about output ordering.
        model, _ = load_model(checkpoint, device="cpu")
        wrapper = ExportWrapper(model).eval()
        torch.manual_seed(0)
        sample = torch.randn(1, 3, img_size, img_size)
        with torch.no_grad():
            ref = wrapper(sample)
        raw = self._run(sample.numpy())
        mapping = ect.match_outputs(ref, raw)
        self.order = [None] * len(ref)
        for ti, rj in mapping.items():
            self.order[rj] = ti
        print(f"[tflite-vlog] output mapping (torch->tflite): "
              f"{self.order}", flush=True)

    def _run(self, x_float):
        x = x_float
        if self.inp["dtype"] != np.float32 and self.scale:
            x = np.clip(np.round(x / self.scale) + self.zp,
                        np.iinfo(self.inp["dtype"]).min,
                        np.iinfo(self.inp["dtype"]).max
                        ).astype(self.inp["dtype"])
        self.itp.set_tensor(self.inp["index"], x)
        self.itp.invoke()
        raw = []
        for o in self.outs:
            a = self.itp.get_tensor(o["index"])
            s, z = o["quantization"]
            if s:
                a = (a.astype(np.float32) - z) * s
            raw.append(a)
        return raw

    def detect(self, frame_path, score_thresh, cls_only=True):
        """One image file -> [{box, score}] in ORIGINAL frame coords
        (the frame is the full video frame; boxes are scaled back
        from the 384x384 model input)."""
        img = Image.open(frame_path).convert("RGB")
        w0, h0 = img.size
        arr = np.asarray(img.resize((self.img_size, self.img_size),
                                    Image.BILINEAR),
                         dtype=np.float32) / 255.0
        x = np.expand_dims(arr.transpose(2, 0, 1), 0)
        raw = self._run(x)
        cls_list = [raw[self.order[i]] for i in range(3)]
        reg_list = [raw[self.order[3 + i]] for i in range(3)]
        ctr_list = [raw[self.order[6 + i]] for i in range(3)]
        boxes, scores = ect.decode_numpy(
            cls_list, reg_list, ctr_list, FaceBlurNet.STRIDES,
            self.img_size, score_thresh, self.nms_thresh,
            self.max_detections, cls_only)
        boxes[:, [0, 2]] *= w0 / self.img_size
        boxes[:, [1, 3]] *= h0 / self.img_size
        return [{"box": [float(v) for v in b], "score": float(s)}
                for b, s in zip(boxes, scores)]


def build_cache(detector, clips_dir, cache_dir, detect_fps,
                score_thresh, cls_only):
    """Run TFLite inference on every clip at detect_fps; save
    detections per detect frame to cache_dir/<slug>.json."""
    os.makedirs(cache_dir, exist_ok=True)
    clips = sorted(f for f in os.listdir(clips_dir)
                   if f.lower().endswith((".mp4", ".mov", ".mkv")))
    meta = {"detect_fps": detect_fps, "score_thresh": score_thresh,
            "decoder": "cls-only" if cls_only else "cls x ctr",
            "clips": {}}
    for clip in clips:
        slug = os.path.splitext(clip)[0]
        path = os.path.join(clips_dir, clip)
        fps, n_frames, w, h = ffprobe_clip(path)
        detect_every = max(1, int(round(fps / detect_fps)))
        tmp = os.path.join(cache_dir, "_frames", slug)
        frames = extract_detect_frames(path, detect_every, tmp, slug)
        print(f"[cache] {slug}: {w}x{h} @ {fps:.2f} fps, "
              f"{n_frames} frames, {len(frames)} detect frames",
              flush=True)
        dets, t0 = {}, time.time()
        for i, (fi, fp) in enumerate(sorted(frames.items())):
            dets[str(fi)] = detector.detect(fp, score_thresh, cls_only)
            if (i + 1) % 50 == 0:
                print(f"[cache] {slug}: {i + 1}/{len(frames)} "
                      f"detect frames, {time.time() - t0:.0f}s",
                      flush=True)
        out = os.path.join(cache_dir, f"{slug}.json")
        with open(out, "w") as f:
            json.dump({"clip": slug, "fps": fps, "n_frames": n_frames,
                       "width": w, "height": h,
                       "detect_every": detect_every,
                       "detections": dets}, f)
        n_det = sum(len(v) for v in dets.values())
        meta["clips"][slug] = {"fps": fps, "n_frames": n_frames,
                               "width": w, "height": h,
                               "detect_every": detect_every,
                               "n_detect_frames": len(frames),
                               "n_detections": n_det,
                               "seconds": round(time.time() - t0, 1)}
        print(f"[cache] {slug}: {n_det} detections in "
              f"{time.time() - t0:.0f}s -> {out}", flush=True)
    with open(os.path.join(cache_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    return meta


def eval_clip_from_cache(cache_path, args, tracker_kwargs):
    """Run the tracker over one clip's cached detections; return the
    same metrics dict as eval_vlog.eval_clip (minus demo frames)."""
    with open(cache_path) as f:
        cached = json.load(f)
    slug = cached["clip"]
    fps, n_frames = cached["fps"], cached["n_frames"]
    w, h = cached["width"], cached["height"]
    cache_every = cached["detect_every"]
    eval_every = max(1, int(round(fps / args.detect_fps)))
    if eval_every % cache_every != 0:
        raise ValueError(
            f"{slug}: eval cadence {args.detect_fps}fps "
            f"(every {eval_every}) is not a subsample of the cache "
            f"cadence (every {cache_every}) — rebuild the cache at "
            f"a denser cadence")
    dets_by_frame = {int(k): [d for d in v
                              if d["score"] >= args.score_thresh]
                     for k, v in cached["detections"].items()}
    tracker = FaceTracker(fps=fps, grace_period_s=args.grace,
                          max_box_frac=args.max_box_frac,
                          **tracker_kwargs)
    n_detections = 0
    n_detect_frames = 0
    for frame_idx in range(n_frames):
        t = frame_idx / fps
        if frame_idx % eval_every == 0:
            dets = dets_by_frame.get(frame_idx, [])
            n_detections += len(dets)
            n_detect_frames += 1
        else:
            dets = []
        tracker.update(dets, t=t, frame_idx=frame_idx,
                       frame_size=(w, h))
    events = tracker.get_events()
    metrics = analyse_events(events, fps)
    # Hidden flicker (gaps ending in a NEW track — invisible to the
    # standard metric) + grace-linger trade-off stats. Additive:
    # no standard field is changed.
    hidden = analyse_hidden_flicker(events, fps)
    linger = analyse_grace_linger(events, fps)
    metrics.update({k: v for k, v in hidden.items()
                    if k != "total_visible_frames"})
    metrics.update({f"linger_{k}": v for k, v in linger.items()})
    metrics["hidden_flicker_rate"] = (
        hidden["hidden_flicker_frames"] /
        max(metrics["total_visible_frames"], 1))
    # TRUE flicker rate: counted flicker + hidden flicker, over the
    # presence denominator (visible frames + hidden gap frames).
    metrics["true_flicker_rate"] = (
        (metrics["flicker_frames"] + hidden["hidden_flicker_frames"]) /
        max(hidden["presence_frames"], 1))
    metrics.update({
        "clip": slug,
        "score_thresh": args.score_thresh,
        "decoder": "cls-only" if args.cls_only else "cls x ctr",
        "max_box_frac": args.max_box_frac,
        "any_face_visible_unblurred": metrics["flicker_frames"] > 0,
        "dropped_oversize": tracker.n_dropped_oversize,
        "fps": round(fps, 2),
        "n_frames": n_frames,
        "duration_s": round(n_frames / fps, 1),
        "detect_cadence_fps": round(fps / eval_every, 2),
        "n_detect_frames": n_detect_frames,
        "n_detections": n_detections,
        "mean_faces_per_detect_frame":
            round(n_detections / max(n_detect_frames, 1), 2),
    })
    print(f"[vlog-tflite] {slug}: {n_detections} detections, "
          f"{metrics['tracks_formed']} tracks, "
          f"{metrics['id_switches']} ID switches, "
          f"flicker {metrics['flicker_frames']}/"
          f"{metrics['total_visible_frames']} "
          f"({metrics['flicker_rate']:.4f}), "
          f"hidden {metrics['hidden_flicker_frames']} "
          f"({metrics['hidden_flicker_rate']:.4f}), "
          f"TRUE {metrics['true_flicker_rate']:.4f}, "
          f"lost {metrics['n_lost']}, reid {metrics['n_reid']}",
          flush=True)
    return metrics


def run_eval(args, tracker_kwargs):
    with open(os.path.join(args.cache_dir, "meta.json")) as f:
        meta = json.load(f)
    print(f"[vlog-tflite] cache: {meta['detect_fps']}fps, "
          f"thr {meta['score_thresh']}, {meta['decoder']}; "
          f"eval at {args.detect_fps}fps, thr {args.score_thresh}, "
          f"grace {args.grace}s, tracker {tracker_kwargs}", flush=True)
    results = []
    for slug in sorted(meta["clips"]):
        results.append(eval_clip_from_cache(
            os.path.join(args.cache_dir, f"{slug}.json"),
            args, tracker_kwargs))
    summary = {
        "score_thresh": args.score_thresh,
        "decoder": "cls-only" if args.cls_only else "cls x ctr",
        "max_box_frac": args.max_box_frac,
        "detect_fps": args.detect_fps,
        "grace_s": args.grace,
        "tracker_kwargs": tracker_kwargs,
        "model": "TFLite INT8 (shipped pipeline)",
        "cache_detect_fps": meta["detect_fps"],
        "clips": results,
        "totals": {
            "n_detections": sum(r["n_detections"] for r in results),
            "dropped_oversize": sum(r["dropped_oversize"]
                                    for r in results),
            "tracks_formed": sum(r["tracks_formed"] for r in results),
            "id_switches": sum(r["id_switches"] for r in results),
            "flicker_frames": sum(r["flicker_frames"] for r in results),
            "total_visible_frames": sum(
                r["total_visible_frames"] for r in results),
            "flicker_rate": (
                sum(r["flicker_frames"] for r in results) /
                max(sum(r["total_visible_frames"] for r in results), 1)),
            "hidden_flicker_frames": sum(
                r["hidden_flicker_frames"] for r in results),
            "hidden_flicker_events": sum(
                r["hidden_flicker_events"] for r in results),
            "hidden_long_gap_frames": sum(
                r["hidden_long_gap_frames"] for r in results),
            "hidden_long_gaps": sum(
                r["hidden_long_gaps"] for r in results),
            "hidden_pairs": sum(r["hidden_pairs"] for r in results),
            "presence_frames": sum(
                r["presence_frames"] for r in results),
            "hidden_flicker_rate": (
                sum(r["hidden_flicker_frames"] for r in results) /
                max(sum(r["total_visible_frames"] for r in results), 1)),
            "true_flicker_rate": (
                (sum(r["flicker_frames"] for r in results) +
                 sum(r["hidden_flicker_frames"] for r in results)) /
                max(sum(r["presence_frames"] for r in results),
                    1)),
            # Strict pairing (IoU >= 0.5): the floor of the hidden
            # range — see analyse_hidden_flicker docstring.
            "hidden_strict_flicker_frames": sum(
                r["hidden_strict_hidden_flicker_frames"]
                for r in results),
            "hidden_strict_flicker_events": sum(
                r["hidden_strict_hidden_flicker_events"]
                for r in results),
            "hidden_strict_pairs": sum(
                r["hidden_strict_hidden_pairs"] for r in results),
            "hidden_strict_flicker_rate": (
                sum(r["hidden_strict_hidden_flicker_frames"]
                    for r in results) /
                max(sum(r["total_visible_frames"] for r in results), 1)),
            "true_flicker_rate_strict": (
                (sum(r["flicker_frames"] for r in results) +
                 sum(r["hidden_strict_hidden_flicker_frames"]
                     for r in results)) /
                max(sum(r["total_visible_frames"] for r in results) +
                    sum(r["hidden_strict_hidden_flicker_frames"]
                        for r in results) +
                    sum(r["hidden_strict_hidden_long_gap_frames"]
                        for r in results), 1)),
            "pair_iou_stats": {
                "n_pairs": sum(
                    r["pair_iou_stats"]["n_pairs"] for r in results),
                "pairs_iou_0.3_0.5": sum(
                    r["pair_iou_stats"]["pairs_iou_0.3_0.5"]
                    for r in results),
                "pairs_iou_0.5_0.7": sum(
                    r["pair_iou_stats"]["pairs_iou_0.5_0.7"]
                    for r in results),
                "pairs_iou_0.7_plus": sum(
                    r["pair_iou_stats"]["pairs_iou_0.7_plus"]
                    for r in results),
            },
            "linger_grace_frames": sum(
                r["linger_grace_frames"] for r in results),
            "linger_stale_box_seconds": round(sum(
                r["linger_stale_box_seconds"] for r in results), 1),
            "gap_histogram": {
                b: {"n_pairs": sum(
                    r["gap_histogram"][b]["n_pairs"]
                    for r in results),
                    "unblurred_frames": sum(
                    r["gap_histogram"][b]["unblurred_frames"]
                    for r in results)}
                for b in ("<=1s", "1-2s", "2-4s", ">4s")},
            "any_face_visible_unblurred": any(
                r["any_face_visible_unblurred"] for r in results),
            "clips_with_visible_face": sum(
                1 for r in results
                if r["any_face_visible_unblurred"]),
        },
    }
    os.makedirs(args.out, exist_ok=True)
    out_json = os.path.join(args.out, "vlog_eval.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[vlog-tflite] wrote {out_json}", flush=True)
    print(json.dumps(summary["totals"], indent=2), flush=True)
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tflite", default=None,
                   help="INT8 .tflite path (needed to build cache)")
    p.add_argument("--checkpoint", default=None,
                   help="torch ckpt (only for output matching)")
    p.add_argument("--clips-dir", default=None)
    p.add_argument("--cache-dir", required=True)
    p.add_argument("--out", default=None,
                   help="eval output dir (default: no eval, cache only)")
    p.add_argument("--build-cache-only", action="store_true")
    p.add_argument("--detect-fps", type=float, default=5.0)
    p.add_argument("--score-thresh", type=float, default=0.15)
    p.add_argument("--grace", type=float, default=0.6)
    p.add_argument("--cls-only", action="store_true")
    p.add_argument("--max-box-frac", type=float, default=0.9)
    # tracker association knobs (see tracker.py)
    p.add_argument("--iou-thresh", type=float, default=0.3)
    p.add_argument("--centre-gate", type=float, default=0.0,
                   help="0 = off; else max centre distance as a "
                   "multiple of the track box's geometric-mean size")
    p.add_argument("--reid-predict", action="store_true",
                   help="predict lost tracks forward (velocity) "
                   "before position re-ID matching")
    p.add_argument("--reid-last-det", action="store_true",
                   help="grace-fix (a): position re-ID against the "
                   "lost track's LAST DETECTION box instead of the "
                   "drifted expiry box (takes precedence over "
                   "--reid-predict)")
    p.add_argument("--freeze-grace", action="store_true",
                   help="grace-fix (b): freeze a track's box during "
                   "grace instead of velocity-predicting it")
    p.add_argument("--freeze-after-s", type=float, default=0.15,
                   help="with --freeze-grace, seconds after the last "
                   "detection before the box freezes (default 0.15: "
                   "just after the first missed 10fps detection)")
    args = p.parse_args(argv)

    tracker_kwargs = {"iou_thresh": args.iou_thresh,
                      "centre_gate": args.centre_gate,
                      "reid_predict": args.reid_predict,
                      "reid_last_det": args.reid_last_det,
                      "freeze_grace": args.freeze_grace,
                      "freeze_after_s": args.freeze_after_s}
    if args.build_cache_only or not os.path.exists(
            os.path.join(args.cache_dir, "meta.json")):
        if not args.tflite or not args.checkpoint or not args.clips_dir:
            raise ValueError("--tflite, --checkpoint and --clips-dir "
                             "are required to build the cache")
        detector = TFLiteDetector(args.tflite, args.checkpoint)
        build_cache(detector, args.clips_dir, args.cache_dir,
                    args.detect_fps, args.score_thresh, args.cls_only)
        if args.build_cache_only:
            return
    if args.out:
        run_eval(args, tracker_kwargs)


if __name__ == "__main__":
    main()
