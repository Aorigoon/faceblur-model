#!/usr/bin/env python3
"""Synthetic verification for tracker.py (CPU, numpy + PIL only).

Scenario A — moving face, 300 frames @ 30 fps:
  detection cadence 1-in-6 frames (~5 fps) + 20% random drop rate +
  +/-4 px Gaussian box noise. Measures:
  (a) frames where the visible face had NO blur,
  (b) ID-switch count (extra IDs issued beyond the first),
  (c) box jitter: mean frame-to-frame centre movement, raw detections
      vs tracker-smoothed boxes (measured at detection frames).
  Run twice: default grace 0.4 s and recommended grace 0.6 s
  (3x the 5 fps detection interval).

Scenario B — leave / re-enter with embeddings + allowlist:
  face exits for 2 s, re-enters at a new position with the same
  embedding. Checks the same ID is restored (re-ID) and the
  allowlist decision (not blurred) survives.

Scenario C — apply_blur unit check: inside the box the pixels change,
  far outside they are identical, and the mask edge is feathered
  (intermediate alpha values exist).

Run:  python test_tracker.py
"""
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tracker import FaceTracker  # noqa: E402

FPS = 30.0
N_FRAMES = 300
IMG_W, IMG_H = 640, 480


def gt_box(frame):
    """One face drifting right/down with a sinusoidal wobble."""
    cx = 140 + 12.0 * (frame / FPS) + 6.0 * np.sin(frame / 25.0)
    cy = 150 + 6.0 * (frame / FPS) + 5.0 * np.cos(frame / 31.0)
    w, h = 80.0, 100.0
    return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]


def run_scenario_a(grace_s, seed=7):
    rng = np.random.default_rng(seed)
    tracker = FaceTracker(fps=FPS, ema_alpha=0.5,
                          grace_period_s=grace_s)
    n_no_blur = 0
    raw_centres, smooth_centres = [], []
    raw_err, smooth_err = [], []
    per_frame_smooth, per_frame_baseline = [], []
    last_raw = None
    for f in range(N_FRAMES):
        t = f / FPS
        gt = gt_box(f)
        gt_c = ((gt[0] + gt[2]) / 2, (gt[1] + gt[3]) / 2)
        dets = []
        if f % 6 == 0 and rng.random() >= 0.20:  # 5 fps, 20% drop
            noisy = np.array(gt) + rng.normal(0, 4.0, 4)
            dets = [{"box": [float(v) for v in noisy], "score": 0.9,
                     "embedding": None}]
            raw_centres.append(((noisy[0] + noisy[2]) / 2,
                                (noisy[1] + noisy[3]) / 2))
            raw_err.append(float(np.hypot(
                raw_centres[-1][0] - gt_c[0],
                raw_centres[-1][1] - gt_c[1])))
            last_raw = raw_centres[-1]
        out = tracker.update(dets, t=t, frame_idx=f)
        blurred = [b for b in out if not b["allowlisted"]]
        if not blurred:
            n_no_blur += 1
        if out:
            b = out[0]["box"]
            per_frame_smooth.append(((b[0] + b[2]) / 2,
                                     (b[1] + b[3]) / 2))
        if last_raw is not None:
            per_frame_baseline.append(last_raw)
        if dets:
            b = out[0]["box"]
            smooth_centres.append(((b[0] + b[2]) / 2,
                                   (b[1] + b[3]) / 2))
            smooth_err.append(float(np.hypot(
                smooth_centres[-1][0] - gt_c[0],
                smooth_centres[-1][1] - gt_c[1])))
    summary = tracker.summary()
    id_switches = summary["total_ids_issued"] - 1  # first ID is not a switch

    def mean_step(centres):
        steps = [np.hypot(centres[i + 1][0] - centres[i][0],
                          centres[i + 1][1] - centres[i][1])
                 for i in range(len(centres) - 1)]
        return float(np.mean(steps)) if steps else 0.0

    def step_stats(centres):
        steps = np.array([np.hypot(centres[i + 1][0] - centres[i][0],
                                   centres[i + 1][1] - centres[i][1])
                          for i in range(len(centres) - 1)])
        if len(steps) == 0:
            return 0.0, 0.0
        return float(steps.max()), float(steps.std())

    pf_raw_max, pf_raw_std = step_stats(per_frame_baseline)
    pf_tr_max, pf_tr_std = step_stats(per_frame_smooth)

    return {
        "grace_s": grace_s,
        "frames_no_blur": n_no_blur,
        "frames_total": N_FRAMES,
        "id_switches": id_switches,
        "n_reid": summary["reid"],
        "n_lost": summary["lost"],
        "jitter_raw_px": mean_step(raw_centres),
        "jitter_smooth_px": mean_step(smooth_centres),
        "gt_err_raw_px": float(np.mean(raw_err)),
        "gt_err_smooth_px": float(np.mean(smooth_err)),
        "per_frame_raw_px": mean_step(per_frame_baseline),
        "per_frame_smooth_px": mean_step(per_frame_smooth),
        "per_frame_raw_max": pf_raw_max,
        "per_frame_smooth_max": pf_tr_max,
        "per_frame_raw_std": pf_raw_std,
        "per_frame_smooth_std": pf_tr_std,
        "n_detections": len(raw_centres),
    }


def run_scenario_b(seed=3):
    """Face leaves (frames 150-209, no GT) and re-enters at a new spot
    with the same embedding; embedding matches the allowlist."""
    rng = np.random.default_rng(seed)
    emb = rng.normal(0, 1, 128)
    emb = emb / np.linalg.norm(emb)
    tracker = FaceTracker(fps=FPS, ema_alpha=0.5, grace_period_s=0.4,
                          reid_window_s=10.0, reid_thresh=0.55,
                          allowlist={"zain": emb}, allow_thresh=0.6)
    first_id, reentered_id, blurred_while_allowlisted = None, None, 0
    for f in range(N_FRAMES):
        t = f / FPS
        dets = []
        if f < 150:
            gt = gt_box(f)
            base = gt
        elif f >= 210:
            # Re-enters 150 px to the right — position alone cannot
            # re-identify it; the embedding must.
            base = [v + 150.0 if i in (0, 2) else v
                    for i, v in enumerate(gt_box(f))]
        else:
            base = None  # face gone (frames 150-209)
        if base is not None and f % 6 == 0:
            noisy = np.array(base) + rng.normal(0, 4.0, 4)
            e = emb + rng.normal(0, 0.05, 128)
            e = e / np.linalg.norm(e)
            dets = [{"box": [float(v) for v in noisy], "score": 0.9,
                     "embedding": e}]
        out = tracker.update(dets, t=t, frame_idx=f)
        if f < 150 and out and first_id is None:
            first_id = out[0]["track_id"]
        if f >= 210 and out and reentered_id is None:
            reentered_id = out[0]["track_id"]
        if out and not out[0]["allowlisted"]:
            blurred_while_allowlisted += 1
    summary = tracker.summary()
    return {
        "first_id": first_id,
        "reentered_id": reentered_id,
        "same_id_restored": first_id == reentered_id,
        "n_reid": summary["reid"],
        "frames_blurred_while_allowlisted": blurred_while_allowlisted,
    }


def run_scenario_c():
    """apply_blur: inside changes, far outside identical, edge soft."""
    rng = np.random.default_rng(0)
    arr = rng.integers(0, 255, (240, 320, 3), dtype=np.uint8)
    frame = Image.fromarray(arr, "RGB")
    tracker = FaceTracker(fps=FPS)
    out = tracker.apply_blur(
        frame, [{"track_id": 1, "box": [100, 80, 180, 180],
                 "allowlisted": False}],
        blur_radius=15, feather=12)
    a0 = np.asarray(frame).astype(int)
    a1 = np.asarray(out).astype(int)
    diff = np.abs(a0 - a1).mean(axis=2)
    inside = diff[110:150, 120:160].mean()      # deep inside the box
    outside = diff[0:40, 0:40].mean()          # far outside the box
    edge = diff[78:84, 130:150]                # across the feathered edge
    edge_soft = bool(edge.min() < edge.max() and 0 < edge.mean() < 60)
    return {"inside_diff": round(float(inside), 1),
            "outside_diff": round(float(outside), 3),
            "edge_soft_feather": edge_soft}


def main():
    print("=== Scenario A: moving face, 300 frames @ 30fps, "
          "5fps detection, 20% drops ===")
    for grace in (0.4, 0.6):
        r = run_scenario_a(grace)
        print(f"grace {grace}s: frames with NO blur: "
              f"{r['frames_no_blur']}/{r['frames_total']} | "
              f"ID switches: {r['id_switches']} "
              f"(re-id events: {r['n_reid']}, lost: {r['n_lost']}) | "
              f"jitter raw {r['jitter_raw_px']:.2f}px vs smoothed "
              f"{r['jitter_smooth_px']:.2f}px per detection step | "
              f"mean |centre - GT| raw {r['gt_err_raw_px']:.2f}px vs "
              f"smoothed {r['gt_err_smooth_px']:.2f}px | "
              f"per-frame centre step raw-held "
              f"{r['per_frame_raw_px']:.2f}px vs tracker "
              f"{r['per_frame_smooth_px']:.2f}px "
              f"(max step raw {r['per_frame_raw_max']:.1f}px vs tracker "
              f"{r['per_frame_smooth_max']:.1f}px; std raw "
              f"{r['per_frame_raw_std']:.2f}px vs tracker "
              f"{r['per_frame_smooth_std']:.2f}px) "
              f"({r['n_detections']} detections)")
    print("\n=== Scenario B: leave 2s, re-enter elsewhere, allowlisted ===")
    b = run_scenario_b()
    print(f"first ID {b['first_id']} -> re-entered ID "
          f"{b['reentered_id']} | same ID restored: "
          f"{b['same_id_restored']} (re-id events: {b['n_reid']}) | "
          f"frames blurred while allowlisted: "
          f"{b['frames_blurred_while_allowlisted']} (must be 0)")
    print("\n=== Scenario C: feathered blur paint ===")
    c = run_scenario_c()
    print(f"mean |pixel diff| inside box: {c['inside_diff']} "
          f"(must be >> 0) | far outside: {c['outside_diff']} "
          f"(must be 0) | soft feathered edge: "
          f"{c['edge_soft_feather']} (must be True)")
    print("\nTRACKER TESTS DONE")


if __name__ == "__main__":
    main()
