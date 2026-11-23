#!/usr/bin/env python3
"""Vlog eval for FaceBlur v1: detector + tracker on continuous clips.

Runs FaceBlurNet at a 5 fps detection cadence with the CPU tracker
(tracker.py) updating every frame, exactly like the on-device pipeline:
detect 5fps, track between, fail-closed 0.6 s grace, feathered blur.

Metrics per clip (all from the tracker event log — no hand labels exist
for these clips, so "face visible" is defined as: detected in an earlier
AND a later frame of the same track):
  * faces detected / tracks formed / multi-hit tracks
  * ID switches (proxy): a NEW track whose first box overlaps (IoU>=0.3)
    a track lost within the last 10 s — i.e. re-ID failed and a new id
    was issued for the same face.
  * FLICKER: frames inside a track's visible interval
    [first detection, last detection] where the track had NO blurred
    event (not detected, not in grace). A face in grace still counts
    as blurred. Gaps <= 2 s count as flicker; longer gaps are reported
    separately (the face may genuinely have left the frame).
  * flicker_rate = flicker frames / total visible frames.

Also saves before/after demo frames and one short blurred demo clip.

Usage (Kaggle kernel):
  python eval_vlog.py --ckpt checkpoints/best.pt \
      --clips-dir /kaggle/input/faceblur-vlog-test/clips \
      --out /kaggle/working/vlog_eval

Threshold sweep (v2): --score-thresh is a CLI arg, so the eval
kernel loops over 0.05/0.10/0.15/0.20/0.30 by invoking this script
once per threshold with a different --out dir; each run's
vlog_eval.json records its score_thresh plus flicker rate and
detection counts, so the sweep table is built from the 5 JSONs.

v4 (person-upper-part): the model output format is UNCHANGED
(single class, same 9 raw head outputs), so this script needs no
structural change for v4 — but three v4 options were added:
  * --cls-only: score by sigmoid(cls) alone (the v2-adopted rule;
    train.py's decode multiplies by the frozen centerness head).
  * --max-box-frac (default 0.6): the tracker's giant-box filter.
    Upper-part boxes are BIGGER than face boxes by design, so a
    close person can legitimately exceed 0.6 of the frame — the
    v4 kernel runs 0.9 (over-blur is good; dropping a real close
    person would be a privacy failure).
  * Per-clip verdict "any_face_visible_unblurred" (flicker_frames
    > 0): the DECIDING test — any flicker frame means a
    recognisable face flashed unblurred in the video pipeline.
"""
import argparse
import json
import os
import sys

import numpy as np
from PIL import Image

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import FaceBlurNet  # noqa: E402
from tracker import FaceTracker, box_iou  # noqa: E402
from train import CFG, decode_detections, level_locations, nms  # noqa: E402


@torch.no_grad()
def decode_detections_cls(cls_out, reg_out, ctr_out, model, cfg,
                          emb_out=None):
    """CLS-ONLY decode (v4): mirrors train.decode_detections exactly
    (same boxes, same NMS, same max_detections) except the score is
    sigmoid(cls) alone — the centerness head is PROVEN frozen
    (v1/v2/v3/v4: ctr loss flat), so multiplying by it only drags
    true detections toward the noise floor. ctr_out is accepted
    for signature compatibility and unused. Same function as
    modal/cls_decode.py's decode_detections_cls, inlined here so
    this script stays self-contained in the code dataset."""
    device = cls_out[0].device
    batch = cls_out[0].shape[0]
    results = []
    for i in range(batch):
        boxes_all, scores_all = [], []
        for lvl in range(len(cls_out)):
            cls_l = cls_out[lvl][i]   # (1, H, W)
            reg_l = reg_out[lvl][i]   # (4, H, W)
            _, h, w = cls_l.shape
            locs = level_locations(h, w, model.STRIDES[lvl], device)
            scores = torch.sigmoid(cls_l).reshape(-1)
            reg = reg_l.permute(1, 2, 0).reshape(-1, 4)
            boxes = torch.stack([
                locs[:, 0] - reg[:, 0], locs[:, 1] - reg[:, 1],
                locs[:, 0] + reg[:, 2], locs[:, 1] + reg[:, 3]], dim=1)
            boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0, cfg["img_size"])
            boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0, cfg["img_size"])
            keep = scores > cfg["score_thresh"]
            if not keep.any():
                continue
            boxes_all.append(boxes[keep])
            scores_all.append(scores[keep])
        if not boxes_all:
            results.append({"boxes": torch.zeros(0, 4, device=device),
                            "scores": torch.zeros(0, device=device),
                            "embeddings": None})
            continue
        boxes = torch.cat(boxes_all)
        scores = torch.cat(scores_all)
        keep = nms(boxes, scores, cfg["nms_thresh"])
        keep = keep[:cfg["max_detections"]]
        results.append({"boxes": boxes[keep], "scores": scores[keep],
                        "embeddings": None})
    return results


def load_model(ckpt_path, device):
    state = torch.load(ckpt_path, map_location=device)
    model = FaceBlurNet(with_embed=bool(state.get("with_embed", False)))
    model.load_state_dict(state["model_state"])
    model.eval().to(device)
    print(f"[vlog] loaded {ckpt_path} (epoch {state.get('epoch')})",
          flush=True)
    return model


def detect_frame(model, frame_bgr, cfg, device, img_size,
                 cls_only=False):
    """frame_bgr: cv2 BGR array. Returns [{box, score}] in frame coords."""
    import cv2
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    h0, w0 = rgb.shape[:2]
    pil = Image.fromarray(rgb).resize((img_size, img_size),
                                      Image.BILINEAR)
    arr = np.asarray(pil, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    tensor = tensor.contiguous().to(device)
    with torch.no_grad():
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            cls_out, reg_out, ctr_out, _ = model(tensor)
        decode_fn = decode_detections_cls if cls_only \
            else decode_detections
        det = decode_fn(cls_out, reg_out, ctr_out,
                        model, cfg)[0]
    dets = []
    for box, score in zip(det["boxes"].cpu().numpy(),
                          det["scores"].cpu().numpy()):
        x1 = float(box[0]) / img_size * w0
        y1 = float(box[1]) / img_size * h0
        x2 = float(box[2]) / img_size * w0
        y2 = float(box[3]) / img_size * h0
        dets.append({"box": [x1, y1, x2, y2], "score": float(score)})
    return dets


def analyse_events(events, fps, reid_window_s=10.0, flicker_max_s=2.0):
    """Per-clip tracker metrics from the event log."""
    det_events = {"new", "update"}  # events tied to a real detection
    # Per-track: first/last detection frame, blurred frames, last box.
    first_det, last_det, blurred_frames = {}, {}, {}
    last_box, last_frame = {}, {}
    n_new = n_reid = n_lost = 0
    for e in events:
        tid = e["track_id"]
        ev = e["event"]
        last_box[tid] = e["box"]
        last_frame[tid] = e["frame"]
        if ev == "new":
            n_new += 1
        elif ev.startswith("reid"):
            n_reid += 1
        elif ev == "lost":
            n_lost += 1
        if ev in det_events or ev.startswith("reid"):
            first_det.setdefault(tid, e["frame"])
            last_det[tid] = e["frame"]
        if e["blurred"]:
            blurred_frames.setdefault(tid, set()).add(e["frame"])

    # Flicker: unblurred frames inside each track's visible interval.
    flicker_frames = 0
    flicker_events = 0
    max_flicker_gap = 0
    long_gap_frames = 0
    long_gaps = 0
    total_visible = 0
    flicker_max_f = int(round(flicker_max_s * fps))
    for tid, f0 in first_det.items():
        f1 = last_det[tid]
        total_visible += f1 - f0 + 1
        blurred = blurred_frames.get(tid, set())
        run = 0
        for f in range(f0, f1 + 1):
            if f in blurred:
                if run:
                    if run <= flicker_max_f:
                        flicker_frames += run
                        flicker_events += 1
                        max_flicker_gap = max(max_flicker_gap, run)
                    else:
                        long_gap_frames += run
                        long_gaps += 1
                    run = 0
            else:
                run += 1
        if run:  # trailing run (cannot happen: f1 is a detection frame)
            if run <= flicker_max_f:
                flicker_frames += run
                flicker_events += 1
                max_flicker_gap = max(max_flicker_gap, run)
            else:
                long_gap_frames += run
                long_gaps += 1

    # ID switches: a "new" track overlapping a recently lost track.
    id_switches = 0
    for e in events:
        if e["event"] != "new":
            continue
        for tid, lf in last_frame.items():
            if tid == e["track_id"] or lf >= e["frame"]:
                continue
            gap_s = (e["frame"] - lf) / fps
            if gap_s > reid_window_s:
                continue
            # The other track must have been lost (not live) at this
            # point: its last event is at lf and it has no later event.
            if box_iou(e["box"], last_box[tid]) >= 0.3:
                id_switches += 1
                break

    # Multi-hit vs single-hit tracks (detection counts per id).
    det_count = {}
    for e in events:
        if e["event"] in det_events or e["event"].startswith("reid"):
            det_count[e["track_id"]] = det_count.get(e["track_id"], 0) + 1
    multi = sum(1 for c in det_count.values() if c >= 2)
    single = sum(1 for c in det_count.values() if c == 1)

    frames_with_blur = len({e["frame"] for e in events
                            if e["blurred"]})
    return {
        "tracks_formed": n_new,
        "tracks_multi_hit": multi,
        "tracks_single_hit": single,
        "n_reid": n_reid,
        "n_lost": n_lost,
        "id_switches": id_switches,
        "flicker_frames": flicker_frames,
        "flicker_rate": (flicker_frames / total_visible
                         if total_visible else 0.0),
        "flicker_events": flicker_events,
        "max_flicker_gap_s": round(max_flicker_gap / fps, 2),
        "long_gap_frames": long_gap_frames,
        "long_gaps": long_gaps,
        "total_visible_frames": total_visible,
        "frames_with_any_blur": frames_with_blur,
    }


def analyse_hidden_flicker(events, fps, reid_window_s=10.0,
                           flicker_max_s=2.0, iou_thresh=0.3,
                           strict_iou_thresh=0.5):
    """Hidden flicker: unblurred frames in gaps that END IN A NEW TRACK.

    analyse_events() counts flicker only INSIDE one track ID's visible
    interval [first_det, last_det]. When a track expires and the same
    person is re-detected under a NEW id, the unblurred gap between
    the old track's last blurred frame and the new track's first
    detection is counted NOWHERE — failed re-ID hides unblurred time,
    so a config that breaks re-ID reports a LOWER flicker while being
    WORSE for privacy (eval/TRACKING-REPORT.md §3: the COMBINED run's
    0.0527 with 1,888 ID switches is the extreme case).

    This function pairs each "new" track with the expired ("lost")
    track it most likely continues — best IoU >= 0.3 against the lost
    track's LAST DETECTION box (where the person was actually seen,
    not the velocity-predicted box at expiry), lost before the new
    track was created, within the 10 s re-ID window of the lost
    track's last detection — and counts the unblurred frames in the
    gap between them. A gap is only counted when the person is PROVEN
    present on both sides (detected before and after at an overlapping
    position); a lost track never re-detected counts nothing (the
    person may genuinely have left the frame).

    PAIRING UNCERTAINTY (read this before quoting the number): in a
    dense crowd a new detection can overlap a NEIGHBOUR's recently
    lost box, so some pairs are different people — the 0.3 number is
    an UPPER bound on hidden unblurred time. Conversely a walking
    person moves between detections, so some TRUE pairs fall below
    any IoU threshold. The function therefore resolves the pairing
    twice — at IoU >= 0.3 (hidden_*) and at IoU >= 0.5
    (hidden_strict_*) — and reports both plus the pair-IoU
    distribution, so the reader sees the range instead of one
    possibly-gamed number. The TRUE flicker rate uses the 0.3
    pairing (the conservative direction for a privacy metric is to
    assume the gap was a real person unblurred); the strict number
    is the floor.

    Same 2 s bucket rule as analyse_events: unblurred runs <= 2 s
    count as hidden flicker; longer runs go to hidden_long_gap_*
    (the person may have left and come back). The gap histogram
    buckets the DETECTION gaps (lost track's last det -> new track's
    first det) so the remaining unblurred time can be split into
    dropout lengths — at a long grace, every remaining unblurred
    frame comes from a detection dropout longer than the grace.

    presence_frames = total_visible_frames + all hidden gap frames
    (both buckets, 0.3 pairing): the denominator for the TRUE
    flicker rate (flicker + hidden flicker) / presence_frames. The
    standard denominator misses the hidden gaps entirely (they lie
    outside every track's visible interval).
    """
    import bisect

    det_events = {"new", "update"}  # events tied to a real detection
    first_det, last_det, last_det_box = {}, {}, {}
    last_blurred, lost_frame = {}, {}
    new_box, new_frame = {}, {}
    for e in events:
        tid = e["track_id"]
        ev = e["event"]
        if ev in det_events or ev.startswith("reid"):
            first_det.setdefault(tid, e["frame"])
            last_det[tid] = e["frame"]
            last_det_box[tid] = e["box"]
        if e["blurred"]:
            last_blurred[tid] = e["frame"]
        if ev == "lost":
            lost_frame[tid] = e["frame"]
        if ev == "new":
            new_box[tid] = e["box"]
            new_frame[tid] = e["frame"]

    total_visible = sum(last_det[t] - first_det[t] + 1
                        for t in first_det)

    # Lost tracks sorted by last-detection frame, for a 10 s window
    # slice per new track (avoids an O(new x lost) scan).
    lost_ids = sorted(lost_frame, key=lambda t: last_det.get(t, 0))
    lost_last_det = [last_det.get(t, 0) for t in lost_ids]
    window_f = int(round(reid_window_s * fps))
    flicker_max_f = int(round(flicker_max_s * fps))

    # Collect candidates once: for each new track (frame order), all
    # lost tracks in the window with IoU >= iou_thresh, best first.
    # A candidate is (iou, lost_id, unblurred_gap_frames, det_gap_s).
    candidates = {}
    for nid in sorted(new_frame, key=lambda t: new_frame[t]):
        f_new = new_frame[nid]
        lo = bisect.bisect_left(lost_last_det, f_new - window_f)
        hi = bisect.bisect_left(lost_last_det, f_new)
        cands = []
        for li in range(lo, hi):
            lid = lost_ids[li]
            if lid == nid:
                continue
            if lost_frame.get(lid, 0) >= f_new:
                continue  # still blurring when the new track started
            iou = box_iou(new_box[nid], last_det_box[lid])
            if iou >= iou_thresh:
                gap = f_new - last_blurred.get(lid, f_new) - 1
                cands.append((iou, lid, gap,
                              (f_new - last_det[lid]) / fps))
        cands.sort(reverse=True)  # best IoU first
        if cands:
            candidates[nid] = cands

    def resolve(threshold):
        """Greedy pairing at one IoU threshold (frame order, best
        IoU, each lost track paired at most once). Returns the
        hidden-flicker numbers + pair IoUs for that threshold."""
        paired = set()
        pairs = []  # (iou, gap_frames, det_gap_s)
        for nid in sorted(candidates):
            for iou, lid, gap, det_gap_s in candidates[nid]:
                if iou < threshold:
                    break  # candidates are IoU-sorted
                if lid in paired:
                    continue
                paired.add(lid)
                pairs.append((iou, gap, det_gap_s))
                break
        hidden_frames = 0
        hidden_events = 0
        max_hidden_gap = 0
        hidden_long_frames = 0
        hidden_long_gaps = 0
        n_zero_gap = 0
        hist = {"<=1s": [0, 0], "1-2s": [0, 0],
                "2-4s": [0, 0], ">4s": [0, 0]}
        for iou, gap, det_gap_s in pairs:
            bucket = ("<=1s" if det_gap_s <= 1.0 else
                      "1-2s" if det_gap_s <= 2.0 else
                      "2-4s" if det_gap_s <= 4.0 else ">4s")
            hist[bucket][0] += 1
            if gap <= 0:
                n_zero_gap += 1
                continue
            hist[bucket][1] += gap
            if gap <= flicker_max_f:
                hidden_frames += gap
                hidden_events += 1
                max_hidden_gap = max(max_hidden_gap, gap)
            else:
                hidden_long_frames += gap
                hidden_long_gaps += 1
        return {
            "pairs": pairs,
            "hidden_flicker_frames": hidden_frames,
            "hidden_flicker_events": hidden_events,
            "max_hidden_gap_s": round(max_hidden_gap / fps, 2),
            "hidden_long_gap_frames": hidden_long_frames,
            "hidden_long_gaps": hidden_long_gaps,
            "hidden_pairs": len(pairs),
            "hidden_pairs_zero_gap": n_zero_gap,
            "gap_histogram": {k: {"n_pairs": v[0],
                                  "unblurred_frames": v[1]}
                              for k, v in hist.items()},
        }

    main = resolve(iou_thresh)
    strict = resolve(strict_iou_thresh)
    pair_ious = sorted(i for i, _, _ in main["pairs"])
    n_pairs = len(pair_ious)
    iou_stats = {
        "n_pairs": n_pairs,
        "mean_iou": round(sum(pair_ious) / max(n_pairs, 1), 3),
        "median_iou": round(pair_ious[n_pairs // 2], 3)
        if n_pairs else 0.0,
        "pairs_iou_0.3_0.5": sum(1 for i in pair_ious if i < 0.5),
        "pairs_iou_0.5_0.7": sum(1 for i in pair_ious
                                 if 0.5 <= i < 0.7),
        "pairs_iou_0.7_plus": sum(1 for i in pair_ious if i >= 0.7),
    }
    all_hidden_gap_frames = (main["hidden_flicker_frames"] +
                             main["hidden_long_gap_frames"])
    out = {k: v for k, v in main.items() if k != "pairs"}
    out["pair_iou_stats"] = iou_stats
    out["presence_frames"] = total_visible + all_hidden_gap_frames
    out["total_visible_frames"] = total_visible
    for k, v in strict.items():
        if k == "pairs":
            continue
        out[f"hidden_strict_{k}"] = v
    return out


def analyse_grace_linger(events, fps):
    """Grace-linger trade-off stats from the event log.

    grace_frames: track-frames blurred ONLY because of the grace
    period (event == "grace" — the track had no live detection that
    frame; the box is a stale prediction). stale_box_seconds: sum
    over tracks of (last_blurred_frame - last_det_frame) / fps —
    total time blur boxes lingered past their last sighting.
    These are the COST of a longer grace: boxes that stay blurred
    after the person may have moved on. Per Zain, over-blur is
    success — but the number still has to be reported honestly so
    the trade-off against flicker gained is visible.
    """
    det_events = {"new", "update"}
    last_det, last_blurred = {}, {}
    n_grace_frames = 0
    n_expired = 0
    for e in events:
        tid = e["track_id"]
        ev = e["event"]
        if ev in det_events or ev.startswith("reid"):
            last_det[tid] = e["frame"]
        if e["blurred"]:
            last_blurred[tid] = e["frame"]
        if ev == "grace" and e["blurred"]:
            n_grace_frames += 1
        if ev == "lost":
            n_expired += 1
    stale_s = 0.0
    stale_expired_s = 0.0
    max_stale_s = 0.0
    expired_ids = {e["track_id"] for e in events
                   if e["event"] == "lost"}
    for tid, ld in last_det.items():
        lb = last_blurred.get(tid, ld)
        s = max(lb - ld, 0) / fps
        stale_s += s
        max_stale_s = max(max_stale_s, s)
        if tid in expired_ids:
            stale_expired_s += s
    return {
        "grace_frames": n_grace_frames,
        "stale_box_seconds": round(stale_s, 1),
        "stale_box_seconds_expired": round(stale_expired_s, 1),
        "mean_stale_s_per_expired": round(
            stale_expired_s / max(n_expired, 1), 2),
        "max_stale_s": round(max_stale_s, 2),
        "n_expired_tracks": n_expired,
    }


def eval_clip(clip_path, model, cfg, device, out_dir, args):
    import cv2
    slug = os.path.splitext(os.path.basename(clip_path))[0]
    cap = cv2.VideoCapture(clip_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    detect_every = max(1, int(round(fps / args.detect_fps)))
    tracker = FaceTracker(fps=fps, grace_period_s=args.grace,
                          max_box_frac=args.max_box_frac)
    print(f"[vlog] {slug}: {w}x{h} @ {fps:.2f} fps, {n_frames} frames, "
          f"detect every {detect_every} frames "
          f"({fps / detect_every:.2f} fps)", flush=True)

    demo_times = [5.0, 20.0, 35.0]
    demo_frames_idx = {int(t * fps) for t in demo_times}
    demo_saved = []
    is_demo_clip = slug == args.demo_clip
    writer = None
    demo_clip_frames = int(args.demo_clip_secs * fps)
    if is_demo_clip:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        clip_out = os.path.join(
            out_dir, f"demo_clip_{slug}_{args.demo_clip_secs}s.mp4")
        writer = cv2.VideoWriter(clip_out, fourcc, fps, (w, h))

    n_detections = 0
    n_detect_frames = 0
    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = frame_idx / fps
        if frame_idx % detect_every == 0:
            dets = detect_frame(model, frame, cfg, device,
                                args.img_size,
                                cls_only=args.cls_only)
            n_detections += len(dets)
            n_detect_frames += 1
        else:
            dets = []
        blur_boxes = tracker.update(dets, t=t, frame_idx=frame_idx,
                                    frame_size=(w, h))
        if frame_idx in demo_frames_idx:
            pil = Image.fromarray(
                cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            before = os.path.join(
                out_dir, "demo-frames",
                f"{slug}_t{int(t)}s_before.jpg")
            after = os.path.join(
                out_dir, "demo-frames",
                f"{slug}_t{int(t)}s_after.jpg")
            pil.save(before, quality=90)
            tracker.apply_blur(pil, blur_boxes).save(after, quality=90)
            demo_saved += [before, after]
        if writer is not None and frame_idx < demo_clip_frames:
            pil = Image.fromarray(
                cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            blurred = tracker.apply_blur(pil, blur_boxes)
            writer.write(cv2.cvtColor(np.asarray(blurred),
                                      cv2.COLOR_RGB2BGR))
        frame_idx += 1
        if frame_idx % 500 == 0:
            print(f"[vlog] {slug}: {frame_idx}/{n_frames} frames, "
                  f"{n_detections} detections so far", flush=True)
    cap.release()
    if writer is not None:
        writer.release()
        print(f"[vlog] demo clip written: {clip_out}", flush=True)

    metrics = analyse_events(tracker.get_events(), fps)
    metrics.update({
        "clip": slug,
        "score_thresh": cfg["score_thresh"],
        "decoder": "cls-only" if args.cls_only else "cls x ctr",
        "max_box_frac": args.max_box_frac,
        # DECIDING test (v4): any flicker frame means a recognisable
        # face flashed unblurred in the video pipeline.
        "any_face_visible_unblurred": metrics["flicker_frames"] > 0,
        "dropped_oversize": tracker.n_dropped_oversize,
        "fps": round(fps, 2),
        "n_frames": frame_idx,
        "duration_s": round(frame_idx / fps, 1),
        "detect_cadence_fps": round(fps / detect_every, 2),
        "n_detect_frames": n_detect_frames,
        "n_detections": n_detections,
        "mean_faces_per_detect_frame":
            round(n_detections / max(n_detect_frames, 1), 2),
        "demo_frames": [os.path.basename(p) for p in demo_saved],
    })
    print(f"[vlog] {slug}: {n_detections} detections, "
          f"{metrics['tracks_formed']} tracks, "
          f"{metrics['id_switches']} ID switches, "
          f"flicker {metrics['flicker_frames']}/"
          f"{metrics['total_visible_frames']} frames "
          f"({metrics['flicker_rate']:.4f})", flush=True)
    return metrics


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--clips-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--img-size", type=int, default=384)
    p.add_argument("--detect-fps", type=float, default=5.0)
    p.add_argument("--score-thresh", type=float, default=0.05)
    p.add_argument("--grace", type=float, default=0.6)
    p.add_argument("--cls-only", action="store_true",
                   help="score by sigmoid(cls) alone (v2-adopted rule; "
                   "the centerness head is frozen, so cls x ctr drags "
                   "true detections down)")
    p.add_argument("--max-box-frac", type=float, default=0.6,
                   help="tracker giant-box filter: drop detections "
                   "wider/taller than this fraction of the frame "
                   "(v4: use 0.9 — upper-part boxes are bigger than "
                   "face boxes, and dropping a real close person is "
                   "a privacy failure; over-blur is good)")
    p.add_argument("--demo-clip", default="tokyo_shibuya")
    p.add_argument("--demo-clip-secs", type=int, default=10)
    p.add_argument("--device", default="cuda")
    args = p.parse_args(argv)

    os.makedirs(os.path.join(args.out, "demo-frames"), exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available()
                          else "cpu")
    print(f"[vlog] device: {device}", flush=True)
    cfg = dict(CFG)
    cfg.update(img_size=args.img_size,
               score_thresh=args.score_thresh)
    model = load_model(args.ckpt, device)

    clips = sorted(f for f in os.listdir(args.clips_dir)
                   if f.lower().endswith((".mp4", ".mov", ".mkv")))
    print(f"[vlog] {len(clips)} clips in {args.clips_dir}: {clips}",
          flush=True)
    results = []
    for clip in clips:
        results.append(eval_clip(os.path.join(args.clips_dir, clip),
                                 model, cfg, device, args.out, args))
    summary = {
        "score_thresh": args.score_thresh,
        "decoder": "cls-only" if args.cls_only else "cls x ctr",
        "max_box_frac": args.max_box_frac,
        "detect_fps": args.detect_fps,
        "grace_s": args.grace,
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
            # DECIDING verdict: True if ANY clip flashed a face.
            "any_face_visible_unblurred": any(
                r["any_face_visible_unblurred"] for r in results),
            "clips_with_visible_face": sum(
                1 for r in results
                if r["any_face_visible_unblurred"]),
        },
    }
    out_json = os.path.join(args.out, "vlog_eval.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[vlog] wrote {out_json}", flush=True)
    print(json.dumps(summary["totals"], indent=2), flush=True)


if __name__ == "__main__":
    main()
