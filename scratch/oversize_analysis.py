#!/usr/bin/env python3
"""Oversize-drop hole analysis (cache-only, no tracker run).

The tracker drops detections wider than max_box_frac * frame width
(or taller than max_box_frac * frame height) as giant false
positives. A dropped detection creates NO track — so a person whose
box is dropped is invisible to the tracker in that frame. This
script quantifies how much of a hole that is:

1. Dropped detections per clip (must match dropped_oversize in the
   vlog_eval.json totals at the same threshold).
2. For each dropped box, the fraction of its AREA covered by kept
   detections in the same frame (coarse grid). IoU is the WRONG
   check here: a giant crowd-spanning box has tiny IoU with every
   single person box inside it, yet the people inside ARE blurred
   by their own tracks. A dropped box is only a hole if its region
   is genuinely uncovered (coverage < 0.5).
3. Genuinely-uncovered dropped boxes are clustered across
   consecutive detect frames by position (IoU >= 0.3 with the
   previous frame's uncovered drop) — a cluster that persists over
   many detect frames is a person the tracker never sees. Report
   cluster count, max cluster length (seconds), and total
   uncovered person-seconds (upper bound on unblurred time from
   this cause).

Usage:
  .venv-track/bin/python scratch/oversize_analysis.py \
      --cache-dir eval/vlog_tflite_cache --score-thresh 0.15 \
      --max-box-frac 0.9
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(
    os.path.abspath(__file__)), "..", "code"))
from tracker import box_iou  # noqa: E402


def area_coverage(drop_box, kept_boxes, w, h, gw=64, gh=36):
    """Fraction of drop_box's area covered by kept boxes (coarse
    grid over the frame; 20 px cells at 1280x720)."""
    x1, y1, x2, y2 = drop_box
    # Cell range of the dropped box.
    cx0 = max(0, int(x1 / w * gw))
    cx1 = min(gw, int((x2 - 1) / w * gw) + 1)
    cy0 = max(0, int(y1 / h * gh))
    cy1 = min(gh, int((y2 - 1) / h * gh) + 1)
    total = max((cx1 - cx0) * (cy1 - cy0), 1)
    covered = set()
    for kb in kept_boxes:
        kx0 = max(cx0, int(kb[0] / w * gw))
        kx1 = min(cx1, int((kb[2] - 1) / w * gw) + 1)
        ky0 = max(cy0, int(kb[1] / h * gh))
        ky1 = min(cy1, int((kb[3] - 1) / h * gh) + 1)
        for cy in range(ky0, ky1):
            for cx in range(kx0, kx1):
                covered.add((cx, cy))
    return len(covered) / total


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache-dir", required=True)
    p.add_argument("--score-thresh", type=float, default=0.15)
    p.add_argument("--max-box-frac", type=float, default=0.9)
    p.add_argument("--iou-thresh", type=float, default=0.3)
    p.add_argument("--cover-thresh", type=float, default=0.5,
                   help="dropped box counts as covered if this "
                   "fraction of its area is covered by kept boxes")
    args = p.parse_args()

    with open(os.path.join(args.cache_dir, "meta.json")) as f:
        meta = json.load(f)
    grand = {"dropped": 0, "covered": 0, "uncovered": 0,
             "clusters": 0, "max_cluster_s": 0.0,
             "uncovered_person_seconds": 0.0}
    for slug in sorted(meta["clips"]):
        with open(os.path.join(args.cache_dir, f"{slug}.json")) as f:
            cached = json.load(f)
        fps = cached["fps"]
        w, h = cached["width"], cached["height"]
        n_dropped = n_covered = n_uncovered = 0
        # Uncovered drops per detect frame, for clustering.
        uncovered_by_frame = {}
        for fi, dets in sorted(
                ((int(k), v) for k, v in
                 cached["detections"].items())):
            kept, dropped = [], []
            for d in dets:
                if d["score"] < args.score_thresh:
                    continue
                b = d["box"]
                bw, bh = b[2] - b[0], b[3] - b[1]
                if (bw > args.max_box_frac * w
                        or bh > args.max_box_frac * h):
                    dropped.append(b)
                else:
                    kept.append(b)
            n_dropped += len(dropped)
            uncovered = []
            for db in dropped:
                cov = area_coverage(db, kept, w, h)
                if cov >= args.cover_thresh:
                    n_covered += 1
                else:
                    n_uncovered += 1
                    uncovered.append(db)
            if uncovered:
                uncovered_by_frame[fi] = uncovered
        # Cluster uncovered drops across consecutive detect frames.
        # A cluster may skip one detect frame (one missed detection)
        # and resume; it closes only after > 2 detect intervals.
        detect_every = cached["detect_every"]
        clusters = []  # (first_frame, last_frame, n_frames)
        open_clusters = []  # (last_frame, last_box, first_frame, n)
        for fi in sorted(uncovered_by_frame):
            new_open = []
            used = set()
            for db in uncovered_by_frame[fi]:
                best, best_iou = None, -1.0
                for ci, oc in enumerate(open_clusters):
                    if ci in used:
                        continue
                    if fi - oc[0] > detect_every * 2:
                        continue
                    iou = box_iou(db, oc[1])
                    if iou >= args.iou_thresh and iou > best_iou:
                        best, best_iou = ci, iou
                if best is not None:
                    oc = open_clusters[best]
                    used.add(best)
                    new_open.append((fi, db, oc[2], oc[3] + 1))
                else:
                    new_open.append((fi, db, fi, 1))
            for ci, oc in enumerate(open_clusters):
                if ci in used:
                    continue
                if fi - oc[0] > detect_every * 2:
                    clusters.append((oc[2], oc[0], oc[3]))
                else:
                    new_open.append(oc)
            open_clusters = new_open
        for oc in open_clusters:
            clusters.append((oc[2], oc[0], oc[3]))
        # A cluster spanning detect frames covers (last-first) + one
        # detect interval of wall time.
        person_s = sum(((c[1] - c[0]) / fps + detect_every / fps)
                       for c in clusters)
        max_c = max((((c[1] - c[0]) / fps + detect_every / fps)
                     for c in clusters), default=0.0)
        print(f"{slug}: dropped={n_dropped} covered={n_covered} "
              f"uncovered={n_uncovered} clusters={len(clusters)} "
              f"max_cluster={max_c:.2f}s "
              f"uncovered_person_s={person_s:.1f}")
        grand["dropped"] += n_dropped
        grand["covered"] += n_covered
        grand["uncovered"] += n_uncovered
        grand["clusters"] += len(clusters)
        grand["max_cluster_s"] = max(grand["max_cluster_s"], max_c)
        grand["uncovered_person_seconds"] += person_s
    print(f"TOTAL: dropped={grand['dropped']} "
          f"covered={grand['covered']} uncovered={grand['uncovered']} "
          f"clusters={grand['clusters']} "
          f"max_cluster={grand['max_cluster_s']:.2f}s "
          f"uncovered_person_s={grand['uncovered_person_seconds']:.1f}")


if __name__ == "__main__":
    main()
