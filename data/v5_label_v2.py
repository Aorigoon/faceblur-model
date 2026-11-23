#!/usr/bin/env python3
"""v5 crowd labels — RULE v2.0 (TIGHTER BOX, HEAD ONLY). LOCAL, CPU-only.

Zain (23 Nov 09:34): v4's top-35% boxes are too loose — blur lands on
shoulders/body. The v5 box must sit ONLY on the head, above the shoulders.
The v1.1 labels built by kernel C1 are DISCARDED (never uploaded);
this script rebuilds labels from the source boxes with rule v2.0.

RULE v2.0 (exact):
  Let P = person box (pixels), F = OID Human-face boxes whose CENTER
  falls inside P (if any).
  - WITH face box(es): label = UNION of the face boxes inside P,
    expanded by MARGIN = FACE_MARGIN * (max face height) on ALL sides
    (top/left/right/bottom), clamped to the person box P (and image).
    FACE_MARGIN default 0.25. (v1.1's +0.5x bottom extension is TOO BIG
    for head-only — not reused.)
  - WITHOUT face box: top FRAC of the person-box height, full person
    width (no width expansion):
      y_min = P.y_min, y_max = P.y_min + FRAC * P.height
      FRAC = FRAC_BASE (default 0.20) for full-body,
             FRAC_TRUNC (default 0.28) if P.is_truncated (waist-up).
    Exact frac values are finalized from the eye-check and recorded
    as rule v2.0 in the report/STATUS.
  - Degenerate / non-positive boxes are dropped (see filters).

FILTERS (same as v1.1):
  DROP IsDepiction, degenerate (<8px at 384 input), exact-duplicate
  upper boxes, images with 0 valid boxes. KEEP group / occluded /
  truncated / inside.

Inputs (all local):
  - data/v5-crowd/candidates.json (pools)
  - data/v5-crowd/dims.json (resized dims, from v5_download_local.py)
  - data/v5-tmp/miap_boxes_train.csv (MIAP person boxes, miap_fresh)
  - data/v5-tmp/oid_candidate_rows.csv (ALL OID rows for the oid_fresh
    candidates, grepped locally — Person + Human-face rows)
Outputs (data/v5-crowd/final/):
  - train.json (COCO, single category "person-upper", source="crowd",
    label_source miap/oid; annotations carry the v4 fields + frac=null
    for face-anchored boxes, which have no frac)
  - stats.json (counters + box-size distribution + v1.1 comparison)
  - kept_ids.txt (image IDs with >=1 kept box)
The script ALSO computes the v1.1-rule boxes for the same person boxes
(geometry only, no degenerate filter) to report the median-area
comparison v2.0 vs v1.1 on identical inputs.
"""
import csv
import json
import os
import re
import statistics
import time

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data")
V5 = os.path.join(DATA, "v5-crowd")
TMP = os.path.join(DATA, "v5-tmp")
OUT_DIR = os.path.join(V5, "final")
os.makedirs(OUT_DIR, exist_ok=True)

TRAIN_INPUT = 384
MIN_DIM_384 = 8.0
FACE_MARGIN = float(os.environ.get("V2_FACE_MARGIN", "0.25"))
FRAC_BASE = float(os.environ.get("V2_FRAC_BASE", "0.20"))
FRAC_TRUNC = float(os.environ.get("V2_FRAC_TRUNC", "0.28"))
PERSON_MID = "/m/01g317"
FACE_MID = "/m/0dzct"
OID_RE = re.compile(r'"oid_image_id": "([0-9a-f]+)"')


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def v20_box(pbox, w, h, faces):
    """Rule v2.0. Returns (box, meta) or (None, reason).

    box = (x, y, bw, bh) pixels. meta: face_anchored, frac (None if
    face-anchored), person_bbox_px, face_above_person_top (diagnostic:
    a face inside P starts above P.y_min, so the P-clamp cuts it).
    """
    px0 = pbox["xmin"] * w
    px1 = pbox["xmax"] * w
    py0 = pbox["ymin"] * h
    py1 = pbox["ymax"] * h
    ph = py1 - py0
    face_above = False
    if faces:
        inside = [fb for fb in faces
                  if px0 <= (fb[0] + fb[2]) / 2 <= px1
                  and py0 <= (fb[1] + fb[3]) / 2 <= py1]
    else:
        inside = []
    if inside:
        ux0 = min(fb[0] for fb in inside)
        uy0 = min(fb[1] for fb in inside)
        ux1 = max(fb[2] for fb in inside)
        uy1 = max(fb[3] for fb in inside)
        max_fh = max(fb[3] - fb[1] for fb in inside)
        m = FACE_MARGIN * max_fh
        x0 = max(ux0 - m, px0)
        y0 = max(uy0 - m, py0)
        x1 = min(ux1 + m, px1)
        y1 = min(uy1 + m, py1)
        if uy0 < py0:
            face_above = True
        frac = None
        face_anchored = True
    else:
        frac = FRAC_TRUNC if pbox["is_truncated"] else FRAC_BASE
        x0 = px0
        y0 = py0
        x1 = px1
        y1 = py0 + frac * ph
        face_anchored = False
    bw = x1 - x0
    bh = y1 - y0
    if bw <= 0 or bh <= 0:
        return None, "non_positive", {"face_above_person_top": face_above}
    scale = TRAIN_INPUT / max(w, h)
    if bw * scale < MIN_DIM_384 or bh * scale < MIN_DIM_384:
        return None, "degenerate", {"face_above_person_top": face_above,
                                    "w384": round(bw * scale, 1),
                                    "h384": round(bh * scale, 1)}
    meta = {"frac": frac, "face_anchored": face_anchored,
            "face_above_person_top": face_above,
            "person_bbox_px": [round(px0, 1), round(py0, 1),
                               round(px1 - px0, 1), round(ph, 1)]}
    return (x0, y0, bw, bh), meta, None


def v20_raw_box(pbox, w, h, faces):
    """Rule v2.0 GEOMETRY ONLY (no degenerate filter), for the paired
    per-box size comparison vs v1.1. Returns (x, y, bw, bh) or None."""
    px0 = pbox["xmin"] * w
    px1 = pbox["xmax"] * w
    py0 = pbox["ymin"] * h
    py1 = pbox["ymax"] * h
    ph = py1 - py0
    if faces:
        inside = [fb for fb in faces
                  if px0 <= (fb[0] + fb[2]) / 2 <= px1
                  and py0 <= (fb[1] + fb[3]) / 2 <= py1]
    else:
        inside = []
    if inside:
        ux0 = min(fb[0] for fb in inside)
        uy0 = min(fb[1] for fb in inside)
        ux1 = max(fb[2] for fb in inside)
        uy1 = max(fb[3] for fb in inside)
        max_fh = max(fb[3] - fb[1] for fb in inside)
        m = FACE_MARGIN * max_fh
        x0 = max(ux0 - m, px0)
        y0 = max(uy0 - m, py0)
        x1 = min(ux1 + m, px1)
        y1 = min(uy1 + m, py1)
    else:
        frac = FRAC_TRUNC if pbox["is_truncated"] else FRAC_BASE
        x0, y0, x1 = px0, py0, px1
        y1 = py0 + frac * ph
    if x1 - x0 <= 0 or y1 - y0 <= 0:
        return None
    return (x0, y0, x1 - x0, y1 - y0)


def v11_raw_box(pbox, w, h, faces):
    """v1.1 rule GEOMETRY ONLY (no degenerate filter), for the size
    comparison on identical inputs. Mirrors v4_new_miap_prep.py exactly:
    frac 0.35/0.50, bottom anchor face_ymax + 0.5*face_h, top anchor
    face_ymin - 0.25*face_h, y_max capped at P.y_max."""
    px0 = pbox["xmin"] * w
    px1 = pbox["xmax"] * w
    py0 = pbox["ymin"] * h
    py1 = pbox["ymax"] * h
    ph = py1 - py0
    frac = 0.50 if pbox["is_truncated"] else 0.35
    y_min = py0
    y_max = py0 + frac * ph
    if faces:
        inside = [fb for fb in faces
                  if px0 <= (fb[0] + fb[2]) / 2 <= px1
                  and py0 <= (fb[1] + fb[3]) / 2 <= py1]
        if inside:
            face_ymax = max(fb[3] for fb in inside)
            face_h = max(fb[3] - fb[1] for fb in inside)
            anchored = face_ymax + 0.5 * face_h
            if anchored > y_max:
                y_max = anchored
            top_face = min(inside, key=lambda fb: fb[1])
            top_anchored = top_face[1] - 0.25 * (top_face[3] - top_face[1])
            if top_anchored < y_min:
                y_min = max(0.0, top_anchored)
    y_max = min(y_max, py1)
    return (px0, y_min, px1 - px0, y_max - y_min)


def load_miap_boxes(target_ids):
    path = os.path.join(TMP, "miap_boxes_train.csv")
    boxes = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            iid = row["ImageID"]
            if iid not in target_ids or row["LabelName"] != PERSON_MID:
                continue
            try:
                xmin = float(row["XMin"]); xmax = float(row["XMax"])
                ymin = float(row["YMin"]); ymax = float(row["YMax"])
            except (ValueError, KeyError):
                continue
            if not (0.0 <= xmin < xmax <= 1.0 and 0.0 <= ymin < ymax <= 1.0):
                continue
            boxes.setdefault(iid, []).append({
                "xmin": xmin, "xmax": xmax, "ymin": ymin, "ymax": ymax,
                "is_occluded": int(row.get("IsOccluded") or 0),
                "is_truncated": int(row.get("IsTruncated") or 0),
                "is_group": int(row.get("IsGroupOf") or 0),
                "is_depiction": int(row.get("IsDepictionOf") or 0),
                "is_inside": int(row.get("IsInsideOf") or 0),
            })
    log(f"MIAP boxes: {len(boxes)} images, "
        f"{sum(len(v) for v in boxes.values())} person boxes")
    return boxes


def load_oid_rows():
    """Parse the locally-grepped OID rows for oid_fresh candidates."""
    path = os.path.join(TMP, "oid_candidate_rows.csv")
    person = {}
    faces = {}
    n_rows = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            n_rows += 1
            p = line.rstrip("\n").split(",")
            if len(p) < 13:
                continue
            label = p[2]
            if label != PERSON_MID and label != FACE_MID:
                continue
            try:
                xmin = float(p[4]); xmax = float(p[5])
                ymin = float(p[6]); ymax = float(p[7])
            except ValueError:
                continue
            if not (0.0 <= xmin < xmax <= 1.0 and 0.0 <= ymin < ymax <= 1.0):
                continue
            iid = p[0]
            if label == PERSON_MID:
                person.setdefault(iid, []).append({
                    "xmin": xmin, "xmax": xmax, "ymin": ymin, "ymax": ymax,
                    "is_occluded": int(p[8] or 0),
                    "is_truncated": int(p[9] or 0),
                    "is_group": int(p[10] or 0),
                    "is_depiction": int(p[11] or 0),
                    "is_inside": int(p[12] or 0),
                })
            else:
                faces.setdefault(iid, []).append((xmin, ymin, xmax, ymax))
    log(f"OID rows parsed: {n_rows} lines, {len(person)} images with "
        f"Person boxes ({sum(len(v) for v in person.values())}), "
        f"{len(faces)} images with face boxes "
        f"({sum(len(v) for v in faces.values())})")
    return person, faces


def main():
    t0 = time.time()
    log(f"rule v2.0: FACE_MARGIN={FACE_MARGIN}, FRAC_BASE={FRAC_BASE}, "
        f"FRAC_TRUNC={FRAC_TRUNC}")
    with open(os.path.join(V5, "candidates.json")) as f:
        cands = json.load(f)["candidates"]
    pool_of = {c["id"]: c["pool"] for c in cands}
    with open(os.path.join(V5, "dims.json")) as f:
        dims = {k: tuple(v) for k, v in json.load(f).items()}
    log(f"candidates: {len(pool_of)}, dims available: {len(dims)}")
    missing_dims = [iid for iid in pool_of if iid not in dims]
    log(f"candidates without dims (download failed): {len(missing_dims)}")

    miap_ids = {i for i, p in pool_of.items() if p == "miap_fresh"}
    miap_person = load_miap_boxes(miap_ids)
    oid_person, oid_faces_norm = load_oid_rows()

    counters = {
        "person_boxes_total": 0, "dropped_depiction": 0,
        "dropped_non_positive": 0, "dropped_degenerate": 0,
        "dropped_duplicate": 0, "kept_group": 0, "kept_occluded": 0,
        "kept_truncated": 0, "kept_inside": 0, "face_anchored": 0,
        "face_above_person_top": 0,
        "images_no_person_box": 0, "images_no_valid_box": 0,
        "images_no_dims": len(missing_dims),
    }
    per_pool = {"miap_fresh": {"images": 0, "boxes": 0},
                "oid_fresh": {"images": 0, "boxes": 0}}
    # size stats: (area_frac, min_dim_384) per kept v2.0 box; v1.1 raw
    # area_frac + min_dim for the SAME person boxes (pre-filter)
    v20_sizes = []
    v11_sizes = []
    v20_face_sizes = []
    v20_noface_sizes = []
    paired_ratios = []  # area(v2.0 raw) / area(v1.1 raw), same person box

    coco_images = []
    coco_anns = []
    ann_id = 0
    img_idx = 0
    kept_ids = []
    for iid in sorted(pool_of):
        if iid not in dims:
            continue
        w, h = dims[iid]
        pool = pool_of[iid]
        plist = (miap_person if pool == "miap_fresh"
                 else oid_person).get(iid)
        if not plist:
            counters["images_no_person_box"] += 1
            continue
        faces = [(fx0 * w, fy0 * h, fx1 * w, fy1 * h)
                 for (fx0, fy0, fx1, fy1) in oid_faces_norm.get(iid, [])]
        seen = set()
        uppers = []
        for p in plist:
            counters["person_boxes_total"] += 1
            # v1.1 comparison geometry (all non-depiction boxes,
            # pre-filter, same input set as v2.0 attempts)
            if not p["is_depiction"]:
                bx, by, bw11, bh11 = v11_raw_box(p, w, h, faces)
                if bw11 > 0 and bh11 > 0:
                    scale11 = TRAIN_INPUT / max(w, h)
                    v11_sizes.append(((bw11 * bh11) / (w * h),
                                      min(bw11, bh11) * scale11))
                    raw20 = v20_raw_box(p, w, h, faces)
                    if raw20 is not None:
                        a20 = raw20[2] * raw20[3]
                        a11 = bw11 * bh11
                        if a11 > 0:
                            paired_ratios.append(a20 / a11)
            if p["is_depiction"]:
                counters["dropped_depiction"] += 1
                continue
            box, meta, err = v20_box(p, w, h, faces)
            if box is None:
                if meta == "degenerate":
                    counters["dropped_degenerate"] += 1
                else:
                    counters["dropped_non_positive"] += 1
                if err and err.get("face_above_person_top"):
                    counters["face_above_person_top"] += 1
                continue
            if meta.get("face_above_person_top"):
                counters["face_above_person_top"] += 1
            key = (round(box[0], 1), round(box[1], 1),
                   round(box[2], 1), round(box[3], 1))
            if key in seen:
                counters["dropped_duplicate"] += 1
                continue
            seen.add(key)
            if p["is_group"]:
                counters["kept_group"] += 1
            if p["is_occluded"]:
                counters["kept_occluded"] += 1
            if p["is_truncated"]:
                counters["kept_truncated"] += 1
            if p["is_inside"]:
                counters["kept_inside"] += 1
            if meta["face_anchored"]:
                counters["face_anchored"] += 1
            scale = TRAIN_INPUT / max(w, h)
            entry = ((box[2] * box[3]) / (w * h),
                     min(box[2], box[3]) * scale)
            v20_sizes.append(entry)
            if meta["face_anchored"]:
                v20_face_sizes.append(entry)
            else:
                v20_noface_sizes.append(entry)
            uppers.append((box, meta, p))
        if not uppers:
            counters["images_no_valid_box"] += 1
            continue
        coco_images.append({"id": img_idx, "file_name": f"{iid}.jpg",
                            "width": w, "height": h,
                            "oid_image_id": iid, "source": "crowd"})
        kept_ids.append(iid)
        per_pool[pool]["images"] += 1
        per_pool[pool]["boxes"] += len(uppers)
        label_source = "miap" if pool == "miap_fresh" else "oid"
        for (box, meta, p) in uppers:
            x, y, bw, bh = box
            coco_anns.append({
                "id": ann_id, "image_id": img_idx, "category_id": 1,
                "bbox": [round(x, 1), round(y, 1), round(bw, 1), round(bh, 1)],
                "area": round(bw * bh, 1), "iscrowd": 0,
                "is_group": p["is_group"],
                "is_depiction": p["is_depiction"],
                "is_occluded": p["is_occluded"],
                "is_truncated": p["is_truncated"],
                "frac": meta["frac"],
                "face_anchored": meta["face_anchored"],
                "person_bbox": meta["person_bbox_px"],
                "label_source": label_source,
            })
            ann_id += 1
        img_idx += 1

    # sanity: disjoint vs v4, in-bounds, >=1 box/image
    v4_used = set()
    for name in ("train.json", "val.json"):
        with open(os.path.join(DATA, "v4-final", name),
                  encoding="utf-8") as f:
            v4_used |= set(OID_RE.findall(f.read()))
    overlap = set(kept_ids) & v4_used
    log(f"overlap vs v4 train/val: {len(overlap)}")
    assert not overlap, f"OVERLAP vs v4: {len(overlap)}"
    dims_map = {im["id"]: (im["width"], im["height"])
                for im in coco_images}
    for ann in coco_anns:
        w, h = dims_map[ann["image_id"]]
        x, y, bw, bh = ann["bbox"]
        assert 0 <= x and 0 <= y and x + bw <= w + 0.6 \
            and y + bh <= h + 0.6, f"out-of-bounds {ann['bbox']} in {w}x{h}"

    coco = {
        "info": {"description": "FaceBlur v5: CROWD-DENSE images with "
                 "person-upper-part boxes, RULE v2.0 (TIGHTER, HEAD ONLY): "
                 "face-anchored boxes = face box + 0.25x face-height "
                 "margin, clamped to person box; no-face boxes = top "
                 f"{FRAC_BASE}/{FRAC_TRUNC} of person-box height "
                 "(full-body/truncated). v1.1 labels superseded.",
                 "version": "2.0",
                 "license": "CC BY 2.0 (images) / CC BY 4.0 (annotations); "
                            "MIAP CC BY 4.0"},
        "licenses": [{"id": 1, "name": "CC BY 2.0",
                      "url": "https://creativecommons.org/licenses/by/2.0/"}],
        "categories": [{"id": 1, "name": "person-upper",
                        "supercategory": "person"}],
        "images": coco_images,
        "annotations": coco_anns,
    }
    with open(os.path.join(OUT_DIR, "train.json"), "w") as f:
        json.dump(coco, f)
    with open(os.path.join(OUT_DIR, "kept_ids.txt"), "w") as f:
        f.write("\n".join(kept_ids) + "\n")

    def size_summary(sizes):
        if not sizes:
            return None
        areas = sorted(a for a, _ in sizes)
        mindims = [d for _, d in sizes]
        n = len(sizes)
        return {
            "n": n,
            "median_area_frac": round(statistics.median(areas), 5),
            "mean_area_frac": round(sum(areas) / n, 5),
            "p10_area_frac": round(areas[int(0.10 * n)], 5),
            "p90_area_frac": round(areas[int(0.90 * n)], 5),
            "pct_min_dim_lt_8px_384": round(
                sum(1 for d in mindims if d < 8) / n * 100, 2),
            "pct_min_dim_lt_16px_384": round(
                sum(1 for d in mindims if d < 16) / n * 100, 2),
            "pct_min_dim_lt_32px_384": round(
                sum(1 for d in mindims if d < 32) / n * 100, 2),
        }

    v20 = size_summary(v20_sizes)
    v11 = size_summary(v11_sizes)
    v11_kept = size_summary([s for s in v11_sizes if s[1] >= MIN_DIM_384])
    stats = {
        "rule_version": "2.0",
        "rule": {
            "face_margin_x_face_height": FACE_MARGIN,
            "face_box": "union of face boxes (center inside P), expanded "
                        "by margin on all sides, clamped to person box",
            "frac_base_full_body": FRAC_BASE,
            "frac_truncated": FRAC_TRUNC,
            "min_dim_px_at_384": MIN_DIM_384,
            "width_no_face": "person box width, no expansion",
        },
        "images": len(coco_images),
        "boxes": len(coco_anns),
        "images_by_pool": per_pool,
        "mean_boxes_per_image": round(len(coco_anns) / len(coco_images), 2)
        if coco_images else 0,
        "counters": counters,
        "size_v20_kept": v20,
        "size_v20_face_anchored": size_summary(v20_face_sizes),
        "size_v20_no_face": size_summary(v20_noface_sizes),
        "size_v11_raw_same_inputs": v11,
        "size_v11_kept_same_inputs": v11_kept,
        "median_area_ratio_v20_over_v11": (
            round(v20["median_area_frac"] / v11["median_area_frac"], 3)
            if v20 and v11 and v11["median_area_frac"] else None),
        "median_area_ratio_v20_over_v11_kept": (
            round(v20["median_area_frac"]
                  / v11_kept["median_area_frac"], 3)
            if v20 and v11_kept and v11_kept["median_area_frac"] else None),
        "paired_median_area_ratio_v20_over_v11": (
            round(statistics.median(paired_ratios), 3)
            if paired_ratios else None),
        "paired_n": len(paired_ratios),
        "overlap_vs_v4_train_val": 0,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(OUT_DIR, "stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    log(f"DONE: {len(coco_images)} images, {len(coco_anns)} boxes, "
        f"median area frac v2.0={v20['median_area_frac']} vs "
        f"v1.1={v11['median_area_frac']} "
        f"(ratio {stats['median_area_ratio_v20_over_v11']}) "
        f"in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
