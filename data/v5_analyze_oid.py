#!/usr/bin/env python3
"""v5 crowd selection, stage 2 (LOCAL): OID-side pool analysis.

Single streaming scan of oidv6-train-annotations-bbox.csv (2.26 GB,
14.6M rows) collecting:
  - Person-box counts for the FRESH OID pool: OID train images NOT in
    MIAP train, NOT in v1 40k, NOT in v3 additions, NOT in v4 train/val,
    NOT in v4-new-miap. (MIAP images are handled by the MIAP pool only,
    where boxes are exhaustive.)
  - Full Person + Human-face boxes for V1 LEFTOVERS: v1 40k images NOT
    in v4 train/val (their images already live in faceblur-oid-face-train
    on Kaggle, so they need no new download — labeled locally).
  - Face boxes are collected ONLY for v1 leftovers (small); the kernel
    collects face anchors for fresh-OID candidates itself.

Fast line-split parsing (OID bbox CSV has no quoted commas; lines with
!= 13 fields are counted and skipped). Prints the fresh-OID box-count
histogram so the crowd threshold can be chosen with real numbers.

Outputs (data/v5-crowd/):
  oid_fresh_counts.json   {oid_id: n_person_boxes} for the fresh pool
  v1_leftover_boxes.json  {oid_id: {"person": [...], "faces": [...]}}
                          normalized coords + flags, v1 leftovers only
  oid_scan_stats.json     row counts + pool sizes
"""
import json
import os
import re
import time

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data")
TMP = os.path.join(DATA, "v5-tmp")
OUT = os.path.join(DATA, "v5-crowd")
os.makedirs(OUT, exist_ok=True)

PERSON_MID = "/m/01g317"
FACE_MID = "/m/0dzct"
OID_RE = re.compile(r'"oid_image_id": "([0-9a-f]+)"')


def ids_from_coco_text(path):
    with open(path, encoding="utf-8") as f:
        return set(OID_RE.findall(f.read()))


def ids_from_list(path):
    with open(path, encoding="utf-8") as f:
        return {ln.strip() for ln in f if ln.strip()}


def main():
    t0 = time.time()
    v4_used = (ids_from_coco_text(os.path.join(DATA, "v4-final", "train.json"))
               | ids_from_coco_text(os.path.join(DATA, "v4-final", "val.json")))
    v1 = ids_from_list(os.path.join(DATA, "oid-face-train", "image_list.txt"))
    v3 = ids_from_list(os.path.join(DATA, "v3-data-additions", "image_list.txt"))
    miap_new = ids_from_list(os.path.join(DATA, "v4-new-miap", "image_list.txt"))
    miap_train = set()
    with open(os.path.join(TMP, "miap_images_train.lst"),
              encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line.startswith("train/"):
                miap_train.add(line[6:])

    v1_leftover = v1 - v4_used
    print(f"v4 used: {len(v4_used)}  v1: {len(v1)}  "
          f"v1 leftovers (not in v4): {len(v1_leftover)}")
    excluded_fresh = miap_train | v1 | v3 | v4_used | miap_new
    print(f"fresh-OID exclusion union: {len(excluded_fresh)}")

    csv_path = os.path.join(TMP, "oidv6-train-annotations-bbox.csv")
    size = os.path.getsize(csv_path)
    print(f"OID CSV size: {size} (expect 2258447590)")
    assert size == 2258447590, "OID CSV incomplete — download still running?"

    fresh_counts = {}
    leftover = {}
    n_rows = 0
    n_person_rows = 0
    n_face_rows = 0
    n_bad_lines = 0
    n_bad_coords = 0
    with open(csv_path, encoding="utf-8") as f:
        header = f.readline().strip().split(",")
        assert header[0] == "ImageID" and header[2] == "LabelName", header
        print(f"header: {header}")
        for line in f:
            n_rows += 1
            parts = line.rstrip("\n").split(",")
            if len(parts) < 13:
                # header has 21 cols (13 standard + 8 XClick); data rows
                # must have at least the 13 standard fields
                n_bad_lines += 1
                continue
            label = parts[2]
            if label != PERSON_MID and label != FACE_MID:
                continue
            iid = parts[0]
            is_leftover = iid in v1_leftover
            is_fresh = iid not in excluded_fresh
            if not is_leftover and not is_fresh:
                continue
            try:
                xmin = float(parts[4]); xmax = float(parts[5])
                ymin = float(parts[6]); ymax = float(parts[7])
            except ValueError:
                n_bad_coords += 1
                continue
            if not (0.0 <= xmin < xmax <= 1.0 and 0.0 <= ymin < ymax <= 1.0):
                n_bad_coords += 1
                continue
            if label == PERSON_MID:
                n_person_rows += 1
                if is_fresh:
                    fresh_counts[iid] = fresh_counts.get(iid, 0) + 1
                if is_leftover:
                    leftover.setdefault(iid, {"person": [], "faces": []})
                    leftover[iid]["person"].append({
                        "xmin": xmin, "xmax": xmax,
                        "ymin": ymin, "ymax": ymax,
                        "is_occluded": int(parts[8] or 0),
                        "is_truncated": int(parts[9] or 0),
                        "is_group": int(parts[10] or 0),
                        "is_depiction": int(parts[11] or 0),
                        "is_inside": int(parts[12] or 0),
                    })
            else:
                n_face_rows += 1
                if is_leftover:
                    leftover.setdefault(iid, {"person": [], "faces": []})
                    leftover[iid]["faces"].append(
                        (xmin, ymin, xmax, ymax))
            if n_rows % 5_000_000 == 0:
                print(f"  scanned {n_rows/1e6:.0f}M rows, "
                      f"fresh-OID imgs {len(fresh_counts)}, "
                      f"leftovers {len(leftover)} "
                      f"({time.time()-t0:.0f}s)", flush=True)

    print(f"scan done: {n_rows} rows, {n_person_rows} Person rows "
          f"(kept), {n_face_rows} Face rows (kept), bad lines "
          f"{n_bad_lines}, bad coords {n_bad_coords} "
          f"({time.time()-t0:.0f}s)")
    print(f"fresh OID images with >=1 Person box: {len(fresh_counts)}")
    print(f"v1 leftovers with >=1 Person or Face box: {len(leftover)}")
    n_left_person = sum(1 for v in leftover.values() if v["person"])
    print(f"v1 leftovers with >=1 Person box: {n_left_person}")

    hist = {}
    for n in fresh_counts.values():
        hist[n] = hist.get(n, 0) + 1
    print("fresh-OID Person-box count histogram (top counts):")
    for k in sorted(hist):
        if k <= 20 or hist[k] >= 50:
            print(f"  {k:3d} boxes: {hist[k]:6d} images")
    print("cumulative >=N (fresh OID):")
    for n in (3, 4, 5, 6, 7, 8, 10, 12, 15):
        print(f"  >={n:2d}: {sum(1 for v in fresh_counts.values() if v >= n)}")
    lh = {}
    for v in leftover.values():
        lh[len(v["person"])] = lh.get(len(v["person"]), 0) + 1
    print("v1-leftover Person-box histogram:")
    for k in sorted(lh):
        print(f"  {k:3d} boxes: {lh[k]:5d} images")
    for n in (3, 4, 5):
        print(f"  leftover >={n}: "
              f"{sum(1 for v in leftover.values() if len(v['person']) >= n)}")

    with open(os.path.join(OUT, "oid_fresh_counts.json"), "w") as f:
        json.dump(fresh_counts, f)
    with open(os.path.join(OUT, "v1_leftover_boxes.json"), "w") as f:
        json.dump(leftover, f)
    stats = {
        "oid_csv_rows": n_rows,
        "person_rows_kept": n_person_rows,
        "face_rows_kept": n_face_rows,
        "bad_lines": n_bad_lines,
        "bad_coords": n_bad_coords,
        "fresh_oid_images_with_person": len(fresh_counts),
        "v1_leftovers": len(v1_leftover),
        "v1_leftovers_with_boxes": len(leftover),
        "v1_leftovers_with_person": n_left_person,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(OUT, "oid_scan_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(f"DONE in {time.time()-t0:.0f}s -> {OUT}")


if __name__ == "__main__":
    main()
