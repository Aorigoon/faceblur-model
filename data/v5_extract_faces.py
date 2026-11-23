#!/usr/bin/env python3
"""Extract OID Human-face boxes (normalized -> resized px) for a list of
image IDs, for eye-check renders of crowd-source images.

Reads IDs from a file (one per line), greps the LOCAL OID train bbox CSV
for those IDs, keeps /m/0dzct rows, and converts to pixel coords using the
image dimensions in data/v5-crowd/final/train.json.

Usage: python3 v5_extract_faces.py <ids.txt> <out.json>
Output: {oid_id: [[x, y, w, h], ...]} in resized-image pixels.
"""
import json
import os
import subprocess
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data")
FACE_MID = "/m/0dzct"


def main():
    ids_path, out_path = sys.argv[1], sys.argv[2]
    with open(ids_path, encoding="utf-8") as f:
        ids = [ln.strip() for ln in f if ln.strip()]
    id_set = set(ids)
    print(f"{len(ids)} IDs")

    with open(os.path.join(DATA, "v5-crowd", "final", "train.json"),
              encoding="utf-8") as f:
        coco = json.load(f)
    dims = {im["oid_image_id"]: (im["width"], im["height"])
            for im in coco["images"]}

    csv_path = os.path.join(DATA, "v5-tmp",
                            "oidv6-train-annotations-bbox.csv")
    r = subprocess.run(["grep", "-F", "-f", ids_path, csv_path],
                       capture_output=True, text=True)
    if r.returncode not in (0, 1):
        raise SystemExit(f"grep failed rc={r.returncode}: {r.stderr[-300:]}")
    faces = {}
    n_lines = 0
    for line in r.stdout.splitlines():
        n_lines += 1
        parts = line.split(",")
        if len(parts) < 13 or parts[2] != FACE_MID:
            continue
        iid = parts[0]
        if iid not in id_set or iid not in dims:
            continue
        w, h = dims[iid]
        xmin = float(parts[4]) * w
        xmax = float(parts[5]) * w
        ymin = float(parts[6]) * h
        ymax = float(parts[7]) * h
        faces.setdefault(iid, []).append(
            [round(xmin, 1), round(ymin, 1),
             round(xmax - xmin, 1), round(ymax - ymin, 1)])
    print(f"grep matched {n_lines} lines; face boxes for {len(faces)} "
          f"images, {sum(len(v) for v in faces.values())} boxes")
    with open(out_path, "w") as f:
        json.dump(faces, f)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
