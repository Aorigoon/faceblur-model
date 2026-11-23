#!/usr/bin/env python3
"""WIDER FACE validation split prep (EVAL ONLY).

Source: public Kaggle mirror mksaad/wider-face-a-face-detection-benchmark
(full WIDER FACE, 3.66 GB zip). This script extracts ONLY the val split
(images + wider_face_val_bbx_gt.txt) and converts the boxes to COCO format
(single class: face).

License: WIDER FACE is CC BY-NC-ND 4.0 + academic-only terms — EVAL ONLY,
never mixed into the train set.

Output (~/workspace/faceblur-model/data/widerface-val/):
  images/<event>/<file>.jpg   val images, original files untouched
  annotations.json            COCO format, single category "face"
  stats.json                  measured counts

Usage: python3 wider_prep.py   (expects the mirror zip at
  _staging/wider/wider-face-a-face-detection-benchmark.zip)
"""
import json
import os
import time
import zipfile

from PIL import Image

BASE = os.path.dirname(os.path.abspath(__file__))
ZIP_PATH = os.path.join(
    BASE, "_staging", "wider", "wider-face-a-face-detection-benchmark.zip")
OUT = os.path.join(BASE, "widerface-val")
IMG_OUT = os.path.join(OUT, "images")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def parse_gt(text):
    """Parse wider_face_val_bbx_gt.txt.

    Format per image:
        <relpath.jpg>
        <n_faces>
        x y w h blur expression illumination invalid occlusion pose   (x n)
    Returns dict relpath -> list of (x, y, w, h, invalid).
    """
    lines = text.splitlines()
    out = {}
    i = 0
    while i < len(lines):
        name = lines[i].strip()
        i += 1
        if not name:
            continue
        n = int(lines[i].strip())
        i += 1
        boxes = []
        for _ in range(n):
            parts = lines[i].strip().split()
            i += 1
            x, y, w, h = (float(parts[0]), float(parts[1]),
                          float(parts[2]), float(parts[3]))
            invalid = int(parts[7])
            boxes.append((x, y, w, h, invalid))
        out[name] = boxes
    return out


def main():
    t0 = time.time()
    os.makedirs(IMG_OUT, exist_ok=True)
    zf = zipfile.ZipFile(ZIP_PATH)
    names = zf.namelist()
    log(f"zip entries: {len(names)}")

    gt_name = next((n for n in names
                    if n.endswith("wider_face_val_bbx_gt.txt")), None)
    if gt_name is None:
        raise SystemExit("wider_face_val_bbx_gt.txt not found in zip")
    log(f"gt file: {gt_name}")

    img_names = [n for n in names
                 if "WIDER_val" in n and n.lower().endswith(".jpg")]
    log(f"val images in zip: {len(img_names)}")
    # relative path inside images/, e.g. "0--Parade/0_Parade_....jpg"
    def relpath(n):
        marker = "WIDER_val/images/"
        j = n.find(marker)
        return n[j + len(marker):] if j >= 0 else os.path.basename(n)

    gt = parse_gt(zf.read(gt_name).decode("utf-8", "replace"))
    log(f"gt entries: {len(gt)} images, "
        f"{sum(len(v) for v in gt.values())} boxes (incl. invalid)")

    img_by_rel = {relpath(n): n for n in img_names}
    missing = [r for r in gt if r not in img_by_rel]
    extra = [r for r in img_by_rel if r not in gt]
    log(f"gt images missing from zip: {len(missing)}; "
        f"zip images without gt: {len(extra)}")

    coco_images, coco_anns = [], []
    ann_id = 0
    skipped_invalid = 0
    skipped_degenerate = 0
    total_bytes = 0
    for img_id, (rel, boxes) in enumerate(sorted(gt.items())):
        if rel not in img_by_rel:
            continue
        dest = os.path.join(IMG_OUT, rel)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        if not os.path.exists(dest):
            with zf.open(img_by_rel[rel]) as src, open(dest, "wb") as dst:
                dst.write(src.read())
        total_bytes += os.path.getsize(dest)
        with Image.open(dest) as im:
            w, h = im.size
        coco_images.append({"id": img_id, "file_name": rel,
                            "width": w, "height": h})
        for (x, y, bw, bh, invalid) in boxes:
            if invalid:
                skipped_invalid += 1
                continue
            if bw <= 0 or bh <= 0:
                skipped_degenerate += 1
                continue
            x = max(0.0, min(x, w - 1))
            y = max(0.0, min(y, h - 1))
            bw = max(1.0, min(bw, w - x))
            bh = max(1.0, min(bh, h - y))
            coco_anns.append({
                "id": ann_id, "image_id": img_id, "category_id": 1,
                "bbox": [round(x, 1), round(y, 1), round(bw, 1), round(bh, 1)],
                "area": round(bw * bh, 1), "iscrowd": 0,
            })
            ann_id += 1

    coco = {
        "info": {"description": "WIDER FACE validation split (eval only)",
                 "version": "1.0",
                 "license": "CC BY-NC-ND 4.0, academic use — EVAL ONLY"},
        "licenses": [{"id": 1, "name": "CC BY-NC-ND 4.0",
                      "url": "https://creativecommons.org/licenses/by-nc-nd/4.0/"}],
        "categories": [{"id": 1, "name": "face", "supercategory": "person"}],
        "images": coco_images,
        "annotations": coco_anns,
    }
    with open(os.path.join(OUT, "annotations.json"), "w") as f:
        json.dump(coco, f)
    stats = {
        "images": len(coco_images),
        "boxes": len(coco_anns),
        "boxes_skipped_invalid": skipped_invalid,
        "boxes_skipped_degenerate": skipped_degenerate,
        "gt_images_missing_from_zip": len(missing),
        "zip_images_without_gt": len(extra),
        "images_bytes": total_bytes,
        "total_bytes": total_bytes + os.path.getsize(
            os.path.join(OUT, "annotations.json")),
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(OUT, "stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    log(f"DONE: {len(coco_images)} images, {len(coco_anns)} boxes, "
        f"{total_bytes/1e9:.2f} GB, {time.time()-t0:.0f}s")
    log(f"output dir: {OUT}")


if __name__ == "__main__":
    main()
