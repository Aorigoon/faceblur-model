#!/usr/bin/env python3
"""Render teacher eye-check samples: 10 street + 10 OID images with
BlazeFace boxes drawn (score labels), saved under
eval/teacher-check/ for human review BEFORE any training use.

Sampling: stratified per source — 5 images with >=3 boxes, 3 with 2
boxes, 2 with 1 box (seed 7) — so both crowded and sparse cases are
seen. Prints the sample list for the report.

Usage: python3 render_teacher_check.py <images_dir> <annotations.json>
"""
import json
import os
import random
import sys

from PIL import Image, ImageDraw

OUT = os.path.expanduser("~/workspace/faceblur-model/eval/teacher-check")


def pick(images, anns_by_img, n, seed):
    rng = random.Random(seed)
    by_count = {}
    for img in images:
        by_count.setdefault(len(anns_by_img.get(img["id"], [])), []).append(img)
    want = [(3, 5), (2, 3), (1, 2)]  # (min boxes, count)
    chosen = []
    for min_boxes, count in want:
        pool = [img for img in images
                if len(anns_by_img.get(img["id"], [])) >= min_boxes
                and img not in chosen]
        rng.shuffle(pool)
        chosen.extend(pool[:count])
    if len(chosen) < n:
        rest = [img for img in images if img not in chosen]
        rng.shuffle(rest)
        chosen.extend(rest[:n - len(chosen)])
    return chosen[:n]


def main():
    img_dir, ann_path = sys.argv[1], sys.argv[2]
    with open(ann_path) as f:
        coco = json.load(f)
    anns_by_img = {}
    for a in coco["annotations"]:
        anns_by_img.setdefault(a["image_id"], []).append(a)
    oid_imgs = [i for i in coco["images"] if i.get("source") == "oid"]
    st_imgs = [i for i in coco["images"]
               if str(i.get("source", "")).startswith("street:")]
    os.makedirs(OUT, exist_ok=True)
    samples = []
    for label, pool, seed in (("oid", oid_imgs, 7), ("street", st_imgs, 8)):
        for img in pick(pool, anns_by_img, 10, seed):
            p = os.path.join(img_dir, img["file_name"])
            pil = Image.open(p).convert("RGB")
            d = ImageDraw.Draw(pil)
            for a in anns_by_img.get(img["id"], []):
                x, y, w, h = a["bbox"]
                d.rectangle([x, y, x + w, y + h], outline=(255, 0, 0),
                            width=3)
                d.text((x + 2, max(0, y - 12)),
                       f"{a.get('teacher_score', 0):.2f}", fill=(255, 0, 0))
            out = os.path.join(OUT, f"check_{label}_{img['file_name']}")
            pil.save(out, quality=90)
            samples.append((label, img["file_name"],
                            len(anns_by_img.get(img["id"], [])),
                            img.get("source", ""), out))
    for label, fn, n, src, out in samples:
        print(f"{label:6s} {fn} boxes={n} src={src} -> {out}")
    print(f"TOTAL: {len(samples)} renders in {OUT}")


if __name__ == "__main__":
    main()
