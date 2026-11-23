#!/usr/bin/env python3
"""v4 rescue: MIAP person boxes for v1 images that are in the MIAP train set.

Only 5,162/40,000 v1 images have OID Person boxes (OID partial annotation).
But 3,382 v1 images are in the MIAP train set, and MIAP boxes are exhaustive
— so those images get MIAP-derived upper-part boxes instead of nothing (or
instead of their OID-derived boxes, where present — MIAP is preferred
because it is exhaustive).

Runs LOCALLY (MIAP boxes CSV is only 37 MB). Reuses the rule + build logic
from v4_labels_prep.py (rule v1.1, with the eye-check top-anchor fix).

Output: data/v4-rescue/rescue_labels.json (COCO, category person-upper,
annotations carry label_source="miap") + rescue_stats.json.
The merge step replaces these images' OID-derived boxes (if any) with the
MIAP-derived ones and adds the rest as new images.
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v4_labels_prep as v4

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data")
OUT_DIR = os.path.join(DATA, "v4-rescue")
os.makedirs(OUT_DIR, exist_ok=True)


def main():
    t0 = time.time()
    with open(os.path.join(DATA, "oid-face-train", "annotations.json"),
              encoding="utf-8") as f:
        coco = json.load(f)
    images = {}
    id_to_oid = {}
    for im in coco["images"]:
        oid = im.get("oid_image_id") or im["file_name"].rsplit(".", 1)[0]
        images[oid] = {"w": im["width"], "h": im["height"],
                       "file_name": im["file_name"], "faces": []}
        id_to_oid[im["id"]] = oid
    for ann in coco["annotations"]:
        oid = id_to_oid.get(ann["image_id"])
        if oid:
            x, y, w, h = ann["bbox"]
            images[oid]["faces"].append((x, y, x + w, y + h))
    print(f"v1 images: {len(images)}")

    miap_boxes = v4.collect_miap_person_boxes(set(images))
    print(f"v1 images with MIAP person boxes: {len(miap_boxes)}")

    subset = {oid: images[oid] for oid in miap_boxes}
    kept, counters = v4.build({"oid": subset, "miap": {}},
                              {"oid": miap_boxes, "miap": {}})
    rescued = kept["oid"]
    print(f"rescued images (kept): {len(rescued)}")
    print(f"counters: {counters}")

    # COCO with label_source="miap" on every annotation
    items = sorted(rescued.items())
    source_of = {oid: "oid" for oid, _ in items}
    rescue_coco = v4.make_coco(items, source_of)
    for ann in rescue_coco["annotations"]:
        ann["label_source"] = "miap"
    with open(os.path.join(OUT_DIR, "rescue_labels.json"), "w") as f:
        json.dump(rescue_coco, f)

    # How many of these were already kept via OID boxes in the kernel set?
    with open(os.path.join(DATA, "v4-labels", "train.json"),
              encoding="utf-8") as f:
        train_ids = {im["oid_image_id"] for im in json.load(f)["images"]}
    with open(os.path.join(DATA, "v4-labels", "val.json"),
              encoding="utf-8") as f:
        val_ids = {im["oid_image_id"] for im in json.load(f)["images"]}
    already = set(rescued) & (train_ids | val_ids)
    stats = {
        "v1_images_in_miap": len(miap_boxes),
        "rescued_images": len(rescued),
        "rescued_boxes": len(rescue_coco["annotations"]),
        "already_kept_via_oid_boxes": len(already),
        "newly_added_images": len(rescued) - len(already),
        "counters": counters,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(OUT_DIR, "rescue_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(f"DONE: {len(rescued)} rescued images, "
          f"{len(rescue_coco['annotations'])} boxes, "
          f"{len(already)} already kept (will be replaced), "
          f"{len(rescued) - len(already)} newly added "
          f"({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
