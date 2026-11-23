#!/usr/bin/env python3
"""v5 crowd merge: combine the kernel labels + local v1-leftover labels
into the final crowd train.json.

Inputs:
  1. data/v5-crowd/kernel/new_labels.json (kernel C1+C2 output): fresh
     crowd images (source="crowd", label_source miap/oid).
  2. data/v5-crowd/v1_leftover_labels.json (local): v1 40k images not in
     v4 (source="oid", label_source="oid", images already in
     faceblur-oid-face-train).

Merge rules:
  - Both sources must be disjoint by image ID (asserted) and disjoint
    vs v4 train.json + val.json file_names (asserted — HARD, must be 0).
  - All images go to TRAIN (no separate crowd val — v5 training uses
    v4's val.json for best.pt selection; documented in the README).
  - COCO image ids renumbered 0..N-1; annotation ids likewise.
  - In-bounds assert on every box; every image >= 1 box (asserted).

Outputs (data/v5-crowd/final/):
  train.json, merge_stats.json
"""
import json
import os
import re

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data")
V5 = os.path.join(DATA, "v5-crowd")
OUT_DIR = os.path.join(V5, "final")
os.makedirs(OUT_DIR, exist_ok=True)

OID_RE = re.compile(r'"oid_image_id": "([0-9a-f]+)"')


def load_coco(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def coco_to_items(coco):
    items = {}
    id_to_oid = {}
    for im in coco["images"]:
        oid = im["oid_image_id"]
        id_to_oid[im["id"]] = oid
        items[oid] = (dict(im), [])
    for ann in coco["annotations"]:
        oid = id_to_oid.get(ann["image_id"])
        if oid is None:
            continue
        items[oid][1].append(dict(ann))
    return items


def make_coco(items, source_of):
    coco_images = []
    coco_anns = []
    ann_id = 0
    for img_idx, (oid, (im, anns)) in enumerate(items):
        assert anns, f"image {oid} has 0 boxes"
        coco_images.append({"id": img_idx, "file_name": im["file_name"],
                            "width": im["width"], "height": im["height"],
                            "oid_image_id": oid,
                            "source": source_of[oid]})
        for a in anns:
            na = {"id": ann_id, "image_id": img_idx, "category_id": 1,
                  "bbox": a["bbox"], "area": a["area"], "iscrowd": 0,
                  "is_group": a["is_group"],
                  "is_depiction": a["is_depiction"],
                  "is_occluded": a["is_occluded"],
                  "is_truncated": a["is_truncated"],
                  "frac": a["frac"],
                  "face_anchored": a["face_anchored"],
                  "person_bbox": a["person_bbox"],
                  "label_source": a["label_source"]}
            coco_anns.append(na)
            ann_id += 1
    return {
        "info": {"description": "FaceBlur v5: CROWD-DENSE training data — "
                 "person-upper-part boxes (head+shoulders, rule v1.1 "
                 "identical to v4) for crowd-dense MIAP + OID images; "
                 "mixed with the v4 train set for v5 resume training",
                 "version": "1.0",
                 "license": "CC BY 2.0 (images) / CC BY 4.0 (annotations); "
                            "MIAP CC BY 4.0"},
        "licenses": [{"id": 1, "name": "CC BY 2.0",
                      "url": "https://creativecommons.org/licenses/by/2.0/"}],
        "categories": [{"id": 1, "name": "person-upper",
                        "supercategory": "person"}],
        "images": coco_images,
        "annotations": coco_anns,
    }


def main():
    kernel = load_coco(os.path.join(V5, "kernel", "new_labels.json"))
    kernel_items = coco_to_items(kernel)
    print(f"kernel labels: {len(kernel_items)} images, "
          f"{sum(len(a) for _, a in kernel_items.values())} boxes")

    left = load_coco(os.path.join(V5, "v1_leftover_labels.json"))
    left_items = coco_to_items(left)
    print(f"v1-leftover labels: {len(left_items)} images, "
          f"{sum(len(a) for _, a in left_items.values())} boxes")

    overlap = set(kernel_items) & set(left_items)
    assert not overlap, f"kernel/v1-leftover overlap: {len(overlap)}"
    all_items = dict(kernel_items)
    all_items.update(left_items)
    print(f"merged total: {len(all_items)} images, "
          f"{sum(len(a) for _, a in all_items.values())} boxes")

    # HARD disjointness check vs v4 train/val file_names
    v4_used = set()
    for name in ("train.json", "val.json"):
        with open(os.path.join(DATA, "v4-final", name),
                  encoding="utf-8") as f:
            v4_used |= set(OID_RE.findall(f.read()))
    v4_overlap = set(all_items) & v4_used
    print(f"overlap vs v4 train/val: {len(v4_overlap)}")
    assert not v4_overlap, f"MERGED SET OVERLAPS v4: {len(v4_overlap)}"

    source_of = {oid: im["source"] for oid, (im, _) in all_items.items()}
    items = sorted(all_items.items())
    train_coco = make_coco(items, source_of)

    dims = {im["id"]: (im["width"], im["height"])
            for im in train_coco["images"]}
    for ann in train_coco["annotations"]:
        w, h = dims[ann["image_id"]]
        x, y, bw, bh = ann["bbox"]
        assert 0 <= x and 0 <= y and x + bw <= w + 0.6 \
            and y + bh <= h + 0.6, f"out-of-bounds {ann['bbox']} in {w}x{h}"

    with open(os.path.join(OUT_DIR, "train.json"), "w") as f:
        json.dump(train_coco, f)

    def src_counts(coco):
        c = {}
        for im in coco["images"]:
            c[im["source"]] = c.get(im["source"], 0) + 1
        return c

    def label_src_counts(coco):
        c = {}
        for a in coco["annotations"]:
            c[a["label_source"]] = c.get(a["label_source"], 0) + 1
        return c

    stats = {
        "total_images": len(train_coco["images"]),
        "total_boxes": len(train_coco["annotations"]),
        "images_by_source": src_counts(train_coco),
        "boxes_by_label_source": label_src_counts(train_coco),
        "kernel_images": len(kernel_items),
        "v1_leftover_images": len(left_items),
        "overlap_vs_v4_train_val": 0,
        "mean_boxes_per_image": round(
            len(train_coco["annotations"]) / len(train_coco["images"]), 2),
    }
    with open(os.path.join(OUT_DIR, "merge_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(f"DONE: {stats['total_images']} images, "
          f"{stats['total_boxes']} boxes "
          f"(mean {stats['mean_boxes_per_image']}/image)")


if __name__ == "__main__":
    main()
