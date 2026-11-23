#!/usr/bin/env python3
"""v4 merge: combine the three label sources into final train.json/val.json.

Inputs:
  1. data/v4-labels/train.json + val.json (labels kernel v2, rule v1.1):
     22,645 images from the existing sets (OID Person boxes for v1,
     MIAP boxes for the v3 additions).
  2. data/v4-rescue/rescue_labels.json: 3,129 v1 images with MIAP-derived
     boxes (MIAP preferred over OID where both exist — replace).
  3. data/v4-new-miap/new_labels.json (kernel B1+B2 output): ~34k fresh
     MIAP images with MIAP-derived boxes.

Merge rules:
  - Rescue images REPLACE their kernel-v2 entry (same image, better boxes).
  - All three sources must be disjoint by image ID after replacement
    (asserted).
  - Every annotation gets label_source ("oid" for kernel-v2 oid images,
    "miap" otherwise).
  - Re-split stratified by image source (oid / miap / miap_new), seed 44,
    val = 2,000, train = rest. Disjoint by image ID (asserted).
  - COCO image ids renumbered 0..N-1 per file; annotation ids likewise.
  - In-bounds assert on every box.

Outputs (data/v4-final/):
  train.json, val.json, merge_stats.json
"""
import json
import os
import random

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data")
OUT_DIR = os.path.join(DATA, "v4-final")
os.makedirs(OUT_DIR, exist_ok=True)

SEED = 44
VAL_IMAGES = 2000


def load_coco(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def coco_to_items(coco, default_label_source):
    """COCO -> {oid: (image_dict, [annotations])}."""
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
        a = dict(ann)
        a.setdefault("label_source", default_label_source)
        items[oid][1].append(a)
    return items


def make_coco(items, source_of):
    coco_images = []
    coco_anns = []
    ann_id = 0
    for img_idx, (oid, (im, anns)) in enumerate(items):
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
        "info": {"description": "FaceBlur v4: person-upper-part boxes "
                 "(head+shoulders) derived from OID V7 Person + MIAP "
                 "person boxes (rule v1.1)",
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
    # ---- 1. kernel v2 set (train + val combined) ----
    base_items = {}
    for name in ("train.json", "val.json"):
        coco = load_coco(os.path.join(DATA, "v4-labels", name))
        for oid, (im, anns) in coco_to_items(coco, None).items():
            ls = "oid" if im["source"] == "oid" else "miap"
            for a in anns:
                a["label_source"] = ls
            assert oid not in base_items, f"dup {oid} in kernel set"
            base_items[oid] = (im, anns)
    print(f"kernel v2 set: {len(base_items)} images, "
          f"{sum(len(a) for _, a in base_items.values())} boxes")
    n_kernel_v2 = len(base_items)

    # ---- 2. rescue (replace) ----
    rescue = load_coco(os.path.join(DATA, "v4-rescue", "rescue_labels.json"))
    rescue_items = coco_to_items(rescue, "miap")
    replaced = 0
    for oid, (im, anns) in rescue_items.items():
        if oid in base_items:
            replaced += 1
        base_items[oid] = (im, anns)
    print(f"rescue: {len(rescue_items)} images, {replaced} replaced, "
          f"{len(rescue_items) - replaced} newly added")

    # ---- 3. new MIAP images ----
    new = load_coco(os.path.join(DATA, "v4-new-miap", "new_labels.json"))
    new_items = coco_to_items(new, "miap")
    overlap = set(new_items) & set(base_items)
    assert not overlap, f"new-MIAP overlap with base set: {len(overlap)}"
    for oid, (im, anns) in new_items.items():
        base_items[oid] = (im, anns)
    print(f"new MIAP: {len(new_items)} images, "
          f"{sum(len(a) for _, a in new_items.values())} boxes")

    total = len(base_items)
    total_boxes = sum(len(a) for _, a in base_items.values())
    print(f"merged total: {total} images, {total_boxes} boxes")

    # ---- stratified split ----
    source_of = {oid: im["source"] for oid, (im, _) in base_items.items()}
    by_source = {}
    for oid in base_items:
        by_source.setdefault(source_of[oid], []).append(oid)
    rng = random.Random(SEED)
    val_ids = set()
    val_counts = {}
    for src, oids in sorted(by_source.items()):
        rng.shuffle(oids)
        n_val = round(VAL_IMAGES * len(oids) / total)
        val_counts[src] = n_val
        val_ids.update(oids[:n_val])
    # fix rounding drift
    while len(val_ids) < VAL_IMAGES:
        for src, oids in sorted(by_source.items()):
            for oid in oids:
                if oid not in val_ids:
                    val_ids.add(oid)
                    val_counts[src] += 1
                    break
            if len(val_ids) >= VAL_IMAGES:
                break
    while len(val_ids) > VAL_IMAGES:
        oid = val_ids.pop()
        val_counts[source_of[oid]] -= 1
    assert len(val_ids) == VAL_IMAGES
    print(f"val split by source: {val_counts}")

    train_items = sorted((oid, v) for oid, v in base_items.items()
                         if oid not in val_ids)
    val_items = sorted((oid, v) for oid, v in base_items.items()
                       if oid in val_ids)
    train_coco = make_coco(train_items, source_of)
    val_coco = make_coco(val_items, source_of)

    # ---- asserts ----
    t_ids = {im["oid_image_id"] for im in train_coco["images"]}
    v_ids = {im["oid_image_id"] for im in val_coco["images"]}
    assert not (t_ids & v_ids), "train/val overlap!"
    for coco in (train_coco, val_coco):
        dims = {im["id"]: (im["width"], im["height"]) for im in coco["images"]}
        for ann in coco["annotations"]:
            w, h = dims[ann["image_id"]]
            x, y, bw, bh = ann["bbox"]
            assert 0 <= x and 0 <= y and x + bw <= w + 0.6 \
                and y + bh <= h + 0.6, f"out-of-bounds {ann['bbox']} in {w}x{h}"

    with open(os.path.join(OUT_DIR, "train.json"), "w") as f:
        json.dump(train_coco, f)
    with open(os.path.join(OUT_DIR, "val.json"), "w") as f:
        json.dump(val_coco, f)

    def src_counts(coco):
        c = {}
        for im in coco["images"]:
            c[im["source"]] = c.get(im["source"], 0) + 1
        return c

    stats = {
        "seed": SEED,
        "val_images_target": VAL_IMAGES,
        "total_images": total,
        "total_boxes": total_boxes,
        "train_images": len(train_coco["images"]),
        "train_boxes": len(train_coco["annotations"]),
        "val_images": len(val_coco["images"]),
        "val_boxes": len(val_coco["annotations"]),
        "train_images_by_source": src_counts(train_coco),
        "val_images_by_source": src_counts(val_coco),
        "kernel_v2_images": n_kernel_v2,
        "rescue_images": len(rescue_items),
        "rescue_replaced": replaced,
        "new_miap_images": len(new_items),
    }
    with open(os.path.join(OUT_DIR, "merge_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(f"DONE: train {stats['train_images']} imgs / "
          f"{stats['train_boxes']} boxes; val {stats['val_images']} imgs / "
          f"{stats['val_boxes']} boxes")


if __name__ == "__main__":
    main()
