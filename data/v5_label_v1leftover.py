#!/usr/bin/env python3
"""v5 crowd: label the V1-LEFTOVER OID images LOCALLY.

V1 leftovers = v1 40k images (faceblur-oid-face-train) NOT in v4
train/val. Their images already live on Kaggle, so no download is
needed — only labels. Person boxes come from the local OID CSV scan
(data/v5-crowd/v1_leftover_boxes.json, stage 2); face anchors come from
the v1 annotations.json (OID Human-face boxes, same as v4).

Only crowd-dense leftovers are labeled: >= V5_MIN_PERSON OID Person
boxes (default 5, same threshold as the MIAP pool). Rule v1.1 + filters
are REUSED from v4_labels_prep.py (imported, not copied) so the rule
cannot drift.

Output: data/v5-crowd/v1_leftover_labels.json (COCO, category
person-upper, source="oid", label_source="oid") +
v1_leftover_stats.json. Merged with the kernel output by v5_merge.py.
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v4_labels_prep as v4

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data")
OUT_DIR = os.path.join(DATA, "v5-crowd")
os.makedirs(OUT_DIR, exist_ok=True)

MIN_PERSON = int(os.environ.get("V5_MIN_PERSON", "5"))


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

    with open(os.path.join(OUT_DIR, "v1_leftover_boxes.json"),
              encoding="utf-8") as f:
        leftover = json.load(f)
    print(f"v1 leftovers with boxes: {len(leftover)}")

    # crowd-dense subset only
    selected = {oid: boxes for oid, boxes in leftover.items()
                if len(boxes["person"]) >= MIN_PERSON}
    print(f"v1 leftovers with >={MIN_PERSON} Person boxes: {len(selected)}")
    missing_dims = [oid for oid in selected if oid not in images]
    assert not missing_dims, f"leftovers missing from v1 annotations: {missing_dims[:5]}"

    person_boxes = {oid: boxes["person"] for oid, boxes in selected.items()}
    subset = {oid: images[oid] for oid in selected}
    kept, counters = v4.build({"oid": subset, "miap": {}},
                              {"oid": person_boxes, "miap": {}})
    kept_oid = kept["oid"]
    print(f"kept images (after filters): {len(kept_oid)}")
    print(f"counters: {counters}")

    items = sorted(kept_oid.items())
    source_of = {oid: "oid" for oid, _ in items}
    out_coco = v4.make_coco(items, source_of)
    for ann in out_coco["annotations"]:
        ann["label_source"] = "oid"
    with open(os.path.join(OUT_DIR, "v1_leftover_labels.json"), "w") as f:
        json.dump(out_coco, f)

    stats = {
        "min_person_boxes": MIN_PERSON,
        "v1_leftovers_with_boxes": len(leftover),
        "selected_crowd_dense": len(selected),
        "kept_images": len(kept_oid),
        "kept_boxes": len(out_coco["annotations"]),
        "counters": counters,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(OUT_DIR, "v1_leftover_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(f"DONE: {len(kept_oid)} images, "
          f"{len(out_coco['annotations'])} boxes ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
