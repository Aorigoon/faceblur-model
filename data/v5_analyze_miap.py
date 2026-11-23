#!/usr/bin/env python3
"""v5 crowd selection, stage 1 (LOCAL): MIAP-side pool analysis.

Loads exclusion sets (v4 train/val file_names, v1 40k, v3 additions 20k,
v4-new-miap 35,322), computes the remaining FRESH MIAP train pool
(MIAP train IDs not used anywhere yet), and scans the MIAP boxes CSV
(37 MB, local) for per-image person-box counts in that pool.

Outputs (data/v5-crowd/):
  exclusions.json   counts of each exclusion set + union size
  miap_fresh_counts.json  {oid_id: {n_person, n_non_depiction}} for the
                          fresh pool (only images with >=1 MIAP box)
Prints the box-count histogram so the crowd threshold can be chosen
with real numbers. MIAP GenderPresentation / AgePresentation NEVER read.
"""
import csv
import json
import os
import re
import time

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data")
TMP = os.path.join(DATA, "v5-tmp")
OUT = os.path.join(DATA, "v5-crowd")
os.makedirs(OUT, exist_ok=True)

OID_RE = re.compile(r'"oid_image_id": "([0-9a-f]+)"')


def ids_from_coco_text(path):
    """Extract oid_image_ids via regex (avoids loading the 87 MB JSON)."""
    with open(path, encoding="utf-8") as f:
        text = f.read()
    return set(OID_RE.findall(text))


def ids_from_list(path):
    with open(path, encoding="utf-8") as f:
        return {ln.strip() for ln in f if ln.strip()}


def main():
    t0 = time.time()
    v4_train = ids_from_coco_text(os.path.join(DATA, "v4-final", "train.json"))
    v4_val = ids_from_coco_text(os.path.join(DATA, "v4-final", "val.json"))
    v1 = ids_from_list(os.path.join(DATA, "oid-face-train", "image_list.txt"))
    v3 = ids_from_list(os.path.join(DATA, "v3-data-additions", "image_list.txt"))
    miap_new = ids_from_list(os.path.join(DATA, "v4-new-miap", "image_list.txt"))
    print(f"v4 train: {len(v4_train)}  v4 val: {len(v4_val)}  "
          f"overlap: {len(v4_train & v4_val)}")
    print(f"v1: {len(v1)}  v3: {len(v3)}  miap_new: {len(miap_new)}")
    assert not (v4_train & v4_val), "v4 train/val overlap!"
    assert len(v4_train) == 58739, len(v4_train)
    assert len(v4_val) == 2000, len(v4_val)
    assert len(v1) == 40000, len(v1)
    assert len(v3) == 20000, len(v3)
    assert len(miap_new) == 35322, len(miap_new)

    used = v4_train | v4_val
    excluded_all = used | v1 | v3 | miap_new

    miap_train = set()
    with open(os.path.join(TMP, "miap_images_train.lst"),
              encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line.startswith("train/"):
                miap_train.add(line[6:])
    print(f"MIAP train list: {len(miap_train)}")
    assert len(miap_train) == 70000, len(miap_train)

    fresh = miap_train - excluded_all
    print(f"fresh MIAP pool (not in v4/v1/v3/miap_new): {len(fresh)}")
    print(f"MIAP train already in v4 train/val: "
          f"{len(miap_train & used)}")
    print(f"MIAP train in v1 but NOT in v4: "
          f"{len((miap_train & v1) - used)}")

    # ---- scan MIAP boxes CSV for the fresh pool ----
    path = os.path.join(TMP, "miap_boxes_train.csv")
    counts = {}
    n_rows = 0
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            n_rows += 1
            if row["LabelName"] != "/m/01g317":
                continue
            iid = row["ImageID"]
            if iid not in fresh:
                continue
            try:
                xmin = float(row["XMin"]); xmax = float(row["XMax"])
                ymin = float(row["YMin"]); ymax = float(row["YMax"])
            except (ValueError, KeyError):
                continue
            if not (0.0 <= xmin < xmax <= 1.0 and 0.0 <= ymin < ymax <= 1.0):
                continue
            c = counts.setdefault(iid, {"n_person": 0, "n_non_depiction": 0})
            c["n_person"] += 1
            if not int(row.get("IsDepictionOf") or 0):
                c["n_non_depiction"] += 1
    print(f"MIAP CSV rows scanned: {n_rows}, fresh images with >=1 "
          f"person box: {len(counts)}")
    print(f"fresh MIAP images with NO MIAP person box: "
          f"{len(fresh) - len(counts)}")

    # histogram of person-box counts
    hist = {}
    for c in counts.values():
        hist[c["n_person"]] = hist.get(c["n_person"], 0) + 1
    print("person-box count histogram (fresh MIAP):")
    for k in sorted(hist):
        print(f"  {k:3d} boxes: {hist[k]:5d} images")
    print("cumulative >=N (all boxes):")
    for n in (3, 4, 5, 6, 7, 8, 10, 12, 15, 20):
        print(f"  >={n:2d}: {sum(1 for c in counts.values() if c['n_person'] >= n)}")
    print("cumulative >=N (non-depiction only):")
    for n in (3, 4, 5, 6, 7, 8, 10):
        print(f"  >={n:2d}: {sum(1 for c in counts.values() if c['n_non_depiction'] >= n)}")

    with open(os.path.join(OUT, "miap_fresh_counts.json"), "w") as f:
        json.dump(counts, f)
    excl = {
        "v4_train": len(v4_train), "v4_val": len(v4_val),
        "v1_40k": len(v1), "v3_additions": len(v3),
        "v4_miap_new": len(miap_new),
        "union_excluded": len(excluded_all),
        "miap_train_total": len(miap_train),
        "miap_fresh_pool": len(fresh),
        "miap_fresh_with_boxes": len(counts),
        "miap_csv_rows": n_rows,
    }
    with open(os.path.join(OUT, "exclusions.json"), "w") as f:
        json.dump(excl, f, indent=2)
    print(f"DONE in {time.time()-t0:.0f}s -> {OUT}")


if __name__ == "__main__":
    main()
