#!/usr/bin/env python3
"""v5 crowd selection, stage 3 (LOCAL): pick the exact candidate list.

Reads the stage-1/2 outputs (miap_fresh_counts.json, oid_fresh_counts.json,
v1_leftover_boxes.json) and writes candidates.json — the exact list the
C1 kernel downloads + labels.

Selection criterion (recorded in candidates.json "selection" + stats):
  - MIAP pool: every remaining fresh MIAP train image with >= V5_MIAP_MIN
    (default 5) MIAP person boxes. MIAP boxes are exhaustive, so the count
    is the true number of people in the image.
  - OID pool: fresh OID train images (not MIAP / v1 / v3 / v4) with >=
    V5_OID_MIN OID Person boxes; if V5_OID_TOPN > 0, instead take the
    top-N by Person-box count (ties broken by seeded shuffle, seed 44).
  - V1 leftovers: handled by v5_label_v1leftover.py (local labels, images
    already on Kaggle) — NOT in candidates.json; counted here for the
    total-size check only.

Disjointness is structural: all three pools exclude v4 train/val +
v1 40k (where used) by construction in stages 1-2. This script re-asserts
0 overlap of candidates vs v4 train/val file_names before writing.

Outputs (data/v5-crowd/):
  candidates.json       {"selection": {...}, "candidates": [{"id","pool"}]}
  selection_stats.json  counts per pool + threshold yields
"""
import json
import os
import random
import re
import time

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data")
OUT = os.path.join(DATA, "v5-crowd")
os.makedirs(OUT, exist_ok=True)

SEED = 44
MIAP_MIN = int(os.environ.get("V5_MIAP_MIN", "5"))
OID_MIN = int(os.environ.get("V5_OID_MIN", "5"))
OID_TOPN = int(os.environ.get("V5_OID_TOPN", "0"))
V1_MIN = int(os.environ.get("V5_MIN_PERSON", "5"))
OID_RE = re.compile(r'"oid_image_id": "([0-9a-f]+)"')


def ids_from_coco_text(path):
    with open(path, encoding="utf-8") as f:
        return set(OID_RE.findall(f.read()))


def main():
    t0 = time.time()
    with open(os.path.join(OUT, "miap_fresh_counts.json")) as f:
        miap_counts = json.load(f)
    with open(os.path.join(OUT, "oid_fresh_counts.json")) as f:
        oid_counts = json.load(f)
    with open(os.path.join(OUT, "v1_leftover_boxes.json")) as f:
        leftover = json.load(f)

    miap_sel = sorted(iid for iid, c in miap_counts.items()
                      if c["n_person"] >= MIAP_MIN)
    print(f"MIAP fresh >= {MIAP_MIN} person boxes: {len(miap_sel)}")

    if OID_TOPN > 0:
        rng = random.Random(SEED)
        ranked = sorted(oid_counts.items(),
                        key=lambda kv: (-kv[1], rng.random()))
        oid_sel = sorted(iid for iid, _ in ranked[:OID_TOPN])
        min_count = min(oid_counts[i] for i in oid_sel)
        print(f"OID fresh top-{OID_TOPN} by Person count: {len(oid_sel)} "
              f"(min count in selection: {min_count})")
        oid_criterion = f"top-{OID_TOPN} by Person-box count (seed {SEED} tie-break)"
    else:
        oid_sel = sorted(iid for iid, n in oid_counts.items() if n >= OID_MIN)
        print(f"OID fresh >= {OID_MIN} Person boxes: {len(oid_sel)}")
        oid_criterion = f">= {OID_MIN} OID Person boxes"
    v1_sel = sorted(oid for oid, b in leftover.items()
                    if len(b["person"]) >= V1_MIN)
    print(f"v1 leftovers >= {V1_MIN} Person boxes: {len(v1_sel)} "
          f"(labeled locally, not in candidates.json)")

    assert not (set(miap_sel) & set(oid_sel)), "MIAP/OID selection overlap!"
    assert not (set(miap_sel) & set(v1_sel)), "MIAP/v1 selection overlap!"
    assert not (set(oid_sel) & set(v1_sel)), "OID/v1 selection overlap!"

    # re-assert disjointness vs v4 train/val file_names (hard requirement)
    v4_used = (ids_from_coco_text(os.path.join(DATA, "v4-final", "train.json"))
               | ids_from_coco_text(os.path.join(DATA, "v4-final", "val.json")))
    overlap = (set(miap_sel) | set(oid_sel) | set(v1_sel)) & v4_used
    print(f"overlap vs v4 train/val: {len(overlap)}")
    assert not overlap, f"SELECTION OVERLAPS v4: {len(overlap)}"

    cands = ([{"id": iid, "pool": "miap_fresh"} for iid in miap_sel]
             + [{"id": iid, "pool": "oid_fresh"} for iid in oid_sel])
    rng = random.Random(SEED)
    rng.shuffle(cands)
    selection = {
        "miap_fresh": f"remaining fresh MIAP train images with "
                      f">= {MIAP_MIN} MIAP person boxes "
                      f"(exhaustive boxes; pool 11,296)",
        "oid_fresh": f"fresh OID V7 train images (not MIAP train / v1 "
                     f"40k / v3 additions / v4 train+val) with "
                     f"{oid_criterion}",
        "v1_leftover": f"v1 40k images not in v4 train/val with "
                       f">= {V1_MIN} OID Person boxes; images already in "
                       f"faceblur-oid-face-train; labeled locally",
        "seed": SEED,
        "disjoint_vs_v4_train_val_overlap": 0,
    }
    with open(os.path.join(OUT, "candidates.json"), "w") as f:
        json.dump({"selection": selection, "candidates": cands}, f)
    stats = {
        "miap_min": MIAP_MIN, "oid_min": OID_MIN, "oid_topn": OID_TOPN,
        "v1_min": V1_MIN, "seed": SEED,
        "miap_fresh_selected": len(miap_sel),
        "oid_fresh_selected": len(oid_sel),
        "candidates_total": len(cands),
        "v1_leftover_selected": len(v1_sel),
        "grand_total_selected": len(cands) + len(v1_sel),
        "overlap_vs_v4_train_val": 0,
        "selection": selection,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(OUT, "selection_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(f"DONE: {len(cands)} kernel candidates "
          f"({len(miap_sel)} MIAP + {len(oid_sel)} OID) + "
          f"{len(v1_sel)} v1 leftovers = "
          f"{len(cands) + len(v1_sel)} total selected "
          f"({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
