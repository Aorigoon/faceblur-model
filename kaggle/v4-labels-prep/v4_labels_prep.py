#!/usr/bin/env python3
"""FaceBlur v4 labels — PERSON-UPPER-PART boxes from OID Person + MIAP boxes.

Runs in a Kaggle CPU kernel (preferred) or locally as a fallback.
Builds train.json (58k) + val.json (2k) COCO files, single class
"person-upper", for the v4 reframe: the model learns the UPPER PART of a
person (head + shoulders), NOT the face. Goal: a human eye must not
recognize the person. OVER-BLUR IS GOOD — err toward bigger boxes.

Sources (both license-cleared for commercial TRAIN):
  - v1 image set (40,000 OID images, zainislamicstudio/faceblur-oid-face-train):
    OID V7 train Person boxes (LabelName /m/01g317) from
    oidv6-train-annotations-bbox.csv (V7 reuses V6 train boxes).
  - v3 additions image set (20,000 MIAP images,
    zainislamicstudio/faceblur-v3-data-additions): MIAP exhaustive person
    boxes from open_images_extended_miap_boxes_train.csv.
Image IDs + dimensions come from the two datasets' own annotations.json
files (attached as kernel inputs) — the exact image sets, no re-sampling.
NO teacher labels, NO WIDER, NO vlog clips, NO street videos.

Filters (documented decisions):
  - IsDepiction (OID) / IsDepictionOf (MIAP): DROP — pictures of people
    (posters, screens, statues) are not real people to blur.
  - IsGroupOf: KEEP — a group's upper part is the heads of the group;
    blurring it is correct, and over-blur is success.
  - IsOccluded: KEEP — occlusion does not remove the need to blur the
    visible upper part.
  - IsTruncated: KEEP, with a larger upper-part fraction (see rule) —
    a bottom-truncated person (waist-up shot) has its upper part as a
    larger fraction of the visible box.
  - IsInsideOf (MIAP only): KEEP — a person inside another object
    (e.g. a car) is still a real person.
  - Degenerate: DROP upper boxes with either dim < 8 px at 384 input
    (scale = 384 / max(w, h) of the stored image).
  - Exact-duplicate upper boxes (same rounded coords): DROP dups.
  - Images with 0 valid upper boxes: DROP from the dataset (recorded).

UPPER-PART RULE (exact, v1 — validated by eye-check on the VM):
  Let P = person box (pixels), H = P height, faces = OID Human-face boxes
  (from the v1/v3 annotations.json) whose CENTER falls inside P.
    x_min = P.x_min, x_max = P.x_max   (no width expansion: shoulders
      already span the body width; expansion would merge adjacent people
      in crowds)
    y_min = P.y_min
    frac  = 0.50 if P.is_truncated else 0.35
    y_max = P.y_min + frac * H
    if faces:
        y_max = max(y_max, max(face.y_max) + 0.5 * max(face.height))
    y_max = min(y_max, P.y_max)
    y_min = P.y_min, EXCEPT if faces: y_min = min(y_min, min(face.y_min)
      - 0.25 * that face's height), clamped >= 0 (top anchor, v1.1:
      person boxes sometimes start below the top of the head)
  Rationale: top 35% of a full-body box covers head + shoulders + upper
  chest; 50% for truncated boxes (waist-up: the visible box is mostly
  upper body already). The face anchor guarantees the head is covered
  with a shoulder margin below the chin. Err bigger throughout.

Split: stratified by source (OID/MIAP proportional to kept images),
seed 44, val = 2,000 images, train = the rest, disjoint by image ID.

Output (in /kaggle/working/faceblur-v4-labels, or ./faceblur-v4-labels):
  train.json, val.json   COCO, single category "person-upper"
  stats.json             measured counts (incl. per-filter drops,
                         face-coverage check, per-source split counts)

License: OID annotations CC BY 4.0, images listed CC BY 2.0; MIAP CC BY 4.0.
oid_image_id + source kept per image. MIAP GenderPresentation /
AgePresentation columns are NEVER read (fairness-eval only per data card).
"""
import csv
import json
import os
import random
import subprocess
import time

# ---------------- config (override via env) ----------------
VAL_IMAGES = int(os.environ.get("V4_VAL_IMAGES", "2000"))
SEED = int(os.environ.get("V4_SEED", "44"))
TRAIN_INPUT = int(os.environ.get("V4_TRAIN_INPUT", "384"))
MIN_DIM_384 = float(os.environ.get("V4_MIN_DIM_384", "8"))
FRAC_BASE = float(os.environ.get("V4_FRAC_BASE", "0.35"))
FRAC_TRUNC = float(os.environ.get("V4_FRAC_TRUNC", "0.50"))
FACE_MARGIN = float(os.environ.get("V4_FACE_MARGIN", "0.5"))
FACE_TOP_MARGIN = float(os.environ.get("V4_FACE_TOP_MARGIN", "0.25"))
PERSON_CLASS_NAME = "Person"

GCS_BASE = "https://storage.googleapis.com/openimages"
CLASS_DESC_URL = f"{GCS_BASE}/2018_04/class-descriptions-boxable.csv"
TRAIN_BBOX_URL = f"{GCS_BASE}/v6/oidv6-train-annotations-bbox.csv"
MIAP_BOXES_URL = (f"{GCS_BASE}/open_images_extended_miap/"
                  "open_images_extended_miap_boxes_train.csv")

if os.path.isdir("/kaggle/working"):
    BASE_DIR = "/kaggle/working"
else:
    BASE_DIR = os.getcwd()
OUT_DIR = os.path.join(BASE_DIR, "faceblur-v4-labels")
TMP_DIR = os.path.join(BASE_DIR, ".v4_tmp")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(TMP_DIR, exist_ok=True)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def download_file(url, dest, label):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        log(f"{label}: already present ({os.path.getsize(dest)/1e6:.0f} MB), skipping")
        return True
    log(f"{label}: downloading {url}")
    t0 = time.time()
    r = subprocess.run(
        ["curl", "-L", "--fail", "--retry", "3", "--retry-delay", "5",
         "-C", "-", "-o", dest, url],
        capture_output=True, text=True)
    if r.returncode != 0:
        log(f"{label}: FAILED rc={r.returncode}: {r.stderr[-500:]}")
        return False
    log(f"{label}: done {os.path.getsize(dest)/1e6:.0f} MB in {time.time()-t0:.0f}s")
    return True


def find_person_label_id():
    path = os.path.join(TMP_DIR, "class-descriptions-boxable.csv")
    if not download_file(CLASS_DESC_URL, path, "class-descriptions"):
        raise SystemExit("could not download class descriptions")
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) >= 2 and row[1].strip() == PERSON_CLASS_NAME:
                log(f"person class: {row[0]} = {row[1]}")
                return row[0]
    raise SystemExit(f"class '{PERSON_CLASS_NAME}' not found in descriptions")


def find_input_annotations():
    """Locate the two attached datasets' annotations.json files."""
    found = {}
    roots = ["/kaggle/input"]
    if os.path.isdir("data"):
        roots.append("data")
    for root in roots:
        if not os.path.isdir(root):
            continue
        for dirpath, _dirs, files in os.walk(root):
            if "annotations.json" not in files:
                continue
            leaf = os.path.basename(dirpath.rstrip("/"))
            if "faceblur-oid-face-train" in dirpath or leaf == "oid-face-train":
                found["oid"] = os.path.join(dirpath, "annotations.json")
            elif "faceblur-v3-data-additions" in dirpath or leaf == "v3-data-additions":
                found["miap"] = os.path.join(dirpath, "annotations.json")
    if "oid" not in found or "miap" not in found:
        raise SystemExit(f"could not find both input annotations.json files: {found}")
    log(f"input annotations: oid={found['oid']}, miap={found['miap']}")
    return found


def load_image_sets(paths):
    """Return {source: {oid_id: (w, h, file_name, [face boxes px])}}.

    Face boxes come from the datasets' own COCO annotations (OID Human-face
    boxes, /m/0dzct) and are used ONLY as anchors for the upper-part rule
    and for the face-coverage check — they are real OID labels, not teacher
    labels.
    """
    sets = {}
    for source, path in paths.items():
        with open(path, encoding="utf-8") as f:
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
            if oid is None:
                continue
            x, y, w, h = ann["bbox"]
            images[oid]["faces"].append((x, y, x + w, y + h))
        sets[source] = images
        log(f"{source}: {len(images)} images, "
            f"{sum(len(v['faces']) for v in images.values())} face boxes")
    overlap = set(sets["oid"]) & set(sets["miap"])
    assert not overlap, f"image-ID overlap between sources: {len(overlap)}"
    assert len(sets["oid"]) == 40000, f"oid set size {len(sets['oid'])} != 40000"
    assert len(sets["miap"]) == 20000, f"miap set size {len(sets['miap'])} != 20000"
    log("image sets verified: 40,000 OID + 20,000 MIAP, disjoint")
    return sets


def collect_oid_person_boxes(person_mid, oid_ids):
    """Stream the OID train bbox CSV, keep Person rows for the v1 IDs."""
    path = os.path.join(TMP_DIR, "oidv6-train-annotations-bbox.csv")
    if not download_file(TRAIN_BBOX_URL, path, "train-annotations-bbox"):
        raise SystemExit("could not download train bbox annotations")
    boxes = {}
    n_rows = 0
    n_person_rows = 0
    t0 = time.time()
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            n_rows += 1
            if row["LabelName"] != person_mid:
                continue
            n_person_rows += 1
            iid = row["ImageID"]
            if iid not in oid_ids:
                continue
            try:
                xmin = float(row["XMin"]); xmax = float(row["XMax"])
                ymin = float(row["YMin"]); ymax = float(row["YMax"])
            except (ValueError, KeyError):
                continue
            if not (0.0 <= xmin < xmax <= 1.0 and 0.0 <= ymin < ymax <= 1.0):
                continue
            boxes.setdefault(iid, []).append({
                "xmin": xmin, "xmax": xmax, "ymin": ymin, "ymax": ymax,
                "is_occluded": int(row.get("IsOccluded") or 0),
                "is_truncated": int(row.get("IsTruncated") or 0),
                "is_group": int(row.get("IsGroupOf") or 0),
                "is_depiction": int(row.get("IsDepiction") or 0),
                "is_inside": int(row.get("IsInside") or 0),
            })
            if n_rows % 10_000_000 == 0:
                log(f"  scanned {n_rows/1e6:.0f}M rows, "
                    f"{len(boxes)} OID images with Person boxes "
                    f"({time.time()-t0:.0f}s)")
    log(f"OID bbox scan done: {n_rows/1e6:.1f}M rows, "
        f"{n_person_rows/1e6:.2f}M Person rows, {len(boxes)} target images "
        f"with Person boxes, {sum(len(v) for v in boxes.values())} boxes "
        f"({time.time()-t0:.0f}s)")
    return boxes


def collect_miap_person_boxes(miap_ids):
    """Read the MIAP train boxes CSV, keep rows for the additions IDs.

    MIAP columns: ImageID, LabelName, Confidence, XMin, XMax, YMin, YMax,
    IsOccluded, IsTruncated, IsGroupOf, IsDepictionOf, IsInsideOf,
    GenderPresentation, AgePresentation. The last two are NEVER read.
    """
    path = os.path.join(TMP_DIR, "miap_boxes_train.csv")
    if not download_file(MIAP_BOXES_URL, path, "miap-boxes-train"):
        raise SystemExit("could not download MIAP train boxes")
    boxes = {}
    n_rows = 0
    t0 = time.time()
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            n_rows += 1
            iid = row["ImageID"]
            if iid not in miap_ids:
                continue
            if row["LabelName"] != "/m/01g317":
                continue
            try:
                xmin = float(row["XMin"]); xmax = float(row["XMax"])
                ymin = float(row["YMin"]); ymax = float(row["YMax"])
            except (ValueError, KeyError):
                continue
            if not (0.0 <= xmin < xmax <= 1.0 and 0.0 <= ymin < ymax <= 1.0):
                continue
            boxes.setdefault(iid, []).append({
                "xmin": xmin, "xmax": xmax, "ymin": ymin, "ymax": ymax,
                "is_occluded": int(row.get("IsOccluded") or 0),
                "is_truncated": int(row.get("IsTruncated") or 0),
                "is_group": int(row.get("IsGroupOf") or 0),
                "is_depiction": int(row.get("IsDepictionOf") or 0),
                "is_inside": int(row.get("IsInsideOf") or 0),
            })
    log(f"MIAP boxes scan done: {n_rows/1e6:.2f}M rows, {len(boxes)} target "
        f"images with MIAP person boxes, "
        f"{sum(len(v) for v in boxes.values())} boxes ({time.time()-t0:.0f}s)")
    return boxes


def upper_part_box(pbox, w, h, faces):
    """Apply the UPPER-PART RULE. Returns (x, y, bw, bh, meta) or None.

    meta: dict with frac used, face_anchored flag, orig person box (px).
    """
    px0 = pbox["xmin"] * w
    px1 = pbox["xmax"] * w
    py0 = pbox["ymin"] * h
    py1 = pbox["ymax"] * h
    ph = py1 - py0
    frac = FRAC_TRUNC if pbox["is_truncated"] else FRAC_BASE
    y_min = py0
    y_max = py0 + frac * ph
    face_anchored = False
    if faces:
        inside = [fb for fb in faces
                  if px0 <= (fb[0] + fb[2]) / 2 <= px1
                  and py0 <= (fb[1] + fb[3]) / 2 <= py1]
        if inside:
            # Bottom anchor: cover the lowest head + shoulder margin.
            face_ymax = max(fb[3] for fb in inside)
            face_h = max(fb[3] - fb[1] for fb in inside)
            anchored = face_ymax + FACE_MARGIN * face_h
            if anchored > y_max:
                y_max = anchored
                face_anchored = True
            # Top anchor (eye-check fix, v1.1): the person box sometimes
            # starts BELOW the top of the head (loose OID box), cutting
            # the forehead/helmet off. Extend up to cover the highest
            # face + a hair margin. Only ever extends upward.
            top_face = min(inside, key=lambda fb: fb[1])
            top_anchored = top_face[1] - FACE_TOP_MARGIN * (top_face[3] - top_face[1])
            if top_anchored < y_min:
                y_min = max(0.0, top_anchored)
                face_anchored = True
    y_max = min(y_max, py1)
    bw = px1 - px0
    bh = y_max - y_min
    if bw <= 0 or bh <= 0:
        return None, {"reason": "non_positive"}
    scale = TRAIN_INPUT / max(w, h)
    if bw * scale < MIN_DIM_384 or bh * scale < MIN_DIM_384:
        return None, {"reason": "degenerate",
                      "w384": round(bw * scale, 1),
                      "h384": round(bh * scale, 1)}
    meta = {"frac": frac, "face_anchored": face_anchored,
            "person_bbox_px": [round(px0, 1), round(py0, 1),
                               round(px1 - px0, 1), round(ph, 1)]}
    return (px0, y_min, bw, bh), meta


def build(image_sets, person_boxes):
    """Apply filters + rule to every image. Returns (kept, counters).

    kept: {source: {oid_id: {"w","h","file_name","upper": [(box, meta, flags)]}}}
    """
    counters = {
        "person_boxes_total": 0,
        "dropped_depiction": 0,
        "dropped_non_positive": 0,
        "dropped_degenerate": 0,
        "dropped_duplicate": 0,
        "kept_group": 0,
        "kept_occluded": 0,
        "kept_truncated": 0,
        "kept_inside": 0,
        "face_anchored": 0,
        "images_no_person_box": 0,
        "images_no_valid_box": 0,
    }
    kept = {"oid": {}, "miap": {}}
    for source in ("oid", "miap"):
        for oid, info in image_sets[source].items():
            plist = person_boxes[source].get(oid)
            if not plist:
                counters["images_no_person_box"] += 1
                continue
            w, h = info["w"], info["h"]
            seen = set()
            uppers = []
            for p in plist:
                counters["person_boxes_total"] += 1
                if p["is_depiction"]:
                    counters["dropped_depiction"] += 1
                    continue
                box, meta = upper_part_box(p, w, h, info["faces"])
                if box is None:
                    if meta["reason"] == "degenerate":
                        counters["dropped_degenerate"] += 1
                    else:
                        counters["dropped_non_positive"] += 1
                    continue
                key = (round(box[0], 1), round(box[1], 1),
                       round(box[2], 1), round(box[3], 1))
                if key in seen:
                    counters["dropped_duplicate"] += 1
                    continue
                seen.add(key)
                if p["is_group"]:
                    counters["kept_group"] += 1
                if p["is_occluded"]:
                    counters["kept_occluded"] += 1
                if p["is_truncated"]:
                    counters["kept_truncated"] += 1
                if p["is_inside"]:
                    counters["kept_inside"] += 1
                if meta["face_anchored"]:
                    counters["face_anchored"] += 1
                uppers.append((box, meta, p))
            if not uppers:
                counters["images_no_valid_box"] += 1
                continue
            kept[source][oid] = {"w": w, "h": h,
                                 "file_name": info["file_name"],
                                 "upper": uppers,
                                 "faces": info["faces"]}
    return kept, counters


def face_coverage(kept):
    """Fraction of OID face boxes covered by an upper-part box.

    center_inside: face center inside any upper box of the same image.
    fully_inside: whole face box inside some upper box.
    """
    total = 0
    center_ok = 0
    full_ok = 0
    for source in kept:
        for info in kept[source].values():
            uppers = [u[0] for u in info["upper"]]
            for (fx0, fy0, fx1, fy1) in info["faces"]:
                total += 1
                cx, cy = (fx0 + fx1) / 2, (fy0 + fy1) / 2
                c_ok = any(ux <= cx <= ux + uw and uy <= cy <= uy + uh
                           for (ux, uy, uw, uh) in uppers)
                f_ok = any(ux <= fx0 and uy <= fy0
                           and ux + uw >= fx1 and uy + uh >= fy1
                           for (ux, uy, uw, uh) in uppers)
                center_ok += int(c_ok)
                full_ok += int(f_ok)
    return {"face_boxes_total": total,
            "face_center_inside_upper": center_ok,
            "face_center_inside_frac": round(center_ok / total, 4) if total else None,
            "face_fully_inside_upper": full_ok,
            "face_fully_inside_frac": round(full_ok / total, 4) if total else None}


def make_coco(items, source_of):
    """items: list of (oid_id, info). Returns COCO dict."""
    coco_images = []
    coco_anns = []
    ann_id = 0
    for img_idx, (oid, info) in enumerate(items):
        coco_images.append({"id": img_idx, "file_name": info["file_name"],
                            "width": info["w"], "height": info["h"],
                            "oid_image_id": oid,
                            "source": source_of[oid]})
        for (box, meta, flags) in info["upper"]:
            x, y, bw, bh = box
            coco_anns.append({
                "id": ann_id, "image_id": img_idx, "category_id": 1,
                "bbox": [round(x, 1), round(y, 1), round(bw, 1), round(bh, 1)],
                "area": round(bw * bh, 1), "iscrowd": 0,
                "is_group": flags["is_group"],
                "is_depiction": flags["is_depiction"],
                "is_occluded": flags["is_occluded"],
                "is_truncated": flags["is_truncated"],
                "frac": meta["frac"],
                "face_anchored": meta["face_anchored"],
                "person_bbox": meta["person_bbox_px"],
            })
            ann_id += 1
    return {
        "info": {"description": "FaceBlur v4: person-upper-part boxes "
                 "(head+shoulders) derived from OID V7 Person + MIAP "
                 "person boxes",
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
    t_start = time.time()
    person_mid = find_person_label_id()
    assert person_mid == "/m/01g317", f"Person MID {person_mid} != /m/01g317"
    paths = find_input_annotations()
    image_sets = load_image_sets(paths)

    oid_person = collect_oid_person_boxes(person_mid, set(image_sets["oid"]))
    miap_person = collect_miap_person_boxes(set(image_sets["miap"]))
    person_boxes = {"oid": oid_person, "miap": miap_person}

    kept, counters = build(image_sets, person_boxes)
    n_oid = len(kept["oid"])
    n_miap = len(kept["miap"])
    log(f"kept images: oid={n_oid}, miap={n_miap}, total={n_oid + n_miap}")
    log(f"counters: {counters}")
    coverage = face_coverage(kept)
    log(f"face coverage: {coverage}")

    # ---- stratified split ----
    rng = random.Random(SEED)
    total = n_oid + n_miap
    n_val_oid = round(VAL_IMAGES * n_oid / total)
    n_val_miap = VAL_IMAGES - n_val_oid
    oid_ids = sorted(kept["oid"])
    miap_ids = sorted(kept["miap"])
    rng.shuffle(oid_ids)
    rng.shuffle(miap_ids)
    val_ids = set(oid_ids[:n_val_oid]) | set(miap_ids[:n_val_miap])
    assert len(val_ids) == VAL_IMAGES, f"val size {len(val_ids)} != {VAL_IMAGES}"
    source_of = {}
    train_items, val_items = [], []
    for source in ("oid", "miap"):
        for oid, info in sorted(kept[source].items()):
            source_of[oid] = source
            if oid in val_ids:
                val_items.append((oid, info))
            else:
                train_items.append((oid, info))
    log(f"split: train={len(train_items)} "
        f"(oid={sum(1 for o, _ in train_items if source_of[o] == 'oid')}, "
        f"miap={sum(1 for o, _ in train_items if source_of[o] == 'miap')}), "
        f"val={len(val_items)} (oid={n_val_oid}, miap={n_val_miap})")

    train_coco = make_coco(train_items, source_of)
    val_coco = make_coco(val_items, source_of)

    # ---- sanity: disjoint, in-bounds ----
    train_id_set = {im["oid_image_id"] for im in train_coco["images"]}
    val_id_set = {im["oid_image_id"] for im in val_coco["images"]}
    assert not (train_id_set & val_id_set), "train/val overlap!"
    for coco in (train_coco, val_coco):
        dims = {im["id"]: (im["width"], im["height"]) for im in coco["images"]}
        for ann in coco["annotations"]:
            w, h = dims[ann["image_id"]]
            x, y, bw, bh = ann["bbox"]
            assert 0 <= x and 0 <= y and x + bw <= w + 0.6 and y + bh <= h + 0.6, \
                f"out-of-bounds box {ann['bbox']} in {w}x{h}"

    with open(os.path.join(OUT_DIR, "train.json"), "w") as f:
        json.dump(train_coco, f)
    with open(os.path.join(OUT_DIR, "val.json"), "w") as f:
        json.dump(val_coco, f)

    stats = {
        "seed": SEED,
        "val_images_target": VAL_IMAGES,
        "train_images": len(train_coco["images"]),
        "train_boxes": len(train_coco["annotations"]),
        "val_images": len(val_coco["images"]),
        "val_boxes": len(val_coco["annotations"]),
        "train_images_oid": sum(1 for im in train_coco["images"]
                                if im["source"] == "oid"),
        "train_images_miap": sum(1 for im in train_coco["images"]
                                 if im["source"] == "miap"),
        "val_images_oid": n_val_oid,
        "val_images_miap": n_val_miap,
        "person_label_mid": person_mid,
        "upper_part_rule": {
            "frac_base": FRAC_BASE, "frac_truncated": FRAC_TRUNC,
            "face_margin_x_face_height": FACE_MARGIN,
            "face_top_margin_x_face_height": FACE_TOP_MARGIN,
            "rule_version": "1.1",
            "width": "person box width, no expansion",
            "min_dim_px_at_384": MIN_DIM_384,
        },
        "counters": counters,
        "face_coverage": coverage,
        "elapsed_seconds": round(time.time() - t_start, 1),
    }
    with open(os.path.join(OUT_DIR, "stats.json"), "w") as f:
        json.dump(stats, f, indent=2)

    for fn in os.listdir(TMP_DIR):
        try:
            os.remove(os.path.join(TMP_DIR, fn))
        except OSError:
            pass
    try:
        os.rmdir(TMP_DIR)
    except OSError:
        pass

    log(f"DONE: train {len(train_coco['images'])} imgs / "
        f"{len(train_coco['annotations'])} boxes; val "
        f"{len(val_coco['images'])} imgs / {len(val_coco['annotations'])} boxes; "
        f"{time.time()-t_start:.0f}s total")
    log(f"output dir: {OUT_DIR}")


if __name__ == "__main__":
    main()
