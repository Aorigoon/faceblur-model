#!/usr/bin/env python3
"""FaceBlur v4 — NEW MIAP images + person-upper-part labels (kernel B1).

Runs in a Kaggle CPU kernel. Samples 37,000 FRESH MIAP train images (not in
the v1 40k or the v3-additions 20k), downloads + resizes them (max dim 640,
JPEG q85, same as v1/v3), and derives person-upper-part labels from MIAP
exhaustive person boxes, face-anchored with OID Human-face boxes for the
same images.

Why: only 5,162/40,000 v1 images have OID Person boxes (OID annotates each
image for only some classes), so the two existing image sets yield just
22,645 usable images — far short of the ~60,000 target. Fresh MIAP images
(all guaranteed to have exhaustive person boxes) close the gap. Their
images go into a NEW dataset (faceblur-v4-person-images); the labels merge
with the existing set on the VM.

Upper-part rule v1.1 (same as v4_labels_prep.py, incl. the eye-check
top-anchor fix):
  x = person box width, no expansion
  y_min = person.ymin, extended up to (min face ymin - 0.25*face h) if a
    face inside the person box starts higher (person boxes sometimes start
    below the top of the head)
  y_max = person.ymin + frac*height (frac 0.35, or 0.50 if truncated),
    extended down to (max face ymax + 0.5*face h) if a face inside ends lower
  y_max capped at person.ymax; drop boxes <8px at 384 input; drop depictions.
NO teacher labels, NO WIDER, NO vlog clips. MIAP GenderPresentation /
AgePresentation columns are NEVER read.

Output (in /kaggle/working/faceblur-v4-new-miap):
  images/<id>.jpg       resized JPEGs (zipped by the B2 kernel)
  new_labels.json       COCO, single category "person-upper"
  image_list.txt        sampled OID image IDs
  stats.json            measured counts
"""
import csv
import io
import json
import os
import random
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from PIL import Image

# ---------------- config (override via env) ----------------
TARGET_IMAGES = int(os.environ.get("V4_NEW_TARGET_IMAGES", "37000"))
CANDIDATE_BUFFER = int(os.environ.get("V4_NEW_CANDIDATE_BUFFER", "500"))
MAX_DIM = int(os.environ.get("OID_MAX_DIM", "640"))
JPEG_QUALITY = int(os.environ.get("OID_JPEG_QUALITY", "85"))
WORKERS = int(os.environ.get("OID_WORKERS", "20"))
SEED = int(os.environ.get("V4_SEED", "44"))
SPLIT = "train"
TRAIN_INPUT = 384
MIN_DIM_384 = 8.0
FRAC_BASE = 0.35
FRAC_TRUNC = 0.50
FACE_MARGIN = 0.5
FACE_TOP_MARGIN = 0.25
PERSON_MID = "/m/01g317"
FACE_MID = "/m/0dzct"

GCS_BASE = "https://storage.googleapis.com/openimages"
CLASS_DESC_URL = f"{GCS_BASE}/2018_04/class-descriptions-boxable.csv"
TRAIN_BBOX_URL = f"{GCS_BASE}/v6/oidv6-train-annotations-bbox.csv"
MIAP_BOXES_URL = (f"{GCS_BASE}/open_images_extended_miap/"
                  "open_images_extended_miap_boxes_train.csv")
MIAP_TRAIN_LIST_URL = (f"{GCS_BASE}/open_images_extended_miap/"
                       "open_images_extended_miap_images_train.lst")
S3_BASE = "https://open-images-dataset.s3.amazonaws.com"

if os.path.isdir("/kaggle/working"):
    BASE_DIR = "/kaggle/working"
else:
    BASE_DIR = os.getcwd()
OUT_DIR = os.path.join(BASE_DIR, "faceblur-v4-new-miap")
IMG_DIR = os.path.join(OUT_DIR, "images")
TMP_DIR = os.path.join(BASE_DIR, ".v4new_tmp")
os.makedirs(IMG_DIR, exist_ok=True)
os.makedirs(TMP_DIR, exist_ok=True)

_thread_local = threading.local()


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def get_session():
    sess = getattr(_thread_local, "session", None)
    if sess is None:
        sess = requests.Session()
        adapter = requests.adapters.HTTPAdapter(
            pool_connections=WORKERS, pool_maxsize=WORKERS, max_retries=1)
        sess.mount("https://", adapter)
        _thread_local.session = sess
    return sess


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


def verify_mids():
    path = os.path.join(TMP_DIR, "class-descriptions-boxable.csv")
    if not download_file(CLASS_DESC_URL, path, "class-descriptions"):
        raise SystemExit("could not download class descriptions")
    found = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) >= 2 and row[1].strip() in ("Person", "Human face"):
                found[row[1].strip()] = row[0]
    log(f"class MIDs: {found}")
    assert found.get("Person") == PERSON_MID, "Person MID mismatch"
    assert found.get("Human face") == FACE_MID, "Human-face MID mismatch"


def load_miap_train_ids():
    path = os.path.join(TMP_DIR, "miap_images_train.lst")
    if not download_file(MIAP_TRAIN_LIST_URL, path, "miap-train-list"):
        raise SystemExit("could not download MIAP train image list")
    ids = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line.startswith("train/"):
                ids.add(line[6:])
    log(f"MIAP train image IDs: {len(ids)}")
    return ids


def load_exclusion_ids():
    """image_list.txt from the two attached datasets (v1 + v3 additions)."""
    excluded = set()
    found = 0
    if os.path.isdir("/kaggle/input"):
        for root, _dirs, files in os.walk("/kaggle/input"):
            if "image_list.txt" in files:
                path = os.path.join(root, "image_list.txt")
                n = 0
                with open(path, encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            excluded.add(line)
                            n += 1
                log(f"exclusion list {path}: {n} IDs")
                found += 1
    if found < 2:
        raise SystemExit(f"expected 2 image_list.txt files, found {found} — "
                         "cannot dedup, refusing to run")
    log(f"total excluded IDs: {len(excluded)}")
    return excluded


def collect_miap_person_boxes(target_ids):
    path = os.path.join(TMP_DIR, "miap_boxes_train.csv")
    if not download_file(MIAP_BOXES_URL, path, "miap-boxes-train"):
        raise SystemExit("could not download MIAP train boxes")
    boxes = {}
    n_rows = 0
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            n_rows += 1
            iid = row["ImageID"]
            if iid not in target_ids or row["LabelName"] != PERSON_MID:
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
    log(f"MIAP scan: {n_rows/1e6:.2f}M rows, {len(boxes)} target images, "
        f"{sum(len(v) for v in boxes.values())} person boxes")
    return boxes


def collect_oid_face_boxes(target_ids):
    path = os.path.join(TMP_DIR, "oidv6-train-annotations-bbox.csv")
    if not download_file(TRAIN_BBOX_URL, path, "train-annotations-bbox"):
        raise SystemExit("could not download train bbox annotations")
    boxes = {}
    n_rows = 0
    t0 = time.time()
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            n_rows += 1
            if row["LabelName"] != FACE_MID:
                continue
            iid = row["ImageID"]
            if iid not in target_ids:
                continue
            try:
                xmin = float(row["XMin"]); xmax = float(row["XMax"])
                ymin = float(row["YMin"]); ymax = float(row["YMax"])
            except (ValueError, KeyError):
                continue
            if not (0.0 <= xmin < xmax <= 1.0 and 0.0 <= ymin < ymax <= 1.0):
                continue
            boxes.setdefault(iid, []).append((xmin, ymin, xmax, ymax))
            if n_rows % 10_000_000 == 0:
                log(f"  scanned {n_rows/1e6:.0f}M rows ({time.time()-t0:.0f}s)")
    log(f"OID face scan: {n_rows/1e6:.1f}M rows, {len(boxes)} target images "
        f"with face boxes, {sum(len(v) for v in boxes.values())} face boxes "
        f"({time.time()-t0:.0f}s)")
    return boxes


def fetch_and_save(image_id):
    url = f"{S3_BASE}/{SPLIT}/{image_id}.jpg"
    dest = os.path.join(IMG_DIR, f"{image_id}.jpg")
    sess = get_session()
    for attempt in range(2):
        try:
            r = sess.get(url, timeout=(10, 30))
            if r.status_code != 200:
                return image_id, None, None
            img = Image.open(io.BytesIO(r.content))
            img.load()
            img = img.convert("RGB")
            w, h = img.size
            scale = min(1.0, MAX_DIM / max(w, h))
            if scale < 1.0:
                img = img.resize((max(1, int(w * scale)),
                                  max(1, int(h * scale))), Image.LANCZOS)
            img.save(dest, "JPEG", quality=JPEG_QUALITY)
            return image_id, img.size[0], img.size[1]
        except Exception:
            if attempt == 0:
                time.sleep(1)
                continue
            return image_id, None, None
    return image_id, None, None


def upper_part_box(pbox, w, h, faces):
    """Upper-part rule v1.1 (identical to v4_labels_prep.py)."""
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
            face_ymax = max(fb[3] for fb in inside)
            face_h = max(fb[3] - fb[1] for fb in inside)
            anchored = face_ymax + FACE_MARGIN * face_h
            if anchored > y_max:
                y_max = anchored
                face_anchored = True
            top_face = min(inside, key=lambda fb: fb[1])
            top_anchored = top_face[1] - FACE_TOP_MARGIN * (top_face[3] - top_face[1])
            if top_anchored < y_min:
                y_min = max(0.0, top_anchored)
                face_anchored = True
    y_max = min(y_max, py1)
    bw = px1 - px0
    bh = y_max - y_min
    if bw <= 0 or bh <= 0:
        return None, "non_positive"
    scale = TRAIN_INPUT / max(w, h)
    if bw * scale < MIN_DIM_384 or bh * scale < MIN_DIM_384:
        return None, "degenerate"
    meta = {"frac": frac, "face_anchored": face_anchored,
            "person_bbox_px": [round(px0, 1), round(py0, 1),
                               round(px1 - px0, 1), round(ph, 1)]}
    return (px0, y_min, bw, bh), meta


def main():
    t_start = time.time()
    verify_mids()
    miap_ids = load_miap_train_ids()
    excluded = load_exclusion_ids()
    fresh = sorted(miap_ids - excluded)
    log(f"fresh MIAP images (not in v1/additions): {len(fresh)}")
    rng = random.Random(SEED)
    rng.shuffle(fresh)
    selected = fresh[:TARGET_IMAGES + CANDIDATE_BUFFER]
    log(f"candidates: {len(selected)} (target {TARGET_IMAGES} successes)")

    person_boxes = collect_miap_person_boxes(set(selected))
    face_boxes_norm = collect_oid_face_boxes(set(selected))

    done = {}
    attempted = 0
    failed = 0
    batch = 2000
    idx = 0
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        while idx < len(selected) and len(done) < TARGET_IMAGES:
            chunk = selected[idx:idx + batch]
            idx += len(chunk)
            futs = {ex.submit(fetch_and_save, iid): iid for iid in chunk}
            for fut in as_completed(futs):
                attempted += 1
                iid, w, h = fut.result()
                if w is None:
                    failed += 1
                else:
                    done[iid] = (w, h)
                if attempted % 2000 == 0:
                    log(f"  downloads: attempted={attempted} ok={len(done)} "
                        f"failed={failed} ({time.time()-t_start:.0f}s)")
            log(f"  batch done: ok={len(done)} failed={failed} "
                f"({time.time()-t_start:.0f}s)")
    log(f"download phase done: ok={len(done)} failed={failed} "
        f"attempted={attempted} ({time.time()-t_start:.0f}s)")

    # ---- build COCO ----
    counters = {
        "person_boxes_total": 0, "dropped_depiction": 0,
        "dropped_non_positive": 0, "dropped_degenerate": 0,
        "dropped_duplicate": 0, "kept_group": 0, "kept_occluded": 0,
        "kept_truncated": 0, "kept_inside": 0, "face_anchored": 0,
        "images_no_person_box": 0, "images_no_valid_box": 0,
    }
    coco_images = []
    coco_anns = []
    ann_id = 0
    for img_idx, (iid, (w, h)) in enumerate(sorted(done.items())):
        plist = person_boxes.get(iid)
        if not plist:
            counters["images_no_person_box"] += 1
            try:
                os.remove(os.path.join(IMG_DIR, f"{iid}.jpg"))
            except OSError:
                pass
            continue
        faces = [(fx0 * w, fy0 * h, fx1 * w, fy1 * h)
                 for (fx0, fy0, fx1, fy1) in face_boxes_norm.get(iid, [])]
        seen = set()
        uppers = []
        for p in plist:
            counters["person_boxes_total"] += 1
            if p["is_depiction"]:
                counters["dropped_depiction"] += 1
                continue
            box, meta = upper_part_box(p, w, h, faces)
            if box is None:
                if meta == "degenerate":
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
            try:
                os.remove(os.path.join(IMG_DIR, f"{iid}.jpg"))
            except OSError:
                pass
            continue
        coco_images.append({"id": img_idx, "file_name": f"{iid}.jpg",
                            "width": w, "height": h,
                            "oid_image_id": iid, "source": "miap_new"})
        for (box, meta, p) in uppers:
            x, y, bw, bh = box
            coco_anns.append({
                "id": ann_id, "image_id": img_idx, "category_id": 1,
                "bbox": [round(x, 1), round(y, 1), round(bw, 1), round(bh, 1)],
                "area": round(bw * bh, 1), "iscrowd": 0,
                "is_group": p["is_group"],
                "is_depiction": p["is_depiction"],
                "is_occluded": p["is_occluded"],
                "is_truncated": p["is_truncated"],
                "frac": meta["frac"],
                "face_anchored": meta["face_anchored"],
                "person_bbox": meta["person_bbox_px"],
                "label_source": "miap",
            })
            ann_id += 1

    coco = {
        "info": {"description": "FaceBlur v4: NEW MIAP images with "
                 "person-upper-part boxes (head+shoulders) from MIAP "
                 "person boxes, face-anchored with OID Human-face boxes",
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
    with open(os.path.join(OUT_DIR, "new_labels.json"), "w") as f:
        json.dump(coco, f)
    with open(os.path.join(OUT_DIR, "image_list.txt"), "w") as f:
        f.write("\n".join(sorted(im["oid_image_id"] for im in coco_images)) + "\n")

    total_bytes = sum(os.path.getsize(os.path.join(IMG_DIR, fn))
                      for fn in os.listdir(IMG_DIR))
    stats = {
        "images": len(coco_images),
        "boxes": len(coco_anns),
        "download_attempted": attempted,
        "download_failed": failed,
        "images_bytes": total_bytes,
        "max_dim": MAX_DIM, "jpeg_quality": JPEG_QUALITY,
        "target_images": TARGET_IMAGES, "seed": SEED,
        "miap_pool_fresh": len(fresh),
        "counters": counters,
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

    log(f"DONE: {len(coco_images)} images, {len(coco_anns)} boxes, "
        f"{total_bytes/1e9:.2f} GB, {time.time()-t_start:.0f}s total")
    log(f"output dir: {OUT_DIR}")


if __name__ == "__main__":
    main()
