#!/usr/bin/env python3
"""Open Images V7 'Human face' train-subset prep.

Runs in a Kaggle CPU kernel (preferred) or locally as a fallback.
Downloads the train bbox annotations (V7 reuses the V6 train bbox file,
oidv6-train-annotations-bbox.csv) from Google Cloud Storage, filters for
the Human face class (/m/0dzct), downloads images from the official CVDF S3
mirror (bucket: open-images-dataset, public, unsigned), resizes to max 640px,
and writes a COCO-format detection dataset (single class: face).

Output (in /kaggle/working/faceblur-oid-face-train, or ./faceblur-oid-face-train
locally):
  images/<image_id>.jpg      resized JPEGs (max dim 640, q85)
  annotations.json           COCO format, single category "face"
  stats.json                 measured counts
  image_list.txt             OID image IDs included (reproducibility)

License: OID V7 images are CC BY 2.0, annotations CC BY 4.0 (commercial use
OK; per-image license is the Flickr original — see DATA-MANIFEST.md caveat).
"""
import csv
import io
import json
import os
import random
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from PIL import Image

# ---------------- config (override via env) ----------------
TARGET_IMAGES = int(os.environ.get("OID_TARGET_IMAGES", "40000"))
CANDIDATE_IMAGES = int(os.environ.get("OID_CANDIDATE_IMAGES", "60000"))
MAX_DIM = int(os.environ.get("OID_MAX_DIM", "640"))
JPEG_QUALITY = int(os.environ.get("OID_JPEG_QUALITY", "85"))
WORKERS = int(os.environ.get("OID_WORKERS", "20"))
SEED = int(os.environ.get("OID_SEED", "42"))
SPLIT = "train"
FACE_CLASS_NAME = "Human face"

GCS_BASE = "https://storage.googleapis.com/openimages"
# V7 reuses the V6 train bbox file (same boxes; V7 added point labels,
# narratives and new val/test). Verified 200 on 2026-11-21.
CLASS_DESC_URL = f"{GCS_BASE}/2018_04/class-descriptions-boxable.csv"
TRAIN_BBOX_URL = f"{GCS_BASE}/v6/oidv6-train-annotations-bbox.csv"
S3_BASE = "https://open-images-dataset.s3.amazonaws.com"

if os.path.isdir("/kaggle/working"):
    BASE_DIR = "/kaggle/working"
else:
    BASE_DIR = os.getcwd()
OUT_DIR = os.path.join(BASE_DIR, "faceblur-oid-face-train")
IMG_DIR = os.path.join(OUT_DIR, "images")
TMP_DIR = os.path.join(BASE_DIR, ".oid_tmp")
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
    """Download with curl (resume-capable). Returns True on success."""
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


def find_face_label_id():
    """Resolve the MID for 'Human face' from the official class list."""
    path = os.path.join(TMP_DIR, "class-descriptions-boxable.csv")
    if not download_file(CLASS_DESC_URL,
                         path, "class-descriptions"):
        raise SystemExit("could not download class descriptions")
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) >= 2 and row[1].strip() == FACE_CLASS_NAME:
                log(f"face class: {row[0]} = {row[1]}")
                return row[0]
    raise SystemExit(f"class '{FACE_CLASS_NAME}' not found in descriptions")


def collect_face_boxes(face_mid):
    """Stream the train bbox CSV, keep only Human-face rows.

    Returns dict image_id -> list of box dicts (normalized coords + flags).
    """
    path = os.path.join(TMP_DIR, "oidv6-train-annotations-bbox.csv")
    if not download_file(TRAIN_BBOX_URL,
                         path, "train-annotations-bbox"):
        raise SystemExit("could not download train bbox annotations")
    boxes = {}
    n_rows = 0
    t0 = time.time()
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            n_rows += 1
            if row["LabelName"] != face_mid:
                continue
            try:
                xmin = float(row["XMin"]); xmax = float(row["XMax"])
                ymin = float(row["YMin"]); ymax = float(row["YMax"])
            except (ValueError, KeyError):
                continue
            if not (0.0 <= xmin < xmax <= 1.0 and 0.0 <= ymin < ymax <= 1.0):
                continue
            boxes.setdefault(row["ImageID"], []).append({
                "xmin": xmin, "xmax": xmax, "ymin": ymin, "ymax": ymax,
                "is_occluded": int(row.get("IsOccluded") or 0),
                "is_truncated": int(row.get("IsTruncated") or 0),
                "is_group": int(row.get("IsGroupOf") or 0),
                "is_depiction": int(row.get("IsDepiction") or 0),
            })
            if n_rows % 10_000_000 == 0:
                log(f"  scanned {n_rows/1e6:.0f}M rows, "
                    f"{len(boxes)} face images so far ({time.time()-t0:.0f}s)")
    log(f"bbox scan done: {n_rows/1e6:.1f}M rows, {len(boxes)} images with "
        f"face boxes, {sum(len(v) for v in boxes.values())} boxes "
        f"({time.time()-t0:.0f}s)")
    return boxes


def fetch_and_save(image_id):
    """Download one image from the S3 mirror, resize, save. Returns (id, w, h)
    on success, (id, None, None) on failure."""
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
                                  max(1, int(h * scale))),
                                 Image.LANCZOS)
            img.save(dest, "JPEG", quality=JPEG_QUALITY)
            return image_id, img.size[0], img.size[1]
        except Exception:
            if attempt == 0:
                time.sleep(1)
                continue
            return image_id, None, None
    return image_id, None, None


def main():
    t_start = time.time()
    face_mid = find_face_label_id()
    boxes = collect_face_boxes(face_mid)

    image_ids = list(boxes.keys())
    random.Random(SEED).shuffle(image_ids)
    candidates = image_ids[:CANDIDATE_IMAGES]
    log(f"candidates: {len(candidates)} (target {TARGET_IMAGES} successes)")

    done = {}          # image_id -> (w, h)
    attempted = 0
    failed = 0
    batch = 2000
    idx = 0
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        while idx < len(candidates) and len(done) < TARGET_IMAGES:
            chunk = candidates[idx:idx + batch]
            idx += len(chunk)
            futs = {ex.submit(fetch_and_save, iid): iid for iid in chunk}
            for fut in as_completed(futs):
                attempted += 1
                iid, w, h = fut.result()
                if w is None:
                    failed += 1
                else:
                    done[iid] = (w, h)
                if attempted % 1000 == 0:
                    log(f"  downloads: attempted={attempted} ok={len(done)} "
                        f"failed={failed} ({time.time()-t_start:.0f}s)")
            log(f"  batch done: ok={len(done)} failed={failed} "
                f"({time.time()-t_start:.0f}s)")

    log(f"download phase done: ok={len(done)} failed={failed} "
        f"attempted={attempted} ({time.time()-t_start:.0f}s)")

    # ---- build COCO ----
    coco_images = []
    coco_anns = []
    ann_id = 0
    dropped_no_valid_box = 0
    total_boxes = 0
    for img_idx, (iid, (w, h)) in enumerate(sorted(done.items())):
        valid = []
        for b in boxes[iid]:
            x = b["xmin"] * w; y = b["ymin"] * h
            bw = (b["xmax"] - b["xmin"]) * w
            bh = (b["ymax"] - b["ymin"]) * h
            if bw < 1.0 or bh < 1.0:
                continue
            valid.append((b, x, y, bw, bh))
        if not valid:
            dropped_no_valid_box += 1
            try:
                os.remove(os.path.join(IMG_DIR, f"{iid}.jpg"))
            except OSError:
                pass
            continue
        coco_images.append({"id": img_idx, "file_name": f"{iid}.jpg",
                            "width": w, "height": h,
                            "oid_image_id": iid})
        for b, x, y, bw, bh in valid:
            coco_anns.append({
                "id": ann_id, "image_id": img_idx, "category_id": 1,
                "bbox": [round(x, 1), round(y, 1), round(bw, 1), round(bh, 1)],
                "area": round(bw * bh, 1), "iscrowd": 0,
                "is_group": b["is_group"], "is_depiction": b["is_depiction"],
                "is_occluded": b["is_occluded"],
                "is_truncated": b["is_truncated"],
            })
            ann_id += 1
        total_boxes += len(valid)

    coco = {
        "info": {"description": "Open Images V7 train subset, Human face only",
                 "version": "1.0",
                 "license": "CC BY 2.0 (images) / CC BY 4.0 (annotations)"},
        "licenses": [{"id": 1, "name": "CC BY 2.0",
                      "url": "https://creativecommons.org/licenses/by/2.0/"}],
        "categories": [{"id": 1, "name": "face", "supercategory": "person"}],
        "images": coco_images,
        "annotations": coco_anns,
    }
    with open(os.path.join(OUT_DIR, "annotations.json"), "w") as f:
        json.dump(coco, f)
    with open(os.path.join(OUT_DIR, "image_list.txt"), "w") as f:
        f.write("\n".join(sorted(done.keys())) + "\n")

    total_bytes = sum(os.path.getsize(os.path.join(IMG_DIR, fn))
                      for fn in os.listdir(IMG_DIR))
    stats = {
        "images": len(coco_images),
        "boxes": len(coco_anns),
        "download_attempted": attempted,
        "download_failed": failed,
        "dropped_no_valid_box": dropped_no_valid_box,
        "images_bytes": total_bytes,
        "total_bytes": total_bytes + os.path.getsize(
            os.path.join(OUT_DIR, "annotations.json")),
        "max_dim": MAX_DIM, "jpeg_quality": JPEG_QUALITY,
        "target_images": TARGET_IMAGES, "seed": SEED,
        "face_label_mid": face_mid,
        "elapsed_seconds": round(time.time() - t_start, 1),
    }
    with open(os.path.join(OUT_DIR, "stats.json"), "w") as f:
        json.dump(stats, f, indent=2)

    # temp CSVs must not pollute the kernel output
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
