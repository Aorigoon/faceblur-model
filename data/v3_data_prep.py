#!/usr/bin/env python3
"""FaceBlur v3 data additions — MIAP-first OID face subset.

Runs in a Kaggle CPU kernel (preferred) or locally as a fallback.
Builds ~20,000 NEW training images (face boxes, real scenes) to merge with
the v1 40k (zainislamicstudio/faceblur-oid-face-train) at training time.

Method (a) FIRST: MIAP train images (70k, Open Images Extended, CC BY 4.0)
that have OID V6/V7 "Human face" boxes (/m/0dzct) for the SAME image IDs.
MIAP's own boxes are WHOLE-PERSON — they are NEVER used as face boxes;
MIAP only selects WHICH images to take, the face boxes come from OID.
Method (b) FALLBACK: if the MIAP+face overlap is below target, top up with
additional OID V7 "Human face" images beyond the v1 40k.

Dedup: every candidate is checked against the v1 image_list.txt (attached
dataset zainislamicstudio/faceblur-oid-face-train). WIDER val / vlog frames
cannot collide: they are not OID images (different sources, OID IDs are
Flickr photo IDs).

Output (in /kaggle/working/faceblur-v3-data-additions, or ./faceblur-v3-data-additions
locally):
  images/<image_id>.jpg      resized JPEGs (max dim 640, q85)
  annotations.json           COCO format, single category "face"
  stats.json                 measured counts (incl. miap vs oid_extra split)
  image_list.txt             OID image IDs included (reproducibility)

License: OID V7 images CC BY 2.0, annotations CC BY 4.0; MIAP CC BY 4.0
(commercial use OK; per-image license is the Flickr original — see
DATA-MANIFEST.md caveat). oid_image_id + source kept per image.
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
TARGET_IMAGES = int(os.environ.get("V3_TARGET_IMAGES", "20000"))
CANDIDATE_BUFFER = int(os.environ.get("V3_CANDIDATE_BUFFER", "1000"))
MAX_DIM = int(os.environ.get("OID_MAX_DIM", "640"))
JPEG_QUALITY = int(os.environ.get("OID_JPEG_QUALITY", "85"))
WORKERS = int(os.environ.get("OID_WORKERS", "20"))
SEED = int(os.environ.get("V3_SEED", "43"))
SPLIT = "train"
FACE_CLASS_NAME = "Human face"

GCS_BASE = "https://storage.googleapis.com/openimages"
CLASS_DESC_URL = f"{GCS_BASE}/2018_04/class-descriptions-boxable.csv"
TRAIN_BBOX_URL = f"{GCS_BASE}/v6/oidv6-train-annotations-bbox.csv"
MIAP_TRAIN_LIST_URL = (f"{GCS_BASE}/open_images_extended_miap/"
                       "open_images_extended_miap_images_train.lst")
S3_BASE = "https://open-images-dataset.s3.amazonaws.com"

if os.path.isdir("/kaggle/working"):
    BASE_DIR = "/kaggle/working"
else:
    BASE_DIR = os.getcwd()
OUT_DIR = os.path.join(BASE_DIR, "faceblur-v3-data-additions")
IMG_DIR = os.path.join(OUT_DIR, "images")
TMP_DIR = os.path.join(BASE_DIR, ".v3_tmp")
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
    path = os.path.join(TMP_DIR, "class-descriptions-boxable.csv")
    if not download_file(CLASS_DESC_URL, path, "class-descriptions"):
        raise SystemExit("could not download class descriptions")
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) >= 2 and row[1].strip() == FACE_CLASS_NAME:
                log(f"face class: {row[0]} = {row[1]}")
                return row[0]
    raise SystemExit(f"class '{FACE_CLASS_NAME}' not found in descriptions")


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


def load_v1_ids():
    """v1 image_list.txt from the attached dataset (or local fallback)."""
    candidates = [
        "/kaggle/input/faceblur-oid-face-train/image_list.txt",
    ]
    # also search under /kaggle/input in case of nested mount
    if os.path.isdir("/kaggle/input"):
        for root, _dirs, files in os.walk("/kaggle/input"):
            if "image_list.txt" in files:
                candidates.append(os.path.join(root, "image_list.txt"))
    local = os.path.join(os.getcwd(), "image_list_v1.txt")
    if os.path.exists(local):
        candidates.append(local)
    for path in candidates:
        if os.path.exists(path):
            ids = set()
            with open(path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        ids.add(line)
            log(f"v1 image_list.txt loaded from {path}: {len(ids)} IDs")
            return ids
    raise SystemExit("v1 image_list.txt NOT FOUND — cannot dedup, refusing to run")


def collect_face_boxes(face_mid, miap_ids, v1_ids):
    """Stream the train bbox CSV, keep Human-face rows.

    Returns (miap_boxes, extra_boxes): image_id -> box list, split by
    whether the image is in the MIAP train set. v1 images excluded.
    """
    path = os.path.join(TMP_DIR, "oidv6-train-annotations-bbox.csv")
    if not download_file(TRAIN_BBOX_URL, path, "train-annotations-bbox"):
        raise SystemExit("could not download train bbox annotations")
    miap_boxes = {}
    extra_boxes = {}
    n_rows = 0
    t0 = time.time()
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            n_rows += 1
            if row["LabelName"] != face_mid:
                continue
            iid = row["ImageID"]
            if iid in v1_ids:
                continue
            try:
                xmin = float(row["XMin"]); xmax = float(row["XMax"])
                ymin = float(row["YMin"]); ymax = float(row["YMax"])
            except (ValueError, KeyError):
                continue
            if not (0.0 <= xmin < xmax <= 1.0 and 0.0 <= ymin < ymax <= 1.0):
                continue
            box = {
                "xmin": xmin, "xmax": xmax, "ymin": ymin, "ymax": ymax,
                "is_occluded": int(row.get("IsOccluded") or 0),
                "is_truncated": int(row.get("IsTruncated") or 0),
                "is_group": int(row.get("IsGroupOf") or 0),
                "is_depiction": int(row.get("IsDepiction") or 0),
            }
            if iid in miap_ids:
                miap_boxes.setdefault(iid, []).append(box)
            else:
                extra_boxes.setdefault(iid, []).append(box)
            if n_rows % 10_000_000 == 0:
                log(f"  scanned {n_rows/1e6:.0f}M rows, miap={len(miap_boxes)} "
                    f"extra={len(extra_boxes)} ({time.time()-t0:.0f}s)")
    log(f"bbox scan done: {n_rows/1e6:.1f}M rows, "
        f"MIAP+face (new): {len(miap_boxes)} images / "
        f"{sum(len(v) for v in miap_boxes.values())} boxes; "
        f"OID-extra (new): {len(extra_boxes)} images / "
        f"{sum(len(v) for v in extra_boxes.values())} boxes "
        f"({time.time()-t0:.0f}s)")
    return miap_boxes, extra_boxes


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
    miap_ids = load_miap_train_ids()
    v1_ids = load_v1_ids()
    log(f"MIAP train ∩ v1 (excluded from candidates): {len(miap_ids & v1_ids)}")
    miap_boxes, extra_boxes = collect_face_boxes(face_mid, miap_ids, v1_ids)

    # ---- select candidates: MIAP first, OID-extra top-up ----
    rng = random.Random(SEED)
    miap_ids_sorted = sorted(miap_boxes.keys())
    extra_ids_sorted = sorted(extra_boxes.keys())
    rng.shuffle(miap_ids_sorted)
    rng.shuffle(extra_ids_sorted)
    n_miap_take = min(len(miap_ids_sorted), TARGET_IMAGES + CANDIDATE_BUFFER)
    selected = miap_ids_sorted[:n_miap_take]
    sources = {iid: "miap" for iid in selected}
    if len(selected) < TARGET_IMAGES + CANDIDATE_BUFFER:
        need = TARGET_IMAGES + CANDIDATE_BUFFER - len(selected)
        topup = extra_ids_sorted[:need]
        selected.extend(topup)
        sources.update({iid: "oid_extra" for iid in topup})
        log(f"MIAP pool below target — topped up with {len(topup)} OID-extra images")
    boxes = {}
    boxes.update(miap_boxes)
    boxes.update(extra_boxes)
    log(f"candidates: {len(selected)} "
        f"(miap={sum(1 for s in sources.values() if s == 'miap')}, "
        f"oid_extra={sum(1 for s in sources.values() if s == 'oid_extra')}), "
        f"target {TARGET_IMAGES} successes")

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
                if attempted % 1000 == 0:
                    log(f"  downloads: attempted={attempted} ok={len(done)} "
                        f"failed={failed} ({time.time()-t_start:.0f}s)")
            log(f"  batch done: ok={len(done)} failed={failed} "
                f"({time.time()-t_start:.0f}s)")
    log(f"download phase done: ok={len(done)} failed={failed} "
        f"attempted={attempted} ({time.time()-t_start:.0f}s)")
    if len(done) < TARGET_IMAGES:
        log(f"WARNING: only {len(done)} images, below target {TARGET_IMAGES}")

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
                            "oid_image_id": iid,
                            "source": sources[iid]})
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
        "info": {"description": "FaceBlur v3 data additions: MIAP-train images "
                 "with OID V7 Human-face boxes (OID-extra top-up if needed)",
                 "version": "1.0",
                 "license": "CC BY 2.0 (images) / CC BY 4.0 (annotations); "
                            "MIAP CC BY 4.0"},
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
    n_miap_final = sum(1 for im in coco_images if im["source"] == "miap")
    n_extra_final = len(coco_images) - n_miap_final
    stats = {
        "images": len(coco_images),
        "images_miap": n_miap_final,
        "images_oid_extra": n_extra_final,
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
        "miap_pool_images": len(miap_boxes),
        "miap_pool_boxes": sum(len(v) for v in miap_boxes.values()),
        "oid_extra_pool_images": len(extra_boxes),
        "oid_extra_pool_boxes": sum(len(v) for v in extra_boxes.values()),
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

    log(f"DONE: {len(coco_images)} images "
        f"(miap={n_miap_final}, oid_extra={n_extra_final}), "
        f"{len(coco_anns)} boxes, {total_bytes/1e9:.2f} GB, "
        f"{time.time()-t_start:.0f}s total")
    log(f"output dir: {OUT_DIR}")


if __name__ == "__main__":
    main()
