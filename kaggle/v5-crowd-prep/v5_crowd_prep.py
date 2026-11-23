#!/usr/bin/env python3
"""FaceBlur v5 — CROWD-DENSE images + person-upper-part labels (kernel C1).

Runs in a Kaggle CPU kernel. Downloads + labels the exact candidate list
from the attached dataset faceblur-v5-crowd-candidates (candidates.json):
crowd-dense MIAP + OID train images selected LOCALLY (data/v5_select.py)
with 0 overlap vs v4 train/val and the v1 40k set.

Why: v4 (person-upper-part, best val mAP 0.5306) is still NOT shippable —
TRUE flicker 0.0309 at the best tracker config, faces flash unblurred in
all 4 vlog clips. The tracker is squeezed dry; the remaining problem is
DETECTION DROPOUTS >2s in dense crowds. V5 resumes from v4 best.pt and
mixes this crowd-dense data with the v4 train set.

Pools (candidates.json "pool" field):
  - miap_fresh: remaining fresh MIAP train images, >=5 MIAP person boxes
    (MIAP boxes are exhaustive; people-dense by construction).
  - oid_fresh: OID V7 train images NOT in MIAP train / v1 / v3 / v4,
    with >=N OID Person boxes (N chosen locally to hit the size target).
Person boxes: MIAP boxes for miap_fresh, OID V7 Person (/m/01g317) for
oid_fresh. Face anchors: OID Human-face boxes (/m/0dzct) for all
candidates (real OID labels, anchors only — NO teacher labels).

Upper-part rule v1.1 (VERBATIM from v4_new_miap_prep.py, incl. the
eye-check top-anchor fix):
  x = person box width, no expansion
  y_min = person.ymin, extended up to (min face ymin - 0.25*face h) if a
    face inside the person box starts higher
  y_max = person.ymin + frac*height (frac 0.35, or 0.50 if truncated),
    extended down to (max face ymax + 0.5*face h) if a face inside ends
    lower
  y_max capped at person.ymax; drop boxes <8px at 384 input; drop
  depictions; drop exact-duplicate upper boxes; drop images with 0 valid
  boxes. KEEP group/occluded/truncated/inside.
NO WIDER, NO vlog clips, NO street videos. MIAP GenderPresentation /
AgePresentation columns are NEVER read.

Images: same as v1/v3/v4 — max dim 640, JPEG q85, from the S3 mirror.

Output (in /kaggle/working/faceblur-v5-crowd):
  images/<id>.jpg       resized JPEGs (zipped by the C2 kernel)
  new_labels.json       COCO, single category "person-upper",
                        source="crowd" for every image, label_source
                        "miap" or "oid" per annotation
  image_list.txt        kept OID image IDs
  stats.json            measured counts
"""
import csv
import io
import json
import os
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from PIL import Image

# ---------------- config (override via env) ----------------
MAX_DIM = int(os.environ.get("OID_MAX_DIM", "640"))
JPEG_QUALITY = int(os.environ.get("OID_JPEG_QUALITY", "85"))
WORKERS = int(os.environ.get("OID_WORKERS", "20"))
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
S3_BASE = "https://open-images-dataset.s3.amazonaws.com"

if os.path.isdir("/kaggle/working"):
    BASE_DIR = "/kaggle/working"
else:
    BASE_DIR = os.getcwd()
OUT_DIR = os.path.join(BASE_DIR, "faceblur-v5-crowd")
IMG_DIR = os.path.join(OUT_DIR, "images")
TMP_DIR = os.path.join(BASE_DIR, ".v5_tmp")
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


def load_candidates():
    """candidates.json from the attached candidates dataset."""
    path = None
    if os.path.isdir("/kaggle/input"):
        for root, _dirs, files in os.walk("/kaggle/input"):
            if "candidates.json" in files:
                path = os.path.join(root, "candidates.json")
                break
    if path is None and os.path.exists("candidates.json"):
        path = "candidates.json"
    if path is None:
        raise SystemExit("candidates.json not found under /kaggle/input")
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    cands = data["candidates"]
    assert len(cands) == len({c["id"] for c in cands}), "dup candidate IDs"
    pools = {}
    for c in cands:
        pools[c["pool"]] = pools.get(c["pool"], 0) + 1
    log(f"candidates: {len(cands)} from {path} (pools {pools}); "
        f"selection: {data.get('selection', {})}")
    return cands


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


def collect_oid_boxes(target_ids):
    """One scan of the OID train bbox CSV: Person + Human-face rows for
    the target IDs. Person rows only kept for oid_fresh IDs (miap_fresh
    IDs use MIAP boxes); face rows kept for ALL candidates (anchors)."""
    path = os.path.join(TMP_DIR, "oidv6-train-annotations-bbox.csv")
    if not download_file(TRAIN_BBOX_URL, path, "train-annotations-bbox"):
        raise SystemExit("could not download train bbox annotations")
    person = {}
    faces = {}
    n_rows = 0
    t0 = time.time()
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            n_rows += 1
            label = row["LabelName"]
            if label != PERSON_MID and label != FACE_MID:
                continue
            iid = row["ImageID"]
            entry = target_ids.get(iid)
            if entry is None:
                continue
            try:
                xmin = float(row["XMin"]); xmax = float(row["XMax"])
                ymin = float(row["YMin"]); ymax = float(row["YMax"])
            except (ValueError, KeyError):
                continue
            if not (0.0 <= xmin < xmax <= 1.0 and 0.0 <= ymin < ymax <= 1.0):
                continue
            if label == PERSON_MID:
                if entry != "oid_fresh":
                    continue
                person.setdefault(iid, []).append({
                    "xmin": xmin, "xmax": xmax, "ymin": ymin, "ymax": ymax,
                    "is_occluded": int(row.get("IsOccluded") or 0),
                    "is_truncated": int(row.get("IsTruncated") or 0),
                    "is_group": int(row.get("IsGroupOf") or 0),
                    "is_depiction": int(row.get("IsDepiction") or 0),
                    "is_inside": int(row.get("IsInside") or 0),
                })
            else:
                faces.setdefault(iid, []).append((xmin, ymin, xmax, ymax))
            if n_rows % 10_000_000 == 0:
                log(f"  scanned {n_rows/1e6:.0f}M rows ({time.time()-t0:.0f}s)")
    log(f"OID scan: {n_rows/1e6:.1f}M rows, {len(person)} oid_fresh "
        f"images with Person boxes "
        f"({sum(len(v) for v in person.values())} boxes), "
        f"{len(faces)} candidate images with face boxes "
        f"({sum(len(v) for v in faces.values())} faces) "
        f"({time.time()-t0:.0f}s)")
    return person, faces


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
    """Upper-part rule v1.1 (VERBATIM from v4_new_miap_prep.py)."""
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
    cands = load_candidates()
    pool_of = {c["id"]: c["pool"] for c in cands}
    miap_ids = {c["id"] for c in cands if c["pool"] == "miap_fresh"}
    oid_ids = {c["id"] for c in cands if c["pool"] == "oid_fresh"}
    assert miap_ids.isdisjoint(oid_ids), "pool overlap!"
    assert len(miap_ids) + len(oid_ids) == len(cands), "unknown pool value"

    miap_person = collect_miap_person_boxes(miap_ids) if miap_ids else {}
    oid_person, face_boxes_norm = collect_oid_boxes(pool_of)

    # ---- downloads: attempt EVERY candidate ----
    done = {}
    attempted = 0
    failed = 0
    batch = 2000
    idx = 0
    selected = sorted(pool_of)
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        while idx < len(selected):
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

    # ---- build COCO (same counters/filters as v4) ----
    counters = {
        "person_boxes_total": 0, "dropped_depiction": 0,
        "dropped_non_positive": 0, "dropped_degenerate": 0,
        "dropped_duplicate": 0, "kept_group": 0, "kept_occluded": 0,
        "kept_truncated": 0, "kept_inside": 0, "face_anchored": 0,
        "images_no_person_box": 0, "images_no_valid_box": 0,
    }
    per_pool = {"miap_fresh": {"images": 0, "boxes": 0},
                "oid_fresh": {"images": 0, "boxes": 0}}
    coco_images = []
    coco_anns = []
    ann_id = 0
    img_idx = 0
    for iid in sorted(done):
        w, h = done[iid]
        pool = pool_of[iid]
        plist = (miap_person if pool == "miap_fresh"
                 else oid_person).get(iid)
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
                            "oid_image_id": iid, "source": "crowd"})
        img_idx += 1
        per_pool[pool]["images"] += 1
        per_pool[pool]["boxes"] += len(uppers)
        label_source = "miap" if pool == "miap_fresh" else "oid"
        for (box, meta, p) in uppers:
            x, y, bw, bh = box
            coco_anns.append({
                "id": ann_id, "image_id": img_idx - 1, "category_id": 1,
                "bbox": [round(x, 1), round(y, 1), round(bw, 1), round(bh, 1)],
                "area": round(bw * bh, 1), "iscrowd": 0,
                "is_group": p["is_group"],
                "is_depiction": p["is_depiction"],
                "is_occluded": p["is_occluded"],
                "is_truncated": p["is_truncated"],
                "frac": meta["frac"],
                "face_anchored": meta["face_anchored"],
                "person_bbox": meta["person_bbox_px"],
                "label_source": label_source,
            })
            ann_id += 1

    # sanity: every kept image file exists; boxes in bounds
    for im in coco_images:
        assert os.path.exists(os.path.join(IMG_DIR, im["file_name"])), \
            f"missing image file {im['file_name']}"
    dims = {im["id"]: (im["width"], im["height"]) for im in coco_images}
    for ann in coco_anns:
        w, h = dims[ann["image_id"]]
        x, y, bw, bh = ann["bbox"]
        assert 0 <= x and 0 <= y and x + bw <= w + 0.6 \
            and y + bh <= h + 0.6, f"out-of-bounds {ann['bbox']} in {w}x{h}"

    coco = {
        "info": {"description": "FaceBlur v5: CROWD-DENSE images with "
                 "person-upper-part boxes (head+shoulders) from MIAP "
                 "person boxes (miap_fresh) and OID V7 Person boxes "
                 "(oid_fresh), face-anchored with OID Human-face boxes; "
                 "rule v1.1 identical to v4",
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
        "candidates": len(cands),
        "candidates_by_pool": {k: len([c for c in cands if c["pool"] == k])
                               for k in ("miap_fresh", "oid_fresh")},
        "images": len(coco_images),
        "boxes": len(coco_anns),
        "images_by_pool": per_pool,
        "download_attempted": attempted,
        "download_failed": failed,
        "images_bytes": total_bytes,
        "max_dim": MAX_DIM, "jpeg_quality": JPEG_QUALITY,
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
