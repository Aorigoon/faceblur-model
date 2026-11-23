#!/usr/bin/env python3
"""FaceBlur v3 — teacher-labeled OID pool (Kaggle CPU kernel).

Downloads ~40,000 NEW Open Images V7 train images BEYOND the v1 40k
(deduped against v1's image_list.txt from the attached dataset
zainislamicstudio/faceblur-oid-face-train), then labels them with the
TEACHER: MediaPipe BlazeFace FULL-RANGE (Apache-2.0), via the MediaPipe
Tasks API FaceDetector. The teacher never ships in the app; it only
labels training data for the from-scratch FaceBlurNet student.

Pool: OID train images that HAVE Human-face boxes (/m/0dzct) — the same
face-image pool v1 drew from, beyond the first 40k. The OID boxes are
NOT used as labels (they are loose — that froze v1/v2 centerness); only
the teacher's tight boxes are written. Images where the teacher finds
0 faces are DROPPED (a teacher miss kept as a negative would teach the
student that a real face is not a face).

Threshold: min_detection_confidence 0.3. Evidence (local smoke test,
2026-11-22): at 0.5 the teacher missed a clearly visible profile face
(scored 0.449); at 0.3 it is caught with a tight box and no extra FPs;
0.2 adds nothing. Every box records its teacher_score, so the threshold
choice is auditable and training can re-filter by score later.

Output (in /kaggle/working/faceblur-v3-teacher-oid):
  images/<oid_image_id>.jpg   resized JPEGs (max dim 640, q85)
  annotations.json            COCO, single category "face", + teacher_score
                              per annotation, source="oid" per image
  stats.json                  measured counts (incl. zero-detection drops,
                              score histogram, boxes/image)
  image_list.txt              OID image IDs included
  README.md

License: OID V7 images CC BY 2.0 listed, annotations CC BY 4.0.
Teacher: MediaPipe BlazeFace, Apache-2.0.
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

# ---------------- config (override via env) ----------------
TARGET_IMAGES = int(os.environ.get("TEACHER_TARGET_IMAGES", "40000"))
CANDIDATE_IMAGES = int(os.environ.get("TEACHER_CANDIDATE_IMAGES", "60000"))
MAX_DIM = int(os.environ.get("OID_MAX_DIM", "640"))
JPEG_QUALITY = int(os.environ.get("OID_JPEG_QUALITY", "85"))
WORKERS = int(os.environ.get("OID_WORKERS", "20"))
SEED = int(os.environ.get("TEACHER_SEED", "777"))
TEACHER_CONF = float(os.environ.get("TEACHER_CONF", "0.3"))
SPLIT = "train"
FACE_CLASS_NAME = "Human face"

GCS_BASE = "https://storage.googleapis.com/openimages"
CLASS_DESC_URL = f"{GCS_BASE}/2018_04/class-descriptions-boxable.csv"
TRAIN_BBOX_URL = f"{GCS_BASE}/v6/oidv6-train-annotations-bbox.csv"
S3_BASE = "https://open-images-dataset.s3.amazonaws.com"
TEACHER_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/"
                     "face_detector/blaze_face_full_range/float16/1/"
                     "blaze_face_full_range.tflite")

if os.path.isdir("/kaggle/working"):
    BASE_DIR = "/kaggle/working"
else:
    BASE_DIR = os.getcwd()
OUT_DIR = os.path.join(BASE_DIR, "faceblur-v3-teacher-oid")
IMG_DIR = os.path.join(OUT_DIR, "images")
TMP_DIR = os.path.join(BASE_DIR, ".teacher_oid_tmp")
os.makedirs(IMG_DIR, exist_ok=True)
os.makedirs(TMP_DIR, exist_ok=True)

V1_LIST_CANDIDATES = [
    "/kaggle/input/faceblur-oid-face-train/image_list.txt",
    os.path.expanduser("~/workspace/faceblur-model/data/oid-face-train/"
                       "image_list.txt"),
    os.path.join(os.path.dirname(os.path.abspath(__file__)),
                 "image_list.txt"),
]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def ensure_system_libs():
    """MediaPipe Tasks needs libEGL/libGLESv2 at load time. Best effort:
    try apt (kernels run as root); if it fails, continue — the libs may
    already be present."""
    try:
        r = subprocess.run(["ldconfig", "-p"], capture_output=True, text=True)
        if "libEGL.so.1" in r.stdout and "libGLESv2.so.2" in r.stdout:
            log("system libs: libEGL + libGLESv2 present")
            return
        log("system libs: installing libegl1 libgles2 via apt ...")
        subprocess.run(["apt-get", "update", "-qq"],
                       capture_output=True, timeout=300)
        r = subprocess.run(["apt-get", "install", "-y", "-qq",
                            "libegl1", "libgles2"],
                           capture_output=True, text=True, timeout=600)
        log(f"system libs: apt rc={r.returncode}")
    except Exception as e:
        log(f"system libs: apt attempt failed ({e}); continuing anyway")


def ensure_mediapipe():
    try:
        import mediapipe  # noqa: F401
        log(f"mediapipe already installed: {mediapipe.__version__}")
        return mediapipe.__version__
    except ImportError:
        pass
    log("installing mediapipe via pip ...")
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                        "mediapipe"], capture_output=True, text=True,
                       timeout=1200)
    if r.returncode != 0:
        raise SystemExit(f"pip install mediapipe failed: {r.stderr[-500:]}")
    import mediapipe
    log(f"mediapipe installed: {mediapipe.__version__}")
    return mediapipe.__version__


def download_file(url, dest, label):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        log(f"{label}: already present ({os.path.getsize(dest)/1e6:.0f} MB), skipping")
        return True
    log(f"{label}: downloading {url}")
    t0 = time.time()
    r = subprocess.run(["curl", "-L", "--fail", "--retry", "3",
                        "--retry-delay", "5", "-C", "-", "-o", dest, url],
                       capture_output=True, text=True)
    if r.returncode != 0:
        log(f"{label}: FAILED rc={r.returncode}: {r.stderr[-500:]}")
        return False
    log(f"{label}: done {os.path.getsize(dest)/1e6:.0f} MB in "
        f"{time.time()-t0:.0f}s")
    return True


def load_v1_ids():
    # debug: show what is actually mounted (v1 run found nothing)
    if os.path.isdir("/kaggle/input"):
        log(f"/kaggle/input entries: {os.listdir('/kaggle/input')}")
        for root, dirs, files in os.walk("/kaggle/input"):
            level = root.count(os.sep)
            if level > 5:
                dirs[:] = []
                continue
            log(f"  mount walk: {root} dirs={dirs[:5]} files={files[:8]}")
    candidates = list(V1_LIST_CANDIDATES)
    # also search under /kaggle/input in case of nested mount
    if os.path.isdir("/kaggle/input"):
        for root, _dirs, files in os.walk("/kaggle/input"):
            if "image_list.txt" in files:
                candidates.append(os.path.join(root, "image_list.txt"))
    for path in candidates:
        if os.path.exists(path):
            with open(path) as f:
                ids = {line.strip() for line in f if line.strip()}
            log(f"v1 image_list loaded from {path}: {len(ids)} ids")
            return ids
    raise SystemExit("v1 image_list.txt not found in any known location — "
                     "refusing to run without dedup")


def find_face_label_id():
    path = os.path.join(TMP_DIR, "class-descriptions-boxable.csv")
    if not download_file(CLASS_DESC_URL, path, "class-descriptions"):
        raise SystemExit("could not download class descriptions")
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) >= 2 and row[1].strip() == FACE_CLASS_NAME:
                log(f"face class: {row[0]} = {row[1]}")
                return row[0]
    raise SystemExit(f"class '{FACE_CLASS_NAME}' not found")


def collect_face_image_ids(face_mid):
    """Stream the train bbox CSV, keep only the SET of image IDs with a
    Human-face box. (Box coords are NOT needed — the teacher labels.)"""
    path = os.path.join(TMP_DIR, "oidv6-train-annotations-bbox.csv")
    if not download_file(TRAIN_BBOX_URL, path, "train-annotations-bbox"):
        raise SystemExit("could not download train bbox annotations")
    ids = set()
    n_rows = 0
    t0 = time.time()
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            n_rows += 1
            if row["LabelName"] == face_mid:
                ids.add(row["ImageID"])
            if n_rows % 10_000_000 == 0:
                log(f"  scanned {n_rows/1e6:.0f}M rows, {len(ids)} face "
                    f"images so far ({time.time()-t0:.0f}s)")
    log(f"bbox scan done: {n_rows/1e6:.1f}M rows, {len(ids)} images with "
        f"face boxes ({time.time()-t0:.0f}s)")
    return ids


_thread_local = threading.local()


def get_session():
    sess = getattr(_thread_local, "session", None)
    if sess is None:
        import requests
        sess = requests.Session()
        adapter = requests.adapters.HTTPAdapter(
            pool_connections=WORKERS, pool_maxsize=WORKERS, max_retries=1)
        sess.mount("https://", adapter)
        _thread_local.session = sess
    return sess


def fetch_and_save(image_id):
    from PIL import Image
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
    ensure_system_libs()
    mp_version = ensure_mediapipe()

    model_path = os.path.join(TMP_DIR, "blaze_face_full_range.tflite")
    if not download_file(TEACHER_MODEL_URL, model_path, "teacher model"):
        raise SystemExit("could not download BlazeFace full-range model")
    log(f"teacher model bytes: {os.path.getsize(model_path)}")

    v1_ids = load_v1_ids()
    face_mid = find_face_label_id()
    face_ids = collect_face_image_ids(face_mid)

    new_ids = sorted(face_ids - v1_ids)
    log(f"face images total: {len(face_ids)}; v1 used: {len(v1_ids)}; "
        f"new available: {len(new_ids)}")
    random.Random(SEED).shuffle(new_ids)
    candidates = new_ids[:CANDIDATE_IMAGES]
    log(f"candidates: {len(candidates)} (target {TARGET_IMAGES} successes, "
        f"seed {SEED})")

    # ---- download phase ----
    done = {}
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
                if attempted % 2000 == 0:
                    log(f"  downloads: attempted={attempted} ok={len(done)} "
                        f"failed={failed} ({time.time()-t_start:.0f}s)")
            log(f"  batch done: ok={len(done)} failed={failed} "
                f"({time.time()-t_start:.0f}s)")
    log(f"download phase done: ok={len(done)} failed={failed} "
        f"attempted={attempted} ({time.time()-t_start:.0f}s)")

    # ---- teacher labeling phase ----
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision
    opts = vision.FaceDetectorOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        min_detection_confidence=TEACHER_CONF)
    detector = vision.FaceDetector.create_from_options(opts)
    log(f"teacher ready: BlazeFace full-range, conf>={TEACHER_CONF}, "
        f"mediapipe {mp_version}")

    coco_images = []
    coco_anns = []
    ann_id = 0
    dropped_zero = 0
    dropped_degenerate = 0
    score_hist = {"0.30-0.50": 0, "0.50-0.70": 0, "0.70-0.90": 0,
                  "0.90-1.00": 0}
    t_lab = time.time()
    for img_idx, iid in enumerate(sorted(done.keys())):
        w, h = done[iid]
        path = os.path.join(IMG_DIR, f"{iid}.jpg")
        try:
            mp_img = mp.Image.create_from_file(path)
            res = detector.detect(mp_img)
        except Exception as e:
            log(f"  label error {iid}: {e}")
            res = None
        boxes = []
        if res is not None:
            for d in res.detections:
                bb = d.bounding_box
                x0 = max(0, bb.origin_x)
                y0 = max(0, bb.origin_y)
                x1 = min(w, bb.origin_x + bb.width)
                y1 = min(h, bb.origin_y + bb.height)
                bw, bh = x1 - x0, y1 - y0
                if bw < 1 or bh < 1:
                    dropped_degenerate += 1
                    continue
                score = round(float(d.categories[0].score), 4)
                boxes.append((x0, y0, bw, bh, score))
                if score < 0.50:
                    score_hist["0.30-0.50"] += 1
                elif score < 0.70:
                    score_hist["0.50-0.70"] += 1
                elif score < 0.90:
                    score_hist["0.70-0.90"] += 1
                else:
                    score_hist["0.90-1.00"] += 1
        if not boxes:
            dropped_zero += 1
            try:
                os.remove(path)
            except OSError:
                pass
            continue
        new_id = len(coco_images)
        coco_images.append({"id": new_id, "file_name": f"{iid}.jpg",
                            "width": w, "height": h,
                            "oid_image_id": iid, "source": "oid"})
        for x, y, bw, bh, score in boxes:
            coco_anns.append({
                "id": ann_id, "image_id": new_id, "category_id": 1,
                "bbox": [x, y, bw, bh], "area": bw * bh, "iscrowd": 0,
                "teacher_score": score,
            })
            ann_id += 1
        if (img_idx + 1) % 5000 == 0:
            rate = (img_idx + 1) / (time.time() - t_lab)
            log(f"  labeled {img_idx + 1}/{len(done)} "
                f"({rate:.1f} img/s, kept {len(coco_images)}, "
                f"boxes {len(coco_anns)}, zero-drop {dropped_zero})")
    detector.close()
    log(f"labeling done: kept {len(coco_images)} images, "
        f"{len(coco_anns)} boxes, zero-drop {dropped_zero}, "
        f"degenerate {dropped_degenerate} "
        f"({time.time()-t_lab:.0f}s)")

    # ---- write COCO + stats ----
    coco = {
        "info": {
            "description": ("Open Images V7 train images beyond the v1 40k, "
                            "labeled by MediaPipe BlazeFace full-range "
                            "(teacher-student stage 1, FaceBlur v3)"),
            "version": "1.0",
            "license": "CC BY 2.0 (images) / CC BY 4.0 (annotations)",
            "teacher": ("MediaPipe BlazeFace full-range "
                        "(blaze_face_full_range.tflite), Tasks API "
                        f"FaceDetector, min_detection_confidence="
                        f"{TEACHER_CONF}, mediapipe {mp_version}"),
            "teacher_note": ("Teacher NEVER ships in the app; labels only. "
                             "Images with 0 teacher detections dropped."),
        },
        "licenses": [{"id": 1, "name": "CC BY 2.0",
                      "url": "https://creativecommons.org/licenses/by/2.0/"}],
        "categories": [{"id": 1, "name": "face", "supercategory": "person"}],
        "images": coco_images,
        "annotations": coco_anns,
    }
    with open(os.path.join(OUT_DIR, "annotations.json"), "w") as f:
        json.dump(coco, f)
    with open(os.path.join(OUT_DIR, "image_list.txt"), "w") as f:
        f.write("\n".join(sorted(img["oid_image_id"]
                                 for img in coco_images)) + "\n")

    total_bytes = sum(os.path.getsize(os.path.join(IMG_DIR, fn))
                      for fn in os.listdir(IMG_DIR))
    stats = {
        "images": len(coco_images),
        "boxes": len(coco_anns),
        "boxes_per_image": (round(len(coco_anns) / len(coco_images), 3)
                            if coco_images else 0),
        "download_attempted": attempted,
        "download_failed": failed,
        "dropped_zero_detection": dropped_zero,
        "dropped_degenerate_box": dropped_degenerate,
        "teacher_score_hist": score_hist,
        "teacher_conf": TEACHER_CONF,
        "mediapipe_version": mp_version,
        "teacher_model_bytes": os.path.getsize(model_path),
        "images_bytes": total_bytes,
        "max_dim": MAX_DIM, "jpeg_quality": JPEG_QUALITY,
        "target_images": TARGET_IMAGES, "seed": SEED,
        "face_label_mid": face_mid,
        "v1_excluded": len(v1_ids),
        "pool_new_available": len(new_ids),
        "elapsed_seconds": round(time.time() - t_start, 1),
    }
    with open(os.path.join(OUT_DIR, "stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    with open(os.path.join(OUT_DIR, "README.md"), "w") as f:
        f.write(
            "# FaceBlur v3 — teacher-labeled OID pool (stage 1)\n\n"
            f"{len(coco_images)} Open Images V7 train images beyond the v1 "
            f"40k, labeled by MediaPipe BlazeFace full-range "
            f"(min_detection_confidence {TEACHER_CONF}). "
            f"{len(coco_anns)} boxes. COCO format, single category \"face\".\n\n"
            "Teacher NEVER ships in the app; it only labels training data.\n"
            "Images: CC BY 2.0 (OID). Teacher: Apache-2.0 (MediaPipe).\n"
            "Images with 0 teacher detections were dropped.\n")

    # temp files must not pollute the kernel output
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
