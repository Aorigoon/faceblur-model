#!/usr/bin/env python3
"""FaceBlur v3 stage 2 + eval on Modal (profile `aorigoon` ONLY).

Stage 1 (teacher pseudo-labels) stays on Kaggle. Stage 2 (fine-tune
from the stage-1 best checkpoint on REAL labeled data: OID 40k +
MIAP additions 20k = 60,000 images, 189,395 boxes) and the full eval
run here on Modal, T4 GPU ($0.59/hr), profile `aorigoon` — the $8
face-blur account. NEVER run anything on `modal-second` (the $28
bg-removal account). ALWAYS pass `--profile aorigoon` on EVERY modal
command. HARD CAP $8 total spend on this account (billing verified
22 Nov 19:27: $21.57 of $30 credits used, ~$8.43 remaining).

Volume `faceblur-v3` (mounted at /data) holds everything:
  /data/code/            code files (uploaded from the VM with
                         `modal volume put` — see README.md)
  /data/datasets/<slug>/ raw Kaggle downloads (annotations + small
                         files kept; zip parts deleted after staging)
  /data/data/            train.json (merged 60k) + val.json (WIDER)
                         + images/ (OID flat + additions/ + WIDER
                         event subdirs, tree preserved)
  /data/wider/images/    WIDER-only image tree (LiteRT calibration)
  /data/vlog/            vlog-test dataset (clips + frames)
  /data/checkpoints/stage1/best.pt   stage-1 ckpt (coordinator
                         uploads after stage 1 completes)
  /data/stage2/          stage-2 outputs (checkpoints, demo)
  /data/eval-v3/         eval outputs (tflite, jsons, frames)
  /data/staging_report.json

Functions (run via the local entrypoint — `modal run`):
  stage_data   CPU: download 4 PRIVATE Kaggle datasets, unzip, merge
               the two train COCOs into one train.json (mirrors the
               Kaggle builder's stage-2 setup logic: id remap,
               file_name prefixing, count asserts, 200-path
               spot-checks), verify, write staging_report.json.
               Idempotent: re-running skips verified steps.
  stage2_train GPU T4: fine-tune from the stage-1 checkpoint with
               --reset-scheduler --reset-lr 3e-4 (fresh cosine over
               the NEW epochs only), center-radius 1.5, ctr-weight
               1.5, img 384, batch 32, val-subset 500. Checkpoints +
               history.json back to the Volume.
  stage2_eval  GPU T4: LiteRT INT8 export (onnx2tf is PROVEN broken
               on this graph — LiteRT path only) + full WIDER mAP
               (torch + INT8, cls-only @0.25 primary + prod @0.05
               comparison) + full-clip vlog eval (cls-only @0.25) +
               demo frames. TFLite + JSONs + frames to the Volume.

Launch (from this dir; ALWAYS --profile aorigoon):
  modal run app.py --cmd stage-data --profile aorigoon
  modal run app.py --cmd train --resume-epoch <Eb> --new-epochs 6 \
      --ckpt-path /data/checkpoints/stage1/best.pt \
      --profile aorigoon --detach
  modal run app.py --cmd eval \
      --eval-ckpt /data/stage2/checkpoints/best.pt \
      --profile aorigoon --detach

Scoring rule is cls-only (adopted in v2); centerness is PROVEN
frozen — do not touch it. train.py's loss guard aborts after 10
non-finite losses; per-epoch loss lines are streamed to the logs —
the coordinator STOPS the run if loss is NaN in the first epochs.
"""
import json
import os

import modal

APP_NAME = "faceblur-v3-stage2"
VOLUME_NAME = "faceblur-v3"
SECRET_NAME = "kaggle-credentials"
VOL = "/data"

# --- expected dataset facts (data/DATA-MANIFEST.md, byte-exact) ---
DATASETS = {
    "faceblur-oid-face-train": {
        "total_bytes": 2284495734, "n_files": 10,
        "images": 40000, "boxes": 125506,
        "ann_bytes": 28320459,
    },
    "faceblur-v3-data-additions": {
        "total_bytes": 1147872879, "n_files": 7,
        "images": 20000, "boxes": 63889,
        "ann_bytes": 14691707,
        "zip_md5": "6cc61278f1cc063d055d5d409a215b73",
        "parts": [("images.zip.part00", 600000000),
                  ("images.zip.part01", 532836293)],
    },
    "faceblur-widerface-val": {
        "total_bytes": 369908936, "n_files": 3229,
        "images": 3226, "boxes": 39112,
    },
    "faceblur-vlog-test": {
        "total_bytes": 400431836, "n_files": 1507,
        "clips": 4,
    },
}
OWNER = "zainislamicstudio"
MERGED_IMAGES = 60000
MERGED_BOXES = 189395

# Code files the GPU functions need (uploaded to /data/code/ from the
# VM with `modal volume put` — see README.md). The staging function
# does NOT upload code; it only verifies the files are there.
CODE_FILES = ["train.py", "model.py", "tracker.py", "eval_vlog.py",
              "test_tracker.py", "tflite_litert.py", "export.py",
              "eval_tflite_map.py", "verify_tflite.py",
              "cls_decode.py", "run_eval.py"]

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME)
kaggle_secret = modal.Secret.from_name(SECRET_NAME)

# Staging needs only the Kaggle CLI (+ stdlib zipfile/json). No torch.
# NOTE: kaggle 2.2.5 imports `six` (models/upload_file.py) without
# declaring it — the first staging run failed at import with
# ModuleNotFoundError until `six` was added explicitly.
stage_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("kaggle", "six")
)

# Train + eval: CUDA torch (same pattern as the proven smoke test),
# plus everything the eval path needs. The Kaggle kernel had TF/cv2
# preinstalled; the Modal image must install them explicitly.
#  - opencv-python-headless: eval_vlog.py VideoCapture/VideoWriter
#  - tensorflow + litert-torch + litert-quantizer: the ONLY working
#    TFLite INT8 path (onnx2tf is proven broken on this graph)
#  - onnx + onnxruntime: export.py ONNX export + check
gpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "numpy", "pillow", "requests",
                 "opencv-python-headless",
                 "tensorflow", "litert-torch", "litert-quantizer",
                 "onnx", "onnxruntime")
)


# --- shared helpers (run inside the remote functions) ---

def _dir_stats(path):
    """(n_files, total_bytes) under a dir, recursively."""
    n, total = 0, 0
    for root, _, files in os.walk(path):
        for f in files:
            n += 1
            total += os.path.getsize(os.path.join(root, f))
    return n, total


def _count_images(path):
    n = 0
    for _, _, files in os.walk(path):
        n += sum(1 for f in files
                 if f.lower().endswith((".jpg", ".jpeg", ".png")))
    return n


def _run(cmd, cwd=None, env=None, stream=True):
    """Run a command; stream stdout+stderr line by line to the logs
    (so per-epoch loss lines are visible live); return exit code.
    Raises on nonzero exit (with the tail of the output)."""
    import subprocess
    print(f"[run] {' '.join(cmd)}", flush=True)
    full_env = dict(os.environ)
    if env:
        full_env.update(env)
    p = subprocess.Popen(cmd, cwd=cwd, env=full_env,
                         stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True,
                         bufsize=1)
    tail = []
    for line in p.stdout:
        if stream:
            print(line, end="", flush=True)
        tail.append(line)
        if len(tail) > 60:
            tail.pop(0)
    p.wait()
    if p.returncode != 0:
        raise RuntimeError(
            f"command failed (exit {p.returncode}): {' '.join(cmd)}\n"
            + "".join(tail[-30:]))
    return p.returncode


def _kaggle_download(slug, dest):
    """Download one PRIVATE Kaggle dataset with --unzip.

    HARD-STOP on 429: a 429 aborts the whole staging function
    immediately with NO retries (same rule as the Kaggle work).
    """
    import subprocess
    os.makedirs(dest, exist_ok=True)
    cmd = ["kaggle", "datasets", "download", "-d",
           f"{OWNER}/{slug}", "-p", dest, "--unzip"]
    print(f"[kaggle] downloading {slug} ...", flush=True)
    p = subprocess.run(cmd, capture_output=True, text=True)
    out = (p.stdout or "") + "\n" + (p.stderr or "")
    if "429" in out or "Too Many Requests" in out:
        raise RuntimeError(
            "KAGGLE 429 — HARD STOP. No retries. Report to the "
            "coordinator; staging must wait for the rate-limit reset.")
    if p.returncode != 0:
        raise RuntimeError(
            f"kaggle download failed for {slug} "
            f"(exit {p.returncode}):\n{out[-2000:]}")
    print(f"[kaggle] {slug} downloaded", flush=True)


def _verify_download(slug):
    """Byte-exact check of a downloaded dataset vs the manifest."""
    want = DATASETS[slug]
    d = os.path.join(VOL, "datasets", slug)
    n, total = _dir_stats(d)
    print(f"[verify] {slug}: {n} files, {total} bytes "
          f"(want {want['n_files']} files, {want['total_bytes']} bytes)",
          flush=True)
    assert n == want["n_files"], \
        f"{slug}: file count {n} != {want['n_files']}"
    assert total == want["total_bytes"], \
        f"{slug}: total bytes {total} != {want['total_bytes']}"
    if "ann_bytes" in want:
        ann = os.path.join(d, "annotations.json")
        assert os.path.exists(ann), f"{slug}: annotations.json missing"
        got = os.path.getsize(ann)
        assert got == want["ann_bytes"], \
            f"{slug}: annotations.json {got} B != {want['ann_bytes']} B"
    if "parts" in want:
        for name, size in want["parts"]:
            got = os.path.getsize(os.path.join(d, name))
            assert got == size, f"{slug}: {name} {got} B != {size} B"
    print(f"[verify] {slug} OK", flush=True)


def _dataset_present(slug):
    """True if the dataset dir already verifies (idempotent re-run)."""
    d = os.path.join(VOL, "datasets", slug)
    if not os.path.isdir(d):
        return False
    try:
        _verify_download(slug)
        return True
    except AssertionError as e:
        print(f"[stage] {slug} present but unverified ({e}) — "
              f"re-downloading", flush=True)
        return False


def _cat_parts(parts, out_path):
    import hashlib
    import shutil
    md5 = hashlib.md5()
    with open(out_path, "wb") as out:
        for p in parts:
            with open(p, "rb") as f:
                shutil.copyfileobj(f, out, 1024 * 1024)
    with open(out_path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            md5.update(chunk)
    return md5.hexdigest()


def _extract_zip(zip_path, dest, label):
    """Unzip with zipfile (no apt deps); hoist a lone images/ wrapper
    (same defensive logic as the Kaggle builder). Returns image count.
    """
    import shutil
    import zipfile
    os.makedirs(dest, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        bad = z.testzip()
        assert bad is None, f"{label}: corrupt entry in zip: {bad}"
        n_entries = len(z.namelist())
        print(f"[stage] unzipping {label}: {n_entries} entries ...",
              flush=True)
        z.extractall(dest)
    for _ in range(3):
        entries = os.listdir(dest)
        top_imgs = [e for e in entries if e.lower().endswith(
            (".jpg", ".jpeg", ".png"))]
        subdirs = [e for e in entries
                   if os.path.isdir(os.path.join(dest, e))]
        if top_imgs or subdirs != ["images"]:
            break
        inner = os.path.join(dest, "images")
        for e in os.listdir(inner):
            shutil.move(os.path.join(inner, e), os.path.join(dest, e))
        os.rmdir(inner)
        print(f"[stage] hoisted lone images/ wrapper ({label})",
              flush=True)
    n = _count_images(dest)
    print(f"[stage] {label}: {n} images staged", flush=True)
    return n


def _load_coco(path, label):
    with open(path) as f:
        coco = json.load(f)
    print(f"[stage] {label}: {len(coco['images'])} images, "
          f"{len(coco['annotations'])} boxes", flush=True)
    return coco


def _merge_train_json(oid_path, add_path, out_path):
    """Merge OID + MIAP COCOs into one train.json — mirrors the
    Kaggle builder's stage-2 setup logic exactly: additions image
    ids remapped (max OID id + 1 + k), additions file_names prefixed
    'additions/', annotation ids remapped, count asserts (merged ==
    sum of parts), unique file_names."""
    oid = _load_coco(oid_path, "OID train")
    add = _load_coco(add_path, "MIAP additions")
    n_oid_img, n_oid_ann = len(oid["images"]), len(oid["annotations"])
    n_add_img, n_add_ann = len(add["images"]), len(add["annotations"])

    def add_prefix(fn):
        fn = fn.lstrip("/").replace("\\", "/")
        assert ".." not in fn.split("/"), f"unsafe file_name: {fn}"
        for p in ("images/", "additions/"):
            if fn.startswith(p):
                fn = fn[len(p):]
        return "additions/" + fn

    oid_int_ids = [im["id"] for im in oid["images"]
                   if isinstance(im["id"], int)]
    max_img_id = max(oid_int_ids) if oid_int_ids else n_oid_img
    id_map = {}
    merged_images = [dict(im) for im in oid["images"]]
    for k, im in enumerate(add["images"]):
        nid = max_img_id + 1 + k
        id_map[im["id"]] = nid
        nim = dict(im)
        nim["id"] = nid
        nim["file_name"] = add_prefix(im["file_name"])
        merged_images.append(nim)
    oid_ann_ids = [a["id"] for a in oid["annotations"]
                   if isinstance(a.get("id"), int)]
    max_ann_id = max(oid_ann_ids) if oid_ann_ids else n_oid_ann
    merged_anns = [dict(a) for a in oid["annotations"]]
    for k, a in enumerate(add["annotations"]):
        na = dict(a)
        na["image_id"] = id_map[a["image_id"]]
        if isinstance(a.get("id"), int):
            na["id"] = max_ann_id + 1 + k
        merged_anns.append(na)
    merged = {"images": merged_images, "annotations": merged_anns,
              "categories": oid.get("categories",
                                    [{"id": 0, "name": "face"}])}
    assert len(merged_images) == n_oid_img + n_add_img, \
        "merged image count != sum of parts"
    assert len(merged_anns) == n_oid_ann + n_add_ann, \
        "merged box count != sum of parts"
    fns = [im["file_name"] for im in merged_images]
    assert len(set(fns)) == len(fns), \
        "duplicate file_name after merge"
    assert len(merged_images) == MERGED_IMAGES, \
        f"merged images {len(merged_images)} != {MERGED_IMAGES}"
    assert len(merged_anns) == MERGED_BOXES, \
        f"merged boxes {len(merged_anns)} != {MERGED_BOXES}"
    with open(out_path, "w") as f:
        json.dump(merged, f)
    print(f"[stage] MERGED train.json: {len(merged_images)} images "
          f"({n_oid_img} OID + {n_add_img} additions), "
          f"{len(merged_anns)} boxes "
          f"({n_oid_ann} OID + {n_add_ann} additions)", flush=True)
    return merged_images


def _spot_check(merged_images, n_oid_img, data_dir):
    """200-path spot-checks (mirror the Kaggle builder): first 100
    OID + first 100 additions + 100 random (seeded); first 200 val.
    """
    import random
    rng = random.Random(1234)
    sample = (merged_images[:100]
              + merged_images[n_oid_img:n_oid_img + 100]
              + rng.sample(merged_images,
                           min(100, len(merged_images))))
    missing = sum(1 for im in sample
                  if not os.path.exists(os.path.join(
                      data_dir, "images", im["file_name"])))
    print(f"[stage] train spot-check: {missing}/{len(sample)} "
          f"sampled images missing", flush=True)
    assert missing == 0, \
        "train images do not resolve under data/images/"
    with open(os.path.join(data_dir, "val.json")) as f:
        val_coco = json.load(f)
    missing_v = sum(1 for im in val_coco["images"][:200]
                    if not os.path.exists(os.path.join(
                        data_dir, "images", im["file_name"])))
    print(f"[stage] val spot-check: {missing_v}/200 sampled missing",
          flush=True)
    assert missing_v == 0, \
        "val images do not resolve under data/images/"


def _check_code():
    """Fail loudly if the code files were never uploaded to the
    Volume (the coordinator uploads them with `modal volume put`)."""
    missing = [f for f in CODE_FILES
               if not os.path.exists(os.path.join(VOL, "code", f))]
    assert not missing, \
        f"code files missing from the Volume: {missing} — upload " \
        "with `modal volume put faceblur-v3 <local> code/<file> " \
        "--profile aorigoon` (see README.md)"
    print(f"[check] all {len(CODE_FILES)} code files present",
          flush=True)


def _check_data():
    d = os.path.join(VOL, "data")
    for f in ("train.json", "val.json"):
        assert os.path.exists(os.path.join(d, f)), \
            f"missing {d}/{f} — run stage-data first"
    report = os.path.join(VOL, "staging_report.json")
    assert os.path.exists(report), \
        "missing staging_report.json — run stage-data first"
    print("[check] staged data present", flush=True)


def _commit_loop(stop_event, interval_s=1200):
    """Background thread: commit the Volume every 20 min so partial
    checkpoints survive a crash of a long training run."""
    import threading
    import time
    while not stop_event.wait(interval_s):
        try:
            vol.commit()
            print("[commit] volume committed (periodic)", flush=True)
        except Exception as e:  # noqa: BLE001 - keep training alive
            print(f"[commit] WARNING: periodic commit failed: {e}",
                  flush=True)


# --- 1) CPU data staging (real work, NOT a test container) ---

@app.function(image=stage_image, volumes={VOL: vol},
              secrets=[kaggle_secret], timeout=3600,
              cpu=2, memory=4096)
def stage_data():
    import glob
    import shutil

    report_path = os.path.join(VOL, "staging_report.json")
    if os.path.exists(report_path):
        with open(report_path) as f:
            prev = json.load(f)
        if prev.get("verified"):
            print("[stage] staging_report.json already verified — "
                  "nothing to do (idempotent re-run)", flush=True)
            return prev

    print("[stage] FaceBlur v3 stage-2 data staging — starting",
          flush=True)
    _check_code()  # code must already be on the Volume (VM upload)
    ds_root = os.path.join(VOL, "datasets")
    data_dir = os.path.join(VOL, "data")
    os.makedirs(ds_root, exist_ok=True)
    os.makedirs(os.path.join(data_dir, "images"), exist_ok=True)

    # 1) downloads (skip any dataset that already verifies)
    for slug in DATASETS:
        if _dataset_present(slug):
            print(f"[stage] {slug} already downloaded + verified",
                  flush=True)
            continue
        _kaggle_download(slug, os.path.join(ds_root, slug))
        _verify_download(slug)

    # 2) OID train images -> data/images/ (flat, bare names)
    oid_dir = os.path.join(ds_root, "faceblur-oid-face-train")
    oid_parts = sorted(glob.glob(
        os.path.join(oid_dir, "images.zip.part*")))
    assert len(oid_parts) == 5, \
        f"expected 5 OID parts, found {len(oid_parts)}"
    oid_zip = os.path.join(VOL, "oid_tmp.zip")
    _cat_parts(oid_parts, oid_zip)
    n_oid = _extract_zip(oid_zip, os.path.join(data_dir, "images"),
                         "OID train")
    assert n_oid == 40000, f"OID images staged: {n_oid} != 40000"
    os.remove(oid_zip)

    # 3) MIAP additions images -> data/images/additions/
    add_dir = os.path.join(ds_root, "faceblur-v3-data-additions")
    add_parts = sorted(glob.glob(
        os.path.join(add_dir, "images.zip.part*")))
    assert len(add_parts) == 2, \
        f"expected 2 additions parts, found {len(add_parts)}"
    add_zip = os.path.join(VOL, "additions_tmp.zip")
    md5 = _cat_parts(add_parts, add_zip)
    assert md5 == DATASETS["faceblur-v3-data-additions"]["zip_md5"], \
        f"additions zip md5 {md5} != expected"
    print("[stage] additions zip md5 OK", flush=True)
    n_add = _extract_zip(add_zip,
                         os.path.join(data_dir, "images", "additions"),
                         "MIAP additions")
    assert n_add == 20000, f"additions images staged: {n_add} != 20000"
    os.remove(add_zip)

    # 4) WIDER val: annotations -> val.json; images tree -> BOTH
    #    data/images/<events> (train.py resolves val file_names
    #    there; tree MUST be preserved, no flattening) and
    #    wider/images/<events> (LiteRT calibration needs a
    #    WIDER-only dir — the merged data/images would mix in
    #    train images).
    wider_dir = os.path.join(ds_root, "faceblur-widerface-val")
    wider_img = os.path.join(wider_dir, "images")
    assert os.path.isdir(wider_img), "no images/ dir in WIDER dataset"
    shutil.copy(os.path.join(wider_dir, "annotations.json"),
                os.path.join(data_dir, "val.json"))
    val_coco = _load_coco(os.path.join(data_dir, "val.json"),
                          "WIDER val")
    assert len(val_coco["images"]) == 3226, \
        f"WIDER images {len(val_coco['images'])} != 3226"
    assert len(val_coco["annotations"]) == 39112, \
        f"WIDER boxes {len(val_coco['annotations'])} != 39112"
    for dest in (os.path.join(data_dir, "images"),
                 os.path.join(VOL, "wider", "images")):
        n_eval = 0
        for entry in sorted(os.listdir(wider_img)):
            src = os.path.join(wider_img, entry)
            dst = os.path.join(dest, entry)
            if os.path.isdir(src) and not os.path.exists(dst):
                shutil.copytree(src, dst)
            n_eval += _count_images(dst) if os.path.isdir(dst) else 0
        print(f"[stage] WIDER images copied to {dest}: {n_eval}",
              flush=True)
        assert n_eval == 3226, f"WIDER images at {dest}: {n_eval} != 3226"

    # 5) vlog dataset -> /data/vlog/ (eval reads clips from there)
    vlog_src = os.path.join(ds_root, "faceblur-vlog-test")
    vlog_dst = os.path.join(VOL, "vlog")
    clips_src = os.path.join(vlog_src, "clips")
    assert os.path.isdir(clips_src), "no clips/ dir in vlog dataset"
    clips = sorted(glob.glob(os.path.join(clips_src, "*.mp4")))
    assert len(clips) == 4, f"expected 4 vlog clips, found {len(clips)}"
    if os.path.exists(vlog_dst):
        shutil.rmtree(vlog_dst)
    shutil.copytree(vlog_src, vlog_dst)
    print(f"[stage] vlog copied: {len(clips)} clips -> {vlog_dst}",
          flush=True)

    # 6) merge the two train COCOs -> data/train.json
    merged_images = _merge_train_json(
        os.path.join(oid_dir, "annotations.json"),
        os.path.join(add_dir, "annotations.json"),
        os.path.join(data_dir, "train.json"))

    # 7) spot-checks (200-path, mirror the Kaggle builder)
    _spot_check(merged_images, 40000, data_dir)

    # 8) delete the zip parts + reassembled zips (all asserts passed;
    #    annotations + stats stay in /data/datasets/ for provenance).
    #    This halves the Volume footprint (~4.2 GB freed).
    for slug in ("faceblur-oid-face-train", "faceblur-v3-data-additions"):
        for part in glob.glob(os.path.join(ds_root, slug,
                                           "images.zip.part*")):
            os.remove(part)
            print(f"[stage] deleted {part}", flush=True)

    report = {
        "verified": True,
        "train_images": MERGED_IMAGES,
        "train_boxes": MERGED_BOXES,
        "oid_images": n_oid,
        "additions_images": n_add,
        "wider_images": 3226,
        "wider_boxes": 39112,
        "vlog_clips": 4,
        "additions_zip_md5": md5,
        "data_dir": data_dir,
        "note": "zip parts deleted after verification; "
                "annotations/stats kept under /data/datasets/",
    }
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    vol.commit()
    print("[stage] STAGING COMPLETE — " + json.dumps(report, indent=2),
          flush=True)
    return report


# --- 2) GPU stage-2 training ---

@app.function(gpu="T4", image=gpu_image, volumes={VOL: vol},
              timeout=18000, cpu=4, memory=8192)
def stage2_train(resume_epoch: int, new_epochs: int = 6,
                 ckpt_path: str = "/data/checkpoints/stage1/best.pt",
                 reset_lr: float = 3e-4):
    import threading

    assert new_epochs >= 1, "new_epochs must be >= 1"
    total_epochs = resume_epoch + 1 + new_epochs
    code_dir = os.path.join(VOL, "code")
    ckpt_dir = os.path.join(VOL, "stage2", "checkpoints")
    demo_dir = os.path.join(VOL, "stage2", "demo")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(demo_dir, exist_ok=True)
    print(f"[train] stage 2: resume epoch {resume_epoch} + "
          f"{new_epochs} new epochs ({resume_epoch + 1}-"
          f"{total_epochs - 1}), total --epochs {total_epochs}",
          flush=True)
    _check_code()
    _check_data()

    # Resume wiring (same as the Kaggle builder): copy the stage-1
    # best.pt into the ckpt dir AS checkpoint_ep<resume_epoch>.pt so
    # train.py's auto-resume (latest_checkpoint) picks it up.
    assert os.path.exists(ckpt_path), \
        f"resume checkpoint not found: {ckpt_path} — the coordinator " \
        "must upload stage-1 best.pt to the Volume first " \
        "(`modal volume put faceblur-v3 <local-best.pt> " \
        "checkpoints/stage1/best.pt --profile aorigoon`)"
    import torch
    st = torch.load(ckpt_path, map_location="cpu")
    print(f"[train] resume ckpt: epoch {st['epoch']}, "
          f"best_map {st.get('best_map')}, "
          f"{os.path.getsize(ckpt_path)} B", flush=True)
    assert st["epoch"] == resume_epoch, \
        (f"resume ckpt epoch is {st['epoch']}, not {resume_epoch} "
         "(wrong --resume-epoch? use stage 1's ACTUAL best epoch)")
    print(f"[train] resume scheduler step "
          f"{st['scheduler_state']['last_epoch']} (discarded — "
          f"stage 2 uses --reset-scheduler)", flush=True)
    resume_target = os.path.join(
        ckpt_dir, f"checkpoint_ep{resume_epoch}.pt")
    import shutil
    shutil.copy(ckpt_path, resume_target)
    print(f"[train] resume wiring OK — train.py will resume at "
          f"epoch {resume_epoch + 1}", flush=True)

    # LR + time plan (reset schedule: fresh cosine reset_lr -> ~0).
    spe = MERGED_IMAGES // 32  # train.py: batch 32, drop_last
    new_steps = spe * new_epochs
    print(f"[train] LR plan (RESET, used): fresh cosine "
          f"{reset_lr:.0e} -> ~0 over {new_epochs} epochs x {spe} "
          f"steps = {new_steps} steps", flush=True)
    print(f"[train] time estimate: {new_steps} steps x 0.63 s/step "
          f"= {new_steps * 0.63 / 3600:.1f}h train (measured v2 rate; "
          f"Volume I/O may add time — watch the first epochs)",
          flush=True)

    stop = threading.Event()
    committer = threading.Thread(target=_commit_loop, args=(stop,),
                                 daemon=True)
    committer.start()
    try:
        # Per-epoch loss lines stream to the logs via _run(); the
        # coordinator STOPS the run if loss is NaN in the first
        # epochs (train.py's loss guard aborts after 10 non-finite
        # losses, but an early human stop saves GPU hours).
        _run(["python", "train.py",
              "--data-dir", os.path.join(VOL, "data"),
              "--ckpt-dir", ckpt_dir,
              "--demo-dir", demo_dir,
              "--device", "cuda", "--no-embed",
              "--epochs", str(total_epochs),
              "--img-size", "384", "--batch-size", "32",
              "--lr", "1e-3", "--train-subset", "0",
              "--val-subset", "500",
              "--center-radius", "1.5", "--ctr-weight", "1.5",
              "--reset-scheduler", "--reset-lr", str(reset_lr)],
             cwd=code_dir)
    finally:
        stop.set()
        committer.join(timeout=30)

    hist_path = os.path.join(ckpt_dir, "history.json")
    history = []
    if os.path.exists(hist_path):
        with open(hist_path) as f:
            history = json.load(f)
    ckpts = sorted(
        (f, os.path.getsize(os.path.join(ckpt_dir, f)))
        for f in os.listdir(ckpt_dir) if f.endswith(".pt"))
    best_map = max((r.get("val_map50", 0) for r in history),
                   default=None)
    summary = {
        "resume_epoch": resume_epoch,
        "new_epochs": new_epochs,
        "total_epochs": total_epochs,
        "best_val_map50": best_map,
        "history": history,
        "checkpoints": ckpts,
        "ckpt_dir": ckpt_dir,
    }
    vol.commit()
    print("[train] STAGE-2 TRAINING COMPLETE — "
          + json.dumps({k: v for k, v in summary.items()
                        if k != "history"}, indent=2), flush=True)
    return summary


# --- 3) GPU eval: LiteRT INT8 export + full WIDER mAP + vlog eval ---

@app.function(gpu="T4", image=gpu_image, volumes={VOL: vol},
              timeout=10800, cpu=4, memory=8192)
def stage2_eval(ckpt_path: str = "/data/stage2/checkpoints/best.pt",
                out_dir: str = "/data/eval-v3",
                score_thresh: float = 0.25):
    import re
    import shutil

    code_dir = os.path.join(VOL, "code")
    _check_code()
    _check_data()
    assert os.path.exists(ckpt_path), \
        f"eval checkpoint not found: {ckpt_path}"
    calib_dir = os.path.join(VOL, "wider", "images")
    assert os.path.isdir(calib_dir), \
        "missing /data/wider/images — run stage-data first"
    clips_dir = os.path.join(VOL, "vlog", "clips")
    assert os.path.isdir(clips_dir), \
        "missing /data/vlog/clips — run stage-data first"
    clips = [f for f in os.listdir(clips_dir)
             if f.lower().endswith(".mp4")]
    assert len(clips) == 4, f"expected 4 vlog clips, found {len(clips)}"

    exp_dir = os.path.join(out_dir, "exports")
    res_dir = os.path.join(out_dir, "results")
    eval_ckpt_dir = os.path.join(out_dir, "checkpoints")
    os.makedirs(exp_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)
    os.makedirs(eval_ckpt_dir, exist_ok=True)
    eval_ckpt = os.path.join(eval_ckpt_dir, "best.pt")
    shutil.copy(ckpt_path, eval_ckpt)
    print(f"[eval] checkpoint: {ckpt_path} "
          f"({os.path.getsize(ckpt_path)} B)", flush=True)

    # Eval-only data dir on LOCAL disk: train.json = val.json copy
    # (train.py --eval-only still builds the train index; pointing
    # it at the 60k merged train.json would stat 60k Volume paths
    # for an index that is never used). images/ is a local symlink
    # to the Volume tree (no symlink is created ON the Volume).
    local_data = "/tmp/eval-data"
    os.makedirs(local_data, exist_ok=True)
    shutil.copy(os.path.join(VOL, "data", "val.json"),
                os.path.join(local_data, "val.json"))
    shutil.copy(os.path.join(VOL, "data", "val.json"),
                os.path.join(local_data, "train.json"))
    link = os.path.join(local_data, "images")
    if not os.path.exists(link):
        os.symlink(os.path.join(VOL, "data", "images"), link)
    print(f"[eval] local eval data dir: {local_data}", flush=True)

    # (a) ONNX export (fast, always works; parity with v1/v2 eval).
    _run(["python", "export.py",
          "--ckpt", eval_ckpt, "--out", exp_dir,
          "--onnx-name", "faceblur-v3.onnx", "--img-size", "384"],
         cwd=code_dir)

    # (b) LiteRT INT8 export — the ONLY working TFLite path.
    #     onnx2tf is PROVEN broken on this graph (6 kernel versions);
    #     there is NO onnx2tf fallback here — a LiteRT failure fails
    #     loudly instead of writing a fake file.
    tflite_path = os.path.join(exp_dir, "faceblur-v3-int8.tflite")
    _run(["python", "tflite_litert.py",
          "--ckpt", eval_ckpt, "--out", tflite_path,
          "--calib-dir", calib_dir, "--img-size", "384",
          "--n-calib", "200"],
         cwd=code_dir)

    # (c) Verify the .tflite in a FRESH subprocess (importing TF
    #     inside a long-lived process failed in the v7 kernel).
    _run(["python", "verify_tflite.py",
          "--tflite", tflite_path,
          "--info-out", os.path.join(exp_dir, "tflite_info.json")],
         cwd=code_dir)

    def _map_from_log(stdout_text):
        m = re.search(r"face mAP@0\.5: ([0-9.]+)\s+\((\d+) images, "
                      r"(\d+) GT faces", stdout_text)
        assert m, "mAP line not found in eval output"
        return {"map_at_0.5": float(m.group(1)),
                "n_images": int(m.group(2)),
                "n_gt_faces": int(m.group(3))}

    # (d) Full WIDER val mAP (torch) — cls-only @0.25 PRIMARY,
    #     prod @0.05 comparison (same numbers as v1/v2 reported).
    import subprocess
    cls_env = dict(os.environ, FB_SCORE_THRESH=str(score_thresh))
    for rule, use_wrapper, demo in (
            ("cls", True, os.path.join(out_dir, "demo-cls")),
            ("prod", False, os.path.join(out_dir, "demo-prod"))):
        script = ["python", "run_eval.py", "train"] if use_wrapper \
            else ["python", "train.py"]
        print(f"[eval] torch full-WIDER mAP, rule={rule} ...",
              flush=True)
        r = subprocess.run(
            script + ["--data-dir", local_data,
                      "--ckpt-dir", eval_ckpt_dir,
                      "--demo-dir", demo,
                      "--eval-only", "--val-subset", "0",
                      "--batch-size", "32", "--img-size", "384",
                      "--device", "cuda", "--no-embed", "--no-resume"],
            cwd=code_dir, env=cls_env if use_wrapper else None,
            capture_output=True, text=True)
        log_path = os.path.join(res_dir, f"eval_map_{rule}.log")
        with open(log_path, "w") as f:
            f.write(r.stdout + "\n--- STDERR ---\n" + r.stderr)
        print(r.stdout[-2000:], flush=True)
        assert r.returncode == 0, \
            f"torch mAP ({rule}) failed: {r.stderr[-2000:]}"
        res = _map_from_log(r.stdout)
        res["rule"] = ("cls-only @%.2f" % score_thresh) if use_wrapper \
            else "prod (cls*ctr) @0.05"
        res["split"] = "WIDER FACE val (full, 3,226 images)"
        with open(os.path.join(res_dir, f"map_{rule}.json"), "w") as f:
            json.dump(res, f, indent=2)
        print(f"[eval] torch mAP ({rule}): {res['map_at_0.5']} on "
              f"{res['n_images']} images / {res['n_gt_faces']} GT",
              flush=True)

    # (e) INT8 TFLite mAP on the same full val set — cls-only
    #     @0.25 PRIMARY, prod @0.05 comparison.
    for rule, use_wrapper in (("cls", True), ("prod", False)):
        script = ["python", "run_eval.py", "eval_tflite_map"] \
            if use_wrapper else ["python", "eval_tflite_map.py"]
        print(f"[eval] INT8 TFLite full-WIDER mAP, rule={rule} ...",
              flush=True)
        _run(script + ["--tflite", tflite_path,
                       "--ckpt", eval_ckpt,
                       "--data-dir", local_data,
                       "--out", os.path.join(
                           res_dir, f"map_tflite_{rule}.json"),
                       "--img-size", "384"],
             cwd=code_dir,
             env=cls_env if use_wrapper else None)
        with open(os.path.join(res_dir,
                               f"map_tflite_{rule}.json")) as f:
            res = json.load(f)
        res["rule"] = ("cls-only @%.2f" % score_thresh) if use_wrapper \
            else "prod (cls*ctr) @0.05"
        with open(os.path.join(res_dir,
                               f"map_tflite_{rule}.json"), "w") as f:
            json.dump(res, f, indent=2)

    # (f) Full-clip vlog eval — cls-only @0.25 (adopted rule), the
    #     number comparable to v2's Colab eval (flicker 0.0793).
    _run(["python", "run_eval.py", "eval_vlog",
          "--ckpt", eval_ckpt,
          "--clips-dir", clips_dir,
          "--out", os.path.join(out_dir, "vlog_eval"),
          "--img-size", "384", "--detect-fps", "5",
          "--score-thresh", str(score_thresh), "--grace", "0.6",
          "--demo-clip", "tokyo_shibuya", "--demo-clip-secs", "10",
          "--device", "cuda"],
         cwd=code_dir, env=cls_env)

    summary = {"ckpt": ckpt_path, "score_thresh": score_thresh,
               "out_dir": out_dir}
    for name in ("map_cls", "map_prod", "map_tflite_cls",
                 "map_tflite_prod"):
        p = os.path.join(res_dir, f"{name}.json")
        if os.path.exists(p):
            with open(p) as f:
                summary[name] = json.load(f)
    vlog_json = os.path.join(out_dir, "vlog_eval", "vlog_eval.json")
    if os.path.exists(vlog_json):
        with open(vlog_json) as f:
            summary["vlog_totals"] = json.load(f)["totals"]
    with open(os.path.join(out_dir, "eval_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    vol.commit()
    print("[eval] STAGE-2 EVAL COMPLETE — "
          + json.dumps(summary, indent=2), flush=True)
    return summary


# --- local entrypoint: dispatch to the three functions ---

@app.local_entrypoint()
def main(cmd: str = "stage-data",
         resume_epoch: int = 0,
         new_epochs: int = 6,
         ckpt_path: str = "/data/checkpoints/stage1/best.pt",
         eval_ckpt: str = "/data/stage2/checkpoints/best.pt",
         reset_lr: float = 3e-4):
    if cmd == "stage-data":
        print(json.dumps(stage_data.remote(), indent=2))
    elif cmd == "train":
        if resume_epoch <= 0:
            raise SystemExit(
                "train needs --resume-epoch <stage-1 BEST epoch> "
                "(from stage 1's history.json / best.pt)")
        print(json.dumps(stage2_train.remote(
            resume_epoch=resume_epoch, new_epochs=new_epochs,
            ckpt_path=ckpt_path, reset_lr=reset_lr), indent=2))
    elif cmd == "eval":
        print(json.dumps(stage2_eval.remote(ckpt_path=eval_ckpt),
                         indent=2))
    else:
        raise SystemExit(
            f"unknown --cmd {cmd!r} (want stage-data|train|eval)")
