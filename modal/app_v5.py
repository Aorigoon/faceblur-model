#!/usr/bin/env python3
"""FaceBlur v5 crowd-dense training on Modal (profile `aorigoon` ONLY).

V5 resumes from the v4 best checkpoint (ep47, val mAP@0.5 0.5306 on
the v4 held-out 2k upper-part val) and trains 8 NEW epochs (48-55)
on the merged mix: v4 train (58,739 imgs, v1.1-rule upper-part
labels) + v5 crowd train (18,590 imgs, v2.0 tight head-only labels)
= 77,329 images. Val stays v4's val.json (2,000 imgs).

FOUR image datasets, routed by the `source` field (STRICT — the v4
builder proved a bare-name fallback is a bug):
  oid      -> faceblur-oid-face-train        (already staged for v3:
                                               /data/data/images/, flat)
  miap     -> faceblur-v3-data-additions     (already staged for v3:
                                               /data/data/images/additions/)
  miap_new -> faceblur-v4-person-images      (35,322, 4 zip parts)
  crowd    -> faceblur-v5-crowd-images       (18,590, 3 zip parts)

V5 staging lives in /data/data-v5/ — the v3 staging under /data/data/
is NEVER touched (no clobber). Checkpoints go to
/data/checkpoints/v5/. Resume checkpoint is
/data/checkpoints/v4/best.pt (uploaded from the VM by the
coordinator — the v4 best.pt, 43,050,545 B, ep47, best_map 0.5306).

Recipe (same as v4): config B (center-radius 1.5, ctr-weight 1.5),
batch 32, img 384, val-subset 500, fresh cosine 3e-4 -> 0
(--reset-scheduler --reset-lr 3e-4) AND --reset-best-map (CRITICAL:
without it the resumed 0.5306 bar could block best.pt saving
entirely — the v3-stage-1 failure).

Budget (T4 $0.59/hr, measured 0.63 s/step): 77,329 imgs -> 2,416
steps/ep x 8 ep = 19,328 steps x 0.63 s = ~3.4h train + setup/val
~0.2h -> ~$2.00-2.20 total. aorigoon had $8.42 remaining at launch
(billing verified 23 Nov 12:00, $21.58 of $30 used, billed $0.00).
HARD CAP $8 total spend on aorigoon. NEVER touch modal-second
(the $28 bg-removal account). ALWAYS --profile aorigoon on EVERY
modal command. NO test containers (warm-up is billed).

Functions (run via the local entrypoint — `modal run`):
  stage_data_v5  CPU: download the 4 v5 datasets, copy the already-
                 staged OID + additions images into /data/data-v5/,
                 extract miap_new + crowd, merge v4 + v5-crowd
                 train.json (77,329 imgs / 430,873 boxes), write
                 data-v5/train.json + val.json, FULL resolution
                 check (0 missing over all 79,329 images), write
                 staging_report_v5.json. Idempotent.
  v5_train       GPU T4: resume v4 best.pt (ep47) + 8 new epochs
                 (total --epochs 56), --reset-best-map +
                 --reset-scheduler --reset-lr 3e-4. Checkpoints +
                 history.json back to the Volume.

Launch (from this dir; ALWAYS --profile aorigoon, BEFORE the file):
  modal run --profile aorigoon app_v5.py --cmd stage-data-v5
  modal run --profile aorigoon app_v5.py --cmd train-v5 --detach
  # follow logs: modal app logs <app-id> --profile aorigoon
  # stop:        modal app stop <app-id> --profile aorigoon

train.py's loss guard aborts after 10 non-finite losses; per-epoch
loss lines stream to the logs — the coordinator STOPS the run if
loss is NaN in the first epochs.
"""
import json
import os

import modal

APP_NAME = "faceblur-v5-train"
VOLUME_NAME = "faceblur-v3"
SECRET_NAME = "kaggle-credentials"
VOL = "/data"
OWNER = "zainislamicstudio"

# --- expected dataset facts (byte-exact, from the v4/v5 reports) ---
DATASETS_V5 = {
    "faceblur-v4-person-upper-labels": {
        "total_bytes": 90306574, "n_files": 4,
        "train_json_bytes": 87397461, "val_json_bytes": 2899533,
        "train_images": 58739, "train_boxes": 269761,
        "val_images": 2000, "val_boxes": 9024,
    },
    "faceblur-v4-person-images": {
        "total_bytes": 2350534656, "n_files": 9,
        "images": 35322,
        "zip_bytes": 2292182869,
        "parts": [("images.zip.part00", 600000000),
                  ("images.zip.part01", 600000000),
                  ("images.zip.part02", 600000000),
                  ("images.zip.part03", 492182869)],
    },
    "faceblur-v5-crowd-labels": {
        "total_bytes": 49525808, "n_files": 3,
        "train_json_bytes": 49513271,
        "train_images": 18590, "train_boxes": 161112,
    },
    "faceblur-v5-crowd-images": {
        "total_bytes": 1424070261, "n_files": 8,
        "images": 18590,
        "zip_md5": "f517fd28222b7f1d2546cbae8cad2ed1",
        "parts": [("images.zip.part00", 600000000),
                  ("images.zip.part01", 600000000),
                  ("images.zip.part02", 174235056)],
    },
}
MERGED_IMAGES = 77329
MERGED_BOXES = 430873
VAL_IMAGES = 2000
VAL_BOXES = 9024

# source -> subdir under data-v5/images/ ("" = flat, OID layout)
SOURCE_DIR = {"oid": "", "miap": "additions",
              "miap_new": "miap_new", "crowd": "crowd"}

# Code files the v5 train function needs (uploaded to /data/code/
# from the VM with `modal volume put -f` — MUST be the v4 code:
# train.py 46,899 B with --reset-best-map; the v3 code on the Volume
# (44,981 B) does NOT have it).
CODE_FILES_V5 = ["train.py", "model.py"]

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME)
kaggle_secret = modal.Secret.from_name(SECRET_NAME)

# Staging needs only the Kaggle CLI (+ stdlib zipfile/json). No torch.
# NOTE: kaggle 2.2.5 imports `six` without declaring it — the first
# v3 staging run failed at import until `six` was added explicitly.
# (Identical definition to app.py — the image is already built/cached.)
stage_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("kaggle", "six")
)

# Train: CUDA torch (same pattern as the proven smoke test).
# (Identical definition to app.py — the image is already built/cached.)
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
    want = DATASETS_V5[slug]
    d = os.path.join(VOL, "datasets", slug)
    n, total = _dir_stats(d)
    print(f"[verify] {slug}: {n} files, {total} bytes "
          f"(want {want['n_files']} files, {want['total_bytes']} bytes)",
          flush=True)
    assert n == want["n_files"], \
        f"{slug}: file count {n} != {want['n_files']}"
    assert total == want["total_bytes"], \
        f"{slug}: total bytes {total} != {want['total_bytes']}"
    if "train_json_bytes" in want:
        got = os.path.getsize(os.path.join(d, "train.json"))
        assert got == want["train_json_bytes"], \
            f"{slug}: train.json {got} B != {want['train_json_bytes']} B"
    if "val_json_bytes" in want:
        got = os.path.getsize(os.path.join(d, "val.json"))
        assert got == want["val_json_bytes"], \
            f"{slug}: val.json {got} B != {want['val_json_bytes']} B"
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


def _copy_files_parallel(src_dir, dst_dir, files, label, workers=32):
    """Copy many small files with a thread pool. Volume file ops are
    latency-bound (~50 ms per file sequential — the first v5 staging
    run copied <10k files in 10 min); 32-way parallelism overlaps
    the round trips. Returns the count copied."""
    import shutil
    from concurrent.futures import ThreadPoolExecutor
    os.makedirs(dst_dir, exist_ok=True)
    total = len(files)
    done = [0]

    def _one(fn):
        shutil.copyfile(os.path.join(src_dir, fn),
                        os.path.join(dst_dir, fn))
        done[0] += 1
        if done[0] % 10000 == 0:
            print(f"[stage] {label} copy {done[0]}/{total}",
                  flush=True)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(_one, files))
    print(f"[stage] {label} copy done: {total} files", flush=True)
    return total


def _missing_parallel(img_root, file_names, label, workers=32):
    """os.path.exists over many paths, parallel (same latency-bound
    Volume behaviour as the copy). Returns the list of missing
    file_names."""
    from concurrent.futures import ThreadPoolExecutor

    def _exists(fn):
        return fn if os.path.exists(os.path.join(img_root, fn)) else None

    with ThreadPoolExecutor(max_workers=workers) as ex:
        found = [r for r in ex.map(_exists, file_names)
                 if r is not None]
    missing = sorted(set(file_names) - set(found))
    print(f"[stage] {label} resolution: {len(missing)}/"
          f"{len(file_names)} missing", flush=True)
    return missing


def _load_coco(path, label):
    with open(path) as f:
        coco = json.load(f)
    print(f"[stage] {label}: {len(coco['images'])} images, "
          f"{len(coco['annotations'])} boxes", flush=True)
    return coco


def _check_code_v5():
    """Fail loudly if the v4 code files were never uploaded to the
    Volume, or if train.py is the stale v3 copy (no
    --reset-best-map). Greps the guards so a wrong code version
    fails fast here, before any GPU burn."""
    missing = [f for f in CODE_FILES_V5
               if not os.path.exists(os.path.join(VOL, "code", f))]
    assert not missing, \
        f"code files missing from the Volume: {missing} — upload " \
        "with `modal volume put -f faceblur-v3 <local> code/<file> " \
        "--profile aorigoon` (see README.md)"
    src = open(os.path.join(VOL, "code", "train.py")).read()
    assert "--reset-best-map" in src and "BEST-MAP RESET" in src, \
        "train.py has no --reset-best-map — STALE v3 code on the " \
        "Volume! Upload the v4 train.py (46,899 B) first."
    assert "--reset-scheduler" in src, \
        "train.py has no --reset-scheduler — wrong code version!"
    assert "nan_steps >= 10" in src, \
        "train.py loss guard missing (nan_steps >= 10)!"
    assert '"best.pt"' in src and '"final.pt"' in src, \
        "train.py best/final checkpoint code missing!"
    assert "checkpoint_ep" in src and "save_every" in src, \
        "train.py periodic checkpoint code missing!"
    print("[check] v4 code verified on the Volume: --reset-best-map, "
          "--reset-scheduler, loss guard (abort at 10 non-finite), "
          "ckpt every 2 ep + best + final", flush=True)


def _stage_local_copy(data_dir, local_dir):
    """Copy the v5 training data from the Volume to the container's
    LOCAL disk (/tmp) so the dataloader reads from fast local SSD
    instead of the latency-bound Volume. The first v5 training run
    measured 1.57 s/step from the Volume (vs 0.63 s/step on Kaggle
    local disk) — 8.4h total, past the timeout. Only the images
    referenced by train.json + val.json are copied (79,329 of the
    113,912 staged — OID/additions stage the full sets but the
    labels reference a subset).

    Returns True if the local copy is ready, False on ANY problem
    (too little disk, copy error, count mismatch) — the caller
    falls back to training from the Volume. The 9 GB free-space
    gate also protects against /tmp being tmpfs (RAM-backed, 8 GB
    container RAM < 9 GB, so tmpfs always fails the gate).
    """
    import shutil
    import time
    from concurrent.futures import ThreadPoolExecutor
    try:
        free = shutil.disk_usage("/tmp").free
        print(f"[train] /tmp free: {free / 1e9:.1f} GB "
              f"(need >9 GB for the local copy)", flush=True)
        if free <= 9 * 1024 ** 3:
            print("[train] /tmp too small — training from the Volume "
                  "(slower, ~1.57 s/step)", flush=True)
            return False
        with open(os.path.join(data_dir, "train.json")) as f:
            tr = json.load(f)
        with open(os.path.join(data_dir, "val.json")) as f:
            va = json.load(f)
        refs = sorted({im["file_name"] for im in tr["images"]}
                      | {im["file_name"] for im in va["images"]})
        print(f"[train] copying {len(refs)} referenced images to "
              f"local disk {local_dir} ...", flush=True)
        t0 = time.time()
        os.makedirs(os.path.join(local_dir, "images"), exist_ok=True)
        for sub in ("additions", "miap_new", "crowd"):
            os.makedirs(os.path.join(local_dir, "images", sub),
                        exist_ok=True)
        shutil.copy(os.path.join(data_dir, "train.json"),
                    os.path.join(local_dir, "train.json"))
        shutil.copy(os.path.join(data_dir, "val.json"),
                    os.path.join(local_dir, "val.json"))
        src_root = os.path.join(data_dir, "images")
        dst_root = os.path.join(local_dir, "images")
        done = [0]

        def _one(fn):
            shutil.copyfile(os.path.join(src_root, fn),
                            os.path.join(dst_root, fn))
            done[0] += 1
            if done[0] % 20000 == 0:
                print(f"[train] local copy {done[0]}/{len(refs)}",
                      flush=True)

        with ThreadPoolExecutor(max_workers=32) as ex:
            list(ex.map(_one, refs))
        n = _count_images(dst_root)
        assert n == len(refs), \
            f"local copy count {n} != {len(refs)} referenced"
        print(f"[train] local copy done: {n} images in "
              f"{(time.time() - t0) / 60:.1f} min — "
              f"training from local disk", flush=True)
        return True
    except Exception as e:  # noqa: BLE001 - any failure -> Volume fallback
        print(f"[train] WARNING: local copy failed ({e}) — training "
              f"from the Volume (slower, ~1.57 s/step)", flush=True)
        return False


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
              secrets=[kaggle_secret], timeout=7200,
              cpu=2, memory=4096)
def stage_data_v5():
    import glob
    import shutil

    report_path = os.path.join(VOL, "staging_report_v5.json")
    if os.path.exists(report_path):
        with open(report_path) as f:
            prev = json.load(f)
        if prev.get("verified"):
            print("[stage] staging_report_v5.json already verified — "
                  "nothing to do (idempotent re-run)", flush=True)
            return prev

    print("[stage] FaceBlur v5 data staging — starting", flush=True)
    _check_code_v5()  # v4 code must already be on the Volume
    ds_root = os.path.join(VOL, "datasets")
    data_dir = os.path.join(VOL, "data-v5")
    img_root = os.path.join(data_dir, "images")
    # Clean any partial v5 staging (the v3 dir /data/data is NEVER
    # touched — only /data/data-v5 is rebuilt here).
    if os.path.exists(data_dir):
        shutil.rmtree(data_dir)
        print("[stage] removed partial /data/data-v5", flush=True)
    os.makedirs(ds_root, exist_ok=True)
    os.makedirs(img_root, exist_ok=True)

    # 1) downloads (skip any dataset that already verifies)
    for slug in DATASETS_V5:
        if _dataset_present(slug):
            print(f"[stage] {slug} already downloaded + verified",
                  flush=True)
            continue
        _kaggle_download(slug, os.path.join(ds_root, slug))
        _verify_download(slug)

    # 2) OID train images: COPY the flat jpgs already staged for v3
    #    (/data/data/images/ — 40,000 flat files; the WIDER event
    #    subdirs in the same dir are NOT copied).
    oid_src = os.path.join(VOL, "data", "images")
    assert os.path.isdir(oid_src), \
        "v3 staging missing: /data/data/images/ not found"
    flat = sorted(f for f in os.listdir(oid_src)
                  if f.lower().endswith((".jpg", ".jpeg", ".png"))
                  and os.path.isfile(os.path.join(oid_src, f)))
    print(f"[stage] copying {len(flat)} flat OID images ...", flush=True)
    assert len(flat) == 40000, \
        f"OID flat images: {len(flat)} != 40000"
    _copy_files_parallel(oid_src, img_root, flat, "OID")
    print("[stage] OID copy done: 40,000 images", flush=True)

    # 3) MIAP additions images: COPY the v3-staged subdir
    #    (/data/data/images/additions/ — 20,000).
    add_src = os.path.join(oid_src, "additions")
    add_dst = os.path.join(img_root, "additions")
    assert os.path.isdir(add_src), \
        "v3 staging missing: /data/data/images/additions/ not found"
    add_files = sorted(f for f in os.listdir(add_src)
                       if f.lower().endswith((".jpg", ".jpeg", ".png"))
                       and os.path.isfile(os.path.join(add_src, f)))
    assert len(add_files) == 20000, \
        f"additions files: {len(add_files)} != 20000"
    _copy_files_parallel(add_src, add_dst, add_files, "additions")
    n_add = _count_images(add_dst)
    assert n_add == 20000, f"additions images copied: {n_add} != 20000"
    print("[stage] additions copy done: 20,000 images", flush=True)

    # 4) fresh MIAP images (v4 person images, 4 zip parts) ->
    #    data-v5/images/miap_new/
    new_dir = os.path.join(ds_root, "faceblur-v4-person-images")
    new_parts = sorted(glob.glob(
        os.path.join(new_dir, "images.zip.part*")))
    assert len(new_parts) == 4, \
        f"expected 4 miap_new parts, found {len(new_parts)}"
    new_zip = os.path.join(VOL, "miap_new_tmp.zip")
    _cat_parts(new_parts, new_zip)
    new_zip_bytes = os.path.getsize(new_zip)
    assert new_zip_bytes == DATASETS_V5[
        "faceblur-v4-person-images"]["zip_bytes"], \
        f"miap_new zip {new_zip_bytes} B != 2292182869 B"
    print("[stage] miap_new zip size OK", flush=True)
    n_new = _extract_zip(new_zip, os.path.join(img_root, "miap_new"),
                         "fresh MIAP (miap_new)")
    assert n_new == 35322, \
        f"miap_new images staged: {n_new} != 35322"
    os.remove(new_zip)

    # 5) crowd images (v5, 3 zip parts, md5-checked) ->
    #    data-v5/images/crowd/
    crowd_dir = os.path.join(ds_root, "faceblur-v5-crowd-images")
    crowd_parts = sorted(glob.glob(
        os.path.join(crowd_dir, "images.zip.part*")))
    assert len(crowd_parts) == 3, \
        f"expected 3 crowd parts, found {len(crowd_parts)}"
    crowd_zip = os.path.join(VOL, "crowd_tmp.zip")
    md5 = _cat_parts(crowd_parts, crowd_zip)
    assert md5 == DATASETS_V5["faceblur-v5-crowd-images"]["zip_md5"], \
        f"crowd zip md5 {md5} != expected"
    print("[stage] crowd zip md5 OK", flush=True)
    n_crowd = _extract_zip(crowd_zip, os.path.join(img_root, "crowd"),
                           "v5 crowd")
    assert n_crowd == 18590, \
        f"crowd images staged: {n_crowd} != 18590"
    os.remove(crowd_zip)

    # 6) merge the v4 + v5-crowd train COCOs -> data-v5/train.json.
    #    v4 image ids kept (0..58738); crowd ids remapped
    #    (+58739). file_names source-routed (STRICT — the file must
    #    live under its source dir; no cross-mount fallback):
    #      oid -> <fn> (flat), miap -> additions/<fn>,
    #      miap_new -> miap_new/<fn>, crowd -> crowd/<fn>
    #    The v4 val.json (2,000) is copied with the same routing.
    v4_lab = os.path.join(ds_root, "faceblur-v4-person-upper-labels")
    v5_lab = os.path.join(ds_root, "faceblur-v5-crowd-labels")
    v4_train = _load_coco(os.path.join(v4_lab, "train.json"),
                          "v4 train")
    v4_val = _load_coco(os.path.join(v4_lab, "val.json"), "v4 val")
    v5_train = _load_coco(os.path.join(v5_lab, "train.json"),
                          "v5 crowd train")
    assert len(v4_train["images"]) == 58739, "v4 train images != 58739"
    assert len(v4_train["annotations"]) == 269761, \
        "v4 train boxes != 269761"
    assert len(v4_val["images"]) == VAL_IMAGES, "v4 val images != 2000"
    assert len(v4_val["annotations"]) == VAL_BOXES, \
        "v4 val boxes != 9024"
    assert len(v5_train["images"]) == 18590, \
        "v5 crowd train images != 18590"
    assert len(v5_train["annotations"]) == 161112, \
        "v5 crowd train boxes != 161112"

    def route(im, label):
        src = im.get("source")
        assert src in SOURCE_DIR, \
            f"{label}: image {im.get('file_name')} has unknown/missing " \
            f"source {src!r} — wrong labels file?"
        fn = os.path.basename(
            im["file_name"].lstrip("/").replace("\\", "/"))
        assert ".." not in fn, f"unsafe file_name: {fn}"
        sub = SOURCE_DIR[src]
        return f"{sub}/{fn}" if sub else fn

    n_v4_img = len(v4_train["images"])
    n_v4_ann = len(v4_train["annotations"])
    merged_images = []
    for im in v4_train["images"]:
        nim = dict(im)
        nim["file_name"] = route(im, "v4 train")
        merged_images.append(nim)
    id_map = {}
    for im in v5_train["images"]:
        nid = n_v4_img + im["id"]
        id_map[im["id"]] = nid
        nim = dict(im)
        nim["id"] = nid
        nim["file_name"] = route(im, "v5 crowd train")
        merged_images.append(nim)
    merged_anns = [dict(a) for a in v4_train["annotations"]]
    for a in v5_train["annotations"]:
        na = dict(a)
        na["image_id"] = id_map[a["image_id"]]
        na["id"] = n_v4_ann + a["id"]
        merged_anns.append(na)
    merged = {"images": merged_images, "annotations": merged_anns,
              "categories": v4_train.get(
                  "categories", [{"id": 1, "name": "person-upper"}])}
    assert len(merged_images) == MERGED_IMAGES, \
        f"merged images {len(merged_images)} != {MERGED_IMAGES}"
    assert len(merged_anns) == MERGED_BOXES, \
        f"merged boxes {len(merged_anns)} != {MERGED_BOXES}"
    fns = [im["file_name"] for im in merged_images]
    assert len(set(fns)) == len(fns), \
        "duplicate file_name after merge"
    print(f"[stage] MERGED train.json: {len(merged_images)} images "
          f"(58,739 v4 + 18,590 crowd), {len(merged_anns)} boxes "
          f"(269,761 v4 + 161,112 crowd)", flush=True)

    val_images = []
    for im in v4_val["images"]:
        nim = dict(im)
        nim["file_name"] = route(im, "v4 val")
        val_images.append(nim)
    val_coco = {"images": val_images,
                "annotations": v4_val["annotations"],
                "categories": v4_val.get(
                    "categories", [{"id": 1, "name": "person-upper"}])}

    # 7) FULL resolution check (not a sample): every merged train
    #    + val image must exist under its SOURCE-routed path.
    #    Train/val disjoint (leakage) assert.
    missing = _missing_parallel(
        img_root, [im["file_name"] for im in merged_images], "train")
    assert not missing, \
        f"train: {len(missing)} images missing under source paths " \
        f"(first 5: {missing[:5]})"
    missing_v = _missing_parallel(
        img_root, [im["file_name"] for im in val_images], "val")
    assert not missing_v, \
        f"val: {len(missing_v)} images missing under source paths " \
        f"(first 5: {missing_v[:5]})"
    train_fns = {im["file_name"] for im in merged_images}
    val_fns = {im["file_name"] for im in val_images}
    assert not (train_fns & val_fns), \
        f"train/val LEAKAGE: {len(train_fns & val_fns)} images in both"
    print(f"[stage] train/val disjoint: {len(train_fns)} train + "
          f"{len(val_fns)} val file_names, 0 overlap", flush=True)

    with open(os.path.join(data_dir, "train.json"), "w") as f:
        json.dump(merged, f)
    with open(os.path.join(data_dir, "val.json"), "w") as f:
        json.dump(val_coco, f)
    print("[stage] wrote data-v5/train.json + val.json", flush=True)

    # 8) delete the zip parts (all asserts passed; annotations +
    #    stats stay in /data/datasets/ for provenance).
    for slug in ("faceblur-v4-person-images",
                 "faceblur-v5-crowd-images"):
        for part in glob.glob(os.path.join(ds_root, slug,
                                           "images.zip.part*")):
            os.remove(part)
            print(f"[stage] deleted {part}", flush=True)

    report = {
        "verified": True,
        "train_images": MERGED_IMAGES,
        "train_boxes": MERGED_BOXES,
        "v4_train_images": 58739,
        "crowd_train_images": 18590,
        "val_images": VAL_IMAGES,
        "val_boxes": VAL_BOXES,
        "oid_images": 40000,
        "additions_images": 20000,
        "miap_new_images": n_new,
        "crowd_images": n_crowd,
        "crowd_zip_md5": md5,
        "data_dir": data_dir,
        "note": "v5 staging in /data/data-v5 (v3 staging under "
                "/data/data untouched); zip parts deleted after "
                "verification; annotations/stats kept under "
                "/data/datasets/",
    }
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    vol.commit()
    print("[stage] V5 STAGING COMPLETE — " + json.dumps(report, indent=2),
          flush=True)
    return report


# --- 2) GPU v5 training ---

@app.function(gpu="T4", image=gpu_image, volumes={VOL: vol},
              timeout=43200, cpu=4, memory=8192)
def v5_train(resume_epoch: int = 47, new_epochs: int = 8,
             ckpt_path: str = "/data/checkpoints/v4/best.pt",
             reset_lr: float = 3e-4):
    import shutil
    import threading

    assert new_epochs >= 1, "new_epochs must be >= 1"
    total_epochs = resume_epoch + 1 + new_epochs
    code_dir = os.path.join(VOL, "code")
    data_dir = os.path.join(VOL, "data-v5")
    ckpt_dir = os.path.join(VOL, "checkpoints", "v5")
    demo_dir = os.path.join(VOL, "v5", "demo")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(demo_dir, exist_ok=True)
    print(f"[train] v5: resume epoch {resume_epoch} + "
          f"{new_epochs} new epochs ({resume_epoch + 1}-"
          f"{total_epochs - 1}), total --epochs {total_epochs}",
          flush=True)
    _check_code_v5()

    # Staged v5 data must be verified (run stage-data-v5 first).
    report_path = os.path.join(VOL, "staging_report_v5.json")
    assert os.path.exists(report_path), \
        "missing staging_report_v5.json — run stage-data-v5 first"
    with open(report_path) as f:
        report = json.load(f)
    assert report.get("verified"), \
        "staging_report_v5.json says NOT verified — re-run stage-data-v5"
    for fn in ("train.json", "val.json"):
        assert os.path.exists(os.path.join(data_dir, fn)), \
            f"missing {data_dir}/{fn} — run stage-data-v5 first"
    print("[check] staged v5 data verified "
          f"({report['train_images']} train / "
          f"{report['val_images']} val)", flush=True)

    # Resume wiring (same as the Kaggle builder): copy the v4
    # best.pt into the ckpt dir AS checkpoint_ep47.pt so
    # train.py's auto-resume (latest_checkpoint) picks it up.
    assert os.path.exists(ckpt_path), \
        f"resume checkpoint not found: {ckpt_path} — the coordinator " \
        "must upload v4 best.pt to the Volume first " \
        "(`modal volume put faceblur-v3 <local-best.pt> " \
        "checkpoints/v4/best.pt --profile aorigoon`)"
    import torch
    st = torch.load(ckpt_path, map_location="cpu")
    print(f"[train] resume ckpt: epoch {st['epoch']}, "
          f"best_map {st.get('best_map')}, "
          f"{os.path.getsize(ckpt_path)} B", flush=True)
    assert st["epoch"] == resume_epoch, \
        (f"resume ckpt epoch is {st['epoch']}, not {resume_epoch} "
         "(wrong --resume-epoch? v4 best.pt is ep47)")
    assert abs(st.get("best_map", 0) - 0.5306) < 1e-3, \
        f"resume ckpt best_map is {st.get('best_map')}, not ~0.5306"
    print(f"[train] resume scheduler step "
          f"{st['scheduler_state']['last_epoch']} (discarded — "
          f"v5 uses --reset-scheduler; the 0.5306 best_map is "
          f"discarded too — --reset-best-map)", flush=True)
    resume_target = os.path.join(
        ckpt_dir, f"checkpoint_ep{resume_epoch}.pt")
    shutil.copy(ckpt_path, resume_target)
    print(f"[train] resume wiring OK — train.py will resume at "
          f"epoch {resume_epoch + 1}", flush=True)

    # LR + time plan (reset schedule: fresh cosine reset_lr -> ~0).
    spe = MERGED_IMAGES // 32  # train.py: batch 32, drop_last
    new_steps = spe * new_epochs
    print(f"[train] LR plan (RESET, used): fresh cosine "
          f"{reset_lr:.0e} -> ~0 over {new_epochs} epochs x {spe} "
          f"steps = {new_steps} steps, warmup 1000 steps", flush=True)
    print(f"[train] time estimate: {new_steps} steps x 0.63 s/step "
          f"= {new_steps * 0.63 / 3600:.1f}h train (measured v2/v4 "
          f"rate; Volume I/O may add time — watch the first epochs)",
          flush=True)
    eval_epochs = [e for e in range(resume_epoch + 1, total_epochs)
                   if (e + 1) % 5 == 0 or e == total_epochs - 1]
    print(f"[train] val evals (best.pt chances) at epochs: "
          f"{eval_epochs}", flush=True)

    # Data location: prefer a LOCAL-disk copy (the Volume's read
    # latency made the first run 1.57 s/step vs 0.63 on Kaggle
    # local disk). Falls back to the Volume on any problem.
    local_data = "/tmp/data-v5-local"
    train_data_dir = (local_data if _stage_local_copy(data_dir,
                                                      local_data)
                      else data_dir)
    print(f"[train] data dir: {train_data_dir}", flush=True)

    stop = threading.Event()
    committer = threading.Thread(target=_commit_loop, args=(stop,),
                                 daemon=True)
    committer.start()
    try:
        # Per-epoch loss lines stream to the logs via _run(); the
        # coordinator STOPS the run if loss is NaN in the first
        # epochs (train.py's loss guard aborts after 10 non-finite
        # losses, but an early human stop saves GPU hours).
        # CRITICAL flags: --reset-best-map (the resumed 0.5306 bar
        # must not block best.pt — the v3-stage-1 failure) and
        # --reset-scheduler --reset-lr 3e-4 (fresh cosine over the
        # NEW epochs only; the resumed schedule ended at LR 0).
        _run(["python", "train.py",
              "--data-dir", train_data_dir,
              "--ckpt-dir", ckpt_dir,
              "--demo-dir", demo_dir,
              "--device", "cuda", "--no-embed",
              "--epochs", str(total_epochs),
              "--img-size", "384", "--batch-size", "32",
              "--lr", "1e-3", "--train-subset", "0",
              "--val-subset", "500",
              "--center-radius", "1.5", "--ctr-weight", "1.5",
              "--reset-scheduler", "--reset-lr", str(reset_lr),
              "--reset-best-map"],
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
    print("[train] V5 TRAINING COMPLETE — "
          + json.dumps({k: v for k, v in summary.items()
                        if k != "history"}, indent=2), flush=True)
    return summary


# --- local entrypoint: dispatch to the two functions ---

@app.local_entrypoint()
def main(cmd: str = "stage-data-v5",
         resume_epoch: int = 47,
         new_epochs: int = 8,
         ckpt_path: str = "/data/checkpoints/v4/best.pt",
         reset_lr: float = 3e-4):
    if cmd == "stage-data-v5":
        print(json.dumps(stage_data_v5.remote(), indent=2))
    elif cmd == "train-v5":
        if resume_epoch <= 0:
            raise SystemExit(
                "train-v5 needs --resume-epoch <v4 BEST epoch> (47, "
                "from v4's history.json / best.pt)")
        # .spawn(), NOT .remote(): the call must survive the local
        # client dying. The first relaunch (07:45 UTC) used .remote()
        # with `modal run -d` and was CANCELLED at 07:48:39, ~2 min
        # after a VM restart killed the local client — `-d` keeps
        # the APP alive but does NOT protect an in-flight .remote()
        # call. .spawn() detaches the call itself; the local
        # entrypoint returns immediately and the training runs to
        # completion on Modal regardless of VM restarts. Monitor
        # with `modal app logs <app-id>`; the summary is printed
        # to the logs and history.json lands on the Volume.
        call = v5_train.spawn(
            resume_epoch=resume_epoch, new_epochs=new_epochs,
            ckpt_path=ckpt_path, reset_lr=reset_lr)
        print(f"spawned v5_train, call id: {call.object_id}")
    else:
        raise SystemExit(
            f"unknown --cmd {cmd!r} (want stage-data-v5|train-v5)")
