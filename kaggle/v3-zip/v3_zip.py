#!/usr/bin/env python3
"""Zip the v3 data-additions kernel output into a single archive.

Input: the completed kernel zainislamicstudio/faceblur-v3-data-additions-prep
(attached via kernel_sources) — its /kaggle/working output is mounted
read-only under /kaggle/input/faceblur-v3-data-additions-prep/.

Why: `kaggle kernels output` downloads files one by one (~1 file/s),
which would take ~5.5 h for 20k images. One zip downloads as a single file.

Output (/kaggle/working/faceblur-v3-data-additions/):
  images.zip         all <image_id>.jpg at zip root (ZIP_STORED, JPEGs
                     don't compress), 20k entries
  annotations.json   COCO format (copied from input)
  stats.json         measured counts (copied from input)
  image_list.txt     OID image IDs (copied from input)
  zip_stats.json     zip verification (entry count, bytes, CRC check)

Consumer: mkdir images && unzip -q images.zip -d images
(annotations.json file_name is "<image_id>.jpg", relative to images/).
"""
import json
import os
import shutil
import time
import zipfile

INPUT_ROOT = "/kaggle/input"
OUT_DIR = "/kaggle/working/faceblur-v3-data-additions"
os.makedirs(OUT_DIR, exist_ok=True)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def find_input_dir():
    """Locate the dir holding stats.json under /kaggle/input."""
    for root, _dirs, files in os.walk(INPUT_ROOT):
        if "stats.json" in files and "annotations.json" in files:
            return root
    raise SystemExit(f"OID train output not found under {INPUT_ROOT}")


def main():
    t0 = time.time()
    src = find_input_dir()
    log(f"input dir: {src}")
    with open(os.path.join(src, "stats.json")) as f:
        stats = json.load(f)
    log(f"input stats: {stats}")

    img_dir = os.path.join(src, "images")
    names = sorted(fn for fn in os.listdir(img_dir)
                   if fn.lower().endswith(".jpg"))
    log(f"images found: {len(names)}")
    if len(names) != stats["images"]:
        raise SystemExit(f"image count mismatch: dir={len(names)} "
                         f"stats={stats['images']}")

    zip_path = os.path.join(OUT_DIR, "images.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED) as zf:
        for i, fn in enumerate(names):
            zf.write(os.path.join(img_dir, fn), arcname=fn)
            if (i + 1) % 10000 == 0:
                log(f"  zipped {i + 1}/{len(names)} "
                    f"({time.time() - t0:.0f}s)")

    for fn in ("annotations.json", "stats.json", "image_list.txt"):
        shutil.copy2(os.path.join(src, fn), os.path.join(OUT_DIR, fn))

    # verify: entry count + CRC check of the whole archive
    with zipfile.ZipFile(zip_path) as zf:
        entries = zf.namelist()
        bad = zf.testzip()
    log(f"zip entries: {len(entries)}, testzip bad file: {bad}")
    if len(entries) != len(names) or bad is not None:
        raise SystemExit("zip verification FAILED")

    zip_stats = {
        "images_zipped": len(entries),
        "images_zip_bytes": os.path.getsize(zip_path),
        "zip_testzip_bad": bad,
        "annotations_bytes": os.path.getsize(
            os.path.join(OUT_DIR, "annotations.json")),
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(OUT_DIR, "zip_stats.json"), "w") as f:
        json.dump(zip_stats, f, indent=2)
    log(f"DONE: {len(entries)} images in "
        f"{os.path.getsize(zip_path) / 1e9:.2f} GB zip, "
        f"{time.time() - t0:.0f}s total")


if __name__ == "__main__":
    main()
