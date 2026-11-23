#!/usr/bin/env python3
"""v5 crowd images: re-zip ONLY the v2.0-kept images (LOCAL).

The C2 kernel zip holds the 19,442 v1.1-kept images; rule v2.0 keeps a
SUBSET of those (smaller boxes -> more degenerate drops). This script
zips exactly the images listed in data/v5-crowd/final/kept_ids.txt
from the local download (data/v5-crowd/images/), verifies the archive,
and splits it into <=600MB parts for the Kaggle dataset upload
(single-file upload of a >1GB zip fails — same pattern as v4).

Outputs (data/v5-crowd/images-upload/):
  images.zip                full archive (deleted after parts verified)
  images.zip.part00...      <=600,000,000 B parts
  zip_stats.json            entry count, bytes, md5 of reassembled zip
"""
import hashlib
import json
import os
import subprocess
import time
import zipfile

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data")
V5 = os.path.join(DATA, "v5-crowd")
IMG_DIR = os.path.join(V5, "images")
OUT_DIR = os.path.join(V5, "images-upload")
os.makedirs(OUT_DIR, exist_ok=True)

PART_BYTES = 600_000_000


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    t0 = time.time()
    with open(os.path.join(V5, "final", "kept_ids.txt")) as f:
        ids = [ln.strip() for ln in f if ln.strip()]
    log(f"kept IDs: {len(ids)}")
    missing = [i for i in ids
               if not os.path.exists(os.path.join(IMG_DIR, f"{i}.jpg"))]
    assert not missing, f"missing image files: {missing[:5]}"

    zip_path = os.path.join(OUT_DIR, "images.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED) as zf:
        for i, iid in enumerate(sorted(ids)):
            zf.write(os.path.join(IMG_DIR, f"{iid}.jpg"),
                     arcname=f"{iid}.jpg")
            if (i + 1) % 5000 == 0:
                log(f"  zipped {i + 1}/{len(ids)} ({time.time()-t0:.0f}s)")
    log(f"zip written: {os.path.getsize(zip_path)/1e9:.2f} GB")

    with zipfile.ZipFile(zip_path) as zf:
        entries = zf.namelist()
        bad = zf.testzip()
    log(f"zip entries: {len(entries)}, testzip bad: {bad}")
    assert len(entries) == len(ids) and bad is None, "zip verify FAILED"
    assert set(entries) == {f"{i}.jpg" for i in ids}, "entry mismatch"

    md5 = hashlib.md5()
    with open(zip_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            md5.update(chunk)
    orig_md5 = md5.hexdigest()

    # split into <=600MB parts
    r = subprocess.run(["split", "-b", str(PART_BYTES), "-d",
                        "--suffix-length=2", zip_path,
                        os.path.join(OUT_DIR, "images.zip.part")],
                       capture_output=True, text=True)
    assert r.returncode == 0, f"split failed: {r.stderr}"
    parts = sorted(fn for fn in os.listdir(OUT_DIR)
                   if fn.startswith("images.zip.part"))
    part_bytes = [os.path.getsize(os.path.join(OUT_DIR, p)) for p in parts]
    log(f"parts: {len(parts)}, sizes {part_bytes}")
    assert sum(part_bytes) == os.path.getsize(zip_path), "part size mismatch"

    # verify reassembly: cat parts -> md5 must match original
    cat = subprocess.run("cat " + " ".join(
        os.path.join(OUT_DIR, p) for p in parts) + " | md5sum",
        shell=True, capture_output=True, text=True)
    re_md5 = cat.stdout.split()[0]
    log(f"reassembled md5: {re_md5} (orig {orig_md5})")
    assert re_md5 == orig_md5, "reassembly md5 MISMATCH"

    os.remove(zip_path)
    log("removed full images.zip (parts verified)")

    stats = {
        "images_zipped": len(entries),
        "images_zip_bytes": sum(part_bytes),
        "images_zip_md5": orig_md5,
        "parts": len(parts),
        "part_bytes": part_bytes,
        "part_size_limit": PART_BYTES,
        "zip_testzip_bad": bad,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(OUT_DIR, "zip_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    log(f"DONE: {len(entries)} images, {len(parts)} parts, "
        f"{sum(part_bytes)/1e9:.2f} GB ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
