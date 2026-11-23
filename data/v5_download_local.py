#!/usr/bin/env python3
"""v5 crowd: download ALL candidates locally from the S3 mirror.

Why local (not the C2 kernel zip): the Kaggle ListKernelSessionOutput
endpoint 429'd when fetching C1 outputs (hard-stop rule: no retries),
so the kernel-produced images/labels are unreachable until the rate
limit resets. The S3 mirror is public, so the same images can be
fetched directly — same source, same resize (max dim 640, JPEG q85,
LANCZOS) as the kernel, giving identical dimensions and equivalent
bytes. This also yields the image dims the v2.0 labeling needs
(the v1.1 new_labels.json with dims is stuck behind the same 429).

Resume-safe: skips files already present (dims re-read from disk).
Output: data/v5-crowd/images/<id>.jpg + data/v5-crowd/dims.json
({oid_id: [w, h]} for successfully downloaded images).
"""
import io
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from PIL import Image

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data")
V5 = os.path.join(DATA, "v5-crowd")
IMG_DIR = os.path.join(V5, "images")
os.makedirs(IMG_DIR, exist_ok=True)

MAX_DIM = 640
JPEG_QUALITY = 85
WORKERS = int(os.environ.get("V5_DL_WORKERS", "20"))
S3_BASE = "https://open-images-dataset.s3.amazonaws.com"

_thread_local = threading.local()


def get_session():
    sess = getattr(_thread_local, "session", None)
    if sess is None:
        sess = requests.Session()
        adapter = requests.adapters.HTTPAdapter(
            pool_connections=WORKERS, pool_maxsize=WORKERS, max_retries=1)
        sess.mount("https://", adapter)
        _thread_local.session = sess
    return sess


def fetch_and_save(image_id):
    dest = os.path.join(IMG_DIR, f"{image_id}.jpg")
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        try:
            with Image.open(dest) as img:
                return image_id, img.size[0], img.size[1]
        except Exception:
            pass
    url = f"{S3_BASE}/train/{image_id}.jpg"
    sess = get_session()
    for attempt in range(3):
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
            if attempt < 2:
                time.sleep(1)
                continue
            return image_id, None, None
    return image_id, None, None


def main():
    t0 = time.time()
    with open(os.path.join(V5, "candidates.json")) as f:
        cands = json.load(f)["candidates"]
    ids = sorted(c["id"] for c in cands)
    print(f"candidates: {len(ids)}", flush=True)
    dims = {}
    failed = []
    done = 0
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = {ex.submit(fetch_and_save, iid): iid for iid in ids}
        for fut in as_completed(futs):
            iid, w, h = fut.result()
            done += 1
            if w is None:
                failed.append(iid)
            else:
                dims[iid] = [w, h]
            if done % 2000 == 0:
                print(f"  {done}/{len(ids)} ok={len(dims)} "
                      f"failed={len(failed)} ({time.time()-t0:.0f}s)",
                      flush=True)
    with open(os.path.join(V5, "dims.json"), "w") as f:
        json.dump(dims, f)
    total_bytes = sum(os.path.getsize(os.path.join(IMG_DIR, fn))
                      for fn in os.listdir(IMG_DIR))
    print(f"DONE: ok={len(dims)} failed={len(failed)} "
          f"{total_bytes/1e9:.2f} GB in {time.time()-t0:.0f}s")
    if failed:
        print(f"failed IDs ({len(failed)}): {failed[:20]}")
        with open(os.path.join(V5, "download_failed.json"), "w") as f:
            json.dump(failed, f)


if __name__ == "__main__":
    main()
