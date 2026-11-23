#!/usr/bin/env python3
"""v5 eye-check: render upper-part boxes on a stratified sample of the
crowd dataset.

Reads data/v5-crowd/final/train.json, downloads the selected images from
the S3 mirror (same resize as the datasets: max dim 640, LANCZOS), and
draws:
  red thick  = v5 upper-part box (the label)
  blue thin  = source person box
  green thin = OID Human-face box (reference only, not a label)
Face boxes: v1 annotations.json for oid-source images; OID CSV extract
(data/v5-crowd/render_faces.json, made by v5_extract_faces.py) for
crowd-source images.
Output: data/v5-eye-check/<stratum>_<oid>.jpg + manifest.json
"""
import io
import json
import os
import random
import time

import requests
from PIL import Image, ImageDraw, ImageFont

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data")
LABELS = os.environ.get("V5_LABELS_DIR",
                        os.path.join(DATA, "v5-crowd", "final"))
OUT = os.environ.get("V5_EYECHECK_OUT", os.path.join(DATA, "v5-eye-check"))
S3_BASE = "https://open-images-dataset.s3.amazonaws.com"
MAX_DIM = 640
SEED = 44


def load_faces():
    """oid_id -> list of face boxes (px, in resized coords)."""
    faces = {}
    path = os.path.join(DATA, "oid-face-train", "annotations.json")
    with open(path, encoding="utf-8") as f:
        coco = json.load(f)
    id_to_oid = {im["id"]: im.get("oid_image_id") or
                 im["file_name"].rsplit(".", 1)[0]
                 for im in coco["images"]}
    for ann in coco["annotations"]:
        oid = id_to_oid.get(ann["image_id"])
        if oid:
            faces.setdefault(oid, []).append(ann["bbox"])
    ext = os.path.join(DATA, "v5-crowd", "render_faces.json")
    if os.path.exists(ext):
        with open(ext, encoding="utf-8") as f:
            extra = json.load(f)
        for oid, boxes in extra.items():
            faces.setdefault(oid, []).extend(boxes)
    return faces


def load_labels():
    items = []
    path = os.path.join(LABELS, "train.json")
    with open(path, encoding="utf-8") as f:
        coco = json.load(f)
    by_img = {}
    for im in coco["images"]:
        by_img[im["id"]] = {
            "oid": im["oid_image_id"], "file_name": im["file_name"],
            "w": im["width"], "h": im["height"],
            "source": im["source"], "anns": []}
    for ann in coco["annotations"]:
        by_img[ann["image_id"]]["anns"].append(ann)
    items.extend(by_img.values())
    return items


def select(items):
    """Stratified selection, crowd-heavy (this IS the crowd dataset)."""
    rng = random.Random(SEED)
    picked = {}  # oid -> stratum

    def take(cands, n, stratum):
        rng.shuffle(cands)
        for it in cands:
            if len([s for s in picked.values() if s == stratum]) >= n:
                break
            if it["oid"] not in picked:
                picked[it["oid"]] = stratum

    def person_h_frac(it):
        return max(a["person_bbox"][3] / it["h"] for a in it["anns"])

    crowd = [it for it in items if len(it["anns"]) >= 8]
    group = [it for it in items
             if any(a["is_group"] for a in it["anns"])]
    occluded = [it for it in items
                if any(a["is_occluded"] for a in it["anns"])]
    small = [it for it in items
             if it["anns"] and
             sorted(a["bbox"][3] for a in it["anns"])[len(it["anns"]) // 2] < 60]
    waistup = [it for it in items
               if any(a["is_truncated"] for a in it["anns"])
               and 0.3 < person_h_frac(it) < 0.75]
    fullbody = [it for it in items
                if person_h_frac(it) > 0.7
                and all(not a["is_truncated"] for a in it["anns"])]
    anchored = [it for it in items
                if any(a["face_anchored"] for a in it["anns"])]

    take(crowd, 6, "crowd")
    take(group, 4, "group")
    take(occluded, 4, "occluded")
    take(small, 4, "small")
    take(waistup, 4, "waistup")
    take(fullbody, 2, "fullbody")
    take(anchored, 3, "anchored")
    rest = [it for it in items if it["oid"] not in picked]
    take(rest, 3, "random")
    by_oid = {it["oid"]: it for it in items}
    return [(oid, stratum, by_oid[oid]) for oid, stratum in picked.items()]


def fetch_image(oid, sess):
    url = f"{S3_BASE}/train/{oid}.jpg"
    for attempt in range(3):
        try:
            r = sess.get(url, timeout=(10, 30))
            if r.status_code != 200:
                return None
            img = Image.open(io.BytesIO(r.content))
            img.load()
            img = img.convert("RGB")
            w, h = img.size
            scale = min(1.0, MAX_DIM / max(w, h))
            if scale < 1.0:
                img = img.resize((max(1, int(w * scale)),
                                  max(1, int(h * scale))), Image.LANCZOS)
            return img
        except Exception:
            time.sleep(2)
    return None


def render(img, item, faces):
    d = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 13)
    except OSError:
        font = ImageFont.load_default()
    for (x, y, w, h) in faces:
        d.rectangle([x, y, x + w, y + h], outline=(0, 200, 0), width=1)
    for i, ann in enumerate(item["anns"]):
        px, py, pw, ph = ann["person_bbox"]
        d.rectangle([px, py, px + pw, py + ph], outline=(40, 120, 255), width=1)
        x, y, bw, bh = ann["bbox"]
        d.rectangle([x, y, x + bw, y + bh], outline=(255, 0, 0), width=3)
        d.text((x + 2, y + 2), str(i), fill=(255, 0, 0), font=font)
    return img


def main():
    os.makedirs(OUT, exist_ok=True)
    faces = load_faces()
    items = load_labels()
    print(f"loaded {len(items)} labeled images, "
          f"{sum(len(it['anns']) for it in items)} upper boxes")
    sel = select(items)
    print(f"selected {len(sel)} renders")
    sess = requests.Session()
    manifest = []
    n_boxes = 0
    for oid, stratum, item in sorted(sel, key=lambda t: (t[1], t[0])):
        img = fetch_image(oid, sess)
        if img is None:
            print(f"  SKIP {oid} ({stratum}): download failed")
            continue
        if img.size != (item["w"], item["h"]):
            print(f"  WARN {oid}: size {img.size} != label "
                  f"({item['w']}, {item['h']}) — coords may misalign")
        img = render(img, item, faces.get(oid, []))
        fn = f"{stratum}_{oid}.jpg"
        img.save(os.path.join(OUT, fn), "JPEG", quality=90)
        n_boxes += len(item["anns"])
        manifest.append({
            "file": fn, "oid": oid, "stratum": stratum,
            "source": item["source"],
            "size": [item["w"], item["h"]],
            "n_upper_boxes": len(item["anns"]),
            "n_face_boxes": len(faces.get(oid, [])),
            "n_truncated": sum(a["is_truncated"] for a in item["anns"]),
            "n_occluded": sum(a["is_occluded"] for a in item["anns"]),
            "n_group": sum(a["is_group"] for a in item["anns"]),
            "n_face_anchored": sum(a["face_anchored"] for a in item["anns"]),
        })
        print(f"  {fn}: {len(item['anns'])} upper boxes "
              f"({item['source']})")
    with open(os.path.join(OUT, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"DONE: {len(manifest)} renders, {n_boxes} upper boxes total "
          f"in {OUT}")


if __name__ == "__main__":
    main()
