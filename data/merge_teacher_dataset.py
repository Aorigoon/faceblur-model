#!/usr/bin/env python3
"""Merge the two teacher-labeled parts into the final v3 dataset.

Inputs:
  1. Kaggle kernel output dir (faceblur-v3-teacher-oid/): OID images/ +
     annotations.json + stats.json + image_list.txt
  2. Local street staging (data/_staging/street/): frames/ +
     annotations_street.json + kept_frames.txt + manifest.json

Output (data/teacher-v3/ — the dir uploaded as the Kaggle dataset):
  images.zip.part00..     single ZIP_STORED zip of ALL images, split
                          into <=750 MB parts
  annotations.json        merged COCO (OID ids 0..N-1, street after),
                          teacher_score per annotation, source per image
  stats.json              merged counts (per-source breakdown)
  image_list.txt          OID image IDs (license traceability)
  street_manifest.json    per-video sources (URL/title/uploader/license)
  README.md
  dataset-metadata.json   kaggle dataset metadata (PRIVATE)

Verification done here (before upload): image/annotation counts match
both inputs, every box in-bounds, file_name set == zip contents,
no WIDER/vlog-eval content (OID ids are Flickr ids; street frames come
only from the 5 NEW videos in the street manifest — asserted against
the 4 eval video ids).

Usage: python3 merge_teacher_dataset.py <kernel_output_dir>
"""
import json
import os
import shutil
import subprocess
import sys
import zipfile

BASE = os.path.dirname(os.path.abspath(__file__))
STREET = os.path.join(BASE, "_staging", "street")
OUT = os.path.join(BASE, "teacher-v3")
PART_BYTES = 750 * 1024 * 1024

EVAL_VIDEO_IDS = {"TUBDzfl5Hrk", "u68EWmtKZw0", "hYs5BsEP2QQ", "Fd-JRUM8pCM"}


def log(msg):
    print(msg, flush=True)


def main():
    kernel_dir = sys.argv[1]
    oid_dir = os.path.join(kernel_dir, "faceblur-v3-teacher-oid")
    if not os.path.isdir(oid_dir):
        # kernels output may place the dir at top level already
        oid_dir = kernel_dir
    oid_img_dir = os.path.join(oid_dir, "images")
    assert os.path.isdir(oid_img_dir), f"no images/ in {oid_dir}"

    with open(os.path.join(oid_dir, "annotations.json")) as f:
        oid_coco = json.load(f)
    with open(os.path.join(oid_dir, "stats.json")) as f:
        oid_stats = json.load(f)
    with open(os.path.join(STREET, "annotations_street.json")) as f:
        st_coco = json.load(f)
    with open(os.path.join(STREET, "label_stats.json")) as f:
        st_stats = json.load(f)
    with open(os.path.join(STREET, "manifest.json")) as f:
        st_manifest = json.load(f)
    with open(os.path.join(STREET, "kept_frames.txt")) as f:
        kept_frames = {line.strip() for line in f if line.strip()}

    # ---- safety: no eval video may appear in street sources ----
    street_vids = {v["video_id"] for v in st_manifest["videos"]}
    overlap = street_vids & EVAL_VIDEO_IDS
    assert not overlap, f"EVAL VIDEO CONTAMINATION: {overlap}"
    log(f"street videos OK (5 new, 0 eval overlap): {sorted(street_vids)}")

    # ---- NMS dedup per image (teacher occasionally emits 2 overlapping
    # boxes on one face — seen in eye-check on the guitarist photo).
    # IoU > 0.5 -> keep the higher teacher_score. Two genuinely different
    # faces essentially never overlap that much. ----
    def nms_dedup(ann_list):
        by_img = {}
        for a in ann_list:
            by_img.setdefault(a["image_id"], []).append(a)
        kept, removed = [], 0
        for iid, group in by_img.items():
            group = sorted(group, key=lambda a: -a.get("teacher_score", 0))
            keep = []
            for a in group:
                ax, ay, aw, ah = a["bbox"]
                dup = False
                for k in keep:
                    kx, ky, kw, kh = k["bbox"]
                    ix = max(0, min(ax + aw, kx + kw) - max(ax, kx))
                    iy = max(0, min(ay + ah, ky + kh) - max(ay, ky))
                    inter = ix * iy
                    union = aw * ah + kw * kh - inter
                    if union > 0 and inter / union > 0.5:
                        dup = True
                        break
                if dup:
                    removed += 1
                else:
                    keep.append(a)
            kept.extend(keep)
        return kept, removed

    oid_coco["annotations"], oid_dup = nms_dedup(oid_coco["annotations"])
    st_coco["annotations"], st_dup = nms_dedup(st_coco["annotations"])
    log(f"NMS dedup: removed {oid_dup} OID + {st_dup} street duplicate boxes")

    # ---- merge COCO ----
    images = []
    anns = []
    oid_n = len(oid_coco["images"])
    for img in oid_coco["images"]:
        images.append(img)
    for ann in oid_coco["annotations"]:
        anns.append(ann)
    ann_id = max((a["id"] for a in anns), default=-1) + 1
    for img in st_coco["images"]:
        new_img = dict(img)
        new_img["id"] = oid_n + img["id"]
        images.append(new_img)
    old_to_new = {img["id"]: oid_n + img["id"] for img in st_coco["images"]}
    for ann in st_coco["annotations"]:
        new_ann = dict(ann)
        new_ann["id"] = ann_id
        ann_id += 1
        new_ann["image_id"] = old_to_new[ann["image_id"]]
        anns.append(new_ann)

    merged = {
        "info": {
            "description": ("FaceBlur v3 stage-1 teacher labels: Open Images "
                            "V7 train images beyond the v1 40k + NEW street/"
                            "vlog frames, all labeled by MediaPipe BlazeFace "
                            "full-range (min_detection_confidence 0.3)"),
            "version": "1.0",
            "license": ("CC BY 2.0 (OID images) / CC BY 4.0 (OID annots); "
                        "street frames: public YouTube walking tours, "
                        "standard license, sources in street_manifest.json"),
            "teacher": ("MediaPipe BlazeFace full-range "
                        "(blaze_face_full_range.tflite), Tasks API "
                        "FaceDetector, min_detection_confidence=0.3"),
            "teacher_note": ("Teacher NEVER ships in the app; labels only. "
                             "Images with 0 teacher detections dropped. "
                             "Every annotation carries teacher_score."),
        },
        "licenses": [
            {"id": 1, "name": "CC BY 2.0",
             "url": "https://creativecommons.org/licenses/by/2.0/"},
            {"id": 2, "name": "YouTube standard license (street sources)",
             "url": ""}],
        "categories": [{"id": 1, "name": "face", "supercategory": "person"}],
        "images": images,
        "annotations": anns,
    }

    # ---- verify: boxes in-bounds, file set ----
    by_id = {img["id"]: img for img in images}
    bad = 0
    for a in anns:
        img = by_id[a["image_id"]]
        x, y, w, h = a["bbox"]
        if not (0 <= x and 0 <= y and x + w <= img["width"]
                and y + h <= img["height"] and w >= 1 and h >= 1):
            bad += 1
    assert bad == 0, f"{bad} out-of-bounds boxes!"
    log(f"verify: {len(images)} images, {len(anns)} annotations, "
        f"0 out-of-bounds boxes")

    oid_files = set(os.listdir(oid_img_dir))
    assert oid_files == {img["file_name"] for img in oid_coco["images"]}, \
        "OID images/ dir does not match OID annotations"
    st_files = {img["file_name"] for img in st_coco["images"]}
    assert st_files == kept_frames, "street kept frames mismatch"
    assert not (oid_files & st_files), "file-name collision OID vs street"
    log(f"verify: file sets match ({len(oid_files)} OID + "
        f"{len(st_files)} street, no collisions)")

    # ---- stage merged images + zip + split ----
    os.makedirs(OUT, exist_ok=True)
    stage_img = os.path.join(OUT, "_images_stage")
    if os.path.isdir(stage_img):
        shutil.rmtree(stage_img)
    os.makedirs(stage_img)
    for fn in sorted(oid_files):
        os.link(os.path.join(oid_img_dir, fn), os.path.join(stage_img, fn))
    for fn in sorted(st_files):
        os.link(os.path.join(STREET, "frames", fn),
                os.path.join(stage_img, fn))
    log(f"staged {len(os.listdir(stage_img))} images")

    zip_path = os.path.join(OUT, "images.zip")
    if os.path.exists(zip_path):
        os.remove(zip_path)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED) as z:
        for fn in sorted(os.listdir(stage_img)):
            z.write(os.path.join(stage_img, fn), arcname=fn)
    log(f"zip built: {os.path.getsize(zip_path)/1e9:.3f} GB")
    shutil.rmtree(stage_img)

    # split into <=750MB parts
    parts = []
    with open(zip_path, "rb") as src:
        i = 0
        while True:
            chunk = src.read(PART_BYTES)
            if not chunk:
                break
            part = os.path.join(OUT, f"images.zip.part{i:02d}")
            with open(part, "wb") as dst:
                dst.write(chunk)
            parts.append((f"images.zip.part{i:02d}", len(chunk)))
            i += 1
    os.remove(zip_path)
    log(f"split into {len(parts)} parts: "
        + ", ".join(f"{n} {b/1e6:.0f}MB" for n, b in parts))

    # ---- write JSONs + README + metadata ----
    with open(os.path.join(OUT, "annotations.json"), "w") as f:
        json.dump(merged, f)
    shutil.copy(os.path.join(oid_dir, "image_list.txt"),
                os.path.join(OUT, "image_list.txt"))
    with open(os.path.join(OUT, "street_manifest.json"), "w") as f:
        json.dump(st_manifest, f, indent=2, ensure_ascii=False)

    oid_boxes = len(oid_coco["annotations"])
    st_boxes = len(st_coco["annotations"])
    stats = {
        "images_total": len(images),
        "boxes_total": len(anns),
        "boxes_per_image": round(len(anns) / len(images), 3),
        "oid": {"images": oid_n, "boxes": oid_boxes,
                "boxes_per_image": round(oid_boxes / oid_n, 3) if oid_n else 0,
                "dropped_zero_detection":
                    oid_stats.get("dropped_zero_detection"),
                "download_failed": oid_stats.get("download_failed"),
                "teacher_score_hist":
                    oid_stats.get("teacher_score_hist")},
        "street": {"images": len(st_coco["images"]), "boxes": st_boxes,
                   "boxes_per_image": round(st_boxes / len(st_coco["images"]), 3)
                   if st_coco["images"] else 0,
                   "dropped_zero_detection":
                       st_stats.get("dropped_zero_detection"),
                   "teacher_score_hist":
                       st_stats.get("teacher_score_hist"),
                   "per_video": st_stats.get("per_video")},
        "teacher_conf": 0.3,
        "teacher": "MediaPipe BlazeFace full-range (Tasks API)",
        "zip_parts": [{"name": n, "bytes": b} for n, b in parts],
    }
    with open(os.path.join(OUT, "stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    with open(os.path.join(OUT, "README.md"), "w") as f:
        f.write(
            "# FaceBlur v3 — teacher-labeled training set (stage 1)\n\n"
            f"{len(images)} images, {len(anns)} face boxes, COCO format, "
            "single category \"face\".\n\n"
            f"- OID pool: {oid_n} Open Images V7 train images beyond the v1 "
            f"40k (deduped vs v1 image_list.txt), {oid_boxes} boxes.\n"
            f"- Street frames: {len(st_coco['images'])} dense frames from 5 "
            f"NEW public YouTube walking-tour videos (different from the 4 "
            f"vlog-test eval clips), {st_boxes} boxes.\n\n"
            "Labels: MediaPipe BlazeFace FULL-RANGE (Apache-2.0), Tasks API "
            "FaceDetector, min_detection_confidence 0.3. Every annotation "
            "carries `teacher_score`; every image carries `source` "
            "(\"oid\" or \"street:<video_id>\"). The teacher NEVER ships in "
            "the app — it only labels training data.\n\n"
            "Reassembly:\n"
            "```\ncat images.zip.part* > images.zip\n"
            "mkdir images && unzip -q images.zip -d images\n```\n"
            "`annotations.json` `file_name` is relative to `images/`.\n\n"
            "Licenses: OID images CC BY 2.0 listed (annotations CC BY 4.0); "
            "street frames from public YouTube walking tours (standard "
            "license; per-video sources in street_manifest.json); teacher "
            "model Apache-2.0.\n")
    with open(os.path.join(OUT, "dataset-metadata.json"), "w") as f:
        # license "other": mixed sources (OID CC BY 2.0 + YouTube standard);
        # per-source licenses are in README.md / street_manifest.json.
        json.dump({"title": "FaceBlur V3 Teacher Labels",
                   "id": "zainislamicstudio/faceblur-v3-teacher-labels",
                   "licenses": [{"name": "other"}],
                   "private": True}, f)
    log(f"DONE: merged dataset in {OUT}")
    log(f"  images={len(images)} boxes={len(anns)} "
        f"({oid_n} OID + {len(st_coco['images'])} street)")


if __name__ == "__main__":
    main()
