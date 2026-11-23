#!/usr/bin/env python3
"""Label street/vlog training frames with the teacher (BlazeFace full-range).

Reads frames from data/_staging/street/frames/ (+ manifest.json for the
video_id per slug) and writes a COCO file for the street part of the
FaceBlur v3 teacher dataset. Same teacher + threshold as the OID kernel
(min_detection_confidence 0.3; every box records teacher_score).

Frames with 0 teacher detections are DROPPED (a teacher miss kept as a
negative would teach the student that a real face is not a face) — the
count is recorded in stats.

Output (in data/_staging/street/):
  annotations_street.json   COCO, single category "face", source per image
                            "street:<video_id>"
  label_stats.json          measured counts (per-video breakdown, score hist)
  kept_frames.txt           frame file names kept (for the merge step)

Usage: ~/workspace/faceblur-teacher-venv/bin/python label_street.py
"""
import json
import os
import time

TEACHER_CONF = 0.3
MODEL_PATH = os.path.expanduser(
    "~/workspace/faceblur-model/data/_staging/blaze_face_full_range.tflite")
BASE = os.path.dirname(os.path.abspath(__file__))
STAGE = os.path.join(BASE, "_staging", "street")
FRAMES = os.path.join(STAGE, "frames")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    t0 = time.time()
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision
    from PIL import Image

    with open(os.path.join(STAGE, "manifest.json")) as f:
        manifest = json.load(f)
    slug_to_vid = {v["slug"]: v["video_id"] for v in manifest["videos"]}

    opts = vision.FaceDetectorOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
        min_detection_confidence=TEACHER_CONF)
    detector = vision.FaceDetector.create_from_options(opts)
    log(f"teacher ready: BlazeFace full-range, conf>={TEACHER_CONF}, "
        f"mediapipe {mp.__version__}")

    files = sorted(f for f in os.listdir(FRAMES) if f.endswith(".jpg"))
    log(f"frames to label: {len(files)}")

    coco_images = []
    coco_anns = []
    ann_id = 0
    kept = []
    per_video = {}
    score_hist = {"0.30-0.50": 0, "0.50-0.70": 0, "0.70-0.90": 0,
                  "0.90-1.00": 0}
    dropped_zero = 0
    for i, fn in enumerate(files):
        slug = fn.rsplit("_", 1)[0]
        vid = slug_to_vid.get(slug, "unknown")
        path = os.path.join(FRAMES, fn)
        with Image.open(path) as im:
            w, h = im.size
        mp_img = mp.Image.create_from_file(path)
        res = detector.detect(mp_img)
        boxes = []
        for d in res.detections:
            bb = d.bounding_box
            x0 = max(0, bb.origin_x)
            y0 = max(0, bb.origin_y)
            x1 = min(w, bb.origin_x + bb.width)
            y1 = min(h, bb.origin_y + bb.height)
            bw, bh = x1 - x0, y1 - y0
            if bw < 1 or bh < 1:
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
        pv = per_video.setdefault(slug, {"frames": 0, "kept": 0, "boxes": 0,
                                         "video_id": vid})
        pv["frames"] += 1
        if not boxes:
            dropped_zero += 1
            continue
        new_id = len(coco_images)
        coco_images.append({"id": new_id, "file_name": fn,
                            "width": w, "height": h,
                            "source": f"street:{vid}"})
        for x, y, bw, bh, score in boxes:
            coco_anns.append({
                "id": ann_id, "image_id": new_id, "category_id": 1,
                "bbox": [x, y, bw, bh], "area": bw * bh, "iscrowd": 0,
                "teacher_score": score,
            })
            ann_id += 1
        kept.append(fn)
        pv["kept"] += 1
        pv["boxes"] += len(boxes)
        if (i + 1) % 1000 == 0:
            log(f"  labeled {i + 1}/{len(files)} kept={len(coco_images)} "
                f"boxes={len(coco_anns)} zero-drop={dropped_zero} "
                f"({time.time()-t0:.0f}s)")
    detector.close()

    coco = {
        "info": {
            "description": ("Street/vlog training frames (public YouTube "
                            "walking tours), labeled by MediaPipe BlazeFace "
                            "full-range (teacher-student stage 1, "
                            "FaceBlur v3)"),
            "version": "1.0",
            "teacher": ("MediaPipe BlazeFace full-range "
                        "(blaze_face_full_range.tflite), Tasks API "
                        f"FaceDetector, min_detection_confidence="
                        f"{TEACHER_CONF}, mediapipe {mp.__version__}"),
            "teacher_note": ("Teacher NEVER ships in the app; labels only. "
                             "Frames with 0 teacher detections dropped."),
        },
        "licenses": [{"id": 1, "name": "YouTube standard license (sources "
                      "recorded per video in manifest.json)",
                      "url": ""}],
        "categories": [{"id": 1, "name": "face", "supercategory": "person"}],
        "images": coco_images,
        "annotations": coco_anns,
    }
    with open(os.path.join(STAGE, "annotations_street.json"), "w") as f:
        json.dump(coco, f)
    with open(os.path.join(STAGE, "kept_frames.txt"), "w") as f:
        f.write("\n".join(kept) + "\n")
    stats = {
        "frames_total": len(files),
        "images_kept": len(coco_images),
        "boxes": len(coco_anns),
        "boxes_per_image": (round(len(coco_anns) / len(coco_images), 3)
                            if coco_images else 0),
        "dropped_zero_detection": dropped_zero,
        "teacher_score_hist": score_hist,
        "teacher_conf": TEACHER_CONF,
        "mediapipe_version": mp.__version__,
        "per_video": per_video,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(STAGE, "label_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    log(f"DONE: {len(coco_images)}/{len(files)} frames kept, "
        f"{len(coco_anns)} boxes, zero-drop {dropped_zero}, "
        f"{time.time()-t0:.0f}s")
    for slug, pv in sorted(per_video.items()):
        log(f"  {slug}: {pv['kept']}/{pv['frames']} kept, "
            f"{pv['boxes']} boxes")


if __name__ == "__main__":
    main()
