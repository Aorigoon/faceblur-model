#!/usr/bin/env python3
"""Coverage eval for FaceBlur v4 (person-upper-part) — CPU ONLY.

WIDER FACE mAP@0.5 is NO LONGER the v4 headline: the model predicts
head+shoulders (upper-part) boxes, which are BIGGER than WIDER face
boxes by construction, so IoU against a face box is low even when the
face is fully inside the predicted box. The question v4 answers is
not "does the box match the face" but "is the face COVERED by a blur
box" — over-blur is success, not failure (Zain, 22 Nov).

Definitions (per GT face, over the WIDER val COCO annotations):
  COVERED (headline): >=50% of the GT face-box AREA lies inside ANY
      predicted box, OR the GT face CENTRE lies inside ANY predicted
      box. (Either condition alone counts as covered.)
  IOU_COVERED: IoU(GT face, any predicted box) > 0.1.
Headline metric = fraction of GT faces COVERED.
Also reported: IoU>0.1 coverage, mean per-face max area-fraction
covered, images with no predictions, mean predictions/image.

CPU ONLY: this script never touches CUDA (no .cuda() calls, device is
always cpu). It is built to run in a Kaggle CPU kernel with the
faceblur-widerface-val dataset mounted, and locally for a sanity
baseline. Self-contained except for model.py (FaceBlurNet) — it does
NOT import train.py, so it runs from the code dataset as-is.

Scoring: default = train.py's decode (score = sigmoid(cls) x
sigmoid(ctr)). --cls-only scores by sigmoid(cls) alone — the v2
centerness head is frozen near its noise floor, so cls-only is the
fair baseline for a v2 checkpoint; use the SAME decoder for v2
baseline and v4 so the numbers compare.

Multi-threshold (v4): --threshold accepts a comma-separated list
(e.g. "0.15,0.25"). Inference runs ONCE per image at the lowest
threshold; each higher threshold then filters the post-NMS boxes
by score. This is EXACTLY equivalent to decoding at each
threshold separately: greedy NMS is score-ordered, so a lower
box can never suppress a higher one. The JSON reports full
per-threshold metrics under "thresholds" plus top-level metrics
for the first listed threshold (backward compatible).

Usage (Kaggle CPU kernel, WIDER val mounted):
  python eval_coverage.py --checkpoint best.pt \
      --coco /kaggle/input/faceblur-widerface-val/annotations.json \
      --images-dir /kaggle/input/faceblur-widerface-val/images \
      --threshold 0.05 --output coverage.json
Usage (local sanity baseline, v2 face model):
  python eval_coverage.py --checkpoint kaggle/ckpt-dataset-v2/best.pt \
      --coco scratch/wider-val/annotations.json \
      --images-dir scratch/wider-val/images --limit 100
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
from PIL import Image

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import FaceBlurNet  # noqa: E402

# CPU ONLY — never CUDA. (Kaggle CPU kernel + local sanity runs.)
DEVICE = torch.device("cpu")


def level_locations(h, w, stride):
    xs = (torch.arange(w, dtype=torch.float32) + 0.5) * stride
    ys = (torch.arange(h, dtype=torch.float32) + 0.5) * stride
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=1)


def nms(boxes, scores, iou_thresh=0.5):
    """Greedy NMS, pure torch (same as train.py)."""
    if boxes.numel() == 0:
        return torch.empty(0, dtype=torch.int64)
    order = torch.argsort(scores, descending=True)
    keep = []
    while order.numel() > 0:
        i = order[0]
        keep.append(i)
        if order.numel() == 1:
            break
        rest = order[1:]
        x1 = torch.maximum(boxes[i, 0], boxes[rest, 0])
        y1 = torch.maximum(boxes[i, 1], boxes[rest, 1])
        x2 = torch.minimum(boxes[i, 2], boxes[rest, 2])
        y2 = torch.minimum(boxes[i, 3], boxes[rest, 3])
        inter = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
        area_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        area_r = (boxes[rest, 2] - boxes[rest, 0]) * \
                 (boxes[rest, 3] - boxes[rest, 1])
        iou = inter / (area_i + area_r - inter).clamp(min=1e-9)
        order = rest[iou <= iou_thresh]
    return torch.stack(keep)


@torch.no_grad()
def predict_boxes(model, img_tensor, img_size, score_thresh, nms_thresh,
                  max_detections, cls_only):
    """One image (1, 3, S, S) -> boxes (K, 4) xyxy in resized coords,
    scores (K,). Mirrors train.py decode_detections; --cls-only drops
    the centerness factor from the score."""
    cls_out, reg_out, ctr_out, _ = model(img_tensor)
    boxes_all, scores_all = [], []
    for lvl in range(len(cls_out)):
        cls_l = cls_out[lvl][0]
        reg_l = reg_out[lvl][0]
        ctr_l = ctr_out[lvl][0]
        _, h, w = cls_l.shape
        locs = level_locations(h, w, model.STRIDES[lvl])
        cls_s = torch.sigmoid(cls_l).reshape(-1)
        if cls_only:
            scores = cls_s
        else:
            scores = cls_s * torch.sigmoid(ctr_l).reshape(-1)
        reg = reg_l.permute(1, 2, 0).reshape(-1, 4)
        boxes = torch.stack([
            locs[:, 0] - reg[:, 0], locs[:, 1] - reg[:, 1],
            locs[:, 0] + reg[:, 2], locs[:, 1] + reg[:, 3]], dim=1)
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0, img_size)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0, img_size)
        keep = scores > score_thresh
        if not keep.any():
            continue
        boxes_all.append(boxes[keep])
        scores_all.append(scores[keep])
    if not boxes_all:
        return (torch.zeros(0, 4), torch.zeros(0))
    boxes = torch.cat(boxes_all)
    scores = torch.cat(scores_all)
    keep = nms(boxes, scores, nms_thresh)[:max_detections]
    return boxes[keep], scores[keep]


def face_coverage(face, pred_boxes):
    """face: [x1, y1, x2, y2] in ORIGINAL image coords.
    pred_boxes: (K, 4) in the same coords (may be empty).
    Returns (max_area_fraction_inside, centre_inside, max_iou)."""
    fx1, fy1, fx2, fy2 = face
    fw, fh = max(fx2 - fx1, 0.0), max(fy2 - fy1, 0.0)
    face_area = fw * fh
    if face_area <= 0 or len(pred_boxes) == 0:
        return 0.0, False, 0.0
    cx, cy = (fx1 + fx2) / 2, (fy1 + fy2) / 2
    ix1 = np.maximum(fx1, pred_boxes[:, 0])
    iy1 = np.maximum(fy1, pred_boxes[:, 1])
    ix2 = np.minimum(fx2, pred_boxes[:, 2])
    iy2 = np.minimum(fy2, pred_boxes[:, 3])
    inter = np.maximum(ix2 - ix1, 0) * np.maximum(iy2 - iy1, 0)
    frac = float((inter / face_area).max())
    centre = bool(((pred_boxes[:, 0] <= cx) & (cx <= pred_boxes[:, 2]) &
                   (pred_boxes[:, 1] <= cy) & (cy <= pred_boxes[:, 3]))
                  .any())
    pred_area = ((pred_boxes[:, 2] - pred_boxes[:, 0]).clip(min=0) *
                 (pred_boxes[:, 3] - pred_boxes[:, 1]).clip(min=0))
    iou = float((inter / np.maximum(face_area + pred_area - inter,
                                    1e-9)).max())
    return frac, centre, iou


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True,
                   help="train.py checkpoint (.pt with model_state) "
                   "or a raw state_dict")
    p.add_argument("--coco", required=True,
                   help="WIDER val COCO json (face boxes)")
    p.add_argument("--images-dir", required=True,
                   help="WIDER val images root (file_names resolve "
                   "under it, tree preserved)")
    p.add_argument("--threshold", default="0.05",
                   help="detection score threshold, or a "
                   "comma-separated list (e.g. \"0.15,0.25\") — "
                   "inference runs once at the lowest value")
    p.add_argument("--nms-thresh", type=float, default=0.5)
    p.add_argument("--max-detections", type=int, default=100)
    p.add_argument("--img-size", type=int, default=384)
    p.add_argument("--cls-only", action="store_true",
                   help="score by sigmoid(cls) alone (skip the "
                   "centerness factor) — the fair decoder for a "
                   "checkpoint whose centerness head is frozen")
    p.add_argument("--limit", type=int, default=0,
                   help="0 = all images in the COCO file")
    p.add_argument("--output", default=None,
                   help="optional JSON report path")
    args = p.parse_args()

    with open(args.coco) as f:
        coco = json.load(f)
    boxes_by_image = {}
    for ann in coco["annotations"]:
        if ann.get("iscrowd", 0):
            continue
        x, y, w, h = ann["bbox"]
        if w < 2 or h < 2:
            continue
        boxes_by_image.setdefault(ann["image_id"], []).append(
            [x, y, x + w, y + h])
    images = [im for im in coco["images"]
              if boxes_by_image.get(im["id"])]
    if args.limit:
        images = images[:args.limit]
    print(f"[coverage] {len(images)} images, "
          f"{sum(len(boxes_by_image[im['id']]) for im in images)} GT "
          f"faces (limit={args.limit or 'all'})", flush=True)

    # Multi-threshold: decode once at the minimum, filter per value.
    thresholds = [float(t) for t in str(args.threshold).split(",")]
    min_thresh = min(thresholds)
    stats = {t: {"n_covered": 0, "n_iou": 0, "fracs": [],
                 "n_no_pred": 0, "n_pred_total": 0}
             for t in thresholds}

    state = torch.load(args.checkpoint, map_location="cpu")
    model_state = state.get("model_state", state)
    model = FaceBlurNet(with_embed=False).to(DEVICE)
    model.load_state_dict(model_state)
    model.eval()
    ckpt_epoch = state.get("epoch", "?") if isinstance(state, dict) \
        else "?"
    print(f"[coverage] checkpoint: {args.checkpoint} "
          f"(epoch {ckpt_epoch}), decoder: "
          f"{'cls-only' if args.cls_only else 'cls x ctr'}, "
          f"thresholds {thresholds} (decode at {min_thresh}), "
          f"device cpu", flush=True)

    n_faces = 0
    missing = 0
    t0 = time.time()
    for k, im in enumerate(images):
        path = os.path.join(args.images_dir, im["file_name"])
        if not os.path.exists(path):
            missing += 1
            continue
        img = Image.open(path).convert("RGB")
        w0, h0 = img.size
        arr = np.asarray(img.resize((args.img_size, args.img_size),
                                    Image.BILINEAR),
                         dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
        boxes, scores = predict_boxes(model, tensor, args.img_size,
                                      min_thresh, args.nms_thresh,
                                      args.max_detections,
                                      args.cls_only)
        boxes = boxes.numpy()
        scores = scores.numpy()
        # Back to original image coords.
        boxes[:, [0, 2]] *= w0 / args.img_size
        boxes[:, [1, 3]] *= h0 / args.img_size
        faces = boxes_by_image[im["id"]]
        n_faces += len(faces)
        for t in thresholds:
            sel = boxes[scores >= t]
            st = stats[t]
            st["n_pred_total"] += len(sel)
            if len(sel) == 0:
                st["n_no_pred"] += 1
            for face in faces:
                frac, centre, iou = face_coverage(face, sel)
                st["fracs"].append(frac)
                if frac >= 0.5 or centre:
                    st["n_covered"] += 1
                if iou > 0.1:
                    st["n_iou"] += 1
        if (k + 1) % 100 == 0:
            print(f"[coverage] {k + 1}/{len(images)} images, "
                  f"{time.time() - t0:.0f}s elapsed", flush=True)

    n_imgs = max(len(images) - missing, 1)
    per_thresh = {}
    for t in thresholds:
        st = stats[t]
        per_thresh[str(t)] = {
            "coverage": st["n_covered"] / n_faces if n_faces else 0.0,
            "n_covered": st["n_covered"],
            "iou_gt_0.1_coverage": st["n_iou"] / n_faces
            if n_faces else 0.0,
            "n_iou_gt_0.1": st["n_iou"],
            "mean_max_area_fraction": float(np.mean(st["fracs"]))
            if st["fracs"] else 0.0,
            "images_with_no_predictions": st["n_no_pred"],
            "mean_predictions_per_image": st["n_pred_total"] / n_imgs,
        }
    primary = per_thresh[str(thresholds[0])]
    result = {
        "checkpoint": args.checkpoint,
        "checkpoint_epoch": ckpt_epoch,
        "coco": args.coco,
        "images_evaluated": len(images) - missing,
        "images_missing": missing,
        "n_faces": n_faces,
        "decoder": "cls-only" if args.cls_only else "cls x ctr",
        "threshold": thresholds[0],
        "thresholds_evaluated": thresholds,
        "nms_thresh": args.nms_thresh,
        "img_size": args.img_size,
        # HEADLINE: fraction of GT faces substantially covered.
        "coverage": primary["coverage"],
        "n_covered": primary["n_covered"],
        "iou_gt_0.1_coverage": primary["iou_gt_0.1_coverage"],
        "n_iou_gt_0.1": primary["n_iou_gt_0.1"],
        "mean_max_area_fraction": primary["mean_max_area_fraction"],
        "images_with_no_predictions":
            primary["images_with_no_predictions"],
        "mean_predictions_per_image":
            primary["mean_predictions_per_image"],
        "thresholds": per_thresh,
        "seconds": round(time.time() - t0, 1),
    }
    print(json.dumps(result, indent=2), flush=True)
    if args.output:
        with open(args.output, "w") as f:
            json.dump(result, f, indent=2)
        print(f"[coverage] wrote {args.output}", flush=True)
    return result


if __name__ == "__main__":
    main()
