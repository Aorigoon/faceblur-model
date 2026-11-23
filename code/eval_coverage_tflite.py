#!/usr/bin/env python3
"""Coverage eval for FaceBlur v4 with the INT8 TFLite model — CPU ONLY.

Same COVERAGE metric as eval_coverage.py (headline: fraction of
WIDER val GT faces substantially covered by a predicted upper-part
box; over-blur is success), but inference runs through the
quantized .tflite (TFLite CPU, batch 1) instead of the torch
model. This is the honest INT8 coverage number: the phone ships
the .tflite, so the .tflite's coverage — not the torch model's —
is what the user experiences.

Built from two proven pieces:
  * eval_tflite_map.py — TFLite inference + EMPIRICAL output
    matching (same random input through torch and TFLite, greedy
    min-diff matching), so no assumption about output ordering.
  * eval_coverage.py — coverage definitions + cls-only decode +
    multi-threshold (decode once at the lowest threshold, filter
    per threshold; exactly equivalent to separate decodes because
    greedy NMS is score-ordered). The decode here is a numpy
    mirror of eval_coverage.predict_boxes so the TFLite path
    needs no torch forward per image.

CPU ONLY: never touches CUDA. Runs in a Kaggle CPU kernel with
the faceblur-widerface-val dataset mounted.

Usage (Kaggle CPU kernel):
  python eval_coverage_tflite.py \
      --tflite exports/faceblur-v4-int8.tflite \
      --checkpoint checkpoints/best.pt \
      --coco /kaggle/input/faceblur-widerface-val/annotations.json \
      --images-dir /kaggle/input/faceblur-widerface-val/images \
      --threshold 0.15,0.25 --cls-only --output coverage_tflite.json

INTERPRETER (v4-tracking round): the .tflite is run through LiteRT
(ai_edge_litert) when available, falling back to tflite_runtime and
then tensorflow. WHY: the v4 kernel's tf.lite.Interpreter produced
10.03 preds/image @0.15 while the SAME file, SAME decode and SAME
images give 62.75 preds/image under LiteRT (and torch gives ~66 on
the same dense subset) — the kernel's TF interpreter was the
artifact, not the model or the decode. The phone ships LiteRT, so
LiteRT numbers are the honest ones. See eval/TRACKING-REPORT.md §1.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from PIL import Image

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import FaceBlurNet  # noqa: E402
from export import ExportWrapper, load_model  # noqa: E402


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def level_locations_np(h, w, stride):
    xs = (np.arange(w, dtype=np.float32) + 0.5) * stride
    ys = (np.arange(h, dtype=np.float32) + 0.5) * stride
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    return np.stack([xx.reshape(-1), yy.reshape(-1)], axis=1)


def nms_np(boxes, scores, iou_thresh=0.5):
    """Greedy NMS, numpy mirror of train.py's torch NMS."""
    if len(boxes) == 0:
        return np.empty(0, dtype=np.int64)
    order = np.argsort(-scores)
    keep = []
    while len(order) > 0:
        i = order[0]
        keep.append(i)
        if len(order) == 1:
            break
        rest = order[1:]
        x1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        y1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        x2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        y2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.maximum(x2 - x1, 0) * np.maximum(y2 - y1, 0)
        area_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        area_r = ((boxes[rest, 2] - boxes[rest, 0]) *
                  (boxes[rest, 3] - boxes[rest, 1]))
        iou = inter / np.maximum(area_i + area_r - inter, 1e-9)
        order = rest[iou <= iou_thresh]
    return np.array(keep, dtype=np.int64)


def decode_numpy(cls_list, reg_list, ctr_list, strides, img_size,
                 score_thresh, nms_thresh, max_detections, cls_only):
    """Numpy mirror of eval_coverage.predict_boxes.

    cls/reg/ctr_list: per-level (1, C, H, W) float32 arrays in
    TORCH order (cls p3/p4/p5, reg p3/p4/p5, ctr p3/p4/p5) —
    the caller reorders the TFLite outputs with the empirical
    mapping first. Returns (boxes (K,4) xyxy in resized coords,
    scores (K,))."""
    boxes_all, scores_all = [], []
    for lvl in range(len(cls_list)):
        cls_l = cls_list[lvl][0]  # (1, H, W)
        reg_l = reg_list[lvl][0]  # (4, H, W)
        ctr_l = ctr_list[lvl][0]  # (1, H, W)
        _, h, w = cls_l.shape
        locs = level_locations_np(h, w, strides[lvl])
        cls_s = sigmoid(cls_l).reshape(-1)
        if cls_only:
            scores = cls_s
        else:
            scores = cls_s * sigmoid(ctr_l).reshape(-1)
        reg = reg_l.transpose(1, 2, 0).reshape(-1, 4)
        boxes = np.stack([
            locs[:, 0] - reg[:, 0], locs[:, 1] - reg[:, 1],
            locs[:, 0] + reg[:, 2], locs[:, 1] + reg[:, 3]], axis=1)
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, img_size)
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, img_size)
        keep = scores > score_thresh
        if not keep.any():
            continue
        boxes_all.append(boxes[keep])
        scores_all.append(scores[keep])
    if not boxes_all:
        return np.zeros((0, 4)), np.zeros(0)
    boxes = np.concatenate(boxes_all)
    scores = np.concatenate(scores_all)
    keep = nms_np(boxes, scores, nms_thresh)[:max_detections]
    return boxes[keep], scores[keep]


def face_coverage(face, pred_boxes):
    """Mirror of eval_coverage.face_coverage (kept in sync).

    face: [x1, y1, x2, y2] in ORIGINAL image coords.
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


def match_outputs(torch_outs, tflite_outs):
    """Greedy min-max-diff matching: tflite idx -> torch idx.
    (Same as eval_tflite_map.py.)"""
    n = len(torch_outs)
    diffs = np.full((n, n), np.inf)
    for i, t in enumerate(tflite_outs):
        for j, r in enumerate(torch_outs):
            if t.shape == tuple(r.shape):
                diffs[i, j] = float(np.abs(t - r.numpy()).max())
    mapping, used = {}, set()
    pairs = sorted(((diffs[i, j], i, j)
                    for i in range(n) for j in range(n)))
    for d, i, j in pairs:
        if i in mapping or j in used:
            continue
        mapping[i] = j
        used.add(j)
        print(f"[tflite-coverage] tflite out {i} -> torch out {j} "
              f"(max diff {d:.2e})")
    assert len(mapping) == n, "output matching failed"
    return mapping


def load_interpreter(tflite_path):
    """LiteRT first (the shipped runtime — see module docstring for
    why TF's interpreter is NOT trusted for this model), then
    tflite_runtime, then tensorflow. All three expose the same
    Interpreter API used below."""
    for mod_name in ("ai_edge_litert.interpreter",
                     "tflite_runtime.interpreter"):
        try:
            mod = __import__(mod_name, fromlist=["Interpreter"])
            print(f"[tflite-coverage] interpreter: {mod_name}")
            return mod.Interpreter(model_path=tflite_path)
        except ImportError:
            continue
    import tensorflow as tf
    print("[tflite-coverage] interpreter: tensorflow (fallback — "
          "known to mis-report this model, see module docstring)")
    return tf.lite.Interpreter(model_path=tflite_path)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tflite", required=True,
                   help="INT8 .tflite model path")
    p.add_argument("--checkpoint", required=True,
                   help="torch checkpoint (only for output matching)")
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
                   "centerness factor)")
    p.add_argument("--limit", type=int, default=0,
                   help="0 = all images in the COCO file")
    p.add_argument("--output", default=None,
                   help="optional JSON report path")
    args = p.parse_args(argv)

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
    print(f"[tflite-coverage] {len(images)} images, "
          f"{sum(len(boxes_by_image[im['id']]) for im in images)} GT "
          f"faces (limit={args.limit or 'all'})", flush=True)

    thresholds = [float(t) for t in str(args.threshold).split(",")]
    min_thresh = min(thresholds)
    stats = {t: {"n_covered": 0, "n_iou": 0, "fracs": [],
                 "n_no_pred": 0, "n_pred_total": 0}
             for t in thresholds}

    # --- match TFLite outputs to torch outputs on a random input ---
    model, _ = load_model(args.checkpoint, device="cpu")
    wrapper = ExportWrapper(model).eval()
    torch.manual_seed(0)
    sample = torch.randn(1, 3, args.img_size, args.img_size)
    with torch.no_grad():
        ref = wrapper(sample)

    itp = load_interpreter(args.tflite)
    itp.allocate_tensors()
    inp = itp.get_input_details()[0]
    outs = itp.get_output_details()
    print(f"[tflite-coverage] tflite input: {inp['name']} "
          f"{inp['shape']} {inp['dtype']}", flush=True)
    nhwc = list(inp["shape"]) == [1, args.img_size, args.img_size, 3]
    scale, zp = inp["quantization"]

    def run_tflite(x_float):
        """x_float: (1,3,S,S) float32 in [0,1] or raw range — the
        caller's array. Returns the 9 raw outputs as float32 numpy
        arrays in TFLITE order (dequantized)."""
        x = x_float.transpose(0, 2, 3, 1) if nhwc else x_float
        if inp["dtype"] != np.float32 and scale:
            x = np.clip(np.round(x / scale) + zp,
                        np.iinfo(inp["dtype"]).min,
                        np.iinfo(inp["dtype"]).max).astype(inp["dtype"])
        itp.set_tensor(inp["index"], x)
        itp.invoke()
        raw = []
        for o in outs:
            a = itp.get_tensor(o["index"])
            s, z = o["quantization"]
            if s:
                a = (a.astype(np.float32) - z) * s
            raw.append(a)
        return raw

    tflite_outs = run_tflite(sample.numpy())
    mapping = match_outputs(ref, tflite_outs)
    # mapping: tflite idx -> torch idx. Invert for inference use.
    order = [None] * len(ref)
    for ti, rj in mapping.items():
        order[rj] = ti

    print(f"[tflite-coverage] model: {args.tflite}, decoder: "
          f"{'cls-only' if args.cls_only else 'cls x ctr'}, "
          f"thresholds {thresholds} (decode at {min_thresh}), "
          f"device cpu", flush=True)

    strides = FaceBlurNet.STRIDES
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
        x = np.expand_dims(arr.transpose(2, 0, 1), 0)
        raw = run_tflite(x)
        # Reorder to torch layout: cls(3), reg(3), ctr(3).
        cls_list = [raw[order[i]] for i in range(3)]
        reg_list = [raw[order[3 + i]] for i in range(3)]
        ctr_list = [raw[order[6 + i]] for i in range(3)]
        boxes, scores = decode_numpy(
            cls_list, reg_list, ctr_list, strides, args.img_size,
            min_thresh, args.nms_thresh, args.max_detections,
            args.cls_only)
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
            print(f"[tflite-coverage] {k + 1}/{len(images)} images, "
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
        "model": "INT8 TFLite (litert static_wi8_ai8)",
        "tflite": args.tflite,
        "checkpoint": args.checkpoint,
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
        print(f"[tflite-coverage] wrote {args.output}", flush=True)
    return result


if __name__ == "__main__":
    main()
