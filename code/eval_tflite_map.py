#!/usr/bin/env python3
"""Full WIDER val mAP@0.5 with the INT8 TFLite model.

Same eval as train.py --eval-only, but inference runs through the
quantized .tflite (batch 1, TFLite CPU) instead of the torch model.
This is the honest INT8 accuracy number: a large raw output diff
(e.g. on background reg locations, where the values are meaningless)
does not by itself say whether DETECTION still works — mAP does.

Output order mapping: TFLite output tensors are matched to the torch
model's 9 outputs EMPIRICALLY at startup (same random input through
both, greedy min-diff matching), so no assumption about output
ordering or naming is needed.

Usage (Kaggle kernel):
  python eval_tflite_map.py --tflite exports/faceblur-v1-int8.tflite \
      --ckpt checkpoints/best.pt --data-dir data \
      --out results/map_tflite.json --img-size 384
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
from train import (CFG, _ap_from_matches, _box_iou, build_index,  # noqa: E402
                   decode_detections)
from export import ExportWrapper, load_model  # noqa: E402


def match_outputs(torch_outs, tflite_outs):
    """Greedy min-max-diff matching: tflite idx -> torch idx."""
    n = len(torch_outs)
    diffs = np.full((n, n), np.inf)
    for i, t in enumerate(tflite_outs):
        for j, r in enumerate(torch_outs):
            # Only same-shape pairs can be compared (levels differ:
            # 48x48 vs 24x24 vs 12x12); mismatched pairs stay +inf.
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
        print(f"[tflite-map] tflite out {i} -> torch out {j} "
              f"(max diff {d:.2e})")
    assert len(mapping) == n, "output matching failed"
    return mapping


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tflite", required=True)
    p.add_argument("--ckpt", required=True,
                   help="torch checkpoint (only for output matching)")
    p.add_argument("--data-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--img-size", type=int, default=384)
    args = p.parse_args(argv)

    import tensorflow as tf

    cfg = dict(CFG)
    cfg.update(data_dir=args.data_dir, img_size=args.img_size,
               val_subset=0)
    val_index = build_index(cfg, "val")
    print(f"[tflite-map] {len(val_index)} val images", flush=True)

    # --- match TFLite outputs to torch outputs on a random input ---
    model, _ = load_model(args.ckpt, device="cpu")
    wrapper = ExportWrapper(model).eval()
    torch.manual_seed(0)
    sample = torch.randn(1, 3, args.img_size, args.img_size)
    with torch.no_grad():
        ref = wrapper(sample)

    itp = tf.lite.Interpreter(model_path=args.tflite)
    itp.allocate_tensors()
    inp = itp.get_input_details()[0]
    outs = itp.get_output_details()
    print(f"[tflite-map] tflite input: {inp['name']} {inp['shape']} "
          f"{inp['dtype']}", flush=True)
    nhwc = list(inp["shape"]) == [1, args.img_size, args.img_size, 3]
    x = sample.numpy()
    if nhwc:
        x = x.transpose(0, 2, 3, 1)
    scale, zp = inp["quantization"]
    if inp["dtype"] != np.float32 and scale:
        x = np.clip(np.round(x / scale) + zp,
                    np.iinfo(inp["dtype"]).min,
                    np.iinfo(inp["dtype"]).max).astype(inp["dtype"])
    itp.set_tensor(inp["index"], x)
    itp.invoke()
    tflite_outs = []
    for o in outs:
        arr = itp.get_tensor(o["index"])
        s, z = o["quantization"]
        if s:
            arr = (arr.astype(np.float32) - z) * s
        tflite_outs.append(arr)
    mapping = match_outputs(ref, tflite_outs)
    # mapping: tflite idx -> torch idx. Invert for inference use.
    order = [None] * len(ref)
    for ti, rj in mapping.items():
        order[rj] = ti

    # --- run the full val set through the TFLite model ---
    dets, gts, npos = [], {}, 0
    t0 = time.time()
    for img_idx, item in enumerate(val_index):
        img = Image.open(item["file"]).convert("RGB")
        w0, h0 = item["width"], item["height"]
        pil = img.resize((args.img_size, args.img_size),
                         Image.BILINEAR)
        arr = np.asarray(pil, dtype=np.float32) / 255.0
        if nhwc:
            x = np.expand_dims(arr, 0)
        else:
            x = np.expand_dims(arr.transpose(2, 0, 1), 0)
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
        # Reorder to torch layout: cls(3), reg(3), ctr(3).
        cls_out = [torch.from_numpy(raw[order[i]]) for i in range(3)]
        reg_out = [torch.from_numpy(raw[order[3 + i]])
                   for i in range(3)]
        ctr_out = [torch.from_numpy(raw[order[6 + i]])
                   for i in range(3)]
        det = decode_detections(cls_out, reg_out, ctr_out,
                                FaceBlurNet, cfg)[0]
        for box, score in zip(det["boxes"].numpy(),
                              det["scores"].numpy()):
            dets.append((float(score), img_idx, box))
        # GT boxes are in ORIGINAL image coords; decode outputs are
        # in img_size coords — rescale GT to img_size (same as the
        # torch eval, which scales boxes into the resized frame).
        sx, sy = args.img_size / w0, args.img_size / h0
        gt = np.array(item["boxes"], dtype=np.float32)
        gt[:, [0, 2]] *= sx
        gt[:, [1, 3]] *= sy
        gts[img_idx] = gt
        npos += len(gt)
        if (img_idx + 1) % 500 == 0:
            print(f"[tflite-map] {img_idx + 1}/{len(val_index)} "
                  f"images ({time.time() - t0:.0f}s)", flush=True)

    matched = {img: np.zeros(len(b), dtype=bool)
               for img, b in gts.items()}
    matches = []
    for score, img, box in dets:
        gt_boxes = gts.get(img)
        is_tp = False
        if gt_boxes is not None and len(gt_boxes):
            ious = _box_iou(box, np.array(gt_boxes))
            j = int(np.argmax(ious))
            if ious[j] >= 0.5 and not matched[img][j]:
                matched[img][j] = True
                is_tp = True
        matches.append((score, is_tp))
    mean_ap = _ap_from_matches(matches, npos)
    print(f"[tflite-map] INT8 TFLite mAP@0.5: {mean_ap:.3f} "
          f"({len(val_index)} images, {npos} GT faces, "
          f"{time.time() - t0:.0f}s)", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)),
                exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"map_at_0.5": mean_ap,
                   "n_images": len(val_index),
                   "n_gt_faces": npos,
                   "split": "WIDER FACE val (full, 3,226 images)",
                   "model": "INT8 TFLite (litert static_wi8_ai8)"},
                  f, indent=2)
    print(f"[tflite-map] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
