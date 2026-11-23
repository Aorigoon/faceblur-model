#!/usr/bin/env python3
"""Fast TFLite-only coverage on WIDER val (local, ai_edge_litert).

Decisive test for the torch-vs-TFLite parity gap: run the SAME
.tflite the kernel evaluated, through the SAME numpy decode
(eval_coverage_tflite.decode_numpy), on the SAME first-N images,
and compare mean predictions/image + coverage against the kernel's
numbers (TFLite-500: 10.03 preds/img, coverage 0.9139 @0.15).

Run: .venv-track/bin/python scratch/tflite_coverage_local.py --n 100
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from PIL import Image

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "code"))
import eval_coverage_tflite as ect  # noqa: E402
from export import ExportWrapper, load_model  # noqa: E402
from model import FaceBlurNet  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--tflite", default=None)
    p.add_argument("--threshold", default="0.15,0.25")
    p.add_argument("--output", default=None)
    args = p.parse_args()

    tflite_path = args.tflite or os.path.join(
        ROOT, "exports-v4/faceblur-v4-int8-v4.tflite")
    ckpt = os.path.join(ROOT, "kaggle/train-v4/output/checkpoints/best.pt")
    coco_path = os.path.join(ROOT, "scratch/wider-val/annotations.json")
    images_dir = os.path.join(ROOT, "scratch/wider-val/images")
    thresholds = [float(t) for t in args.threshold.split(",")]
    min_thresh = min(thresholds)

    with open(coco_path) as f:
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
              if boxes_by_image.get(im["id"])][:args.n]
    n_faces = sum(len(boxes_by_image[im["id"]]) for im in images)
    print(f"[tflite-local] {len(images)} images, {n_faces} faces, "
          f"model {os.path.basename(tflite_path)}", flush=True)

    import ai_edge_litert.interpreter as tflite
    itp = tflite.Interpreter(model_path=tflite_path)
    itp.allocate_tensors()
    inp = itp.get_input_details()[0]
    outs = itp.get_output_details()
    scale, zp = inp["quantization"]

    def run_tflite(x_float):
        x = x_float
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

    # output mapping (kernel's method)
    model, _ = load_model(ckpt, device="cpu")
    wrapper = ExportWrapper(model).eval()
    torch.manual_seed(0)
    sample = torch.randn(1, 3, 384, 384)
    with torch.no_grad():
        ref = wrapper(sample)
    mapping = ect.match_outputs(ref, run_tflite(sample.numpy()))
    order = [None] * len(ref)
    for ti, rj in mapping.items():
        order[rj] = ti

    stats = {t: {"n_covered": 0, "n_iou": 0, "n_pred": 0,
                 "n_no_pred": 0} for t in thresholds}
    t0 = time.time()
    for k, im in enumerate(images):
        path = os.path.join(images_dir, im["file_name"])
        img = Image.open(path).convert("RGB")
        w0, h0 = img.size
        arr = np.asarray(img.resize((384, 384), Image.BILINEAR),
                         dtype=np.float32) / 255.0
        raw = run_tflite(arr.transpose(2, 0, 1)[None, ...])
        cls_list = [raw[order[i]] for i in range(3)]
        reg_list = [raw[order[3 + i]] for i in range(3)]
        ctr_list = [raw[order[6 + i]] for i in range(3)]
        boxes, scores = ect.decode_numpy(
            cls_list, reg_list, ctr_list, FaceBlurNet.STRIDES,
            384, min_thresh, 0.5, 100, True)
        boxes[:, [0, 2]] *= w0 / 384
        boxes[:, [1, 3]] *= h0 / 384
        faces = boxes_by_image[im["id"]]
        for t in thresholds:
            sel = boxes[scores >= t]
            st = stats[t]
            st["n_pred"] += len(sel)
            if len(sel) == 0:
                st["n_no_pred"] += 1
            for face in faces:
                frac, centre, iou = ect.face_coverage(face, sel)
                if frac >= 0.5 or centre:
                    st["n_covered"] += 1
                if iou > 0.1:
                    st["n_iou"] += 1
        if (k + 1) % 25 == 0:
            print(f"[tflite-local] {k + 1}/{len(images)}, "
                  f"{time.time() - t0:.0f}s", flush=True)

    print(f"\n[tflite-local] {len(images)} images, {n_faces} faces, "
          f"{time.time() - t0:.0f}s total "
          f"({(time.time() - t0) / len(images):.2f} s/img)")
    result = {"model": tflite_path, "n_images": len(images),
              "n_faces": n_faces, "seconds": round(time.time() - t0, 1),
              "thresholds": {}}
    for t in thresholds:
        st = stats[t]
        cov = st["n_covered"] / n_faces
        iou = st["n_iou"] / n_faces
        mpi = st["n_pred"] / len(images)
        print(f"  @{t}: coverage {cov:.4f} ({st['n_covered']}/{n_faces}), "
              f"IoU>0.1 {iou:.4f}, mean preds/img {mpi:.2f}, "
              f"no-pred images {st['n_no_pred']}")
        result["thresholds"][str(t)] = {
            "coverage": cov, "n_covered": st["n_covered"],
            "iou_gt_0.1_coverage": iou,
            "mean_predictions_per_image": mpi,
            "images_with_no_predictions": st["n_no_pred"]}
    if args.output:
        with open(args.output, "w") as f:
            json.dump(result, f, indent=2)
        print(f"[tflite-local] wrote {args.output}")


if __name__ == "__main__":
    main()
