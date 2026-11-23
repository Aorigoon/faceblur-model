#!/usr/bin/env python3
"""Parity diagnosis: torch best.pt vs INT8 TFLite on the SAME WIDER
images. Finds WHY torch emits ~39.5 boxes/image and TFLite only ~10.

Measures per output / per level on real images:
  * raw-output max/mean diff (which output diverges, and how)
  * whether the empirical output mapping (built on a random input)
    still holds on real images (cls vs ctr share shapes — a swap
    would be invisible to the shape check)
  * per-level pre-NMS counts, score stats, reg stats, box sizes
  * post-NMS counts + box-size stats for both paths

Run (from project root):
  .venv-track/bin/python scratch/diag_parity.py --n 20
"""
import argparse
import json
import os
import sys

import numpy as np
from PIL import Image

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "code"))
import eval_coverage as ec  # noqa: E402
import eval_coverage_tflite as ect  # noqa: E402
from export import ExportWrapper, load_model  # noqa: E402
from model import FaceBlurNet  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
NAMES = ["cls_p3", "cls_p4", "cls_p5", "reg_p3", "reg_p4", "reg_p5",
         "ctr_p3", "ctr_p4", "ctr_p5"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--thresh", type=float, default=0.15)
    args = p.parse_args()

    ckpt = os.path.join(ROOT, "kaggle/train-v4/output/checkpoints/best.pt")
    tflite_path = os.path.join(
        ROOT, "exports-v4/faceblur-v4-int8-v4.tflite")
    coco_path = os.path.join(ROOT, "scratch/wider-val/annotations.json")
    images_dir = os.path.join(ROOT, "scratch/wider-val/images")

    model, _ = load_model(ckpt, device="cpu")
    wrapper = ExportWrapper(model).eval()

    import ai_edge_litert.interpreter as tflite
    itp = tflite.Interpreter(model_path=tflite_path)
    itp.allocate_tensors()
    inp = itp.get_input_details()[0]
    outs = itp.get_output_details()
    print(f"[diag] tflite input {inp['shape']} {inp['dtype']}, "
          f"{len(outs)} outputs, all int8: "
          f"{all(o['dtype'] == np.int8 for o in outs)}")
    for i, o in enumerate(outs):
        print(f"[diag] tflite out {i}: shape {o['shape']} "
              f"quant(scale={o['quantization'][0]:.4g}, "
              f"zp={o['quantization'][1]}) name={o['name']}")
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

    # --- empirical mapping on a random input (kernel's method) ---
    torch.manual_seed(0)
    sample = torch.randn(1, 3, 384, 384)
    with torch.no_grad():
        ref = wrapper(sample)
    tflite_outs = run_tflite(sample.numpy())
    mapping = ect.match_outputs(ref, tflite_outs)
    order = [None] * len(ref)
    for ti, rj in mapping.items():
        order[rj] = ti
    print(f"[diag] mapping (torch idx -> tflite idx): {order}")

    # --- real images ---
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

    # accumulators
    diff_max = {nm: 0.0 for nm in NAMES}
    diff_mean = {nm: [] for nm in NAMES}
    # mapping check on real images: best torch match per tflite output
    real_match_votes = {i: {} for i in range(9)}
    torch_pre = np.zeros(3, dtype=int)
    tfl_pre = np.zeros(3, dtype=int)
    torch_post, tfl_post = [], []
    torch_w, tfl_w, torch_h, tfl_h = [], [], [], []
    torch_scores, tfl_scores = [], []
    torch_reg, tfl_reg = [], []
    torch_cls_max, tfl_cls_max = [], []

    for k, im in enumerate(images):
        path = os.path.join(images_dir, im["file_name"])
        img = Image.open(path).convert("RGB")
        arr = np.asarray(img.resize((384, 384), Image.BILINEAR),
                         dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
        with torch.no_grad():
            cls_out, reg_out, ctr_out, _ = model(tensor)
        torch_raw = [c.numpy() for c in cls_out] + \
            [r.numpy() for r in reg_out] + [c.numpy() for c in ctr_out]
        raw = run_tflite(arr.transpose(2, 0, 1)[None, ...])

        # per-output diffs under the kernel mapping
        for rj, nm in enumerate(NAMES):
            t = raw[order[rj]]
            r = torch_raw[rj]
            d = np.abs(t - r)
            diff_max[nm] = max(diff_max[nm], float(d.max()))
            diff_mean[nm].append(float(d.mean()))

        # mapping check: which torch output is each tflite output
        # closest to ON THIS REAL IMAGE?
        for ti in range(9):
            best, best_d = None, np.inf
            for rj in range(9):
                if raw[ti].shape != torch_raw[rj].shape:
                    continue
                d = float(np.abs(raw[ti] - torch_raw[rj]).mean())
                if d < best_d:
                    best, best_d = rj, d
            real_match_votes[ti][best] = \
                real_match_votes[ti].get(best, 0) + 1

        # per-level pre-NMS counts + stats
        for lvl in range(3):
            cs_t = 1 / (1 + np.exp(-torch_raw[lvl]))
            cs_f = 1 / (1 + np.exp(-raw[order[lvl]]))
            torch_pre[lvl] += int((cs_t > args.thresh).sum())
            tfl_pre[lvl] += int((cs_f > args.thresh).sum())
            torch_scores.append(cs_t.max())
            tfl_scores.append(cs_f.max())
            torch_reg.append(float(torch_raw[3 + lvl].mean()))
            tfl_reg.append(float(raw[order[3 + lvl]].mean()))
        # decoded boxes both paths
        b_t, s_t = ec.predict_boxes(model, tensor, 384, args.thresh,
                                    0.5, 100, True)
        b_t = b_t.numpy()
        cls_list = [raw[order[i]] for i in range(3)]
        reg_list = [raw[order[3 + i]] for i in range(3)]
        ctr_list = [raw[order[6 + i]] for i in range(3)]
        b_f, s_f = ect.decode_numpy(
            cls_list, reg_list, ctr_list, FaceBlurNet.STRIDES,
            384, args.thresh, 0.5, 100, True)
        torch_post.append(len(b_t))
        tfl_post.append(len(b_f))
        if len(b_t):
            torch_w.append((b_t[:, 2] - b_t[:, 0]).mean())
            torch_h.append((b_t[:, 3] - b_t[:, 1]).mean())
        if len(b_f):
            tfl_w.append((b_f[:, 2] - b_f[:, 0]).mean())
            tfl_h.append((b_f[:, 3] - b_f[:, 1]).mean())
        if (k + 1) % 5 == 0:
            print(f"[diag] {k + 1}/{len(images)} images", flush=True)

    n = len(images)
    print("\n===== RAW OUTPUT DIFFS (torch vs tflite, mapped) =====")
    for nm in NAMES:
        print(f"  {nm:7s} max_diff={diff_max[nm]:9.3f} "
              f"mean_diff={np.mean(diff_mean[nm]):.4f}")
    print("\n===== MAPPING CHECK ON REAL IMAGES =====")
    print("  (tflite idx -> torch idx votes across images; "
          "kernel mapping in parens)")
    for ti in range(9):
        votes = real_match_votes[ti]
        best = max(votes, key=votes.get)
        print(f"  tflite {ti} -> torch {best} "
              f"({votes[best]}/{n} images)  kernel said {mapping[ti]}"
              f"{'  <-- MISMATCH' if best != mapping[ti] else ''}")
    print("\n===== PRE-NMS COUNTS (score > %.2f, total over %d imgs) ====="
          % (args.thresh, n))
    for lvl, nm in enumerate(["p3", "p4", "p5"]):
        print(f"  {nm}: torch {torch_pre[lvl]:6d}   "
              f"tflite {tfl_pre[lvl]:6d}")
    print(f"  TOTAL: torch {torch_pre.sum()}   tflite {tfl_pre.sum()}")
    print("\n===== POST-NMS BOXES / IMAGE =====")
    print(f"  torch  mean {np.mean(torch_post):.2f} "
          f"(min {min(torch_post)}, max {max(torch_post)})")
    print(f"  tflite mean {np.mean(tfl_post):.2f} "
          f"(min {min(tfl_post)}, max {max(tfl_post)})")
    print("\n===== MEAN BOX SIZE (px, 384 input) =====")
    print(f"  torch  w={np.mean(torch_w):.1f} h={np.mean(torch_h):.1f}")
    print(f"  tflite w={np.mean(tfl_w):.1f} h={np.mean(tfl_h):.1f}")
    print("\n===== CLS SCORE STATS =====")
    print(f"  torch  max sigmoid(cls) per level-image: "
          f"mean {np.mean(torch_scores):.3f}")
    print(f"  tflite max sigmoid(cls) per level-image: "
          f"mean {np.mean(tfl_scores):.3f}")
    print("\n===== REG MEAN VALUE =====")
    print(f"  torch  mean reg {np.mean(torch_reg):.2f}")
    print(f"  tflite mean reg {np.mean(tfl_reg):.2f}")


if __name__ == "__main__":
    main()
