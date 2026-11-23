#!/usr/bin/env python3
"""Local test for eval_coverage_tflite.py's numpy decode (NO TF).

TensorFlow is NOT installed on this VM, so the TFLite interpreter
path cannot run locally. What CAN be tested: the numpy decode +
coverage math, by feeding TORCH model outputs (as numpy arrays)
through eval_coverage_tflite.decode_numpy + face_coverage and
comparing against eval_coverage.py's torch predict_boxes +
face_coverage on the same images. They must agree (same boxes,
same coverage) — the only difference in the kernel is that the
raw outputs come from the .tflite instead of torch.

Run: ~/workspace/bg-removal-venv/bin/python scratch/test_tflite_coverage_decode.py
"""
import json
import os
import sys

import numpy as np
from PIL import Image

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "code"))
import eval_coverage as ec  # noqa: E402
import eval_coverage_tflite as ect  # noqa: E402
from model import FaceBlurNet  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
CKPT = os.path.join(ROOT, "kaggle/train-v4/output/checkpoints/best.pt")
COCO = os.path.join(ROOT, "scratch/wider-val/annotations.json")
IMAGES = os.path.join(ROOT, "scratch/wider-val/images")
LIMIT = 10
IMG_SIZE = 384
THRESH = 0.15


def main():
    with open(COCO) as f:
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
              if boxes_by_image.get(im["id"])][:LIMIT]

    state = torch.load(CKPT, map_location="cpu")
    model = FaceBlurNet(with_embed=False)
    model.load_state_dict(state["model_state"])
    model.eval()

    n_faces = n_cov_torch = n_cov_np = 0
    max_box_diff = 0.0
    for im in images:
        path = os.path.join(IMAGES, im["file_name"])
        img = Image.open(path).convert("RGB")
        w0, h0 = img.size
        arr = np.asarray(img.resize((IMG_SIZE, IMG_SIZE),
                                    Image.BILINEAR),
                         dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
        with torch.no_grad():
            cls_out, reg_out, ctr_out, _ = model(tensor)
        # Torch path (eval_coverage).
        b_t, s_t = ec.predict_boxes(model, tensor, IMG_SIZE, THRESH,
                                    0.5, 100, True)
        b_t = b_t.numpy()
        # Numpy path (eval_coverage_tflite) on the SAME raw outputs.
        cls_list = [c.numpy() for c in cls_out]
        reg_list = [r.numpy() for r in reg_out]
        ctr_list = [c.numpy() for c in ctr_out]
        b_n, s_n = ect.decode_numpy(
            cls_list, reg_list, ctr_list, FaceBlurNet.STRIDES,
            IMG_SIZE, THRESH, 0.5, 100, True)
        # Compare: same count, same boxes (order may differ on ties).
        assert len(b_t) == len(b_n), \
            f"{im['file_name']}: torch {len(b_t)} vs numpy {len(b_n)}"
        if len(b_t):
            # Sort both by score desc, then compare.
            o_t = np.argsort(-s_t.numpy())
            o_n = np.argsort(-s_n)
            d = float(np.abs(b_t[o_t] - b_n[o_n]).max())
            max_box_diff = max(max_box_diff, d)
        # Coverage agreement (rescale to original coords first).
        for b in (b_t, b_n):
            b[:, [0, 2]] *= w0 / IMG_SIZE
            b[:, [1, 3]] *= h0 / IMG_SIZE
        for face in boxes_by_image[im["id"]]:
            n_faces += 1
            f_t, c_t, _ = ec.face_coverage(face, b_t)
            f_n, c_n, _ = ect.face_coverage(face, b_n)
            assert abs(f_t - f_n) < 1e-4, "area-frac mismatch"
            assert c_t == c_n, "centre-inside mismatch"
            if f_t >= 0.5 or c_t:
                n_cov_torch += 1
            if f_n >= 0.5 or c_n:
                n_cov_np += 1
    print(f"{LIMIT} images, {n_faces} faces")
    print(f"coverage torch-path: {n_cov_torch}/{n_faces} = "
          f"{n_cov_torch / n_faces:.4f}")
    print(f"coverage numpy-path: {n_cov_np}/{n_faces} = "
          f"{n_cov_np / n_faces:.4f}")
    print(f"max box-coord diff torch-vs-numpy decode: {max_box_diff:.2e}")
    assert n_cov_torch == n_cov_np, "coverage mismatch"
    assert max_box_diff < 1e-3, "box decode mismatch"
    print("TFLITE-COVERAGE NUMPY DECODE TEST PASSED "
          "(TF interpreter path itself is kernel-only)")


if __name__ == "__main__":
    main()
