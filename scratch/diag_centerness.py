#!/usr/bin/env python3
"""V2 diagnostic: why did the centerness branch never learn?

Loads v1 best.pt, runs forward on WIDER val images (CPU), and compares
predicted centerness vs the FCOS centerness targets on positive
locations. Also reports the constant-predictor BCE baseline: if the
branch's BCE ~ baseline, it learned nothing but the mean.

Run with the bg-removal venv python (CPU torch):
  ~/workspace/bg-removal-venv/bin/python diag_centerness.py
"""
import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/hatch/workspace/faceblur-model/code")
from model import FaceBlurNet  # noqa: E402
import train as T  # noqa: E402

DATA_DIR = "/home/hatch/workspace/faceblur-model/scratch/wider-val"
CKPT = "/home/hatch/workspace/faceblur-model/kaggle/train-v1/output/checkpoints/best.pt"
N_IMAGES = 60
IMG_SIZE = 384


def main():
    # build_index expects val.json; dataset ships annotations.json
    val_json = os.path.join(DATA_DIR, "val.json")
    if not os.path.exists(val_json):
        ann = os.path.join(DATA_DIR, "annotations.json")
        assert os.path.exists(ann), f"no annotations.json in {DATA_DIR}"
        with open(ann) as f:
            coco = json.load(f)
        with open(val_json, "w") as f:
            json.dump(coco, f)
        print("[diag] copied annotations.json -> val.json")
    cfg = dict(T.CFG)
    cfg.update(data_dir=DATA_DIR, val_subset=N_IMAGES, img_size=IMG_SIZE)
    index = T.build_index(cfg, "val")
    print(f"[diag] {len(index)} val images")

    model = FaceBlurNet(with_embed=False)
    state = torch.load(CKPT, map_location="cpu")
    model.load_state_dict(state["model_state"])
    model.eval()
    # Is the ctr head dead? Print its weight norm.
    ctr_w = model.head.ctr_pred.weight.detach()
    print(f"[diag] ctr_pred weight: norm={ctr_w.norm():.4f} "
          f"mean={ctr_w.mean():.5f} std={ctr_w.std():.5f} "
          f"bias={model.head.ctr_pred.bias.item():.4f}")
    cls_w = model.head.cls_pred.weight.detach()
    print(f"[diag] cls_pred weight: norm={cls_w.norm():.4f} "
          f"std={cls_w.std():.5f} bias={model.head.cls_pred.bias.item():.4f}")

    ds = T.FaceDataset(index, IMG_SIZE, augment=False)
    all_tgt, all_pred, all_cls_pos = [], [], []
    all_cls_neg = []
    per_level = {0: [], 1: [], 2: []}
    n_pos_total = 0
    with torch.no_grad():
        for k in range(len(index)):
            img_t, tgt = ds[k]
            cls_out, reg_out, ctr_out, _ = model(img_t.unsqueeze(0))
            for lvl in range(3):
                cls_l = cls_out[lvl][0]
                ctr_l = ctr_out[lvl][0]
                _, h, w = cls_l.shape
                locs = T.level_locations(h, w, model.STRIDES[lvl],
                                         torch.device("cpu"))
                cls_t, reg_t, ctr_t, pos = T.compute_targets(
                    locs, tgt["boxes"], tgt["labels"],
                    model.REG_RANGES[lvl], 1)
                if not pos.any():
                    continue
                pred = torch.sigmoid(
                    ctr_l.permute(1, 2, 0).reshape(-1))[pos]
                all_tgt.append(ctr_t[pos].numpy())
                all_pred.append(pred.numpy())
                per_level[lvl].append(
                    (ctr_t[pos].numpy(), pred.numpy()))
                n_pos_total += int(pos.sum())
                cls_sig = torch.sigmoid(
                    cls_l.permute(1, 2, 0).reshape(-1))
                all_cls_pos.append(cls_sig[pos].numpy())
                neg = cls_sig[~pos].numpy()
                if len(neg):
                    all_cls_neg.append(
                        neg[np.random.RandomState(k).choice(
                            len(neg), size=min(200, len(neg)),
                            replace=False)])
    tgt = np.concatenate(all_tgt)
    pred = np.concatenate(all_pred)
    cls_pos = np.concatenate(all_cls_pos)
    cls_neg = np.concatenate(all_cls_neg)
    print(f"\n[diag] positive locations: {n_pos_total} over "
          f"{len(index)} images")
    print(f"[diag] TARGET centerness: mean={tgt.mean():.3f} "
          f"median={np.median(tgt):.3f} std={tgt.std():.3f} "
          f"frac>0.5={(tgt > 0.5).mean():.3f} "
          f"frac<0.2={(tgt < 0.2).mean():.3f}")
    print(f"[diag] PREDICTED centerness: mean={pred.mean():.3f} "
          f"median={np.median(pred):.3f} std={pred.std():.3f} "
          f"min={pred.min():.3f} max={pred.max():.3f}")
    corr = np.corrcoef(tgt, pred)[0, 1]
    print(f"[diag] Pearson corr(pred, target) = {corr:.3f}")
    # BCE of the actual predictions vs constant predictor at mean target
    eps = 1e-7
    p = np.clip(pred, eps, 1 - eps)
    bce_actual = -(tgt * np.log(p) + (1 - tgt) * np.log(1 - p)).mean()
    m = float(np.clip(tgt.mean(), eps, 1 - eps))
    bce_const = -(tgt * math.log(m) + (1 - tgt) * math.log(1 - m)).mean()
    print(f"[diag] BCE actual={bce_actual:.4f}  "
          f"BCE constant-predictor={bce_const:.4f}  "
          f"gain={bce_const - bce_actual:.4f}")
    print(f"[diag] cls sigmoid on POSITIVES: mean={cls_pos.mean():.3f} "
          f"median={np.median(cls_pos):.3f} "
          f"frac>0.5={(cls_pos > 0.5).mean():.3f}")
    print(f"[diag] cls sigmoid on NEGATIVES (sample): "
          f"mean={cls_neg.mean():.4f} p99={np.percentile(cls_neg, 99):.4f} "
          f"frac>0.05={(cls_neg > 0.05).mean():.4f}")
    final_score = cls_pos * pred
    print(f"[diag] FINAL score (cls*ctr) on positives: "
          f"mean={final_score.mean():.3f} "
          f"median={np.median(final_score):.3f} "
          f"frac>0.30={(final_score > 0.30).mean():.3f} "
          f"frac<0.05={(final_score < 0.05).mean():.3f}")
    for lvl in range(3):
        if not per_level[lvl]:
            continue
        t = np.concatenate([a for a, _ in per_level[lvl]])
        pr = np.concatenate([b for _, b in per_level[lvl]])
        c = np.corrcoef(t, pr)[0, 1] if len(t) > 2 else float("nan")
        print(f"[diag] level P{lvl + 3}: n={len(t)} "
              f"tgt_mean={t.mean():.3f} pred_mean={pr.mean():.3f} "
              f"pred_std={pr.std():.3f} corr={c:.3f}")


if __name__ == "__main__":
    main()
