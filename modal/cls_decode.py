#!/usr/bin/env python3
"""Cls-only decode for FaceBlurNet eval (the v2-adopted scoring rule).

train.py's decode_detections scores every location as
sigmoid(cls) * sigmoid(ctr). The centerness branch is PROVEN frozen
(v1/v2: ctr loss flat 0.603 -> 0.557 despite proper LR), and the
multiplication drags true faces to the noise floor (median final
score 0.155, 22% of true faces below the 0.05 threshold). The v2
local eval (scratch/eval_v2_local.py) measured cls-only mAP 0.2856
> sqrt 0.2822 > prod 0.2723 on WIDER-200, and cls@0.30 cut false
positives 5.7x vs prod@0.05 (346 vs 1,977 FP). Scoring rule is
cls-only from v2 on — see STATUS.md.

This module mirrors train.decode_detections EXACTLY (same boxes,
same NMS, same max_detections, same embedding gathering) except the
score is sigmoid(cls) alone. It does NOT modify code/train.py:
run_eval.py monkeypatches the eval scripts' decode_detections
binding to this function at runtime.

Keep in sync with train.decode_detections (same signature).
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train import level_locations, nms  # noqa: E402


@torch.no_grad()
def decode_detections_cls(cls_out, reg_out, ctr_out, model, cfg,
                          emb_out=None):
    """Inference decode with CLS-ONLY scoring.

    Identical to train.decode_detections except scores are
    sigmoid(cls) — the centerness map is ignored (it is never
    learned, so multiplying by it only adds noise). ctr_out is
    accepted for signature compatibility and unused.
    """
    device = cls_out[0].device
    batch = cls_out[0].shape[0]
    results = []
    for i in range(batch):
        boxes_all, scores_all = [], []
        for lvl in range(len(cls_out)):
            cls_l = cls_out[lvl][i]   # (1, H, W)
            reg_l = reg_out[lvl][i]   # (4, H, W)
            _, h, w = cls_l.shape
            locs = level_locations(h, w, model.STRIDES[lvl], device)
            # CLS-ONLY: no centerness multiplication.
            scores = torch.sigmoid(cls_l).reshape(-1)
            reg = reg_l.permute(1, 2, 0).reshape(-1, 4)
            boxes = torch.stack([
                locs[:, 0] - reg[:, 0], locs[:, 1] - reg[:, 1],
                locs[:, 0] + reg[:, 2], locs[:, 1] + reg[:, 3]], dim=1)
            boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0, cfg["img_size"])
            boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0, cfg["img_size"])
            keep = scores > cfg["score_thresh"]
            if not keep.any():
                continue
            boxes_all.append(boxes[keep])
            scores_all.append(scores[keep])
        if not boxes_all:
            results.append({"boxes": torch.zeros(0, 4, device=device),
                            "scores": torch.zeros(0, device=device),
                            "embeddings": None})
            continue
        boxes = torch.cat(boxes_all)
        scores = torch.cat(scores_all)
        keep = nms(boxes, scores, cfg["nms_thresh"])
        keep = keep[:cfg["max_detections"]]
        det = {"boxes": boxes[keep], "scores": scores[keep],
               "embeddings": None}
        if emb_out is not None:
            # Gather the P3 embedding at each detection centre.
            emb = emb_out[i]  # (128, H/8, W/8)
            _, eh, ew = emb.shape
            cx = ((boxes[keep, 0] + boxes[keep, 2]) / 2 /
                  model.STRIDES[0]).long().clamp(0, ew - 1)
            cy = ((boxes[keep, 1] + boxes[keep, 3]) / 2 /
                  model.STRIDES[0]).long().clamp(0, eh - 1)
            det["embeddings"] = emb[:, cy, cx].t()  # (K, 128), normalised
        results.append(det)
    return results
