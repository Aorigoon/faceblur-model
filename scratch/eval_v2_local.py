#!/usr/bin/env python3
"""V2 LOCAL eval (no Kaggle): runs v2 best.pt on CPU.

Part A — WIDER val subset (200 imgs): mAP@0.5 under three scoring
rules (cls*ctr [v1/v2 default] vs cls-only vs cls*sqrt(ctr)), all at
threshold 0.05, plus precision/recall at operating points. Answers:
is the scoring rule (not the centerness branch) the calibration fix?

Part B — the 12 vlog demo 'before' frames: render blurred versions
with v2 best.pt under two rules (prod@0.05, cls-only@0.30) with the
v2 max-box filter (0.6) + per-box blur radius, so the two v1 failures
(London t19s couple unblurred; Tokyo crowd smear) can be eye-checked
on the exact frames.

Run: ~/workspace/bg-removal-venv/bin/python eval_v2_local.py
Outputs: eval/v2-local-results.json, eval/v2-demo-frames/*.jpg
"""
import json
import os
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, "/home/hatch/workspace/faceblur-model/code")
from model import FaceBlurNet  # noqa: E402
import train as T  # noqa: E402
from tracker import FaceTracker  # noqa: E402

BASE = "/home/hatch/workspace/faceblur-model"
CKPT = os.path.join(BASE, "kaggle/train-v2/output/checkpoints/best.pt")
WIDER_DIR = os.path.join(BASE, "scratch/wider-val")
DEMO_DIR = os.path.join(BASE, "eval/demo-frames")
OUT_DIR = os.path.join(BASE, "eval/v2-demo-frames")
IMG_SIZE = 384
N_WIDER = 200


def decode_rule(cls_out, reg_out, ctr_out, model, rule, thresh,
                max_det=100):
    """Single-image decode (batch 1) with a configurable scoring rule."""
    device = cls_out[0].device
    boxes_all, scores_all = [], []
    for lvl in range(len(cls_out)):
        cls_l = cls_out[lvl][0]
        reg_l = reg_out[lvl][0]
        ctr_l = ctr_out[lvl][0]
        _, h, w = cls_l.shape
        locs = T.level_locations(h, w, model.STRIDES[lvl], device)
        cls_sig = torch.sigmoid(cls_l).reshape(-1)
        ctr_sig = torch.sigmoid(ctr_l).reshape(-1)
        if rule == "prod":
            scores = cls_sig * ctr_sig
        elif rule == "cls":
            scores = cls_sig
        elif rule == "sqrt":
            scores = cls_sig * torch.sqrt(ctr_sig)
        else:
            raise ValueError(rule)
        reg = reg_l.permute(1, 2, 0).reshape(-1, 4)
        boxes = torch.stack([
            locs[:, 0] - reg[:, 0], locs[:, 1] - reg[:, 1],
            locs[:, 0] + reg[:, 2], locs[:, 1] + reg[:, 3]], dim=1)
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0, IMG_SIZE)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0, IMG_SIZE)
        keep = scores > thresh
        if not keep.any():
            continue
        boxes_all.append(boxes[keep])
        scores_all.append(scores[keep])
    if not boxes_all:
        return (torch.zeros(0, 4), torch.zeros(0))
    boxes = torch.cat(boxes_all)
    scores = torch.cat(scores_all)
    keep = T.nms(boxes, scores, 0.5)
    keep = keep[:max_det]
    return boxes[keep], scores[keep]


def pr_at_thresholds(dets, gts, npos, thresholds):
    """Precision/recall at operating thresholds from ranked detections.

    dets: list of (score, img_idx, box). Greedy match by score order.
    """
    out = {}
    for th in thresholds:
        matched = {i: np.zeros(len(b), dtype=bool)
                   for i, b in gts.items()}
        tp = fp = 0
        for score, img, box in sorted(dets, key=lambda t: -t[0]):
            if score < th:
                break
            gt = gts.get(img)
            hit = False
            if gt is not None and len(gt):
                ious = T._box_iou(box, np.array(gt))
                j = int(np.argmax(ious))
                if ious[j] >= 0.5 and not matched[img][j]:
                    matched[img][j] = True
                    hit = True
            if hit:
                tp += 1
            else:
                fp += 1
        prec = tp / max(tp + fp, 1)
        rec = tp / max(npos, 1)
        out[str(th)] = {"precision": round(prec, 3),
                        "recall": round(rec, 3), "tp": tp, "fp": fp}
    return out


def part_a_wider(model):
    print("[A] WIDER val subset mAP — 3 scoring rules", flush=True)
    cfg = dict(T.CFG)
    cfg.update(data_dir=WIDER_DIR, val_subset=N_WIDER,
               img_size=IMG_SIZE)
    index = T.build_index(cfg, "val")
    ds = T.FaceDataset(index, IMG_SIZE, augment=False)
    rules = ["prod", "cls", "sqrt"]
    dets = {r: [] for r in rules}
    gts = {}
    npos = 0
    giant = {r: 0 for r in rules}
    total_det = {r: 0 for r in rules}
    with torch.no_grad():
        for k in range(len(index)):
            img_t, tgt = ds[k]
            cls_out, reg_out, ctr_out, _ = model(img_t.unsqueeze(0))
            gt = tgt["boxes"].numpy()
            gts[k] = gt
            npos += len(gt)
            for r in rules:
                boxes, scores = decode_rule(
                    cls_out, reg_out, ctr_out, model, r, 0.05)
                total_det[r] += len(boxes)
                for box, s in zip(boxes.numpy(), scores.numpy()):
                    dets[r].append((float(s), k, box))
                    w = box[2] - box[0]
                    h = box[3] - box[1]
                    if w > 0.6 * IMG_SIZE or h > 0.6 * IMG_SIZE:
                        giant[r] += 1
            if (k + 1) % 50 == 0:
                print(f"[A] {k + 1}/{len(index)} images", flush=True)
    results = {}
    for r in rules:
        matched = {i: np.zeros(len(b), dtype=bool)
                   for i, b in gts.items()}
        matches = []
        for score, img, box in dets[r]:
            gt = gts.get(img)
            is_tp = False
            if gt is not None and len(gt):
                ious = T._box_iou(box, np.array(gt))
                j = int(np.argmax(ious))
                if ious[j] >= 0.5 and not matched[img][j]:
                    matched[img][j] = True
                    is_tp = True
            matches.append((score, is_tp))
        ap = T._ap_from_matches(matches, npos)
        pr = pr_at_thresholds(dets[r], gts, npos,
                              [0.05, 0.15, 0.30, 0.50])
        results[r] = {"map50": round(ap, 4),
                      "detections": total_det[r],
                      "giant_boxes": giant[r],
                      "pr": pr}
        print(f"[A] rule={r}: mAP@0.5={ap:.4f} "
              f"dets={total_det[r]} giant={giant[r]}", flush=True)
        for th, v in pr.items():
            print(f"      thresh {th}: P={v['precision']} "
                  f"R={v['recall']} (tp={v['tp']} fp={v['fp']})",
                  flush=True)
    results["_meta"] = {"images": len(index), "gt_faces": npos,
                        "decode_thresh": 0.05}
    return results


def part_b_demo_frames(model):
    print("[B] demo frames — v2 blur render", flush=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    tracker = FaceTracker(fps=30.0, grace_period_s=0.6)
    befores = sorted(f for f in os.listdir(DEMO_DIR)
                     if f.endswith("_before.jpg"))
    summary = {}
    rules = [("prod", 0.05), ("cls", 0.30)]
    for fname in befores:
        pil = Image.open(os.path.join(DEMO_DIR, fname)).convert("RGB")
        w0, h0 = pil.size
        arr = np.asarray(
            pil.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR),
            dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
        with torch.no_grad():
            cls_out, reg_out, ctr_out, _ = model(tensor)
        slug = fname.replace("_before.jpg", "")
        summary[slug] = {"size": [w0, h0]}
        for rule, thresh in rules:
            boxes, scores = decode_rule(
                cls_out, reg_out, ctr_out, model, rule, thresh)
            # rescale to original pixels + max-box filter (0.6)
            kept, dropped = [], 0
            for box, s in zip(boxes.numpy(), scores.numpy()):
                x1 = box[0] / IMG_SIZE * w0
                y1 = box[1] / IMG_SIZE * h0
                x2 = box[2] / IMG_SIZE * w0
                y2 = box[3] / IMG_SIZE * h0
                bw, bh = x2 - x1, y2 - y1
                if bw > 0.6 * w0 or bh > 0.6 * h0:
                    dropped += 1
                    continue
                kept.append({"box": [float(x1), float(y1), float(x2),
                                     float(y2)],
                             "allowlisted": False,
                             "score": round(float(s), 3)})
            out_img = tracker.apply_blur(pil, kept)
            out_name = f"{slug}_v2_{rule}{thresh}_after.jpg"
            out_img.save(os.path.join(OUT_DIR, out_name), quality=90)
            summary[slug][f"{rule}@{thresh}"] = {
                "detections": len(boxes),
                "kept_after_maxbox": len(kept),
                "dropped_oversize": dropped,
                "scores": [b["score"] for b in kept],
            }
            print(f"[B] {slug} {rule}@{thresh}: "
                  f"{len(boxes)} dets, {len(kept)} kept, "
                  f"{dropped} oversize dropped", flush=True)
    return summary


def main():
    torch.set_num_threads(4)
    model = FaceBlurNet(with_embed=False)
    state = torch.load(CKPT, map_location="cpu")
    model.load_state_dict(state["model_state"])
    model.eval()
    print(f"[run] loaded {CKPT} (epoch {state['epoch']}, "
          f"best_map {state.get('best_map'):.4f})", flush=True)
    res_a = part_a_wider(model)
    res_b = part_b_demo_frames(model)
    out = {"wider200": res_a, "demo_frames": res_b,
           "ckpt_epoch": state["epoch"],
           "ckpt_best_map": state.get("best_map")}
    with open(os.path.join(BASE, "eval/v2-local-results.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("[run] DONE — eval/v2-local-results.json + "
          "eval/v2-demo-frames/", flush=True)


if __name__ == "__main__":
    main()
