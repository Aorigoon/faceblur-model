#!/usr/bin/env python3
"""
FaceBlurNet training — v1 is DETECTION-FIRST.

Trains the unified face model FROM SCRATCH (random init, NO pretrained
weights — Zain's lab rule, same as the TS1 restaurant model).

v1 (this file, default): detection only — FCOS-style anchor-free face
detection (1 class), trained on commercially cleared data (Open Images
V7 / MIAP / FairFace). See ../DATA-LICENSES.md.

The embedding head (128-d, ArcFace) stays in the architecture
(model.py) and the --embed flag exists, but embedding TRAINING is
blocked in v1: no clean commercial identity-labelled dataset exists
(DigiFace-1M explicitly bans commercial models trained on it;
VGGFace2/CASIA/CelebA/FFHQ are research-only or withdrawn; DCFace /
Vec2Face publish no licence). Passing --embed fails fast with a clear
message until a clean data path exists (own 3DMM renders, consented
collection, paid licence, or SFace-teacher — see DATA-LICENSES.md).
The tracker (tracker.py) already supports embeddings when they exist,
so the inference path is ready for phase 2.

Data layout (--data-dir):
    train.json          COCO-format: images + annotations (face boxes)
    val.json            COCO-format (eval)
    images/...          image files (file_name is resolved relative to
                        --data-dir, then --data-dir/images/, then
                        --data-dir/<split>/)
Annotations: bbox [x, y, w, h] in pixels; every non-crowd annotation
is class "face". No identity fields are read in v1.

Patterns reused from the TS1 trainer (restaurant-ai/train.py):
argparse config, fp32 loss (box areas overflow fp16), loss guard
(abort after 10 non-finite losses), checkpoint every N epochs + best
+ final, auto-resume, AMP GradScaler on CUDA, warmup + cosine LR.

Smoke test (no data needed, CPU):
    python train.py --dummy --epochs 1 --train-subset 8 --val-subset 4 \
        --batch-size 2 --img-size 320 --device cpu --allow-cpu \
        --ckpt-dir /tmp/fb-smoke
"""

import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
from PIL import Image, ImageDraw

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import FaceBlurNet, count_params  # noqa: E402

# AMP: torch.cuda.amp works across torch 2.x versions.
try:
    from torch.cuda.amp import GradScaler, autocast
except ImportError:  # very old torch fallback
    from torch.amp import GradScaler, autocast  # type: ignore

# --- config ---

CFG = dict(
    data_dir="./data",
    ckpt_dir="./checkpoints",
    demo_dir="./demo",
    img_size=384,
    num_classes=1,              # single class: face
    train_subset=0,             # 0 = use all images in train.json
    val_subset=500,
    batch_size=32,
    epochs=30,
    lr=1e-3,
    weight_decay=1e-4,
    warmup_steps=1000,
    num_workers=4,
    seed=42,
    resume=True,
    save_every=2,               # checkpoint every N epochs (+ best + final)
    embed=False,                # v1 default: detection-only (see header)
    embed_weight=1.0,           # phase 2: weight of the ArcFace loss
    arcface_s=30.0,             # phase 2: ArcFace scale
    arcface_m=0.5,              # phase 2: ArcFace margin (radians)
    score_thresh=0.05,
    nms_thresh=0.5,
    max_detections=100,
    center_radius=0.0,          # v2: FCOS center sampling radius
                                # (x stride); 0 = disabled (v1)
    ctr_weight=1.0,             # v2: weight of the centerness loss
    reset_scheduler=False,      # v3: on resume, discard the loaded
                                # scheduler and start a FRESH cosine
                                # from reset_lr over the NEW epochs only
                                # (see train() — the resumed schedule
                                # from v2 best.pt would start at
                                # ~5.3e-4 and never reach the low-LR
                                # tail; the reset gives 3e-4 -> ~0)
    reset_lr=3e-4,              # v3: base LR of the fresh schedule
    reset_best_map=False,       # v4: on resume, discard the loaded
                                # best_map and restart the best.pt bar
                                # at 0. Needed when the new run trains
                                # a DIFFERENT target (v4 person-upper-
                                # part vs v2 face): the old bar
                                # (0.35503) is on another scale and
                                # could block best.pt saving entirely
                                # (v3 stage 1 saved NO best.pt).
    allow_cpu=False,
    device="cuda",
)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# --- data ---

def resolve_image_path(data_dir, split, file_name):
    """Find an image file under the data dir (several layouts accepted)."""
    cands = [
        os.path.join(data_dir, file_name),
        os.path.join(data_dir, "images", file_name),
        os.path.join(data_dir, split, file_name),
        os.path.join(data_dir, "images", split, file_name),
    ]
    for c in cands:
        if os.path.exists(c):
            return c
    return cands[0]  # default guess (open() will raise a clear error)


def build_index(cfg, split):
    """Read COCO-format <split>.json -> list of {file, width, height,
    boxes [[x1,y1,x2,y2]], labels [0]}. All non-crowd annotations are
    faces (single class). Identity fields are NOT read in v1."""
    assert split in ("train", "val")
    data_dir = cfg["data_dir"]
    ann_path = os.path.join(data_dir, f"{split}.json")
    print(f"[data] parsing {ann_path} ...", flush=True)
    with open(ann_path) as f:
        coco = json.load(f)

    boxes_by_image = {}
    for ann in coco["annotations"]:
        if ann.get("iscrowd", 0):
            continue
        x, y, w, h = ann["bbox"]
        if w < 2 or h < 2:  # degenerate box
            continue
        boxes_by_image.setdefault(ann["image_id"], []).append(
            [x, y, x + w, y + h])

    index = []
    missing = 0
    for img in coco["images"]:
        boxes = boxes_by_image.get(img["id"])
        if not boxes:
            continue
        path = resolve_image_path(data_dir, split, img["file_name"])
        if not os.path.exists(path):
            missing += 1
            continue
        index.append({
            "file": path,
            "width": img["width"],
            "height": img["height"],
            "boxes": [list(map(float, b)) for b in boxes],
            "labels": [0] * len(boxes),
        })
    if missing:
        print(f"[data] WARNING: {missing} images in {split}.json not "
              f"found on disk — skipped", flush=True)
    n_target = cfg["train_subset"] if split == "train" else cfg["val_subset"]
    rng = random.Random(cfg["seed"] + (0 if split == "train" else 1000))
    rng.shuffle(index)
    if n_target and len(index) > n_target:
        index = index[:n_target]
    print(f"[data] {split}: {len(index)} images "
          f"({sum(len(i['boxes']) for i in index)} faces)", flush=True)
    return index


def build_dummy_index(n_images, img_size, seed=0):
    """Synthetic index for --dummy smoke tests (no data files needed).
    Images are generated on the fly by DummyFaceDataset."""
    rng = random.Random(seed)
    index = []
    for _ in range(n_images):
        n_boxes = rng.randint(1, 3)
        boxes = []
        for _ in range(n_boxes):
            w = rng.uniform(24, 120)
            h = rng.uniform(24, 120)
            x = rng.uniform(0, img_size - w)
            y = rng.uniform(0, img_size - h)
            boxes.append([x, y, x + w, y + h])
        index.append({"file": None, "width": img_size,
                      "height": img_size, "boxes": boxes,
                      "labels": [0] * len(boxes)})
    return index


class FaceDataset(Dataset):
    """Face detection dataset: resize to square, scale boxes, light aug."""

    def __init__(self, index, img_size=384, augment=False):
        self.index = index
        self.img_size = img_size
        self.augment = augment

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        item = self.index[i]
        img = Image.open(item["file"]).convert("RGB")
        w0, h0 = item["width"], item["height"]
        boxes = torch.tensor(item["boxes"], dtype=torch.float32)
        labels = torch.tensor(item["labels"], dtype=torch.int64)

        sx, sy = self.img_size / w0, self.img_size / h0
        img = img.resize((self.img_size, self.img_size), Image.BILINEAR)
        boxes[:, [0, 2]] *= sx
        boxes[:, [1, 3]] *= sy

        if self.augment:
            if random.random() < 0.5:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
                x1 = boxes[:, 0].clone()
                x2 = boxes[:, 2].clone()
                boxes[:, 0] = self.img_size - x2
                boxes[:, 2] = self.img_size - x1
            if random.random() < 0.5:
                from PIL import ImageEnhance
                img = ImageEnhance.Brightness(img).enhance(
                    random.uniform(0.8, 1.2))
                img = ImageEnhance.Contrast(img).enhance(
                    random.uniform(0.8, 1.2))

        boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0, self.img_size)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0, self.img_size)
        keep = (boxes[:, 2] - boxes[:, 0] > 1) & \
               (boxes[:, 3] - boxes[:, 1] > 1)
        boxes, labels = boxes[keep], labels[keep]

        arr = np.asarray(img, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
        return tensor, {"boxes": boxes, "labels": labels}


class DummyFaceDataset(FaceDataset):
    """Random-noise images + random boxes (smoke tests only)."""

    def __getitem__(self, i):
        item = self.index[i]
        img = torch.rand(3, self.img_size, self.img_size)
        boxes = torch.tensor(item["boxes"], dtype=torch.float32)
        labels = torch.tensor(item["labels"], dtype=torch.int64)
        return img, {"boxes": boxes, "labels": labels}


def collate(batch):
    images, targets = zip(*batch)
    return torch.stack(images), list(targets)


def build_loaders(cfg, train_index, val_index, dummy=False):
    ds_cls = DummyFaceDataset if dummy else FaceDataset
    train_ds = ds_cls(train_index, cfg["img_size"], augment=not dummy)
    val_ds = ds_cls(val_index, cfg["img_size"], augment=False)
    workers = 0 if dummy else cfg["num_workers"]
    train_loader = DataLoader(
        train_ds, batch_size=cfg["batch_size"], shuffle=True,
        num_workers=workers, pin_memory=workers > 0,
        persistent_workers=workers > 0,
        collate_fn=collate, drop_last=True)
    val_loader = DataLoader(
        val_ds, batch_size=16, shuffle=False,
        num_workers=workers, pin_memory=workers > 0,
        persistent_workers=workers > 0,
        collate_fn=collate)
    print(f"[data] train batches/epoch: {len(train_loader)}, "
          f"val batches: {len(val_loader)}")
    return train_loader, val_loader


# --- FCOS loss (adapted from the TS1 trainer, single class) ---

def level_locations(h, w, stride, device):
    """Centre coordinates (in input pixels) of every cell of one level."""
    xs = (torch.arange(w, device=device) + 0.5) * stride
    ys = (torch.arange(h, device=device) + 0.5) * stride
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=1)


@torch.no_grad()
def compute_targets(locations, gt_boxes, gt_labels, reg_range, num_classes,
                    stride=None, center_radius=0.0):
    """FCOS target assignment for ONE image and ONE level.

    A location is positive if it falls inside a GT box whose size fits
    this level's range. If several boxes match, the smallest wins.
    With center sampling (center_radius > 0, v2): a location is
    positive only if it is ALSO within center_radius * stride px of
    the box centre on both axes — edge locations (whose centerness
    targets are ~0) stop being positives, so the centerness targets
    shift up and the final scores (cls x ctr) stop sitting at the
    noise floor. Regression targets are unchanged (still from the
    GT box). center_radius=0 keeps the exact v1 behaviour.
    Returns (cls_target (N, C), reg_target (N, 4), ctr_target (N,),
    positive_mask (N,)).
    """
    n = locations.shape[0]
    device = locations.device
    cls_t = torch.zeros(n, num_classes, device=device)
    reg_t = torch.zeros(n, 4, device=device)
    ctr_t = torch.zeros(n, device=device)
    pos = torch.zeros(n, dtype=torch.bool, device=device)
    if gt_boxes.numel() == 0:
        return cls_t, reg_t, ctr_t, pos

    x, y = locations[:, 0:1], locations[:, 1:2]
    x1, y1, x2, y2 = (gt_boxes[:, 0], gt_boxes[:, 1],
                     gt_boxes[:, 2], gt_boxes[:, 3])
    l, t = x - x1, y - y1
    r, b = x2 - x, y2 - y
    ltrb = torch.stack([l, t, r, b], dim=2)             # (N, G, 4)
    inside = ltrb.min(dim=2).values > 0
    max_dist = ltrb.max(dim=2).values
    in_range = (max_dist >= reg_range[0]) & (max_dist < reg_range[1])
    eligible = inside & in_range
    if center_radius > 0:
        # FCOS center sampling: |loc - centre| <= radius * stride
        # on both axes. stride must be passed for this level.
        assert stride is not None, \
            "compute_targets: stride required for center sampling"
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        lim = center_radius * stride
        near_centre = (x - cx).abs() <= lim
        near_centre &= (y - cy).abs() <= lim
        eligible = eligible & near_centre
    area = (x2 - x1) * (y2 - y1)
    area = area.unsqueeze(0).expand_as(inside)
    area = torch.where(eligible, area,
                       torch.full_like(area, float("inf")))
    best_area, best_idx = area.min(dim=1)
    pos = best_area < float("inf")
    if not pos.any():
        return cls_t, reg_t, ctr_t, pos

    chosen = ltrb[pos, best_idx[pos]]
    reg_t[pos] = chosen
    cls_t[pos, gt_labels[best_idx[pos]]] = 1.0
    l_, t_, r_, b_ = (chosen[:, 0], chosen[:, 1],
                      chosen[:, 2], chosen[:, 3])
    ctr_t[pos] = torch.sqrt(
        (torch.minimum(l_, r_) / torch.maximum(l_, r_).clamp(min=1e-6)) *
        (torch.minimum(t_, b_) / torch.maximum(t_, b_).clamp(min=1e-6)))
    return cls_t, reg_t, ctr_t, pos


def sigmoid_focal_loss(logits, targets, alpha=0.25, gamma=2.0):
    p = torch.sigmoid(logits)
    ce = F.binary_cross_entropy_with_logits(logits, targets,
                                            reduction="none")
    p_t = p * targets + (1 - p) * (1 - targets)
    alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
    return (alpha_t * (1 - p_t) ** gamma * ce).sum()


def iou_loss(pred_boxes, gt_boxes):
    """1 - IoU, averaged. Boxes are (N, 4) xyxy."""
    x1 = torch.maximum(pred_boxes[:, 0], gt_boxes[:, 0])
    y1 = torch.maximum(pred_boxes[:, 1], gt_boxes[:, 1])
    x2 = torch.minimum(pred_boxes[:, 2], gt_boxes[:, 2])
    y2 = torch.minimum(pred_boxes[:, 3], gt_boxes[:, 3])
    inter = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
    area_p = (pred_boxes[:, 2] - pred_boxes[:, 0]).clamp(min=0) * \
             (pred_boxes[:, 3] - pred_boxes[:, 1]).clamp(min=0)
    area_g = (gt_boxes[:, 2] - gt_boxes[:, 0]).clamp(min=0) * \
             (gt_boxes[:, 3] - gt_boxes[:, 1]).clamp(min=0)
    union = area_p + area_g - inter
    return (1 - inter / union.clamp(min=1e-6)).mean()


def fcos_loss(cls_out, reg_out, ctr_out, targets, model, img_size,
              center_radius=0.0, ctr_weight=1.0):
    """Full FCOS detection loss over a batch.
    Returns (total, cls, reg, ctr) where total = cls + reg +
    ctr_weight * ctr; the three components are reported unweighted.
    center_radius: FCOS center sampling (v2); 0 = v1 behaviour."""
    device = cls_out[0].device
    num_classes = cls_out[0].shape[1]
    all_cls_logits, all_cls_t = [], []
    all_reg_pred, all_reg_t = [], []
    all_ctr_pred, all_ctr_t, all_pos_locs = [], [], []
    n_pos = 0
    for lvl, (cls_l, reg_l, ctr_l) in enumerate(
            zip(cls_out, reg_out, ctr_out)):
        b, _, h, w = cls_l.shape
        locs = level_locations(h, w, model.STRIDES[lvl], device)
        cls_l = cls_l.permute(0, 2, 3, 1).reshape(b, -1, num_classes)
        reg_l = reg_l.permute(0, 2, 3, 1).reshape(b, -1, 4)
        ctr_l = ctr_l.permute(0, 2, 3, 1).reshape(b, -1)
        for i in range(b):
            cls_t, reg_t, ctr_t, pos = compute_targets(
                locs, targets[i]["boxes"].to(device),
                targets[i]["labels"].to(device),
                model.REG_RANGES[lvl], num_classes,
                stride=model.STRIDES[lvl],
                center_radius=center_radius)
            all_cls_logits.append(cls_l[i])
            all_cls_t.append(cls_t)
            n_pos += int(pos.sum())
            if pos.any():
                all_reg_pred.append(reg_l[i][pos])
                all_reg_t.append(reg_t[pos])
                all_ctr_pred.append(ctr_l[i][pos])
                all_ctr_t.append(ctr_t[pos])
                all_pos_locs.append(locs[pos])
    n_pos = max(n_pos, 1)
    cls_logits = torch.cat(all_cls_logits)
    cls_t = torch.cat(all_cls_t)
    loss_cls = sigmoid_focal_loss(cls_logits, cls_t) / n_pos
    if all_reg_pred:
        reg_pred = torch.cat(all_reg_pred).clamp(0, img_size)
        reg_t = torch.cat(all_reg_t)
        ctr_pred = torch.cat(all_ctr_pred)
        ctr_t = torch.cat(all_ctr_t)
        pos_locs = torch.cat(all_pos_locs)
        pred_boxes = torch.stack([
            pos_locs[:, 0] - reg_pred[:, 0],
            pos_locs[:, 1] - reg_pred[:, 1],
            pos_locs[:, 0] + reg_pred[:, 2],
            pos_locs[:, 1] + reg_pred[:, 3]], dim=1)
        gt_boxes = torch.stack([
            pos_locs[:, 0] - reg_t[:, 0],
            pos_locs[:, 1] - reg_t[:, 1],
            pos_locs[:, 0] + reg_t[:, 2],
            pos_locs[:, 1] + reg_t[:, 3]], dim=1)
        loss_reg = iou_loss(pred_boxes, gt_boxes)
        loss_ctr = F.binary_cross_entropy_with_logits(ctr_pred, ctr_t)
    else:
        loss_reg = cls_logits.sum() * 0.0
        loss_ctr = cls_logits.sum() * 0.0
    return (loss_cls + loss_reg + ctr_weight * loss_ctr,
            loss_cls, loss_reg, loss_ctr)


# --- embedding loss: PHASE 2 ONLY (kept for the later clean-data phase) ---

class ArcFaceHead(nn.Module):
    """ArcFace margin classifier for the 128-d embedding head.

    PHASE 2 — NOT USED IN v1 (no identity-labelled training data with a
    clean commercial licence exists yet; see ../DATA-LICENSES.md).
    Training-only module: never exported to ONNX/TFLite.
    When a clean identity dataset exists, wire it up in train():
    gather the P3 embedding map at positive FCOS locations, pair with
    the matched GT identity, and add arcface_loss * embed_weight to
    the detection loss.
    """

    def __init__(self, emb_dim=128, num_identities=1000, s=30.0, m=0.5):
        super().__init__()
        self.s = s
        self.m = m
        self.weight = nn.Parameter(torch.empty(num_identities, emb_dim))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, embeddings, labels):
        """embeddings (N, D) L2-normalised, labels (N,) identity ids."""
        w = F.normalize(self.weight, p=2, dim=1)
        cos = F.linear(embeddings, w).clamp(-1 + 1e-7, 1 - 1e-7)
        target_cos = cos[torch.arange(cos.shape[0]), labels]
        sin = torch.sqrt(1 - target_cos ** 2)
        cos_m = target_cos * math.cos(self.m) - sin * math.sin(self.m)
        logits = cos * self.s
        logits[torch.arange(cos.shape[0]), labels] = cos_m * self.s
        return F.cross_entropy(logits, labels)


# --- inference decode (pure torch NMS — no torchvision dependency) ---

def nms(boxes, scores, iou_thresh=0.5):
    """Greedy NMS, pure torch. boxes (N, 4) xyxy, scores (N,).
    Returns indices of kept boxes (descending score order)."""
    if boxes.numel() == 0:
        return torch.empty(0, dtype=torch.int64, device=boxes.device)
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
def decode_detections(cls_out, reg_out, ctr_out, model, cfg,
                      emb_out=None):
    """Inference: per-image dicts of boxes / scores (+ embeddings at the
    detection centre when emb_out is given)."""
    device = cls_out[0].device
    batch = cls_out[0].shape[0]
    results = []
    for i in range(batch):
        boxes_all, scores_all = [], []
        for lvl in range(len(cls_out)):
            cls_l = cls_out[lvl][i]   # (1, H, W)
            reg_l = reg_out[lvl][i]   # (4, H, W)
            ctr_l = ctr_out[lvl][i]   # (1, H, W)
            _, h, w = cls_l.shape
            locs = level_locations(h, w, model.STRIDES[lvl], device)
            scores = torch.sigmoid(cls_l).reshape(-1) * \
                torch.sigmoid(ctr_l).reshape(-1)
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


# --- train loop (TS1 patterns) ---

def get_device(cfg):
    want = cfg.get("device", "cuda")
    if want == "cpu":
        print("[train] device=cpu (explicit).")
        return torch.device("cpu")
    if torch.cuda.is_available():
        print(f"[train] GPU: {torch.cuda.get_device_name(0)}")
        return torch.device("cuda")
    if not cfg["allow_cpu"]:
        raise RuntimeError(
            "[train] No GPU found! Training from scratch on CPU would "
            "take ~20 hours. Use a GPU runtime (Kaggle T4) or override "
            "with --allow-cpu if you really mean it.")
    print("[train] WARNING: no GPU, training on CPU (very slow).")
    return torch.device("cpu")


def latest_checkpoint(ckpt_dir):
    """Newest checkpoint_ep*.pt (or final.pt) in the dir, or None."""
    if not os.path.isdir(ckpt_dir):
        return None
    cands = [f for f in os.listdir(ckpt_dir)
             if f.startswith("checkpoint_ep") and f.endswith(".pt")]
    if not cands:
        final = os.path.join(ckpt_dir, "final.pt")
        return final if os.path.exists(final) else None
    cands.sort(key=lambda f: int(f[len("checkpoint_ep"):-len(".pt")]))
    return os.path.join(ckpt_dir, cands[-1])


def save_checkpoint(path, model, optimizer, scheduler, epoch, best_map,
                    cfg):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    state = {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict() if scheduler else None,
        "best_map": best_map,
        "with_embed": model.with_embed,
        "cfg": cfg,
    }
    torch.save(state, path)
    print(f"[train] saved checkpoint: {path}", flush=True)


def train(cfg, train_loader, val_loader):
    """Full training run with resume, checkpointing and periodic eval."""
    if cfg["embed"]:
        # Phase 2 gate: no identity-data loader exists in v1, and no
        # clean commercial identity dataset exists yet.
        raise RuntimeError(
            "[train] --embed requested, but embedding training is NOT "
            "available in v1: no identity-labelled dataset with a clean "
            "commercial licence exists (see DATA-LICENSES.md). Train "
            "detection-only (default) and add the embedding head in "
            "phase 2 once a clean data path exists.")
    set_seed(cfg["seed"])
    device = get_device(cfg)
    torch.backends.cudnn.benchmark = True  # fixed input size -> faster
    os.makedirs(cfg["ckpt_dir"], exist_ok=True)

    model = FaceBlurNet(with_embed=False).to(device)
    n_params = count_params(model)
    print(f"[model] parameters: {n_params:,} ({n_params / 1e6:.2f}M) — "
          f"random init, no pretrained weights; detection-only v1 "
          f"(embedding head not built)", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                                  weight_decay=cfg["weight_decay"])
    warmup = cfg["warmup_steps"]

    def make_scheduler(opt, total_steps):
        """Warmup + cosine-decay LambdaLR over total_steps."""
        def lr_lambda(step):
            if step < warmup:
                return (step + 1) / warmup
            prog = (step - warmup) / max(total_steps - warmup, 1)
            return 0.5 * (1 + math.cos(math.pi * prog))  # cosine -> ~0
        return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    scheduler = make_scheduler(
        optimizer, len(train_loader) * cfg["epochs"])
    scaler = GradScaler() if device.type == "cuda" else None

    start_epoch, best_map, global_step = 0, 0.0, 0
    nan_steps = 0  # non-finite loss steps skipped (fail fast at 10)
    history = []
    resumed_from = None
    if cfg["resume"]:
        ckpt = latest_checkpoint(cfg["ckpt_dir"])
        if ckpt:
            print(f"[train] resuming from {ckpt} ...", flush=True)
            state = torch.load(ckpt, map_location=device)
            model.load_state_dict(state["model_state"])
            optimizer.load_state_dict(state["optimizer_state"])
            if state.get("scheduler_state"):
                scheduler.load_state_dict(state["scheduler_state"])
            start_epoch = state["epoch"] + 1
            best_map = state.get("best_map", 0.0)
            if cfg.get("reset_best_map"):
                # V4 BEST-MAP RESET: the checkpoint's best_map was
                # measured on a DIFFERENT target (v2 face mAP
                # 0.35503). On the new person-upper-part target the
                # val mAP scale differs, so the old bar could block
                # best.pt saving entirely (exactly what happened in
                # v3 stage 1: no best.pt was ever saved). Discard it;
                # the new run's bar starts at 0. Weights, optimizer
                # moments and (unless --reset-scheduler) the LR
                # schedule are untouched.
                print(f"[train] BEST-MAP RESET: discarding resumed "
                      f"best_map {best_map:.3f} (old target) — new "
                      f"bar starts at 0.000", flush=True)
                best_map = 0.0
            global_step = start_epoch * len(train_loader)
            resumed_from = ckpt
            print(f"[train] resumed at epoch {start_epoch} "
                  f"(best mAP so far: {best_map:.3f})", flush=True)
            print(f"[train] resumed scheduler: step "
                  f"{scheduler.last_epoch}, "
                  f"LR {scheduler.get_last_lr()[0]:.2e}", flush=True)
    if cfg.get("reset_scheduler"):
        # V3 SCHEDULER RESET: the checkpoint's scheduler counts steps
        # on the OLD run's schedule (v2 best.pt: step 50,000 of a
        # 60,000-step cosine). Reused as-is on the NEW run's longer
        # schedule it would restart at ~5.3e-4 (hotter than v2's
        # proven 3.15e-4 resume) and end at ~1.4e-4 — never reaching
        # the low-LR fine-tuning tail. Instead, discard it: fresh
        # cosine from reset_lr over the REMAINING epochs only
        # (3e-4 -> ~0). The optimizer state (Adam moments) is KEPT
        # — only the LR schedule is reset. NOTE: checkpoints saved
        # after a reset count scheduler steps from 0, so a LATER
        # resume must use --reset-scheduler again (or account for
        # the restart) — the raw step count is no longer comparable
        # across runs.
        if resumed_from is None:
            print("[train] WARNING: --reset-scheduler given but no "
                  "checkpoint was loaded — using the normal schedule "
                  f"(lr {cfg['lr']:.1e})", flush=True)
        else:
            new_steps = len(train_loader) * (cfg["epochs"] - start_epoch)
            for g in optimizer.param_groups:
                # BOTH keys: LambdaLR takes base_lrs from
                # 'initial_lr' when present (loaded from the
                # checkpoint as the OLD run's 1e-3) — setting
                # only 'lr' would silently peak at 1e-3.
                g["lr"] = cfg["reset_lr"]
                g["initial_lr"] = cfg["reset_lr"]
            scheduler = make_scheduler(optimizer, new_steps)
            print(f"[train] SCHEDULER RESET: fresh cosine from "
                  f"{cfg['reset_lr']:.1e} over {new_steps} steps "
                  f"({cfg['epochs'] - start_epoch} epochs), "
                  f"warmup {warmup} steps", flush=True)
    print(f"[train] starting LR: {scheduler.get_last_lr()[0]:.2e} "
          f"(scheduler step {scheduler.last_epoch})", flush=True)
    if start_epoch >= cfg["epochs"]:
        print("[train] already finished all epochs — nothing to do.")
        return model, history

    print(f"[train] epochs {start_epoch}..{cfg['epochs'] - 1}, "
          f"{len(train_loader)} steps/epoch, batch {cfg['batch_size']}",
          flush=True)
    for epoch in range(start_epoch, cfg["epochs"]):
        model.train()
        t0 = time.time()
        run_loss = run_cls = run_reg = run_ctr = 0.0
        counted = 0  # finite-loss steps this epoch
        for step, (images, targets) in enumerate(train_loader):
            images = images.to(device, non_blocking=True)
            with autocast(enabled=device.type == "cuda"):
                cls_out, reg_out, ctr_out, _ = model(images)
            # Loss in fp32: box areas overflow fp16 (max 65504) once
            # predicted boxes grow — TS1 run 1 went NaN from epoch 3.
            with autocast(enabled=False):
                loss, l_cls, l_reg, l_ctr = fcos_loss(
                    [c.float() for c in cls_out],
                    [r.float() for r in reg_out],
                    [c.float() for c in ctr_out],
                    targets, model, cfg["img_size"],
                    center_radius=cfg["center_radius"],
                    ctr_weight=cfg["ctr_weight"])
            if not torch.isfinite(loss):
                nan_steps += 1
                print(f"[train] WARNING: non-finite loss at epoch {epoch} "
                      f"step {step + 1} (count {nan_steps}) — skipping "
                      f"update", flush=True)
                if nan_steps >= 10:
                    raise RuntimeError(
                        "[train] loss non-finite 10 times — aborting, "
                        "the recipe needs fixing")
                continue
            counted += 1
            optimizer.zero_grad(set_to_none=True)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            scheduler.step()
            global_step += 1
            run_loss += float(loss)
            run_cls += float(l_cls)
            run_reg += float(l_reg)
            run_ctr += float(l_ctr)
            if (step + 1) % 100 == 0:
                n = counted
                print(f"  epoch {epoch} step {n}/{len(train_loader)} "
                      f"loss {run_loss / n:.3f} "
                      f"(cls {run_cls / n:.3f} reg {run_reg / n:.3f} "
                      f"ctr {run_ctr / n:.3f}) "
                      f"lr {scheduler.get_last_lr()[0]:.2e} "
                      f"{time.time() - t0:.0f}s", flush=True)
        if counted == 0:
            raise RuntimeError("[train] no finite step in this epoch — "
                               "aborting, the recipe needs fixing")
        rec = {"epoch": epoch,
               "loss": run_loss / counted,
               "cls": run_cls / counted,
               "reg": run_reg / counted,
               "ctr": run_ctr / counted,
               "minutes": (time.time() - t0) / 60}
        # Eval every 5 epochs and at the end (drives best.pt).
        if (epoch + 1) % 5 == 0 or epoch == cfg["epochs"] - 1:
            mean_ap = evaluate_map(model, val_loader, device, cfg)
            rec["val_map50"] = mean_ap
            if mean_ap > best_map:
                best_map = mean_ap
                save_checkpoint(os.path.join(cfg["ckpt_dir"], "best.pt"),
                                model, optimizer, scheduler, epoch,
                                best_map, cfg)
        history.append(rec)
        print(f"[train] epoch {epoch} done in {rec['minutes']:.1f} min — "
              f"loss {rec['loss']:.3f}"
              + (f" val mAP@0.5 {rec['val_map50']:.3f}"
                 if "val_map50" in rec else ""), flush=True)
        if (epoch + 1) % cfg["save_every"] == 0:
            save_checkpoint(
                os.path.join(cfg["ckpt_dir"], f"checkpoint_ep{epoch}.pt"),
                model, optimizer, scheduler, epoch, best_map, cfg)
        with open(os.path.join(cfg["ckpt_dir"], "history.json"), "w") as f:
            json.dump(history, f, indent=2)

    save_checkpoint(os.path.join(cfg["ckpt_dir"], "final.pt"),
                    model, optimizer, scheduler, cfg["epochs"] - 1,
                    best_map, cfg)
    print(f"[train] DONE. best val mAP@0.5: {best_map:.3f}", flush=True)
    return model, history


def _ap_from_matches(matches, npos):
    """VOC-style all-point interpolated AP from sorted (score, is_tp)."""
    if npos == 0 or not matches:
        return 0.0
    matches.sort(key=lambda t: -t[0])
    tp = np.cumsum([1 if m else 0 for _, m in matches]).astype(float)
    fp = np.cumsum([0 if m else 1 for _, m in matches]).astype(float)
    precision = tp / np.maximum(tp + fp, 1e-9)
    recall = tp / npos
    for i in range(len(precision) - 2, -1, -1):
        precision[i] = max(precision[i], precision[i + 1])
    ap = 0.0
    prev_r = 0.0
    for p, r in zip(precision, recall):
        ap += (r - prev_r) * p
        prev_r = r
    return float(ap)


def _box_iou(box, boxes):
    """IoU of one box (4,) with many boxes (N, 4)."""
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(x2 - x1, 0) * np.maximum(y2 - y1, 0)
    area_b = (box[2] - box[0]) * (box[3] - box[1])
    area_o = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(area_b + area_o - inter, 1e-9)


def evaluate_map(model, val_loader, device, cfg):
    """mAP@0.5 (single class: face) over the val loader."""
    model.eval()
    dets = []   # (score, img_idx, box)
    gts = {}    # img_idx -> boxes
    npos = 0
    img_idx = 0
    t0 = time.time()
    for images, targets in val_loader:
        images = images.to(device, non_blocking=True)
        with autocast(enabled=device.type == "cuda"):
            cls_out, reg_out, ctr_out, _ = model(images)
        batch_dets = decode_detections(cls_out, reg_out, ctr_out,
                                       model, cfg)
        for det, tgt in zip(batch_dets, targets):
            for box, score in zip(det["boxes"].cpu().numpy(),
                                  det["scores"].cpu().numpy()):
                dets.append((float(score), img_idx, box))
            gt = tgt["boxes"].numpy()
            gts[img_idx] = gt
            npos += len(gt)
            img_idx += 1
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
    print(f"[eval] face mAP@0.5: {mean_ap:.3f}  "
          f"({img_idx} images, {npos} GT faces, "
          f"{time.time() - t0:.0f}s)", flush=True)
    model.train()
    return mean_ap


def save_demo_frames(model, val_index, device, cfg, n=6, dummy=False):
    """Run inference on n val images and save annotated frames."""
    if dummy:
        print("[demo] skipped in --dummy mode (no real images)")
        return []
    os.makedirs(cfg["demo_dir"], exist_ok=True)
    picks = val_index[:n]
    ds = FaceDataset(picks, cfg["img_size"], augment=False)
    model.eval()
    saved = []
    for k in range(len(picks)):
        img_t, _ = ds[k]
        with torch.no_grad():
            with autocast(enabled=device.type == "cuda"):
                cls_out, reg_out, ctr_out, _ = model(
                    img_t.unsqueeze(0).to(device))
            det = decode_detections(cls_out, reg_out, ctr_out,
                                    model, cfg)[0]
        img = Image.open(picks[k]["file"]).convert("RGB")
        w0, h0 = img.size
        draw = ImageDraw.Draw(img)
        for box, score in zip(det["boxes"].cpu().numpy(),
                              det["scores"].cpu().numpy()):
            x1 = box[0] / cfg["img_size"] * w0
            y1 = box[1] / cfg["img_size"] * h0
            x2 = box[2] / cfg["img_size"] * w0
            y2 = box[3] / cfg["img_size"] * h0
            draw.rectangle([x1, y1, x2, y2], outline=(255, 60, 60),
                           width=3)
            draw.text((x1 + 2, max(y1 - 12, 0)),
                      f"face {score:.2f}", fill=(255, 60, 60))
        out = os.path.join(cfg["demo_dir"], f"demo_{k + 1}.jpg")
        img.save(out, quality=90)
        saved.append(out)
        print(f"[demo] {out} — {len(det['boxes'])} detections",
              flush=True)
    model.train()
    return saved


# --- main ---

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", default=CFG["data_dir"])
    p.add_argument("--ckpt-dir", default=CFG["ckpt_dir"])
    p.add_argument("--demo-dir", default=CFG["demo_dir"])
    p.add_argument("--epochs", type=int, default=CFG["epochs"])
    p.add_argument("--train-subset", type=int, default=CFG["train_subset"],
                   help="0 = use all images in train.json")
    p.add_argument("--val-subset", type=int, default=CFG["val_subset"])
    p.add_argument("--batch-size", type=int, default=CFG["batch_size"])
    p.add_argument("--img-size", type=int, default=CFG["img_size"])
    p.add_argument("--lr", type=float, default=CFG["lr"])
    p.add_argument("--weight-decay", type=float,
                   default=CFG["weight_decay"])
    p.add_argument("--warmup-steps", type=int, default=CFG["warmup_steps"])
    p.add_argument("--save-every", type=int, default=CFG["save_every"])
    p.add_argument("--center-radius", type=float,
                   default=CFG["center_radius"],
                   help="v2 FCOS center sampling: positives only within "
                   "radius*stride px of the box centre (1.5 = FCOS "
                   "default); 0 = disabled (v1 behaviour)")
    p.add_argument("--ctr-weight", type=float, default=CFG["ctr_weight"],
                   help="v2 weight of the centerness loss in the total "
                   "(total = cls + reg + ctr_weight*ctr); 1.0 = v1")
    p.add_argument("--reset-scheduler", action="store_true",
                   help="v3: on resume, discard the checkpoint's LR "
                   "schedule and start a fresh cosine from --reset-lr "
                   "over the remaining epochs only (the resumed "
                   "schedule from v2 best.pt would start at ~5.3e-4 "
                   "and never reach the low-LR tail)")
    p.add_argument("--reset-lr", type=float, default=CFG["reset_lr"],
                   help="v3 base LR of the fresh schedule "
                   "(default 3e-4, matches v2's proven resume LR)")
    p.add_argument("--reset-best-map", action="store_true",
                   help="v4: on resume, discard the checkpoint's "
                   "best_map and restart the best.pt bar at 0. Use "
                   "when the new run trains a DIFFERENT target than "
                   "the checkpoint was measured on (v4 person-upper-"
                   "part vs v2 face) — otherwise the old bar can "
                   "block best.pt saving entirely (v3 stage 1).")
    p.add_argument("--seed", type=int, default=CFG["seed"])
    p.add_argument("--num-workers", type=int, default=CFG["num_workers"])
    # Embedding: default OFF in v1 (detection-first). --no-embed is the
    # default behaviour; --embed opts in and fails fast until phase 2
    # has a clean identity dataset (see the header + DATA-LICENSES.md).
    p.add_argument("--embed", dest="embed", action="store_true",
                   help="enable embedding-head training (phase 2; "
                   "fails fast in v1 — no clean identity data yet)")
    p.add_argument("--no-embed", dest="embed", action="store_false",
                   help="detection-only training (v1 default)")
    p.set_defaults(embed=False)
    p.add_argument("--embed-weight", type=float,
                   default=CFG["embed_weight"])
    p.add_argument("--no-resume", action="store_true",
                   help="ignore existing checkpoints, start from scratch")
    p.add_argument("--allow-cpu", action="store_true",
                   help="train on CPU (very slow — not recommended)")
    p.add_argument("--device", choices=["cuda", "cpu"],
                   default=CFG["device"])
    p.add_argument("--dummy", action="store_true",
                   help="smoke test on synthetic random data (no files)")
    p.add_argument("--eval-only", action="store_true",
                   help="load best.pt and run eval + demo only")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    cfg = dict(CFG)
    cfg.update(data_dir=args.data_dir, ckpt_dir=args.ckpt_dir,
               demo_dir=args.demo_dir, epochs=args.epochs,
               train_subset=args.train_subset, val_subset=args.val_subset,
               batch_size=args.batch_size, img_size=args.img_size,
               lr=args.lr, weight_decay=args.weight_decay,
               warmup_steps=args.warmup_steps, save_every=args.save_every,
               seed=args.seed, num_workers=args.num_workers,
               center_radius=args.center_radius,
               ctr_weight=args.ctr_weight,
               reset_scheduler=args.reset_scheduler,
               reset_lr=args.reset_lr,
               reset_best_map=args.reset_best_map,
               embed=args.embed, embed_weight=args.embed_weight,
               resume=not args.no_resume, allow_cpu=args.allow_cpu,
               device=args.device)
    print(f"[run] config: {json.dumps(cfg, indent=2)}", flush=True)

    if args.dummy:
        n_train = args.train_subset or 32
        n_val = args.val_subset or 8
        train_index = build_dummy_index(n_train, cfg["img_size"], seed=0)
        val_index = build_dummy_index(n_val, cfg["img_size"], seed=1)
        print(f"[data] DUMMY mode: {n_train} train / {n_val} val "
              f"synthetic images", flush=True)
    else:
        train_index = build_index(cfg, "train")
        val_index = build_index(cfg, "val")
    train_loader, val_loader = build_loaders(cfg, train_index, val_index,
                                              dummy=args.dummy)

    if args.eval_only:
        device = get_device(cfg)
        model = FaceBlurNet(with_embed=False).to(device)
        best = os.path.join(cfg["ckpt_dir"], "best.pt")
        if not os.path.exists(best):
            best = latest_checkpoint(cfg["ckpt_dir"])
        if not best:
            raise RuntimeError("[run] --eval-only but no checkpoint found "
                               f"in {cfg['ckpt_dir']}")
        print(f"[run] loading {best} for eval-only", flush=True)
        state = torch.load(best, map_location=device)
        if state.get("with_embed"):
            model = FaceBlurNet(with_embed=True).to(device)
        model.load_state_dict(state["model_state"])
        evaluate_map(model, val_loader, device, cfg)
        save_demo_frames(model, val_index, device, cfg, dummy=args.dummy)
        return

    model, _ = train(cfg, train_loader, val_loader)
    device = next(model.parameters()).device
    evaluate_map(model, val_loader, device, cfg)
    save_demo_frames(model, val_index, device, cfg, dummy=args.dummy)
    print("[run] ALL DONE — checkpoints in "
          f"{cfg['ckpt_dir']}, demo frames in {cfg['demo_dir']}")


if __name__ == "__main__":
    main()
