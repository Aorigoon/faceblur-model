#!/usr/bin/env python3
"""
FaceBlurNet — unified multi-task face model for Zain's face-blur app.

One model, trained FROM SCRATCH (random init, NO pretrained weights —
Zain's lab rule, same as the TS1 restaurant model):

  * face DETECTION — FCOS-style anchor-free head, 1 class ("face"),
    box regression (l/t/r/b) + centerness, over a 3-level FPN
  * face EMBEDDING — 128-d L2-normalised embedding map from the P3
    level, trained with ArcFace margin loss, for allowlist recognition
    (is this face one of the user's allowlisted people?)

SCOPE: only RECOGNIZABLE faces matter (nearby, ~1-30 m, face clearly
visible). Distant tiny faces are OUT of scope — the design does not
try to detect them (no P2/high-res level, min face ~16 px at 320 input).

Design notes (for ONNX + TFLite INT8 export):
  * ReLU6 everywhere (INT8-friendly), no swish/sigmoid activations in
    the backbone. GroupNorm in heads (batch-independent, exports well).
  * Embeddings are a DENSE per-location map (no RoIAlign) — fully
    convolutional, so ONNX/TFLite conversion is straightforward.
    At inference the app gathers the embedding at the detection centre.
  * The ArcFace classifier weight is TRAINING-ONLY (lives in train.py,
    not in this module) so the exported model stays small and clean.

Input: (B, 3, H, W), H = W = 320-480. Output: tuple of
  cls:  list of 3 tensors (B, 1, H/8, W/8), (B, 1, H/16, W/16),
        (B, 1, H/32, W/32) — face logits per FPN level
  reg:  list of 3 tensors (B, 4, ...) — l/t/r/b distances (pixels)
  ctr:  list of 3 tensors (B, 1, ...) — centerness logits
  emb:  (B, 128, H/8, W/8) L2-normalised embedding map (P3 level only),
        or None when built with with_embed=False

Run standalone to print the exact parameter count:
    python model.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def count_params(model):
    """Total trainable + non-trainable parameters of a module."""
    return sum(p.numel() for p in model.parameters())


class InvertedResidual(nn.Module):
    """MobileNetV3-STYLE inverted residual block (our own code).

    Expand (1x1) -> depthwise 3x3 -> project (1x1), with a residual
    skip when stride == 1 and channels match. ReLU6 (not h-swish) so
    INT8 quantisation stays accurate. No SE block: keeps the graph
    simple for TFLite conversion and the param budget in range.
    """

    def __init__(self, cin, cout, stride=1, expand_ratio=6):
        super().__init__()
        hidden = cin * expand_ratio
        layers = []
        if expand_ratio != 1:
            layers += [
                nn.Conv2d(cin, hidden, 1, bias=False),
                nn.BatchNorm2d(hidden),
                nn.ReLU6(inplace=True),
            ]
        layers += [
            nn.Conv2d(hidden, hidden, 3, stride, 1, groups=hidden,
                      bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden, cout, 1, bias=False),
            nn.BatchNorm2d(cout),
        ]
        self.conv = nn.Sequential(*layers)
        self.use_res = stride == 1 and cin == cout

    def forward(self, x):
        out = self.conv(x)
        if self.use_res:
            out = out + x
        return out


# (out_channels, stride, repeats, expand_ratio). Input 320 ->
# stem 160 -> S1 160 -> S2 80 -> S3 40 (C3) -> S4 20 (C4) -> S5 10 (C5).
BACKBONE_STAGES = [
    (32, 1, 1, 6),
    (48, 2, 2, 6),
    (80, 2, 3, 6),
    (128, 2, 4, 6),
    (192, 2, 3, 6),
]
BACKBONE_OUT_CHANNELS = (80, 128, 192)  # C3, C4, C5


class Backbone(nn.Module):
    """Lightweight backbone, random init. Returns [C3, C4, C5]."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, 2, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
        )
        stages = []
        cin = 32
        for cout, stride, repeats, expand in BACKBONE_STAGES:
            blocks = [InvertedResidual(cin, cout, stride, expand)]
            blocks += [InvertedResidual(cout, cout, 1, expand)
                       for _ in range(repeats - 1)]
            stages.append(nn.Sequential(*blocks))
            cin = cout
        self.stages = nn.ModuleList(stages)

    def forward(self, x):
        x = self.stem(x)
        outs = []
        for i, stage in enumerate(self.stages):
            x = stage(x)
            if i >= 2:  # S3, S4, S5 -> C3 (40x40), C4 (20x20), C5 (10x10)
                outs.append(x)
        return outs


class FPN(nn.Module):
    """Feature pyramid: top-down fusion, all levels -> width channels."""

    def __init__(self, in_channels=BACKBONE_OUT_CHANNELS, width=128):
        super().__init__()
        self.lateral = nn.ModuleList(
            [nn.Conv2d(c, width, 1) for c in in_channels])
        self.out = nn.ModuleList(
            [nn.Conv2d(width, width, 3, 1, 1) for _ in in_channels])

    def forward(self, feats):
        c3, c4, c5 = feats
        p5 = self.lateral[2](c5)
        p4 = self.lateral[1](c4) + F.interpolate(
            p5, scale_factor=2, mode="nearest")
        p3 = self.lateral[0](c3) + F.interpolate(
            p4, scale_factor=2, mode="nearest")
        return [self.out[0](p3), self.out[1](p4), self.out[2](p5)]


class DetectionHead(nn.Module):
    """Shared anchor-free (FCOS-style) head for all 3 FPN levels.

    Per location predicts: face logit (1), centerness (1), and l/t/r/b
    distances to the box edges (4). One learnable scale per level
    rescales the regression output (helps from-scratch training).
    """

    def __init__(self, width=128, num_classes=1, num_levels=3,
                 num_convs=3):
        super().__init__()
        tower = []
        for _ in range(num_convs):
            tower += [nn.Conv2d(width, width, 3, 1, 1),
                      nn.GroupNorm(32, width),
                      nn.ReLU(inplace=True)]
        self.cls_tower = nn.Sequential(*tower)
        tower = []
        for _ in range(num_convs):
            tower += [nn.Conv2d(width, width, 3, 1, 1),
                      nn.GroupNorm(32, width),
                      nn.ReLU(inplace=True)]
        self.reg_tower = nn.Sequential(*tower)
        self.cls_pred = nn.Conv2d(width, num_classes, 3, 1, 1)
        self.reg_pred = nn.Conv2d(width, 4, 3, 1, 1)
        self.ctr_pred = nn.Conv2d(width, 1, 3, 1, 1)
        # Focal-loss prior: start with low foreground probability.
        nn.init.constant_(self.cls_pred.bias, -2.19)
        self.scales = nn.ParameterList(
            [nn.Parameter(torch.ones(1)) for _ in range(num_levels)])

    def forward(self, features):
        cls_out, reg_out, ctr_out = [], [], []
        for i, feat in enumerate(features):
            cls_out.append(self.cls_pred(self.cls_tower(feat)))
            reg_feat = self.reg_tower(feat)  # shared by reg + centerness
            reg = self.reg_pred(reg_feat)
            # ReLU: distances must be >= 0. Per-level learnable scale.
            reg_out.append(F.relu(reg) * self.scales[i].exp())
            ctr_out.append(self.ctr_pred(reg_feat))
        return cls_out, reg_out, ctr_out


class EmbeddingHead(nn.Module):
    """Dense 128-d embedding map from the P3 level (stride 8).

    Two 3x3 convs + a 1x1 projection, output L2-normalised so the app
    can compare faces with plain cosine similarity. P3 only: FPN's
    top-down path already fuses multi-scale context into P3, and
    in-scope faces (>= ~16 px) are all visible at stride 8.
    """

    def __init__(self, width=128, emb_dim=128, num_convs=2):
        super().__init__()
        tower = []
        for _ in range(num_convs):
            tower += [nn.Conv2d(width, width, 3, 1, 1),
                      nn.GroupNorm(32, width),
                      nn.ReLU(inplace=True)]
        self.tower = nn.Sequential(*tower)
        self.proj = nn.Conv2d(width, emb_dim, 1)

    def forward(self, p3):
        emb = self.proj(self.tower(p3))
        return F.normalize(emb, p=2, dim=1)


class FaceBlurNet(nn.Module):
    """Backbone + FPN + FCOS detection head + embedding head.

    Input (B, 3, H, W). Forward returns (cls, reg, ctr, emb) where cls /
    reg / ctr are lists of 3 per-level tensors and emb is the (B, 128,
    H/8, W/8) embedding map, or None when with_embed=False.
    """

    STRIDES = (8, 16, 32)  # P3, P4, P5
    # Max box size (pixels) each level is responsible for, at 320 input.
    # P3 covers faces up to 64 px, P4 64-128 px, P5 128 px and up.
    REG_RANGES = ((0, 64), (64, 128), (128, 10000))
    EMB_DIM = 128

    def __init__(self, fpn_width=128, with_embed=True):
        super().__init__()
        self.with_embed = with_embed
        self.backbone = Backbone()
        self.fpn = FPN(width=fpn_width)
        self.head = DetectionHead(width=fpn_width, num_classes=1)
        self.embed_head = EmbeddingHead(
            width=fpn_width, emb_dim=self.EMB_DIM) if with_embed else None

    def forward(self, x):
        feats = self.fpn(self.backbone(x))
        cls_out, reg_out, ctr_out = self.head(feats)
        emb = self.embed_head(feats[0]) if self.embed_head is not None \
            else None
        return cls_out, reg_out, ctr_out, emb


def param_report(model):
    """Per-part parameter counts (for ARCHITECTURE.md / logs)."""
    parts = {
        "backbone": count_params(model.backbone),
        "fpn": count_params(model.fpn),
        "detection_head": count_params(model.head),
    }
    if model.embed_head is not None:
        parts["embedding_head"] = count_params(model.embed_head)
    parts["TOTAL"] = sum(parts.values())
    return parts


if __name__ == "__main__":
    for with_embed in (True, False):
        m = FaceBlurNet(with_embed=with_embed)
        print(f"--- FaceBlurNet(with_embed={with_embed}) ---")
        for name, n in param_report(m).items():
            print(f"  {name:>16}: {n:>9,}  ({n / 1e6:.3f}M)")
        x = torch.randn(1, 3, 320, 320)
        cls, reg, ctr, emb = m(x)
        print("  output shapes:",
              [tuple(c.shape) for c in cls],
              [tuple(r.shape) for r in reg],
              [tuple(c.shape) for c in ctr],
              tuple(emb.shape) if emb is not None else None)
