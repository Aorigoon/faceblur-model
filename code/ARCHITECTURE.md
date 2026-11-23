# FaceBlurNet — Architecture

Unified multi-task face model for the KapShorts live vlog-blur feature:
**face detection + 128-d face embedding in ONE model**, trained **from
scratch** (random init, NO pretrained weights — Zain's lab rule, same as
TS1). One small model does both jobs so the phone runs a single
inference per detection cycle.

**v1 is DETECTION-FIRST** (license verdict, see `../DATA-LICENSES.md`):
no clean commercial identity-labelled dataset exists, so v1 trains
detection only (`--no-embed`, the default). The embedding head stays in
the architecture and the tracker already consumes embeddings — phase 2
trains the head once a clean data path exists (own 3DMM renders,
consented collection, paid licence, or SFace-teacher).

## 1. Architecture diagram

```
Input image (B, 3, H, W), H = W = 320-480 (default 384)
        │
        ▼
┌─ Backbone: MobileNetV3-STYLE inverted residuals (ReLU6, no SE) ─┐
│ stem 3→32 s2          (160×160 @320)                            │
│ S1  32→32  s1 ×1 e6                                             │
│ S2  32→48  s2 ×2 e6   (80×80)                                   │
│ S3  48→80  s2 ×3 e6   (40×40) ──► C3                            │
│ S4  80→128 s2 ×4 e6   (20×20) ──► C4                            │
│ S5 128→192 s2 ×3 e6   (10×10) ──► C5                            │
└──────────────────────────────────────────────────────────────────┘
        │ C3 (80ch)   C4 (128ch)   C5 (192ch)
        ▼
┌─ FPN (top-down, all levels → 128ch) ─────────────────────────────┐
│ P5 = lat(C5);  P4 = lat(C4) + ↑P5;  P3 = lat(C3) + ↑P4           │
└──────────────────────────────────────────────────────────────────┘
        │ P3 (s8)          P4 (s16)         P5 (s32)
        ▼                  ▼                ▼
┌─ FCOS detection head (shared, 3 convs + GN per tower) ───────────┐
│ cls: face logit (1)   │   reg: l/t/r/b (4)  │  ctr: centerness  │
│ + per-level learnable scale on reg; focal-loss bias init -2.19  │
│ P3: faces ≤64px │ P4: 64-128px │ P5: ≥128px (at 320 input)      │
└──────────────────────────────────────────────────────────────────┘
        │
        ▼  (phase 2 — built only with --embed)
┌─ Embedding head (from P3 only) ──────────────────────────────────┐
│ 2× 3×3 conv (128ch) + 1×1 proj → 128-d, L2-normalised           │
│ Dense per-location map (NO RoIAlign — fully convolutional, so    │
│ ONNX/TFLite conversion stays simple). At inference the app      │
│ gathers the embedding at the detection centre.                  │
│ Trained with ArcFace margin loss (s=30, m=0.5) — training-only  │
│ classifier weight, never exported.                              │
└──────────────────────────────────────────────────────────────────┘
```

**Scope:** only RECOGNIZABLE faces (~1-30 m, face clearly visible).
Distant tiny faces are OUT of scope — no P2/high-res level, min face
~16 px at 320 input. Single detection class: `face`.

**Export-friendly choices:** ReLU6 (INT8-friendly, no swish), GroupNorm
in heads (batch-independent), dense embedding map (no RoIAlign/NMS in
the graph). The exported model returns RAW head outputs (cls/reg/ctr
maps + embedding map); decode + NMS run on-device (see §5).

## 2. Exact parameter counts (measured, `python model.py`)

| Part | Params |
|---|---:|
| Backbone | 2,170,848 |
| FPN (width 128) | 494,336 |
| Detection head | 893,961 |
| Embedding head | 312,192 |
| **TOTAL (with embed head)** | **3,871,337 (3.871M)** |
| **TOTAL (v1 detection-only, default)** | **3,559,145 (3.559M)** |

Both inside the 3-5M target (~4M sweet spot). The ArcFace classifier
weight is training-only and is NOT counted here (it never ships).

## 3. Training recipe (train.py)

- **Loss (v1):** FCOS detection loss = focal cls + IoU reg + BCE
  centerness, equal weights (1.0 / 1.0 / 1.0). Phase 2 adds
  `embed_weight (1.0) × ArcFace loss` on the P3 embedding map at
  positive FCOS locations.
- **Optimiser:** AdamW, lr 1e-3, weight_decay 1e-4, warmup 1000 steps,
  cosine decay. Grad clip 1.0. AMP on CUDA, **loss in fp32** (box areas
  overflow fp16 — the TS1 run-1 NaN lesson).
- **Loss guard:** non-finite loss skips the update; 10 non-finite
  steps aborts the run. An epoch with zero finite steps aborts.
- **Checkpoints:** every 2 epochs + best (val mAP@0.5) + final;
  auto-resume from the latest checkpoint; `history.json` per epoch.
- **Data:** COCO-format `train.json` / `val.json` in `--data-dir`
  (images resolved from `file_name` under the data dir / `images/` /
  `<split>/`). Every non-crowd annotation is class `face`. No identity
  fields are read in v1. Augmentation: horizontal flip + mild
  brightness/contrast.
- **Eval:** own mAP@0.5 implementation (no pycocotools), single class;
  demo frames with drawn boxes. Pure-torch NMS (no torchvision).
- **Defaults:** 30 epochs, img-size 384, batch 32, val-subset 500.
  `--dummy` runs a smoke test on synthetic data (no files).

## 4. Tracker (tracker.py) — temporal consistency, no second model

The video is **never cut or rejoined**: frames are processed strictly
in stream order; `update()` runs once per frame and `apply_blur()`
paints the blur onto that frame. Detection runs at 2-5 fps; the
tracker fills every frame in between.

```
detections (2-5 fps, may be [] on most frames)
        │
        ▼
FaceTracker.update(dets, t) ──► blur boxes for THIS frame
  1. predict: every live track advances by constant velocity
  2. match: greedy IoU (≥0.3) detection ↔ track
  3. unmatched detection → re-ID vs lost tracks (embedding cosine
     ≥0.55, else position IoU fallback) → else NEW track
  4. tracks unseen > grace_period_s → lost pool (re-ID window 10 s)
  5. output: smoothed boxes for all active + grace tracks
        │
        ▼
apply_blur(frame, boxes) — whole-frame Gaussian blur composited
through ONE soft alpha mask (rounded-rect per box + Gaussian feather),
allowlisted faces skipped. Returns a new image.
```

- **Smoothing:** alpha-beta filter — position EMA (alpha 0.5) +
  velocity EMA with a much smaller gain (0.15), because velocity is
  estimated from noisy measurements divided by dt. Padding: blur box
  expanded 15% per side so tracking error cannot expose a face edge.
- **Grace (fail-closed):** a missed face keeps its blur at the
  velocity-predicted position for `grace_period_s` (default 0.4 s).
  Production rule: grace ≥ 3× the detection interval (0.6 s at 5 fps)
  so two consecutive dropped detections still cannot flash a face.
- **Re-ID:** embedding cosine ≥ 0.55 against lost tracks (10 s
  window) restores the same ID + allowlist decision. v1 has no
  embeddings, so position-based re-ID (IoU ≥ 0.3 vs the lost track's
  box) is the fallback.
- **Allowlist:** embedding match ≥ 0.6 against the user's allowlist
  → face is NOT blurred. No embedding / no match → blurred
  (fail-closed).
- **Eval hooks:** every frame logs `{frame, t, track_id, box,
  blurred, event, allowlisted}` (`new` / `update` / `grace` /
  `lost` / `reid(...)`); `summarize_events()` gives ID counts for
  flicker-rate / ID-switch eval against ground truth.

## 5. On-device inference contract

The exported model returns raw maps; the app (or a thin native layer)
must do, per detection cycle (every ~6th frame at 30 fps):

1. `score = sigmoid(cls) * sigmoid(ctr)` per location, threshold 0.05.
2. Decode boxes: `x1 = cx - l, y1 = cy - t, x2 = cx + r, y2 = cy + b`
   (cx, cy = location centre in input pixels).
3. NMS, IoU 0.5, keep top 100.
4. (Phase 2) Gather the 128-d embedding at each detection centre on
   the P3 map (stride 8) for the tracker/allowlist.
5. Feed boxes (+ embeddings) to the tracker; blur per frame.

`train.py:decode_detections` is the reference implementation of
steps 1-4 in PyTorch.

## 6. CPU-verified on this VM (bg-removal-venv, torch 2.15.0+cpu)

| Check | Result |
|---|---|
| Param count (with embed) | **3,871,337** |
| Param count (v1 detection-only) | **3,559,145** |
| Forward, batch 2 @ 320px | shapes OK (cls 40/20/10, reg, ctr); **270 ms/image** on this VM's shared CPU — a VM number, NOT a phone number |
| 5 training steps, dummy data | all losses finite: 2.291 → 4.723 → 3.272 → 2.392 → 2.199 (random init + different random batch each step, so not monotonic; first→last down) |
| Full `train.py --dummy` run | 1 epoch, 4 steps, loss 2.154, `final.pt` (42 MB fp32 incl. AdamW states) + `history.json` written; eval runs (mAP 0.0 on random data, expected) |
| Auto-resume | re-run with `--epochs 2` resumed from `final.pt` at epoch 1 |
| `--embed` gate | fails fast with a clear message pointing at DATA-LICENSES.md |
| NMS (pure torch) | unit check passed (kept [0, 2] of 3 boxes) |
| ONNX export (opset 13) | **509 KB + 14 MB external data** (fp32); `onnx.checker` OK; onnxruntime runs it, **max \|torch − onnx\| = 4.77e-06**; dynamic batch verified at batch 1, 2, 4 |
| TFLite INT8 | **NOT verified on this VM** — no TensorFlow/onnx2tf here; `export.py --tflite` fails loudly with install instructions and writes NO fake file. Run on Kaggle (see §7) |
| Tracker scenario A (300 fr @ 30fps, 5fps det, 20% drops) | grace 0.4 s: **6/300 frames unblurred** (one 0.6 s detection gap exceeded grace; 0 unblurred *within* any grace window), **0 ID switches** (position re-ID restored the track). Grace 0.6 s: **0/300 unblurred, 0 ID switches** |
| Tracker jitter (same test) | per-detection-step centre move **5.23 px raw → 3.84 px smoothed**; per-frame max step **14.7 px → 4.6 px**; per-frame step std **2.02 px → 0.88 px**; mean \|centre − GT\| **3.08 px → 2.72 px** |
| Tracker scenario B (leave 2 s, re-enter elsewhere, allowlisted) | same ID restored via embedding (re-id event 1); **0 frames blurred while allowlisted** |
| Tracker scenario C (feathered blur) | mean \|pixel diff\| inside box **64.5**, far outside **0.0**, soft feathered edge **True** |
| Kaggle kernel builder | generates `train-v1/train.ipynb` (5 cells) + `kernel-metadata.json`; train cell uses `--no-embed`; placeholder slugs (coordinator replaces) |

Note: ONNX export prints a non-fatal `version_converter` warning
("No Adapter From Version $16 for Identity") from the dynamo exporter;
the exported file still passes `onnx.checker` and matches torch to
4.77e-06, so it is cosmetic.

## 7. NOT yet verified (needs GPU / real data / TF machine)

- Real-data training: loss curve, convergence, val mAP@0.5 on real
  faces, and the detection quality bar for recognisable faces.
- Kaggle kernel end-to-end (mounts, data counts, full 30-epoch run).
- TFLite INT8 conversion + accuracy after quantisation + on-phone
  latency (target ~10-30 ms/frame on a mid-range phone; the 270 ms
  VM-CPU number says nothing about this).
- Embedding head (phase 2): ArcFace training, re-ID accuracy, and the
  allowlist false-accept/false-reject rates.
- Tracker on REAL video (the synthetic test uses clean Gaussian
  noise; real detector noise, occlusions, and fast head turns are
  harder). Recommended grace for production: 0.6 s at 5 fps.

## 8. Files

| File | What |
|---|---|
| `code/model.py` | FaceBlurNet (backbone + FPN + FCOS head + embed head); `python model.py` prints exact param counts |
| `code/train.py` | Training (detection-first default; `--embed` fails fast in v1); `--dummy` smoke mode |
| `code/export.py` | ONNX export + onnxruntime check; TFLite INT8 via onnx2tf (needs TF; fails loudly without it) |
| `code/tracker.py` | CPU-only tracker (numpy + PIL): IDs, EMA smoothing, grace, re-ID, allowlist, feathered blur, event log |
| `code/test_tracker.py` | Synthetic tracker verification (scenarios A/B/C above) |
| `kaggle/build_train_kernel.py` | Builds the Kaggle GPU training kernel (notebook JSON + metadata); slugs via CLI args, placeholders by default |
| `kaggle/train-v1/train.ipynb` + `kernel-metadata.json` | Generated kernel (placeholder slugs — coordinator replaces) |
| `../DATA-LICENSES.md` | License verdicts (detection data cleared; identity data not) |
