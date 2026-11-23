# Face-blur model for KapShorts — FaceBlurNet v1–v5

From-scratch face/person detector (FaceBlurNet, ~3.5–3.9M params) built to blur
recognizable faces in vlogs on-device (ONNX + TFLite INT8). Work ran
21–23 Nov 2026 on Kaggle GPU + Modal T4, coordinated from this repo's
`STATUS.md`.

## Status: STOPPED — NOT shippable

**All face-blur work stopped 23 Nov 2026 (Zain's order).** No training or eval
is running. This repo is a code + docs snapshot only.

## What happened (v1–v5)

| Version | What it tried | Verdict |
|---|---|---|
| v1 | Detection-only from scratch, 30 epochs on 40k OID faces | mAP@0.5 0.352; 11% vlog flicker, missed recognizable faces, giant FP boxes — NOT shippable |
| v2 | Center sampling + centerness reweight, resumed from v1 | mAP 0.355 (+0.003); centerness frozen — fix did not work |
| v3 | Teacher-student (BlazeFace pseudo-labels, stage 1) + real-label stage 2 | Stage 1 REGRESSED to mAP 0.168 (teacher's missed faces became false background); stage 2 moved to Modal, superseded by v4 |
| v4 | Reframe: detect "person / upper part of person" instead of face | Still-image coverage 0.9633 (LiteRT TFLite); vlog flicker 0.1034, faces flash up to 2s — NOT shippable; bottleneck became tracking in crowds |
| v5 | Tight head-only boxes, 24% crowd-dense mix, 8 epochs on Modal T4 | Flicker 0.0310 vs v4 0.0309 (unchanged), recall −10.5%, boxes barely shrank (0.99×) — NOT shippable |

Root cause (23 Nov): the detector goes blind in crowds for 2–4s at a time —
tracker/box fixes hit the detector's ceiling. Small model + shallow training
can't see small faces in crowds. The vlogger allowlist (Phase 2) was never
built — no version leaves the vlogger unblurred.

Full measured history: **`STATUS.md`** (coordinator log, 21–23 Nov).
Eval reports live locally in `eval/` (not in this repo push — see SNAPSHOT.md).

## What's in this repo

- `code/` — model, training, export (ONNX + TFLite INT8 via LiteRT), tracker,
  eval harnesses (WIDER mAP, coverage, vlog flicker, TFLite)
- `kaggle/` — kernel builders, notebooks, checklists, prep reports
- `modal/` — Modal app for stage-2 / v5 training + eval (profile `aorigoon`)
- `data/` — prep scripts, ID lists, logs, teacher metadata, eye-check renders
  (no bulk image data — that lives on Kaggle)
- `logs/` — run logs; `scratch/` — top-level helper scripts
- `STATUS.md` — full coordinator status log; `DATA-LICENSES.md` — license
  verdicts (detection data commercially clear; no clean commercial identity
  data for the embedding head); `ALL-IN-ONE-PLAN.md` — the all-in-one vision
- `requirements-export.txt` / `requirements-track.txt` — pip freeze snapshots
  of the two local venvs (see below); `faceblur-code-v2.zip` — v2 code bundle

## What's NOT here (snapshot map)

- **Training/eval data** — PRIVATE Kaggle datasets under `zainislamicstudio/`:
  `faceblur-oid-face-train` (40k imgs), `faceblur-v3-data-additions` (20k),
  `faceblur-v3-teacher-labels` (40k), `faceblur-v4-person-images` +
  `faceblur-v4-person-upper-labels`, `faceblur-v5-crowd-images` +
  `faceblur-v5-crowd-labels`, `faceblur-widerface-val` (eval-only),
  `faceblur-vlog-test` (eval-only clips)
- **Code snapshots on Kaggle** — `faceblur-code` (v3, 22 Nov; this repo is
  newer — tracker.py + eval_vlog_tflite.py are 23 Nov)
- **Checkpoints** — PRIVATE Kaggle ckpt datasets: `faceblur-v1-ckpt`,
  `faceblur-v2-ckpt`, `faceblur-v4-ckpt`, `faceblur-v5-ckpt` (+ local
  `kaggle/*/output/` and `exports*/` dirs, not pushed)
- **Eval evidence** — local `eval/` dir (reports, demo frames/clips); see
  `SNAPSHOT.md` for the full map

## Venvs (not in repo — 3.5 GB total)

- `.venv-export` — LiteRT export/eval env → `requirements-export.txt`
- `.venv-track` — tracker/vlog-eval env → `requirements-track.txt`

Recreate with `python3 -m venv` + `pip install -r requirements-*.txt`.
