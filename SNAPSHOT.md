# Snapshot map — face-blur (23 Nov 2026)

This repo (`Aorigoon/faceblur-model`, private) holds the **code + docs**
snapshot of the face-blur project (FaceBlurNet v1–v5, 21–23 Nov 2026).
Work is STOPPED (Zain, 23 Nov). No training/eval is running.

## In this repo

- `code/` — all model/train/export/tracker/eval code (incl. 23 Nov
  `tracker.py`, `eval_vlog_tflite.py`)
- `kaggle/` — kernel builders (`build_*.py`), notebooks, checklists, reports
- `modal/` — Modal app + staging evidence
- `data/` — prep scripts, ID lists, logs, teacher metadata, eye-check renders
- `logs/`, `scratch/` (top-level scripts only)
- `STATUS.md`, `DATA-LICENSES.md`, `ALL-IN-ONE-PLAN.md`,
  `requirements-export.txt`, `requirements-track.txt`,
  `faceblur-code-v2.zip`, `kaggle-audit-2026-11-23.log`

## NOT in this repo — where it lives

**Kaggle datasets (account `zainislamicstudio`, all PRIVATE):**

| Dataset | Contents |
|---|---|
| `faceblur-oid-face-train` | v1 train: 40,000 imgs, 125,506 boxes, 2.28 GB |
| `faceblur-widerface-val` | Eval-only: 3,226 imgs, 39,112 boxes |
| `faceblur-vlog-test` | Eval-only: 4 clips × 45s + 600 sparse + 900 dense frames |
| `faceblur-code` | Code snapshot v3 (22 Nov — older than this repo) |
| `faceblur-v1-ckpt`, `faceblur-v2-ckpt` | v1/v2 checkpoints |
| `faceblur-v3-data-additions` | 20,000 MIAP/OID imgs, 63,889 boxes |
| `faceblur-v3-teacher-labels` | 39,981 imgs, 94,442 BlazeFace boxes |
| `faceblur-v4-person-images`, `faceblur-v4-person-upper-labels` | v4 person/upper-part data |
| `faceblur-v4-ckpt` | v4 checkpoints |
| `faceblur-v5-crowd-images`, `faceblur-v5-crowd-labels` | v5 crowd-dense data |
| `faceblur-v5-ckpt` | v5 checkpoints |
| `faceblur-v1-export`, `faceblur-v2-export` | Export/eval bundles |

**Local only (VM `~/workspace/faceblur-model/`, NOT pushed):**
`eval/` (eval reports, demo frames/clips, coverage JSONs), `exports*/`
(ONNX + TFLite files), `kaggle/*/output/` (checkpoints, history.json),
`data/` bulk subdirs (images/labels), `.venv-export` / `.venv-track`
(3.5 GB — requirements frozen in `requirements-*.txt`).

**Eval evidence zip on Google Drive:** name not recorded in STATUS.md —
check Drive for the face-blur eval zip if the local `eval/` dir is gone.
