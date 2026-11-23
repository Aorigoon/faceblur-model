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
| `faceblur-code` | Code snapshot v5 (22 Nov — older than this repo) |
| `faceblur-v1-ckpt`, `faceblur-v2-ckpt` | v1/v2 checkpoints |
| `faceblur-v3-data-additions` | 20,000 MIAP/OID imgs, 63,889 boxes |
| `faceblur-v3-teacher-labels` | 39,981 imgs, 94,442 BlazeFace boxes |
| `faceblur-v4-person-images`, `faceblur-v4-person-upper-labels` | v4 person/upper-part data |
| `faceblur-v4-ckpt` | v4 checkpoints |
| `faceblur-v5-crowd-images`, `faceblur-v5-crowd-labels` | v5 crowd-dense data |
| `faceblur-v5-ckpt` | v5 checkpoints |
| `faceblur-v1-export`, `faceblur-v2-export` | Export/eval bundles |

**Local only (VM `~/workspace/faceblur-model/`, NOT pushed):**
`kaggle/*/output/` (checkpoints, history.json — best.pt files are on Kaggle
as `faceblur-{v1,v2,v4,v5}-ckpt`; intermediate checkpoints go to the
`faceblur-intermediate-ckpts` dataset, see below), `.venv-export` /
`.venv-track` (3.5 GB — requirements frozen in `requirements-*.txt`,
recreatable with pip), `scratch/` bulk data (WIDER-val copy, extracted
frames, yt_full — all recreatable from Kaggle/YouTube).

**Eval evidence + clips zip on Google Drive (account
muhammedakbar291@gmail.com, folder "FaceBlur Snapshot", 23 Nov 2026):**
`faceblur-snapshot-drive.zip` — 4,805 files, 774,441,134 bytes (~739 MB),
md5 `a0e18732362df9baf91c41a72b6ccfc3` (size + md5 verified on Drive after
upload). Contents: `eval/` (8 reports, demo clips/frames, detection-cache
JSONs, v5 Modal demo frames — extracted `_frames/` excluded, recreatable
from the included clips), `data/vlog-clips/` (5 mp4s), `data/_staging/`
(street frames), `data/v5-tmp/` (OID/MIAP CSVs), `data/v5-crowd/`
intermediates, `data/v4-labels/` + `data/v4-rescue/`. Full file list +
md5s: `MANIFEST.md` in this repo (also at the zip root).
Folder: https://drive.google.com/drive/folders/16NzT1iRV__5m0p6ufWZeJ7NSF-YrWfJe

**Pending Kaggle datasets (scheduled job, 23 Nov 22:30 PKT — after the
429 cooldown):** `faceblur-intermediate-ckpts` (35 intermediate .pt,
~1.5 GB), `faceblur-v4-export`, `faceblur-v5-export` (ONNX + TFLite).
Same job also verifies the 13 not-yet-file-verified datasets above.
Status will be in `KAGGLE-SNAPSHOT-REPORT.md` (local, not in this repo
yet).
