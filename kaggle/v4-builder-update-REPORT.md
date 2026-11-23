# FaceBlur v4 — builder-update report (builder-update agent, 23 Nov 2026)

Prepared ~00:05–00:25 PKT, 23 Nov 2026. **No kernel pushed
(coordinator launches). No GPU used. No 429 hit. STATUS.md
untouched.**

## What changed and why

The v4 train builder was DONE and verified — but it mounted only
TWO image datasets. The labels agent found training needs THREE:
the two existing sets yield only 22,645 usable images (OID Person
boxes exist for just 5,162/40,000 v1 images), so 35,322 fresh MIAP
images were added as a third dataset. This update adds that mount
and routes every image by its `source` field.

## Builder changes (`kaggle/build_train_kernel_v4.py`)

- **New arg `--new-images-data`** (default
  `zainislamicstudio/faceblur-v4-person-images`); added to
  `DATASET_SOURCES` — **6 mounts now** (3 image + labels + v2-ckpt
  + code v4).
- **Setup cell, step 3:** third mount discovered via
  `images.zip.part00` / `image_list.txt` markers. Comment states
  `new_labels.json` inside the images dataset is IGNORED (merged
  annotations live only in the labels dataset).
- **Setup cell, step 7 (new):** fresh MIAP stages via the SAME
  `stage_images` helper (cat 4 parts → unzip) into
  `data/images/miap_new/`; assert `n_new >= 35000` (real: 35,322).
  OID stays flat in `data/images/`; additions in
  `data/images/additions/`.
- **Setup cell, step 9 (rewritten): SOURCE-ROUTED resolution.**
  `SOURCE_DIR = {"oid": "", "miap": "additions", "miap_new":
  "miap_new"}`. Every image resolves ONLY under its own source
  dir; missing/unknown `source` fails fast; NO cross-mount
  fallback (the old bare-name → additions fallback is GONE).
  Prints per-source counts per split. The FULL check still covers
  every train/val image (not a sample).
- **Kept unchanged:** count asserts (train 50k–60k, val 1500–2500;
  real 58,739/2,000 fit), duplicate file_name assert, train/val
  leakage assert, spot-checks (first 200 + 100 random/split),
  resume asserts (epoch 39, best_map ≈ 0.35503, scheduler step
  50000), guard greps (--reset-best-map + BEST-MAP RESET logic,
  --reset-scheduler, loss guard `nan_steps >= 10`, best/final +
  periodic checkpoint code), train cell flags (48 epochs, img 384,
  batch 32, center-radius 1.5, ctr-weight 1.5, --reset-scheduler
  --reset-lr 3e-4 --reset-best-map), quota auto-cut.
- **Budget defaults updated:** `--train-images` 58000 → **58739**;
  docstring + notebook markdown updated to the real numbers
  (three image sets, 14,680 steps, 2.57h train).

## Budget (recomputed from the REAL train size)

Quota re-checked at build time: **GPU 3.21h remaining**
(`kaggle quota`, 23 Nov ~00:05 PKT; refresh 2026-11-28T00:00Z).
3.21h ≥ 3.0h, so **the 8-epoch plan stands — the auto-cut did NOT
trigger.**

| Item | Math | Hours |
|---|---|---|
| Steps/epoch | 58,739 train // 32 | 1,835 |
| New steps | 1,835 × 8 epochs | 14,680 |
| Train | 14,680 × 0.63 s (measured v2 rate) | **2.57h** |
| Setup | unzip/stage + asserts | ~0.2h |
| **Total** | | **2.77h** |
| Quota | | 3.21h |
| Cap (quota − 0.3h margin) | | 2.91h |
| **Margin** | 3.21 − 2.77 | **0.44h** |

FITS (2.77h ≤ 2.91h cap). Builder output at build time:
`BUDGET: 58739 train images -> 1835 steps/ep x 8 ep = 14680 steps
x 0.63 s/step = 2.57h train + 0.2h setup = 2.77h total vs quota
3.21h (cap with 0.3h margin: 2.91h)` / `BUDGET FITS with 0.44h
margin`.

Auto-cut verified separately (temp copy, real build untouched):
quota 2.9h → cuts to 7 new epochs (total 47), 2.45h total, fits
with 0.45h margin. Quota 1.0h → builder REFUSES (`BUDGET OVER:
2.45h > 0.70h cap`).

## Datasets re-verified live (read-only Kaggle probes)

- `faceblur-v4-person-images` v1: 9 files — `images.zip.part00`
  (600,000,000 B), `.part01` (600,000,000 B), `.part02`
  (600,000,000 B), `.part03` (492,182,869 B), `new_labels.json`,
  `image_list.txt`, README, stats, zip_stats. Matches the labels
  report byte-for-byte.
- `faceblur-v4-person-upper-labels` v2: train.json 87,397,461 B,
  val.json 2,899,533 B — byte counts match the local
  `data/v4-final/` copies exactly.
- Local real labels (the test's input): train 58,739 imgs /
  269,761 boxes; val 2,000 / 9,024; sources train oid 6,593 /
  miap 17,987 / miap_new 34,159, val oid 224 / miap 613 /
  miap_new 1,163; 0 missing `source`; 0 prefixed file_names; 0
  file_names claimed by more than one source (routing is
  unambiguous).

## Test evidence (`scratch/test_v4_setup_cell_update.py`)

Setup cell run VERBATIM (only `/kaggle/input` + `/kaggle/working`
remapped) on fake mounts + the FULL REAL labels:

**Happy path — PASSED.** Fake mounts: OID images/ dir (40,000
empty jpgs: 6,817 real oid names + fillers), additions single
images.zip (20,000: 18,600 real miap names + fillers), fresh MIAP
as a real 4-part split zip (35,322 real miap_new names) +
`new_labels.json` DECOY (garbage counts — if the cell ever read
it, the count asserts would fail). Results:
- `reassembling 4 fresh MIAP parts...` → staged 35,322; OID
  40,000; additions 20,000.
- Labels: train 58,739 / 269,761 boxes; val 2,000 / 9,024.
- Source counts: train `{'oid': 6593, 'miap': 17987, 'miap_new':
  34159}`, 0 missing; val `{'oid': 224, 'miap': 613, 'miap_new':
  1163}`, 0 missing (FULL check, all 60,739 images).
- Train/val disjoint: 58,739 + 2,000, 0 overlap. Spot-checks
  0/300 train + 0/300 val missing.
- Output file_names routed by source (verified per image against
  its `source` field): train bare 6,593 / `additions/` 17,987 /
  `miap_new/` 34,159; val 224 / 613 / 1,163.
- Guards verified; resume wiring OK (ep39, best_map 0.35503,
  scheduler step 50000); LR plan fresh cosine 3e-4 → 0 over 8
  epochs × 1,835 steps = 14,680 steps, warmup 1,000; evals
  [44, 47]; time estimate 2.57h. `checkpoint_ep39.pt` present.

**Negative test (wrong-mount routing) — PASSED.** One miap_new
train file (`000037c2dd414b46.jpg`) removed from the miap_new zip
and planted in the OID mount instead (staged new count 35,321,
still ≥ 35,000, so staging passed and the failure isolated to
resolution). The cell FAILED as required:
`train: 1 images do not resolve under their SOURCE mount (first
5: ['000037c2dd414b46.jpg (source=miap_new)'])` — proving an image
resolves ONLY via its source mount, with no cross-mount fallback.

**Notebook compile-check — PASSED.** All 4 code cells compile
(IPython `!` lines stripped); 5 cells total. `kernel-metadata.json`
lists all 6 mounts; notebook contains `faceblur-v4-person-images`,
`miap_new`, `SOURCE_DIR`, `--reset-best-map`, `--reset-scheduler`,
`--reset-lr 3e-4`, `--epochs 48`, loss-guard + checkpoint strings.

Test roots cleaned up (`/tmp` back to 0 used). Runtime ~39 s,
CPU-only.

## Observations (not blockers)

- Mean box area fraction on the REAL labels is 0.074 (train) /
  0.073 (val) — above the setup cell comment's rough guess of
  ~0.02–0.05. Informational print only (no assert); plausible for
  head+shoulders boxes with frac 0.50 on ~65% of boxes. No change
  made.
- The builder's BUDGET OVER message still suggests cutting to 7
  epochs even when the auto-cut already applied (cosmetic, in the
  pre-existing message). No change made.

## Launch command (coordinator — after the launch gate)

```bash
cd ~/workspace/faceblur-model/kaggle
# re-check quota first: kaggle quota  (need >= ~2.9h for 8 epochs;
#  if < 3.0h, rebuild with --quota-hours <value> for the 7-epoch cut)
python3 build_train_kernel_v4.py --quota-hours <FRESH-QUOTA>
kaggle kernels push -p kaggle/train-v4
```

- Kernel id: `zainislamicstudio/faceblur-v4-train`; title
  "FaceBlur v4 person-upper-part train" (expect slug
  `faceblur-v4-person-upper-part-train`).
- Resume: v2 best.pt ep39 → 8 new epochs (40–47). LR (reset):
  fresh cosine **3e-4 → ~0** over 14,680 steps. Config B
  (center-radius 1.5, ctr-weight 1.5). Best.pt chances: ep44, ep47.
- Pre-launch checks: quota ≥ ~2.9h (3.21h at 00:05 PKT 23 Nov);
  labels dataset v2 LIVE (verified above, byte counts match);
  images dataset v1 LIVE (verified above); code dataset v4 live
  (verified in the v4-trainprep report; setup cell re-verifies the
  guards from the mounted copy at launch).
- After COMPLETE: download best.pt + final.pt + history.json;
  record best epoch + best val mAP (upper-part scale — NOT
  comparable to v2's 0.35503 face mAP); eval on Kaggle CPU with
  eval_coverage.py (headline = coverage, NOT WIDER mAP) + the
  deciding vlog eval.

## Files delivered

- `kaggle/build_train_kernel_v4.py` (updated: third mount +
  source routing)
- `kaggle/train-v4/train.ipynb` + `kernel-metadata.json` (rebuilt,
  compile-checked, 6 mounts, NOT pushed)
- `scratch/test_v4_setup_cell_update.py` (happy path + negative
  wrong-mount test, both PASSED)
- This report: `kaggle/v4-builder-update-REPORT.md`
