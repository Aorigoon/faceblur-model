# FaceBlur v3 — launch checklist (two-stage teacher-student)

Prepared 22 Nov 2026 by the train-prep agent. **No kernel has been
pushed.** Epoch counts are parameterized; defaults below are the
largest pair that fits the 5.78h quota WITH Kaggle eval.

## Decisions locked in (with reasons)

- **Stage 1 resumes from v2 best.pt (NOT from scratch).** From-scratch
  is infeasible in budget: v1 took 6.8h for 30 epochs; 5.78h must
  cover both stages + eval. Resume is the only way two stages fit.
- **Stage 1 LR: RESUMED schedule, no reset.** Verified sane across
  the full plausible range (43–48k images, 8–15 new epochs):
  start 1.2e-04–3.4e-04, end 6e-06–5e-05. Nominal (45k, 10 new):
  **1.97e-04 → 1.99e-05**. The v2-ablation dead-LR trap does not
  apply (resume step 50,000 is mid-cosine on the 70,300-step
  schedule, not past its end). The setup cell ASSERTS the start LR
  is inside 1e-04–5e-04 and the end LR < 1e-04 — a bad combination
  fails fast at setup, before any GPU burn.
- **Stage 2 LR: RESET (fresh cosine 3e-4 → ~0).** The resumed
  alternative is marginal (nominal 60k: 3.14e-04 → 1.05e-04, never
  reaches the low-LR tail) and fragile to stage 1's unknown best
  epoch. Reset is implemented in train.py (`--reset-scheduler` /
  `--reset-lr`, dummy-verified incl. the `initial_lr` trap) and
  decouples stage 2 from stage 1's schedule entirely.
- **Centerness untouched** (proven frozen; tight teacher boxes are
  the fix for the loose-OID-box problem, not more centerness work).

## GPU budget (measured v2 rate 0.63 s/step; setup ~0.2h/kernel)

| Plan | Stage 1 | Stage 2 | Eval | Total | Verdict |
|---|---|---|---|---|---|
| 10 + 5 (DEFAULT) | 2.46h | 1.64h | 1h Kaggle | **5.50h** | FITS (0.28h margin — thin) |
| 10 + 8 | 2.46h | 2.62h | 1h Kaggle | 6.49h | OVER by 0.71h |
| 10 + 8, eval on Colab | 2.46h | 2.62h | 0h Kaggle | 5.48h | FITS (v2's eval ran on Colab) |
| 15 + 5 | 3.69h | 1.64h | 1h Kaggle | 6.73h | OVER by 0.95h |
| 10 + 10 | 2.46h | 3.28h | 1h Kaggle | 7.14h | OVER by 1.36h |

Check the quota at launch (shared with TS1): `5.78h` was the figure
at v3 prep start; TS1 may have used some since.

## Datasets ready (all PRIVATE, verified)

| Dataset | Version | Contents (verified) |
|---|---|---|
| zainislamicstudio/faceblur-v2-ckpt | v1 (new) | best.pt 43,050,481 B — ep39, best_map 0.35503, scheduler step 50,000 |
| zainislamicstudio/faceblur-code | v3 (new) | train.py 44,981 B (has --reset-scheduler) + model.py 10,223 + tracker.py 22,304 + eval_vlog.py 13,718 + test_tracker.py 9,678 |
| zainislamicstudio/faceblur-oid-face-train | v1 | 40,000 imgs, 125,506 boxes (pre-existing) |
| zainislamicstudio/faceblur-widerface-val | v3 | 3,226 imgs, 39,112 boxes (pre-existing, EVAL-ONLY) |

## Still TBD (blockers for launch — other agents)

- **Stage 1:** teacher pseudo-label dataset slug (~45k images).
  Builder takes it as `--pseudo-data`.
- **Stage 2:** MIAP additions dataset slug (~20k images).
  Builder takes it as `--additions-data`.
- **Stage 2:** stage-1 best checkpoint dataset
  `zainislamicstudio/faceblur-v3-stage1-ckpt` — created BETWEEN
  stages (download stage-1 best.pt, upload as a new dataset).
- **Stage 2:** stage-1 best epoch (sets `--resume-epoch` and
  `--epochs`; new = E2 − (Eb + 1)).

## Stage 1 — launch

```bash
cd ~/workspace/faceblur-model/kaggle
python3 build_train_kernel_v3.py --stage 1 \
    --pseudo-data zainislamicstudio/<REAL-PSEUDO-SLUG> \
    --epochs 50
kaggle kernels push -p kaggle/train-v3-stage1
```

- Expected kernel slug (derived from title):
  `faceblur-v3-stage-1-teacher-pseudo-labels-resume`
- Resume: v2 best.pt ep39 → 10 new epochs (40–49).
- LR (resumed): 1.97e-04 → 1.99e-05 at 45k images.
- Pre-launch checks: quota ≥ ~2.7h; pseudo dataset exists + is
  PRIVATE; its annotations file is annotations.json or train.json;
  images as zip parts / single zip / images/ dir (all handled).
- After COMPLETE: download best.pt + history.json; record the best
  epoch (Eb) and best mAP; upload best.pt as the stage-1-ckpt
  dataset (PRIVATE) before stage 2.

## Stage 2 — launch (after stage 1 + ckpt dataset)

```bash
cd ~/workspace/faceblur-model/kaggle
python3 build_train_kernel_v3.py --stage 2 \
    --additions-data zainislamicstudio/<REAL-MIAP-SLUG> \
    --resume-epoch <STAGE-1-BEST-EPOCH> --epochs <Eb+6>
kaggle kernels push -p kaggle/train-v3-stage2
```

- `--epochs` = Eb + 6 gives 5 new epochs (Eb+1 .. Eb+5).
  Default in the builder (Eb=49, E2=55) is the same 5-new shape.
- Expected kernel slug (derived from title):
  `faceblur-v3-stage-2-real-data-fine-tune`
- LR (reset): fresh cosine **3e-4 → ~0** over the new epochs.
- Pre-launch checks: quota ≥ ~1.9h (5 epochs) or as budgeted;
  stage-1-ckpt dataset exists + PRIVATE + best.pt epoch matches
  `--resume-epoch` (the setup cell asserts this and fails fast);
  MIAP dataset exists + PRIVATE.

## Builder + verification evidence

- Builder: `kaggle/build_train_kernel_v3.py` (`--stage 1|2`).
- Generated (placeholder slugs — regenerate before push):
  `kaggle/train-v3-stage1/`, `kaggle/train-v3-stage2/`.
- Setup cells end-to-end tested on fake mounts (both stages):
  zip-parts + single-zip + images/-dir layouts, COCO merge with
  count asserts, id remap, file_name prefixing, spot-checks,
  resume wiring (epoch/best_map/scheduler-step asserts), LR plan
  prints. Stage 1: 60 pseudo images staged, 0/120 spot-check
  missing. Stage 2: merged 100 images (40+60), 200 boxes (80+120),
  0/260 spot-check missing.
- train.py `--reset-scheduler` dummy-verified: fresh cosine from
  3e-4 (start 1.50e-04 after 2-step warmup), base_lrs [3e-4],
  ends at 0.0; plain resume unbroken (scheduler continued 4→12).
- No kernel pushed, no GPU used, no 429 hit during prep.
