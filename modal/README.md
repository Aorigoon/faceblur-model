# FaceBlur v3 stage 2 + eval — Modal app

Stage 2 (fine-tune from the stage-1 best checkpoint on REAL labeled
data: OID 40k + MIAP additions 20k = 60,000 images, 189,395 boxes)
and the full eval run on **Modal, profile `aorigoon` ONLY** (Zain,
22 Nov 19:23). Stage 1 stays on Kaggle.

## Hard rules

- **ALWAYS `--profile aorigoon` on EVERY modal command.** The other
  profile `modal-second` is the $28 bg-removal account — NEVER run
  anything on it, never list its apps/volumes.
- **HARD CAP $8 total spend on aorigoon.** Billing verified 22 Nov
  19:27: $21.57 of $30 credits used → ~$8.43 remaining. Check
  `modal billing summary --profile aorigoon` BEFORE and AFTER every
  run. STOP all runs immediately if spend approaches $8.
- **NO test containers** (Zain's rule — warm-up time is billed). The
  first GPU run must be the REAL stage-2 training. The GPU path is
  already proven (smoke test 22 Nov 18:33–18:39).
- Checkpoints/results MUST come back to the VM (`modal volume get`)
  — never leave the only copy on Modal.
- Scoring rule is **cls-only** (adopted in v2); centerness is PROVEN
  frozen — do not touch it. **onnx2tf is PROVEN broken** on this
  graph — LiteRT path only (`code/tflite_litert.py`).

## Files in this dir

| File | What it is |
|---|---|
| `app.py` | The Modal app: `stage_data` (CPU) + `stage2_train` (T4) + `stage2_eval` (T4) + local entrypoint dispatch |
| `cls_decode.py` | Cls-only decode (mirrors `train.decode_detections` exactly, score = sigmoid(cls) only). Uploaded to the Volume's `code/` dir; `code/train.py` is NOT modified |
| `run_eval.py` | Eval wrapper: patches the eval scripts' decode binding to cls-only at runtime, then calls the target's `main()` |
| `README.md` | This file |

## Volume layout (`faceblur-v3`, mounted at `/data`)

```
/data/code/            code files (uploaded from the VM — see below)
/data/datasets/<slug>/ raw Kaggle downloads (annotations + stats kept;
                       zip parts deleted after staging)
/data/data/            train.json (merged 60k) + val.json (WIDER)
                       + images/ (OID flat + additions/ + WIDER tree)
/data/wider/images/    WIDER-only image tree (LiteRT calibration)
/data/vlog/            vlog-test dataset (clips + frames)
/data/checkpoints/stage1/best.pt   stage-1 ckpt (coordinator uploads)
/data/stage2/          stage-2 outputs (checkpoints, demo)
/data/eval-v3/         eval outputs (tflite, jsons, frames)
/data/staging_report.json
```

Code lives on the **Volume** (not baked into the image) so a code fix
is a re-put, not an image rebuild. Update with:

```bash
MODAL=~/workspace/custom-connectors/custom.modal/venv/bin/modal
$MODAL volume put faceblur-v3 ~/workspace/faceblur-model/code/<file> \
    code/<file> --profile aorigoon
$MODAL volume put faceblur-v3 ~/workspace/faceblur-model/modal/<helper> \
    code/<helper> --profile aorigoon
```

## Setup already done (22 Nov, Modal prep agent)

- Volume `faceblur-v3` created (no clash — existing volumes are
  doc-studio-hf, qwen-coder-*, saloop-*).
- Secret `kaggle-credentials` created (KAGGLE_USERNAME/KAGGLE_KEY
  from `~/.kaggle/kaggle.json`, via temp file, never printed).
- All 11 code files uploaded to `/data/code/` and verified with
  `modal volume ls` (train.py 44,981 B = v3 code, has
  `--reset-scheduler`).
- Staging run — see "Staging verification" below.

## Launch commands (from this dir)

```bash
MODAL=~/workspace/custom-connectors/custom.modal/venv/bin/modal
cd ~/workspace/faceblur-model/modal

# 0) billing BEFORE (always)
$MODAL billing summary --profile aorigoon

# 1) stage data (CPU, already done — re-run is idempotent, skips
#    verified steps)
$MODAL run --profile aorigoon app.py --cmd stage-data

# 2) stage-2 training (GPU T4, ~2.2h for 6 new epochs)
#    --detach so a VM disconnect/reboot does not kill the run;
#    follow logs with: $MODAL app logs <app-id> --profile aorigoon
$MODAL run --profile aorigoon app.py --cmd train \
    --resume-epoch <STAGE-1-BEST-EPOCH> --new-epochs 6 \
    --ckpt-path /data/checkpoints/stage1/best.pt --detach

# 3) eval (GPU T4, ~1-1.5h)
$MODAL run --profile aorigoon app.py --cmd eval \
    --eval-ckpt /data/stage2/checkpoints/best.pt --detach

# 4) billing AFTER (always)
$MODAL billing summary --profile aorigoon
```

NOTE: `--profile aorigoon` goes BEFORE the app file
(`modal run --profile aorigoon app.py ...`). After the file it is
parsed as an entrypoint arg and fails with "No such option
'--profile'".

## Pre-launch checklist (stage 2 train)

1. **Stage 1 COMPLETE on Kaggle** (kernel
   `faceblur-v3-stage-1-teacher-pseudo-labels-resume`). Do NOT
   launch before it finishes.
2. **Download stage-1 best.pt + history.json** from the Kaggle
   kernel output to the VM (selective download — best.pt +
   history.json only; the v2 429 lesson: no bulk ListKernelOutput
   paging).
3. **Record stage-1 best epoch (Eb) + best mAP** from history.json
   (the epoch of best.pt — NOT the final epoch unless they match).
4. **Upload best.pt to the Volume:**
   ```bash
   $MODAL volume put faceblur-v3 <local-stage1-best.pt> \
       checkpoints/stage1/best.pt --profile aorigoon
   $MODAL volume ls faceblur-v3 checkpoints/stage1 --profile aorigoon
   ```
5. **Verify staged data:** `staging_report.json` exists on the
   Volume with `"verified": true` (see "Staging verification").
6. **Billing check:** credits remaining ≥ ~$5 (stage 2 + eval ≈
   $2.5–3.0; see cost estimate). STOP if spend approaches $8.
7. **Launch train** with `--resume-epoch <Eb>` and `--new-epochs 6`
   (or 8 — see cost estimate). Total `--epochs` is computed in the
   app as Eb + 1 + new_epochs.
8. **Watch the first epochs:** per-epoch loss lines stream to the
   run logs. **STOP the run if loss is NaN in the first epochs**
   (train.py's loss guard aborts after 10 non-finite losses, but
   an early human stop saves GPU hours). Stop with
   `modal app stop <app-id> --profile aorigoon` (app id is printed
   at launch, e.g. `ap-...`, and listed by `modal app list`).
9. **After COMPLETE: download results to the VM FIRST** (never
   leave the only copy on Modal):
   ```bash
   mkdir -p ~/workspace/faceblur-model/kaggle/train-v3-stage2-modal/output
   $MODAL volume get faceblur-v3 stage2 \
       ~/workspace/faceblur-model/kaggle/train-v3-stage2-modal/output \
       --profile aorigoon
   ```
   Then verify best.pt + final.pt + history.json exist locally
   before doing anything else.

## Pre-launch checklist (eval)

1. Stage-2 training COMPLETE and results downloaded to the VM.
2. `best.pt` exists at `/data/stage2/checkpoints/best.pt` on the
   Volume (the train function wrote it there).
3. Billing check (eval ≈ $0.60–0.90).
4. Launch eval (see above). It runs, in order: ONNX export →
   LiteRT INT8 export (200 WIDER calib images) → verify_tflite →
   full WIDER mAP torch cls-only @0.25 + prod @0.05 → full WIDER
   mAP INT8 cls-only @0.25 + prod @0.05 → full-clip vlog eval
   cls-only @0.25 (flicker, ID switches, demo frames + 10s demo
   clip). Everything lands in `/data/eval-v3/`.
5. **Download eval results to the VM:**
   ```bash
   $MODAL volume get faceblur-v3 eval-v3 \
       ~/workspace/faceblur-model/eval/v3-modal \
       --profile aorigoon
   ```
   Then verify `faceblur-v3-int8.tflite` + `eval_summary.json` +
   `vlog_eval.json` exist locally.

## Loss guard + checkpoint schedule (train.py v3, verified by reading)

- **Loss guard:** every step checks `torch.isfinite(loss)`. A
  non-finite loss prints
  `[train] WARNING: non-finite loss at epoch E step S (count N) —
  skipping update` and skips the optimizer step. At **10**
  non-finite steps the run **aborts** with
  `RuntimeError: [train] loss non-finite 10 times`. If a whole
  epoch has zero finite steps it aborts with
  `[train] no finite step in this epoch`. Loss is computed in
  fp32 (box areas overflow fp16 — TS1 run 1 went NaN from epoch 3).
- **Per-epoch visibility:** a loss line prints every 100 steps
  (`epoch E step N/M loss X (cls … reg … ctr …) lr … Ns`) plus a
  per-epoch summary line (`[train] epoch E done in M min — loss
  X [val mAP@0.5 Y]`). The Modal function streams these to the
  run logs live.
- **Checkpoints:** `save_every=2` → `checkpoint_ep<E>.pt` every 2
  epochs (at (epoch+1) % 2 == 0). `best.pt` whenever a val eval
  beats the running best (val eval runs every 5 epochs and at the
  last epoch). `final.pt` at the end. `history.json` rewritten
  after every epoch. Each checkpoint stores model + optimizer +
  scheduler state + best_map + cfg.
- **Resume:** `latest_checkpoint()` picks the newest
  `checkpoint_ep*.pt` (or `final.pt`). The app copies the stage-1
  best.pt in as `checkpoint_ep<Eb>.pt` so auto-resume finds it.
- **Scheduler reset:** `--reset-scheduler` discards the loaded
  scheduler and builds a fresh cosine from `--reset-lr` (3e-4) over
  the NEW epochs only; it sets BOTH `lr` and `initial_lr` on the
  optimizer groups (LambdaLR reads base_lrs from `initial_lr` —
  setting only `lr` would silently peak at 1e-3; caught by a dummy
  test). Adam moments are KEPT — only the schedule resets.

## Cost estimate (T4 $0.59/hr, measured v2 rate 0.63 s/step)

60,000 images, batch 32 → 1,875 steps/epoch → 19.7 min/epoch.

| Item | Time | Cost |
|---|---|---|
| Stage 2, 6 new epochs (train) | ~1.97h | ~$1.16 |
| Stage 2, 8 new epochs (train) | ~2.63h | ~$1.55 |
| Stage-2 setup + val evals + demo | ~0.2h | ~$0.12 |
| Eval (export + 2× torch mAP + 2× INT8 mAP + vlog) | ~1.0–1.5h | ~$0.59–0.89 |
| Staging (CPU, 2 runs: 1 failed + 1 OK) | ~5 min wall, 2nd run | **$0.02 measured** |
| **Total, 6 epochs + eval** | **~3.2–3.7h GPU** | **~$1.90–2.20 + $0.02 staging** |
| **Total, 8 epochs + eval** | **~3.8–4.3h GPU** | **~$2.25–2.55 + $0.02 staging** |

vs ~$8.41 remaining after staging → fits with ~$5.9–6.5 margin. Caveats:
volume I/O may slow the step rate vs Kaggle's 0.63 s/step (the
dataloader reads 60k images from the Volume); even at 2× slower,
6 epochs + eval ≈ $4.1 + staging — still inside the cap. Modal
also bills a small amount for the CPU/memory attached to GPU
functions on top of the $0.59/hr GPU rate; the margin absorbs it.

## Staging verification (DONE 22 Nov ~19:50 PKT)

Run `modal run --profile aorigoon app.py --cmd stage-data`, exit 0.
First attempt failed fast at the first Kaggle call with
`ModuleNotFoundError: No module named 'six'` (kaggle 2.2.5 imports
six without declaring it) — fixed by adding `six` to the staging
image; retry succeeded. No Kaggle 429 anywhere. Second run wall
time ~5.2 min including image build. Both images are now built and
cached (GPU image: torch 2.14.1, TF 2.21.0, litert-torch 0.10.0,
litert-quantizer 0.11.0, onnx 1.23.2, onnxruntime 1.32.0,
opencv 5.1.0.95, numpy 2.4.6).

Downloads (all byte-exact vs DATA-MANIFEST.md):

| Dataset | Files | Bytes | Verdict |
|---|---|---|---|
| faceblur-oid-face-train | 10 | 2,284,495,734 | OK |
| faceblur-v3-data-additions | 7 | 1,147,872,879 | OK (zip md5 `6cc61278f1cc063d055d5d409a215b73`) |
| faceblur-widerface-val | 3,229 | 369,908,936 | OK |
| faceblur-vlog-test | 1,507 | 400,431,836 | OK |

Staged data (all asserts passed):
- OID 40,000 + additions 20,000 images extracted; WIDER 3,226
  images copied to both `data/images/<events>` and
  `wider/images/<events>`; vlog 4 clips copied.
- **Merged `data/train.json`: 60,000 images, 189,395 boxes**
  (40,000/125,506 OID + 20,000/63,889 additions); unique
  file_names asserted.
- Spot-checks: **0/300 train + 0/200 val paths missing.**
- Zip parts deleted after verification (annotations/stats kept).
- `staging_report.json` on the Volume has `"verified": true`; a
  copy is at `modal/evidence/staging_report.json` on the VM.

Billing (profile aorigoon):
- BEFORE staging: metered $30.65, credits used $21.57 → $8.43 left.
- AFTER staging: metered $30.67, credits used $21.59 → **$8.41 left**.
- **Staging cost ≈ $0.02** (both runs + both image builds).
- Billed cost $0.00 throughout (credit-covered).
