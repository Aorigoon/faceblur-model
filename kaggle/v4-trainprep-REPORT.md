# FaceBlur v4 — train-prep report (train-prep agent, 22 Nov 2026)

Prepared ~21:35–22:13 PKT, 22 Nov 2026. **No kernel has been pushed.
No GPU used. No 429 hit.** Training + eval BOTH run on Kaggle
(Zain, 22 Nov 21:32 — night = Kaggle; NO Colab tonight).

## What v4 is

Zain's direction (22 Nov 21:29, SUPERSEDES the v3 stage-2 plan):
DROP the teacher entirely (v3 stage 1 REGRESSED: val mAP 0.355 →
0.167). REFRAME: the model learns PERSON-UPPER-PART
(head+shoulders), not face. Over-blur is GOOD — the goal is that a
human eye must not recognize the person. Same FaceBlurNet, single
class, now "person-upper-part". Training on KAGGLE (Zain's order);
Modal stage-2 plan CANCELLED — Modal was not touched at all.

## Decisions locked in (with reasons)

- **Resume v2 best.pt (ep39, face mAP 0.35503), NOT from scratch.**
  From-scratch is infeasible in budget (v1 took 6.8h for 30 epochs).
- **8 new epochs (40–47), total --epochs 48.** Fits the quota with
  margin (see Budget). Fallback 7 epochs (total 47) if quota < 3.0h
  at launch — the builder auto-cuts and says so.
- **LR: --reset-scheduler, fresh cosine 3e-4 → ~0.** The resumed
  schedule would start at ~7e-05 — too small for a new target — and
  is tied to the old run's step count. Reset decouples v4 from v2's
  schedule entirely. (train.py's --reset-scheduler was dummy-verified
  in v3, incl. the initial_lr trap.)
- **Config B (v2): center-radius 1.5, ctr-weight 1.5.** Batch 32,
  img 384, val-subset 500.
- **--reset-best-map (NEW, CRITICAL).** See below.
- **No WIDER mount in the training kernel.** v4 val comes from the
  held-out 2k upper-part boxes in the labels dataset. WIDER stays
  eval-only (coverage eval, CPU kernel).

## CRITICAL — best_map reset (the v3-stage-1 failure, fixed)

**The problem:** v2 best.pt carries best_map 0.35503, measured on
the FACE target. train.py's resume path loaded it verbatim
(`best_map = state.get("best_map", 0.0)`) with NO reset option.
On the new upper-part target the val mAP scale differs, so the old
bar could block best.pt saving entirely — exactly what happened in
v3 stage 1 (no best.pt was ever saved; evals 0.16787 / 0.16781 /
0.16734 never beat 0.35503).

**The fix:** train.py v4 adds `--reset-best-map` (CFG +
argparse + resume path). On resume it prints
`[train] BEST-MAP RESET: discarding resumed best_map 0.355 (old
target) — new bar starts at 0.000` and sets best_map = 0.0.
Weights, optimizer moments and (unless --reset-scheduler) the LR
schedule are untouched. All other train.py behavior unchanged.

**Dummy verification** (`scratch/test_reset_best_map.py`, CPU,
fake ckpt ep39 with best_map 0.9, mocked evals 0.42 @ ep44 then
0.30 @ ep47 — both below the trap bar, both above 0):
- WITH --reset-best-map: resumed at epoch 40 (best mAP so far:
  **0.000**), RESET line printed, **best.pt saved, best_map 0.42
  @ ep44**, final.pt saved. PASS.
- WITHOUT (control): resumed at epoch 40 (best mAP so far:
  **0.900**), no RESET line, **best.pt NOT saved** (reproduces the
  v3-stage-1 failure), final.pt saved. PASS.
- `ALL CHECKS PASSED` (exit 0). Full output in the test run log.

**Eval cadence note:** train.py evals every 5 epochs and at the
end, so this run's only best.pt chances are **ep44 and ep47**
(the setup cell computes and prints them, and asserts the list is
non-empty).

## Budget (measured v2 rate 0.63 s/step @ batch 32; setup ~0.2h)

Quota re-checked at build time: **GPU 3.21h remaining**
(`kaggle quota`, 22 Nov ~21:32 PKT; refresh 28 Nov). 3.21h ≥ 3.0h,
so the 8-epoch plan stands (no cut).

| Item | Math | Hours |
|---|---|---|
| Steps/epoch | 58,000 train // 32 | 1,812 |
| New steps | 1,812 × 8 epochs | 14,496 |
| Train | 14,496 × 0.63 s | **2.54h** |
| Setup | unzip/stage + asserts | ~0.2h |
| **Total** | | **2.74h** |
| Quota | | 3.21h |
| **Margin** | | **0.47h** |

FITS (cap with 0.3h margin: 2.91h; 2.74h ≤ 2.91h). The builder
recomputes this from --train-images / --quota-hours and REFUSES to
build if it does not fit; the setup cell recomputes the time
estimate from the REAL train count at launch. Eval is 0 GPU (CPU
kernels), so the training budget is unaffected by the eval-location
change.

## LR math

Fresh cosine from reset_lr 3e-4 over the NEW steps only (14,496):
3e-4 → ~0. Warmup 1,000 steps = 6.9% of new steps (normal).
The setup cell asserts reset_lr ∈ [1e-4, 1e-3] and warmup < 10%
of new steps, and prints the plan. The resumed alternative
(~7e-05 start) was rejected as too small for a new target.

## Guards (verified in the built notebook)

The setup cell greps the copied train.py and FAILS FAST if any is
missing (verified live in the fake-mount test — all asserts
passed):
- **Loss guard:** non-finite loss skipped, abort after 10
  (`nan_steps >= 10` → RuntimeError). Present in train.py.
- **Checkpoint schedule:** every 2 epochs (`save_every=2`) +
  best.pt on val improvement + final.pt. Present in train.py.
- **--reset-best-map + --reset-scheduler:** asserted present in
  train.py source (both the flags and the BEST-MAP RESET logic).
- **Eval schedule:** every 5 epochs + at the end (drives best.pt);
  eval epochs for this run: [44, 47].

## Builder + kernel

- Builder: `kaggle/build_train_kernel_v4.py` (adapted from the v3
  builder, stage-2 merge pattern; labels come pre-merged from the
  labels dataset).
- Generated: `kaggle/train-v4/train.ipynb` + `kernel-metadata.json`
  (compile-checked: all 4 code cells compile).
- Kernel id: `zainislamicstudio/faceblur-v4-train`; title
  "FaceBlur v4 person-upper-part train" (kernel slug is derived
  from the title: expect `faceblur-v4-person-upper-part-train`).
- Mounts (5): `faceblur-oid-face-train` (images),
  `faceblur-v3-data-additions` (images),
  `faceblur-v4-person-upper-labels` (train.json + val.json),
  `faceblur-v2-ckpt` (best.pt), `faceblur-code` (v4).
- Setup cell: stages OID flat + additions under `additions/`;
  loads v4 annotations; COUNT ASSERTS (train 50k–60k, val
  1500–2500); file_name normalization (bare additions names
  rewritten to `additions/`, as-is otherwise); FULL resolution
  check over both file lists (0 missing); duplicate file_name
  assert; train/val overlap (leakage) assert; spot-checks
  ≥200/split (first 200 + 100 random); resume wiring asserts
  (epoch 39, best_map ≈ 0.35503, scheduler step 50000); LR/time
  plan + eval-epoch print.
- Train cell: `--epochs 48 --img-size 384 --batch-size 32 --lr 1e-3
  --train-subset 0 --val-subset 500 --center-radius 1.5
  --ctr-weight 1.5 --reset-scheduler --reset-lr 3e-4
  --reset-best-map`, via subprocess with check=True (a `!` shell
  line's nonzero exit would NOT fail the notebook).

## Test evidence

- **Setup cell, fake mounts** (`scratch/test_v4_setup_cell.py`,
  `SETUP CELL TEST PASSED`): OID images/ dir (40k symlinked) +
  additions single images.zip (20k unzipped) + labels train.json
  58k / val.json 2k with MIXED file_name styles (half the additions
  names bare, half `additions/`-prefixed). Results: guards
  verified; 9,500 train + 500 val file_names rewritten to
  `additions/`; 0 missing (full check); train/val disjoint, 0
  overlap; spot-checks 0/300 train + 0/300 val missing; resume
  wiring OK; LR plan 3e-4 → 0 over 14,496 steps; evals [44, 47];
  time estimate 2.54h. Output files verified (58k/2k images+boxes,
  19k+1k additions names prefixed, checkpoint_ep39.pt present).
- **--reset-best-map dummy test:** see above (ALL CHECKS PASSED).
- **Notebook compile-check:** all code cells compile (IPython `!`
  lines stripped for the check).

## Code dataset v4 (PRIVATE, verified byte-exact)

`zainislamicstudio/faceblur-code` — new version uploaded 22 Nov
~17:07 UTC, status **ready**. Files (Kaggle vs local, byte-exact):

| File | Bytes | Change |
|---|---|---|
| train.py | 46,899 | v4: + --reset-best-map (was 44,981) |
| eval_coverage.py | 11,722 | NEW (v4 coverage eval) |
| model.py | 10,223 | unchanged |
| tracker.py | 22,304 | unchanged |
| eval_vlog.py | 13,718 | unchanged |
| test_tracker.py | 9,678 | unchanged |

Visibility PRIVATE (unchanged from v3 — version uploads do not
change visibility).

## Coverage eval script (code/eval_coverage.py)

CPU ONLY — no `.cuda()`, no GPU-only ops; device is always cpu.
Built to run in a Kaggle CPU kernel with the WIDER val dataset
mounted (per Zain 22 Nov 21:32: eval on Kaggle, no Colab tonight).
Self-contained except for model.py (does NOT import train.py).

**Definitions (per GT face, WIDER val COCO):**
- **COVERED (headline):** ≥50% of the GT face-box AREA lies inside
  ANY predicted box, OR the GT face CENTRE lies inside ANY
  predicted box. Headline = fraction of GT faces COVERED.
- **IoU>0.1 coverage:** fraction of GT faces with IoU > 0.1
  against any predicted box.
- Also reported: mean per-face max area-fraction covered, images
  with no predictions, mean predictions/image.
- CLI: `--checkpoint --coco --images-dir --threshold` (default
  0.05) `--nms-thresh --max-detections --img-size --limit --output`,
  plus `--cls-only` (score by sigmoid(cls) alone — the fair
  decoder for a checkpoint whose centerness head is frozen; use
  the SAME decoder for v2 baseline and v4 so the numbers compare).

**v2 best.pt BASELINE** (100 WIDER val images, 3,116 GT faces,
threshold 0.05 — a BASELINE reference, NOT a v4 result):

| Decoder | Coverage (headline) | IoU>0.1 | Mean max area frac | Preds/img |
|---|---|---|---|---|
| cls × ctr (train.py default) | **0.8732** (2,721/3,116) | 0.5295 (1,650) | 0.8495 | 32.62 |
| cls-only | **0.9191** (2,864/3,116) | 0.5992 (1,867) | 0.8913 | 76.67 |

Reports: `eval/v2-coverage-baseline-clsctr.json` and
`eval/v2-coverage-baseline-clsonly.json`. 0 images with no
predictions, 0 missing images in both runs. As expected from the
frozen centerness head, cls-only covers more faces (+4.6 pts) at
the cost of more predictions per image (76.67 vs 32.62) — the
eval phase should pick ONE decoder and use it for both the v2
baseline and v4.

**Timing for the eval kernel:** the cls-only run took 303s for
100 images (~3.0 s/image, uncontended VM CPU) — full 3,226-image
WIDER val ≈ 2.7h at that rate, comfortable for a CPU kernel.
(The cls×ctr run took 1,144s only because the dummy-verify test
and bg-removal jobs were sharing the CPU at the time — not a
representative rate.)

## Datasets ready (all PRIVATE, verified)

| Dataset | Contents (verified) |
|---|---|
| zainislamicstudio/faceblur-code | v4 (new, see above) |
| zainislamicstudio/faceblur-v2-ckpt | v1 — best.pt 43,050,481 B, ep39, best_map 0.35503, scheduler step 50,000 (re-verified locally from kaggle/ckpt-dataset-v2/best.pt) |
| zainislamicstudio/faceblur-oid-face-train | v1 — 40,000 imgs, 125,506 boxes (pre-existing) |
| zainislamicstudio/faceblur-v3-data-additions | v1 — 20,000 imgs, 63,889 boxes (pre-existing) |

## BLOCKER — labels dataset NOT live yet

`zainislamicstudio/faceblur-v4-person-upper-labels` did **NOT
exist** at final check (22 Nov 22:13 PKT; `kaggle datasets list
--search faceblur-v4` → "No datasets found"; files probe → 403).
Checked twice (21:33 and 22:13 PKT). The labels agent is
building it now. **Do NOT push the kernel until it is live +
PRIVATE** — the setup cell will fail fast on the missing mount,
but the push itself should wait. Re-verify with:
`kaggle datasets files zainislamicstudio/faceblur-v4-person-upper-labels`
(expect train.json ~58k + val.json 2k) and confirm eye-checks
passed (labels agent's job, per the coordinator's launch gate).

## Launch command (coordinator — after the labels gate passes)

```bash
cd ~/workspace/faceblur-model/kaggle
# re-check quota first: kaggle quota  (need >= ~2.9h for 8 epochs;
#  if < 3.0h, rebuild with --quota-hours <value> for the 7-epoch cut)
python3 build_train_kernel_v4.py --quota-hours <FRESH-QUOTA>
kaggle kernels push -p kaggle/train-v4
```

- Expected kernel slug (derived from title):
  `faceblur-v4-person-upper-part-train`
- Resume: v2 best.pt ep39 → 8 new epochs (40–47).
- LR (reset): fresh cosine **3e-4 → ~0** over 14,496 steps.
- Pre-launch checks: quota ≥ ~2.9h; labels dataset LIVE + PRIVATE
  + eye-checks passed; code dataset v4 live (verified above).
- After COMPLETE: download best.pt + final.pt + history.json;
  record best epoch + best val mAP (upper-part scale — NOT
  comparable to v2's 0.35503 face mAP); eval on Kaggle CPU with
  eval_coverage.py (headline = coverage, NOT WIDER mAP) + the
  deciding vlog eval.

## Files delivered

- `kaggle/build_train_kernel_v4.py` (builder)
- `kaggle/train-v4/train.ipynb` + `kernel-metadata.json` (built,
  compile-checked, NOT pushed)
- `code/train.py` (v4: --reset-best-map) + `code/eval_coverage.py`
- `kaggle/code-dataset/` (v4 contents, uploaded + verified)
- `scratch/test_reset_best_map.py` (dummy-verify, PASSED)
- `scratch/test_v4_setup_cell.py` (fake-mount setup test, PASSED)
- `eval/v2-coverage-baseline-clsctr.json` (baseline)
- This report: `kaggle/v4-trainprep-REPORT.md`
