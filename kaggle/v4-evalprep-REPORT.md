# FaceBlur v4 — eval-prep report (eval-prep agent, 23 Nov 2026)

Prepared ~03:22–04:00 PKT, 23 Nov 2026. **NO Kaggle API calls were
made in this task** (429 hard-stop in force since ~03:15 PKT; all
files downloaded fine before it). Everything below is staged
locally and ready to launch after the cooldown. CPU-only local
work; STATUS.md NOT edited (coordinator consolidates).

## 0. What is ready (one line each)

- `kaggle/ckpt-dataset-v4/` — best.pt (43,050,545 B, md5-verified)
  + metadata, ready for `kaggle datasets create`.
- `kaggle/code-dataset-v5/` — 10 files + metadata, ready for
  `kaggle datasets version` (REQUIRED before the kernels — see §2).
- `kaggle/build_export_eval_kernel_v4.py` — builds TWO CPU kernels:
  `kaggle/export-eval-v4/` (export + coverage) and
  `kaggle/vlog-eval-v4/` (vlog eval). Both notebooks compile-checked
  + nbformat-validated.
- Local ONNX export DONE on CPU: `exports-v4/faceblur-v4.onnx`
  (14,254,899 B, TRUE opset 13, checker OK).
- Coverage SMOKE (50 WIDER imgs, NOT the eval result): cls-only
  coverage 0.9834 @0.15 / 0.9495 @0.25.
- TFLite conversion is KERNEL-ONLY (litert not practically
  installable on this VM — see §5).

## 1. Checkpoint dataset dir (DONE, verified)

`kaggle/ckpt-dataset-v4/`:
- `best.pt` — 43,050,545 B, md5 `c10d9933770f280642eed386a1eea7d2`,
  byte-identical to `kaggle/train-v4/output/checkpoints/best.pt`
  (v4 ep47, best val mAP@0.5 0.5306 on the upper-part task).
- `dataset-metadata.json` — id `zainislamicstudio/faceblur-v4-ckpt`
  (PRIVATE by default, same format as the v2 ckpt dataset),
  title "FaceBlur v4 best checkpoint (person-upper-part, ep47)".
- NOT uploaded (no Kaggle calls in this task).

## 2. Code changes — why a code-dataset v5 bump is REQUIRED

The code dataset v4 on Kaggle has 6 files (train/model/tracker/
test_tracker/eval_vlog/eval_coverage). The v4 eval needs MORE,
and two scripts needed real changes. `kaggle/code-dataset-v5/`
(md5-verified identical to `code/`) holds all 10 files:

| File | Bytes | Change vs v4 |
|---|---|---|
| train.py | 46,899 | unchanged |
| model.py | 10,223 | unchanged |
| tracker.py | 22,304 | unchanged |
| test_tracker.py | 9,678 | unchanged |
| eval_vlog.py | 18,397 | + `--cls-only`, `--max-box-frac`, per-clip verdict (§3) |
| eval_coverage.py | 13,600 | + multi-threshold `--threshold 0.15,0.25` (§4) |
| eval_coverage_tflite.py | 15,094 | NEW — TFLite coverage eval (§4) |
| export.py | 11,477 | NEW to the code dataset (was only in the v1 export bundle) |
| tflite_litert.py | 9,429 | NEW to the code dataset (LiteRT path) |
| verify_tflite.py | 2,593 | NEW to the code dataset |

Both kernel setup cells FAIL FAST (grep asserts) if the v5 files
or markers are missing, so a forgotten v5 push fails in setup,
not halfway through eval. Push order after cooldown: ckpt dataset
→ code v5 → verify both → push kernels (§7).

## 3. eval_vlog.py + v4: what was verified, what changed

**Format check (read the code):** eval_vlog.py handles the v4
output generically — NO structural change needed for the
single-class upper-part format. It loads FaceBlurNet, decodes
with train.decode_detections (num_classes=1, same 9 raw head
outputs as v2), passes boxes to the tracker. v4 best.pt loads
with `with_embed=False`, same as v2.

**Three changes were needed (all made + tested, §6):**

1. **`--cls-only` (REQUIRED).** eval_vlog.py used
   train.decode_detections, which ALWAYS scores cls×ctr and has
   no cls-only option. The v2-adopted rule is cls-only (the
   centerness head is frozen — v4 ctr loss 0.655→0.635 over 8
   epochs). Added a `decode_detections_cls` function inlined in
   eval_vlog.py (exact mirror of train.decode_detections, score =
   sigmoid(cls) alone; same function as modal/cls_decode.py, kept
   self-contained so no extra file is needed in the code dataset).
   train.py is NOT modified. Local test: cls-only detects
   63/61/100 vs prod 20/22/30 on 3 WIDER images @0.15 — the
   centerness multiplication was suppressing ~2/3 of detections.
2. **`--max-box-frac` (REQUIRED for v4, default 0.6 preserved).**
   The tracker's giant-box filter drops detections wider/taller
   than 0.6 of the frame. Upper-part boxes are BIGGER than face
   boxes by design, so a close person legitimately exceeds 0.6 —
   and dropping one is a PRIVACY failure (face unblurred).
   Measured with FaceTracker directly: a close-person box (70%
   wide / 55% tall) is DROPPED at 0.6, KEPT at 0.9; a tall close
   person (75% tall) DROPPED at 0.6, KEPT at 0.9; a truly giant
   FP (95% of frame) is STILL dropped at 0.9. The v4 kernel runs
   `--max-box-frac 0.9` and reports `dropped_oversize` per clip.
3. **Per-clip verdict `any_face_visible_unblurred`** (flicker_frames
   > 0) + totals `any_face_visible_unblurred` /
   `clips_with_visible_face` + `decoder` / `max_box_frac` recorded
   in vlog_eval.json — the DECIDING test, now machine-readable.
   The kernel summary cell prints the verdict table + a
   rule-based threshold recommendation.

**London t19s demo frames — NO change needed.** demo_times are
[5, 20, 35]s; on the 59.94 fps London clip int(t) truncates, so
the saved files are `london_oxford_t4s/t19s/t34s_*` — t19s IS
covered (same as the v2 Colab run, which produced
`london_oxford_t19s_after.jpg`). The v4 kernel additionally uses
London as the 10s demo clip (`--demo-clip london_oxford` — it is
the deciding clip; v1/v2 used Tokyo).

## 4. Coverage eval: torch + TFLite, multi-threshold

- **eval_coverage.py (torch)** gained multi-threshold
  `--threshold "0.15,0.25"`: inference runs ONCE per image at the
  lowest threshold; each higher threshold filters the post-NMS
  boxes by score. Exactly equivalent to separate decodes (greedy
  NMS is score-ordered — a lower box can never suppress a higher
  one). PROVEN locally: multi-run @0.15 gives coverage
  0.9834174477289113, n_covered 1364, IoU 0.26748, 60.8 preds/img
  — IDENTICAL to the separate single-threshold run (§6). JSON
  keeps top-level metrics for the first threshold (backward
  compatible) + full per-threshold metrics under "thresholds".
- **eval_coverage_tflite.py (NEW)** — same coverage definitions,
  inference through the INT8 .tflite: empirical output matching
  (from eval_tflite_map.py), numpy decode mirror of
  eval_coverage.predict_boxes (no torch forward per image),
  same multi-threshold + `--cls-only`. Tested locally WITHOUT TF
  by feeding torch outputs through the numpy decode: coverage
  identical 251/262 = 0.9580 on both paths, max box-coord diff
  0.00e+00 (10 images). The TF interpreter path itself is
  kernel-only (no TF on the VM).
- **Full-WIDER TORCH coverage is deliberately NOT run** (task
  decision, recorded): measured 3.0 s/img uncontended
  (train-prep) and 6.8–8.3 s/img contended tonight = 2.7–7.4h
  for 3,226 images. The kernel runs torch on a 500-image subset
  and TFLite on the FULL set + the same 500 (honest quant cost
  on identical images).

## 5. TFLite / litert on the VM: KERNEL-ONLY (evidence)

- `pip install --dry-run litert-torch litert-quantizer` RESOLVES,
  but would install torch 2.14.1 (downgrading the shared venv's
  torch 2.15.0+cpu) plus GBs of CUDA deps (nvidia-cublas, cudnn,
  nccl, triton, jax, transformers…) into the SHARED bg-removal
  venv — disruptive and multi-GB. NOT installed.
- TensorFlow is NOT installed on the VM (and is ~500 MB + needs
  ~1–2 GB RAM; the VM is RAM-tight) — tflite_litert.py needs TF
  for verification + quantization. Even a convert-only smoke
  test would need the litert install above.
- VERDICT: TFLite conversion stays kernel-only, as in v1/v2
  (both did LiteRT on Kaggle/Colab successfully). No local
  .tflite exists; the kernel produces it.

## 6. Local test evidence (CPU, no Kaggle)

All runs used `~/workspace/bg-removal-venv` (torch 2.15.0+cpu,
onnx 1.23.2, onnxruntime 1.32.0, cv2 5.1.0). NOTE: the VM was
HEAVILY contended during these tests (bg-removal jobs at 87% +
47% CPU, load average 12.9) — local seconds/img are contended
rates, NOT planning rates. The planning rate stays the
uncontended 3.0 s/img measured by train-prep.

| Test | Result |
|---|---|
| ONNX export, v4 best.pt (export.py, CPU) | PASS — `exports-v4/faceblur-v4.onnx`, 14,254,899 B, TRUE opset 13 (verified from the file: opset_import [('', 13)]), 9 outputs, 382 nodes, dynamic batch, onnx.checker OK, max \|torch−onnx\| 6.87e-05, 49 s wall |
| Coverage smoke, 50 WIDER imgs, cls-only @0.15 (OLD single-threshold code path) | coverage **0.9834** (1,364/1,387), IoU>0.1 0.2675, mean area frac 0.9818, 60.8 preds/img, 0 missing, 412.6 s (8.3 s/img, contended) — `eval/v4-coverage-smoke-50-cls015.json` |
| Coverage smoke, same 50 imgs, multi "0.15,0.25" (NEW code) | @0.15 IDENTICAL to the run above (equivalence proven); @0.25 coverage **0.9495** (1,317/1,387), IoU>0.1 0.1925, mean frac 0.9459, 24.98 preds/img, 338.8 s (6.8 s/img, contended) — `eval/v4-coverage-smoke-50-multi.json` |
| TFLite-coverage numpy decode (torch outputs → numpy path, 10 imgs) | PASS — coverage identical 251/262 = 0.9580, max box diff 0.00e+00 — `scratch/test_tflite_coverage_decode.py` |
| eval_vlog v4 test (synthetic 6s clip + 3 WIDER imgs) | PASS (exit 0) — cls-only 63/61/100 vs prod 20/22/30 detections; 30 detect frames, 121 detections, 7 tracks, 0 ID switches; demo frames + 10s demo clip written; verdict fields present — `scratch/test_v4_eval_vlog.py` (+ `scratch/v4_vlog_smoke/`) |
| Tracker max-box-frac (unit) | PASS — close-person box dropped at 0.6, kept at 0.9; giant FP still dropped at 0.9 (§3) |
| Notebook compile-check + nbformat | PASS — both notebooks: all code cells compile (IPython `!` lines stripped), nbformat VALID. The check caught 2 real bugs (multi-line assert / string continuation without parens) — both fixed + re-verified |
| Code compile-check | PASS — all 10 code files `py_compile` clean |

SMOKE numbers are 50-image subsets, NOT eval results. Do not
quote 0.9834/0.9495 as v4 coverage — the full-WIDER numbers come
from kernel A. (For reference, the v2 face-model baseline on 100
imgs @0.05 was cls-only 0.9191 — a different task/threshold, not
directly comparable.)

## 7. Kernels + timing plan + launch commands

**SPLIT DECISION: two kernels.** One kernel fits the 9h limit on
planning rates (~4.3h serial) but the TFLite CPU rate and vlog
rate are estimates with a slow end that could push a single
kernel toward the limit. Split, each kernel is ~2–3.5h even at
the slow end, they run in PARALLEL, and a failure in one does
not lose the other's outputs. Kernel B needs no TF/litert.

### Kernel A — export + coverage (`kaggle/export-eval-v4/`)
- Mounts: faceblur-v4-ckpt + faceblur-code + faceblur-widerface-val
- ID `zainislamicstudio/faceblur-v4-export-eval`, title
  "FaceBlur v4 export eval", CPU (enable_gpu false), internet on.
- Cells: setup → ONNX (opset 13 assert) → LiteRT INT8 (NO
  onnx2tf fallback) → verify (subprocess) → TFLite coverage 500
  → torch coverage 500 → TFLite coverage FULL 3,226 → summary.
  (The 500-pair runs first so the quant-cost comparison exists
  even if the full run fails.)
- Timing: setup ~8 min (E) + ONNX ~2 min (M) + LiteRT 15–30 min
  (E) + verify ~2 min (E) + TFLite-500 10–20 min (E, ~1–2 s/img)
  + torch-500 ~25 min (M, 3.0 s/img) + TFLite-full 55–110 min
  (E, ~1–2 s/img) = **~2.0–3.5h**.

### Kernel B — vlog eval (`kaggle/vlog-eval-v4/`)
- Mounts: faceblur-v4-ckpt + faceblur-code + faceblur-vlog-test
- ID `zainislamicstudio/faceblur-v4-vlog-eval`, title
  "FaceBlur v4 vlog eval", CPU, internet on.
- Cells: setup (torch only) → vlog @0.15 → vlog @0.25 → summary
  (verdict table + threshold recommendation). Both runs: 5fps
  detect, 0.6s grace, cls-only, max-box-frac 0.9, London demo
  clip 10s, demo frames incl. London t19s.
- Timing: setup ~3 min (E) + 2 × (900 detect-frames @ 3.0 s/img
  + demo clip ~10 min) 45–60 min each (M rate) = **~1.6–2.1h**.

Parallel wall **~2.0–3.5h**; both far under the 9h CPU limit.
0 GPU used by either kernel (GPU quota ~0.3h by estimate is
untouched; quota check still deferred to the coordinator).

### Launch commands (AFTER the 429 cooldown, in this order)

```bash
cd ~/workspace/faceblur-model
# 0) Confirm the cooldown is over (coordinator's call — one cheap
#    probe, e.g. `kaggle datasets list --search faceblur-v4-ckpt`,
#    and STOP on any 429).
# 1) Checkpoint dataset (NEW — does not exist yet):
kaggle datasets create -p kaggle/ckpt-dataset-v4
kaggle datasets files zainislamicstudio/faceblur-v4-ckpt
#    expect: best.pt 43,050,545 B. Confirm PRIVATE.
# 2) Code dataset v5 (NEW VERSION of the existing dataset):
kaggle datasets version -p kaggle/code-dataset-v5 -m "v5: export+eval (export.py, tflite_litert.py, verify_tflite.py, eval_coverage_tflite.py; eval_vlog --cls-only/--max-box-frac/verdict; eval_coverage multi-threshold)"
kaggle datasets files zainislamicstudio/faceblur-code
#    expect 10 files incl. eval_coverage_tflite.py (15,094 B) +
#    eval_vlog.py (18,397 B). Confirm PRIVATE (versions keep it).
# 3) Rebuild notebooks (no-op if nothing changed) + push BOTH:
python3 kaggle/build_export_eval_kernel_v4.py
kaggle kernels push -p kaggle/export-eval-v4
kaggle kernels push -p kaggle/vlog-eval-v4
#    Expected slugs (derived from titles): faceblur-v4-export-eval,
#    faceblur-v4-vlog-eval. Both CPU — expect NO queue wait like
#    the v4 training run, but CPU kernels can queue; monitor.
# 4) On COMPLETE, download (selective, to avoid the 429-prone
#    full-output listing): kernel A — exports/faceblur-v4.onnx,
#    exports/faceblur-v4-int8.tflite, exports/tflite_info.json,
#    results/*.json; kernel B — vlog_eval_015/vlog_eval.json,
#    vlog_eval_025/vlog_eval.json, vlog_summary.json,
#    demo-frames (esp. london_oxford_t19s), demo clips.
```

## 8. Risks / open items for the coordinator

1. **TFLite CPU inference rate is an ESTIMATE (~1–2 s/img).**
   If the full-WIDER TFLite run is much slower, kernel A still
   finishes inside 9h (even 5 s/img = 4.5h for the full run).
   The 500-pair runs first, so the comparison survives a late
   failure.
2. **LiteRT on a Kaggle CPU kernel is unproven in THIS project**
   (v1/v2 ran it on GPU kernels / Colab T4). The Kaggle CPU image
   is the same base image (TF preinstalled) and the pip install
   is the same; if `pip install litert-torch` fails on CPU, the
   setup cell fails fast and the fallback is a GPU eval kernel —
   but GPU quota is ~0.3h (estimate), likely NOT enough for the
   full export+eval, so this would need Zain's call (Colab in
   daytime, or wait for the 28 Nov refresh).
3. **Vlog detect rate on Kaggle CPU** uses the 3.0 s/img
   uncontended VM rate. Kaggle CPU kernels are 4-core like the
   VM; if slower, kernel B still fits (even 7 s/img = ~3.5h).
4. **Code v5 must be pushed before the kernels** — the setup
   cells assert it, but a missed push costs a kernel run.
5. **London demo-clip slug** `london_oxford.mp4` is asserted in
   kernel B setup (verified from the v2 export filenames).
6. **Threshold recommendation** comes from kernel B's summary
   (rule-based) + the coordinator's read of the demo frames —
   the flicker verdict, not coverage, decides shippability.

## 9. Files delivered

- `kaggle/ckpt-dataset-v4/best.pt` + `dataset-metadata.json`
- `kaggle/code-dataset-v5/` (10 code files + metadata)
- `kaggle/build_export_eval_kernel_v4.py` (builder)
- `kaggle/export-eval-v4/export-eval-v4.ipynb` +
  `kernel-metadata.json`
- `kaggle/vlog-eval-v4/vlog-eval-v4.ipynb` + `kernel-metadata.json`
- `code/eval_vlog.py` (v4 options), `code/eval_coverage.py`
  (multi-threshold), `code/eval_coverage_tflite.py` (NEW)
- `exports-v4/faceblur-v4.onnx` (local CPU export)
- `eval/v4-coverage-smoke-50-cls015.json`,
  `eval/v4-coverage-smoke-50-multi.json` (SMOKE only)
- `scratch/test_v4_eval_vlog.py`, `scratch/test_tflite_coverage_decode.py`,
  `scratch/v4_vlog_smoke/` (test artifacts)
- This report: `kaggle/v4-evalprep-REPORT.md`
