#!/usr/bin/env python3
"""Build the FaceBlur v4 export+eval Kaggle notebooks (CPU kernels).

TWO kernels (split deliberately — see Timing plan):
  A) kaggle/export-eval-v4/  — ONNX export + LiteRT INT8 TFLite +
     verify + coverage eval (TFLite full WIDER val + torch 500-img
     subset, cls-only, thresholds 0.15 + 0.25).
  B) kaggle/vlog-eval-v4/    — vlog eval on all 4 clips at thresholds
     0.15 and 0.25 (cls-only, 5fps detect, 0.6s grace, max-box-frac
     0.9), demo frames incl. London t19s + 10s London demo clip.

Why two kernels: a single kernel would fit the 9h Kaggle CPU limit
on the planning rates (~4.3h serial), but the TFLite CPU inference
rate and the vlog detect rate are ESTIMATES with a slow end that
could push one kernel toward the limit (worst case ~9h combined).
Split, each kernel is ~2-3.5h even at the slow end, they run in
PARALLEL (wall ~2.5h instead of ~4.3h), and a failure in one does
not lose the other's outputs. Kernel B needs no TF/litert installs.

Mounts (all PRIVATE):
  A: faceblur-v4-ckpt + faceblur-code (v5 — see below) +
     faceblur-widerface-val
  B: faceblur-v4-ckpt + faceblur-code (v5) + faceblur-vlog-test

CODE DATASET v5 REQUIRED: the code dataset v4 on Kaggle lacks
export.py, tflite_litert.py, verify_tflite.py and
eval_coverage_tflite.py, and its eval_vlog.py has no --cls-only.
Push code v5 (kaggle/code-dataset-v5/) BEFORE pushing these
kernels. Both setup cells FAIL FAST (grep asserts) if the v5
files/markers are missing, so a forgotten v5 push fails in
setup, not halfway through eval.

Scoring: cls-only everywhere (v2-adopted rule; the centerness
head is frozen — v4 ctr loss 0.655 -> 0.635 over 8 epochs).
Thresholds {0.15, 0.25}: over-blur is GOOD in v4, so the lower
threshold is the safer default; both are reported and the vlog
kernel recommends one from the flicker verdicts.

TFLite path is LiteRT ONLY (tflite_litert.py). onnx2tf is PROVEN
broken on this graph (6 kernel versions, v1) — there is NO
onnx2tf fallback in these kernels; a LiteRT failure fails loudly.

Timing plan (measured rates marked M, estimates E):
  Kernel A:
    setup (pip litert + mounts + asserts)      ~8 min   (E)
    ONNX export + checker (opset 13)           ~2 min   (M, local CPU 49s)
    LiteRT convert + INT8 quant (200 calib)  15-30 min  (E; v1 GPU ~10-15 min)
    verify_tflite (subprocess)                 ~2 min   (E)
    TFLite coverage, 500 imgs (sanity pair)  10-20 min  (E, ~1-2 s/img)
    torch coverage, 500 imgs (subset)          ~25 min  (M, 3.0 s/img uncontended)
    TFLite coverage, FULL 3,226 imgs         55-110 min (E, ~1-2 s/img)
    TOTAL A                                  ~2.0-3.5h
  Kernel B:
    setup (torch only, no TF/litert)           ~3 min   (E)
    vlog eval @0.15 (900 detect-frames)      45-60 min  (M rate 3.0 s/img + demo clip)
    vlog eval @0.25 (900 detect-frames)      45-60 min  (M rate)
    TOTAL B                                  ~1.6-2.1h
  Parallel wall ~2.0-3.5h. Both far under the 9h CPU limit.
  Full-WIDER TORCH coverage is deliberately NOT run (measured
  3.0 s/img uncontended, 8.3 s/img contended tonight = 2.7-7.4h
  for 3,226 imgs) — the 500-img torch subset is the comparison
  point against the same-500 TFLite run (honest quant cost).

Output: kaggle/export-eval-v4/{export-eval-v4.ipynb,
kernel-metadata.json} and kaggle/vlog-eval-v4/{vlog-eval-v4.ipynb,
kernel-metadata.json}, ready for `kaggle kernels push` after the
429 cooldown (see kaggle/v4-evalprep-REPORT.md for launch order).
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_A = os.path.join(HERE, "export-eval-v4")
OUT_B = os.path.join(HERE, "vlog-eval-v4")
os.makedirs(OUT_A, exist_ok=True)
os.makedirs(OUT_B, exist_ok=True)

CKPT_DS = "zainislamicstudio/faceblur-v4-ckpt"
CODE_DS = "zainislamicstudio/faceblur-code"
VAL_DS = "zainislamicstudio/faceblur-widerface-val"
VLOG_DS = "zainislamicstudio/faceblur-vlog-test"
BEST_PT_BYTES = 43050545  # v4 best.pt, ep47 (md5-verified locally)

ckpt_short = CKPT_DS.split("/")[-1]
code_short = CODE_DS.split("/")[-1]
val_short = VAL_DS.split("/")[-1]
vlog_short = VLOG_DS.split("/")[-1]


def md_cell(lines):
    return {"cell_type": "markdown", "metadata": {}, "source": lines}


def code_cell(lines):
    return {"cell_type": "code", "execution_count": None,
            "metadata": {}, "outputs": [], "source": lines}


def notebook(cells):
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3",
                           "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.0"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }


def metadata(code_file, datasets, kernel_id, title):
    return {
        "code_file": code_file,
        "dataset_sources": datasets,
        "enable_gpu": False,
        "enable_internet": True,
        "enable_tpu": False,
        "id": kernel_id,
        "is_private": True,
        "kernel_type": "notebook",
        "language": "python",
        "title": title,
    }


# ---------------------------------------------------------------------
# KERNEL A — export + coverage
# ---------------------------------------------------------------------

A_MD = [
    "# FaceBlur v4 export + coverage eval (Kaggle CPU)\n",
    "Export the v4 person-upper-part checkpoint (best val mAP@0.5 "
    "0.5306 @ ep47 on the NEW upper-part task, held-out 2k val) to "
    "ONNX (opset 13, legacy exporter) + TFLite INT8 via LiteRT, "
    "verify the .tflite loads+runs, then measure COVERAGE (headline "
    "metric — fraction of WIDER val faces covered by a predicted "
    "upper-part box; over-blur is success, NOT failure): TFLite on "
    "the FULL 3,226-image WIDER val + torch on a 500-image subset, "
    "cls-only, thresholds 0.15 + 0.25. Full-WIDER torch is NOT run "
    "(3.0 s/img CPU = 2.7h; subset only). All datasets PRIVATE.\n",
]

A_SETUP_SHELL = [
    "!python -c \"import torch; print('torch', torch.__version__, "
    "'cuda:', torch.cuda.is_available())\"\n",
    "!python -c \"import tensorflow as tf; print('TF', "
    "tf.__version__)\" 2>&1 | tail -1\n",
    "!python -c \"import cv2; print('cv2', cv2.__version__)\" 2>&1 | "
    "tail -1 || pip install -q opencv-python-headless\n",
    "# LiteRT ONLY — onnx2tf is PROVEN broken on this graph (v1: 6 "
    "kernel versions). No onnx2tf install, no fallback.\n",
    "!pip install -q litert-torch litert-quantizer 2>&1 | tail -3\n",
    "!python -c \"import litert_torch, litert_quantizer; "
    "print('litert OK')\"\n",
    "# onnxruntime: export.py check_onnx() imports it; present in the "
    "Kaggle GPU image but MISSING from the CPU image (v4 kernel A v1 "
    "failed on ModuleNotFoundError here — ONNX itself had exported "
    "fine). Install + verify before the export cell runs.\n",
    "!pip install -q onnxruntime 2>&1 | tail -3\n",
    "!python -c \"import onnxruntime; "
    "print('onnxruntime OK', onnxruntime.__version__)\"\n",
    "!df -h /kaggle/working | tail -1\n",
    "!echo '=== input tree ==='; find /kaggle/input -maxdepth 2 "
    "2>/dev/null | head -30\n",
]

A_SETUP_PY = [
    "import glob, json, os, shutil\n",
    "\n",
    "# 1) checkpoint mount -> working/checkpoints/best.pt\n",
    f"cands = [\"/kaggle/input/{ckpt_short}\",\n",
    f"         \"/kaggle/input/datasets/{CKPT_DS}\"]\n",
    "ckpt_root = next((c for c in cands if os.path.exists(\n",
    "    os.path.join(c, \"best.pt\"))), None)\n",
    f"assert ckpt_root, \"ckpt mount not found ({ckpt_short})\"\n",
    "os.makedirs(\"/kaggle/working/checkpoints\", exist_ok=True)\n",
    "shutil.copy(os.path.join(ckpt_root, \"best.pt\"),\n",
    "            \"/kaggle/working/checkpoints/best.pt\")\n",
    "size = os.path.getsize(\"/kaggle/working/checkpoints/best.pt\")\n",
    f"assert size == {BEST_PT_BYTES}, (\n",
    "    f\"best.pt size {size} != \"\n",
    f"    f\"{BEST_PT_BYTES} (wrong checkpoint?)\")\n",
    "print(f\"[setup] best.pt: {size} B (v4 ep47, verified)\")\n",
    "\n",
    "# 2) code mount (v5 REQUIRED) -> working/\n",
    f"cands = [\"/kaggle/input/{code_short}\",\n",
    f"         \"/kaggle/input/datasets/{CODE_DS}\"]\n",
    "code_root = next((c for c in cands if os.path.exists(\n",
    "    os.path.join(c, \"model.py\"))), None)\n",
    f"assert code_root, \"code mount not found ({code_short})\"\n",
    "for f in (\"model.py\", \"train.py\", \"export.py\", \"tracker.py\",\n",
    "          \"eval_coverage.py\", \"eval_coverage_tflite.py\",\n",
    "          \"tflite_litert.py\", \"verify_tflite.py\"):\n",
    "    src = os.path.join(code_root, f)\n",
    "    assert os.path.exists(src), (\n",
    "        f\"{f} MISSING from code mount — code dataset v5 was \"\n",
    "        \"not pushed before this kernel (see v4-evalprep-REPORT).\")\n",
    "    shutil.copy(src, f\"/kaggle/working/{f}\")\n",
    "    print(f\"copied {f}: {os.path.getsize(f'/kaggle/working/{f}')} B\")\n",
    "# v5 markers: multi-threshold coverage + TFLite coverage script.\n",
    "cov = open(\"/kaggle/working/eval_coverage.py\").read()\n",
    "assert \"thresholds_evaluated\" in cov, (\n",
    "    \"eval_coverage.py has no multi-threshold support — \"\n",
    "    \"code v5 not pushed\")\n",
    "print(\"[setup] code v5 markers OK\")\n",
    "\n",
    "# 3) WIDER val mount -> paths for the coverage scripts\n",
    f"cands = [\"/kaggle/input/{val_short}\",\n",
    f"         \"/kaggle/input/datasets/{VAL_DS}\"]\n",
    "val_root = next((c for c in cands if os.path.exists(\n",
    "    os.path.join(c, \"annotations.json\"))), None)\n",
    f"assert val_root, \"WIDER val mount not found ({val_short})\"\n",
    "val_img = os.path.join(val_root, \"images\")\n",
    "assert os.path.isdir(val_img), \"no images/ dir in val mount\"\n",
    "n_val = sum(1 for _, _, fs in os.walk(val_img) for f in fs\n",
    "            if f.lower().endswith((\".jpg\", \".jpeg\", \".png\")))\n",
    "print(f\"[setup] WIDER val images on disk: {n_val}\")\n",
    "with open(os.path.join(val_root, \"annotations.json\")) as f:\n",
    "    coco = json.load(f)\n",
    "print(f\"[setup] val COCO: {len(coco['images'])} images, \"\n",
    "      f\"{len(coco['annotations'])} faces\")\n",
    "missing = sum(1 for im in coco[\"images\"][:200]\n",
    "              if not os.path.exists(\n",
    "                  os.path.join(val_img, im[\"file_name\"])))\n",
    "print(f\"[setup] val: {missing}/200 sampled images missing\")\n",
    "assert missing == 0 and n_val >= 3000\n",
    "\n",
    "# 4) output dirs — the coverage scripts write JSONs into results/\n",
    "#    and do NOT create the dir themselves (v3 died on\n",
    "#    FileNotFoundError AFTER the 500-img eval had finished).\n",
    "os.makedirs(\"/kaggle/working/results\", exist_ok=True)\n",
    "os.makedirs(\"/kaggle/working/exports\", exist_ok=True)\n",
    "print(\"[setup] all mounts OK\")\n",
]

# (a) ONNX export (opset 13, LEGACY exporter — export.py forces
# dynamo=False; the dynamo exporter silently writes opset 18).
A_ONNX_CELL = [
    "import subprocess, sys\n",
    "subprocess.run([sys.executable, \"export.py\",\n",
    "    \"--ckpt\", \"/kaggle/working/checkpoints/best.pt\",\n",
    "    \"--out\", \"/kaggle/working/exports\",\n",
    "    \"--onnx-name\", \"faceblur-v4.onnx\",\n",
    "    \"--img-size\", \"384\"],\n",
    "    cwd=\"/kaggle/working\", check=True)\n",
    "# Independent opset check (do not trust the export log alone).\n",
    "import onnx\n",
    "m = onnx.load(\"/kaggle/working/exports/faceblur-v4.onnx\")\n",
    "opsets = [(o.domain, o.version) for o in m.opset_import]\n",
    "print(f\"[onnx] opset_import: {opsets}, outputs: \"\n",
    "      f\"{len(m.graph.output)}, nodes: {len(m.graph.node)}\")\n",
    "assert (\"\", 13) in opsets, f\"opset is NOT 13: {opsets}\"\n",
    "print(\"[onnx] opset 13 VERIFIED\")\n",
]

# (b) TFLite INT8 via LiteRT ONLY. No onnx2tf fallback (proven
# broken on this graph) — a LiteRT failure fails this cell loudly.
A_TFLITE_CELL = [
    "import os, subprocess, sys\n",
    "cands = [\"/kaggle/input/faceblur-widerface-val/images\",\n",
    "         \"/kaggle/input/datasets/zainislamicstudio/\"\n",
    "         \"faceblur-widerface-val/images\"]\n",
    "calib = next((c for c in cands if os.path.isdir(c)), None)\n",
    "assert calib, \"WIDER val images dir not found for calibration\"\n",
    "print(f\"[tflite] calibration dir: {calib}\")\n",
    "subprocess.run([sys.executable, \"tflite_litert.py\",\n",
    "    \"--ckpt\", \"/kaggle/working/checkpoints/best.pt\",\n",
    "    \"--out\", \"/kaggle/working/exports/faceblur-v4-int8.tflite\",\n",
    "    \"--calib-dir\", calib, \"--img-size\", \"384\",\n",
    "    \"--n-calib\", \"200\"],\n",
    "    cwd=\"/kaggle/working\", check=True)\n",
    "print(\"[tflite] LiteRT INT8 conversion OK (no onnx2tf used)\")\n",
]

# (c) Verify the .tflite loads+runs as a SUBPROCESS (importing TF
# in the notebook process itself fails — see verify_tflite.py).
A_VERIFY_CELL = [
    "import subprocess, sys\n",
    "subprocess.run([sys.executable, \"verify_tflite.py\",\n",
    "    \"--tflite\", \"/kaggle/working/exports/faceblur-v4-int8.tflite\",\n",
    "    \"--info-out\", \"/kaggle/working/exports/tflite_info.json\"],\n",
    "    cwd=\"/kaggle/working\", check=True)\n",
]

# (d) Coverage. Order matters: the 500-img pair (TFLite + torch, same
# images) runs FIRST so the honest quant-cost comparison exists even
# if the full run later fails; the full TFLite run is last.
A_COV_TFLITE_500 = [
    "import subprocess, sys\n",
    "subprocess.run([sys.executable, \"eval_coverage_tflite.py\",\n",
    "    \"--tflite\", \"/kaggle/working/exports/faceblur-v4-int8.tflite\",\n",
    "    \"--checkpoint\", \"/kaggle/working/checkpoints/best.pt\",\n",
    "    \"--coco\", os.path.join(val_root, \"annotations.json\"),\n",
    "    \"--images-dir\", os.path.join(val_root, \"images\"),\n",
    "    \"--threshold\", \"0.15,0.25\", \"--cls-only\", \"--limit\", \"500\",\n",
    "    \"--out\", \"/kaggle/working/results/coverage_tflite_500.json\"],\n",
    "    cwd=\"/kaggle/working\", check=True)\n",
]

A_COV_TORCH_500 = [
    "import subprocess, sys\n",
    "# Torch on 500 imgs ONLY — full-WIDER torch on CPU is 2.7-7.4h\n",
    "# (measured 3.0 s/img uncontended, 8.3 s/img contended).\n",
    "subprocess.run([sys.executable, \"eval_coverage.py\",\n",
    "    \"--checkpoint\", \"/kaggle/working/checkpoints/best.pt\",\n",
    "    \"--coco\", os.path.join(val_root, \"annotations.json\"),\n",
    "    \"--images-dir\", os.path.join(val_root, \"images\"),\n",
    "    \"--threshold\", \"0.15,0.25\", \"--cls-only\", \"--limit\", \"500\",\n",
    "    \"--out\", \"/kaggle/working/results/coverage_torch_500.json\"],\n",
    "    cwd=\"/kaggle/working\", check=True)\n",
]

A_COV_TFLITE_FULL = [
    "import subprocess, sys\n",
    "subprocess.run([sys.executable, \"eval_coverage_tflite.py\",\n",
    "    \"--tflite\", \"/kaggle/working/exports/faceblur-v4-int8.tflite\",\n",
    "    \"--checkpoint\", \"/kaggle/working/checkpoints/best.pt\",\n",
    "    \"--coco\", os.path.join(val_root, \"annotations.json\"),\n",
    "    \"--images-dir\", os.path.join(val_root, \"images\"),\n",
    "    \"--threshold\", \"0.15,0.25\", \"--cls-only\",\n",
    "    \"--out\", \"/kaggle/working/results/coverage_tflite_full.json\"],\n",
    "    cwd=\"/kaggle/working\", check=True)\n",
]

A_SUMMARY_CELL = [
    "import json\n",
    "def load(p):\n",
    "    with open(p) as f:\n",
    "        return json.load(f)\n",
    "t500 = load(\"/kaggle/working/results/coverage_tflite_500.json\")\n",
    "m500 = load(\"/kaggle/working/results/coverage_torch_500.json\")\n",
    "tfull = load(\"/kaggle/working/results/coverage_tflite_full.json\")\n",
    "info = load(\"/kaggle/working/exports/tflite_info.json\")\n",
    "print(\"=== exports ===\")\n",
    "print(f\"ONNX + TFLite INT8: {info['size_bytes']} B \"\n",
    "      f\"({info['size_bytes'] / 1e6:.2f} MB), verified: \"\n",
    "      f\"{info.get('verified_loads_and_runs')}\")\n",
    "print(\"=== coverage (HEADLINE: fraction of WIDER faces covered) ===\")\n",
    "for t in (\"0.15\", \"0.25\"):\n",
    "    print(f\"thr {t}: TFLite-full={tfull['thresholds'][t]['coverage']:.4f} \"\n",
    "          f\"({tfull['thresholds'][t]['n_covered']}/{tfull['n_faces']}) | \"\n",
    "          f\"TFLite-500={t500['thresholds'][t]['coverage']:.4f} | \"\n",
    "          f\"torch-500={m500['thresholds'][t]['coverage']:.4f} | \"\n",
    "          f\"quant cost (same 500) = \"\n",
    "          f\"{t500['thresholds'][t]['coverage'] - m500['thresholds'][t]['coverage']:+.4f}\")\n",
    "print(\"=== v2 baseline for reference (100 imgs, thr 0.05, \"\n",
    "      \"face model): cls-only coverage 0.9191 ===\")\n",
    "summary = {\"tflite_size_bytes\": info[\"size_bytes\"],\n",
    "           \"tflite_verified\": info.get(\"verified_loads_and_runs\"),\n",
    "           \"tflite_full\": tfull, \"tflite_500\": t500,\n",
    "           \"torch_500\": m500}\n",
    "with open(\"/kaggle/working/results/summary.json\", \"w\") as f:\n",
    "    json.dump(summary, f, indent=2)\n",
    "print(\"[summary] wrote /kaggle/working/results/summary.json\")\n",
]

nb_a = notebook([
    md_cell(A_MD),
    code_cell(A_SETUP_SHELL),
    code_cell(A_SETUP_PY),
    code_cell(A_ONNX_CELL),
    code_cell(A_TFLITE_CELL),
    code_cell(A_VERIFY_CELL),
    code_cell(A_COV_TFLITE_500),
    code_cell(A_COV_TORCH_500),
    code_cell(A_COV_TFLITE_FULL),
    code_cell(A_SUMMARY_CELL),
])
meta_a = metadata("export-eval-v4.ipynb",
                  [CKPT_DS, CODE_DS, VAL_DS],
                  "zainislamicstudio/faceblur-v4-export-eval",
                  "FaceBlur v4 export eval")
with open(os.path.join(OUT_A, "export-eval-v4.ipynb"), "w") as f:
    json.dump(nb_a, f)
with open(os.path.join(OUT_A, "kernel-metadata.json"), "w") as f:
    json.dump(meta_a, f)
print(f"wrote {OUT_A}/export-eval-v4.ipynb + kernel-metadata.json")

# ---------------------------------------------------------------------
# KERNEL B — vlog eval
# ---------------------------------------------------------------------

B_MD = [
    "# FaceBlur v4 vlog eval (Kaggle CPU)\n",
    "The DECIDING test: detector + tracker on all 4 vlog clips "
    "(45s each, 5fps detect, 0.6s grace), cls-only, thresholds "
    "0.15 and 0.25, max-box-frac 0.9 (upper-part boxes are bigger "
    "than face boxes — dropping a real close person would be a "
    "privacy failure; over-blur is good). Reports flicker rate + "
    "per-clip 'any face visible unblurred' verdict + demo "
    "before/after frames (incl. London t19s) + a 10s London demo "
    "clip per threshold. Torch only — no TF/litert installs.\n",
]

B_SETUP_SHELL = [
    "!python -c \"import torch; print('torch', torch.__version__, "
    "'cuda:', torch.cuda.is_available())\"\n",
    "!python -c \"import cv2; print('cv2', cv2.__version__)\" 2>&1 | "
    "tail -1 || pip install -q opencv-python-headless\n",
    "!df -h /kaggle/working | tail -1\n",
    "!echo '=== input tree ==='; find /kaggle/input -maxdepth 2 "
    "2>/dev/null | head -30\n",
]

B_SETUP_PY = [
    "import glob, json, os, shutil\n",
    "\n",
    "# 1) checkpoint mount -> working/checkpoints/best.pt\n",
    f"cands = [\"/kaggle/input/{ckpt_short}\",\n",
    f"         \"/kaggle/input/datasets/{CKPT_DS}\"]\n",
    "ckpt_root = next((c for c in cands if os.path.exists(\n",
    "    os.path.join(c, \"best.pt\"))), None)\n",
    f"assert ckpt_root, \"ckpt mount not found ({ckpt_short})\"\n",
    "os.makedirs(\"/kaggle/working/checkpoints\", exist_ok=True)\n",
    "shutil.copy(os.path.join(ckpt_root, \"best.pt\"),\n",
    "            \"/kaggle/working/checkpoints/best.pt\")\n",
    "size = os.path.getsize(\"/kaggle/working/checkpoints/best.pt\")\n",
    f"assert size == {BEST_PT_BYTES}, (\n",
    "    f\"best.pt size {size} != \"\n",
    f"    f\"{BEST_PT_BYTES} (wrong checkpoint?)\")\n",
    "print(f\"[setup] best.pt: {size} B (v4 ep47, verified)\")\n",
    "\n",
    "# 2) code mount (v5 REQUIRED) -> working/\n",
    f"cands = [\"/kaggle/input/{code_short}\",\n",
    f"         \"/kaggle/input/datasets/{CODE_DS}\"]\n",
    "code_root = next((c for c in cands if os.path.exists(\n",
    "    os.path.join(c, \"model.py\"))), None)\n",
    f"assert code_root, \"code mount not found ({code_short})\"\n",
    "for f in (\"model.py\", \"train.py\", \"tracker.py\", \"eval_vlog.py\"):\n",
    "    src = os.path.join(code_root, f)\n",
    "    assert os.path.exists(src), (\n",
    "        f\"{f} MISSING from code mount — code dataset v5 was \"\n",
    "        \"not pushed before this kernel (see v4-evalprep-REPORT).\")\n",
    "    shutil.copy(src, f\"/kaggle/working/{f}\")\n",
    "    print(f\"copied {f}: {os.path.getsize(f'/kaggle/working/{f}')} B\")\n",
    "# v5 markers: --cls-only + per-clip verdict in eval_vlog.py.\n",
    "ev = open(\"/kaggle/working/eval_vlog.py\").read()\n",
    "assert \"--cls-only\" in ev and \"any_face_visible_unblurred\" in ev, (\n",
    "    \"eval_vlog.py lacks the v4 options — code v5 not pushed\")\n",
    "print(\"[setup] code v5 markers OK\")\n",
    "\n",
    "# 3) vlog clips mount -> working/vlog_clips (symlinked mp4s)\n",
    "os.makedirs(\"/kaggle/working/vlog_clips\", exist_ok=True)\n",
    f"cands = [\"/kaggle/input/{vlog_short}/clips\",\n",
    f"         \"/kaggle/input/datasets/{VLOG_DS}/clips\"]\n",
    "src = next((c for c in cands if os.path.isdir(c)), None)\n",
    "assert src, \"vlog clips dir not found\"\n",
    "for mp4 in sorted(glob.glob(os.path.join(src, '*.mp4'))):\n",
    "    dst = os.path.join(\"/kaggle/working/vlog_clips\",\n",
    "                       os.path.basename(mp4))\n",
    "    if not os.path.exists(dst):\n",
    "        os.symlink(mp4, dst)\n",
    "clips = sorted(os.listdir('/kaggle/working/vlog_clips'))\n",
    "print(f\"[setup] vlog clips: {clips}\")\n",
    "assert len(clips) == 4, f\"expected 4 clips, found {len(clips)}\"\n",
    "assert \"london_oxford.mp4\" in clips, (\n",
    "    \"london_oxford.mp4 missing — demo clip slug changed?\")\n",
    "import cv2\n",
    "for c in clips:\n",
    "    cap = cv2.VideoCapture(\n",
    "        os.path.join('/kaggle/working/vlog_clips', c))\n",
    "    fps = cap.get(cv2.CAP_PROP_FPS)\n",
    "    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))\n",
    "    print(f\"  {c}: {fps:.2f} fps, {n} frames ({n / fps:.1f}s)\")\n",
    "    cap.release()\n",
    "print(\"[setup] all mounts OK\")\n",
]


def vlog_cell(thresh, out_dir):
    return [
        "import subprocess, sys\n",
        "subprocess.run([sys.executable, \"eval_vlog.py\",\n",
        "    \"--ckpt\", \"/kaggle/working/checkpoints/best.pt\",\n",
        "    \"--clips-dir\", \"/kaggle/working/vlog_clips\",\n",
        f"    \"--out\", \"/kaggle/working/{out_dir}\",\n",
        "    \"--img-size\", \"384\", \"--detect-fps\", \"5\",\n",
        f"    \"--score-thresh\", \"{thresh}\", \"--grace\", \"0.6\",\n",
        "    \"--cls-only\", \"--max-box-frac\", \"0.9\",\n",
        "    \"--demo-clip\", \"london_oxford\", \"--demo-clip-secs\", \"10\",\n",
        "    \"--device\", \"cpu\"],\n",
        "    cwd=\"/kaggle/working\", check=True)\n",
    ]


B_SUMMARY_CELL = [
    "import json, os\n",
    "def load(p):\n",
    "    with open(p) as f:\n",
    "        return json.load(f)\n",
    "r15 = load(\"/kaggle/working/vlog_eval_015/vlog_eval.json\")\n",
    "r25 = load(\"/kaggle/working/vlog_eval_025/vlog_eval.json\")\n",
    "print(\"=== vlog eval — DECIDING test ===\")\n",
    "print(\"flicker = frames inside a track's visible interval with \"\n",
    "      \"NO blur (a recognisable face flashing unblurred). \"\n",
    "      \"Over-blur is GOOD — the lower threshold is safer.\")\n",
    "for label, r in ((\"0.15\", r15), (\"0.25\", r25)):\n",
    "    t = r[\"totals\"]\n",
    "    print(f\"\\n--- cls-only @{label} ---\")\n",
    "    print(f\"flicker {t['flicker_frames']}/{t['total_visible_frames']} \"\n",
    "          f\"= {t['flicker_rate']:.4f} | detections {t['n_detections']} | \"\n",
    "          f\"tracks {t['tracks_formed']} | ID switches {t['id_switches']} | \"\n",
    "          f\"dropped-oversize {t['dropped_oversize']}\")\n",
    "    print(f\"ANY FACE VISIBLE UNBLURRED: {t['any_face_visible_unblurred']} \"\n",
    "          f\"({t['clips_with_visible_face']}/4 clips)\")\n",
    "    for c in r[\"clips\"]:\n",
    "        print(f\"  {c['clip']}: flicker {c['flicker_rate']:.4f} \"\n",
    "              f\"({c['flicker_frames']}f, {c['flicker_events']} events, \"\n",
    "              f\"max gap {c['max_flicker_gap_s']}s) | \"\n",
    "              f\"visible-unblurred={c['any_face_visible_unblurred']} | \"\n",
    "              f\"dets {c['n_detections']} | dropped {c['dropped_oversize']}\")\n",
    "# Recommendation: prefer the LOWER threshold (safer coverage)\n",
    "# unless its flicker is clearly worse than 0.25's.\n",
    "f15, f25 = r15[\"totals\"][\"flicker_rate\"], r25[\"totals\"][\"flicker_rate\"]\n",
    "v15 = r15[\"totals\"][\"any_face_visible_unblurred\"]\n",
    "v25 = r25[\"totals\"][\"any_face_visible_unblurred\"]\n",
    "if not v15 and v25:\n",
    "    rec = \"0.15 (0.25 flashed a face, 0.15 did not)\"\n",
    "elif not v25 and v15:\n",
    "    rec = \"0.25 (0.15 flashed a face, 0.25 did not)\"\n",
    "elif f15 <= f25:\n",
    "    rec = \"0.15 (flicker no worse + safer coverage)\"\n",
    "else:\n",
    "    rec = (\"0.25 (lower flicker) — but check 0.15's extra \"\n",
    "           \"detections are not mostly false blur\")\n",
    "print(f\"\\nRECOMMENDED THRESHOLD: {rec}\")\n",
    "print(\"=== demo frames (check London t19s first) ===\")\n",
    "for d in (\"vlog_eval_015\", \"vlog_eval_025\"):\n",
    "    fr = sorted(os.listdir(f\"/kaggle/working/{d}/demo-frames\"))\n",
    "    print(f\"{d}: {len(fr)} frames\")\n",
    "    lon = [x for x in fr if x.startswith(\"london_oxford_t19s\")]\n",
    "    print(f\"  London t19s: {lon}\")\n",
    "print(\"=== demo clips ===\")\n",
    "!ls -lh /kaggle/working/vlog_eval_015/*.mp4 /kaggle/working/vlog_eval_025/*.mp4\n",
    "summary = {\"thr_0.15\": r15, \"thr_0.25\": r25,\n",
    "           \"recommended_threshold\": rec}\n",
    "with open(\"/kaggle/working/vlog_summary.json\", \"w\") as f:\n",
    "    json.dump(summary, f, indent=2)\n",
    "print(\"[summary] wrote /kaggle/working/vlog_summary.json\")\n",
]

nb_b = notebook([
    md_cell(B_MD),
    code_cell(B_SETUP_SHELL),
    code_cell(B_SETUP_PY),
    code_cell(vlog_cell("0.15", "vlog_eval_015")),
    code_cell(vlog_cell("0.25", "vlog_eval_025")),
    code_cell(B_SUMMARY_CELL),
])
meta_b = metadata("vlog-eval-v4.ipynb",
                  [CKPT_DS, CODE_DS, VLOG_DS],
                  "zainislamicstudio/faceblur-v4-vlog-eval",
                  "FaceBlur v4 vlog eval")
with open(os.path.join(OUT_B, "vlog-eval-v4.ipynb"), "w") as f:
    json.dump(nb_b, f)
with open(os.path.join(OUT_B, "kernel-metadata.json"), "w") as f:
    json.dump(meta_b, f)
print(f"wrote {OUT_B}/vlog-eval-v4.ipynb + kernel-metadata.json")
print(f"datasets A: {CKPT_DS}, {CODE_DS}, {VAL_DS}")
print(f"datasets B: {CKPT_DS}, {CODE_DS}, {VLOG_DS}")
print("kernels: zainislamicstudio/faceblur-v4-export-eval (CPU), "
      "zainislamicstudio/faceblur-v4-vlog-eval (CPU)")
