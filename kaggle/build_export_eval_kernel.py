#!/usr/bin/env python3
"""Build the FaceBlur v1 export+eval Kaggle notebook (T4 GPU).

One kernel, four jobs:
  (a) ONNX -> TFLite INT8 via onnx2tf (200 WIDER val calibration imgs)
  (b) .tflite load + test-inference verification inside the kernel
  (c) full WIDER val mAP@0.5 on all 3,226 images (train.py --eval-only)
  (d) vlog eval: detector + tracker on all 4 clips (eval_vlog.py)

Output: kaggle/export-eval/export-eval.ipynb + kernel-metadata.json,
ready for `kaggle kernels push -p kaggle/export-eval`.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "export-eval")
os.makedirs(OUT_DIR, exist_ok=True)

EXPORT_DS = "zainislamicstudio/faceblur-v1-export"
VAL_DS = "zainislamicstudio/faceblur-widerface-val"
VLOG_DS = "zainislamicstudio/faceblur-vlog-test"
KERNEL_ID = "zainislamicstudio/faceblur-v1-export-eval"
TITLE = "FaceBlur v1 Export Eval"

exp_short = EXPORT_DS.split("/")[-1]
val_short = VAL_DS.split("/")[-1]
vlog_short = VLOG_DS.split("/")[-1]

SETUP_SHELL = [
    "!nvidia-smi --query-gpu=name,memory.total --format=csv\n",
    "!python -c \"import torch; print('torch', torch.__version__, "
    "'cuda:', torch.cuda.is_available())\"\n",
    "!python -c \"import tensorflow as tf; print('TF', tf.__version__)\" "
    "2>&1 | tail -1\n",
    "!python -c \"import cv2; print('cv2', cv2.__version__)\" 2>&1 | "
    "tail -1 || pip install -q opencv-python-headless\n",
    "!pip install -q onnx2tf 2>&1 | tail -2\n",
    "!python -c \"import onnx2tf; print('onnx2tf OK')\"\n",
    "!pip install -q litert-torch litert-quantizer 2>&1 | tail -3\n",
    "!python -c \"import litert_torch, litert_quantizer; "
    "print('litert OK')\"\n",
    "!df -h /kaggle/working | tail -1\n",
    "!echo '=== input tree ==='; find /kaggle/input -maxdepth 2 "
    "2>/dev/null | head -30\n",
]

SETUP_PY = [
    "import glob, json, os, shutil\n",
    "\n",
    "# 1) code + checkpoint from the export bundle\n",
    f"cands = [\"/kaggle/input/{exp_short}\",\n",
    f"         \"/kaggle/input/datasets/{EXPORT_DS}\"]\n",
    "exp = next((c for c in cands if os.path.exists(\n",
    "    os.path.join(c, \"best.pt\"))), None)\n",
    f"assert exp, \"export bundle mount not found ({exp_short})\"\n",
    "os.makedirs(\"/kaggle/working/checkpoints\", exist_ok=True)\n",
    "for f in (\"model.py\", \"train.py\", \"export.py\", \"tracker.py\",\n",
    "          \"eval_vlog.py\", \"tflite_litert.py\", \"verify_tflite.py\",\n",
    "          \"eval_tflite_map.py\"):\n",
    "    shutil.copy(os.path.join(exp, f), f\"/kaggle/working/{f}\")\n",
    "    print(f\"copied {f}: {os.path.getsize(f'/kaggle/working/{f}')} B\")\n",
    "shutil.copy(os.path.join(exp, \"best.pt\"),\n",
    "            \"/kaggle/working/checkpoints/best.pt\")\n",
    "print(\"best.pt:\", os.path.getsize(\n",
    "    \"/kaggle/working/checkpoints/best.pt\"), \"B\")\n",
    "\n",
    "# 2) WIDER val mount -> data dir (val.json + train.json copy +\n",
    "#    symlinked images tree; file_names carry event subdirs)\n",
    f"cands = [\"/kaggle/input/{val_short}\",\n",
    f"         \"/kaggle/input/datasets/{VAL_DS}\"]\n",
    "val_root = next((c for c in cands if os.path.exists(\n",
    "    os.path.join(c, \"annotations.json\"))), None)\n",
    f"assert val_root, \"WIDER val mount not found ({val_short})\"\n",
    "d = \"/kaggle/working/data\"\n",
    "os.makedirs(f\"{d}/images\", exist_ok=True)\n",
    "shutil.copy(os.path.join(val_root, \"annotations.json\"),\n",
    "            os.path.join(d, \"val.json\"))\n",
    "# --eval-only still builds the train index; a copy of val.json\n",
    "# satisfies it (the train loader is never used in eval-only).\n",
    "shutil.copy(os.path.join(val_root, \"annotations.json\"),\n",
    "            os.path.join(d, \"train.json\"))\n",
    "val_img = os.path.join(val_root, \"images\")\n",
    "assert os.path.isdir(val_img), \"no images/ dir in val mount\"\n",
    "n_val = 0\n",
    "for entry in sorted(os.listdir(val_img)):\n",
    "    src = os.path.join(val_img, entry)\n",
    "    dst = os.path.join(d, \"images\", entry)\n",
    "    if os.path.isdir(src) and not os.path.exists(dst):\n",
    "        os.symlink(src, dst)\n",
    "        n_val += sum(1 for _, _, fs in os.walk(src) for f in fs\n",
    "                     if f.lower().endswith((\".jpg\", \".jpeg\", \".png\")))\n",
    "print(f\"[setup] linked {n_val} WIDER val images (tree preserved)\")\n",
    "with open(os.path.join(d, \"val.json\")) as f:\n",
    "    coco = json.load(f)\n",
    "print(f\"[setup] val.json: {len(coco['images'])} images, \"\n",
    "      f\"{len(coco['annotations'])} faces\")\n",
    "missing = sum(1 for im in coco[\"images\"][:200]\n",
    "              if not os.path.exists(\n",
    "                  os.path.join(d, \"images\", im[\"file_name\"])))\n",
    "print(f\"[setup] val: {missing}/200 sampled images missing\")\n",
    "assert missing == 0 and n_val >= 3000\n",
    "\n",
    "# 3) vlog clips mount\n",
    f"cands = [\"/kaggle/input/{vlog_short}\",\n",
    f"         \"/kaggle/input/datasets/{VLOG_DS}\"]\n",
    "vlog_root = next((c for c in cands if os.path.isdir(\n",
    "    os.path.join(c, \"clips\"))), None)\n",
    f"assert vlog_root, \"vlog mount not found ({vlog_short})\"\n",
    "clips = sorted(glob.glob(os.path.join(vlog_root, \"clips\", \"*.mp4\")))\n",
    "print(f\"[setup] vlog clips: {len(clips)}\")\n",
    "for c in clips:\n",
    "    print(f\"  {os.path.basename(c)}: {os.path.getsize(c)} B\")\n",
    "assert len(clips) == 4, f\"expected 4 clips, found {len(clips)}\"\n",
    "print(\"[setup] all mounts OK\")\n",
]

# (a) TFLite INT8 conversion.
# Primary: LiteRT Torch + LiteRT Quantizer (Google's official path;
# onnx2tf 2.x cannot convert this graph — see tflite_litert.py).
# Fallback: onnx2tf 1.5.25 with onnx-graphsurgeon installed
# explicitly (pip did not resolve it as a transitive dep in v5).
# The ONNX export runs first either way (fast, always works).
TFLITE_CELL = [
    "import os, subprocess, sys\n",
    "cands = [\"/kaggle/input/faceblur-widerface-val/images\",\n",
    "         \"/kaggle/input/datasets/zainislamicstudio/\"\n",
    "         \"faceblur-widerface-val/images\"]\n",
    "calib = next((c for c in cands if os.path.isdir(c)), None)\n",
    "assert calib, \"WIDER val images dir not found for calibration\"\n",
    "print(f\"[tflite] calibration dir: {calib}\")\n",
    "# ONNX first (also lands exports/faceblur-v1.onnx in outputs).\n",
    "subprocess.run([sys.executable, \"export.py\",\n",
    "    \"--ckpt\", \"/kaggle/working/checkpoints/best.pt\",\n",
    "    \"--out\", \"/kaggle/working/exports\",\n",
    "    \"--onnx-name\", \"faceblur-v1.onnx\",\n",
    "    \"--img-size\", \"384\"],\n",
    "    cwd=\"/kaggle/working\", check=True)\n",
    "r = subprocess.run([sys.executable, \"tflite_litert.py\",\n",
    "    \"--ckpt\", \"/kaggle/working/checkpoints/best.pt\",\n",
    "    \"--out\", \"/kaggle/working/exports/faceblur-v1-int8.tflite\",\n",
    "    \"--calib-dir\", calib, \"--img-size\", \"384\",\n",
    "    \"--n-calib\", \"200\"],\n",
    "    cwd=\"/kaggle/working\")\n",
    "if r.returncode != 0:\n",
    "    print(\"[tflite] LiteRT path failed — falling back to \"\n",
    "          \"onnx2tf 1.5.25\")\n",
    "    subprocess.run([sys.executable, \"-m\", \"pip\", \"install\", \"-q\",\n",
    "                    \"onnx2tf==1.5.25\", \"onnx-graphsurgeon\"],\n",
    "                   check=True)\n",
    "    subprocess.run([sys.executable, \"-c\",\n",
    "                    \"import onnx_graphsurgeon; \"\n",
    "                    \"print('onnx_graphsurgeon OK')\"], check=True)\n",
    "    subprocess.run([sys.executable, \"export.py\",\n",
    "        \"--ckpt\", \"/kaggle/working/checkpoints/best.pt\",\n",
    "        \"--out\", \"/kaggle/working/exports\",\n",
    "        \"--onnx-name\", \"faceblur-v1.onnx\",\n",
    "        \"--tflite\", \"--tflite-name\", \"faceblur-v1-int8.tflite\",\n",
    "        \"--img-size\", \"384\",\n",
    "        \"--calib-dir\", calib],\n",
    "        cwd=\"/kaggle/working\", check=True)\n",
    "print(\"[tflite] conversion OK\")\n",
]

# (b) Verify the .tflite loads and runs a real inference — as a
# SUBPROCESS (verify_tflite.py). Importing tensorflow in the notebook
# process itself fails (v7 kernel): pip installs in the setup cell
# change numpy under the running kernel and TF's import chain dies.
VERIFY_CELL = [
    "import os, subprocess, sys\n",
    "info = \"/kaggle/working/exports/tflite_info.json\"\n",
    "if not os.path.exists(info):\n",
    "    info = \"/kaggle/working/tflite_info.json\"\n",
    "subprocess.run([sys.executable, \"verify_tflite.py\",\n",
    "    \"--tflite\", \"/kaggle/working/exports/faceblur-v1-int8.tflite\",\n",
    "    \"--info-out\", info],\n",
    "    cwd=\"/kaggle/working\", check=True)\n",
]

# (c) Full WIDER val mAP@0.5 — all 3,226 images, same eval code as
# training. Capture stdout, parse the mAP line, write results/map.json.
MAP_CELL = [
    "import json, re, subprocess, sys\n",
    "r = subprocess.run([sys.executable, \"train.py\",\n",
    "    \"--data-dir\", \"/kaggle/working/data\",\n",
    "    \"--ckpt-dir\", \"/kaggle/working/checkpoints\",\n",
    "    \"--demo-dir\", \"/kaggle/working/demo\",\n",
    "    \"--eval-only\", \"--val-subset\", \"0\",\n",
    "    \"--batch-size\", \"32\", \"--img-size\", \"384\",\n",
    "    \"--device\", \"cuda\", \"--no-embed\", \"--no-resume\"],\n",
    "    cwd=\"/kaggle/working\", capture_output=True, text=True)\n",
    "open(\"/kaggle/working/eval_map.log\", \"w\").write(\n",
    "    r.stdout + \"\\n--- STDERR ---\\n\" + r.stderr)\n",
    "print(r.stdout[-3000:])\n",
    "if r.returncode != 0:\n",
    "    print(r.stderr[-3000:])\n",
    "    raise SystemExit(f\"train.py --eval-only failed: {r.returncode}\")\n",
    "m = re.search(r\"face mAP@0\\.5: ([0-9.]+)\\s+\\((\\d+) images, \"\n",
    "              r\"(\\d+) GT faces\", r.stdout)\n",
    "assert m, \"mAP line not found in eval output\"\n",
    "os.makedirs(\"/kaggle/working/results\", exist_ok=True)\n",
    "with open(\"/kaggle/working/results/map.json\", \"w\") as f:\n",
    "    json.dump({\"map_at_0.5\": float(m.group(1)),\n",
    "               \"n_images\": int(m.group(2)),\n",
    "               \"n_gt_faces\": int(m.group(3)),\n",
    "               \"split\": \"WIDER FACE val (full, 3,226 images)\"},\n",
    "              f, indent=2)\n",
    "print(f\"[map] FULL-VAL mAP@0.5 = {m.group(1)} on {m.group(2)} \"\n",
    "      f\"images / {m.group(3)} GT faces\")\n",
]

# (c2) INT8 TFLite mAP on the same full val set — the honest
# quantized-accuracy number (raw output diffs are dominated by
# background reg locations, which do not affect detection).
TFLITE_MAP_CELL = [
    "import subprocess, sys\n",
    "subprocess.run([sys.executable, \"eval_tflite_map.py\",\n",
    "    \"--tflite\", \"/kaggle/working/exports/faceblur-v1-int8.tflite\",\n",
    "    \"--ckpt\", \"/kaggle/working/checkpoints/best.pt\",\n",
    "    \"--data-dir\", \"/kaggle/working/data\",\n",
    "    \"--out\", \"/kaggle/working/results/map_tflite.json\",\n",
    "    \"--img-size\", \"384\"],\n",
    "    cwd=\"/kaggle/working\", check=True)\n",
]

# (d) Vlog eval: detector + tracker on all 4 clips.
VLOG_CELL = [
    "import subprocess, sys\n",
    "subprocess.run([sys.executable, \"eval_vlog.py\",\n",
    "    \"--ckpt\", \"/kaggle/working/checkpoints/best.pt\",\n",
    "    \"--clips-dir\", \"/kaggle/working/vlog_clips\",\n",
    "    \"--out\", \"/kaggle/working/vlog_eval\",\n",
    "    \"--img-size\", \"384\", \"--detect-fps\", \"5\",\n",
    "    \"--score-thresh\", \"0.05\", \"--grace\", \"0.6\",\n",
    "    \"--demo-clip\", \"tokyo_shibuya\", \"--demo-clip-secs\", \"10\",\n",
    "    \"--device\", \"cuda\"],\n",
    "    cwd=\"/kaggle/working\", check=True)\n",
]

# The vlog cell needs the clips dir path; set it up first (symlink so
# eval_vlog.py sees a plain dir of 4 mp4s).
VLOG_SETUP = [
    "import glob, os\n",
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
    "print(\"[setup] vlog clips linked:\",\n",
    "      sorted(os.listdir('/kaggle/working/vlog_clips')))\n",
]

SUMMARY_CELL = [
    "!echo '=== exports ===' && ls -lh /kaggle/working/exports/ && "
    "echo '=== tflite info ===' && (cat "
    "/kaggle/working/exports/tflite_info.json 2>/dev/null || cat "
    "/kaggle/working/tflite_info.json) "
    "&& echo '=== map ===' && cat /kaggle/working/results/map.json && "
    "echo '=== map tflite ===' && cat "
    "/kaggle/working/results/map_tflite.json && "
    "echo '=== vlog ===' && cat /kaggle/working/vlog_eval/vlog_eval.json "
    "&& echo '=== demo frames ===' && ls /kaggle/working/vlog_eval/demo-frames/ "
    "&& echo '=== demo clip ===' && ls -lh /kaggle/working/vlog_eval/*.mp4\n",
]

nb = {
    "cells": [
        {"cell_type": "markdown", "metadata": {},
         "source": [
             "# FaceBlur v1 export + eval (Kaggle T4)\n",
             "Export the trained detection-only checkpoint (best val "
             "mAP@0.5 0.3517 @ ep29, 500-image subset) to ONNX + TFLite "
             "INT8, verify the .tflite runs, measure full-WIDER-val mAP "
             "(all 3,226 images) and run the detector+tracker vlog eval "
             "(flicker rate, ID switches) on all 4 clips. All datasets "
             "PRIVATE; eval data never redistributed.\n",
         ]},
        {"cell_type": "code", "execution_count": None, "metadata": {},
         "outputs": [], "source": SETUP_SHELL},
        {"cell_type": "code", "execution_count": None, "metadata": {},
         "outputs": [], "source": SETUP_PY},
        {"cell_type": "code", "execution_count": None, "metadata": {},
         "outputs": [], "source": TFLITE_CELL},
        {"cell_type": "code", "execution_count": None, "metadata": {},
         "outputs": [], "source": VERIFY_CELL},
        {"cell_type": "code", "execution_count": None, "metadata": {},
         "outputs": [], "source": MAP_CELL},
        {"cell_type": "code", "execution_count": None, "metadata": {},
         "outputs": [], "source": TFLITE_MAP_CELL},
        {"cell_type": "code", "execution_count": None, "metadata": {},
         "outputs": [], "source": VLOG_SETUP},
        {"cell_type": "code", "execution_count": None, "metadata": {},
         "outputs": [], "source": VLOG_CELL},
        {"cell_type": "code", "execution_count": None, "metadata": {},
         "outputs": [], "source": SUMMARY_CELL},
    ],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python",
                       "name": "python3"},
        "language_info": {"name": "python", "version": "3.10.0"},
    },
    "nbformat": 4,
    "nbformat_minor": 4,
}

metadata = {
    "code_file": "export-eval.ipynb",
    "dataset_sources": [EXPORT_DS, VAL_DS, VLOG_DS],
    "enable_gpu": True,
    "enable_internet": True,
    "enable_tpu": False,
    "id": KERNEL_ID,
    "is_private": True,
    "kernel_type": "notebook",
    "language": "python",
    "title": TITLE,
}

with open(os.path.join(OUT_DIR, "export-eval.ipynb"), "w") as f:
    json.dump(nb, f)
with open(os.path.join(OUT_DIR, "kernel-metadata.json"), "w") as f:
    json.dump(metadata, f)
print(f"wrote {OUT_DIR}/export-eval.ipynb + kernel-metadata.json")
print(f"datasets: {EXPORT_DS}, {VAL_DS}, {VLOG_DS}")
print(f"kernel id: {KERNEL_ID}")
