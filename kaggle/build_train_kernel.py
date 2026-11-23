#!/usr/bin/env python3
"""Build the face-blur v1 training Kaggle notebook (T4 GPU) + metadata.

Detection-only v1 (see ../DATA-LICENSES.md): 30 epochs, 384 input,
batch 32, lr 1e-3. train.py + model.py come from the code dataset;
train.json + images/ from the train-data dataset; val.json + images/
from the eval-data dataset.

Dataset slugs are PLACEHOLDERS — the coordinator replaces them with
the real slugs once the data agent publishes the datasets:

    python build_train_kernel.py \
        --train-data zainislamicstudio/faceblur-train \
        --eval-data zainislamicstudio/faceblur-eval \
        --code-data zainislamicstudio/faceblur-code \
        --kernel-id zainislamicstudio/faceblur-v1-train

Output: kaggle/train-v1/train.ipynb + kernel-metadata.json, ready for
`kaggle kernels push -p kaggle/train-v1` (after the slugs are real).
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "train-v1")
os.makedirs(OUT_DIR, exist_ok=True)

p = argparse.ArgumentParser()
p.add_argument("--train-data", default="FACEBLUR_TRAIN_DATA")
p.add_argument("--eval-data", default="FACEBLUR_EVAL_DATA")
p.add_argument("--code-data", default="FACEBLUR_CODE")
p.add_argument("--kernel-id", default="zainislamicstudio/faceblur-v1-train")
p.add_argument("--title", default="FaceBlur v1 train (detection-only)")
p.add_argument("--epochs", type=int, default=30)
p.add_argument("--img-size", type=int, default=384)
p.add_argument("--batch-size", type=int, default=32)
p.add_argument("--lr", default="1e-3")
p.add_argument("--val-subset", type=int, default=500)
args = p.parse_args()

# Mount dir name = slug after the last "/" (Kaggle mounts datasets by
# their short name under /kaggle/input/).
train_short = args.train_data.split("/")[-1]
eval_short = args.eval_data.split("/")[-1]
code_short = args.code_data.split("/")[-1]

SETUP_SHELL = [
    "!nvidia-smi --query-gpu=name,memory.total --format=csv\n",
    "!python -c \"import torch; print('torch', torch.__version__, "
    "'cuda:', torch.cuda.is_available())\"\n",
    "!df -h /kaggle/working | tail -1\n",
    "!echo '=== input tree ==='; find /kaggle/input -maxdepth 3 -type d "
    "2>/dev/null | head -30\n",
]

SETUP_PY = [
    "import glob, json, os, shutil, subprocess\n",
    "\n",
    "# 1) code from the code dataset mount (train.py + model.py)\n",
    f"cands = [\"/kaggle/input/{code_short}\",\n",
    f"         \"/kaggle/input/datasets/{args.code_data}\"]\n",
    "code = next((c for c in cands if os.path.exists(\n",
    "    os.path.join(c, \"train.py\"))), None)\n",
    f"assert code, \"code dataset mount not found ({code_short})\"\n",
    "for f in (\"train.py\", \"model.py\"):\n",
    "    shutil.copy(os.path.join(code, f), f\"/kaggle/working/{f}\")\n",
    "    print(f\"copied {f}: {os.path.getsize(f'/kaggle/working/{f}')} B\")\n",
    "\n",
    "# 2) discover the train + eval data mounts (annotations.json at root)\n",
    f"cands = [\"/kaggle/input/{train_short}\",\n",
    f"         \"/kaggle/input/datasets/{args.train_data}\"]\n",
    "train_root = next((c for c in cands if os.path.exists(\n",
    "    os.path.join(c, \"annotations.json\"))), None)\n",
    f"assert train_root, \"train data mount not found ({train_short})\"\n",
    f"cands = [\"/kaggle/input/{eval_short}\",\n",
    f"         \"/kaggle/input/datasets/{args.eval_data}\"]\n",
    "eval_root = next((c for c in cands if os.path.exists(\n",
    "    os.path.join(c, \"annotations.json\"))), None)\n",
    f"assert eval_root, \"eval data mount not found ({eval_short})\"\n",
    "print(f\"[setup] train data: {train_root}\")\n",
    "print(f\"[setup] eval data: {eval_root}\")\n",
    "\n",
    "# 3) assemble a writable data dir: annotations -> train.json/val.json\n",
    "d = \"/kaggle/working/data\"\n",
    "os.makedirs(f\"{d}/images\", exist_ok=True)\n",
    "shutil.copy(os.path.join(train_root, \"annotations.json\"),\n",
    "            os.path.join(d, \"train.json\"))\n",
    "shutil.copy(os.path.join(eval_root, \"annotations.json\"),\n",
    "            os.path.join(d, \"val.json\"))\n",
    "\n",
    "# 4) train images arrive as split zip parts: reassemble + unzip (flat,\n",
    "#    file_names in train.json are bare '<oid_id>.jpg')\n",
    "parts = sorted(glob.glob(os.path.join(train_root, \"images.zip.part*\")))\n",
    "assert parts, \"no images.zip.part* in train mount\"\n",
    "print(f\"[setup] reassembling {len(parts)} zip parts...\")\n",
    "subprocess.run(\"cat \" + \" \".join(parts) +\n",
    "               \" > /kaggle/working/images.zip\", shell=True, check=True)\n",
    "subprocess.run([\"unzip\", \"-q\", \"/kaggle/working/images.zip\",\n",
    "                \"-d\", f\"{d}/images\"], check=True)\n",
    "os.remove(\"/kaggle/working/images.zip\")\n",
    "n_train = sum(1 for f in os.listdir(f\"{d}/images\")\n",
    "              if f.lower().endswith((\".jpg\", \".jpeg\", \".png\")))\n",
    "print(f\"[setup] extracted {n_train} train images\")\n",
    "\n",
    "# 5) eval images: symlink the WIDER event subdirs. val.json file_names\n",
    "#    are relative paths like '0--Parade/0_Parade_Parade_0_102.jpg', so\n",
    "#    the tree structure MUST be preserved (no flattening).\n",
    "eval_img = os.path.join(eval_root, \"images\")\n",
    "assert os.path.isdir(eval_img), \"no images/ dir in eval mount\"\n",
    "n_eval = 0\n",
    "for entry in sorted(os.listdir(eval_img)):\n",
    "    src = os.path.join(eval_img, entry)\n",
    "    dst = os.path.join(d, \"images\", entry)\n",
    "    if os.path.isdir(src) and not os.path.exists(dst):\n",
    "        os.symlink(src, dst)\n",
    "        n_eval += sum(1 for _, _, fs in os.walk(src) for f in fs\n",
    "                      if f.lower().endswith((\".jpg\", \".jpeg\", \".png\")))\n",
    "print(f\"[setup] linked {n_eval} eval images (tree preserved)\")\n",
    "\n",
    "# 6) verify counts against the annotation files + spot-check that\n",
    "#    file_names resolve under data/images/\n",
    "for split in (\"train\", \"val\"):\n",
    "    with open(os.path.join(d, f\"{split}.json\")) as f:\n",
    "        coco = json.load(f)\n",
    "    n_img = len(coco[\"images\"])\n",
    "    n_ann = len(coco[\"annotations\"])\n",
    "    print(f\"[setup] {split}.json: {n_img} images, {n_ann} faces\")\n",
    "    assert n_img > 0 and n_ann > 0, f\"{split}.json looks empty\"\n",
    "    missing = sum(1 for im in coco[\"images\"][:200]\n",
    "                  if not os.path.exists(\n",
    "                      os.path.join(d, \"images\", im[\"file_name\"])))\n",
    "    print(f\"[setup] {split}: {missing}/200 sampled images missing\")\n",
    "    assert missing == 0, f\"{split} images do not resolve under data/images/\"\n",
    "assert n_train >= 39000, f\"too few train images extracted: {n_train}\"\n",
    "assert n_eval >= 3000, f\"too few eval images linked: {n_eval}\"\n",
    "print(\"[setup] data OK — ready to train\")\n",
]

# subprocess with check=True (not a `!` shell line): a `!` command's nonzero
# exit does NOT fail the notebook, so a training crash would report COMPLETE.
TRAIN_CELL = [
    "import subprocess, sys\n",
    "subprocess.run([sys.executable, \"train.py\",\n",
    "    \"--data-dir\", \"/kaggle/working/data\",\n",
    "    \"--ckpt-dir\", \"/kaggle/working/checkpoints\",\n",
    "    \"--demo-dir\", \"/kaggle/working/demo\",\n",
    "    \"--no-resume\", \"--device\", \"cuda\", \"--no-embed\",\n",
    f"    \"--epochs\", \"{args.epochs}\", "
    f"\"--img-size\", \"{args.img_size}\", "
    f"\"--batch-size\", \"{args.batch_size}\",\n",
    f"    \"--lr\", \"{args.lr}\", \"--val-subset\", \"{args.val_subset}\"],\n",
    "    cwd=\"/kaggle/working\", check=True)\n",
]

SUMMARY_CELL = [
    "!ls -lh /kaggle/working/checkpoints/ && echo '--- history ---' && "
    "cat /kaggle/working/checkpoints/history.json && echo '--- demo ---' "
    "&& ls -lh /kaggle/working/demo/\n",
]

nb = {
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# FaceBlur v1 training (Kaggle T4, detection-only)\n",
                "From-scratch 3.56M-param face detector (FCOS-style, "
                "1 class), detection-first v1: the embedding head is "
                "not trained yet — no clean commercial identity dataset "
                "exists (see DATA-LICENSES.md). Data: Open Images V7 / "
                "MIAP / FairFace face boxes (commercially cleared). "
                "Recipe (from TS1): fp32 loss, warmup 1000, save_every "
                "2, lr 1e-3, NaN guard. Checkpoints land in kernel "
                "output; best.pt is the export candidate.\n",
            ],
            "execution_count": None,
            "outputs": [],
        },
        {"cell_type": "code", "execution_count": None, "metadata": {},
         "outputs": [], "source": SETUP_SHELL},
        {"cell_type": "code", "execution_count": None, "metadata": {},
         "outputs": [], "source": SETUP_PY},
        {"cell_type": "code", "execution_count": None, "metadata": {},
         "outputs": [], "source": TRAIN_CELL},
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
    "code_file": "train.ipynb",
    "dataset_sources": [args.train_data, args.eval_data, args.code_data],
    "enable_gpu": True,
    "enable_internet": True,
    "enable_tpu": False,
    "id": args.kernel_id,
    "is_private": True,
    "kernel_type": "notebook",
    "language": "python",
    "title": args.title,
}

with open(os.path.join(OUT_DIR, "train.ipynb"), "w") as f:
    json.dump(nb, f)
with open(os.path.join(OUT_DIR, "kernel-metadata.json"), "w") as f:
    json.dump(metadata, f)
print(f"wrote {OUT_DIR}/train.ipynb + kernel-metadata.json")
print(f"dataset slugs: {args.train_data}, {args.eval_data}, "
      f"{args.code_data}")
if "FACEBLUR" in (args.train_data + args.eval_data + args.code_data):
    print("NOTE: placeholder slugs in use — coordinator must replace "
          "them with real dataset slugs before `kaggle kernels push`.")
