#!/usr/bin/env python3
"""Build a FaceBlur v2 ABLATION Kaggle notebook (T4 GPU) + metadata.

Adapted from build_train_kernel.py (v1): same data setup (OID train
zip parts + WIDER val tree), plus the v2 resume wiring — the kernel
copies best.pt from the faceblur-v1-ckpt dataset into
/kaggle/working/checkpoints/checkpoint_ep29.pt BEFORE train.py runs,
so train.py's auto-resume picks it up (dataset mounts are read-only,
so the copy must go to /kaggle/working). Two configs, one builder:

    Config A (control):  --center-radius 0   --ctr-weight 1.0
    Config B (fix):      --center-radius 1.5 --ctr-weight 1.5

Each: --epochs 35 (trains epochs 30-34, 5 new epochs),
--train-subset 4000 --val-subset 500 --batch-size 32.

    python build_ablation_kernel.py \
        --train-data zainislamicstudio/faceblur-oid-face-train \
        --eval-data zainislamicstudio/faceblur-widerface-val \
        --code-data zainislamicstudio/faceblur-code \
        --ckpt-data zainislamicstudio/faceblur-v1-ckpt \
        --kernel-id zainislamicstudio/faceblur-v2-ablation-a \
        --title "FaceBlur v2 ablation A (control)" \
        --out-dir ablation-a --center-radius 0 --ctr-weight 1.0

Output: kaggle/<out-dir>/train.ipynb + kernel-metadata.json, ready
for `kaggle kernels push -p kaggle/<out-dir>`.
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))

p = argparse.ArgumentParser()
p.add_argument("--train-data", default="FACEBLUR_TRAIN_DATA")
p.add_argument("--eval-data", default="FACEBLUR_EVAL_DATA")
p.add_argument("--code-data", default="FACEBLUR_CODE")
p.add_argument("--ckpt-data", default="FACEBLUR_CKPT")
p.add_argument("--kernel-id", default="zainislamicstudio/faceblur-v2-ablation-a")
p.add_argument("--title", default="FaceBlur v2 ablation A (control)")
p.add_argument("--out-dir", default="ablation-a")
p.add_argument("--epochs", type=int, default=35)
p.add_argument("--img-size", type=int, default=384)
p.add_argument("--batch-size", type=int, default=32)
p.add_argument("--lr", default="1e-3")
p.add_argument("--train-subset", type=int, default=4000)
p.add_argument("--val-subset", type=int, default=500)
p.add_argument("--center-radius", default="0")
p.add_argument("--ctr-weight", default="1.0")
args = p.parse_args()

OUT_DIR = os.path.join(HERE, args.out_dir)
os.makedirs(OUT_DIR, exist_ok=True)

# Mount dir name = slug after the last "/" (Kaggle mounts datasets by
# their short name under /kaggle/input/).
train_short = args.train_data.split("/")[-1]
eval_short = args.eval_data.split("/")[-1]
code_short = args.code_data.split("/")[-1]
ckpt_short = args.ckpt_data.split("/")[-1]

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
    "\n",
    "# 7) v2 RESUME WIRING (critical): copy best.pt from the ckpt\n",
    "#    dataset mount into the working checkpoints dir AS\n",
    "#    checkpoint_ep29.pt, so train.py's auto-resume (which looks\n",
    "#    for checkpoint_ep*.pt) picks it up. Dataset mounts are\n",
    "#    read-only, so the copy MUST go to /kaggle/working.\n",
    "#    Verified here (epoch + best_map) before training starts.\n",
    f"cands = [\"/kaggle/input/{ckpt_short}\",\n",
    f"         \"/kaggle/input/datasets/{args.ckpt_data}\"]\n",
    "ckpt_root = next((c for c in cands if os.path.exists(\n",
    "    os.path.join(c, \"best.pt\"))), None)\n",
    f"assert ckpt_root, \"ckpt mount not found ({ckpt_short})\"\n",
    "os.makedirs(\"/kaggle/working/checkpoints\", exist_ok=True)\n",
    "shutil.copy(os.path.join(ckpt_root, \"best.pt\"),\n",
    "            \"/kaggle/working/checkpoints/checkpoint_ep29.pt\")\n",
    "import torch\n",
    "st = torch.load(\"/kaggle/working/checkpoints/checkpoint_ep29.pt\",\n",
    "                map_location=\"cpu\")\n",
    "print(f\"[setup] resume ckpt: epoch {st['epoch']}, \"\n",
    "      f\"best_map {st.get('best_map')}, \"\n",
    "      f\"{os.path.getsize('/kaggle/working/checkpoints/checkpoint_ep29.pt')} B\")\n",
    "assert st['epoch'] == 29, f\"resume ckpt epoch is {st['epoch']}, not 29\"\n",
    "print(\"[setup] resume wiring OK — train.py will resume at epoch 30\")\n",
]

# subprocess with check=True (not a `!` shell line): a `!` command's nonzero
# exit does NOT fail the notebook, so a training crash would report COMPLETE.
# NOTE: NO --no-resume here — v2 resumes from checkpoint_ep29.pt (copied
# in setup step 7). --epochs 35 means epochs 30-34 (5 new epochs).
TRAIN_CELL = [
    "import subprocess, sys\n",
    "subprocess.run([sys.executable, \"train.py\",\n",
    "    \"--data-dir\", \"/kaggle/working/data\",\n",
    "    \"--ckpt-dir\", \"/kaggle/working/checkpoints\",\n",
    "    \"--demo-dir\", \"/kaggle/working/demo\",\n",
    "    \"--device\", \"cuda\", \"--no-embed\",\n",
    f"    \"--epochs\", \"{args.epochs}\", "
    f"\"--img-size\", \"{args.img_size}\", "
    f"\"--batch-size\", \"{args.batch_size}\",\n",
    f"    \"--lr\", \"{args.lr}\", "
    f"\"--train-subset\", \"{args.train_subset}\", "
    f"\"--val-subset\", \"{args.val_subset}\",\n",
    f"    \"--center-radius\", \"{args.center_radius}\", "
    f"\"--ctr-weight\", \"{args.ctr_weight}\"],\n",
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
                f"# FaceBlur v2 ablation — {args.title}\n",
                "Resume from v1 best.pt (epoch 29) and train 5 more "
                "epochs (30-34) on a 4k-image subset to compare the v2 "
                "recipe against v1 behaviour. Config A (control): "
                "center-radius 0, ctr-weight 1.0. Config B (fix): "
                "center-radius 1.5, ctr-weight 1.5. This kernel runs "
                f"center-radius {args.center_radius}, ctr-weight "
                f"{args.ctr_weight}.\n",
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
    "dataset_sources": [args.train_data, args.eval_data, args.code_data,
                        args.ckpt_data],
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
      f"{args.code_data}, {args.ckpt_data}")
print(f"config: center-radius {args.center_radius}, "
      f"ctr-weight {args.ctr_weight}, epochs {args.epochs}, "
      f"train-subset {args.train_subset}, val-subset {args.val_subset}")
if "FACEBLUR" in (args.train_data + args.eval_data + args.code_data
                  + args.ckpt_data):
    print("NOTE: placeholder slugs in use — replace them with real "
          "dataset slugs before `kaggle kernels push`.")
