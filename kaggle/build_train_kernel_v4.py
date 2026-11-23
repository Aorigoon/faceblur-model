#!/usr/bin/env python3
"""Build the FaceBlur v4 person-upper-part training kernel (Kaggle T4
GPU) + metadata.

PLAN (Zain's direction, 22 Nov 21:29 — SUPERSEDES the v3 stage-2 plan):
DROP the teacher entirely (v3 stage 1 REGRESSED: val mAP 0.355 ->
0.167; BlazeFace's missed faces became false-background labels).
REFRAME: the model learns PERSON-UPPER-PART (head+shoulders), not
face. Over-blur is GOOD — the goal is that a human eye must not
recognize the person. Same FaceBlurNet, single class, now
"person-upper-part".

  Resume v2 best.pt (ep39, face mAP 0.35503) -> 8 NEW epochs
  (40-47) on THREE image sets — OID 40k + MIAP additions 20k +
  fresh MIAP 35,322 (faceblur-v4-person-images) — with v4
  upper-part labels (train.json 58,739 + val.json 2,000 held out,
  from faceblur-v4-person-upper-labels v2). Every label image
  carries a `source` field (oid / miap / miap_new) saying which
  image dataset holds its file; the setup cell resolves each
  image ONLY via its source mount (no cross-mount fallback).

BEST-MAP RESET (CRITICAL — the v3-stage-1 failure): v2 best.pt
carries best_map 0.35503, measured on the FACE target. On the new
upper-part target the val mAP scale differs, and resuming that bar
could block best.pt saving entirely (v3 stage 1 saved NO best.pt).
train.py v4 adds --reset-best-map: the bar restarts at 0 on resume.
Dummy-verified (scratch/test_reset_best_map.py): with the flag a
dummy ckpt with best_map 0.9 saves best.pt at the first eval
(0.42 @ ep44); without it, no best.pt is saved (control reproduces
the v3 failure). The setup cell ASSERTS train.py contains
--reset-best-map and the train cell passes it.

LR MATH: --reset-scheduler, fresh cosine 3e-4 -> ~0 over the NEW
epochs only (the resumed schedule would start at ~7e-05 — too
small for a new target — and is tied to the old run's step count).
train.py's --reset-scheduler is dummy-verified (v3, incl. the
initial_lr trap: the reset sets BOTH lr and initial_lr). Warmup is
1000 steps of 14,680 new steps (6.8%) — a normal warmup fraction.
The setup cell asserts reset_lr is in the sane band [1e-4, 1e-3]
and warmup < 10% of new steps, and prints the eval epochs
(ep44 + ep47 — train.py evals every 5 epochs and at the end).

GPU BUDGET (quota 3.21h re-checked 23 Nov 00:05 PKT; measured v2
rate 0.63 s/step; setup ~0.2h):
  58,739 train -> 1835 steps/ep x 8 ep = 14,680 steps x 0.63 s
  = 2.57h train + 0.2h setup = 2.77h total, margin 0.44h. FITS.
  The builder recomputes this from --train-images and --quota-hours
  and REFUSES to build if it does not fit with a 0.3h margin; if
  quota < 3.0h it auto-cuts to 7 new epochs (total 47) and says so.
  Eval does NOT run on Kaggle GPU (CPU kernels / Colab).

DATA LAYOUT (three image mounts + labels mount):
  OID train images stage flat under data/images/; MIAP additions
  under data/images/additions/; fresh MIAP (faceblur-v4-person-
  images, images.zip in 4 parts) under data/images/miap_new/.
  Each mount stages via the same flexible helper (split zip parts
  / single images.zip / images/ dir). Annotations come ONLY from
  the labels dataset (train.json + val.json) — new_labels.json
  inside the images dataset is IGNORED (the merged annotations
  live in the labels dataset). file_name is `<oid_image_id>.jpg`
  in all three datasets, so the setup cell routes each image by
  its `source` field (oid -> flat, miap -> additions/,
  miap_new -> miap_new/) and ASSERTS 0 missing over the FULL file
  lists against the SOURCE mount (not just any mount — a file
  present in the wrong mount but missing from its source mount is
  MISSING), no duplicate file_names, and no train/val file_name
  overlap (leakage check). Count asserts: train 50k-60k images,
  val 1500-2500 images (real: 58,739 / 2,000).

GUARDS (verified in the built notebook — the setup cell greps the
copied train.py and fails fast if any is missing):
  loss guard: non-finite loss skipped, abort after 10
  (train.py: "nan_steps >= 10"); checkpoint schedule: every 2
  epochs (save_every=2) + best.pt on val improvement + final.pt;
  eval every 5 epochs + at the end (drives best.pt).

Usage:
  python3 build_train_kernel_v4.py [--train-images 58739] \\
      [--quota-hours 3.21] [--epochs 48]
  kaggle kernels push -p kaggle/train-v4
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))

p = argparse.ArgumentParser()
p.add_argument("--labels-data",
               default="zainislamicstudio/faceblur-v4-person-upper-labels",
               help="v4 upper-part labels (train.json + val.json)")
p.add_argument("--train-data",
               default="zainislamicstudio/faceblur-oid-face-train",
               help="OID train images (40k)")
p.add_argument("--additions-data",
               default="zainislamicstudio/faceblur-v3-data-additions",
               help="MIAP additions images (20k)")
p.add_argument("--new-images-data",
               default="zainislamicstudio/faceblur-v4-person-images",
               help="fresh MIAP images (35,322, images.zip in 4 parts)")
p.add_argument("--code-data", default="zainislamicstudio/faceblur-code",
               help="code dataset — v4 (has --reset-best-map)")
p.add_argument("--ckpt-data",
               default="zainislamicstudio/faceblur-v2-ckpt")
p.add_argument("--resume-epoch", type=int, default=39,
               help="epoch of the resume checkpoint (v2 best.pt: 39)")
p.add_argument("--epochs", type=int, default=None,
               help="TOTAL epochs; new = E - (resume_epoch + 1). "
               "Default: 48 (8 new) if quota >= 3.0h, else 47 "
               "(7 new) — see the budget rule below.")
p.add_argument("--train-images", type=int, default=58739,
               help="expected train images (budget math; the setup "
               "cell recomputes from the REAL count)")
p.add_argument("--quota-hours", type=float, default=3.21,
               help="Kaggle GPU hours remaining (re-check with "
               "`kaggle quota` at build time)")
p.add_argument("--kernel-id", default=None)
p.add_argument("--title", default=None)
p.add_argument("--img-size", type=int, default=384)
p.add_argument("--batch-size", type=int, default=32)
p.add_argument("--lr", default="1e-3")
p.add_argument("--reset-lr", default="3e-4",
               help="base LR of the fresh cosine schedule")
p.add_argument("--val-subset", type=int, default=500)
p.add_argument("--center-radius", default="1.5")
p.add_argument("--ctr-weight", default="1.5")
args = p.parse_args()

OUT_DIR = os.path.join(HERE, "train-v4")
os.makedirs(OUT_DIR, exist_ok=True)

# --- BUDGET (recomputed from the real train size at build time) ---
# Measured v2 rate 0.63 s/step @ batch 32; setup ~0.2h; margin 0.3h.
RATE_S_PER_STEP = 0.63
SETUP_HOURS = 0.2
MARGIN_HOURS = 0.3
if args.epochs is None:
    if args.quota_hours < 3.0:
        args.epochs = args.resume_epoch + 1 + 7  # 7 new epochs
        print(f"BUDGET RULE: quota {args.quota_hours:.2f}h < 3.0h — "
              f"cutting to 7 new epochs (total {args.epochs})")
    else:
        args.epochs = args.resume_epoch + 1 + 8  # 8 new epochs
NEW_EPOCHS = args.epochs - (args.resume_epoch + 1)
assert NEW_EPOCHS >= 1, \
    f"--epochs {args.epochs} gives {NEW_EPOCHS} new epochs after " \
    f"resume epoch {args.resume_epoch} — raise --epochs"
spe = args.train_images // args.batch_size
new_steps = spe * NEW_EPOCHS
train_hours = new_steps * RATE_S_PER_STEP / 3600
total_hours = train_hours + SETUP_HOURS
budget_cap = args.quota_hours - MARGIN_HOURS
print(f"BUDGET: {args.train_images} train images -> {spe} steps/ep x "
      f"{NEW_EPOCHS} ep = {new_steps} steps x {RATE_S_PER_STEP} s/step "
      f"= {train_hours:.2f}h train + {SETUP_HOURS:.1f}h setup = "
      f"{total_hours:.2f}h total vs quota {args.quota_hours:.2f}h "
      f"(cap with {MARGIN_HOURS}h margin: {budget_cap:.2f}h)")
assert total_hours <= budget_cap, (
    f"BUDGET OVER: {total_hours:.2f}h > {budget_cap:.2f}h cap "
    f"(quota {args.quota_hours:.2f}h - {MARGIN_HOURS}h margin) — "
    f"cut --epochs (7 new = total {args.resume_epoch + 8}) or wait "
    f"for the 28 Nov quota refresh")
print(f"BUDGET FITS with {args.quota_hours - total_hours:.2f}h margin")

kernel_id = args.kernel_id or "zainislamicstudio/faceblur-v4-train"
title = args.title or "FaceBlur v4 person-upper-part train"

labels_short = args.labels_data.split("/")[-1]
train_short = args.train_data.split("/")[-1]
add_short = args.additions_data.split("/")[-1]
new_short = args.new_images_data.split("/")[-1]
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
    "import glob, json, math, os, random, shutil, subprocess\n",
    "\n",
    "# 1) code from the code dataset mount (train.py + model.py).\n",
    "#    MUST be the v4 code: --reset-best-map (new target bar),\n",
    "#    --reset-scheduler (fresh cosine), loss guard + checkpoint\n",
    "#    schedule — all asserted from the copied source, so a\n",
    "#    stale code mount fails fast here, before any GPU burn.\n",
    f"cands = [\"/kaggle/input/{code_short}\",\n",
    f"         \"/kaggle/input/datasets/{args.code_data}\"]\n",
    "code = next((c for c in cands if os.path.exists(\n",
    "    os.path.join(c, \"train.py\"))), None)\n",
    f"assert code, \"code dataset mount not found ({code_short})\"\n",
    "for f in (\"train.py\", \"model.py\"):\n",
    "    shutil.copy(os.path.join(code, f), f\"/kaggle/working/{f}\")\n",
    "    print(f\"copied {f}: {os.path.getsize(f'/kaggle/working/{f}')} B\")\n",
    "train_src = open(\"/kaggle/working/train.py\").read()\n",
    "# v4 best-map reset (CRITICAL — v3 stage 1 saved NO best.pt\n",
    "# because the resumed 0.35503 face-mAP bar was never beaten):\n",
    "assert \"--reset-best-map\" in train_src, \\\n",
    "    \"train.py has no --reset-best-map — wrong code version!\"\n",
    "assert \"BEST-MAP RESET\" in train_src, \\\n",
    "    \"train.py has no BEST-MAP RESET logic — wrong code version!\"\n",
    "# v3 scheduler reset (fresh cosine 3e-4 -> 0):\n",
    "assert \"--reset-scheduler\" in train_src, \\\n",
    "    \"train.py has no --reset-scheduler — wrong code version!\"\n",
    "# loss guard: non-finite loss skipped, abort after 10:\n",
    "assert \"nan_steps >= 10\" in train_src, \\\n",
    "    \"train.py loss guard missing (nan_steps >= 10)!\"\n",
    "# checkpoint schedule: every save_every epochs + best + final:\n",
    "assert '\"best.pt\"' in train_src and '\"final.pt\"' in train_src, \\\n",
    "    \"train.py best/final checkpoint code missing!\"\n",
    "assert \"checkpoint_ep\" in train_src and \"save_every\" in train_src, \\\n",
    "    \"train.py periodic checkpoint code missing!\"\n",
    "print(\"[setup] train.py guards verified: --reset-best-map, \"\n",
    "      \"--reset-scheduler, loss guard (abort at 10 non-finite), \"\n",
    "      \"ckpt every 2 ep + best + final\")\n",
    "\n",
    "# 2) mount discovery helper\n",
    "def find_mount(short, full, label, *names):\n",
    "    cands = [f\"/kaggle/input/{short}\",\n",
    "             f\"/kaggle/input/datasets/{full}\"]\n",
    "    root = next((c for c in cands if any(\n",
    "        os.path.exists(os.path.join(c, n)) for n in names)), None)\n",
    f"    assert root, f\"{{label}} mount not found ({{short}})\"\n",
    "    print(f\"[setup] {label}: {root}\")\n",
    "    return root\n",
    "\n",
    "# Flexible image staging: split zip parts / single images.zip /\n",
    "# images/ dir (symlinked). Extracts into dest, preserving any\n",
    "# internal subdirs; a lone 'images/' wrapper from `zip -r\n",
    "# images.zip images/` is hoisted. Returns the staged count.\n",
    "def stage_images(root, dest, label, tmpname):\n",
    "    parts = sorted(glob.glob(os.path.join(root, \"images.zip.part*\")))\n",
    "    single = os.path.join(root, \"images.zip\")\n",
    "    imgdir = os.path.join(root, \"images\")\n",
    "    linked = False\n",
    "    if parts:\n",
    "        print(f\"[setup] reassembling {len(parts)} {label} parts...\")\n",
    "        os.makedirs(dest, exist_ok=True)\n",
    "        subprocess.run(\"cat \" + \" \".join(parts) +\n",
    "                       f\" > /kaggle/working/{tmpname}.zip\",\n",
    "                       shell=True, check=True)\n",
    "        subprocess.run([\"unzip\", \"-q\",\n",
    "                        f\"/kaggle/working/{tmpname}.zip\",\n",
    "                        \"-d\", dest], check=True)\n",
    "        os.remove(f\"/kaggle/working/{tmpname}.zip\")\n",
    "    elif os.path.exists(single):\n",
    "        print(f\"[setup] unzipping single {label} images.zip...\")\n",
    "        os.makedirs(dest, exist_ok=True)\n",
    "        subprocess.run([\"unzip\", \"-q\", single, \"-d\", dest],\n",
    "                       check=True)\n",
    "    elif os.path.isdir(imgdir):\n",
    "        print(f\"[setup] symlinking {label} images/ dir...\")\n",
    "        os.makedirs(dest, exist_ok=True)\n",
    "        for entry in sorted(os.listdir(imgdir)):\n",
    "            src = os.path.join(imgdir, entry)\n",
    "            dst = os.path.join(dest, entry)\n",
    "            if not os.path.exists(dst):\n",
    "                os.symlink(src, dst)\n",
    "        linked = True\n",
    "    else:\n",
    "        raise AssertionError(f\"{label} mount has no \"\n",
    "                             \"images.zip.part*, images.zip, \"\n",
    "                             \"or images/ dir\")\n",
    "    if not linked:\n",
    "        for _ in range(3):\n",
    "            entries = os.listdir(dest)\n",
    "            top_imgs = [e for e in entries if e.lower().endswith(\n",
    "                (\".jpg\", \".jpeg\", \".png\"))]\n",
    "            subdirs = [e for e in entries\n",
    "                       if os.path.isdir(os.path.join(dest, e))]\n",
    "            if top_imgs or subdirs != [\"images\"]:\n",
    "                break\n",
    "            inner = os.path.join(dest, \"images\")\n",
    "            for e in os.listdir(inner):\n",
    "                shutil.move(os.path.join(inner, e),\n",
    "                            os.path.join(dest, e))\n",
    "            os.rmdir(inner)\n",
    "            print(f\"[setup] hoisted lone images/ wrapper ({label})\")\n",
    "    n = sum(1 for _, _, fs in os.walk(dest) for f in fs\n",
    "            if f.lower().endswith((\".jpg\", \".jpeg\", \".png\")))\n",
    "    print(f\"[setup] staged {n} {label} images\")\n",
    "    return n\n",
    "\n",
    "# 3) mounts: images from OID + additions + fresh MIAP (v4\n",
    "#    person images), annotations ONLY from the v4 labels\n",
    "#    dataset (train.json + val.json, upper-part boxes).\n",
    "#    new_labels.json inside the images dataset is IGNORED —\n",
    "#    the merged annotations live in the labels dataset. No\n",
    "#    WIDER mount — WIDER is eval-only, and v4 val comes from\n",
    "#    the held-out 2k in the labels dataset.\n",
    f"train_root = find_mount(\"{train_short}\", \"{args.train_data}\",\n",
    "                        \"OID train\", \"annotations.json\")\n",
    f"add_root = find_mount(\"{add_short}\", \"{args.additions_data}\",\n",
    "                      \"MIAP additions\", \"annotations.json\")\n",
    f"new_root = find_mount(\"{new_short}\", \"{args.new_images_data}\",\n",
    "                      \"fresh MIAP\", \"images.zip.part00\",\n",
    "                      \"image_list.txt\")\n",
    f"label_root = find_mount(\"{labels_short}\", \"{args.labels_data}\",\n",
    "                        \"v4 upper-part labels\", \"train.json\")\n",
    "\n",
    "# 4) assemble a writable data dir\n",
    "d = \"/kaggle/working/data\"\n",
    "os.makedirs(f\"{d}/images\", exist_ok=True)\n",
    "\n",
    "# 5) OID train images -> data/images/ (flat, bare names —\n",
    "#    the v1/v2 layout)\n",
    "n_oid = stage_images(train_root, f\"{d}/images\", \"OID train\", "
    "\"oid\")\n",
    "assert n_oid >= 39000, f\"too few OID train images: {n_oid}\"\n",
    "\n",
    "# 6) MIAP additions images -> data/images/additions/ (own\n",
    "#    subdir, so no file_name can collide with OID's bare names)\n",
    "n_add = stage_images(add_root, f\"{d}/images/additions\",\n",
    "                     \"MIAP additions\", \"additions\")\n",
    "assert n_add >= 19000, f\"too few additions images staged: {n_add}\"\n",
    "\n",
    "# 7) fresh MIAP images (v4 person images, images.zip in 4\n",
    "#    parts) -> data/images/miap_new/ (own subdir, same\n",
    "#    pattern as additions)\n",
    "n_new = stage_images(new_root, f\"{d}/images/miap_new\",\n",
    "                     \"fresh MIAP\", \"miap_new\")\n",
    "assert n_new >= 35000, f\"too few fresh MIAP images staged: {n_new}\"\n",
    "\n",
    "# 8) v4 annotations (upper-part boxes) from the labels dataset.\n",
    "#    COUNT ASSERTS: train 58,739 (the 60,739-image pool minus\n",
    "#    the 2,000 held-out val), val 2,000. A wrong/partial\n",
    "#    labels file fails here, before any GPU burn.\n",
    "with open(os.path.join(label_root, \"train.json\")) as f:\n",
    "    train_coco = json.load(f)\n",
    "with open(os.path.join(label_root, \"val.json\")) as f:\n",
    "    val_coco = json.load(f)\n",
    "n_train = len(train_coco[\"images\"])\n",
    "n_val = len(val_coco[\"images\"])\n",
    "print(f\"[setup] labels: train {n_train} images / \"\n",
    "      f\"{len(train_coco['annotations'])} upper-part boxes; \"\n",
    "      f\"val {n_val} images / \"\n",
    "      f\"{len(val_coco['annotations'])} boxes\")\n",
    "assert 50000 <= n_train <= 60000, (\n",
    "    f\"train image count {n_train} outside 50k-60k — wrong \"\n",
    "    \"labels file? (expected 58,739)\")\n",
    "assert 1500 <= n_val <= 2500, (\n",
    "    f\"val image count {n_val} outside 1500-2500 — wrong \"\n",
    "    \"labels file? (expected 2,000)\")\n",
    "assert len(train_coco[\"annotations\"]) > 0, \"train has no boxes\"\n",
    "assert len(val_coco[\"annotations\"]) > 0, \"val has no boxes\"\n",
    "# Informational: upper-part boxes are BIGGER than face boxes\n",
    "# (head+shoulders vs face) — mean box size sanity print.\n",
    "def _mean_box_frac(coco):\n",
    "    by_id = {im[\"id\"]: im for im in coco[\"images\"]}\n",
    "    fr = []\n",
    "    for a in coco[\"annotations\"][:5000]:\n",
    "        im = by_id.get(a[\"image_id\"])\n",
    "        if not im:\n",
    "            continue\n",
    "        fr.append((a[\"bbox\"][2] * a[\"bbox\"][3]) /\n",
    "                  (im[\"width\"] * im[\"height\"]))\n",
    "    return sum(fr) / len(fr) if fr else 0.0\n",
    "print(f\"[setup] mean box area fraction (first 5k boxes): \"\n",
    "      f\"train {_mean_box_frac(train_coco):.3f}, \"\n",
    "      f\"val {_mean_box_frac(val_coco):.3f} \"\n",
    "      \"(upper-part boxes should be clearly larger than \"\n",
    "      \"face boxes, ~0.02-0.05)\")\n",
    "\n",
    "# 9) file_name resolution — SOURCE-ROUTED (strict): every\n",
    "#    image in the v4 labels carries a `source` field (oid /\n",
    "#    miap / miap_new) saying which image dataset holds its\n",
    "#    file. Each image resolves ONLY under its own source dir:\n",
    "#      oid      -> data/images/<file_name>          (flat)\n",
    "#      miap     -> data/images/additions/<file_name>\n",
    "#      miap_new -> data/images/miap_new/<file_name>\n",
    "#    There is NO cross-mount fallback: a file present in the\n",
    "#    wrong mount but missing from its source mount is\n",
    "#    MISSING (the test harness proves this with a planted\n",
    "#    wrong-mount decoy). FULL check over both file lists\n",
    "#    (not just a sample), plus duplicate and train/val-\n",
    "#    overlap (leakage) asserts.\n",
    "SOURCE_DIR = {\"oid\": \"\", \"miap\": \"additions\",\n",
    "              \"miap_new\": \"miap_new\"}\n",
    "def normalize_names(coco, label):\n",
    "    missing = []\n",
    "    counts = {\"oid\": 0, \"miap\": 0, \"miap_new\": 0}\n",
    "    for im in coco[\"images\"]:\n",
    "        src = im.get(\"source\")\n",
    "        assert src in SOURCE_DIR, \\\n",
    "            f\"{label}: image {im.get('file_name')} has \" \\\n",
    "            f\"unknown/missing source {src!r} — wrong labels file?\"\n",
    "        fn = os.path.basename(\n",
    "            im[\"file_name\"].lstrip(\"/\").replace(\"\\\\\", \"/\"))\n",
    "        assert \"..\" not in fn, f\"unsafe file_name: {fn}\"\n",
    "        sub = SOURCE_DIR[src]\n",
    "        rel = f\"{sub}/{fn}\" if sub else fn\n",
    "        if os.path.exists(os.path.join(d, \"images\", rel)):\n",
    "            im[\"file_name\"] = rel\n",
    "            counts[src] += 1\n",
    "            continue\n",
    "        missing.append(f\"{fn} (source={src})\")\n",
    "    print(f\"[setup] {label}: source counts {counts}; \"\n",
    "          f\"{len(missing)} missing\")\n",
    "    assert not missing, (\n",
    "        f\"{label}: {len(missing)} images do not resolve under \"\n",
    "        f\"their SOURCE mount (first 5: {missing[:5]})\")\n",
    "    fns = [im[\"file_name\"] for im in coco[\"images\"]]\n",
    "    assert len(set(fns)) == len(fns), \\\n",
    "        f\"{label}: duplicate file_name after normalization\"\n",
    "    return coco\n",
    "\n",
    "train_coco = normalize_names(train_coco, \"train\")\n",
    "val_coco = normalize_names(val_coco, \"val\")\n",
    "train_fns = {im[\"file_name\"] for im in train_coco[\"images\"]}\n",
    "val_fns = {im[\"file_name\"] for im in val_coco[\"images\"]}\n",
    "assert not (train_fns & val_fns), (\n",
    "    f\"train/val LEAKAGE: {len(train_fns & val_fns)} images in \"\n",
    "    \"both splits\")\n",
    "print(f\"[setup] train/val disjoint: {len(train_fns)} train + \"\n",
    "      f\"{len(val_fns)} val file_names, 0 overlap\")\n",
    "with open(os.path.join(d, \"train.json\"), \"w\") as f:\n",
    "    json.dump(train_coco, f)\n",
    "with open(os.path.join(d, \"val.json\"), \"w\") as f:\n",
    "    json.dump(val_coco, f)\n",
    "\n",
    "# 10) spot-checks (>=200/split, seeded): first 200 + 100 random\n",
    "#    per split must resolve (belt-and-braces on top of the\n",
    "#    full check in step 9).\n",
    "rng = random.Random(1234)\n",
    "for split_coco, split_name in ((train_coco, \"train\"),\n",
    "                               (val_coco, \"val\")):\n",
    "    sample = (split_coco[\"images\"][:200]\n",
    "              + rng.sample(split_coco[\"images\"],\n",
    "                           min(100, len(split_coco[\"images\"]))))\n",
    "    missing = sum(1 for im in sample\n",
    "                  if not os.path.exists(\n",
    "                      os.path.join(d, \"images\", im[\"file_name\"])))\n",
    "    print(f\"[setup] {split_name} spot-check: \"\n",
    "          f\"{missing}/{len(sample)} sampled images missing\")\n",
    "    assert missing == 0, \\\n",
    "        f\"{split_name} images do not resolve under data/images/\"\n",
    "print(\"[setup] data OK — ready to train\")\n",
    "\n",
    "# 11) RESUME WIRING: copy v2 best.pt into the working\n",
    "#     checkpoints dir AS checkpoint_ep39.pt, so train.py's\n",
    "#     auto-resume picks it up. Dataset mounts are read-only, so\n",
    "#     the copy MUST go to /kaggle/working. Verified here.\n",
    f"cands = [\"/kaggle/input/{ckpt_short}\",\n",
    f"         \"/kaggle/input/datasets/{args.ckpt_data}\"]\n",
    "ckpt_root = next((c for c in cands if os.path.exists(\n",
    "    os.path.join(c, \"best.pt\"))), None)\n",
    f"assert ckpt_root, \"ckpt mount not found ({ckpt_short})\"\n",
    "os.makedirs(\"/kaggle/working/checkpoints\", exist_ok=True)\n",
    "shutil.copy(os.path.join(ckpt_root, \"best.pt\"),\n",
    "            \"/kaggle/working/checkpoints/checkpoint_ep39.pt\")\n",
    "import torch\n",
    "st = torch.load(\"/kaggle/working/checkpoints/checkpoint_ep39.pt\",\n",
    "                map_location=\"cpu\")\n",
    "print(f\"[setup] resume ckpt: epoch {st['epoch']}, \"\n",
    "      f\"best_map {st.get('best_map')}, \"\n",
    "      f\"{os.path.getsize('/kaggle/working/checkpoints/checkpoint_ep39.pt')} B\")\n",
    "assert st['epoch'] == 39, f\"resume ckpt epoch is {st['epoch']}, not 39\"\n",
    "assert abs(st.get('best_map', 0) - 0.35503) < 1e-3, \\\n",
    "    f\"resume ckpt best_map is {st.get('best_map')}, not ~0.35503\"\n",
    "resume_step = st['scheduler_state']['last_epoch']\n",
    "print(f\"[setup] resume ckpt scheduler: step {resume_step}, \"\n",
    "      f\"LR {st['scheduler_state']['_last_lr'][0]:.2e} \"\n",
    "      \"(discarded — v4 uses --reset-scheduler; the 0.35503 \"\n",
    "      \"best_map is discarded too — --reset-best-map)\")\n",
    "assert resume_step == 50000, \\\n",
    "    f\"resume ckpt scheduler step is {resume_step}, not 50000\"\n",
    "print(\"[setup] resume wiring OK — train.py will resume at epoch 40\")\n",
    "\n",
    "# 12) LR + TIME PLAN (train.py prints the actual starting LR\n",
    "#     too). v4 uses --reset-scheduler: fresh cosine from\n",
    "#     reset_lr over the NEW epochs only. The resumed schedule\n",
    "#     would start at ~7e-05 — too small for a new target.\n",
    f"EPOCHS = {args.epochs}\n",
    f"RESET_LR = {args.reset_lr}\n",
    f"RESUME_EPOCH = {args.resume_epoch}\n",
    "WARMUP = 1000  # train.py default warmup_steps\n",
    "spe = n_train // 32  # train.py: batch 32, drop_last\n",
    "new_epochs = EPOCHS - (RESUME_EPOCH + 1)\n",
    "new_steps = spe * new_epochs\n",
    "print(f\"[setup] LR plan (RESET, used): fresh cosine \"\n",
    "      f\"{RESET_LR:.0e} -> ~0 over {new_epochs} epochs x \"\n",
    "      f\"{spe} steps = {new_steps} steps, warmup {WARMUP} steps\")\n",
    "assert 1e-4 <= RESET_LR <= 1e-3, (\n",
    "    f\"reset LR {RESET_LR:.2e} outside the sane band \"\n",
    "    \"(1e-4..1e-3) — STOP, re-check before launch\")\n",
    "assert WARMUP < 0.1 * new_steps, (\n",
    "    f\"warmup {WARMUP} is >= 10% of {new_steps} new steps\")\n",
    "# train.py evals every 5 epochs and at the end — these are the\n",
    "# only epochs that can save best.pt:\n",
    "eval_epochs = [e for e in range(RESUME_EPOCH + 1, EPOCHS)\n",
    "               if (e + 1) % 5 == 0 or e == EPOCHS - 1]\n",
    "print(f\"[setup] val evals (best.pt chances) at epochs: \"\n",
    "      f\"{eval_epochs}\")\n",
    "assert eval_epochs, (\"no val eval in this run — best.pt would \"\n",
    "    \"never save (raise --epochs)\")\n",
    "print(f\"[setup] time estimate: {new_steps} steps x 0.63 s/step \"\n",
    "      f\"= {new_steps * 0.63 / 3600:.2f}h train \"\n",
    "      \"(measured v2 rate; +~0.2h setup)\")\n",
]

# subprocess with check=True (not a `!` shell line): a `!` command's
# nonzero exit does NOT fail the notebook, so a training crash would
# report COMPLETE.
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
    f"    \"--lr\", \"{args.lr}\", \"--train-subset\", \"0\", "
    f"\"--val-subset\", \"{args.val_subset}\",\n",
    f"    \"--center-radius\", \"{args.center_radius}\", "
    f"\"--ctr-weight\", \"{args.ctr_weight}\",\n",
    "    # v4: fresh cosine from reset-lr over the NEW epochs only\n",
    "    # (the resumed schedule would start at ~7e-05 — too small\n",
    "    # for a new target), AND the best.pt bar restarts at 0\n",
    "    # (v2's 0.35503 was measured on FACE mAP — on the new\n",
    "    # upper-part target it could block best.pt saving entirely,\n",
    "    # exactly as in v3 stage 1)\n",
    f"    \"--reset-scheduler\", \"--reset-lr\", \"{args.reset_lr}\",\n",
    "    \"--reset-best-map\"],\n",
    "    cwd=\"/kaggle/working\", check=True)\n",
]

SUMMARY_CELL = [
    "!ls -lh /kaggle/working/checkpoints/ && echo '--- history ---' && "
    "cat /kaggle/working/checkpoints/history.json && echo '--- demo ---' "
    "&& ls -lh /kaggle/working/demo/\n",
]

MD_TEXT = (
    "# FaceBlur v4 — person-upper-part train\n"
    "Resume from v2 best.pt (epoch 39, face mAP@0.5 0.35503) and train "
    f"{NEW_EPOCHS} more epochs ({args.resume_epoch + 1}-{args.epochs - 1}) "
    "on person-UPPER-PART labels (head+shoulders, 58,739 train + "
    "2,000 val) over THREE image sets: OID 40k + MIAP additions "
    "20k + fresh MIAP 35,322 (faceblur-v4-person-images). Each "
    "image resolves via its `source` field (oid / miap / "
    "miap_new) — no cross-mount fallback. The "
    "teacher is DROPPED (v3 stage 1 regressed 0.355 -> 0.167). "
    "Over-blur is good — the goal is that a human eye must not "
    "recognize the person. Recipe (v2 config B): center-radius 1.5, "
    "ctr-weight 1.5. LR: --reset-scheduler, fresh cosine 3e-4 -> ~0. "
    "CRITICAL: --reset-best-map restarts the best.pt bar at 0 (v2's "
    "0.35503 was FACE mAP — on the new target it could block best.pt "
    "saving entirely, as in v3 stage 1). Expected ~2.57h train + "
    "0.2h setup on T4 at 58,739 images (measured v2 rate "
    "0.63 s/step).\n"
)

nb = {
    "cells": [
        {"cell_type": "markdown", "metadata": {},
         "source": [MD_TEXT], "execution_count": None, "outputs": []},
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

DATASET_SOURCES = [args.train_data, args.additions_data,
                   args.new_images_data, args.labels_data,
                   args.code_data, args.ckpt_data]

metadata = {
    "code_file": "train.ipynb",
    "dataset_sources": DATASET_SOURCES,
    "enable_gpu": True,
    "enable_internet": True,
    "enable_tpu": False,
    "id": kernel_id,
    "is_private": True,
    "kernel_type": "notebook",
    "language": "python",
    "title": title,
}

with open(os.path.join(OUT_DIR, "train.ipynb"), "w") as f:
    json.dump(nb, f)
with open(os.path.join(OUT_DIR, "kernel-metadata.json"), "w") as f:
    json.dump(metadata, f)
print(f"wrote {OUT_DIR}/train.ipynb + kernel-metadata.json")
print(f"v4: resume epoch {args.resume_epoch}, total epochs "
      f"{args.epochs} = {NEW_EPOCHS} new "
      f"({args.resume_epoch + 1}-{args.epochs - 1})")
print(f"dataset slugs: {', '.join(DATASET_SOURCES)}")
print("NOTE: the labels dataset "
      f"({args.labels_data}) is built by the labels agent — verify "
      "it is LIVE + PRIVATE before `kaggle kernels push`.")
