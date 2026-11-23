#!/usr/bin/env python3
"""Build the FaceBlur v3 TWO-STAGE teacher-student training kernels
(Kaggle T4 GPU) + metadata. One builder, --stage 1 or 2.

PLAN (Zain's call, 22 Nov 12:20 — plain resume-training SUPERSEDED):
teacher = MediaPipe BlazeFace full-range (Apache-2.0); it only labels
data, it never ships. Student stays our from-scratch FaceBlurNet.

  STAGE 1: resume from v2 best.pt (ep39, mAP@0.5 0.35503), train on
           the teacher pseudo-label dataset (~45k images: ~40k
           unlabeled OID + ~3-5k street frames; slug TBD, CLI arg).
           From-scratch is INFEASIBLE in budget (v1 took 6.8h for
           30 epochs; 5.78h total must cover BOTH stages + eval),
           so stage 1 resumes from v2.
  STAGE 2: fine-tune from the stage-1 best checkpoint on REAL labeled
           data (OID 40k + MIAP additions, merged at setup).
           The stage-1 best.pt must be downloaded + uploaded as a
           NEW dataset (faceblur-v3-stage1-ckpt) between stages;
           its best epoch is unknown until stage 1 finishes, so the
           stage-2 builder takes --resume-epoch as a CLI arg.

EPOCH ARITHMETIC (new_epochs = total - (resume_epoch + 1)):
  stage 1: resume ep39 -> start_epoch 40 -> new = E1 - 40.
           Default E1=50 -> 10 new epochs (40-49).
  stage 2: resume ep Eb (stage-1 best) -> new = E2 - (Eb + 1).
           Default Eb=49, E2=55 -> 5 new epochs (50-54).
           COORDINATOR MUST set --resume-epoch to stage 1's ACTUAL
           best epoch (and --epochs accordingly) at stage-2 launch.

LR MATH (computed exactly, 22 Nov — see the train-prep report):
  STAGE 1 — RESUMED schedule (no reset). v2 best.pt's scheduler sits
  at step 50,000 of a 60,000-step cosine. On the ~45k-image pool
  (1,406 steps/epoch) the resumed LR is SANE across the whole
  plausible range (43-48k images, 8-15 new epochs): start
  1.2e-04..3.4e-04, end 6e-06..5e-05. Nominal (45k, E1=50, 10 new):
  1.97e-04 -> 1.99e-05. The v2-ablation dead-LR trap (resume step
  past the new schedule's end -> LR ~0) does NOT apply: 50,000 is
  mid-cosine on the 70,300-step schedule, not past its end.
  STAGE 2 — RESET REQUIRED (--reset-scheduler, fresh cosine 3e-4
  -> ~0 over the new epochs). The resumed alternative is marginal
  (nominal 60k, E2=60: 3.14e-04 -> 1.05e-04 — never reaches the
  low-LR tail) AND fragile: it depends on stage 1's unknown best
  epoch, and if stage 1 had used a reset schedule the stage-2
  resumed LR would restart at ~9.7e-04 (near-full LR — the reset
  schedule counts new-steps-only, so the step number is small
  against the long stage-2 schedule). Reset decouples stage 2
  from all of that. train.py's --reset-scheduler is implemented
  + --dummy-verified (incl. the initial_lr trap: LambdaLR reads
  base_lrs from the loaded 'initial_lr', so the reset sets BOTH
  'lr' and 'initial_lr' — setting only 'lr' silently peaked at
  1e-3 in the first dummy test).

GPU BUDGET (quota 5.78h at v3 start; measured v2 rate 0.63 s/step;
setup ~0.2h per kernel; eval ~1h):
  stage1 10ep (2.46h) + stage2 5ep (1.64h) + eval + setups = 5.50h FITS
  stage1 10ep + stage2 8ep = 6.49h OVER; stage1 15ep + stage2 5ep = 6.73h OVER
  10+10 = 7.14h OVER. The defaults (10 + 5) are the largest pair
  that fits WITH Kaggle eval (0.28h margin — thin). If eval runs
  on Colab (as v2's did), stage 2 can grow to ~8 epochs.
  Epoch counts stay parameterized — coordinator decides at launch.

DATA LAYOUTS (defensive — both datasets are built in parallel):
  pseudo-labels / additions images may arrive as split zip parts
  (images.zip.part*), a single images.zip, or an images/ dir
  (symlinked). Annotations as annotations.json or train.json.
  Stage 2 merges OID + MIAP COCO files into one train.json with
  count asserts (merged == sum of parts), id remap, file_name
  prefixing ('additions/'), and 200-path spot-checks.

Usage:
  # stage 1 (once the teacher agent publishes the pseudo-label set)
  python build_train_kernel_v3.py --stage 1 \\
      --pseudo-data zainislamicstudio/faceblur-teacher-pseudo \\
      --epochs 50
  kaggle kernels push -p kaggle/train-v3-stage1
  # ... stage 1 runs, best.pt downloaded + uploaded as
  # zainislamicstudio/faceblur-v3-stage1-ckpt ...
  # stage 2 (once the data agent publishes the MIAP additions)
  python build_train_kernel_v3.py --stage 2 \\
      --additions-data zainislamicstudio/faceblur-miap-additions \\
      --resume-epoch <stage-1 best epoch> --epochs 55
  kaggle kernels push -p kaggle/train-v3-stage2
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))

p = argparse.ArgumentParser()
p.add_argument("--stage", type=int, choices=[1, 2], required=True)
p.add_argument("--pseudo-data", default="FACEBLUR_PSEUDO_LABELS",
               help="stage 1: teacher pseudo-label dataset slug")
p.add_argument("--train-data",
               default="zainislamicstudio/faceblur-oid-face-train",
               help="stage 2: OID real-label train dataset")
p.add_argument("--additions-data", default="FACEBLUR_MIAP_ADDITIONS",
               help="stage 2: MIAP additions dataset slug")
p.add_argument("--eval-data",
               default="zainislamicstudio/faceblur-widerface-val")
p.add_argument("--code-data", default="zainislamicstudio/faceblur-code")
p.add_argument("--ckpt-data", default=None,
               help="resume checkpoint dataset; default stage 1: "
               "faceblur-v2-ckpt, stage 2: faceblur-v3-stage1-ckpt")
p.add_argument("--resume-epoch", type=int, default=None,
               help="epoch of the resume checkpoint; default stage 1: "
               "39 (v2 best.pt). Stage 2: REQUIRED — stage 1's actual "
               "best epoch (default 49 = final epoch of a 10-new run, "
               "coordinator MUST confirm).")
p.add_argument("--kernel-id", default=None)
p.add_argument("--title", default=None)
p.add_argument("--epochs", type=int, default=None,
               help="TOTAL epochs; new = E - (resume_epoch + 1). "
               "Default stage 1: 50 (10 new); stage 2: 55.")
p.add_argument("--img-size", type=int, default=384)
p.add_argument("--batch-size", type=int, default=32)
p.add_argument("--lr", default="1e-3")
p.add_argument("--reset-lr", default="3e-4",
               help="stage 2: base LR of the fresh cosine schedule")
p.add_argument("--val-subset", type=int, default=500)
p.add_argument("--center-radius", default="1.5")
p.add_argument("--ctr-weight", default="1.5")
args = p.parse_args()

if args.stage == 1:
    OUT_DIR = os.path.join(HERE, "train-v3-stage1")
    ckpt_data = args.ckpt_data or "zainislamicstudio/faceblur-v2-ckpt"
    resume_epoch = args.resume_epoch if args.resume_epoch is not None \
        else 39
    epochs = args.epochs if args.epochs is not None else 50
    kernel_id = args.kernel_id or \
        "zainislamicstudio/faceblur-v3-stage1-train"
    title = args.title or \
        "FaceBlur v3 stage 1 (teacher pseudo-labels resume)"
    main_data = args.pseudo_data
    main_label = "teacher pseudo-labels"
else:
    OUT_DIR = os.path.join(HERE, "train-v3-stage2")
    ckpt_data = args.ckpt_data or \
        "zainislamicstudio/faceblur-v3-stage1-ckpt"
    resume_epoch = args.resume_epoch if args.resume_epoch is not None \
        else 49
    epochs = args.epochs if args.epochs is not None else 55
    kernel_id = args.kernel_id or \
        "zainislamicstudio/faceblur-v3-stage2-train"
    title = args.title or "FaceBlur v3 stage 2 (real-data fine-tune)"
    main_data = args.train_data
    main_label = "OID train"
os.makedirs(OUT_DIR, exist_ok=True)

NEW_EPOCHS = epochs - (resume_epoch + 1)
assert NEW_EPOCHS >= 1, \
    f"--epochs {epochs} gives {NEW_EPOCHS} new epochs after resume " \
    f"epoch {resume_epoch} — raise --epochs"

eval_short = args.eval_data.split("/")[-1]
code_short = args.code_data.split("/")[-1]
ckpt_short = ckpt_data.split("/")[-1]

SETUP_SHELL = [
    "!nvidia-smi --query-gpu=name,memory.total --format=csv\n",
    "!python -c \"import torch; print('torch', torch.__version__, "
    "'cuda:', torch.cuda.is_available())\"\n",
    "!df -h /kaggle/working | tail -1\n",
    "!echo '=== input tree ==='; find /kaggle/input -maxdepth 3 -type d "
    "2>/dev/null | head -30\n",
]

# --- shared setup chunks (same code in both stages) ---
SETUP_HEAD = [
    "import glob, json, math, os, random, shutil, subprocess\n",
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
    "# train.py MUST be the v3 code (has --reset-scheduler; stage 2\n",
    "# needs it, stage 1 shares the same code dataset).\n",
    "assert \"--reset-scheduler\" in open(\"/kaggle/working/train.py\").read(), \\\n",
    "    \"train.py has no --reset-scheduler — wrong code version!\"\n",
    "\n",
    "# 2) mount discovery helper (annotations.json or train.json)\n",
    "def find_mount(short, full, label, *names):\n",
    "    cands = [f\"/kaggle/input/{short}\",\n",
    "             f\"/kaggle/input/datasets/{full}\"]\n",
    "    root = next((c for c in cands if any(\n",
    "        os.path.exists(os.path.join(c, n)) for n in names)), None)\n",
    f"    assert root, f\"{{label}} mount not found ({{short}})\"\n",
    "    print(f\"[setup] {label}: {root}\")\n",
    "    return root\n",
    "\n",
    "def load_coco(root, label):\n",
    "    for name in (\"annotations.json\", \"train.json\"):\n",
    "        p = os.path.join(root, name)\n",
    "        if os.path.exists(p):\n",
    "            with open(p) as f:\n",
    "                coco = json.load(f)\n",
    "            print(f\"[setup] {label}: {name} — \"\n",
    "                  f\"{len(coco['images'])} images, \"\n",
    "                  f\"{len(coco['annotations'])} boxes\")\n",
    "            return coco\n",
    "    raise AssertionError(f\"{label}: no annotations file in {root}\")\n",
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
]

SETUP_EVAL = [
    "\n",
    "# eval images: symlink the WIDER event subdirs. val.json\n",
    "# file_names are relative paths like\n",
    "# '0--Parade/0_Parade_Parade_0_102.jpg', so the tree structure\n",
    "# MUST be preserved (no flattening).\n",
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
    "assert n_eval >= 3000, f\"too few eval images linked: {n_eval}\"\n",
]

if args.stage == 1:
    main_short = main_data.split("/")[-1]
    SETUP_MID = [
        f"main_root = find_mount(\"{main_short}\", \"{main_data}\",\n",
        f"                       \"{main_label}\", \"annotations.json\", "
        "\"train.json\")\n",
        f"eval_root = find_mount(\"{eval_short}\", \"{args.eval_data}\",\n",
        "                       \"WIDER val\", \"annotations.json\")\n",
        "\n",
        "# 3) annotations -> train.json / val.json (single train set,\n",
        "#    no merge in stage 1)\n",
        "d = \"/kaggle/working/data\"\n",
        "os.makedirs(f\"{d}/images\", exist_ok=True)\n",
        "pseudo = load_coco(main_root, \"teacher pseudo-labels\")\n",
        "with open(os.path.join(d, \"train.json\"), \"w\") as f:\n",
        "    json.dump(pseudo, f)\n",
        "shutil.copy(os.path.join(eval_root, \"annotations.json\"),\n",
        "            os.path.join(d, \"val.json\"))\n",
        "n_train = len(pseudo[\"images\"])\n",
        "print(f\"[setup] train.json: {n_train} images, \"\n",
        "      f\"{len(pseudo['annotations'])} teacher boxes\")\n",
        "\n",
        "# 4) pseudo-label images -> data/images/ (structure preserved:\n",
        "#    file_names resolve as-is, bare or subdir-prefixed)\n",
        "n_staged = stage_images(main_root, f\"{d}/images\",\n",
        "                        \"pseudo-label\", \"pseudo\")\n",
        "assert n_staged >= 30000, (\n",
        "    f\"too few pseudo-label images staged: {n_staged} \"\n",
        "    \"(expected ~45k)\")\n",
    ] + SETUP_EVAL + [
        "\n",
        "# 5) spot-check that file_names resolve under data/images/:\n",
        "#    first 200 + 100 random (seeded)\n",
        "rng = random.Random(1234)\n",
        "with open(os.path.join(d, \"train.json\")) as f:\n",
        "    train_coco = json.load(f)\n",
        "sample = (train_coco[\"images\"][:200]\n",
        "          + rng.sample(train_coco[\"images\"],\n",
        "                       min(100, len(train_coco[\"images\"]))))\n",
        "missing = sum(1 for im in sample\n",
        "              if not os.path.exists(\n",
        "                  os.path.join(d, \"images\", im[\"file_name\"])))\n",
        "print(f\"[setup] train spot-check: {missing}/{len(sample)} \"\n",
        "      \"sampled images missing\")\n",
        "assert missing == 0, \"train images do not resolve under data/images/\"\n",
        "with open(os.path.join(d, \"val.json\")) as f:\n",
        "    val_coco = json.load(f)\n",
        "missing_v = sum(1 for im in val_coco[\"images\"][:200]\n",
        "                if not os.path.exists(\n",
        "                    os.path.join(d, \"images\", im[\"file_name\"])))\n",
        "print(f\"[setup] val spot-check: {missing_v}/200 sampled missing\")\n",
        "assert missing_v == 0, \"val images do not resolve under data/images/\"\n",
        "print(\"[setup] data OK — ready to train\")\n",
    ]
    RESUME_BLOCK = [
        "\n",
        "# 6) STAGE-1 RESUME WIRING: copy v2 best.pt into the working\n",
        "#    checkpoints dir AS checkpoint_ep39.pt, so train.py's\n",
        "#    auto-resume (which looks for checkpoint_ep*.pt) picks\n",
        "#    it up. Dataset mounts are read-only, so the copy MUST\n",
        "#    go to /kaggle/working. Verified here before training.\n",
        f"cands = [\"/kaggle/input/{ckpt_short}\",\n",
        f"         \"/kaggle/input/datasets/{ckpt_data}\"]\n",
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
        "      f\"LR {st['scheduler_state']['_last_lr'][0]:.2e}\")\n",
        "assert resume_step == 50000, \\\n",
        "    f\"resume ckpt scheduler step is {resume_step}, not 50000\"\n",
        "print(\"[setup] resume wiring OK — train.py will resume at epoch 40\")\n",
        "\n",
        "# 7) LR + TIME PLAN (train.py prints the actual starting LR\n",
        "#    too). Stage 1 uses the RESUMED schedule (no reset): on\n",
        "#    the ~45k pool it starts ~2e-4 and decays to ~2e-5 —\n",
        "#    sane (see the builder docstring for the full range).\n",
        f"EPOCHS = {epochs}\n",
        "spe = n_train // 32  # train.py: batch 32, drop_last\n",
        "new_epochs = EPOCHS - 40  # resume from ep39 -> start_epoch 40\n",
        "new_steps = spe * new_epochs\n",
        "total = spe * EPOCHS\n",
        "def _lam(step):\n",
        "    if step < 1000:\n",
        "        return (step + 1) / 1000\n",
        "    return 0.5 * (1 + math.cos(math.pi * (step - 1000) /\n",
        "                               max(total - 1000, 1)))\n",
        "lr_s = 1e-3 * _lam(resume_step + 1)\n",
        "lr_e = 1e-3 * _lam(resume_step + new_steps)\n",
        "print(f\"[setup] LR plan (RESUMED, used): {lr_s:.2e} -> {lr_e:.2e} \"\n",
        "      f\"over {new_epochs} epochs x {spe} steps = {new_steps} steps\")\n",
        "assert 1e-4 <= lr_s <= 5e-4, (\n",
        "    f\"resumed LR start {lr_s:.2e} outside the sane band \"\n",
        "    \"(1e-4..5e-4) — STOP, re-check the LR math before launch\")\n",
        "assert lr_e < 1e-4, (\n",
        "    f\"resumed LR end {lr_e:.2e} does not decay enough — STOP\")\n",
        "print(f\"[setup] time estimate: {new_steps} steps x 0.63 s/step \"\n",
        "      f\"= {new_steps * 0.63 / 3600:.1f}h train \"\n",
        "      \"(measured v2 rate; +~0.2h setup)\")\n",
    ]
    DATASET_SOURCES = [args.pseudo_data, args.eval_data,
                       args.code_data, ckpt_data]
    MD_TEXT = (
        "# FaceBlur v3 stage 1 — teacher pseudo-labels resume\n"
        "Resume from v2 best.pt (epoch 39, mAP@0.5 0.35503) and train "
        f"{NEW_EPOCHS} more epochs (40-{epochs - 1}) on BlazeFace "
        "teacher pseudo-labels (~45k images: ~40k unlabeled OID + "
        "~3-5k street frames). Tight teacher boxes address the "
        "loose-OID-box problem. Recipe (v2 main): center-radius 1.5, "
        "ctr-weight 1.5. LR: RESUMED schedule, no reset (~2e-4 -> "
        "~2e-5 at 45k — verified sane). Expected ~2.5h on T4 at 45k "
        "images, 10 new epochs (measured v2 rate 0.63 s/step).\n"
    )
else:
    add_short = args.additions_data.split("/")[-1]
    train_short = args.train_data.split("/")[-1]
    SETUP_MID = [
        f"train_root = find_mount(\"{train_short}\", \"{args.train_data}\",\n",
        "                        \"OID train\", \"annotations.json\")\n",
        f"add_root = find_mount(\"{add_short}\", \"{args.additions_data}\",\n",
        "                      \"MIAP additions\", \"annotations.json\", "
        "\"train.json\")\n",
        f"eval_root = find_mount(\"{eval_short}\", \"{args.eval_data}\",\n",
        "                       \"WIDER val\", \"annotations.json\")\n",
        "\n",
        "# 3) load both train annotation files\n",
        "oid = load_coco(train_root, \"OID train\")\n",
        "add = load_coco(add_root, \"MIAP additions\")\n",
        "\n",
        "# 4) assemble a writable data dir\n",
        "d = \"/kaggle/working/data\"\n",
        "os.makedirs(f\"{d}/images\", exist_ok=True)\n",
        "shutil.copy(os.path.join(eval_root, \"annotations.json\"),\n",
        "            os.path.join(d, \"val.json\"))\n",
        "\n",
        "# 5) OID train images -> data/images/ (flat, bare names —\n",
        "#    the v1/v2 layout)\n",
        "n_oid = stage_images(train_root, f\"{d}/images\", \"OID train\", "
        "\"oid\")\n",
        "assert n_oid >= 39000, f\"too few OID train images: {n_oid}\"\n",
        "\n",
        "# 6) MIAP additions images -> data/images/additions/ (own\n",
        "#    subdir, so no file_name can collide with OID's bare\n",
        "#    '<oid_id>.jpg' names)\n",
        "n_add = stage_images(add_root, f\"{d}/images/additions\",\n",
        "                     \"MIAP additions\", \"additions\")\n",
        "assert n_add >= 5000, f\"too few additions images staged: {n_add}\"\n",
        "\n",
        "# 7) MERGE the two COCO files into one train.json.\n",
        "#    - additions image ids remapped (no collision with OID ids)\n",
        "#    - additions file_names prefixed 'additions/' (they live\n",
        "#      under data/images/additions/); a leading 'images/' or\n",
        "#      'additions/' in the source name is stripped first\n",
        "def add_prefix(fn):\n",
        "    fn = fn.lstrip(\"/\").replace(\"\\\\\", \"/\")\n",
        "    assert \"..\" not in fn.split(\"/\"), f\"unsafe file_name: {fn}\"\n",
        "    for p in (\"images/\", \"additions/\"):\n",
        "        if fn.startswith(p):\n",
        "            fn = fn[len(p):]\n",
        "    return \"additions/\" + fn\n",
        "\n",
        "n_oid_img, n_oid_ann = len(oid[\"images\"]), len(oid[\"annotations\"])\n",
        "n_add_img, n_add_ann = len(add[\"images\"]), len(add[\"annotations\"])\n",
        "oid_int_ids = [im[\"id\"] for im in oid[\"images\"]\n",
        "               if isinstance(im[\"id\"], int)]\n",
        "max_img_id = max(oid_int_ids) if oid_int_ids else n_oid_img\n",
        "id_map = {}\n",
        "merged_images = [dict(im) for im in oid[\"images\"]]\n",
        "for k, im in enumerate(add[\"images\"]):\n",
        "    nid = max_img_id + 1 + k\n",
        "    id_map[im[\"id\"]] = nid\n",
        "    nim = dict(im)\n",
        "    nim[\"id\"] = nid\n",
        "    nim[\"file_name\"] = add_prefix(im[\"file_name\"])\n",
        "    merged_images.append(nim)\n",
        "oid_ann_ids = [a[\"id\"] for a in oid[\"annotations\"]\n",
        "               if isinstance(a.get(\"id\"), int)]\n",
        "max_ann_id = max(oid_ann_ids) if oid_ann_ids else n_oid_ann\n",
        "merged_anns = [dict(a) for a in oid[\"annotations\"]]\n",
        "for k, a in enumerate(add[\"annotations\"]):\n",
        "    na = dict(a)\n",
        "    na[\"image_id\"] = id_map[a[\"image_id\"]]\n",
        "    if isinstance(a.get(\"id\"), int):\n",
        "        na[\"id\"] = max_ann_id + 1 + k\n",
        "    merged_anns.append(na)\n",
        "merged = {\"images\": merged_images, \"annotations\": merged_anns,\n",
        "          \"categories\": oid.get(\"categories\",\n",
        "                                 [{\"id\": 0, \"name\": \"face\"}])}\n",
        "# merged totals MUST equal the sum of the parts\n",
        "assert len(merged_images) == n_oid_img + n_add_img, \\\n",
        "    \"merged image count != sum of parts\"\n",
        "assert len(merged_anns) == n_oid_ann + n_add_ann, \\\n",
        "    \"merged box count != sum of parts\"\n",
        "fns = [im[\"file_name\"] for im in merged_images]\n",
        "assert len(set(fns)) == len(fns), \"duplicate file_name after merge\"\n",
        "with open(os.path.join(d, \"train.json\"), \"w\") as f:\n",
        "    json.dump(merged, f)\n",
        "print(f\"[setup] MERGED train.json: {len(merged_images)} images \"\n",
        "      f\"({n_oid_img} OID + {n_add_img} additions), \"\n",
        "      f\"{len(merged_anns)} boxes \"\n",
        "      f\"({n_oid_ann} OID + {n_add_ann} additions)\")\n",
        "n_train = len(merged_images)\n",
    ] + SETUP_EVAL + [
        "\n",
        "# 8) spot-check that file_names resolve under data/images/:\n",
        "#    first 100 OID + first 100 additions + 100 random (seeded)\n",
        "rng = random.Random(1234)\n",
        "sample = (merged_images[:100]\n",
        "          + merged_images[n_oid_img:n_oid_img + 100]\n",
        "          + rng.sample(merged_images, min(100, len(merged_images))))\n",
        "missing = sum(1 for im in sample\n",
        "              if not os.path.exists(\n",
        "                  os.path.join(d, \"images\", im[\"file_name\"])))\n",
        "print(f\"[setup] train spot-check: {missing}/{len(sample)} \"\n",
        "      \"sampled images missing\")\n",
        "assert missing == 0, \"train images do not resolve under data/images/\"\n",
        "with open(os.path.join(d, \"val.json\")) as f:\n",
        "    val_coco = json.load(f)\n",
        "missing_v = sum(1 for im in val_coco[\"images\"][:200]\n",
        "                if not os.path.exists(\n",
        "                    os.path.join(d, \"images\", im[\"file_name\"])))\n",
        "print(f\"[setup] val spot-check: {missing_v}/200 sampled missing\")\n",
        "assert missing_v == 0, \"val images do not resolve under data/images/\"\n",
        "print(\"[setup] data OK — ready to train\")\n",
    ]
    RESUME_BLOCK = [
        "\n",
        "# 9) STAGE-2 RESUME WIRING: copy the stage-1 best.pt into the\n",
        "#    working checkpoints dir AS checkpoint_ep<resume_epoch>.pt,\n",
        "#    so train.py's auto-resume picks it up. The resume epoch\n",
        "#    is stage 1's ACTUAL best epoch (CLI arg at build time).\n",
        f"cands = [\"/kaggle/input/{ckpt_short}\",\n",
        f"         \"/kaggle/input/datasets/{ckpt_data}\"]\n",
        "ckpt_root = next((c for c in cands if os.path.exists(\n",
        "    os.path.join(c, \"best.pt\"))), None)\n",
        f"assert ckpt_root, \"ckpt mount not found ({ckpt_short})\"\n",
        "os.makedirs(\"/kaggle/working/checkpoints\", exist_ok=True)\n",
        "ckpt_path = (\"/kaggle/working/checkpoints/\"\n",
        f"             \"checkpoint_ep{resume_epoch}.pt\")\n",
        "shutil.copy(os.path.join(ckpt_root, \"best.pt\"), ckpt_path)\n",
        "import torch\n",
        "st = torch.load(ckpt_path, map_location=\"cpu\")\n",
        "print(f\"[setup] resume ckpt: epoch {st['epoch']}, \"\n",
        "      f\"best_map {st.get('best_map')}, \"\n",
        "      f\"{os.path.getsize(ckpt_path)} B\")\n",
        f"assert st['epoch'] == {resume_epoch}, (\n",
        f"    f\"resume ckpt epoch is {{st['epoch']}}, not {resume_epoch} \"\n",
        "    \"(wrong --resume-epoch? rebuild with stage 1's best epoch)\")\n",
        "resume_step = st['scheduler_state']['last_epoch']\n",
        "print(f\"[setup] resume ckpt scheduler: step {resume_step}, \"\n",
        "      f\"LR {st['scheduler_state']['_last_lr'][0]:.2e} \"\n",
        "      \"(discarded — stage 2 uses --reset-scheduler)\")\n",
        f"print(\"[setup] resume wiring OK — train.py will resume at epoch {resume_epoch + 1}\")\n",
        "\n",
        "# 10) LR + TIME PLAN. Stage 2 uses --reset-scheduler: fresh\n",
        "#     cosine from reset_lr over the NEW epochs only (the\n",
        "#     resumed schedule would be marginal — no low-LR tail —\n",
        "#     and fragile to stage 1's best epoch; see the builder\n",
        "#     docstring).\n",
        f"EPOCHS = {epochs}\n",
        f"RESET_LR = {args.reset_lr}\n",
        f"RESUME_EPOCH = {resume_epoch}\n",
        "spe = n_train // 32  # train.py: batch 32, drop_last\n",
        "new_epochs = EPOCHS - (RESUME_EPOCH + 1)\n",
        "new_steps = spe * new_epochs\n",
        "print(f\"[setup] LR plan (RESET, used): fresh cosine \"\n",
        "      f\"{RESET_LR:.0e} -> ~0 over {new_epochs} epochs x \"\n",
        "      f\"{spe} steps = {new_steps} steps\")\n",
        "# ... and what the RESUMED schedule would have given (NOT used):\n",
        "total = spe * EPOCHS\n",
        "def _lam(step):\n",
        "    if step < 1000:\n",
        "        return (step + 1) / 1000\n",
        "    return 0.5 * (1 + math.cos(math.pi * (step - 1000) /\n",
        "                               max(total - 1000, 1)))\n",
        "print(f\"[setup] LR if resumed (NOT used): \"\n",
        "      f\"{1e-3 * _lam(resume_step + 1):.2e} -> \"\n",
        "      f\"{1e-3 * _lam(resume_step + new_steps):.2e}\")\n",
        "print(f\"[setup] time estimate: {new_steps} steps x 0.63 s/step \"\n",
        "      f\"= {new_steps * 0.63 / 3600:.1f}h train \"\n",
        "      \"(measured v2 rate; +~0.2h setup)\")\n",
    ]
    DATASET_SOURCES = [args.train_data, args.additions_data,
                       args.eval_data, args.code_data, ckpt_data]
    MD_TEXT = (
        "# FaceBlur v3 stage 2 — real-data fine-tune\n"
        "Fine-tune from the stage-1 best checkpoint "
        f"(epoch {resume_epoch}) for {NEW_EPOCHS} more epochs "
        f"({resume_epoch + 1}-{epochs - 1}) on REAL labeled data: 40k "
        "OID + MIAP additions, merged into one train.json at setup. "
        "Recipe (v2 main): center-radius 1.5, ctr-weight 1.5. LR: "
        "--reset-scheduler, fresh cosine 3e-4 -> ~0 over the new "
        "epochs. Expected ~1.6h on T4 at 60k images, 5 new epochs "
        "(measured v2 rate 0.63 s/step).\n"
    )

SETUP_PY = SETUP_HEAD + SETUP_MID + RESUME_BLOCK

# subprocess with check=True (not a `!` shell line): a `!` command's nonzero
# exit does NOT fail the notebook, so a training crash would report COMPLETE.
# The train-cell tail differs by stage (stage 2 adds --reset-scheduler).
if args.stage == 1:
    TRAIN_CELL = [
        "import subprocess, sys\n",
        "subprocess.run([sys.executable, \"train.py\",\n",
        "    \"--data-dir\", \"/kaggle/working/data\",\n",
        "    \"--ckpt-dir\", \"/kaggle/working/checkpoints\",\n",
        "    \"--demo-dir\", \"/kaggle/working/demo\",\n",
        "    \"--device\", \"cuda\", \"--no-embed\",\n",
        f"    \"--epochs\", \"{epochs}\", "
        f"\"--img-size\", \"{args.img_size}\", "
        f"\"--batch-size\", \"{args.batch_size}\",\n",
        f"    \"--lr\", \"{args.lr}\", \"--train-subset\", \"0\", "
        f"\"--val-subset\", \"{args.val_subset}\",\n",
        f"    \"--center-radius\", \"{args.center_radius}\", "
        f"\"--ctr-weight\", \"{args.ctr_weight}\"],\n",
        "    # stage 1: NO --reset-scheduler — the RESUMED schedule is\n",
        "    # sane on the ~45k pool (~2e-4 -> ~2e-5; verified range\n",
        "    # 1.2e-04..3.4e-04 start, 6e-06..5e-05 end)\n",
        "    cwd=\"/kaggle/working\", check=True)\n",
    ]
else:
    TRAIN_CELL = [
        "import subprocess, sys\n",
        "subprocess.run([sys.executable, \"train.py\",\n",
        "    \"--data-dir\", \"/kaggle/working/data\",\n",
        "    \"--ckpt-dir\", \"/kaggle/working/checkpoints\",\n",
        "    \"--demo-dir\", \"/kaggle/working/demo\",\n",
        "    \"--device\", \"cuda\", \"--no-embed\",\n",
        f"    \"--epochs\", \"{epochs}\", "
        f"\"--img-size\", \"{args.img_size}\", "
        f"\"--batch-size\", \"{args.batch_size}\",\n",
        f"    \"--lr\", \"{args.lr}\", \"--train-subset\", \"0\", "
        f"\"--val-subset\", \"{args.val_subset}\",\n",
        f"    \"--center-radius\", \"{args.center_radius}\", "
        f"\"--ctr-weight\", \"{args.ctr_weight}\",\n",
        "    # stage 2: fresh cosine from reset-lr over the NEW epochs\n",
        "    # only (the resumed schedule would be marginal — no\n",
        "    # low-LR tail — and fragile to stage 1's best epoch;\n",
        "    # see the builder docstring)\n",
        f"    \"--reset-scheduler\", \"--reset-lr\", \"{args.reset_lr}\"],\n",
        "    cwd=\"/kaggle/working\", check=True)\n",
    ]

SUMMARY_CELL = [
    "!ls -lh /kaggle/working/checkpoints/ && echo '--- history ---' && "
    "cat /kaggle/working/checkpoints/history.json && echo '--- demo ---' "
    "&& ls -lh /kaggle/working/demo/\n",
]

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
print(f"stage {args.stage}: resume epoch {resume_epoch}, total epochs "
      f"{epochs} = {NEW_EPOCHS} new "
      f"({resume_epoch + 1}-{epochs - 1})")
print(f"dataset slugs: {', '.join(DATASET_SOURCES)}")
if "FACEBLUR" in " ".join(DATASET_SOURCES):
    print("WARNING: a dataset slug is still a PLACEHOLDER — regenerate "
          "with the real slug before `kaggle kernels push`.")
if args.stage == 2 and args.resume_epoch is None:
    print("WARNING: --resume-epoch defaulted to 49 — CONFIRM stage 1's "
          "actual best epoch and rebuild if it differs.")
