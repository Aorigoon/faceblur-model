#!/usr/bin/env python3
"""End-to-end test of the v4 setup cell (cell 2 of
kaggle/train-v4/train.ipynb) on FAKE mounts — the v3 pattern.

Fake mounts under /tmp/fb-v4-test/:
  faceblur-oid-face-train:     images/ dir, 40,000 empty jpgs
                               (symlink layout)
  faceblur-v3-data-additions:  single images.zip, 20,000 empty jpgs
                               (single-zip layout)
  faceblur-v4-person-upper-labels: train.json 58k (39k OID bare +
                               19k additions, half bare / half
                               'additions/'-prefixed) + val.json 2k
                               (1k OID + 1k additions, mixed styles)
  faceblur-v2-ckpt:            fake best.pt (ep39, best_map 0.35503,
                               scheduler step 50000)
  faceblur-code:               the NEW code/train.py + model.py

The cell's /kaggle/input + /kaggle/working paths are remapped to the
test roots; everything else runs verbatim (count asserts, full
file-resolution check, duplicate + leakage asserts, spot-checks,
resume wiring asserts, LR/time plan).

CPU-only. Needs torch (for the fake ckpt + the cell's torch.load):
  ~/workspace/bg-removal-venv/bin/python test_v4_setup_cell.py
"""
import json
import os
import shutil
import sys
import zipfile

ROOT = "/tmp/fb-v4-test"
INPUT = os.path.join(ROOT, "input")
WORK = os.path.join(ROOT, "working")
PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def build_fake_mounts():
    shutil.rmtree(ROOT, ignore_errors=True)
    # --- OID train: images/ dir, 40,000 empty jpgs ---
    oid_dir = os.path.join(INPUT, "faceblur-oid-face-train", "images")
    os.makedirs(oid_dir)
    for i in range(40000):
        open(os.path.join(oid_dir, f"oid{i:05d}.jpg"), "w").close()
    with open(os.path.join(INPUT, "faceblur-oid-face-train",
                           "annotations.json"), "w") as f:
        json.dump({"images": [], "annotations": []}, f)
    # --- additions: single images.zip, 20,000 empty jpgs ---
    add_dir = os.path.join(INPUT, "faceblur-v3-data-additions")
    os.makedirs(add_dir)
    with zipfile.ZipFile(os.path.join(add_dir, "images.zip"), "w") as z:
        for i in range(20000):
            z.writestr(f"add{i:05d}.jpg", b"")
    with open(os.path.join(add_dir, "annotations.json"), "w") as f:
        json.dump({"images": [], "annotations": []}, f)
    # --- v4 labels: train 58k + val 2k, mixed file_name styles ---
    lab_dir = os.path.join(INPUT, "faceblur-v4-person-upper-labels")
    os.makedirs(lab_dir)

    def entry(img_id, fn):
        return {"id": img_id, "file_name": fn, "width": 640,
                "height": 480}

    def ann(ann_id, img_id):
        # upper-part-ish box: top ~35% of a person box
        return {"id": ann_id, "image_id": img_id,
                "bbox": [100, 20, 160, 140], "category_id": 0,
                "iscrowd": 0}

    train_images, train_anns = [], []
    aid = 0
    for i in range(39000):  # OID, bare names
        train_images.append(entry(i, f"oid{i:05d}.jpg"))
        train_anns.append(ann(aid, i)); aid += 1
    for k in range(19000):  # additions: half bare, half prefixed
        img_id = 39000 + k
        fn = (f"add{k:05d}.jpg" if k % 2 == 0
              else f"additions/add{k:05d}.jpg")
        train_images.append(entry(img_id, fn))
        train_anns.append(ann(aid, img_id)); aid += 1
    val_images, val_anns = [], []
    for i in range(1000):  # OID tail, bare names
        img_id = 100000 + i
        val_images.append(entry(img_id, f"oid{39000 + i:05d}.jpg"))
        val_anns.append(ann(aid, img_id)); aid += 1
    for k in range(1000):  # additions tail, mixed styles
        img_id = 101000 + k
        fn = (f"add{19000 + k:05d}.jpg" if k % 2 == 0
              else f"additions/add{19000 + k:05d}.jpg")
        val_images.append(entry(img_id, fn))
        val_anns.append(ann(aid, img_id)); aid += 1
    with open(os.path.join(lab_dir, "train.json"), "w") as f:
        json.dump({"images": train_images, "annotations": train_anns,
                   "categories": [{"id": 0, "name": "person-upper"}]}, f)
    with open(os.path.join(lab_dir, "val.json"), "w") as f:
        json.dump({"images": val_images, "annotations": val_anns,
                   "categories": [{"id": 0, "name": "person-upper"}]}, f)
    # --- v2 ckpt: fake best.pt ---
    import torch
    ckpt_dir = os.path.join(INPUT, "faceblur-v2-ckpt")
    os.makedirs(ckpt_dir)
    torch.save({
        "epoch": 39,
        "model_state": {"dummy": torch.zeros(3)},
        "optimizer_state": {},
        "scheduler_state": {"last_epoch": 50000,
                            "_last_lr": [6.92e-05]},
        "best_map": 0.35503,
        "with_embed": False,
    }, os.path.join(ckpt_dir, "best.pt"))
    # --- code: the NEW v4 train.py + model.py ---
    code_dir = os.path.join(INPUT, "faceblur-code")
    os.makedirs(code_dir)
    shutil.copy(os.path.join(PROJ, "code", "train.py"),
                os.path.join(code_dir, "train.py"))
    shutil.copy(os.path.join(PROJ, "code", "model.py"),
                os.path.join(code_dir, "model.py"))
    print(f"fake mounts built under {INPUT}")


def run_setup_cell():
    with open(os.path.join(PROJ, "kaggle", "train-v4",
                           "train.ipynb")) as f:
        nb = json.load(f)
    src = "".join(nb["cells"][2]["source"])
    assert "/kaggle/input" in src and "/kaggle/working" in src
    src = src.replace("/kaggle/input", INPUT).replace("/kaggle/working",
                                                      WORK)
    os.makedirs(WORK, exist_ok=True)
    g = {"__name__": "__main__"}
    exec(compile(src, "v4-setup-cell", "exec"), g)
    return g


def verify():
    # data/train.json + val.json written, counts + normalization right
    with open(os.path.join(WORK, "data", "train.json")) as f:
        tr = json.load(f)
    with open(os.path.join(WORK, "data", "val.json")) as f:
        va = json.load(f)
    assert len(tr["images"]) == 58000, len(tr["images"])
    assert len(va["images"]) == 2000, len(va["images"])
    assert len(tr["annotations"]) == 58000
    assert len(va["annotations"]) == 2000
    # every additions file_name must be 'additions/'-prefixed now
    add_tr = [im for im in tr["images"]
              if im["file_name"].startswith("additions/")]
    assert len(add_tr) == 19000, len(add_tr)
    add_va = [im for im in va["images"]
              if im["file_name"].startswith("additions/")]
    assert len(add_va) == 1000, len(add_va)
    # bare additions names must be gone (all rewritten or already
    # prefixed); OID names stay bare
    assert not [im for im in tr["images"]
                if im["file_name"].startswith("add")
                and not im["file_name"].startswith("additions/")], \
        "bare additions name survived normalization"
    assert sum(1 for im in tr["images"]
               if im["file_name"].startswith("oid")) == 39000
    # resume wiring: checkpoint_ep39.pt copied
    ckpt = os.path.join(WORK, "checkpoints", "checkpoint_ep39.pt")
    assert os.path.exists(ckpt), "checkpoint_ep39.pt not copied"
    print("VERIFY: train.json 58000 imgs / 58000 boxes, "
          "val.json 2000 / 2000")
    print("VERIFY: 19000 train + 1000 val additions file_names "
          "additions/-prefixed, 0 bare leftovers")
    print("VERIFY: checkpoint_ep39.pt present")


def main():
    build_fake_mounts()
    print("=== running v4 setup cell verbatim (paths remapped) ===")
    run_setup_cell()
    print("=== verifying outputs ===")
    verify()
    print("SETUP CELL TEST PASSED")


if __name__ == "__main__":
    main()
