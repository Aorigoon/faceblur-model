#!/usr/bin/env python3
"""End-to-end test of the UPDATED v4 setup cell (cell 2 of
kaggle/train-v4/train.ipynb) on FAKE mounts — three image datasets
+ REAL v4 labels (full train.json 58,739 + val.json 2,000, copied
verbatim from data/v4-final/).

Fake mounts under /tmp/fb-v4-test-update/:
  faceblur-oid-face-train:     images/ dir, 40,000 empty jpgs
                               (6,817 real oid names + fillers)
  faceblur-v3-data-additions:  single images.zip, 20,000 empty jpgs
                               (18,600 real miap names + fillers)
  faceblur-v4-person-images:   images.zip SPLIT INTO 4 PARTS
                               (35,322 real miap_new names) +
                               image_list.txt + a new_labels.json
                               DECOY (must be ignored)
  faceblur-v4-person-upper-labels: REAL train.json + val.json
  faceblur-v2-ckpt:            fake best.pt (ep39, best_map 0.35503,
                               scheduler step 50000)
  faceblur-code:               the v4 code/train.py + model.py

The cell's /kaggle/input + /kaggle/working paths are remapped to the
test roots; everything else runs verbatim (count asserts, FULL
source-routed file-resolution check, duplicate + leakage asserts,
spot-checks, resume wiring asserts, LR/time plan).

NEGATIVE TEST (wrong-mount routing): a second run rebuilds the
mounts with ONE miap_new file REMOVED from the new-mount zip and
planted in the OID images/ dir instead. The cell MUST FAIL with the
SOURCE-mount missing assert — proving an image resolves ONLY via
its source mount (no cross-mount fallback).

CPU-only. Needs torch (for the fake ckpt + the cell's torch.load):
  ~/workspace/bg-removal-venv/bin/python test_v4_setup_cell_update.py
"""
import contextlib
import io
import json
import os
import shutil
import sys
import zipfile

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = "/tmp/fb-v4-test-update"
TRAP_ROOT = "/tmp/fb-v4-test-trap"

# Real v4 labels (verified: train 58,739/269,761, val 2,000/9,024)
LABELS_DIR = os.path.join(PROJ, "data", "v4-final")

# Expected source counts (measured from the real labels)
EXPECT = {
    "train": {"oid": 6593, "miap": 17987, "miap_new": 34159},
    "val": {"oid": 224, "miap": 613, "miap_new": 1163},
}
TRAP_FILE = "000037c2dd414b46.jpg"  # real miap_new train image


def load_real_labels():
    with open(os.path.join(LABELS_DIR, "train.json")) as f:
        tr = json.load(f)
    with open(os.path.join(LABELS_DIR, "val.json")) as f:
        va = json.load(f)
    assert len(tr["images"]) == 58739, len(tr["images"])
    assert len(tr["annotations"]) == 269761, len(tr["annotations"])
    assert len(va["images"]) == 2000, len(va["images"])
    assert len(va["annotations"]) == 9024, len(va["annotations"])
    return tr, va


def names_by_source(tr, va):
    by_src = {"oid": set(), "miap": set(), "miap_new": set()}
    for coco in (tr, va):
        for im in coco["images"]:
            by_src[im["source"]].add(im["file_name"])
    return by_src


def build_fake_mounts(root, trap=False):
    shutil.rmtree(root, ignore_errors=True)
    inp = os.path.join(root, "input")
    tr, va = load_real_labels()
    by_src = names_by_source(tr, va)
    print(f"real labels: oid {len(by_src['oid'])} / miap "
          f"{len(by_src['miap'])} / miap_new {len(by_src['miap_new'])} "
          f"unique file_names")
    assert len(by_src["oid"]) == 6817
    assert len(by_src["miap"]) == 18600
    assert len(by_src["miap_new"]) == 35322
    assert TRAP_FILE in by_src["miap_new"]

    # --- OID train: images/ dir, 40,000 empty jpgs ---
    oid_dir = os.path.join(inp, "faceblur-oid-face-train", "images")
    os.makedirs(oid_dir)
    for fn in sorted(by_src["oid"]):
        open(os.path.join(oid_dir, fn), "w").close()
    n_filler = 40000 - len(by_src["oid"])
    for i in range(n_filler):
        open(os.path.join(oid_dir, f"filler_oid{i:05d}.jpg"), "w").close()
    if trap:
        # WRONG-MOUNT DECOY: the trapped miap_new file lives here
        # (flat OID dir) but NOT in its source mount.
        open(os.path.join(oid_dir, TRAP_FILE), "w").close()
        print(f"trap: planted {TRAP_FILE} in the OID mount (wrong mount)")
    with open(os.path.join(inp, "faceblur-oid-face-train",
                           "annotations.json"), "w") as f:
        json.dump({"images": [], "annotations": []}, f)

    # --- additions: single images.zip, 20,000 empty jpgs ---
    add_dir = os.path.join(inp, "faceblur-v3-data-additions")
    os.makedirs(add_dir)
    with zipfile.ZipFile(os.path.join(add_dir, "images.zip"), "w") as z:
        for fn in sorted(by_src["miap"]):
            z.writestr(fn, b"")
        for i in range(20000 - len(by_src["miap"])):
            z.writestr(f"filler_add{i:05d}.jpg", b"")
    with open(os.path.join(add_dir, "annotations.json"), "w") as f:
        json.dump({"images": [], "annotations": []}, f)

    # --- fresh MIAP: images.zip SPLIT INTO 4 PARTS ---
    new_dir = os.path.join(inp, "faceblur-v4-person-images")
    os.makedirs(new_dir)
    new_names = sorted(by_src["miap_new"])
    if trap:
        new_names = [fn for fn in new_names if fn != TRAP_FILE]
        assert len(new_names) == 35321
    zip_path = os.path.join(new_dir, "images.zip")
    with zipfile.ZipFile(zip_path, "w") as z:
        for fn in new_names:
            z.writestr(fn, b"")
    with open(zip_path, "rb") as f:
        blob = f.read()
    os.remove(zip_path)
    n_parts = 4
    part_size = (len(blob) + n_parts - 1) // n_parts
    for p in range(n_parts):
        chunk = blob[p * part_size:(p + 1) * part_size]
        with open(os.path.join(new_dir, f"images.zip.part{p:02d}"),
                  "wb") as f:
            f.write(chunk)
    with open(os.path.join(new_dir, "image_list.txt"), "w") as f:
        f.write("\n".join(n.rsplit(".", 1)[0] for n in new_names))
    # DECOY new_labels.json: garbage counts — if the cell ever read
    # it as labels, the count asserts would fail. It must be ignored.
    with open(os.path.join(new_dir, "new_labels.json"), "w") as f:
        json.dump({"decoy": True, "images": [], "annotations": []}, f)
    print(f"fresh MIAP mount: {len(new_names)} names in 4 zip parts "
          f"({len(blob)} B total) + new_labels.json decoy")

    # --- v4 labels: REAL train.json + val.json, verbatim ---
    lab_dir = os.path.join(inp, "faceblur-v4-person-upper-labels")
    os.makedirs(lab_dir)
    shutil.copy(os.path.join(LABELS_DIR, "train.json"),
                os.path.join(lab_dir, "train.json"))
    shutil.copy(os.path.join(LABELS_DIR, "val.json"),
                os.path.join(lab_dir, "val.json"))

    # --- v2 ckpt: fake best.pt ---
    import torch
    ckpt_dir = os.path.join(inp, "faceblur-v2-ckpt")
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
    # --- code: the v4 train.py + model.py ---
    code_dir = os.path.join(inp, "faceblur-code")
    os.makedirs(code_dir)
    shutil.copy(os.path.join(PROJ, "code", "train.py"),
                os.path.join(code_dir, "train.py"))
    shutil.copy(os.path.join(PROJ, "code", "model.py"),
                os.path.join(code_dir, "model.py"))
    print(f"fake mounts built under {inp} (trap={trap})")


def run_setup_cell(root):
    inp = os.path.join(root, "input")
    work = os.path.join(root, "working")
    with open(os.path.join(PROJ, "kaggle", "train-v4",
                           "train.ipynb")) as f:
        nb = json.load(f)
    src = "".join(nb["cells"][2]["source"])
    assert "/kaggle/input" in src and "/kaggle/working" in src
    src = src.replace("/kaggle/input", inp).replace("/kaggle/working",
                                                    work)
    os.makedirs(work, exist_ok=True)
    g = {"__name__": "__main__"}
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(compile(src, "v4-setup-cell", "exec"), g)
    return buf.getvalue()


def verify_happy(log, root):
    work = os.path.join(root, "working")
    # --- cell log lines ---
    for needle in (
        "reassembling 4 fresh MIAP parts",
        "staged 40000 OID train images",
        "staged 20000 MIAP additions images",
        "staged 35322 fresh MIAP images",
        "[setup] train: source counts {'oid': 6593, 'miap': 17987, "
        "'miap_new': 34159}; 0 missing",
        "[setup] val: source counts {'oid': 224, 'miap': 613, "
        "'miap_new': 1163}; 0 missing",
        "train/val disjoint: 58739 train + 2000 val file_names, "
        "0 overlap",
        "train spot-check: 0/300 sampled images missing",
        "val spot-check: 0/300 sampled images missing",
        "[setup] resume wiring OK",
        "[setup] val evals (best.pt chances) at epochs: [44, 47]",
        "14680 steps x 0.63 s/step = 2.57h train",
    ):
        assert needle in log, f"missing log line: {needle!r}"
    print("LOG: all expected lines present (4-part reassembly, "
          "staged 40000/20000/35322, source counts, 0 missing, "
          "evals [44, 47], 2.57h)")
    # --- output files ---
    with open(os.path.join(work, "data", "train.json")) as f:
        tr = json.load(f)
    with open(os.path.join(work, "data", "val.json")) as f:
        va = json.load(f)
    assert len(tr["images"]) == 58739, len(tr["images"])
    assert len(tr["annotations"]) == 269761, len(tr["annotations"])
    assert len(va["images"]) == 2000, len(va["images"])
    assert len(va["annotations"]) == 9024, len(va["annotations"])
    # source routing: rewritten file_names must match source dirs
    for coco, expect in ((tr, EXPECT["train"]), (va, EXPECT["val"])):
        bare = sum(1 for im in coco["images"]
                   if "/" not in im["file_name"])
        add = sum(1 for im in coco["images"]
                  if im["file_name"].startswith("additions/"))
        new = sum(1 for im in coco["images"]
                  if im["file_name"].startswith("miap_new/"))
        assert bare == expect["oid"], (bare, expect["oid"])
        assert add == expect["miap"], (add, expect["miap"])
        assert new == expect["miap_new"], (new, expect["miap_new"])
        # every rewritten name must agree with its source field
        for im in coco["images"]:
            fn = im["file_name"]
            if im["source"] == "oid":
                assert "/" not in fn, fn
            elif im["source"] == "miap":
                assert fn.startswith("additions/"), fn
            else:
                assert fn.startswith("miap_new/"), fn
    ckpt = os.path.join(work, "checkpoints", "checkpoint_ep39.pt")
    assert os.path.exists(ckpt), "checkpoint_ep39.pt not copied"
    print("VERIFY: train.json 58739 imgs / 269761 boxes, "
          "val.json 2000 / 9024")
    print("VERIFY: file_names routed by source — train bare 6593 / "
          "additions/ 17987 / miap_new/ 34159; val 224 / 613 / 1163")
    print("VERIFY: checkpoint_ep39.pt present")


def main():
    print("=== HAPPY PATH: full real labels, 3 image mounts ===")
    build_fake_mounts(ROOT, trap=False)
    print("=== running updated v4 setup cell verbatim "
          "(paths remapped) ===")
    log = run_setup_cell(ROOT)
    print(log)
    print("=== verifying outputs ===")
    verify_happy(log, ROOT)
    print("HAPPY PATH PASSED")
    # free the ~90 MB work dump before building the trap root
    # (/tmp is a 512 MB tmpfs)
    shutil.rmtree(os.path.join(ROOT, "working"), ignore_errors=True)

    print()
    print("=== NEGATIVE TEST: wrong-mount decoy ===")
    print(f"{TRAP_FILE} (source=miap_new) removed from the "
          "miap_new zip, planted in the OID mount instead — the "
          "cell must FAIL (no cross-mount fallback).")
    build_fake_mounts(TRAP_ROOT, trap=True)
    try:
        log2 = run_setup_cell(TRAP_ROOT)
    except AssertionError as e:
        msg = str(e)
        print(f"cell failed as expected: {msg[:300]}")
        assert "do not resolve under their SOURCE mount" in msg, msg
        assert TRAP_FILE in msg, msg
        print("NEGATIVE TEST PASSED: wrong-mount file correctly "
              "reported MISSING (strict source routing proven)")
    else:
        raise SystemExit("NEGATIVE TEST FAILED: cell passed despite "
                         "the trapped file being in the wrong mount!")
    print()
    print("SETUP CELL UPDATE TEST PASSED")
    shutil.rmtree(ROOT, ignore_errors=True)
    shutil.rmtree(TRAP_ROOT, ignore_errors=True)
    print("test roots cleaned up")


if __name__ == "__main__":
    main()
