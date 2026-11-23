#!/usr/bin/env python3
"""Dummy-verify train.py --reset-best-map (v4).

Builds a fake checkpoint at epoch 39 with best_map 0.9 (higher than
any plausible new-target val mAP), resumes dummy training to epoch 48
(8 new epochs, evals at 44 and 47), with evaluate_map monkeypatched
to return 0.42 then 0.30.

  WITH    --reset-best-map: bar restarts at 0 -> best.pt MUST be
          saved at the first eval (best_map 0.42).
  WITHOUT (control): bar stays 0.9 -> best.pt must NOT be saved
          (this is the v3-stage-1 failure mode).

CPU-only, no data files. Run with a torch venv, e.g.:
  ~/workspace/bg-removal-venv/bin/python test_reset_best_map.py
"""
import io
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "code"))
import torch  # noqa: E402

import train as T  # noqa: E402
from model import FaceBlurNet  # noqa: E402


def make_fake_ckpt(path):
    """A resume-able checkpoint: real model/opt/scheduler state dicts,
    epoch 39, best_map 0.9 (the trap value)."""
    model = FaceBlurNet(with_embed=False)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
    state = {
        "epoch": 39,
        "model_state": model.state_dict(),
        "optimizer_state": opt.state_dict(),
        "scheduler_state": sched.state_dict(),
        "best_map": 0.9,
        "with_embed": False,
        "cfg": dict(T.CFG),
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(state, path)


def run_once(reset_best_map):
    tmp = tempfile.mkdtemp(prefix="fb-v4-reset-")
    ckpt_dir = os.path.join(tmp, "checkpoints")
    make_fake_ckpt(os.path.join(ckpt_dir, "checkpoint_ep39.pt"))

    cfg = dict(T.CFG)
    cfg.update(
        ckpt_dir=ckpt_dir, demo_dir=os.path.join(tmp, "demo"),
        epochs=48, img_size=128, batch_size=2, train_subset=8,
        val_subset=4, device="cpu", allow_cpu=True, seed=42,
        reset_best_map=reset_best_map, reset_scheduler=False,
        resume=True, save_every=2, num_workers=0,
    )
    train_index = T.build_dummy_index(8, 128, seed=0)
    val_index = T.build_dummy_index(4, 128, seed=1)
    train_loader, val_loader = T.build_loaders(cfg, train_index,
                                                val_index, dummy=True)

    calls = []

    def fake_eval(model, loader, device, cfg_):
        # First eval 0.42, second 0.30 — both below the 0.9 trap bar,
        # both above the reset bar of 0.
        val = 0.42 if len(calls) == 0 else 0.30
        calls.append(val)
        return val

    real_eval = T.evaluate_map
    T.evaluate_map = fake_eval
    buf = io.StringIO()
    old_stdout = sys.stdout
    sys.stdout = buf
    try:
        T.train(cfg, train_loader, val_loader)
    finally:
        sys.stdout = old_stdout
        T.evaluate_map = real_eval
    log = buf.getvalue()

    best_path = os.path.join(ckpt_dir, "best.pt")
    result = {
        "reset": reset_best_map,
        "evals": calls,
        "best_exists": os.path.exists(best_path),
        "best_map": (torch.load(best_path, map_location="cpu")
                     .get("best_map") if os.path.exists(best_path)
                     else None),
        "best_epoch": (torch.load(best_path, map_location="cpu")
                       .get("epoch") if os.path.exists(best_path)
                       else None),
        "final_exists": os.path.exists(os.path.join(ckpt_dir,
                                                     "final.pt")),
        "reset_line": "BEST-MAP RESET" in log,
        "resumed_line": [ln for ln in log.splitlines()
                         if "resumed at epoch" in ln],
        "log": log,
    }
    shutil.rmtree(tmp, ignore_errors=True)
    return result


def main():
    print("=== WITH --reset-best-map ===")
    r1 = run_once(True)
    print(f"evals (mocked): {r1['evals']}")
    print(f"BEST-MAP RESET line printed: {r1['reset_line']}")
    print(f"resumed line: {r1['resumed_line']}")
    print(f"best.pt exists: {r1['best_exists']}, "
          f"best_map: {r1['best_map']}, epoch: {r1['best_epoch']}")
    print(f"final.pt exists: {r1['final_exists']}")
    assert r1["evals"] == [0.42, 0.30], "expected evals at ep44 + ep47"
    assert r1["reset_line"], "RESET log line missing"
    assert r1["best_exists"], "best.pt NOT saved with reset — FAIL"
    assert r1["best_map"] == 0.42, "best.pt best_map should be 0.42"
    assert r1["best_epoch"] == 44, "best.pt should be from ep44"
    assert r1["final_exists"], "final.pt missing"
    print("PASS: reset restarts the bar at 0, best.pt saves on first "
          "val improvement\n")

    print("=== WITHOUT --reset-best-map (control) ===")
    r0 = run_once(False)
    print(f"evals (mocked): {r0['evals']}")
    print(f"BEST-MAP RESET line printed: {r0['reset_line']}")
    print(f"resumed line: {r0['resumed_line']}")
    print(f"best.pt exists: {r0['best_exists']}")
    print(f"final.pt exists: {r0['final_exists']}")
    assert not r0["reset_line"], "RESET line must not print w/o flag"
    assert not r0["best_exists"], \
        "best.pt saved WITHOUT reset — the 0.9 bar did not hold"
    assert r0["final_exists"], "final.pt missing in control"
    print("PASS: control reproduces the v3-stage-1 failure (no best.pt "
          "under the old bar)\n")

    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
