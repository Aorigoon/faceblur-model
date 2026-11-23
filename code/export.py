#!/usr/bin/env python3
"""
Export a FaceBlurNet checkpoint to ONNX and TFLite INT8.

ONNX (always available here):
    python export.py --ckpt checkpoints/best.pt --out ../exports/ \
        --img-size 384
    -> faceblur.onnx (opset 13, dynamic batch), verified by loading it
       with onnx.checker and running it with onnxruntime.

TFLite INT8 (needs TensorFlow + onnx2tf — NOT installed on this VM):
    python export.py --ckpt checkpoints/best.pt --out ../exports/ \
        --tflite --calib-dir /path/to/sample/images
    If tensorflow/onnx2tf is missing this FAILS LOUDLY with install
    instructions instead of faking a file. Run it on Kaggle (pip
    install onnx2tf pulls tensorflow) or any machine with TF.

What is exported: the RAW head outputs (cls/reg/ctr maps per FPN
level + the 128-d embedding map when the checkpoint has an embed
head). Decode + NMS happen on-device (see ARCHITECTURE.md) — putting
NMS inside the graph breaks TFLite conversion, and the app already
needs the raw maps for the tracker (tracker.py).

Calibration for INT8: --calib-dir with ~100-500 representative face
images (any .jpg/.png), stacked into one NHWC .npy and passed to
onnx2tf 2.x via `-cind input <npy> <mean> <std>` (mean 0 / std 1 =
identity, the model takes raw [0,1] input). Without it, onnx2tf
calibrates on 20 built-in MS-COCO images and INT8 accuracy may suffer.
There is NO `-ot` or `--calib_ds` option in onnx2tf 2.x — do not add
them back (v2 kernel failed on exactly that).
"""

import argparse
import os
import sys

import numpy as np

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import FaceBlurNet  # noqa: E402


class ExportWrapper(torch.nn.Module):
    """Flattens FaceBlurNet's outputs into one named tuple for ONNX."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        cls, reg, ctr, emb = self.model(x)
        outs = tuple(cls) + tuple(reg) + tuple(ctr)
        if emb is not None:
            outs = outs + (emb,)
        return outs


def output_names(with_embed):
    names = []
    for kind in ("cls", "reg", "ctr"):
        for lvl in ("p3", "p4", "p5"):
            names.append(f"{kind}_{lvl}")
    if with_embed:
        names.append("emb_p3")
    return names


def load_model(ckpt_path, device="cpu"):
    state = torch.load(ckpt_path, map_location=device)
    with_embed = state.get("with_embed", False)
    model = FaceBlurNet(with_embed=with_embed)
    model.load_state_dict(state["model_state"])
    model.eval()
    print(f"[export] loaded {ckpt_path} (epoch {state.get('epoch')}, "
          f"with_embed={with_embed})")
    return model, with_embed


def export_onnx(model, with_embed, out_path, img_size, opset=13):
    wrapper = ExportWrapper(model).eval()
    dummy = torch.randn(1, 3, img_size, img_size)
    names = output_names(with_embed)
    dynamic = {"input": {0: "batch"}}
    for n in names:
        dynamic[n] = {0: "batch"}
    # dynamo=False (legacy TorchScript exporter) on purpose: the dynamo
    # exporter IGNORES opset_version (it wrote opset 18 and swallowed
    # the downgrade failure) and decomposes BatchNorm into
    # InstanceNorm+Mul+Add + Reshape/Shape spam (245 nodes), which
    # breaks onnx2tf twice over (flatbuffer_direct rejects the FILL it
    # derives; tf_converter's Add-merge hits a shape mismatch). The
    # legacy exporter honours opset 13 and keeps BatchNormalization
    # nodes, which onnx2tf handles routinely.
    torch.onnx.export(
        wrapper, dummy, out_path,
        input_names=["input"], output_names=names,
        dynamic_axes=dynamic, opset_version=opset,
        do_constant_folding=True, dynamo=False)
    size_mb = os.path.getsize(out_path) / 1e6
    print(f"[export] ONNX written: {out_path} ({size_mb:.2f} MB, "
          f"opset {opset}, dynamic batch)")
    return out_path


def check_onnx(onnx_path, torch_model, img_size):
    """Load with onnx.checker + run with onnxruntime, compare vs torch."""
    import onnx
    import onnxruntime as ort

    m = onnx.load(onnx_path)
    onnx.checker.check_model(m)
    print("[check] onnx.checker: OK")

    torch.manual_seed(0)
    x = torch.randn(1, 3, img_size, img_size)
    with torch.no_grad():
        ref = ExportWrapper(torch_model).eval()(x)
    sess = ort.InferenceSession(onnx_path,
                                providers=["CPUExecutionProvider"])
    got = sess.run(None, {"input": x.numpy()})
    assert len(got) == len(ref), "output count mismatch"
    max_diff = 0.0
    for r, g in zip(ref, got):
        max_diff = max(max_diff, float(np.abs(r.numpy() - g).max()))
    print(f"[check] onnxruntime: {len(got)} outputs, "
          f"max |torch - onnx| = {max_diff:.2e}")
    if max_diff > 1e-3:
        print("[check] WARNING: outputs differ more than 1e-3 — "
              "investigate before shipping")
    return max_diff


def calibration_npy(calib_dir, img_size, n=200):
    """Stack n calibration images into ONE NHWC float32 array.

    onnx2tf 2.x takes calibration data via `-cind <input> <npy> <mean>
    <std>`: a single .npy in TF (NHWC) order, values in [0, 1], first
    dim = number of calibration samples. Our model has no input
    normalisation (train preprocessing is /255 only), so mean=0/std=1
    (identity) is passed by the caller.
    """
    from PIL import Image

    files = []
    for root, _, names in os.walk(calib_dir, followlinks=True):
        for name in names:
            if name.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                files.append(os.path.join(root, name))
    files.sort()
    files = files[:n]
    if not files:
        raise RuntimeError(f"[tflite] no images found under {calib_dir}")
    print(f"[tflite] calibration: {len(files)} images from {calib_dir}")
    arr = np.zeros((len(files), img_size, img_size, 3), dtype=np.float32)
    for i, f in enumerate(files):
        img = Image.open(f).convert("RGB").resize(
            (img_size, img_size), Image.BILINEAR)
        arr[i] = np.asarray(img, dtype=np.float32) / 255.0
    return arr


def export_tflite(onnx_path, tflite_path, img_size, calib_dir=None):
    """ONNX -> TFLite INT8 via onnx2tf (needs tensorflow installed).

    Raises a clear error (no fake file) when the toolchain is missing.

    onnx2tf 2.x CLI (verified against the 2.3.0 docs): there is NO
    `-ot` option (TFLite output is default) and NO `--calib_ds`
    option — calibration goes through `-cind <input_op> <npy> <mean>
    <std>`. `-b 1` fixes the dynamic batch to 1 (the phone runs
    batch 1). Output is `<stem>_integer_quant.tflite` (INT8 in/out).
    """
    try:
        import onnx2tf  # noqa: F401
        import tensorflow  # noqa: F401
    except ImportError as e:
        raise RuntimeError(
            "[tflite] CANNOT convert on this machine: "
            f"{e}. TFLite INT8 conversion needs TensorFlow + onnx2tf, "
            "which are not installed here (TensorFlow is ~500 MB and "
            "this VM is RAM-tight). Run this step on Kaggle or any "
            "machine with TF:\n"
            "    pip install onnx2tf\n"
            "    python export.py --ckpt <ckpt> --out <dir> --tflite "
            "--calib-dir <sample images>\n"
            "Nothing was written — no fake .tflite file was created.")
    import subprocess
    import tempfile

    # onnx2tf CLI: full-integer quantisation, INT8 in/out.
    # `-tb tf_converter` forces the legacy TF-graph path on onnx2tf
    # 2.x: 2.x defaults to the experimental flatbuffer_direct fast
    # path, whose strict full-integer quantiser REJECTS this graph
    # (FILL op — v3 kernel failed on exactly that). The TF converter
    # path handles it. onnx2tf 1.x has no `-tb` flag (it IS the TF
    # path), so the flag is added only for 2.x.
    import importlib.metadata
    o2tf_major = int(importlib.metadata.version("onnx2tf")
                     .split(".")[0])
    out_dir = os.path.dirname(os.path.abspath(tflite_path))
    cmd = [
        sys.executable, "-m", "onnx2tf",
        "-i", onnx_path,
        "-o", out_dir,
        "-b", "1",
    ]
    if o2tf_major >= 2:
        cmd += ["-tb", "tf_converter"]
    cmd += [
        "--quant_type", "per-channel",
        "--output_integer_quantized_tflite",
    ]
    if calib_dir:
        arr = calibration_npy(calib_dir, img_size)
        npy_path = os.path.join(tempfile.mkdtemp(prefix="fb_calib_"),
                                "calib.npy")
        np.save(npy_path, arr)
        # Mean 0 / std 1 = identity: the model takes raw [0,1] input.
        # Flag name differs by version: -cind in 2.x, -qcind in 1.x
        # (v6 kernel: 1.5.25 rejected -cind as unrecognized).
        cind_flag = "-cind" if o2tf_major >= 2 else "-qcind"
        cmd += [cind_flag, "input", npy_path,
                "[[[[0,0,0]]]]", "[[[[1,1,1]]]]"]
        print(f"[tflite] wrote calibration array {arr.shape} "
              f"to {npy_path}")
    else:
        print("[tflite] WARNING: no --calib-dir given — onnx2tf will "
              "calibrate on 20 built-in MS-COCO images and INT8 "
              "accuracy may be poor. Re-run with --calib-dir for a "
              "shippable model.")
    print(f"[tflite] running: {' '.join(cmd)}", flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True)
    print(r.stdout[-2000:])
    if r.returncode != 0:
        print(r.stderr[-2000:])
        raise RuntimeError("[tflite] onnx2tf failed (see output above)")
    # onnx2tf writes <stem>_integer_quant.tflite next to the output dir.
    stem = os.path.splitext(os.path.basename(onnx_path))[0]
    produced = os.path.join(out_dir, f"{stem}_integer_quant.tflite")
    if not os.path.exists(produced):
        raise RuntimeError(f"[tflite] expected output not found: "
                           f"{produced}")
    os.replace(produced, tflite_path)
    size_mb = os.path.getsize(tflite_path) / 1e6
    print(f"[tflite] TFLite INT8 written: {tflite_path} "
          f"({size_mb:.2f} MB)")
    return tflite_path


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", required=True,
                   help="checkpoint .pt from train.py (best.pt/final.pt)")
    p.add_argument("--out", default="../exports",
                   help="output directory")
    p.add_argument("--img-size", type=int, default=384)
    p.add_argument("--opset", type=int, default=13)
    p.add_argument("--onnx-name", default="faceblur.onnx")
    p.add_argument("--tflite-name", default="faceblur_int8.tflite")
    p.add_argument("--tflite", action="store_true",
                   help="also convert ONNX -> TFLite INT8 (needs TF)")
    p.add_argument("--calib-dir", default=None,
                   help="sample images for INT8 calibration")
    p.add_argument("--no-check", action="store_true",
                   help="skip the onnxruntime check")
    args = p.parse_args(argv)

    os.makedirs(args.out, exist_ok=True)
    model, with_embed = load_model(args.ckpt)
    onnx_path = os.path.join(args.out, args.onnx_name)
    export_onnx(model, with_embed, onnx_path, args.img_size, args.opset)
    if not args.no_check:
        check_onnx(onnx_path, model, args.img_size)
    if args.tflite:
        export_tflite(onnx_path,
                      os.path.join(args.out, args.tflite_name),
                      args.img_size, args.calib_dir)
    print("[export] DONE")


if __name__ == "__main__":
    main()
