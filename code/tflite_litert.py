#!/usr/bin/env python3
"""
PyTorch -> TFLite INT8 via LiteRT Torch + LiteRT Quantizer.

Google's official PyTorch-to-LiteRT path (the onnx2tf author himself
points here). Used because onnx2tf cannot convert this graph:
  * onnx2tf 2.x flatbuffer_direct: strict integer quantiser rejects
    the FILL op it derives (v3 kernel).
  * onnx2tf 2.x tf_converter: its Add-merge optimisation breaks the
    FPN top-down adds — shape mismatch [1,4,24,128] vs [1,24,24,128]
    (v4 + v5 kernels, both dynamo and legacy ONNX).
  * onnx2tf 1.5.x: needs onnx-graphsurgeon, which pip did not resolve
    on the Kaggle image (v5 kernel fallback).

Steps:
  1. Load best.pt -> FaceBlurNet (eval), wrap in ExportWrapper
     (flattened raw head outputs, same 9 outputs as the ONNX export).
  2. litert_torch.convert() -> float .tflite.
  3. litert_quantizer static_wi8_ai8 PTQ (INT8 weights + INT8
     activations) with ~200 WIDER val images as calibration data.
  4. Verify: tf.lite.Interpreter loads + runs the INT8 model; report
     input/output dtypes and max |float - int8| output diff.

Needs litert-torch + litert-quantizer + tensorflow (Kaggle image has
TF; the other two come from pip). Fails LOUDLY when the toolchain is
missing — no fake .tflite file is ever written.

Usage (Kaggle kernel):
  python tflite_litert.py --ckpt checkpoints/best.pt \
      --out exports/faceblur-v1-int8.tflite \
      --calib-dir /kaggle/input/.../faceblur-widerface-val/images \
      --img-size 384 --n-calib 200
"""
import argparse
import json
import os
import sys

import numpy as np

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from export import ExportWrapper, load_model  # noqa: E402


def load_calibration(calib_dir, img_size, n, nhwc):
    """n sample images as float32 [0,1] arrays in the TFLite model's
    input layout (NHWC or NCHW)."""
    from PIL import Image

    files = []
    for root, _, names in os.walk(calib_dir, followlinks=True):
        for name in names:
            if name.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                files.append(os.path.join(root, name))
    files.sort()
    files = files[:n]
    if not files:
        raise RuntimeError(f"[litert] no images found under {calib_dir}")
    print(f"[litert] calibration: {len(files)} images from {calib_dir}")
    out = []
    for f in files:
        img = Image.open(f).convert("RGB").resize(
            (img_size, img_size), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        if not nhwc:
            arr = arr.transpose(2, 0, 1)
        out.append(np.expand_dims(arr, 0))
    return out


def run_tflite(path, x):
    """Run a .tflite model once, return list of output arrays."""
    import tensorflow as tf

    itp = tf.lite.Interpreter(model_path=path)
    itp.allocate_tensors()
    inp = itp.get_input_details()[0]
    outs = itp.get_output_details()
    if x.dtype != inp["dtype"]:
        # Quantise the float input with the tensor's scale/zero-point.
        scale, zp = inp["quantization"]
        x = np.clip(np.round(x / scale) + zp,
                    np.iinfo(inp["dtype"]).min,
                    np.iinfo(inp["dtype"]).max).astype(inp["dtype"])
    itp.set_tensor(inp["index"], x)
    itp.invoke()
    res = []
    for o in outs:
        arr = itp.get_tensor(o["index"])
        scale, zp = o["quantization"]
        if scale:
            arr = (arr.astype(np.float32) - zp) * scale
        res.append(arr)
    return res, inp, outs


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True,
                   help="output INT8 .tflite path")
    p.add_argument("--calib-dir", default=None)
    p.add_argument("--img-size", type=int, default=384)
    p.add_argument("--n-calib", type=int, default=200)
    p.add_argument("--float-out", default=None,
                   help="also keep the float .tflite here")
    args = p.parse_args(argv)

    try:
        import litert_torch
    except ImportError as e:
        raise RuntimeError(
            "[litert] CANNOT convert on this machine: "
            f"{e}. Needs litert-torch + litert-quantizer "
            "(pip install litert-torch litert-quantizer) and "
            "TensorFlow. Nothing was written.")
    try:
        from litert_quantizer import calibrator, quantizer
    except ImportError as e:
        raise RuntimeError(
            "[litert] CANNOT quantize on this machine: "
            f"{e}. Needs litert-quantizer "
            "(pip install litert-quantizer). Nothing was written.")

    model, with_embed = load_model(args.ckpt, device="cpu")
    wrapper = ExportWrapper(model).eval()
    sample = torch.randn(1, 3, args.img_size, args.img_size)
    with torch.no_grad():
        ref = wrapper(sample)

    print("[litert] converting with litert_torch ...", flush=True)
    with torch.no_grad():
        edge_model = litert_torch.convert(wrapper, (sample,))
    float_path = args.float_out or os.path.join(
        os.path.dirname(os.path.abspath(args.out)),
        "faceblur-v1-float.tflite")
    edge_model.export(float_path)
    print(f"[litert] float .tflite: {float_path} "
          f"({os.path.getsize(float_path)} bytes)", flush=True)

    # Float-model sanity: outputs must match torch closely.
    float_outs, inp, outs = run_tflite(
        float_path, sample.numpy())
    assert len(float_outs) == len(ref), "output count mismatch"
    names = ["cls_p3", "cls_p4", "cls_p5", "reg_p3", "reg_p4", "reg_p5",
             "ctr_p3", "ctr_p4", "ctr_p5"]
    max_diff = 0.0
    for name, r, g in zip(names, ref, float_outs):
        d = float(np.abs(r.numpy() - g).max())
        max_diff = max(max_diff, d)
        print(f"[litert] float-vs-torch {name}: max diff {d:.2e}")
    print(f"[litert] float tflite vs torch: {len(float_outs)} outputs, "
          f"max diff {max_diff:.2e}", flush=True)
    print(f"[litert] tflite input: {inp['name']} {inp['shape']} "
          f"{inp['dtype']}", flush=True)
    if max_diff > 1e-3:
        print("[litert] WARNING: float tflite differs from torch by "
              "more than 1e-3 — investigate before shipping")

    # Static INT8 PTQ with real calibration images.
    if not args.calib_dir:
        raise RuntimeError(
            "[litert] --calib-dir is required: static INT8 "
            "quantization needs real calibration images.")
    nhwc = list(inp["shape"]) == [1, args.img_size, args.img_size, 3]
    calib = load_calibration(args.calib_dir, args.img_size,
                             args.n_calib, nhwc)
    # Calibration data is keyed by the SIGNATURE input name, NOT the
    # tensor name from get_input_details() (that one is
    # 'serving_default_args_0' and the calibrator rejects it —
    # v6 kernel). Read the real key from the signature def.
    import tensorflow as tf
    sig_itp = tf.lite.Interpreter(model_path=float_path)
    sigs = sig_itp.get_signature_list()
    sig_key = "serving_default" if "serving_default" in sigs \
        else next(iter(sigs))
    input_name = next(iter(sigs[sig_key]["inputs"]))
    print(f"[litert] signature '{sig_key}', input name "
          f"'{input_name}'", flush=True)
    calibration_data = {sig_key: [
        {input_name: arr} for arr in calib]}
    print("[litert] quantizing (static_wi8_ai8) ...", flush=True)
    qt = quantizer.Quantizer(float_path)
    qt.load_quantization_recipe("static_wi8_ai8")
    calibration_result = qt.calibrate(
        calibration_data,
        mode=calibrator.CalibrationMode.CALIBRATION_PROFILER_BASED)
    quantized = qt.quantize(calibration_result=calibration_result)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)),
                exist_ok=True)
    quantized.export_model(args.out)
    size = os.path.getsize(args.out)
    print(f"[litert] INT8 .tflite: {args.out} ({size} bytes, "
          f"{size / 1e6:.2f} MB)", flush=True)

    # Verify the INT8 model: loads, runs, int8 I/O?, outputs sane.
    int8_outs, inp8, outs8 = run_tflite(args.out, sample.numpy())
    print(f"[litert] INT8 input: {inp8['name']} {inp8['shape']} "
          f"{inp8['dtype']}", flush=True)
    print(f"[litert] INT8 outputs: {len(outs8)}, dtypes "
          f"{sorted({str(o['dtype']) for o in outs8})}", flush=True)
    q_diff = 0.0
    for name, f, g in zip(names, float_outs, int8_outs):
        d = float(np.abs(f - g).max())
        q_diff = max(q_diff, d)
        print(f"[litert] int8-vs-float {name}: max diff {d:.2e}")
    print(f"[litert] INT8 vs float max output diff: {q_diff:.2e}",
          flush=True)
    info = {
        "size_bytes": size,
        "float_size_bytes": os.path.getsize(float_path),
        "input_dtype": str(inp8["dtype"]),
        "input_shape": [int(v) for v in inp8["shape"]],
        "output_dtypes": sorted({str(o["dtype"]) for o in outs8}),
        "n_outputs": len(outs8),
        "float_vs_torch_max_diff": max_diff,
        "int8_vs_float_max_diff": q_diff,
        "method": "litert_torch + litert_quantizer static_wi8_ai8",
        "n_calib": len(calib),
    }
    info_path = os.path.join(os.path.dirname(os.path.abspath(args.out)),
                             "tflite_info.json")
    with open(info_path, "w") as f:
        json.dump(info, f, indent=2)
    print(f"[litert] wrote {info_path}", flush=True)
    print("[litert] DONE")


if __name__ == "__main__":
    main()
