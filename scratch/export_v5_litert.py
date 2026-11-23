#!/usr/bin/env python3
"""V5 TFLite INT8 export via LiteRT Torch + LiteRT Quantizer — TF-FREE.

Mirrors code/tflite_litert.py (the proven v1/v4 path) but replaces the
TensorFlow interpreter with ai_edge_litert for run/verify + signature
reading, because TF is not installed on this VM and is not needed:
litert_quantizer runs on ai-edge-litert, and ai_edge_litert exposes
the same get_signature_list() API the calibrator keying needs.

Steps:
  1. Load best.pt -> FaceBlurNet -> ExportWrapper (9 raw head outputs).
  2. litert_torch.convert() -> float .tflite; verify vs torch.
  3. litert_quantizer static_wi8_ai8 PTQ with 200 WIDER val images.
  4. Verify INT8 loads+runs under ai_edge_litert; write tflite_info.json.

Run: .venv-export/bin/python scratch/export_v5_litert.py
"""
import json
import os
import sys

import numpy as np

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
from export import ExportWrapper, load_model  # noqa: E402
from tflite_litert import load_calibration  # noqa: E402

CKPT = os.path.join(ROOT, "modal-v5/output/best.pt")
OUT_DIR = os.path.join(ROOT, "exports-v5")
FLOAT_PATH = os.path.join(OUT_DIR, "faceblur-v5-float.tflite")
INT8_PATH = os.path.join(OUT_DIR, "faceblur-v5-int8.tflite")
CALIB_DIR = os.path.join(ROOT, "scratch/wider-val/images")
IMG_SIZE = 384
N_CALIB = 200

NAMES = ["cls_p3", "cls_p4", "cls_p5", "reg_p3", "reg_p4", "reg_p5",
         "ctr_p3", "ctr_p4", "ctr_p5"]


def run_litert(path, x_float):
    """Run a .tflite once via ai_edge_litert; return dequantized outs."""
    from ai_edge_litert.interpreter import Interpreter
    itp = Interpreter(model_path=path)
    itp.allocate_tensors()
    inp = itp.get_input_details()[0]
    outs = itp.get_output_details()
    x = x_float
    if x.dtype != inp["dtype"]:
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


def main():
    import litert_torch
    from litert_quantizer import calibrator, quantizer

    model, with_embed = load_model(CKPT, device="cpu")
    wrapper = ExportWrapper(model).eval()
    torch.manual_seed(0)
    sample = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
    with torch.no_grad():
        ref = wrapper(sample)

    print("[v5-litert] converting with litert_torch ...", flush=True)
    with torch.no_grad():
        edge_model = litert_torch.convert(wrapper, (sample,))
    edge_model.export(FLOAT_PATH)
    print(f"[v5-litert] float .tflite: {FLOAT_PATH} "
          f"({os.path.getsize(FLOAT_PATH)} bytes)", flush=True)

    float_outs, inp, outs = run_litert(FLOAT_PATH, sample.numpy())
    assert len(float_outs) == len(ref), "output count mismatch"
    max_diff = 0.0
    for name, r, g in zip(NAMES, ref, float_outs):
        d = float(np.abs(r.numpy() - g).max())
        max_diff = max(max_diff, d)
        print(f"[v5-litert] float-vs-torch {name}: max diff {d:.2e}")
    print(f"[v5-litert] float tflite vs torch: {len(float_outs)} "
          f"outputs, max diff {max_diff:.2e}", flush=True)
    print(f"[v5-litert] tflite input: {inp['name']} {inp['shape']} "
          f"{inp['dtype']}", flush=True)

    nhwc = list(inp["shape"]) == [1, IMG_SIZE, IMG_SIZE, 3]
    calib = load_calibration(CALIB_DIR, IMG_SIZE, N_CALIB, nhwc)
    from ai_edge_litert.interpreter import Interpreter
    sig_itp = Interpreter(model_path=FLOAT_PATH)
    sigs = sig_itp.get_signature_list()
    sig_key = "serving_default" if "serving_default" in sigs \
        else next(iter(sigs))
    input_name = next(iter(sigs[sig_key]["inputs"]))
    print(f"[v5-litert] signature '{sig_key}', input name "
          f"'{input_name}'", flush=True)
    calibration_data = {sig_key: [
        {input_name: arr} for arr in calib]}
    print("[v5-litert] quantizing (static_wi8_ai8) ...", flush=True)
    qt = quantizer.Quantizer(FLOAT_PATH)
    qt.load_quantization_recipe("static_wi8_ai8")
    calibration_result = qt.calibrate(
        calibration_data,
        mode=calibrator.CalibrationMode.CALIBRATION_PROFILER_BASED)
    quantized = qt.quantize(calibration_result=calibration_result)
    quantized.export_model(INT8_PATH)
    size = os.path.getsize(INT8_PATH)
    print(f"[v5-litert] INT8 .tflite: {INT8_PATH} ({size} bytes, "
          f"{size / 1e6:.2f} MB)", flush=True)

    int8_outs, inp8, outs8 = run_litert(INT8_PATH, sample.numpy())
    print(f"[v5-litert] INT8 input: {inp8['name']} {inp8['shape']} "
          f"{inp8['dtype']}", flush=True)
    print(f"[v5-litert] INT8 outputs: {len(outs8)}, dtypes "
          f"{sorted({str(o['dtype']) for o in outs8})}", flush=True)
    q_diff = 0.0
    for name, f, g in zip(NAMES, float_outs, int8_outs):
        d = float(np.abs(f - g).max())
        q_diff = max(q_diff, d)
        print(f"[v5-litert] int8-vs-float {name}: max diff {d:.2e}")
    print(f"[v5-litert] INT8 vs float max output diff: {q_diff:.2e}",
          flush=True)
    info = {
        "size_bytes": size,
        "float_size_bytes": os.path.getsize(FLOAT_PATH),
        "input_dtype": str(inp8["dtype"]),
        "input_shape": [int(v) for v in inp8["shape"]],
        "output_dtypes": sorted({str(o["dtype"]) for o in outs8}),
        "n_outputs": len(outs8),
        "float_vs_torch_max_diff": max_diff,
        "int8_vs_float_max_diff": q_diff,
        "method": "litert_torch 0.10.0 + litert_quantizer 0.11.0 "
                  "static_wi8_ai8 (TF-free; ai_edge_litert verify)",
        "n_calib": len(calib),
        "ckpt": "modal-v5/output/best.pt (ep55, val mAP@0.5 0.5069)",
    }
    info_path = os.path.join(OUT_DIR, "tflite_info.json")
    with open(info_path, "w") as f:
        json.dump(info, f, indent=2)
    print(f"[v5-litert] wrote {info_path}", flush=True)
    print("[v5-litert] DONE")


if __name__ == "__main__":
    main()
