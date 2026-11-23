#!/usr/bin/env python3
"""Standalone .tflite verification (run as a SUBPROCESS from the kernel).

Checks: file loads in tf.lite.Interpreter, allocates, runs a test
inference, outputs non-empty. Prints input/output dtypes and shapes.
Merges the results into tflite_info.json (keeps the richer info the
LiteRT converter already wrote, if present).

Why a separate script: importing tensorflow INSIDE the notebook
process fails (v7 kernel) — pip installs in the setup cell change
numpy under the already-running kernel, and TF's import chain then
dies with `AttributeError: 'numpy.ufunc' object has no attribute
'__module__'`. A fresh subprocess imports TF cleanly.

Usage:
  python verify_tflite.py --tflite exports/faceblur-v1-int8.tflite \
      --info-out exports/tflite_info.json
"""
import argparse
import json
import os

import numpy as np


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tflite", required=True)
    p.add_argument("--info-out", required=True)
    args = p.parse_args(argv)

    import tensorflow as tf

    size = os.path.getsize(args.tflite)
    print(f"[verify] tflite size: {size} bytes ({size / 1e6:.2f} MB)")
    itp = tf.lite.Interpreter(model_path=args.tflite)
    itp.allocate_tensors()
    inp = itp.get_input_details()[0]
    outs = itp.get_output_details()
    print(f"[verify] input: {inp['name']} {inp['shape']} {inp['dtype']}")
    print(f"[verify] {len(outs)} outputs, dtypes "
          f"{sorted({str(o['dtype']) for o in outs})}")
    if inp["dtype"] != np.int8:
        print(f"[verify] WARNING: input is {inp['dtype']}, not INT8.")
    x = np.zeros(inp["shape"], dtype=inp["dtype"])
    itp.set_tensor(inp["index"], x)
    itp.invoke()
    res = [itp.get_tensor(o["index"]) for o in outs]
    print(f"[verify] invoke OK; first output range: "
          f"{res[0].min()}..{res[0].max()}, dtype {res[0].dtype}")
    assert all(r.size > 0 for r in res), "empty tflite output"

    info = {}
    if os.path.exists(args.info_out):
        with open(args.info_out) as f:
            info = json.load(f)
    info.update({
        "size_bytes": size,
        "n_outputs": len(outs),
        "input_dtype": str(inp["dtype"]),
        "input_shape": [int(v) for v in inp["shape"]],
        "output_dtypes": sorted({str(o["dtype"]) for o in outs}),
        "verified_loads_and_runs": True,
    })
    with open(args.info_out, "w") as f:
        json.dump(info, f, indent=2)
    print(f"[verify] wrote {args.info_out}")
    print("[verify] TFLite verified: loads + runs")


if __name__ == "__main__":
    main()
