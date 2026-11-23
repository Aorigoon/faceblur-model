#!/usr/bin/env python3
"""ONNX CPU latency timing on the VM (real weights, batch 1).

Usage: python time_onnx.py --onnx384 exports/faceblur-v1.onnx --onnx320 /tmp/fb320.onnx
Reports mean/median/min ms per image over N runs after warmup.
These are VM CPU numbers (shared 1.5 vCPU) — NOT phone measurements.
"""
import argparse
import statistics
import time

import numpy as np
import onnxruntime as ort


def time_model(path, img_size, warmup=5, runs=20):
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    x = np.random.randn(1, 3, img_size, img_size).astype(np.float32)
    for _ in range(warmup):
        sess.run(None, {"input": x})
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        sess.run(None, {"input": x})
        ts.append((time.perf_counter() - t0) * 1000.0)
    return {
        "path": path,
        "img_size": img_size,
        "runs": runs,
        "mean_ms": round(statistics.mean(ts), 1),
        "median_ms": round(statistics.median(ts), 1),
        "min_ms": round(min(ts), 1),
        "max_ms": round(max(ts), 1),
        "stdev_ms": round(statistics.stdev(ts), 1),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--onnx384", required=True)
    p.add_argument("--onnx320", required=True)
    p.add_argument("--runs", type=int, default=20)
    args = p.parse_args()
    for path, size in ((args.onnx384, 384), (args.onnx320, 320)):
        r = time_model(path, size, runs=args.runs)
        print(f"[latency] img {size}: mean {r['mean_ms']} ms, "
              f"median {r['median_ms']} ms, min {r['min_ms']} ms, "
              f"max {r['max_ms']} ms, stdev {r['stdev_ms']} ms "
              f"({r['runs']} runs, batch 1, VM CPU)", flush=True)


if __name__ == "__main__":
    main()
