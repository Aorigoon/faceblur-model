#!/usr/bin/env python3
"""Grace-fix round: side-by-side table from all vlog_eval.json files.

Baselines (already on disk) + the 6 variant runs. Prints the deciding
table (std + hidden + TRUE flicker, re-ID restores, ID switches,
linger cost) and per-clip TRUE rates. Run after the batch finishes.
"""
import json
import os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RUNS = [
    ("base 1.0s", "eval/vlog_tflite_best/vlog_eval.json"),
    ("(a) reid-ld 1.0s", "eval/vlog_tflite_g10_reidld/vlog_eval.json"),
    ("(b) freeze 1.0s", "eval/vlog_tflite_g10_freeze/vlog_eval.json"),
    ("(a)+(b) 1.0s", "eval/vlog_tflite_g10_both/vlog_eval.json"),
    ("base 2.0s", "eval/vlog_tflite_grace20/vlog_eval.json"),
    ("(a) reid-ld 2.0s", "eval/vlog_tflite_g20_reidld/vlog_eval.json"),
    ("(b) freeze 2.0s", "eval/vlog_tflite_g20_freeze/vlog_eval.json"),
    ("(a)+(b) 2.0s", "eval/vlog_tflite_g20_both/vlog_eval.json"),
]


def load(path):
    with open(os.path.join(BASE, path)) as f:
        return json.load(f)


def row(label, s):
    t = s["totals"]
    n_reid = sum(c["n_reid"] for c in s["clips"])
    n_lost = sum(c["n_lost"] for c in s["clips"])
    return {
        "label": label,
        "std": t["flicker_rate"],
        "std_f": t["flicker_frames"],
        "hid": t["hidden_flicker_rate"],
        "hid_f": t["hidden_flicker_frames"],
        "true": t["true_flicker_rate"],
        "true_strict": t["true_flicker_rate_strict"],
        "reid": n_reid,
        "lost": n_lost,
        "idsw": t["id_switches"],
        "tracks": t["tracks_formed"],
        "pairs": t["hidden_pairs"],
        "grace_f": t["linger_grace_frames"],
        "stale_s": t["linger_stale_box_seconds"],
        "events": t["flicker_frames"] and sum(
            c["flicker_events"] for c in s["clips"]),
        "hid_events": t["hidden_flicker_events"],
        "unblurred": t["any_face_visible_unblurred"],
        "clips_unblurred": t["clips_with_visible_face"],
        "per_clip_true": {c["clip"]: round(c["true_flicker_rate"], 4)
                          for c in s["clips"]},
        "gap_hist": t["gap_histogram"],
    }


def main():
    rows = []
    for label, path in RUNS:
        full = os.path.join(BASE, path)
        if not os.path.exists(full):
            print(f"MISSING: {label} ({path})")
            continue
        rows.append(row(label, load(path)))
    hdr = (f"{'config':<18} {'std':>7} {'hidden':>7} {'TRUE':>7} "
           f"{'TRUE-s':>7} {'reid':>6} {'lost':>6} {'idsw':>5} "
           f"{'tracks':>6} {'pairs':>6} {'graceF':>8} {'stale_s':>8}")
    print(hdr)
    for r in rows:
        print(f"{r['label']:<18} {r['std']:>7.4f} {r['hid']:>7.4f} "
              f"{r['true']:>7.4f} {r['true_strict']:>7.4f} "
              f"{r['reid']:>6d} {r['lost']:>6d} {r['idsw']:>5d} "
              f"{r['tracks']:>6d} {r['pairs']:>6d} "
              f"{r['grace_f']:>8d} {r['stale_s']:>8.1f}")
    print()
    print("Per-clip TRUE rates:")
    for r in rows:
        print(f"  {r['label']:<18} " + "  ".join(
            f"{k.split('_')[0]}={v:.4f}"
            for k, v in r["per_clip_true"].items()))
    print()
    for r in rows:
        print(f"{r['label']}: std_events={r['events']} "
              f"hidden_events={r['hid_events']} "
              f"unblurred={r['unblurred']} "
              f"clips_unblurred={r['clips_unblurred']}/4 "
              f"gap_hist={ {k: v['unblurred_frames'] for k, v in r['gap_hist'].items()} }")


if __name__ == "__main__":
    main()
