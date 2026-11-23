#!/usr/bin/env python3
"""Verify a Kaggle dataset's uploaded files: page through `datasets files`
(JSON, 200/page) and report exact file counts + total bytes, broken down by
top-level prefix. Compares against a local directory when given.

Usage:
  python3 verify_kaggle_dataset.py <owner/slug> [local_dir]
"""
import json
import os
import subprocess
import sys
from collections import Counter

KAGGLE = os.path.expanduser("~/.local/bin/kaggle")


def list_files(slug):
    token = None
    files = []
    while True:
        cmd = [KAGGLE, "datasets", "files", slug,
               "--format", "json", "--page-size", "200"]
        if token:
            cmd += ["--page-token", token]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise SystemExit(f"kaggle datasets files failed: {r.stderr[-300:]}")
        lines = r.stdout.splitlines()
        token = None
        json_start = 0
        for i, line in enumerate(lines):
            if line.startswith("Next Page Token = "):
                token = line.split(" = ", 1)[1].strip()
                json_start = i + 1
                break
        page = json.loads("\n".join(lines[json_start:]))
        files.extend(page)
        if not token:
            break
    return files


def main():
    slug = sys.argv[1]
    files = list_files(slug)
    total = sum(f["size"] for f in files)
    by_prefix = Counter()
    for f in files:
        by_prefix[f["name"].split("/")[0] if "/" in f["name"] else "(root)"] += 1
    print(f"{slug}: {len(files)} files, {total} bytes "
          f"({total / 1e9:.3f} GB)")
    for prefix, n in sorted(by_prefix.items()):
        print(f"  {prefix}: {n}")
    if len(sys.argv) > 2:
        local_dir = sys.argv[2]
        n_local = 0
        b_local = 0
        for root, _dirs, fns in os.walk(local_dir):
            for fn in fns:
                if fn == "dataset-metadata.json":
                    continue
                n_local += 1
                b_local += os.path.getsize(os.path.join(root, fn))
        print(f"local {local_dir}: {n_local} files, {b_local} bytes")
        print(f"MATCH files: {n_local == len(files)}, "
              f"bytes diff: {total - b_local}")


if __name__ == "__main__":
    main()
