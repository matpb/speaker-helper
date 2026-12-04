#!/usr/bin/env python3
"""Converts the reference voiceprint npz (emb, meta) to JSON for the parity test. numpy only.

Usage: export_reference.py NPZ OUT_JSON. Keeps rows of kind first (at the checkpoint lengths) and pool.
"""
import json
import os
import sys

import numpy as np

CHECKPOINTS = {5.0, 10.0, 20.0, 30.0, 60.0}


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: export_reference.py NPZ OUT_JSON")
    src, dst = sys.argv[1], sys.argv[2]
    data = np.load(src, allow_pickle=False)
    emb = data["emb"]
    meta = json.loads(str(data["meta"]))
    rows = meta["rows"]
    if len(rows) != emb.shape[0]:
        sys.exit(f"error: {len(rows)} rows but {emb.shape[0]} vectors")
    out = []
    for row, vec in zip(rows, emb):
        kind = row["kind"]
        if kind == "pool" or (kind == "first" and float(row["length"]) in CHECKPOINTS):
            out.append({
                "meeting": row["meeting"],
                "hyp": row["hyp"],
                "kind": kind,
                "length": float(row["length"]),
                "t_reached": float(row["t_reached"]),
                "vector": [float(x) for x in vec],
            })
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    with open(dst, "w") as f:
        json.dump({"dims": int(emb.shape[1]), "rows": out}, f)
    print(f"EXPORT rows={len(out)} of {len(rows)}")


if __name__ == "__main__":
    main()
