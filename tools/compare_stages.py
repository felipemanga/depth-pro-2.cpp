#!/usr/bin/env python3
# Copyright 2026 depth-pro-2.cpp contributors
# Licensed under the Apache License, Version 2.0
"""Compare C++ stage dumps (tools/debug_stages) with Python ones (debug_stages.py).

Usage: python compare_stages.py <cpp-dir> <py-dir>

The C++ dumps are in ggml layout (ne[0] fastest); the Python dumps are
row-major. This script transposes the Python side to match per stage.
"""
import sys
from pathlib import Path

import numpy as np


def read_shapes(d):
    shapes = {}
    with open(Path(d) / "shapes.txt") as fh:
        for line in fh:
            parts = line.split()
            shapes[parts[0]] = [int(p) for p in parts[1:]]
    return shapes


def read_f32(d, name):
    return np.fromfile(Path(d) / f"{name}.f32", dtype=np.float32)


def to_cpp_layout(name, py_shape, arr):
    """Convert a Python row-major array to the C++ ggml flat layout."""
    if name == "input":
        # py (3, Hp, Wp) -> cpp (Wp, Hp, 3)
        return np.transpose(arr, (2, 1, 0)).reshape(-1)
    if name.startswith("encoding") or name == "decoder_out":
        # py (dim, H, W) or (64, H/2, W/2) -> cpp (W, H, dim)
        return np.transpose(arr, (2, 1, 0)).reshape(-1)
    # tokens_embed, blockN: py (seq, embed) -> cpp (seq fastest) = py.T
    return np.transpose(arr).reshape(-1)


def main():
    if len(sys.argv) < 3:
        sys.exit(f"Usage: {sys.argv[0]} <cpp-dir> <py-dir>")
    cpp_dir, py_dir = Path(sys.argv[1]), Path(sys.argv[2])
    cpp_shapes, py_shapes = read_shapes(cpp_dir), read_shapes(py_dir)

    names = [n for n in py_shapes if n in cpp_shapes]
    worst = None
    for name in names:
        cs, ps = cpp_shapes[name], py_shapes[name]
        cpp = read_f32(cpp_dir, name)
        py = read_f32(py_dir, name)
        # Python dumps store the array; sizes must agree.
        py_n = int(np.prod(ps))
        if cpp.size != py_n:
            print(f"{name:16s} SIZE MISMATCH cpp {cpp.size} vs py {py_n} "
                  f"(cpp {cs} vs py {ps})")
            continue
        py_arr = py.reshape(ps)
        expect = to_cpp_layout(name, ps, py_arr).reshape(-1)
        assert expect.size == cpp.size, (name, expect.size, cpp.size)
        diff = np.abs(cpp - expect)
        denom = np.maximum(np.abs(expect), 1e-6)
        rel = diff / denom
        nan = int(np.isnan(cpp).sum())
        line = (f"{name:16s} max_abs {diff.max():.3e}  max_rel {rel.max():.3e}  "
                f"mean_rel {rel.mean():.3e}  nan {nan}")
        score = float(np.nanmax(rel)) if not np.all(np.isnan(cpp)) else float("inf")
        if worst is None or score > worst[1]:
            worst = (name, score)
        print(line)
    if worst:
        print(f"\nWorst stage: {worst[0]} (max_rel {worst[1]:.3e})")


if __name__ == "__main__":
    main()
