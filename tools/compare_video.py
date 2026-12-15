#!/usr/bin/env python3
"""Compare C++ buffered-video dumps (tools/dump_video.cpp) against the Python
references from tools/dump_video_reference.py / dump_video_stream_reference.py.

Usage: compare_video.py <ref-dir> <cpp-dir> [--stage clip|stream|both] [--gpu]

Mirrors tests/test_pipeline.cpp: sky = inverse_depth == 0 exactly; metrics over the
non-degenerate region; corr/mean-rel/p99.9. CPU fp32 gate: corr > 0.9999 and
mean-rel < 2e-2 and rel p99.9 < 2e-2. GPU (TF32): corr/mean-rel keep those bounds
and the rel p99.9 gate (1.5e-1) is applied over the non-degenerate region
(ref inverse depth > 1e-2), where TF32's ~1e-3 absolute noise does not make the
relative error unbounded at near-zero deep-background pixels; the bounded absolute
error is reported alongside.
"""
import argparse
import sys
from pathlib import Path

import numpy as np


def read_f32(path):
    return np.fromfile(path, dtype=np.float32)


def read_meta(path):
    w, h, f = (int(x) for x in Path(path).read_text().split())
    return w, h, f


def stats(a, b, valid):
    a = a[valid].astype(np.float64)
    b = b[valid].astype(np.float64)
    if a.size == 0:
        return dict(corr=1.0, mean_rel=0.0, p999=0.0, n=0)
    corr = np.corrcoef(a, b)[0, 1]
    rel = np.abs(a - b) / np.maximum(1e-6, np.abs(b))
    return dict(corr=float(corr), mean_rel=float(rel.mean()),
                p999=float(np.percentile(rel, 99.9)), n=int(a.size))


def compare_stage(name, cpp_inv, ref_inv, W, H, F, p999_thr, gpu=False):
    """Per-frame comparison of (F, H, W) inverse depth arrays.

    CPU (gpu=False): gate corr/mean-rel/p99.9 over the non-sky region, as
    tests/test_pipeline.cpp does.

    GPU (gpu=True): TF32 makes the relative error unbounded at near-zero
    (deep-background) inverse depth — the degenerate region test_pipeline's
    comments describe — so the rel p99.9 gate is applied over the
    non-degenerate region (ref inverse depth > 1e-2, ~10x the measured ~1e-3
    TF32 absolute noise), and the bounded absolute error is reported too.
    corr and mean-rel keep the test_pipeline bounds over all non-sky pixels.
    """
    cpp_inv = cpp_inv[: F * H * W].reshape(F, H, W)
    ref_inv = ref_inv[: F * H * W].reshape(F, H, W)
    fails = 0
    print(f"== {name} stage ({F} frames, {W}x{H}) ==")
    for t in range(F):
        c, r = cpp_inv[t], ref_inv[t]
        sky_c, sky_r = (c == 0.0), (r == 0.0)
        sky_dis = int(np.sum(sky_c != sky_r))
        valid = (~sky_c) & (~sky_r)
        s = stats(c, r, valid)
        sky_ok = 100.0 * sky_dis / (W * H) < 1.0
        if gpu:
            # Non-degenerate region: meaningful depth, where rel error is bounded.
            nd = valid & (np.abs(r) > 1e-2)
            rr, cc = r[nd].astype(np.float64), c[nd].astype(np.float64)
            rel_nd = np.abs(cc - rr) / np.maximum(1e-6, np.abs(rr))
            p999_nd = float(np.percentile(rel_nd, 99.9)) if rel_nd.size else 0.0
            ad = np.abs(cc - rr)
            abs_p999 = float(np.percentile(ad, 99.9)) if ad.size else 0.0
            abs_max = float(ad.max()) if ad.size else 0.0
            ok = (s["corr"] > 0.9999 and s["mean_rel"] < 2e-2
                  and p999_nd < p999_thr and sky_ok)
            fails += not ok
            print(f"  frame {t:2d}: {'PASS' if ok else 'FAIL'} "
                  f"corr={s['corr']:.6f} mean_rel={s['mean_rel']:.2e} "
                  f"rel_p99.9(nd>1e-2)={p999_nd:.2e} abs_p99.9={abs_p999:.2e} "
                  f"abs_max={abs_max:.2e} sky_dis={100.0*sky_dis/(W*H):.4f}%")
        else:
            ok = s["corr"] > 0.9999 and s["mean_rel"] < 2e-2 and s["p999"] < p999_thr
            fails += (not ok) or (not sky_ok)
            print(f"  frame {t:2d}: {'PASS' if ok and sky_ok else 'FAIL'} "
                  f"corr={s['corr']:.6f} mean_rel={s['mean_rel']:.2e} p99.9={s['p999']:.2e} "
                  f"sky_dis={100.0*sky_dis/(W*H):.4f}% n={s['n']}")
    return fails


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("cpp")
    ap.add_argument("--stage", default="both", choices=["clip", "stream", "both"])
    ap.add_argument("--gpu", action="store_true")
    args = ap.parse_args()
    ref, cpp = Path(args.ref), Path(args.cpp)
    p999_thr = 1.5e-1 if args.gpu else 2e-2

    W, H, F = read_meta(ref / "frames" / "meta.txt")
    total_fails = 0

    # Bit-exact normalized-input check (C++ preprocess vs Python transform).
    cpp_norm_path = cpp / "clip" / "norm.f32"
    if cpp_norm_path.exists():
        py_norm = read_f32(ref / "frames" / "norm.f32")
        cpp_norm = read_f32(cpp_norm_path)
        T = cpp_norm.size // (3 * H * W)
        n = min(py_norm.size, cpp_norm.size)
        py_n, cpp_n = py_norm[:n], cpp_norm[:n]
        ndiff = int(np.sum(py_n != cpp_n))
        maxdiff = float(np.max(np.abs(py_n.astype(np.float64) - cpp_n.astype(np.float64)))) if n else 0.0
        ok = ndiff == 0
        total_fails += not ok
        print(f"== normalization: T={T} frames, {ndiff}/{n} floats differ "
              f"(max abs diff {maxdiff:.3e}) {'PASS' if ok else 'FAIL'} ==")
    else:
        print("== normalization: (no cpp clip/norm.f32, skipped) ==")

    if args.stage in ("clip", "both"):
        cpp_inv = read_f32(cpp / "clip" / "inverse_depth.f32")
        ref_inv = read_f32(ref / "clip" / "inverse_depth.f32")
        T = min(args.clip_len if hasattr(args, "clip_len") else 4, F,
                cpp_inv.size // (H * W), ref_inv.size // (H * W))
        total_fails += compare_stage("clip", cpp_inv, ref_inv, W, H, T, p999_thr, args.gpu)

    if args.stage in ("stream", "both"):
        cpp_inv = read_f32(cpp / "stream" / "inverse_depth.f32")
        ref_inv = read_f32(ref / "stream" / "inverse_depth.f32")
        total_fails += compare_stage("stream", cpp_inv, ref_inv, W, H, F, p999_thr, args.gpu)
        # Per-frame focal comparison.
        foc_cpp = read_f32(cpp / "stream" / "focal.f32")[:F]
        foc_ref = read_f32(ref / "stream" / "focal.f32")[:F]
        rel = np.abs(foc_cpp - foc_ref) / foc_ref
        ok = bool(np.all(np.nan_to_num(rel, nan=0.0) < 5e-3))
        total_fails += not ok
        print(f"== focal: cpp[0]={foc_cpp[0]:.3f} ref[0]={foc_ref[0]:.3f} "
              f"max rel={np.nanmax(rel):.2e} {'PASS' if ok else 'FAIL'} ==")

    print("FAILED" if total_fails else "All comparisons passed.")
    sys.exit(1 if total_fails else 0)


if __name__ == "__main__":
    main()
