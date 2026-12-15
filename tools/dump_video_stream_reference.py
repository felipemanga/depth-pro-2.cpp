#!/usr/bin/env python3
"""Dump a DepthStream(buffered) reference for arbitrary window/overlap over
already-dumped uint8 frames (frames/meta.txt + frames/uint8.raw).

Writes <out>/stream/{inverse_depth,depth,focal}.f32 + meta.txt ("W H F").
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from depth_pro_2.model import create_model_and_transforms
from depth_pro_2.streaming import DepthStream


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--window", type=int, default=4)
    ap.add_argument("--overlap", type=int, default=2)
    ap.add_argument("--fpx", type=float, default=0.0, help=">0 fixes the focal length")
    args = ap.parse_args()

    fdir = Path(args.frames)
    w, h, F = (int(x) for x in (fdir / "meta.txt").read_text().split())
    raw = np.fromfile(fdir / "uint8.raw", dtype=np.uint8).reshape(F, h, w, 3)

    net, transform = create_model_and_transforms("depthpro2-s", "cpu", torch.float32)
    frames = [transform(r) for r in raw]

    f_px = args.fpx if args.fpx > 0 else None
    sess = DepthStream(net, args.window, args.overlap, f_px, mode="buffered")
    preds = []
    for x in frames:
        preds.extend(sess.step(x))
    preds.extend(sess.flush())
    assert len(preds) == F, f"emitted {len(preds)}, wanted {F}"

    out = Path(args.out)
    (out / "stream").mkdir(parents=True, exist_ok=True)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    (out / "frames" / "meta.txt").write_text(f"{w} {h} {F}\n")
    inv = np.stack([p["inverse_depth"].float().cpu().numpy() for p in preds]).astype(np.float32)
    dep = np.stack([
        p["depth"].float().cpu().numpy() if p["depth"] is not None else np.zeros((h, w), np.float32)
        for p in preds]).astype(np.float32)
    foc = np.array([np.nan if p["focallength_px"] is None else float(p["focallength_px"])
                    for p in preds], dtype=np.float32)
    inv.tofile(out / "stream" / "inverse_depth.f32")
    dep.tofile(out / "stream" / "depth.f32")
    foc.tofile(out / "stream" / "focal.f32")
    (out / "stream" / "meta.txt").write_text(f"{w} {h} {F}\n")
    print(f"window={args.window} overlap={args.overlap} fpx={f_px}: focal[0]={foc[0]:.3f} "
          f"focal[-1]={foc[-1]:.3f} -> {out / 'stream'}")


if __name__ == "__main__":
    main()
