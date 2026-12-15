#!/usr/bin/env python3
# Copyright 2026 depth-pro-2.cpp contributors
# Licensed under the Apache License, Version 2.0
"""Dump reference outputs from the Python Depth Pro 2 implementation.

Run from the ml-depth-pro-2 checkout so its environment provides the package:

    uv run python /path/to/depth-pro-2.cpp/tools/dump_reference.py \
        --model depthpro2-s --image assets/example.jpg --out reference/

Writes, next to the image:
    meta.txt            "preset W H focallength_px" (the FOV-estimated focal)
    inverse_depth.f32   raw float32 (H*W), focal-normalized inverse depth
    depth.f32           raw float32 (H*W), depth in meters
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from depth_pro_2.model import create_model_and_transforms
from depth_pro_2.utils import load_rgb


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="depthpro2-s")
    parser.add_argument("--image", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    image, f_exif = load_rgb(args.image)
    print(f"Image {args.image}: {image.shape[1]}x{image.shape[0]}, "
          f"EXIF focal {f_exif} (ignored; the FOV head estimates one)")

    net, transform = create_model_and_transforms(args.model, args.device, torch.float32)
    x = transform(image)
    with torch.no_grad():
        pred = net.infer(x, f_px=None)  # force FOV estimation, like the C++ default

    inv = pred["inverse_depth"].float().cpu().numpy()
    depth = pred["depth"].float().cpu().numpy()
    f_px = float(pred["focallength_px"])
    h, w = inv.shape

    (out / "meta.txt").write_text(f"{args.model} {w} {h} {f_px!r}\n")
    inv.astype(np.float32).tofile(out / "inverse_depth.f32")
    depth.astype(np.float32).tofile(out / "depth.f32")
    print(f"Wrote reference: {w}x{h}, focal {f_px:.2f} px, "
          f"inverse depth range [{inv.min():.4g}, {inv.max():.4g}]")


if __name__ == "__main__":
    main()
