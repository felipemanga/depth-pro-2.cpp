#!/usr/bin/env python3
# Copyright 2026 depth-pro-2.cpp contributors
# Licensed under the Apache License, Version 2.0
"""Dump the Python main-graph stages for comparison with tools/debug_stages.cpp.

Run from the ml-depth-pro-2 checkout:

    uv run python /path/to/depth-pro-2.cpp/tools/debug_stages.py \
        assets/example.jpg py-stages/

Writes <outdir>/<name>.f32 (row-major) and <outdir>/shapes.txt ("name d0 d1 ...").
"""
import sys
from pathlib import Path

import numpy as np
import torch

from depth_pro_2.model import create_model_and_transforms
from depth_pro_2.utils import load_rgb

MODEL = "depthpro2-s"


def main():
    if len(sys.argv) < 3:
        sys.exit(f"Usage: {sys.argv[0]} <image> <outdir> [model]")
    image_path, outdir = Path(sys.argv[1]), Path(sys.argv[2])
    model = sys.argv[3] if len(sys.argv) > 3 else MODEL
    outdir.mkdir(parents=True, exist_ok=True)

    net, transform = create_model_and_transforms(model, "cpu", torch.float32)
    image, _ = load_rgb(image_path)
    x = transform(image)  # (3, H, W)
    h, w = x.shape[-2:]
    pad_h, pad_w = -h % 32, -w % 32
    xp = torch.nn.functional.pad(x.unsqueeze(0), (0, pad_w, 0, pad_h), mode="replicate")
    hp, wp = xp.shape[-2:]
    gh, gw = hp // 16, wp // 16
    print(f"image {w}x{h}, padded {wp}x{hp}, grid {gw}x{gh}")

    enc = net.encoder
    npt = enc.num_prefix_tokens
    grid = (gh, gw)
    rope = enc.rope.get_embed(shape=grid)

    dumps = {}

    def dump(name, t):
        arr = t.detach().float().cpu().numpy()
        dumps[name] = arr
        arr.tofile(outdir / f"{name}.f32")

    tokens = enc.embed(xp)  # (1, seq, embed)
    dump("tokens_embed", tokens[0])
    dump("input", xp[0])  # (3, Hp, Wp) row-major; compare_stages permutes to (W, H, C)

    feats = []
    for idx, block in enumerate(enc.blocks):
        if idx not in enc.cross_frame_blocks:
            tokens = block(tokens, rope=rope)
        else:
            tokens = enc.cross_frame_attention(block, tokens, rope)
        dump(f"block{idx}", tokens[0])
        if idx in enc.reassembled_blocks:
            feats.append(tokens[:, npt:])

    encodings = []
    for i, f in enumerate(feats):
        e = enc.reassemble[i](f.transpose(1, 2).reshape(1, -1, *grid).contiguous())
        encodings.append(e)
        dump(f"encoding{i}", e[0])  # (dim, H, W)

    decoded = net.decoder(encodings)
    dump("decoder_out", decoded[0])  # (64, H/2, W/2)

    inv = net.head(decoded.float())
    dump("head_out", inv[0, 0])  # (Hp, Wp)

    with open(outdir / "shapes.txt", "w") as fh:
        for name, arr in dumps.items():
            fh.write(f"{name} {' '.join(str(d) for d in arr.shape)}\n")
    print(f"Wrote {len(dumps)} stages to {outdir}")


if __name__ == "__main__":
    main()
