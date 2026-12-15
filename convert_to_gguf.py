#!/usr/bin/env python3
# Copyright 2026 depth-pro-2.cpp contributors
# Licensed under the Apache License, Version 2.0
"""Convert a Depth Pro 2 checkpoint (and its FOV checkpoint) to GGUF.

Usage:
    python convert_to_gguf.py depthpro2-s-bgcc6f8bg3.pt depthpro2-s.gguf \
        --fov depthpro2-fov-ew55zg4kq7.pt

The checkpoint is the one from https://ml-site.cdn-apple.com/models/depth-pro-2
(see the upstream README); the FOV checkpoint is shared by all presets.
Weights are governed by the Apple Machine Learning Research Model License
(research purposes only) — see NOTICE.
"""
import argparse
import os
import sys

import numpy as np
import torch
from gguf import GGUFWriter, GGUFValueType

# Mirrors PRESETS in the upstream model.py; block indices are not recoverable
# from tensor shapes, the rest is cross-checked against them.
PRESETS = {
    "depthpro2-s": dict(
        embed_dim=384, depth=12, num_heads=6,
        reassembled_blocks=[2, 5, 8, 11], cross_frame_blocks=[5, 7, 9, 11],
        dims_reassemble=[48, 96, 192, 384], dim_decoder=64, swiglu=False,
    ),
    "depthpro2-b": dict(
        embed_dim=768, depth=12, num_heads=12,
        reassembled_blocks=[2, 5, 8, 11], cross_frame_blocks=[5, 7, 9, 11],
        dims_reassemble=[96, 192, 384, 768], dim_decoder=128, swiglu=False,
    ),
    "depthpro2-l": dict(
        embed_dim=1024, depth=24, num_heads=16,
        reassembled_blocks=[5, 11, 17, 23],
        cross_frame_blocks=[9, 11, 13, 15, 17, 19, 21, 23],
        dims_reassemble=[256, 512, 1024, 1024], dim_decoder=256, swiglu=False,
    ),
    "depthpro2-h": dict(
        embed_dim=1280, depth=32, num_heads=20,
        reassembled_blocks=[7, 15, 23, 31],
        cross_frame_blocks=[11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31],
        dims_reassemble=[256, 512, 1024, 1024], dim_decoder=256, swiglu=True,
    ),
}

# Mirrors FOVEstimator / FOVHead defaults in the upstream network/fov.py.
FOV = dict(
    embed_dim=384, depth=12, num_heads=6, num_prefix=5,
    tapped_blocks=[2, 5, 8, 11], cross_frame_blocks=[5, 7, 9, 11],
    dim=248, head_depth=2, head_heads=4, pool_stride=2,
    max_short_side=512.0, min_deg=1.0, max_deg=179.0,
)

ROPE_TEMPERATURE = 100.0  # timm's DINOv3 rope temperature
INPUT_MULTIPLE = 32
PATCH_SIZE = 16


def convert(checkpoint: str, output: str, fov_checkpoint: str | None,
            preset: str | None, quantize: str = "f32") -> None:
    print(f"Loading checkpoint: {checkpoint}")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)

    # Derive what shapes tell us, and cross-check the preset table.
    embed = int(state["encoder.patch_embed.proj.weight"].shape[0])
    max_block = max(
        int(k.split(".")[2]) for k in state if k.startswith("encoder.blocks.")
    )
    depth = max_block + 1
    dims = [int(state[f"encoder.reassemble.{i}.0.weight"].shape[0]) for i in range(4)]
    dim_decoder = int(state["decoder.convs.0.weight"].shape[0])
    num_prefix = 1 + int(state["encoder.reg_token"].shape[1])

    name = os.path.basename(checkpoint)
    chosen = preset or next((p for p in PRESETS if p in name), None)
    if chosen is None:
        sys.exit(f"Error: cannot infer the preset from {name!r}; pass --preset "
                 f"({'|'.join(PRESETS)}).")
    table = PRESETS[chosen]
    for key, value in (("embed_dim", embed), ("depth", depth),
                       ("dims_reassemble", dims), ("dim_decoder", dim_decoder)):
        if table[key] != value:
            sys.exit(f"Error: {chosen} table says {key}={table[key]}, checkpoint has {value}.")
    print(f"Preset: {chosen} (embed_dim={embed}, depth={depth}, heads={table['num_heads']})")

    swiglu_hidden = 0
    if table["swiglu"]:
        swiglu_hidden = int(state["encoder.blocks.0.mlp.fc1_g.weight"].shape[0])

    fov = None
    if fov_checkpoint:
        print(f"Loading FOV checkpoint: {fov_checkpoint}")
        fov_state = torch.load(fov_checkpoint, map_location="cpu", weights_only=True)
        fov = {f"fov.{k}": v for k, v in fov_state.items()}
        fov_embed = int(fov_state["trunk.patch_embed.proj.weight"].shape[0])
        if fov_embed != FOV["embed_dim"]:
            sys.exit(f"Error: FOV trunk embed_dim {fov_embed} != expected {FOV['embed_dim']}.")

    print(f"Adding {len(state) + len(fov or {})} tensors...")
    # Tensor names are kept as in the checkpoints; ggml reverses shapes on load,
    # so PyTorch [cout, cin, kh, kw] lands as the [kw, kh, cin, cout] ggml ops
    # expect, and [out, in] weights as [in, out].
    gguf = GGUFWriter(output, "Depth Pro 2")
    gguf.add_key_value("general.architecture", "depth_pro_2", GGUFValueType.STRING)
    gguf.add_key_value("general.name", "Depth Pro 2", GGUFValueType.STRING)
    gguf.add_key_value("depth_pro_2.preset", chosen, GGUFValueType.STRING)
    gguf.add_key_value("depth_pro_2.embed_dim", embed, GGUFValueType.UINT32)
    gguf.add_key_value("depth_pro_2.depth", depth, GGUFValueType.UINT32)
    gguf.add_key_value("depth_pro_2.num_heads", table["num_heads"], GGUFValueType.UINT32)
    gguf.add_key_value("depth_pro_2.patch_size", PATCH_SIZE, GGUFValueType.UINT32)
    gguf.add_key_value("depth_pro_2.num_prefix", num_prefix, GGUFValueType.UINT32)
    gguf.add_key_value("depth_pro_2.reassembled_blocks", table["reassembled_blocks"],
                       GGUFValueType.ARRAY, GGUFValueType.INT32)
    gguf.add_key_value("depth_pro_2.cross_frame_blocks", table["cross_frame_blocks"],
                       GGUFValueType.ARRAY, GGUFValueType.INT32)
    gguf.add_key_value("depth_pro_2.dims_reassemble", table["dims_reassemble"],
                       GGUFValueType.ARRAY, GGUFValueType.UINT32)
    gguf.add_key_value("depth_pro_2.dim_decoder", dim_decoder, GGUFValueType.UINT32)
    gguf.add_key_value("depth_pro_2.input_multiple", INPUT_MULTIPLE, GGUFValueType.UINT32)
    gguf.add_key_value("depth_pro_2.rope_temperature", ROPE_TEMPERATURE, GGUFValueType.FLOAT32)
    gguf.add_key_value("depth_pro_2.swiglu_mlp", table["swiglu"], GGUFValueType.BOOL)
    if swiglu_hidden:
        gguf.add_key_value("depth_pro_2.swiglu_hidden", swiglu_hidden, GGUFValueType.UINT32)

    if fov is not None:
        gguf.add_key_value("depth_pro_2.has_fov", True, GGUFValueType.BOOL)
        gguf.add_key_value("depth_pro_2.fov_embed_dim", FOV["embed_dim"], GGUFValueType.UINT32)
        gguf.add_key_value("depth_pro_2.fov_depth", FOV["depth"], GGUFValueType.UINT32)
        gguf.add_key_value("depth_pro_2.fov_num_heads", FOV["num_heads"], GGUFValueType.UINT32)
        gguf.add_key_value("depth_pro_2.fov_num_prefix", FOV["num_prefix"], GGUFValueType.UINT32)
        gguf.add_key_value("depth_pro_2.fov_tapped_blocks", FOV["tapped_blocks"],
                           GGUFValueType.ARRAY, GGUFValueType.INT32)
        gguf.add_key_value("depth_pro_2.fov_cross_frame_blocks", FOV["cross_frame_blocks"],
                           GGUFValueType.ARRAY, GGUFValueType.INT32)
        gguf.add_key_value("depth_pro_2.fov_dim", FOV["dim"], GGUFValueType.UINT32)
        gguf.add_key_value("depth_pro_2.fov_head_depth", FOV["head_depth"], GGUFValueType.UINT32)
        gguf.add_key_value("depth_pro_2.fov_head_heads", FOV["head_heads"], GGUFValueType.UINT32)
        gguf.add_key_value("depth_pro_2.fov_pool_stride", FOV["pool_stride"], GGUFValueType.UINT32)
        gguf.add_key_value("depth_pro_2.fov_max_short_side", FOV["max_short_side"],
                           GGUFValueType.FLOAT32)
        gguf.add_key_value("depth_pro_2.fov_min_deg", FOV["min_deg"], GGUFValueType.FLOAT32)
        gguf.add_key_value("depth_pro_2.fov_max_deg", FOV["max_deg"], GGUFValueType.FLOAT32)
    else:
        gguf.add_key_value("depth_pro_2.has_fov", False, GGUFValueType.BOOL)

    def add(name: str, tensor):
        data = tensor.detach().cpu().numpy().astype(np.float32)
        if quantize == "f16":
            data = data.astype(np.float16)
        gguf.add_tensor(name, data)

    for k in sorted(state.keys()):
        add(k, state[k])
    if fov is not None:
        for k in sorted(fov.keys()):
            add(k, fov[k])

    gguf.write_header_to_file()
    gguf.write_kv_data_to_file()
    gguf.write_tensors_to_file()
    gguf.close()

    print(f"Done! File size: {os.path.getsize(output) / (1024 * 1024):.1f} MB")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", help="Depth Pro 2 .pt checkpoint")
    parser.add_argument("output", help="Output GGUF file path")
    parser.add_argument("--fov", default=None, help="FOV estimator .pt checkpoint")
    parser.add_argument("--preset", default=None, choices=sorted(PRESETS),
                        help="Preset name (inferred from the file name by default)")
    parser.add_argument("--quantize", choices=["f32", "f16"], default="f32")
    args = parser.parse_args()

    if not os.path.exists(args.checkpoint):
        sys.exit(f"Error: not found: {args.checkpoint}")
    if args.fov and not os.path.exists(args.fov):
        sys.exit(f"Error: not found: {args.fov}")

    convert(args.checkpoint, args.output, args.fov, args.preset, args.quantize)


if __name__ == "__main__":
    main()
