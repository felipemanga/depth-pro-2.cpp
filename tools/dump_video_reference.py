#!/usr/bin/env python3
"""Dump frames + Python references for buffered-video validation of depth-pro-2.cpp.

Decodes the first F frames of a video (PyAV, upright, exactly like cli.predict_video),
resizes them to a multiple-of-32 resolution, and dumps:

    <out>/frames/meta.txt   "W H F"
    <out>/frames/uint8.raw  F*H*W*3 uint8 RGB row-major (the shared input)
    <out>/frames/norm.f32   F*3*H*W float32, Python-normalized (CHW per frame)
    <out>/clip/inverse_depth.f32   T*H*W  encoder-stage reference (predict_inverse_depth)
    <out>/stream/inverse_depth.f32 F*H*W  session-stage reference (DepthStream buffered)
    <out>/stream/depth.f32         F*H*W  metric depth (zeros where no focal)
    <out>/stream/focal.f32         F      per-emitted-frame focal (NaN where none)
    <out>/stream/meta.txt          "W H F"

Run from the ml-depth-pro-2 checkout (it provides torch, PyAV and the package);
the C++ side is tools/dump_video.cpp, and tools/compare_video.py compares the two:
    .venv/bin/python <this-repo>/tools/dump_video_reference.py \
        --video assets/example.mp4 --out /tmp/clipref \
        --width 640 --height 480 --frames 12 --clip 4 --window 4 --overlap 2
    <depth-pro-2.cpp>/build/dump_video <depth-pro-2.cpp>/depthpro2-s.gguf \
        /tmp/clipref/frames /tmp/cppclip --mode all --window 4 --overlap 2
    python3 <this-repo>/tools/compare_video.py /tmp/clipref /tmp/cppclip --stage both
"""
import argparse
from pathlib import Path

import av
import numpy as np
import torch
import torch.nn.functional as Fn

from depth_pro_2.model import create_model_and_transforms
from depth_pro_2.streaming import DepthStream
from depth_pro_2.utils import upright


def resize_uint8(img: np.ndarray, w: int, h: int) -> np.ndarray:
    """Bilinear+antialiased resize of an RGB uint8 (H, W, 3) array, like the FOV resize."""
    x = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).unsqueeze(0).float()
    x = Fn.interpolate(x, size=(h, w), mode="bilinear", antialias=True)
    y = x.squeeze(0).permute(1, 2, 0).mul_(255.0).round_().clamp_(0, 255).to(torch.uint8)
    return np.ascontiguousarray(y.numpy())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--frames", type=int, default=12, help="frames to decode (F)")
    ap.add_argument("--clip", type=int, default=4, help="clip length T for the encoder reference")
    ap.add_argument("--window", type=int, default=4)
    ap.add_argument("--overlap", type=int, default=2)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    out = Path(args.out)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    (out / "clip").mkdir(parents=True, exist_ok=True)
    (out / "stream").mkdir(parents=True, exist_ok=True)
    W, H, F = args.width, args.height, args.frames
    assert W % 32 == 0 and H % 32 == 0, "width/height must be multiples of 32"

    # 1. Decode frames exactly like cli.predict_video, then resize.
    raw = []
    with av.open(str(args.video)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        for frame in container.decode(stream):
            if len(raw) >= F:
                break
            raw.append(resize_uint8(upright(frame), W, H))
    assert len(raw) == F, f"decoded {len(raw)} frames, wanted {F}"
    buf = np.stack(raw).astype(np.uint8)  # (F, H, W, 3)
    buf.tofile(out / "frames" / "uint8.raw")
    (out / "frames" / "meta.txt").write_text(f"{W} {H} {F}\n")
    print(f"frames: {F} x {W}x{H} uint8 -> {out / 'frames' / 'uint8.raw'}")

    # 2. Model + the exact transform the single-image path uses.
    net, transform = create_model_and_transforms("depthpro2-s", args.device, torch.float32)
    frames = [transform(r) for r in raw]  # list of (3, H, W) float32

    # Dump the Python-normalized frames for the bit-exact input check.
    norm = torch.stack(frames).numpy().astype(np.float32)  # (F, 3, H, W)
    norm.tofile(out / "frames" / "norm.f32")

    # 3. Encoder-stage reference: predict_inverse_depth on the stacked clip.
    T = args.clip
    assert T <= F
    with torch.no_grad():
        inv_clip = net.predict_inverse_depth(torch.stack(frames[:T]))  # (T, H, W)
    inv_clip.float().cpu().numpy().astype(np.float32).tofile(out / "clip" / "inverse_depth.f32")
    print(f"clip reference: T={T} -> {out / 'clip' / 'inverse_depth.f32'}")

    # 4. Session-stage reference: DepthStream(buffered), f_px=None (FOV estimated).
    sess = DepthStream(net, args.window, args.overlap, None, mode="buffered")
    preds = []
    for f in frames:
        preds.extend(sess.step(f))
    preds.extend(sess.flush())
    assert len(preds) == F, f"session emitted {len(preds)} predictions, wanted {F}"
    inv = np.stack([p["inverse_depth"].float().cpu().numpy() for p in preds]).astype(np.float32)
    dep = np.stack([
        p["depth"].float().cpu().numpy() if p["depth"] is not None
        else np.zeros((H, W), dtype=np.float32)
        for p in preds
    ]).astype(np.float32)
    foc = np.array([
        np.nan if p["focallength_px"] is None else float(p["focallength_px"])
        for p in preds
    ], dtype=np.float32)
    inv.tofile(out / "stream" / "inverse_depth.f32")
    dep.tofile(out / "stream" / "depth.f32")
    foc.tofile(out / "stream" / "focal.f32")
    (out / "stream" / "meta.txt").write_text(f"{W} {H} {F}\n")
    print(f"session reference: window={args.window} overlap={args.overlap} "
          f"focal[0]={foc[0]:.2f} focal[-1]={foc[-1]:.2f} -> {out / 'stream'}")


if __name__ == "__main__":
    main()
