// Copyright 2026 depth-pro-2.cpp contributors
// Licensed under the Apache License, Version 2.0

#pragma once
#include "model.hpp"
#include <cstdint>

struct ggml_context;
struct ggml_tensor;

namespace dp2 {

// The FOV estimator's resize and crop geometry for a w x h frame, mirroring
// FOVEstimator.input_size and .resize: the short side is capped at
// max_short_side and floored to a multiple of 32; frames wider than 16:9 are
// centre-cropped on their long side to a multiple of 32.
struct FovGeometry {
    int new_w = 0, new_h = 0;              // resize target, before any crop
    int crop_w = 0, crop_h = 0;            // after the crop (== new when uncropped)
    int crop_off_w = 0, crop_off_h = 0;    // crop offsets (0 when uncropped)
    bool cropped = false;
};
FovGeometry fov_geometry(int w, int h, float max_short_side);

// Build the FOV estimation graph from the normalized original image
// [W, H, 3, 1]: resize, crop, the ViT trunk with tapped blocks, and the
// attention head. Returns the two FoV logits of the (possibly cropped) frame,
// [1, 2] — the caller converts them to degrees and back to the full frame.
ggml_tensor* fov_logits(ggml_context* ctx, ggml_tensor* x_img, const ModelLoader& ml,
                        const DP2Config& cfg, const FovGeometry& geo);

// sigmoid-mapped FoV degrees of a (possibly cropped) frame, converted back to
// the full frame's angles at the same focal length, and then the focal length
// in pixels at the lower median of the two (a single frame: its own value).
struct FovAngles { float hfov_deg = 0.0f, vfov_deg = 0.0f; };
FovAngles fov_deg_to_angles(const float logits[2], const DP2Config& cfg,
                            const FovGeometry& geo, int src_w, int src_h);
float angles_to_focal_px(const FovAngles& a, int w, int h);

} // namespace dp2
