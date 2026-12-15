// Copyright 2026 depth-pro-2.cpp contributors
// Licensed under the Apache License, Version 2.0

#pragma once
#include "model.hpp"
#include "image.hpp"
#include "fov.hpp"
#include <memory>
#include <string>
#include <vector>

namespace dp2 {

class DepthStream;

// One image's prediction, mirroring depth_pro_2's infer() output.
struct Prediction {
    int width = 0, height = 0;
    // Inverse depth normalized by the focal length: f_px / (width * depth),
    // row-major H*W. Infinite where depth is infinite (sky).
    std::vector<float> inverse_depth;
    // Depth in meters along the optical axis; empty when no focal length is known.
    std::vector<float> depth;
    float focallength_px = 0.0f;
    bool has_focal = false;
};

// Normalize an RGB image to ImageNet statistics, mirroring the Python
// reference's to_normalized_tensor, and optionally replicate-pad its bottom
// and right edges to a multiple of 32 (predict_inverse_depth's padding).
// Output layout is [Wp, Hp, 3, 1] as ggml's conv2d expects: channel-major,
// then row-major within a channel.
void normalize_image(const Image& image, int pad_w, int pad_h, std::vector<float>& out);

// Depth Pro 2: metric depth for photos, on top of ggml backends.
//
// The library never decodes files itself: callers pass pixel buffers (Image),
// so video front-ends can decode frames with whatever they like and hand them
// to the same entry points.
class DepthPro2 {
public:
    DepthPro2();
    ~DepthPro2();
    DepthPro2(DepthPro2&&) noexcept;
    DepthPro2& operator=(DepthPro2&&) noexcept;

    bool load(const std::string& gguf_path);
    const DP2Config& config() const;
    const char* device_name() const;

    void set_num_threads(int n);

    // Predict one image at its native resolution (padded internally to a
    // multiple of 32). f_px > 0 uses the given focal length in pixels;
    // otherwise the FOV head estimates one when the model carries it.
    Prediction predict(const Image& image, float f_px = 0.0f);

    // Predict a clip of same-size images with cross-frame attention, the
    // buffered video mode's encoder stage: mirrors the Python reference's
    // predict_inverse_depth(stack(frames)). The frames attend to each other
    // in the cross-frame blocks. Returns per-frame inverse depth at the
    // original resolution, frame-major (T * w * h, each frame row-major).
    // False on mismatched frame sizes or a failed graph.
    bool predict_clip(const std::vector<Image>& frames, std::vector<float>& inverse_depth);

    // The FOV head's estimate for one frame: horizontal and vertical FoV in
    // degrees, the Python reference's FOVEstimator.forward output. False when
    // the model carries no FOV head or the estimate fails.
    bool estimate_fov(const Image& image, FovAngles& angles);

    // Open a buffered-mode video session over this model, mirroring the
    // Python reference's model.stream(window, overlap, f_px, mode="buffered").
    // The model must outlive the returned session. f_px > 0 fixes the focal
    // length; otherwise the session estimates one from the FOV head, keeping
    // the median estimate once window frames are in. window >= 1 and
    // 0 <= overlap < window are required; on invalid arguments this returns
    // null and logs.
    std::unique_ptr<DepthStream> stream(int window, int overlap, float f_px = 0.0f);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace dp2
