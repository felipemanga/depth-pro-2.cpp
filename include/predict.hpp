// Copyright 2026 depth-pro-2.cpp contributors
// Licensed under the Apache License, Version 2.0

#pragma once
#include "model.hpp"
#include "image.hpp"
#include <memory>
#include <string>
#include <vector>

namespace dp2 {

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

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace dp2
