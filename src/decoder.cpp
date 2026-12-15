// Copyright 2026 depth-pro-2.cpp contributors
// Licensed under the Apache License, Version 2.0

#include "decoder.hpp"
#include "vision_ops.hpp"
#include "common.hpp"
#include "ggml.h"
#include <string>

namespace dp2 {

namespace {

// FeatureFusionBlock2d: add the skip features, refine, and upsample 2x.
// x and skip are [W, H, dim, 1] at the same resolution.
ggml_tensor* feature_fusion(ggml_context* ctx, ggml_tensor* x, ggml_tensor* skip,
                            const ModelLoader& ml, int fusion_idx, bool with_skip) {
    const std::string p = "decoder.fusions." + std::to_string(fusion_idx) + ".";
    if (with_skip && skip) {
        // x = x + resnet1(skip)
        ggml_tensor* r1 = residual_conv_unit(ctx, skip, ml,
            (p + "resnet1.residual.1.weight").c_str(),
            (p + "resnet1.residual.1.bias").c_str(),
            (p + "resnet1.residual.3.weight").c_str(),
            (p + "resnet1.residual.3.bias").c_str());
        x = ggml_add(ctx, x, r1);
    }
    // x = resnet2(x)
    x = residual_conv_unit(ctx, x, ml,
        (p + "resnet2.residual.1.weight").c_str(),
        (p + "resnet2.residual.1.bias").c_str(),
        (p + "resnet2.residual.3.weight").c_str(),
        (p + "resnet2.residual.3.bias").c_str());
    // x = deconv(x); return out_conv(x)
    x = conv_transpose2d(ctx, x, ml,
        (p + "deconv.weight").c_str(), nullptr, 2, 2, 2, 2);
    return conv2d(ctx, x, ml,
        (p + "out_conv.weight").c_str(), (p + "out_conv.bias").c_str(), 1, 1, 1, 1, 0, 0);
}

} // namespace

ggml_tensor* dpt_decoder(ggml_context* ctx, const std::vector<ggml_tensor*>& encodings,
                         const ModelLoader& ml, const DP2Config& cfg) {
    const int n = (int)encodings.size();  // 4 levels
    // convs[i]: 3x3 projection of level i's reassembled features, no bias.
    std::vector<ggml_tensor*> projected(n);
    for (int i = 0; i < n; ++i) {
        projected[i] = conv2d(ctx, encodings[i], ml,
            ("decoder.convs." + std::to_string(i) + ".weight").c_str(), nullptr,
            3, 3, 1, 1, 1, 1);
    }
    // features = fusions[3](convs[3](encodings[3]))
    ggml_tensor* features = feature_fusion(ctx, projected[n - 1], nullptr, ml, n - 1, false);
    // for i in n-2 .. 0: features = fusions[i](features, convs[i](encodings[i]))
    for (int i = n - 2; i >= 0; --i) {
        features = feature_fusion(ctx, features, projected[i], ml, i, true);
    }
    return features;
}

ggml_tensor* inverse_depth_head(ggml_context* ctx, ggml_tensor* x,
                                const ModelLoader& ml, const DP2Config& cfg) {
    (void)cfg;
    // Sequential(Conv2d(d, d/2, 3, p1), ConvTranspose2d(d/2, d/2, 2, 2),
    //            Conv2d(d/2, 32, 3, p1), ReLU, Conv2d(32, 1, 1), ReLU)
    ggml_tensor* y = conv2d(ctx, x, ml, "head.0.weight", "head.0.bias", 3, 3, 1, 1, 1, 1);
    y = conv_transpose2d(ctx, y, ml, "head.1.weight", "head.1.bias", 2, 2, 2, 2);
    y = conv2d(ctx, y, ml, "head.2.weight", "head.2.bias", 3, 3, 1, 1, 1, 1);
    y = ggml_relu(ctx, y);
    y = conv2d(ctx, y, ml, "head.4.weight", "head.4.bias", 1, 1, 1, 1, 0, 0);
    return ggml_relu(ctx, y);
}

} // namespace dp2
