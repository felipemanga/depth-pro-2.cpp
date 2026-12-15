// Copyright 2026 depth-pro-2.cpp contributors
// Licensed under the Apache License, Version 2.0

#include "predict.hpp"
#include "backend.hpp"
#include "ggml_graph.hpp"
#include "vision_ops.hpp"
#include "encoder.hpp"
#include "decoder.hpp"
#include "fov.hpp"
#include "common.hpp"
#include "ggml.h"
#include <algorithm>
#include <cmath>
#include <string>

namespace dp2 {

namespace {

constexpr float IMAGENET_MEAN[3] = {0.485f, 0.456f, 0.406f};
constexpr float IMAGENET_STD[3]  = {0.229f, 0.224f, 0.225f};

bool in_list(const std::vector<int32_t>& list, int v) {
    return std::find(list.begin(), list.end(), v) != list.end();
}

// Normalize an RGB image to ImageNet statistics and optionally replicate-pad
// its bottom and right edges to a multiple of 32, in the [W, H, 3, 1] layout
// ggml's conv2d expects. Mirrors to_normalized_tensor + predict_inverse_depth.
std::vector<float> preprocess(const Image& img, int pad_w, int pad_h) {
    const int W = img.w, H = img.h;
    const int Wp = W + pad_w, Hp = H + pad_h;
    std::vector<float> out((size_t)Wp * Hp * 3);
    for (int c = 0; c < 3; ++c) {
        const float mean = IMAGENET_MEAN[c], std_dev = IMAGENET_STD[c];
        for (int y = 0; y < Hp; ++y) {
            const uint8_t* row = img.row(std::min(y, H - 1));
            for (int x = 0; x < Wp; ++x) {
                const uint8_t px = row[std::min(x, W - 1) * 3 + c];
                out[x + (size_t)y * Wp + (size_t)c * Wp * Hp] = (px / 255.0f - mean) / std_dev;
            }
        }
    }
    return out;
}

// One reassemble level: 1x1 projection, then the level's upsampling or stride.
ggml_tensor* reassemble_level(ggml_context* ctx, ggml_tensor* feat,
                              const ModelLoader& ml, const DP2Config& cfg, int level) {
    const std::string p = "encoder.reassemble." + std::to_string(level) + ".";
    ggml_tensor* y = conv2d(ctx, feat, ml,
        (p + "0.weight").c_str(), (p + "0.bias").c_str(), 1, 1, 1, 1, 0, 0);
    if (level == 0) {          // 1/16 -> 1/4
        y = conv_transpose2d(ctx, y, ml,
            (p + "1.weight").c_str(), (p + "1.bias").c_str(), 4, 4, 4, 4);
    } else if (level == 1) {   // 1/16 -> 1/8
        y = conv_transpose2d(ctx, y, ml,
            (p + "1.weight").c_str(), (p + "1.bias").c_str(), 2, 2, 2, 2);
    } else if (level == 3) {   // 1/16 -> 1/32
        y = conv2d(ctx, y, ml,
            (p + "1.weight").c_str(), (p + "1.bias").c_str(), 3, 3, 2, 2, 1, 1);
    }                          // level 2: 1/16, projection only
    return y;
}

} // namespace

struct DepthPro2::Impl {
    ModelLoader ml;
    int n_threads = 0;
};

DepthPro2::DepthPro2() : impl_(std::make_unique<Impl>()) {}
DepthPro2::~DepthPro2() = default;
DepthPro2::DepthPro2(DepthPro2&&) noexcept = default;
DepthPro2& DepthPro2::operator=(DepthPro2&&) noexcept = default;

bool DepthPro2::load(const std::string& gguf_path) {
    if (!impl_->ml.load(gguf_path)) {
        DP2_LOG("failed to load %s", gguf_path.c_str());
        return false;
    }
    const DP2Config& cfg = impl_->ml.config();
    if (cfg.reassembled_blocks.size() != 4 || cfg.dims_reassemble.size() != 4) {
        DP2_LOG("model metadata incomplete (reassembled_blocks/dims_reassemble)");
        return false;
    }
    return true;
}

const DP2Config& DepthPro2::config() const { return impl_->ml.config(); }
const char* DepthPro2::device_name() const { return global_backend().device_name(); }
void DepthPro2::set_num_threads(int n) { impl_->n_threads = n; dp2::set_num_threads(n); }

Prediction DepthPro2::predict(const Image& image, float f_px) {
    const DP2Config& cfg = impl_->ml.config();
    ModelLoader& ml = impl_->ml;
    Prediction pred;
    pred.width = image.w;
    pred.height = image.h;

    // Round up to a multiple of `mult`. C++'s % truncates toward zero, so
    // (-dim) % mult goes negative for a dimension that is not already aligned
    // (e.g. -1080 % 32 == -24), shrinking the image and causing an
    // out-of-bounds read in the output copy below. (mult - dim % mult) % mult
    // is always in [0, mult).
    const int mult = (int)cfg.input_multiple;
    const int pad_w = (mult - image.w % mult) % mult;
    const int pad_h = (mult - image.h % mult) % mult;
    const int Wp = image.w + pad_w, Hp = image.h + pad_h;

    // Focal length: given, else the FOV estimator on the original frame.
    bool have_focal = f_px > 0.0f;
    if (!have_focal && cfg.has_fov) {
        std::vector<float> x_fov = preprocess(image, 0, 0);
        const FovGeometry geo = fov_geometry(image.w, image.h, cfg.fov_max_short_side);
        std::vector<float> logits;
        const bool ok = run_graph(0, impl_->n_threads,
            [&](ggml_context* ctx) -> ggml_tensor* {
                ggml_tensor* x_img = graph_input_tensor(ctx, GGML_TYPE_F32, 4,
                    (int64_t[]){image.w, image.h, 3, 1},
                    x_fov.data(), x_fov.size() * sizeof(float));
                return fov_logits(ctx, x_img, ml, cfg, geo);
            }, logits);
        if (!ok || logits.size() < 2) {
            DP2_LOG("FOV estimation failed");
            return pred;
        }
        const FovAngles a = fov_deg_to_angles(logits.data(), cfg, geo, image.w, image.h);
        f_px = angles_to_focal_px(a, image.w, image.h);
        have_focal = true;
    }

    // Main graph: patch embed -> blocks -> pyramid -> decoder -> head.
    const int gh = Hp / (int)cfg.patch_size, gw = Wp / (int)cfg.patch_size;
    std::vector<float> inv_full;
    const BackboneGeometry geo_main{cfg.embed_dim, cfg.num_heads, cfg.patch_size, cfg.num_prefix};
    std::vector<float> x_main = preprocess(image, pad_w, pad_h);
    const bool ok = run_graph(0, impl_->n_threads,
        [&](ggml_context* ctx) -> ggml_tensor* {
            ggml_tensor* x_img = graph_input_tensor(ctx, GGML_TYPE_F32, 4,
                (int64_t[]){Wp, Hp, 3, 1},
                x_main.data(), x_main.size() * sizeof(float));
            const RopeEmbedding rope =
                build_rope(gh, gw, cfg.embed_dim / cfg.num_heads, cfg.rope_temperature);
            ggml_tensor* rope_sin = nullptr, *rope_cos = nullptr;
            make_rope_inputs(ctx, rope, &rope_sin, &rope_cos);

            ggml_tensor* tokens = embed_tokens(ctx, x_img, ml, "encoder.", geo_main);
            std::vector<ggml_tensor*> taps;  // patch-only tokens of tapped blocks
            for (uint32_t i = 0; i < cfg.depth; ++i) {
                ggml_tensor* in = tokens;
                tokens = eva_block(ctx, tokens, ml, "encoder.blocks.", (int)i,
                                   geo_main, rope_sin, rope_cos);
                if (in_list(cfg.cross_frame_blocks, (int)i)) {
                    tokens = freeze_prefix(ctx, in, tokens, cfg.num_prefix);
                }
                if (in_list(cfg.reassembled_blocks, (int)i)) {
                    taps.push_back(patch_tokens(ctx, tokens, cfg.num_prefix));
                }
            }

            std::vector<ggml_tensor*> encodings;
            for (size_t l = 0; l < taps.size(); ++l) {
                ggml_tensor* feat = ggml_reshape_4d(ctx, taps[l], gw, gh, cfg.embed_dim, 1);
                encodings.push_back(reassemble_level(ctx, feat, ml, cfg, (int)l));
            }
            ggml_tensor* decoded = dpt_decoder(ctx, encodings, ml, cfg);
            return inverse_depth_head(ctx, decoded, ml, cfg);  // [Wp, Hp, 1, 1]
        }, inv_full);

    if (!ok) {
        DP2_LOG("main graph failed");
        return pred;
    }

    // Crop the padded output back to the original size.
    pred.inverse_depth.assign((size_t)image.w * image.h, 0.0f);
    for (int y = 0; y < image.h; ++y) {
        for (int x = 0; x < image.w; ++x) {
            pred.inverse_depth[(size_t)y * image.w + x] = inv_full[(size_t)y * Wp + x];
        }
    }

    pred.has_focal = have_focal;
    pred.focallength_px = have_focal ? f_px : 0.0f;
    if (have_focal) {
        // depth = f_px / (width * inverse_depth), the original width.
        pred.depth.assign(pred.inverse_depth.size(), 0.0f);
        const float denom_w = (float)image.w;
        for (size_t i = 0; i < pred.inverse_depth.size(); ++i) {
            pred.depth[i] = f_px / (denom_w * pred.inverse_depth[i]);
        }
    }
    return pred;
}

} // namespace dp2
