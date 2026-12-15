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
#include <cstring>
#include <string>

namespace dp2 {

namespace {

constexpr float IMAGENET_MEAN[3] = {0.485f, 0.456f, 0.406f};
constexpr float IMAGENET_STD[3]  = {0.229f, 0.224f, 0.225f};

bool in_list(const std::vector<int32_t>& list, int v) {
    return std::find(list.begin(), list.end(), v) != list.end();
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

void normalize_image(const Image& image, int pad_w, int pad_h, std::vector<float>& out) {
    // Normalize an RGB image to ImageNet statistics and optionally replicate-
    // pad its bottom and right edges to a multiple of 32, in the [W, H, 3, 1]
    // layout ggml's conv2d expects. Mirrors to_normalized_tensor +
    // predict_inverse_depth.
    const int W = image.w, H = image.h;
    const int Wp = W + pad_w, Hp = H + pad_h;
    out.assign((size_t)Wp * Hp * 3, 0.0f);
    for (int c = 0; c < 3; ++c) {
        const float mean = IMAGENET_MEAN[c], std_dev = IMAGENET_STD[c];
        for (int y = 0; y < Hp; ++y) {
            const uint8_t* row = image.row(std::min(y, H - 1));
            for (int x = 0; x < Wp; ++x) {
                const uint8_t px = row[std::min(x, W - 1) * 3 + c];
                out[x + (size_t)y * Wp + (size_t)c * Wp * Hp] = (px / 255.0f - mean) / std_dev;
            }
        }
    }
}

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

bool DepthPro2::estimate_fov(const Image& image, FovAngles& angles) {
    const DP2Config& cfg = impl_->ml.config();
    ModelLoader& ml = impl_->ml;
    if (!cfg.has_fov) return false;
    // The FOV head runs on the original frame: resize and crop are its own.
    std::vector<float> x_fov;
    normalize_image(image, 0, 0, x_fov);
    const FovGeometry geo = fov_geometry(image.w, image.h, cfg.fov_max_short_side);
    std::vector<float> logits;
    const bool ok = run_graph(0, impl_->n_threads,
        [&](ggml_context* ctx) -> ggml_tensor* {
            ggml_tensor* x_img = graph_input_tensor(ctx, GGML_TYPE_F32, 4,
                (int64_t[]){image.w, image.h, 3, 1},
                x_fov.data(), x_fov.size() * sizeof(float));
            return fov_logits(ctx, x_img, ml, cfg, geo);
        }, logits);
    if (!ok || logits.size() < 2) return false;
    angles = fov_deg_to_angles(logits.data(), cfg, geo, image.w, image.h);
    return true;
}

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
        FovAngles a;
        if (!estimate_fov(image, a)) {
            DP2_LOG("FOV estimation failed");
            return pred;
        }
        f_px = angles_to_focal_px(a, image.w, image.h);
        have_focal = true;
    }

    // Main graph: patch embed -> blocks -> pyramid -> decoder -> head.
    const int gh = Hp / (int)cfg.patch_size, gw = Wp / (int)cfg.patch_size;
    std::vector<float> inv_full;
    const BackboneGeometry geo_main{cfg.embed_dim, cfg.num_heads, cfg.patch_size, cfg.num_prefix};
    std::vector<float> x_main;
    normalize_image(image, pad_w, pad_h, x_main);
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

bool DepthPro2::predict_clip(const std::vector<Image>& frames, std::vector<float>& inverse_depth) {
    const DP2Config& cfg = impl_->ml.config();
    ModelLoader& ml = impl_->ml;
    if (frames.empty()) {
        DP2_LOG("predict_clip: empty clip");
        return false;
    }
    const int w = frames[0].w, h = frames[0].h;
    for (const Image& f : frames) {
        if (f.w != w || f.h != h) {
            DP2_LOG("predict_clip: frames of differing sizes");
            return false;
        }
    }
    const int T = (int)frames.size();
    const int mult = (int)cfg.input_multiple;
    const int pad_w = (mult - w % mult) % mult;
    const int pad_h = (mult - h % mult) % mult;
    const int Wp = w + pad_w, Hp = h + pad_h;
    const int gh = Hp / (int)cfg.patch_size, gw = Wp / (int)cfg.patch_size;
    const int64_t n_patch = (int64_t)gh * gw;
    const int64_t embed = (int64_t)cfg.embed_dim;
    const int64_t npt = (int64_t)cfg.num_prefix;

    std::vector<std::vector<float>> xs(T);
    for (int t = 0; t < T; ++t) normalize_image(frames[t], pad_w, pad_h, xs[t]);

    std::vector<float> inv_full((size_t)T * Wp * Hp, 0.0f);
    const BackboneGeometry geo_main{cfg.embed_dim, cfg.num_heads, cfg.patch_size, cfg.num_prefix};
    const bool ok = run_graph(0, impl_->n_threads,
        [&](ggml_context* ctx) -> ggml_tensor* {
            // One input tensor per frame.
            std::vector<ggml_tensor*> x_imgs(T);
            for (int t = 0; t < T; ++t) {
                x_imgs[t] = graph_input_tensor(ctx, GGML_TYPE_F32, 4,
                    (int64_t[]){Wp, Hp, 3, 1},
                    xs[t].data(), xs[t].size() * sizeof(float));
            }

            const RopeEmbedding rope =
                build_rope(gh, gw, cfg.embed_dim / cfg.num_heads, cfg.rope_temperature);
            ggml_tensor* rope_sin = nullptr, *rope_cos = nullptr;
            make_rope_inputs(ctx, rope, &rope_sin, &rope_cos);
            // The merged cross-frame sequence's rope: the grid's rope repeated
            // per frame (Python: rope.repeat(num_frames, ...)).
            RopeEmbedding rope_m;
            rope_m.n = rope.n * T;
            rope_m.dim = rope.dim;
            rope_m.sin.resize((size_t)rope.sin.size() * T);
            rope_m.cos.resize((size_t)rope.cos.size() * T);
            for (int t = 0; t < T; ++t) {
                std::memcpy(rope_m.sin.data() + (size_t)t * rope.sin.size(),
                            rope.sin.data(), rope.sin.size() * sizeof(float));
                std::memcpy(rope_m.cos.data() + (size_t)t * rope.cos.size(),
                            rope.cos.data(), rope.cos.size() * sizeof(float));
            }
            ggml_tensor* rope_sin_m = nullptr, *rope_cos_m = nullptr;
            make_rope_inputs(ctx, rope_m, &rope_sin_m, &rope_cos_m);

            // Embed each frame: patch tokens with the class and register tokens.
            std::vector<ggml_tensor*> tokens(T);
            for (int t = 0; t < T; ++t) {
                tokens[t] = embed_tokens(ctx, x_imgs[t], ml, "encoder.", geo_main);
            }

            std::vector<std::vector<ggml_tensor*>> taps(T);
            for (uint32_t i = 0; i < cfg.depth; ++i) {
                if (in_list(cfg.cross_frame_blocks, (int)i)) {
                    // Python's cross_frame_attention: one sequence of the
                    // frames' pooled prefix and all their patches, one block
                    // run over it, the attended patches split back per frame,
                    // each frame keeping its own input prefix.
                    std::vector<ggml_tensor*> prefixes(T), patches(T);
                    for (int t = 0; t < T; ++t) {
                        prefixes[t] = ggml_view_2d(ctx, tokens[t], npt, embed,
                                                   tokens[t]->nb[1], 0);
                        patches[t] = patch_tokens(ctx, tokens[t], npt);
                    }
                    // The pooled prefix: the mean of the frames' prefixes.
                    // ggml_scale needs a contiguous src; for T>1 the ggml_add
                    // chain produces one, but for T==1 the mean of a single
                    // frame is the frame's prefix itself, so copy the view
                    // contiguous and skip the scale (Python: mean over one).
                    ggml_tensor* pooled;
                    if (T == 1) {
                        pooled = ggml_cont(ctx, prefixes[0]);
                    } else {
                        pooled = prefixes[0];
                        for (int t2 = 1; t2 < T; ++t2) {
                            pooled = ggml_add(ctx, pooled, prefixes[t2]);
                        }
                        pooled = ggml_scale(ctx, pooled, 1.0f / (float)T);
                    }
                    ggml_tensor* merged = pooled;
                    for (int t = 0; t < T; ++t) {
                        merged = ggml_concat(ctx, merged, patches[t], 0);
                    }
                    ggml_tensor* attended = eva_block(ctx, merged, ml, "encoder.blocks.",
                                                      (int)i, geo_main, rope_sin_m, rope_cos_m);
                    ggml_tensor* att_patches = patch_tokens(ctx, attended, npt);
                    for (int t = 0; t < T; ++t) {
                        ggml_tensor* pv = ggml_view_2d(ctx, att_patches, n_patch, embed,
                                                       att_patches->nb[1],
                                                       (size_t)t * n_patch * att_patches->nb[0]);
                        tokens[t] = ggml_concat(ctx, prefixes[t], pv, 0);
                    }
                } else {
                    // Per-frame self-attention.
                    for (int t = 0; t < T; ++t) {
                        tokens[t] = eva_block(ctx, tokens[t], ml, "encoder.blocks.",
                                              (int)i, geo_main, rope_sin, rope_cos);
                    }
                }
                if (in_list(cfg.reassembled_blocks, (int)i)) {
                    for (int t = 0; t < T; ++t) {
                        taps[t].push_back(patch_tokens(ctx, tokens[t], npt));
                    }
                }
            }

            // Decode each frame: pyramid -> decoder -> inverse depth head.
            std::vector<ggml_tensor*> outs(T);
            for (int t = 0; t < T; ++t) {
                std::vector<ggml_tensor*> encodings;
                for (size_t l = 0; l < taps[t].size(); ++l) {
                    ggml_tensor* feat = ggml_reshape_4d(ctx, taps[t][l], gw, gh, embed, 1);
                    encodings.push_back(reassemble_level(ctx, feat, ml, cfg, (int)l));
                }
                ggml_tensor* decoded = dpt_decoder(ctx, encodings, ml, cfg);
                outs[t] = inverse_depth_head(ctx, decoded, ml, cfg);  // [Wp, Hp, 1, 1]
            }
            // Concatenate the frames' outputs along the width axis: frame t's
            // pixel (x, y) lands at (t*Wp + x) + y*T*Wp of the flat output.
            ggml_tensor* out = outs[0];
            for (int t = 1; t < T; ++t) out = ggml_concat(ctx, out, outs[t], 0);
            return out;
        }, inv_full);

    if (!ok) {
        DP2_LOG("clip graph failed");
        return false;
    }

    // Crop the padded output back to the original size, per frame.
    inverse_depth.assign((size_t)T * w * h, 0.0f);
    for (int t = 0; t < T; ++t) {
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                inverse_depth[(size_t)t * w * h + (size_t)y * w + x] =
                    inv_full[(size_t)(t * Wp + x) + (size_t)y * T * Wp];
            }
        }
    }
    return true;
}

} // namespace dp2
