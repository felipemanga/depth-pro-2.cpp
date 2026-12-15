// Copyright 2026 depth-pro-2.cpp contributors
// Licensed under the Apache License, Version 2.0

#include "fov.hpp"
#include "encoder.hpp"
#include "vision_ops.hpp"
#include "backend.hpp"
#include "common.hpp"
#include "ggml.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <string>
#include <algorithm>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace dp2 {

namespace {

constexpr float MAX_ASPECT = 1.7778f;

// Python's round(): nearest, ties to even.
int py_round(double x) {
    const double fl = std::floor(x);
    const double diff = x - fl;
    if (diff > 0.5) return (int)fl + 1;
    if (diff < 0.5) return (int)fl;
    const long long f = (long long)fl;
    return (f % 2 == 0) ? (int)f : (int)f + 1;
}

bool in_set(const std::vector<int32_t>& set, int v) {
    return std::find(set.begin(), set.end(), v) != set.end();
}

// A timm vision_transformer.Block: norm-first attention (fused qkv with bias,
// no rope, no LayerScale) plus an MLP, both residual. Manual batched attention
// keeps it portable across backends (head_dim 62 is not flash-friendly).
ggml_tensor* timm_block(ggml_context* ctx, ggml_tensor* x, const ModelLoader& ml,
                        const std::string& p, uint32_t dim, uint32_t heads) {
    const int64_t seq = x->ne[0];
    const int64_t d = (int64_t)dim;
    const int64_t hd = d / (int64_t)heads;

    ggml_tensor* n1 = layer_norm(ctx, x,
        clone_weight(ctx, ml, (p + "norm1.weight").c_str()),
        clone_weight(ctx, ml, (p + "norm1.bias").c_str()), 1e-5f);
    ggml_tensor* qkv = linear(ctx, n1, ml,
        (p + "attn.qkv.weight").c_str(), (p + "attn.qkv.bias").c_str());

    ggml_tensor* qkv_t = ggml_cont(ctx, ggml_transpose(ctx, qkv));
    const size_t col_nb = qkv_t->nb[1];
    const size_t esz = ggml_element_size(qkv_t);
    ggml_tensor* q = ggml_cont(ctx, ggml_view_2d(ctx, qkv_t, d, seq, col_nb, 0));
    ggml_tensor* k = ggml_cont(ctx, ggml_view_2d(ctx, qkv_t, d, seq, col_nb, d * esz));
    ggml_tensor* v = ggml_cont(ctx, ggml_view_2d(ctx, qkv_t, d, seq, col_nb, 2 * d * esz));

    // [d, seq] -> [hd, heads, seq] -> batched layouts for mul_mat.
    // ggml_permute(a, i0, i1, i2, i3) sends source axis i to destination axis i.
    ggml_tensor* q_r = ggml_reshape_3d(ctx, q, hd, (int64_t)heads, seq);
    ggml_tensor* k_r = ggml_reshape_3d(ctx, k, hd, (int64_t)heads, seq);
    ggml_tensor* v_r = ggml_reshape_3d(ctx, v, hd, (int64_t)heads, seq);
    ggml_tensor* q_t = ggml_cont(ctx, ggml_permute(ctx, q_r, 0, 2, 1, 3)); // [hd, seq, heads]
    ggml_tensor* k_t = ggml_cont(ctx, ggml_permute(ctx, k_r, 0, 2, 1, 3)); // [hd, seq, heads]
    ggml_tensor* v_t = ggml_cont(ctx, ggml_permute(ctx, v_r, 1, 2, 0, 3)); // [seq, hd, heads]

    q_t = ggml_scale(ctx, q_t, 1.0f / std::sqrt((float)hd));
    ggml_tensor* scores = ggml_mul_mat(ctx, q_t, k_t);        // [seq_q, seq_k, heads]
    ggml_tensor* scores_t = ggml_cont(ctx, ggml_permute(ctx, scores, 1, 0, 2, 3)); // [seq_k, ...]
    ggml_tensor* probs = ggml_soft_max(ctx, scores_t);
    ggml_tensor* out = ggml_mul_mat(ctx, probs, v_t);         // [seq_q, hd, heads]

    // [seq, hd, heads] reshapes to [seq, heads*hd] in PyTorch's feature order.
    ggml_tensor* out_flat = ggml_reshape_2d(ctx, out, seq, d);
    ggml_tensor* proj = linear(ctx, out_flat, ml,
        (p + "attn.proj.weight").c_str(), (p + "attn.proj.bias").c_str());
    x = ggml_add(ctx, x, proj);

    ggml_tensor* n2 = layer_norm(ctx, x,
        clone_weight(ctx, ml, (p + "norm2.weight").c_str()),
        clone_weight(ctx, ml, (p + "norm2.bias").c_str()), 1e-5f);
    ggml_tensor* m = mlp(ctx, n2, ml,
        (p + "mlp.fc1.weight").c_str(), (p + "mlp.fc1.bias").c_str(),
        (p + "mlp.fc2.weight").c_str(), (p + "mlp.fc2.bias").c_str());
    return ggml_add(ctx, x, m);
}

// sincos_2d of fov.py, laid out for ggml add: element (m, c) of the (M, dim)
// array at m + c*M, m = h2*gw2 + w2 row-major over the pooled grid.
std::vector<float> build_sincos(int64_t gh2, int64_t gw2, int64_t dim) {
    const int64_t M = gh2 * gw2;
    const int64_t nf = dim / 4;  // frequencies per axis
    std::vector<float> out((size_t)M * dim, 0.0f);
    const float g = (float)std::max<int64_t>(gh2, gw2);
    // freq = pi * 2^linspace(0, 7, nf)
    std::vector<float> freq(nf);
    for (int64_t k = 0; k < nf; ++k) {
        freq[k] = (float)M_PI * std::pow(2.0f, 7.0f * (float)k / (float)(nf - 1));
    }
    std::vector<float> ys(gh2), xs(gw2);
    for (int64_t i = 0; i < gh2; ++i) ys[i] = ((float)i + 0.5f - (float)gh2 / 2.0f) / g;
    for (int64_t j = 0; j < gw2; ++j) xs[j] = ((float)j + 0.5f - (float)gw2 / 2.0f) / g;
    for (int64_t h2 = 0; h2 < gh2; ++h2) {
        for (int64_t w2 = 0; w2 < gw2; ++w2) {
            const int64_t m = h2 * gw2 + w2;
            const float yy = ys[h2], xx = xs[w2];
            for (int64_t k = 0; k < nf; ++k) {
                const float ay = yy * freq[k], ax = xx * freq[k];
                out[m + k * M]           = std::sin(ay);
                out[m + (nf + k) * M]    = std::cos(ay);
                out[m + (2 * nf + k) * M]  = std::sin(ax);
                out[m + (3 * nf + k) * M]  = std::cos(ax);
            }
        }
    }
    return out;
}

} // namespace

FovGeometry fov_geometry(int w, int h, float max_short_side) {
    FovGeometry g;
    const int min_side = std::min(h, w);
    const int short_side = std::max(32, std::min((int)max_short_side, min_side / 32 * 32));
    const double scale = (double)short_side / (double)min_side;
    g.new_h = std::max(32, py_round((double)h * scale / 32.0) * 32);
    g.new_w = std::max(32, py_round((double)w * scale / 32.0) * 32);
    g.crop_w = g.new_w;
    g.crop_h = g.new_h;
    const int lo = std::min(g.new_h, g.new_w);
    const int hi = std::max(g.new_h, g.new_w);
    if ((double)hi <= (double)MAX_ASPECT * (double)lo) {
        return g;  // no crop
    }
    const int keep = std::max(32, (int)(MAX_ASPECT * lo) / 32 * 32);
    const int off = (hi - keep) / 2;
    g.cropped = true;
    if (g.new_w > g.new_h) {  // landscape: crop the width
        g.crop_w = keep;
        g.crop_off_w = off;
    } else {                   // portrait: crop the height
        g.crop_h = keep;
        g.crop_off_h = off;
    }
    return g;
}

ggml_tensor* fov_logits(ggml_context* ctx, ggml_tensor* x_img, const ModelLoader& ml,
                        const DP2Config& cfg, const FovGeometry& geo) {
    const BackboneGeometry trunk{cfg.fov_embed_dim, cfg.fov_num_heads, 16, cfg.fov_num_prefix};
    const int64_t embed = (int64_t)cfg.fov_embed_dim;
    const int64_t heads = (int64_t)cfg.fov_num_heads;
    const int64_t hd = embed / heads;

    // Resize (bilinear, antialiased, PyTorch's default align_corners=False).
    ggml_tensor* img = interpolate_bilinear(ctx, x_img, geo.new_w, geo.new_h, true);
    // Centre-crop frames wider than 16:9 on their long side. img is
    // [W, H, 3, 1]; the crop is a 3-D view so the channel axis survives (a
    // 2-D view would drop it to ne[2]=1 and read only the first channel's
    // bytes of each row, since the channel stride is nb[2], not nb[1]).
    if (geo.cropped) {
        if (geo.new_w > geo.new_h) {
            img = ggml_cont(ctx, ggml_view_3d(ctx, img, geo.crop_w, geo.new_h, 3,
                                              img->nb[1], img->nb[2],
                                              (size_t)geo.crop_off_w * img->nb[0]));
        } else {
            img = ggml_cont(ctx, ggml_view_3d(ctx, img, geo.new_w, geo.crop_h, 3,
                                              img->nb[1], img->nb[2],
                                              (size_t)geo.crop_off_h * img->nb[1]));
        }
    }

    // Trunk: patch embed, blocks with rope, prefix frozen in cross-frame blocks,
    // tapped blocks concatenated along the feature axis.
    const int64_t gh = img->ne[1] / 16, gw = img->ne[0] / 16;
    const RopeEmbedding rope = build_rope(gh, gw, hd, cfg.rope_temperature);
    ggml_tensor* rope_sin = nullptr, *rope_cos = nullptr;
    make_rope_inputs(ctx, rope, &rope_sin, &rope_cos);

    ggml_tensor* tokens = embed_tokens(ctx, img, ml, "fov.trunk.", trunk);
    std::vector<ggml_tensor*> taps;
    for (uint32_t i = 0; i < cfg.fov_depth; ++i) {
        ggml_tensor* in = tokens;
        tokens = eva_block(ctx, tokens, ml, "fov.trunk.blocks.", (int)i, trunk, rope_sin, rope_cos);
        if (in_set(cfg.fov_cross_frame_blocks, (int)i)) {
            tokens = freeze_prefix(ctx, in, tokens, trunk.num_prefix);
        }
        if (in_set(cfg.fov_tapped_blocks, (int)i)) {
            taps.push_back(tokens);
        }
    }
    ggml_tensor* tapped = taps[0];
    for (size_t i = 1; i < taps.size(); ++i) {
        tapped = ggml_concat(ctx, tapped, taps[i], 1);
    }
    // tapped: [seq_f, num_taps * embed]

    // FOVHead: per-tap LayerNorm, project, pool the patch grid, add the
    // sincos code, prepend the query and the embedded prefix, run the blocks.
    const int64_t seq_f = tapped->ne[0];
    const int64_t n_taps = (int64_t)taps.size();
    const int64_t dim = (int64_t)cfg.fov_dim;
    ggml_tensor* normed = nullptr;
    for (int64_t i = 0; i < n_taps; ++i) {
        // Tap i occupies columns [i*embed, (i+1)*embed) of the feature axis,
        // whose stride is nb[1]; the offset must skip i*embed *columns*.
        ggml_tensor* tap = ggml_view_2d(ctx, tapped, seq_f, embed, tapped->nb[1],
                                        (size_t)i * embed * tapped->nb[1]);
        ggml_tensor* t = layer_norm(ctx, tap,
            clone_weight(ctx, ml, ("fov.head.tap_norms." + std::to_string(i) + ".weight").c_str()),
            clone_weight(ctx, ml, ("fov.head.tap_norms." + std::to_string(i) + ".bias").c_str()),
            1e-5f);
        normed = normed ? ggml_concat(ctx, normed, t, 1) : t;
    }
    ggml_tensor* proj = linear(ctx, normed, ml, "fov.head.proj.weight", "fov.head.proj.bias");

    const int64_t npt = (int64_t)cfg.fov_num_prefix;
    const int64_t n = seq_f - npt;
    ggml_tensor* prefix = ggml_view_2d(ctx, proj, npt, dim, proj->nb[1], 0);
    ggml_tensor* patches = ggml_cont(ctx, ggml_view_2d(ctx, proj, n, dim, proj->nb[1],
                                                       (size_t)npt * proj->nb[0]));

    // [n, dim] -> [gw, gh, dim, 1] -> pooled -> [M, dim] + sincos.
    ggml_tensor* grid = ggml_reshape_4d(ctx, patches, gw, gh, dim, 1);
    const int stride = (int)cfg.fov_pool_stride;
    ggml_tensor* pooled = avg_pool2d(ctx, grid, stride, stride);
    const int64_t gw2 = gw / stride, gh2 = gh / stride;
    const int64_t M = gw2 * gh2;
    ggml_tensor* pooled_flat = ggml_reshape_2d(ctx, pooled, M, dim);
    std::vector<float> sincos = build_sincos(gh2, gw2, dim);
    ggml_tensor* sincos_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, M, dim);
    add_graph_input(sincos_t, sincos.data(), sincos.size() * sizeof(float));
    ggml_tensor* x = ggml_add(ctx, pooled_flat, sincos_t);

    // (1, k, dim) weights: ggml stores them reversed, so weight_token_row
    // transposes them into the token layout.
    ggml_tensor* query = weight_token_row(ctx, ml, "fov.head.query", 1, dim);
    ggml_tensor* prefix_embed = weight_token_row(ctx, ml, "fov.head.prefix_embed", npt, dim);
    ggml_tensor* prefix_e = ggml_add(ctx, prefix, prefix_embed);
    x = ggml_concat(ctx, ggml_concat(ctx, query, prefix_e, 0), x, 0);

    for (uint32_t i = 0; i < cfg.fov_head_depth; ++i) {
        x = timm_block(ctx, x, ml,
            "fov.head.blocks." + std::to_string(i) + ".", dim, cfg.fov_head_heads);
    }
    ggml_tensor* first = ggml_view_2d(ctx, x, 1, dim, x->nb[1], 0);
    ggml_tensor* normed_out = layer_norm(ctx, first,
        clone_weight(ctx, ml, "fov.head.norm.weight"),
        clone_weight(ctx, ml, "fov.head.norm.bias"), 1e-5f);
    return linear(ctx, normed_out, ml, "fov.head.out.weight", "fov.head.out.bias");
}

FovAngles fov_deg_to_angles(const float logits[2], const DP2Config& cfg,
                            const FovGeometry& geo, int src_w, int src_h) {
    const float span = cfg.fov_max_deg - cfg.fov_min_deg;
    const auto sigmoid = [](float z) { return 1.0f / (1.0f + std::exp(-z)); };
    float hfov = cfg.fov_min_deg + sigmoid(logits[0]) * span;
    float vfov = cfg.fov_min_deg + sigmoid(logits[1]) * span;
    if (!geo.cropped) {
        return {hfov, vfov};
    }
    // crop_angles_to_full: the crop's angles at the same focal length, for the
    // full frame. crop_in_source = (crop_h * height / full_h, crop_w * width / full_w).
    const double ch = (double)geo.crop_h * src_h / geo.new_h;
    const double cw = (double)geo.crop_w * src_w / geo.new_w;
    const double ah = hfov * M_PI / 180.0, av = vfov * M_PI / 180.0;
    const double fx = (cw / 2.0) / std::tan(ah / 2.0);
    const double fy = (ch / 2.0) / std::tan(av / 2.0);
    const double oh = 2.0 * std::atan((src_h / 2.0) / fy) * 180.0 / M_PI;
    const double ow = 2.0 * std::atan((src_w / 2.0) / fx) * 180.0 / M_PI;
    return {(float)ow, (float)oh};
}

float angles_to_focal_px(const FovAngles& a, int w, int h) {
    // median_focal_length_px for a single frame: the shorter side's angle.
    if (w < h) {
        return 0.5f * w / std::tan(a.hfov_deg * (float)M_PI / 180.0f / 2.0f);
    }
    return 0.5f * h / std::tan(a.vfov_deg * (float)M_PI / 180.0f / 2.0f);
}

} // namespace dp2
