// Copyright 2026 depth-pro-2.cpp contributors
// Licensed under the Apache License, Version 2.0

#include "encoder.hpp"
#include "vision_ops.hpp"
#include "backend.hpp"
#include "common.hpp"
#include "ggml.h"
#include <cmath>
#include <cstring>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace dp2 {

RopeEmbedding build_rope(int64_t gh, int64_t gw, int64_t dim, float temperature) {
    RopeEmbedding r;
    r.n = gh * gw;
    r.dim = dim;
    const int64_t nb = dim / 4;  // bands per axis
    r.sin.assign((size_t)r.n * dim, 0.0f);
    r.cos.assign((size_t)r.n * dim, 0.0f);

    // periods[k] = temperature^(2k/(dim/2)), k < dim/4 (timm RotaryEmbeddingDinoV3).
    std::vector<float> periods(nb);
    for (int64_t k = 0; k < nb; ++k) {
        periods[k] = std::pow(temperature, 2.0f * (float)k / (float)(dim / 2));
    }

    // Centered coords normalized by max(gh, gw) (normalize_coords="max"), mapped to [-1, 1].
    const float denom = (float)std::max<int64_t>(gh, gw);
    for (int64_t y = 0; y < gh; ++y) {
        const float ty = 2.0f * ((y + 0.5f) / denom) - 1.0f;
        for (int64_t x = 0; x < gw; ++x) {
            const float tx = 2.0f * ((x + 0.5f) / denom) - 1.0f;
            const int64_t s = y * gw + x;
            float* sin_row = r.sin.data() + s * dim;
            float* cos_row = r.cos.data() + s * dim;
            // angles flatten(1) of (2, nb): axis 0 (rows) bands first, then axis 1 (cols).
            for (int64_t k = 0; k < nb; ++k) {
                const float ay = 2.0f * (float)M_PI * ty / periods[k];
                const float ax = 2.0f * (float)M_PI * tx / periods[k];
                sin_row[k]      = std::sin(ay);
                sin_row[nb + k] = std::sin(ax);
                cos_row[k]      = std::cos(ay);
                cos_row[nb + k] = std::cos(ax);
            }
            // Rotate-half layout duplicates the bands: [f0..f(2nb-1), f0..f(2nb-1)].
            for (int64_t k = 0; k < 2 * nb; ++k) {
                sin_row[2 * nb + k] = sin_row[k];
                cos_row[2 * nb + k] = cos_row[k];
            }
        }
    }
    return r;
}

void make_rope_inputs(ggml_context* ctx, const RopeEmbedding& rope,
                      ggml_tensor** sin_out, ggml_tensor** cos_out) {
    // [head_dim, 1, n_tokens]: the host (n, dim) row-major arrays land as
    // element (d, 0, s) at d + s*dim, and broadcast over the heads in mul.
    *sin_out = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, rope.dim, 1, rope.n);
    *cos_out = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, rope.dim, 1, rope.n);
    add_graph_input(*sin_out, rope.sin.data(), rope.sin.size() * sizeof(float));
    add_graph_input(*cos_out, rope.cos.data(), rope.cos.size() * sizeof(float));
}

ggml_tensor* eva_block(ggml_context* ctx, ggml_tensor* x, const ModelLoader& ml,
                       const std::string& prefix, int block_idx,
                       const BackboneGeometry& geo,
                       ggml_tensor* rope_sin, ggml_tensor* rope_cos) {
    const std::string p = prefix + std::to_string(block_idx) + ".";
    const int64_t seq = x->ne[0];
    const int64_t embed = x->ne[1];
    const int64_t npt = (int64_t)geo.num_prefix;
    const int64_t n = seq - npt;
    const int64_t heads = (int64_t)geo.num_heads;
    const int64_t hd = embed / heads;

    // norm1 -> fused qkv (no bias in DINOv3 presets)
    ggml_tensor* y = layer_norm(ctx, x,
        clone_weight(ctx, ml, (p + "norm1.weight").c_str()),
        clone_weight(ctx, ml, (p + "norm1.bias").c_str()), 1e-5f);
    ggml_tensor* qkv = linear(ctx, y, ml, (p + "attn.qkv.weight").c_str(), nullptr);

    // Work in [3*embed, seq] so splitting Q/K/V by feature is contiguous.
    ggml_tensor* qkv_t = ggml_cont(ctx, ggml_transpose(ctx, qkv));
    const size_t col_nb = qkv_t->nb[1];
    const size_t esz = ggml_element_size(qkv_t);
    ggml_tensor* q = ggml_cont(ctx, ggml_view_2d(ctx, qkv_t, embed, seq, col_nb, 0));
    ggml_tensor* k = ggml_cont(ctx, ggml_view_2d(ctx, qkv_t, embed, seq, col_nb, embed * esz));
    ggml_tensor* v = ggml_cont(ctx, ggml_view_2d(ctx, qkv_t, embed, seq, col_nb, 2 * embed * esz));

    // [embed, seq] -> [hd, heads, seq]
    ggml_tensor* q_r = ggml_reshape_3d(ctx, q, hd, heads, seq);
    ggml_tensor* k_r = ggml_reshape_3d(ctx, k, hd, heads, seq);
    ggml_tensor* v_r = ggml_reshape_3d(ctx, v, hd, heads, seq);

    // RoPE on the patch tokens only; the prefix passes through unrotated.
    auto split = [&](ggml_tensor* t) -> ggml_tensor* {
        ggml_tensor* pre = ggml_view_3d(ctx, t, hd, heads, npt, t->nb[1], t->nb[2], 0);
        ggml_tensor* pat = ggml_view_3d(ctx, t, hd, heads, n, t->nb[1], t->nb[2], npt * t->nb[2]);
        ggml_tensor* rot = apply_rope(ctx, pat, rope_sin, rope_cos);
        return ggml_concat(ctx, pre, rot, 2);
    };
    ggml_tensor* q_full = split(q_r);
    ggml_tensor* k_full = split(k_r);

    // -> [hd, seq, heads, 1] for flash attention
    ggml_tensor* q_fa = ggml_cont(ctx, ggml_permute(ctx, q_full, 0, 2, 1, 3));
    ggml_tensor* k_fa = ggml_cont(ctx, ggml_permute(ctx, k_full, 0, 2, 1, 3));
    ggml_tensor* v_fa = ggml_cont(ctx, ggml_permute(ctx, v_r, 0, 2, 1, 3));

    const float scale = 1.0f / std::sqrt((float)hd);
    ggml_tensor* attn = ggml_flash_attn_ext(ctx, q_fa, k_fa, v_fa, nullptr, scale, 0.0f, 0.0f);
    // Force fp32 score accumulation. Backends like Vulkan default to fp16
    // accumulation for flash attention, which overflows (saturating at the
    // fp16 min) on this model's large attention scores.
    ggml_prec_set_acc(attn, GGML_PREC_F32);

    // res: [hd, heads, seq, 1] -> [seq, embed]
    ggml_tensor* attn_flat = ggml_reshape_2d(ctx, attn, embed, seq);
    attn_flat = ggml_cont(ctx, ggml_transpose(ctx, attn_flat));
    ggml_tensor* proj = linear(ctx, attn_flat, ml,
        (p + "attn.proj.weight").c_str(), (p + "attn.proj.bias").c_str());

    ggml_tensor* g1 = clone_weight(ctx, ml, (p + "gamma_1").c_str());
    x = ggml_add(ctx, x, layer_scale(ctx, proj, g1));

    ggml_tensor* y2 = layer_norm(ctx, x,
        clone_weight(ctx, ml, (p + "norm2.weight").c_str()),
        clone_weight(ctx, ml, (p + "norm2.bias").c_str()), 1e-5f);
    ggml_tensor* m = mlp(ctx, y2, ml,
        (p + "mlp.fc1.weight").c_str(), (p + "mlp.fc1.bias").c_str(),
        (p + "mlp.fc2.weight").c_str(), (p + "mlp.fc2.bias").c_str());
    ggml_tensor* g2 = clone_weight(ctx, ml, (p + "gamma_2").c_str());
    x = ggml_add(ctx, x, layer_scale(ctx, m, g2));
    return x;
}

ggml_tensor* embed_tokens(ggml_context* ctx, ggml_tensor* x_img, const ModelLoader& ml,
                          const std::string& trunk, const BackboneGeometry& geo) {
    // x_img: [W, H, 3, 1]; patch embed with a square kernel/stride.
    const int64_t pw = x_img->ne[0] / (int64_t)geo.patch_size;
    const int64_t ph = x_img->ne[1] / (int64_t)geo.patch_size;
    const int64_t embed = (int64_t)geo.embed_dim;
    const int ps = (int)geo.patch_size;
    ggml_tensor* patches = conv2d(ctx, x_img, ml,
        (trunk + "patch_embed.proj.weight").c_str(),
        (trunk + "patch_embed.proj.bias").c_str(), ps, ps, ps, ps, 0, 0);
    // [pw, ph, embed, 1] -> [ph*pw, embed], tokens in row-major (h-major) order.
    ggml_tensor* flat = ggml_reshape_2d(ctx, patches, pw * ph, embed);

    // The class and register tokens are stored as (1, k, embed): ggml reverses
    // them to [embed, k, 1], so transpose and copy before the token concat.
    ggml_tensor* cls = weight_token_row(ctx, ml, (trunk + "cls_token").c_str(), 1, embed);
    ggml_tensor* reg = weight_token_row(ctx, ml, (trunk + "reg_token").c_str(),
                                        (int64_t)geo.num_prefix - 1, embed);
    ggml_tensor* prefix = ggml_concat(ctx, cls, reg, 0);
    return ggml_concat(ctx, prefix, flat, 0);
}

ggml_tensor* weight_token_row(ggml_context* ctx, const ModelLoader& ml, const char* name,
                              int64_t rows, int64_t cols) {
    // A (1, rows, cols) weight -> [rows, cols] in the token layout (ne[0]=rows).
    ggml_tensor* w = clone_weight(ctx, ml, name);  // ne [cols, rows, 1]
    ggml_tensor* t = ggml_cont(ctx, ggml_transpose(ctx, w));
    return ggml_reshape_2d(ctx, t, rows, cols);
}

ggml_tensor* patch_tokens(ggml_context* ctx, ggml_tensor* x, uint32_t num_prefix) {
    // Rows num_prefix..seq of [seq, embed]: the patch-only tokens, [n, embed].
    // Contiguous, so callers may reshape it into a spatial grid.
    const int64_t npt = (int64_t)num_prefix;
    const int64_t n = x->ne[0] - npt;
    ggml_tensor* view = ggml_view_2d(ctx, x, n, x->ne[1], x->nb[1], npt * x->nb[0]);
    return ggml_cont(ctx, view);
}

ggml_tensor* freeze_prefix(ggml_context* ctx, ggml_tensor* x_in, ggml_tensor* x_out,
                           uint32_t num_prefix) {
    // Cross-frame blocks keep the input class and register tokens: the block's
    // prefix output is replaced by its input prefix (ml-depth-pro-2 semantics).
    const int64_t npt = (int64_t)num_prefix;
    const int64_t embed = x_out->ne[1];
    const int64_t n = x_out->ne[0] - npt;
    ggml_tensor* pre = ggml_view_2d(ctx, x_in, npt, embed, x_in->nb[1], 0);
    ggml_tensor* pat = ggml_view_2d(ctx, x_out, n, embed, x_out->nb[1], npt * x_out->nb[0]);
    return ggml_concat(ctx, pre, pat, 0);
}

} // namespace dp2
