// Copyright 2026 depth-pro-2.cpp contributors
// Licensed under the Apache License, Version 2.0

#include "vision_ops.hpp"
#include "backend.hpp"
#include "ggml.h"
#include "common.hpp"
#include <cassert>
#include <cmath>

namespace dp2 {

ggml_tensor* linear(ggml_context* ctx, ggml_tensor* x,
                    const ModelLoader& ml, const char* w_name, const char* b_name) {
    // GGUF stores weight in ggml order: [in_features, out_features]
    // ggml_mul_mat(a, b) contracts over ne[0]: result[i, j] = sum_k a[k, i] * b[k, j]
    // x: [seq, in_features] -> x_t: [in_features, seq]; W: [in_features, out_features]
    ggml_tensor* W = clone_weight(ctx, ml, w_name);
    ggml_tensor* x_t = ggml_cont(ctx, ggml_transpose(ctx, x));
    ggml_tensor* y = ggml_mul_mat(ctx, W, x_t);
    y = ggml_cont(ctx, ggml_transpose(ctx, y));
    ggml_tensor* b = clone_weight_opt(ctx, ml, b_name);
    if (b) {
        ggml_tensor* b_2d = ggml_reshape_2d(ctx, b, 1, ggml_nelements(b));
        y = ggml_add(ctx, y, b_2d);
    }
    return y;
}

ggml_tensor* conv2d(ggml_context* ctx, ggml_tensor* x,
                    const ModelLoader& ml, const char* w_name, const char* b_name,
                    int kernel_h, int kernel_w,
                    int stride_h, int stride_w,
                    int pad_h, int pad_w) {
    // ggml_conv_2d rounds the im2col'd input to fp16 (and the mul_mat then
    // rounds the weights with it), costing ~1e-3 relative per conv. Rebuild
    // it in exact fp32: im2col(F32) + mul_mat + reshape/permute, as
    // ggml_conv_2d does internally.
    // W: PyTorch [OC, IC, KH, KW] -> ggml [KW, KH, IC, OC] after the GGUF
    // shape reversal, which ggml_im2col expects.
    ggml_tensor* W = clone_weight(ctx, ml, w_name);
    ggml_tensor* im2col = ggml_im2col(ctx, W, x, stride_w, stride_h, pad_w, pad_h, 1, 1,
                                      true, GGML_TYPE_F32);  // [IC*KH*KW, OW, OH, N]
    ggml_tensor* mm = ggml_mul_mat(ctx,
        ggml_reshape_2d(ctx, im2col, im2col->ne[0],
                        im2col->ne[3] * im2col->ne[2] * im2col->ne[1]),
        ggml_reshape_2d(ctx, W, W->ne[0] * W->ne[1] * W->ne[2], W->ne[3]));
    ggml_tensor* y = ggml_reshape_4d(ctx, mm, im2col->ne[1], im2col->ne[2],
                                     im2col->ne[3], W->ne[3]);  // [OW, OH, N, OC]
    y = ggml_cont(ctx, ggml_permute(ctx, y, 0, 1, 3, 2));       // [OW, OH, OC, N]

    ggml_tensor* b = clone_weight_opt(ctx, ml, b_name);
    if (b) {
        ggml_tensor* b_4d = ggml_reshape_4d(ctx, b, 1, 1, ggml_nelements(b), 1);
        y = ggml_add(ctx, y, b_4d);
    }
    return y;
}

ggml_tensor* conv_transpose2d(ggml_context* ctx, ggml_tensor* x,
                              const ModelLoader& ml, const char* w_name, const char* b_name,
                              int kernel_h, int kernel_w,
                              int stride_h, int stride_w) {
    // PyTorch [in_ch, out_ch, kh, kw] -> ggml [kw, kh, out_ch, in_ch], the layout
    // ggml_conv_transpose_2d_p0 expects (kernel ne[2] is the output channels).
    ggml_tensor* W = clone_weight(ctx, ml, w_name);
    ggml_tensor* y = ggml_conv_transpose_2d_p0(ctx, W, x, stride_w);

    ggml_tensor* b = clone_weight_opt(ctx, ml, b_name);
    if (b) {
        ggml_tensor* b_4d = ggml_reshape_4d(ctx, b, 1, 1, ggml_nelements(b), 1);
        y = ggml_add(ctx, y, b_4d);
    }
    return y;
}

ggml_tensor* layer_norm(ggml_context* ctx, ggml_tensor* x,
                        ggml_tensor* weight, ggml_tensor* bias, float eps) {
    // ggml_norm normalizes over dimension 0. Activations are [seq, embed],
    // so transpose to [embed, seq], normalize over embed, then transpose back.
    ggml_tensor* x_t = ggml_cont(ctx, ggml_transpose(ctx, x));
    ggml_tensor* y = ggml_norm(ctx, x_t, eps);

    ggml_tensor* w = ggml_reshape_2d(ctx, weight, ggml_nelements(weight), 1);
    ggml_tensor* b = ggml_reshape_2d(ctx, bias, ggml_nelements(bias), 1);
    y = ggml_mul(ctx, y, w);
    y = ggml_add(ctx, y, b);

    return ggml_cont(ctx, ggml_transpose(ctx, y));
}

ggml_tensor* gelu(ggml_context* ctx, ggml_tensor* x) {
    return ggml_gelu_erf(ctx, x);
}

ggml_tensor* relu(ggml_context* ctx, ggml_tensor* x) {
    return ggml_relu(ctx, x);
}

ggml_tensor* mlp(ggml_context* ctx, ggml_tensor* x,
                 const ModelLoader& ml,
                 const char* fc1_w_name, const char* fc1_b_name,
                 const char* fc2_w_name, const char* fc2_b_name) {
    ggml_tensor* y = linear(ctx, x, ml, fc1_w_name, fc1_b_name);
    y = gelu(ctx, y);
    y = linear(ctx, y, ml, fc2_w_name, fc2_b_name);
    return y;
}

ggml_tensor* layer_scale(ggml_context* ctx, ggml_tensor* x, ggml_tensor* gamma) {
    // Reshape gamma from [D] to [1, D] for broadcasting with [seq, D]
    ggml_tensor* g = ggml_reshape_2d(ctx, gamma, 1, ggml_nelements(gamma));
    return ggml_mul(ctx, x, g);
}

ggml_tensor* residual_conv_unit(ggml_context* ctx, ggml_tensor* x,
                                const ModelLoader& ml,
                                const char* conv1_w_name, const char* conv1_b_name,
                                const char* conv2_w_name, const char* conv2_b_name) {
    ggml_tensor* out = ggml_relu(ctx, x);
    out = conv2d(ctx, out, ml, conv1_w_name, conv1_b_name, 3, 3, 1, 1, 1, 1);
    out = ggml_relu(ctx, out);
    out = conv2d(ctx, out, ml, conv2_w_name, conv2_b_name, 3, 3, 1, 1, 1, 1);
    out = ggml_add(ctx, out, x);
    return out;
}

ggml_tensor* avg_pool2d(ggml_context* ctx, ggml_tensor* x, int k, int stride) {
    // x: [W, H, C, N]; pooling over the first two dimensions.
    return ggml_pool_2d(ctx, x, GGML_OP_POOL_AVG, k, k, stride, stride, 0.0f, 0.0f);
}

ggml_tensor* interpolate_bilinear(ggml_context* ctx, ggml_tensor* x,
                                  int target_w, int target_h, bool antialias) {
    uint32_t mode = GGML_SCALE_MODE_BILINEAR;
    if (antialias) mode |= GGML_SCALE_FLAG_ANTIALIAS;
    // align_corners=False (PyTorch's default) is ggml's default: no ALIGN_CORNERS flag.
    return ggml_interpolate(ctx, x, target_w, target_h, x->ne[2], x->ne[3], mode);
}

ggml_tensor* apply_rope(ggml_context* ctx, ggml_tensor* x,
                        ggml_tensor* sin_emb, ggml_tensor* cos_emb) {
    // x: [head_dim, num_heads, num_tokens]; sin/cos: [head_dim, 1, num_tokens].
    // Rotate-half layout: out = x*cos + concat(-x2, x1)*sin with x1 = x[:hd/2], x2 = x[hd/2:].
    const int64_t half = x->ne[0] / 2;
    ggml_tensor* x1 = ggml_view_3d(ctx, x, half, x->ne[1], x->ne[2],
                                   x->nb[1], x->nb[2], 0);
    ggml_tensor* x2 = ggml_view_3d(ctx, x, half, x->ne[1], x->ne[2],
                                   x->nb[1], x->nb[2], half * x->nb[0]);
    ggml_tensor* rot = ggml_concat(ctx, ggml_neg(ctx, x2), x1, 0);
    ggml_tensor* out = ggml_add(ctx,
        ggml_mul(ctx, x, cos_emb),
        ggml_mul(ctx, rot, sin_emb));
    return out;
}

} // namespace dp2
