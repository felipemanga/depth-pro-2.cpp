// Copyright 2026 depth-pro-2.cpp contributors
// Licensed under the Apache License, Version 2.0

#pragma once
#include "model.hpp"
#include <vector>
#include <string>
#include <cstdint>

struct ggml_context;
struct ggml_tensor;

namespace dp2 {

// Linear (fully-connected): y = x @ W^T + b
// W shape: [out_features, in_features] (row-major, as in PyTorch state dict)
ggml_tensor* linear(ggml_context* ctx, ggml_tensor* x,
                    const ModelLoader& ml, const char* w_name, const char* b_name);

// Conv2d: y = conv2d(x, W, b, kernel, stride, padding)
// W shape: [out_ch, in_ch/groups, kh, kw] — automatically transposed to ggml layout
ggml_tensor* conv2d(ggml_context* ctx, ggml_tensor* x,
                    const ModelLoader& ml, const char* w_name, const char* b_name,
                    int kernel_h, int kernel_w,
                    int stride_h, int stride_w,
                    int pad_h, int pad_w);

// ConvTranspose2d (deconv): upsampling convolution
// W shape: [in_ch, out_ch/groups, kh, kw] — automatically transposed to ggml layout
ggml_tensor* conv_transpose2d(ggml_context* ctx, ggml_tensor* x,
                              const ModelLoader& ml, const char* w_name, const char* b_name,
                              int kernel_h, int kernel_w,
                              int stride_h, int stride_w);

// LayerNorm: LN(x, weight, bias, eps). x is [seq, embed]; normalization is over embed.
ggml_tensor* layer_norm(ggml_context* ctx, ggml_tensor* x,
                        ggml_tensor* weight, ggml_tensor* bias, float eps = 1e-5f);

// GELU activation (exact, erf-based, matching nn.GELU(approximate='none'))
ggml_tensor* gelu(ggml_context* ctx, ggml_tensor* x);

// ReLU activation
ggml_tensor* relu(ggml_context* ctx, ggml_tensor* x);

// MLP: fc1 -> gelu -> fc2
ggml_tensor* mlp(ggml_context* ctx, ggml_tensor* x,
                 const ModelLoader& ml,
                 const char* fc1_w_name, const char* fc1_b_name,
                 const char* fc2_w_name, const char* fc2_b_name);

// LayerScale: element-wise multiplication by gamma
ggml_tensor* layer_scale(ggml_context* ctx, ggml_tensor* x, ggml_tensor* gamma);

// ResidualConvUnit: relu -> conv3x3 -> relu -> conv3x3 -> + residual
// Matches Depth Pro 2's decoder ResidualBlock.
ggml_tensor* residual_conv_unit(ggml_context* ctx, ggml_tensor* x,
                                 const ModelLoader& ml,
                                 const char* conv1_w_name, const char* conv1_b_name,
                                 const char* conv2_w_name, const char* conv2_b_name);

// Average pooling 2D over the spatial dims of a [W, H, C, N] tensor.
ggml_tensor* avg_pool2d(ggml_context* ctx, ggml_tensor* x, int k, int stride);

// Bilinear resize (optionally antialiased) of a [W, H, C, N] tensor to (target_w, target_h).
ggml_tensor* interpolate_bilinear(ggml_context* ctx, ggml_tensor* x,
                                  int target_w, int target_h, bool antialias);

// Rotate-half RoPE applied to q or k of shape [head_dim, num_heads, num_tokens],
// where sin/cos are [head_dim, 1, num_tokens] (half layout, duplicated bands).
// Tokens are rotated as: out = x*cos + concat(-x2, x1)*sin, x1 = x[:head_dim/2], x2 = x[head_dim/2:].
ggml_tensor* apply_rope(ggml_context* ctx, ggml_tensor* x,
                        ggml_tensor* sin_emb, ggml_tensor* cos_emb);

} // namespace dp2
