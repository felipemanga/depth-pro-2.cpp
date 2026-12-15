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

// Geometry of a DINOv3 EVA trunk (the main encoder or the FOV estimator's trunk).
struct BackboneGeometry {
    uint32_t embed_dim  = 0;
    uint32_t num_heads  = 0;
    uint32_t patch_size = 16;
    uint32_t num_prefix = 5;  // 1 class + 4 register tokens
};

// DINOv3 rotary embeddings for a patch grid, computed on the host.
// sin/cos are (n_tokens, head_dim) row-major in the rotate-half layout:
// band k of axis 0 (rows) occupies columns [k] and [dim/2 + k], band k of
// axis 1 (cols) columns [dim/4 + k] and [3*dim/4 + k].
struct RopeEmbedding {
    int64_t n = 0;      // gh * gw patch tokens
    int64_t dim = 0;    // head_dim
    std::vector<float> sin;
    std::vector<float> cos;
};

// periods = temperature^(2k/(dim/2)) for k < dim/4; centered coords normalized
// by max(gh, gw) and mapped to [-1, 1]; angles = 2*pi*coord/period.
RopeEmbedding build_rope(int64_t gh, int64_t gw, int64_t dim, float temperature);

// Create the RoPE graph-input tensors: [head_dim, 1, n_tokens], broadcastable
// over the attention heads when multiplied with [head_dim, heads, n_tokens].
void make_rope_inputs(ggml_context* ctx, const RopeEmbedding& rope,
                      ggml_tensor** sin_out, ggml_tensor** cos_out);

// One DINOv3 EVA block over tokens [seq, embed] (ne[0] = seq, seq = num_prefix + n),
// applying RoPE to the patch tokens (those after num_prefix). Returns [seq, embed].
ggml_tensor* eva_block(ggml_context* ctx, ggml_tensor* x, const ModelLoader& ml,
                       const std::string& prefix, int block_idx,
                       const BackboneGeometry& geo,
                       ggml_tensor* rope_sin, ggml_tensor* rope_cos);

// Patch-embed an image [W, H, 3, 1] and prepend the class and register tokens.
// Returns tokens [seq, embed].
ggml_tensor* embed_tokens(ggml_context* ctx, ggml_tensor* x_img, const ModelLoader& ml,
                          const std::string& trunk, const BackboneGeometry& geo);

// A (1, rows, cols) weight (class token, register token, query, prefix embed)
// as [rows, cols] in the token layout: ggml stores it reversed, so transpose.
ggml_tensor* weight_token_row(ggml_context* ctx, const ModelLoader& ml, const char* name,
                              int64_t rows, int64_t cols);

// The patch-only tokens (rows num_prefix..seq) of a token tensor, [n, embed].
ggml_tensor* patch_tokens(ggml_context* ctx, ggml_tensor* x, uint32_t num_prefix);

// Replace x_out's prefix rows with x_in's prefix rows: cross-frame blocks keep
// the input class and register tokens. Both are [seq, embed].
ggml_tensor* freeze_prefix(ggml_context* ctx, ggml_tensor* x_in, ggml_tensor* x_out,
                           uint32_t num_prefix);

} // namespace dp2
