// Copyright 2026 depth-pro-2.cpp contributors
// Licensed under the Apache License, Version 2.0

#pragma once
#include "model.hpp"
#include <vector>

struct ggml_context;
struct ggml_tensor;

namespace dp2 {

// Depth Pro 2's DPT decoder: fuse the 4-level reassembled pyramid, highest
// resolution first, into features at 1/2 of the input resolution.
// Each encoding is [W_l, H_l, dims_reassemble[l], 1], level 0 highest resolution.
// Returns [W/2, H/2, dim_decoder, 1].
ggml_tensor* dpt_decoder(ggml_context* ctx, const std::vector<ggml_tensor*>& encodings,
                         const ModelLoader& ml, const DP2Config& cfg);

// The inverse depth head: full-resolution inverse depth normalized by the focal
// length. Input [W/2, H/2, dim_decoder, 1]; returns [W, H, 1, 1].
ggml_tensor* inverse_depth_head(ggml_context* ctx, ggml_tensor* x,
                                const ModelLoader& ml, const DP2Config& cfg);

} // namespace dp2
