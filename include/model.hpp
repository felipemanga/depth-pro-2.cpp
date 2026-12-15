// Copyright 2026 depth-pro-2.cpp contributors
// Licensed under the Apache License, Version 2.0

#pragma once
#include <string>
#include <vector>
#include <unordered_map>
#include <atomic>
#include <cstdint>

struct ggml_tensor;
struct ggml_context;
struct gguf_context;
struct ggml_backend_buffer;
typedef struct ggml_backend_buffer* ggml_backend_buffer_t;
struct ggml_backend;
typedef struct ggml_backend* ggml_backend_t;

namespace dp2 {

// Depth Pro 2 model config, read from GGUF metadata written by convert_to_gguf.py.
struct DP2Config {
    std::string preset;        // "depthpro2-s", "depthpro2-b", ...
    uint32_t embed_dim   = 0;  // backbone width, e.g. 384 for S
    uint32_t depth       = 0;  // backbone blocks
    uint32_t num_heads   = 0;
    uint32_t patch_size  = 16;
    uint32_t num_prefix  = 5;  // 1 class + 4 register tokens
    std::vector<int32_t> reassembled_blocks;    // 4 tapped block indices
    std::vector<int32_t> cross_frame_blocks;    // blocks attending across frames
    std::vector<uint32_t> dims_reassemble;      // 4 pyramid levels' channels
    uint32_t dim_decoder  = 0;
    uint32_t input_multiple = 32;
    float rope_temperature = 100.0f;

    // Field-of-view estimator: a ViT trunk plus a small attention head.
    bool has_fov = false;
    uint32_t fov_embed_dim = 0;
    uint32_t fov_depth     = 0;
    uint32_t fov_num_heads = 0;
    uint32_t fov_num_prefix = 5;
    std::vector<int32_t> fov_tapped_blocks;
    std::vector<int32_t> fov_cross_frame_blocks;
    // FOVHead
    uint32_t fov_dim = 248;
    uint32_t fov_head_depth = 2;
    uint32_t fov_head_heads = 4;
    uint32_t fov_pool_stride = 2;
    float fov_max_short_side = 512.0f;
    float fov_min_deg = 1.0f;
    float fov_max_deg = 179.0f;
};

class ModelLoader {
public:
    ModelLoader() = default;
    ~ModelLoader();

    bool load(const std::string& path);
    const DP2Config& config() const { return cfg_; }
    ggml_tensor* tensor(const std::string& name) const; // nullptr if absent
    ggml_context* ggml_ctx() const { return ctx_; }

    bool realize_weights(ggml_backend_t backend);
    bool weights_realized() const { return weights_realized_; }

private:
    DP2Config cfg_;
    gguf_context* gguf_ = nullptr;
    ggml_context* ctx_ = nullptr;
    ggml_backend_buffer_t weights_buf_ = nullptr;
    std::atomic<bool> weights_realized_{false};
    ggml_context* device_ctx_ = nullptr;
    std::unordered_map<std::string, ggml_tensor*> tensors_;
};

} // namespace dp2
