// Copyright 2026 depth-pro-2.cpp contributors
// Licensed under the Apache License, Version 2.0

#include "model.hpp"
#include "common.hpp"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include <cstring>
#include <vector>
#include <utility>

namespace dp2 {

namespace {
static uint32_t kv_u32(gguf_context* g, const char* k, uint32_t d=0){
    int64_t id = gguf_find_key(g,k); return id<0 ? d : (uint32_t)gguf_get_val_u32(g,id);
}
static int32_t kv_i32(gguf_context* g, const char* k, int32_t d=0){
    int64_t id = gguf_find_key(g,k); return id<0 ? d : gguf_get_val_i32(g,id);
}
static float kv_f32(gguf_context* g, const char* k, float d=0){
    int64_t id = gguf_find_key(g,k); return id<0 ? d : gguf_get_val_f32(g,id);
}
static bool kv_bool(gguf_context* g, const char* k, bool d=false){
    int64_t id = gguf_find_key(g,k); return id<0 ? d : gguf_get_val_bool(g,id);
}
static std::string kv_str(gguf_context* g, const char* k, const char* d=""){
    int64_t id = gguf_find_key(g,k);
    return id<0 ? std::string(d) : std::string(gguf_get_val_str(g,id));
}
static std::vector<uint32_t> kv_u32_arr(gguf_context* g, const char* k){
    std::vector<uint32_t> out;
    int64_t id = gguf_find_key(g,k);
    if(id>=0 && gguf_get_arr_type(g,id)==GGUF_TYPE_UINT32){
        size_t n = gguf_get_arr_n(g,id);
        const uint32_t* a = (const uint32_t*)gguf_get_arr_data(g,id);
        out.assign(a, a+n);
    }
    return out;
}
static std::vector<int32_t> kv_i32_arr(gguf_context* g, const char* k){
    std::vector<int32_t> out;
    int64_t id = gguf_find_key(g,k);
    if(id>=0 && gguf_get_arr_type(g,id)==GGUF_TYPE_INT32){
        size_t n = gguf_get_arr_n(g,id);
        const int32_t* a = (const int32_t*)gguf_get_arr_data(g,id);
        out.assign(a, a+n);
    }
    return out;
}
} // namespace

ModelLoader::~ModelLoader(){
    if(weights_buf_) ggml_backend_buffer_free(weights_buf_);
    if(device_ctx_) ggml_free(device_ctx_);
    if(gguf_) gguf_free(gguf_); if(ctx_) ggml_free(ctx_);
}

bool ModelLoader::realize_weights(ggml_backend_t backend){
    if(weights_buf_) return true;
    if(!backend || !ctx_){ DP2_LOG("realize_weights: null backend/ctx"); return false; }

    if (ggml_backend_is_cpu(backend)) {
        void*  base = ggml_get_mem_buffer(ctx_);
        size_t size = ggml_get_mem_size(ctx_);
        weights_buf_ = ggml_backend_cpu_buffer_from_ptr(base, size);
        if(!weights_buf_){ DP2_LOG("realize_weights: buffer_from_ptr failed"); return false; }
        for(auto& kv : tensors_) kv.second->buffer = weights_buf_;
        weights_realized_ = true;
        return true;
    }

    // Device path
    const size_t n = tensors_.size();
    struct ggml_init_params dp = {
        /*.mem_size  =*/ ggml_tensor_overhead() * (n + 256),
        /*.mem_buffer=*/ nullptr,
        /*.no_alloc  =*/ true,
    };
    device_ctx_ = ggml_init(dp);
    if(!device_ctx_){ DP2_LOG("realize_weights: device ctx init failed"); return false; }

    std::vector<std::pair<ggml_tensor*, const void*>> ups; ups.reserve(n);
    std::unordered_map<std::string, ggml_tensor*> devmap; devmap.reserve(n);
    for (auto& kv : tensors_) {
        ggml_tensor* s = kv.second;
        ggml_tensor* d = ggml_new_tensor(device_ctx_, s->type, GGML_MAX_DIMS, s->ne);
        ggml_set_name(d, kv.first.c_str());
        devmap.emplace(kv.first, d);
        ups.emplace_back(d, s->data);
    }
    weights_buf_ = ggml_backend_alloc_ctx_tensors(device_ctx_, backend);
    if(!weights_buf_){ DP2_LOG("realize_weights: alloc_ctx_tensors failed"); return false; }
    for (auto& pr : ups)
        ggml_backend_tensor_set(pr.first, pr.second, 0, ggml_nbytes(pr.first));
    tensors_.swap(devmap);
    weights_realized_ = true;
    return true;
}

bool ModelLoader::load(const std::string& path){
    struct gguf_init_params p{ /*no_alloc*/false, /*ctx*/&ctx_ };
    gguf_ = gguf_init_from_file(path.c_str(), p);
    if(!gguf_){ DP2_LOG("gguf open failed: %s", path.c_str()); return false; }

    cfg_.preset                 = kv_str(gguf_, "depth_pro_2.preset");
    cfg_.embed_dim              = kv_u32(gguf_, "depth_pro_2.embed_dim");
    cfg_.depth                  = kv_u32(gguf_, "depth_pro_2.depth");
    cfg_.num_heads              = kv_u32(gguf_, "depth_pro_2.num_heads");
    cfg_.patch_size             = kv_u32(gguf_, "depth_pro_2.patch_size", 16);
    cfg_.num_prefix             = kv_u32(gguf_, "depth_pro_2.num_prefix", 5);
    cfg_.reassembled_blocks     = kv_i32_arr(gguf_, "depth_pro_2.reassembled_blocks");
    cfg_.cross_frame_blocks     = kv_i32_arr(gguf_, "depth_pro_2.cross_frame_blocks");
    cfg_.dims_reassemble        = kv_u32_arr(gguf_, "depth_pro_2.dims_reassemble");
    cfg_.dim_decoder            = kv_u32(gguf_, "depth_pro_2.dim_decoder");
    cfg_.input_multiple         = kv_u32(gguf_, "depth_pro_2.input_multiple", 32);
    cfg_.rope_temperature       = kv_f32(gguf_, "depth_pro_2.rope_temperature", 100.0f);

    cfg_.has_fov                = kv_bool(gguf_, "depth_pro_2.has_fov");
    cfg_.fov_embed_dim          = kv_u32(gguf_, "depth_pro_2.fov_embed_dim");
    cfg_.fov_depth              = kv_u32(gguf_, "depth_pro_2.fov_depth");
    cfg_.fov_num_heads          = kv_u32(gguf_, "depth_pro_2.fov_num_heads");
    cfg_.fov_num_prefix         = kv_u32(gguf_, "depth_pro_2.fov_num_prefix", 5);
    cfg_.fov_tapped_blocks      = kv_i32_arr(gguf_, "depth_pro_2.fov_tapped_blocks");
    cfg_.fov_cross_frame_blocks = kv_i32_arr(gguf_, "depth_pro_2.fov_cross_frame_blocks");
    cfg_.fov_dim                = kv_u32(gguf_, "depth_pro_2.fov_dim", 248);
    cfg_.fov_head_depth         = kv_u32(gguf_, "depth_pro_2.fov_head_depth", 2);
    cfg_.fov_head_heads         = kv_u32(gguf_, "depth_pro_2.fov_head_heads", 4);
    cfg_.fov_pool_stride        = kv_u32(gguf_, "depth_pro_2.fov_pool_stride", 2);
    cfg_.fov_max_short_side     = kv_f32(gguf_, "depth_pro_2.fov_max_short_side", 512.0f);
    cfg_.fov_min_deg            = kv_f32(gguf_, "depth_pro_2.fov_min_deg", 1.0f);
    cfg_.fov_max_deg            = kv_f32(gguf_, "depth_pro_2.fov_max_deg", 179.0f);

    // tensors
    const int64_t nt = gguf_get_n_tensors(gguf_);
    for(int64_t i=0; i<nt; ++i){
        const char* nm = gguf_get_tensor_name(gguf_, i);
        ggml_tensor* t = ggml_get_tensor(ctx_, nm);
        if(t) tensors_[nm] = t;
    }
    return cfg_.embed_dim > 0 && cfg_.depth > 0;
}

ggml_tensor* ModelLoader::tensor(const std::string& n) const {
    auto it = tensors_.find(n);
    return it == tensors_.end() ? nullptr : it->second;
}

} // namespace dp2
