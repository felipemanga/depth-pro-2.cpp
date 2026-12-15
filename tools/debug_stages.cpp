// Copyright 2026 depth-pro-2.cpp contributors
// Licensed under the Apache License, Version 2.0

// Temporary debugging tool: runs the main image graph while capturing every
// stage, writing raw float32 dumps plus a shapes file to the output dir.
// Usage: debug_stages <model.gguf> <image> <outdir>

#include "predict.hpp"
#include "backend.hpp"
#include "ggml_graph.hpp"
#include "vision_ops.hpp"
#include "encoder.hpp"
#include "decoder.hpp"
#include "common.hpp"
#include "model.hpp"
#include "ggml.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <cmath>
#include <string>
#include <vector>
#include <algorithm>

using namespace dp2;

// DP2_CAP selects captures: "none", "all", or a comma-separated list of stage names.
static bool cap_wanted(const char* name) {
    const char* env = std::getenv("DP2_CAP");
    if (!env) env = "all";
    std::string s(env);
    if (s == "none") return false;
    if (s == "all") return true;
    size_t pos = 0;
    while (pos < s.size()) {
        size_t comma = s.find(',', pos);
        std::string item = s.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
        if (item == name) return true;
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return false;
}

static constexpr float IMAGENET_MEAN[3] = {0.485f, 0.456f, 0.406f};
static constexpr float IMAGENET_STD[3]  = {0.229f, 0.224f, 0.225f};

namespace {
bool in_list(const std::vector<int32_t>& list, int v) {
    return std::find(list.begin(), list.end(), v) != list.end();
}

std::vector<float> preprocess(const Image& img, int pad_w, int pad_h) {
    const int W = img.w, H = img.h;
    const int Wp = W + pad_w, Hp = H + pad_h;
    std::vector<float> out((size_t)Wp * Hp * 3);
    for (int c = 0; c < 3; ++c) {
        for (int y = 0; y < Hp; ++y) {
            const uint8_t* row = img.row(std::min(y, H - 1));
            for (int x = 0; x < Wp; ++x) {
                const uint8_t px = row[std::min(x, W - 1) * 3 + c];
                out[x + (size_t)y * Wp + (size_t)c * Wp * Hp] = (px / 255.0f - IMAGENET_MEAN[c]) / IMAGENET_STD[c];
            }
        }
    }
    return out;
}

ggml_tensor* reassemble_level(ggml_context* ctx, ggml_tensor* feat,
                              const ModelLoader& ml, const DP2Config& cfg, int level) {
    const std::string p = "encoder.reassemble." + std::to_string(level) + ".";
    ggml_tensor* y = conv2d(ctx, feat, ml,
        (p + "0.weight").c_str(), (p + "0.bias").c_str(), 1, 1, 1, 1, 0, 0);
    if (level == 0) {
        y = conv_transpose2d(ctx, y, ml,
            (p + "1.weight").c_str(), (p + "1.bias").c_str(), 4, 4, 4, 4);
    } else if (level == 1) {
        y = conv_transpose2d(ctx, y, ml,
            (p + "1.weight").c_str(), (p + "1.bias").c_str(), 2, 2, 2, 2);
    } else if (level == 3) {
        y = conv2d(ctx, y, ml,
            (p + "1.weight").c_str(), (p + "1.bias").c_str(), 3, 3, 2, 2, 1, 1);
    }
    return y;
}
} // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "Usage: %s <model.gguf> <image> <outdir>\n", argv[0]);
        return 2;
    }
    const std::string model_path = argv[1], image_path = argv[2], outdir = argv[3];

    ModelLoader ml;
    if (!ml.load(model_path)) { std::fprintf(stderr, "load failed\n"); return 1; }
    const DP2Config& cfg = ml.config();

    Image img = load_image(image_path);
    if (img.empty()) { std::fprintf(stderr, "image load failed\n"); return 1; }
    const int mult = (int)cfg.input_multiple;
    const int pad_w = (mult - img.w % mult) % mult;
    const int pad_h = (mult - img.h % mult) % mult;
    const int Wp = img.w + pad_w, Hp = img.h + pad_h;
    const int gh = Hp / (int)cfg.patch_size, gw = Wp / (int)cfg.patch_size;
    std::vector<float> x_main = preprocess(img, pad_w, pad_h);

    // Stage captures, in graph order. A deque keeps element pointers stable
    // across push_back, which register_capture relies on.
    Backend& be = global_backend();
    struct Cap { std::string name; int64_t ne[4] = {0,0,0,0}; std::vector<float> data; };
    std::deque<Cap> caps;
    auto add_cap = [&](const std::string& name) -> Cap* {
        caps.push_back({name, {1,1,1,1}, {}});
        return &caps.back();
    };
    auto register_cap = [&](Cap* c, ggml_tensor* t) {
        for (int i = 0; i < 4; ++i) c->ne[i] = t->ne[i];
        be.register_capture(t, &c->data);
    };

    const int depth = (int)cfg.depth;
    Cap* cap_input = add_cap("input");
    Cap* cap_tokens = add_cap("tokens_embed");
    std::vector<Cap*> cap_blocks(depth);
    for (int i = 0; i < depth; ++i) cap_blocks[i] = add_cap("block" + std::to_string(i));
    std::vector<Cap*> cap_enc(4);
    for (int l = 0; l < 4; ++l) cap_enc[l] = add_cap("encoding" + std::to_string(l));
    Cap* cap_dec = add_cap("decoder_out");
    Cap* cap_head = add_cap("head_out");

    // Same-process control: the library path (predict.cpp's graph).
    {
        dp2::DepthPro2 net;
        if (net.load(argv[1])) {
            dp2::Prediction pred = net.predict(img, 1000.0f);
            size_t nan = 0; float mn = 1e30f, mx = -1e30f;
            for (float v : pred.inverse_depth) {
                if (std::isnan(v)) ++nan;
                else { mn = std::min(mn, v); mx = std::max(mx, v); }
            }
            std::printf("library predict: n=%zu nan=%zu range=[%.4f, %.4f]\n",
                        pred.inverse_depth.size(), nan,
                        pred.inverse_depth.empty() ? 0.f : mn,
                        pred.inverse_depth.empty() ? 0.f : mx);
        } else {
            std::printf("library predict: load failed\n");
        }
    }

    std::vector<float> out;
    const BackboneGeometry geo{cfg.embed_dim, cfg.num_heads, cfg.patch_size, cfg.num_prefix};

    bool ok = be.compute([&](ggml_context* ctx) -> ggml_tensor* {
        ggml_tensor* x_img = graph_input_tensor(ctx, GGML_TYPE_F32, 4,
            (int64_t[]){Wp, Hp, 3, 1}, x_main.data(), x_main.size() * sizeof(float));
        if (cap_wanted("input")) register_cap(cap_input, x_img);
        const RopeEmbedding rope = build_rope(gh, gw, cfg.embed_dim / cfg.num_heads, cfg.rope_temperature);
        ggml_tensor* rope_sin = nullptr, *rope_cos = nullptr;
        make_rope_inputs(ctx, rope, &rope_sin, &rope_cos);

        ggml_tensor* tokens = embed_tokens(ctx, x_img, ml, "encoder.", geo);
        if (cap_wanted("tokens_embed")) register_cap(cap_tokens, tokens);

        std::vector<ggml_tensor*> taps;
        for (int i = 0; i < depth; ++i) {
            ggml_tensor* in = tokens;
            tokens = eva_block(ctx, tokens, ml, "encoder.blocks.", i, geo, rope_sin, rope_cos);
            if (in_list(cfg.cross_frame_blocks, i)) {
                tokens = freeze_prefix(ctx, in, tokens, cfg.num_prefix);
            }
            if (cap_wanted(("block" + std::to_string(i)).c_str())) {
                register_cap(cap_blocks[i], tokens);
            }
            if (in_list(cfg.reassembled_blocks, i)) {
                taps.push_back(patch_tokens(ctx, tokens, cfg.num_prefix));
            }
        }

        std::vector<ggml_tensor*> encodings;
        for (size_t l = 0; l < taps.size(); ++l) {
            ggml_tensor* feat = ggml_reshape_4d(ctx, taps[l], gw, gh, cfg.embed_dim, 1);
            ggml_tensor* enc = reassemble_level(ctx, feat, ml, cfg, (int)l);
            encodings.push_back(enc);
            if (cap_wanted(("encoding" + std::to_string(l)).c_str())) register_cap(cap_enc[l], enc);
        }
        ggml_tensor* decoded = dpt_decoder(ctx, encodings, ml, cfg);
        if (cap_wanted("decoder_out")) register_cap(cap_dec, decoded);
        ggml_tensor* inv = inverse_depth_head(ctx, decoded, ml, cfg);
        if (cap_wanted("head_out")) register_cap(cap_head, inv);
        return inv;
    }, out);

    if (!ok) { std::fprintf(stderr, "compute failed\n"); return 1; }


    // Write dumps: <outdir>/<name>.f32 (ggml layout, ne[0] fastest) and
    // <outdir>/shapes.txt lines "name ne0 ne1 ne2 ne3 nelements".
    std::string shapes;
    char buf[256];
    for (auto& c : caps) {
        std::snprintf(buf, sizeof(buf), "%s %lld %lld %lld %lld %zu\n", c.name.c_str(),
                      (long long)c.ne[0], (long long)c.ne[1], (long long)c.ne[2],
                      (long long)c.ne[3], c.data.size());
        shapes += buf;
        std::string path = outdir + "/" + c.name + ".f32";
        FILE* f = std::fopen(path.c_str(), "wb");
        if (!f) { std::fprintf(stderr, "cannot write %s\n", path.c_str()); continue; }
        if (!c.data.empty()) std::fwrite(c.data.data(), sizeof(float), c.data.size(), f);
        std::fclose(f);
    }
    {
        FILE* f = std::fopen((outdir + "/shapes.txt").c_str(), "wb");
        if (f) { std::fwrite(shapes.data(), 1, shapes.size(), f); std::fclose(f); }
    }
    {
        size_t nan = 0;
        float mn = 1e30f, mx = -1e30f;
        for (float v : out) {
            if (std::isnan(v)) ++nan;
            else { mn = std::min(mn, v); mx = std::max(mx, v); }
        }
        std::printf("main output: n=%zu nan=%zu range=[%.4f, %.4f]\n",
                    out.size(), nan, out.empty() ? 0.f : mn, out.empty() ? 0.f : mx);
    }
    std::printf("Wrote %zu captures to %s (main output %zu floats)\n", caps.size(), outdir.c_str(), out.size());
    return 0;
}
