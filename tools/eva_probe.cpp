// Isolate eva_block: deterministic tokens through block 0 with captures at
// every step, printing NaN counts. Usage: eva_probe <model.gguf> <gh> <gw>
#include "model.hpp"
#include "backend.hpp"
#include "ggml_graph.hpp"
#include "vision_ops.hpp"
#include "encoder.hpp"
#include "common.hpp"
#include "ggml.h"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <deque>
#include <vector>
#include <string>

using namespace dp2;

namespace {
struct Cap { std::string name; std::vector<float> data; };

void report(const std::deque<Cap>& caps) {
    for (const auto& c : caps) {
        size_t nan = 0, inf = 0;
        float mn = 1e30f, mx = -1e30f;
        for (float v : c.data) {
            if (std::isnan(v)) ++nan;
            else if (std::isinf(v)) ++inf;
            else { mn = std::min(mn, v); mx = std::max(mx, v); }
        }
        std::printf("%-14s n=%7zu nan=%7zu inf=%zu range=[%9.4f, %9.4f]\n",
                    c.name.c_str(), c.data.size(), nan, inf,
                    c.data.empty() ? 0.f : mn, c.data.empty() ? 0.f : mx);
    }
}
} // namespace

int main(int argc, char** argv) {
    if (argc < 4) { std::fprintf(stderr, "Usage: %s <model.gguf> <gh> <gw>\n", argv[0]); return 2; }
    ModelLoader ml;
    if (!ml.load(argv[1])) return 1;
    const DP2Config& cfg = ml.config();
    const int gh = std::atoi(argv[2]), gw = std::atoi(argv[3]);
    const int64_t embed = cfg.embed_dim, heads = cfg.num_heads, hd = embed / heads;
    const int64_t n = (int64_t)gh * gw, seq = n + cfg.num_prefix;

    // Deterministic tokens in [-1, 1].
    std::vector<float> tokens((size_t)seq * embed);
    uint32_t s = 12345;
    for (auto& v : tokens) {
        s = s * 1664525u + 1013904223u;
        v = (float)(int)(s >> 8) / 8.0f - 1.0f;
    }

    const BackboneGeometry geo{cfg.embed_dim, cfg.num_heads, cfg.patch_size, cfg.num_prefix};
    const RopeEmbedding rope = build_rope(gh, gw, hd, cfg.rope_temperature);

    // A deque keeps element pointers stable across push_back; register_capture
    // stores pointers into it.
    std::deque<Cap> caps;
    Backend& be = global_backend();
    std::vector<float> out;
    bool ok = be.compute([&](ggml_context* ctx) -> ggml_tensor* {
        auto add = [&](const std::string& name, ggml_tensor* t) {
            caps.push_back({name, {}});
            be.register_capture(t, &caps.back().data);
        };
        ggml_tensor* x_img = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, gw * 16, gh * 16, 3, 1);
        // Tokens as a graph input, [seq, embed].
        ggml_tensor* tok = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, seq, embed);
        add_graph_input(tok, tokens.data(), tokens.size() * sizeof(float));
        (void)x_img;

        ggml_tensor* rope_sin = nullptr, *rope_cos = nullptr;
        make_rope_inputs(ctx, rope, &rope_sin, &rope_cos);

        const std::string p = "encoder.blocks.0.";
        const int64_t npt = cfg.num_prefix;

        ggml_tensor* y = layer_norm(ctx, tok,
            clone_weight(ctx, ml, (p + "norm1.weight").c_str()),
            clone_weight(ctx, ml, (p + "norm1.bias").c_str()), 1e-5f);
        add("norm1", y);

        ggml_tensor* qkv = linear(ctx, y, ml, (p + "attn.qkv.weight").c_str(), nullptr);
        add("qkv", qkv);

        ggml_tensor* qkv_t = ggml_cont(ctx, ggml_transpose(ctx, qkv));
        const size_t col_nb = qkv_t->nb[1];
        const size_t esz = ggml_element_size(qkv_t);
        ggml_tensor* q = ggml_cont(ctx, ggml_view_2d(ctx, qkv_t, embed, seq, col_nb, 0));
        ggml_tensor* k = ggml_cont(ctx, ggml_view_2d(ctx, qkv_t, embed, seq, col_nb, embed * esz));
        ggml_tensor* v = ggml_cont(ctx, ggml_view_2d(ctx, qkv_t, embed, seq, col_nb, 2 * embed * esz));
        add("q", q);

        ggml_tensor* q_r = ggml_reshape_3d(ctx, q, hd, heads, seq);
        ggml_tensor* k_r = ggml_reshape_3d(ctx, k, hd, heads, seq);
        ggml_tensor* v_r = ggml_reshape_3d(ctx, v, hd, heads, seq);

        auto split = [&](ggml_tensor* t) -> ggml_tensor* {
            ggml_tensor* pre = ggml_view_3d(ctx, t, hd, heads, npt, t->nb[1], t->nb[2], 0);
            ggml_tensor* pat = ggml_view_3d(ctx, t, hd, heads, n, t->nb[1], t->nb[2], npt * t->nb[2]);
            ggml_tensor* rot = apply_rope(ctx, pat, rope_sin, rope_cos);
            add("rope_out", rot);
            return ggml_concat(ctx, pre, rot, 2);
        };
        ggml_tensor* q_full = split(q_r);
        add("q_full", q_full);
        ggml_tensor* k_full = split(k_r);

        ggml_tensor* q_fa = ggml_cont(ctx, ggml_permute(ctx, q_full, 0, 2, 1, 3));
        ggml_tensor* k_fa = ggml_cont(ctx, ggml_permute(ctx, k_full, 0, 2, 1, 3));
        ggml_tensor* v_fa = ggml_cont(ctx, ggml_permute(ctx, v_r, 0, 2, 1, 3));
        add("q_fa", q_fa);

        const float scale = 1.0f / std::sqrt((float)hd);
        ggml_tensor* attn = ggml_flash_attn_ext(ctx, q_fa, k_fa, v_fa, nullptr, scale, 0.0f, 0.0f);
        add("attn", attn);

        ggml_tensor* attn_flat = ggml_reshape_2d(ctx, attn, embed, seq);
        attn_flat = ggml_cont(ctx, ggml_transpose(ctx, attn_flat));
        ggml_tensor* proj = linear(ctx, attn_flat, ml,
            (p + "attn.proj.weight").c_str(), (p + "attn.proj.bias").c_str());
        add("proj", proj);

        ggml_tensor* g1 = clone_weight(ctx, ml, (p + "gamma_1").c_str());
        ggml_tensor* x2 = ggml_add(ctx, tok, layer_scale(ctx, proj, g1));
        add("res1", x2);

        ggml_tensor* y2 = layer_norm(ctx, x2,
            clone_weight(ctx, ml, (p + "norm2.weight").c_str()),
            clone_weight(ctx, ml, (p + "norm2.bias").c_str()), 1e-5f);
        ggml_tensor* m = mlp(ctx, y2, ml,
            (p + "mlp.fc1.weight").c_str(), (p + "mlp.fc1.bias").c_str(),
            (p + "mlp.fc2.weight").c_str(), (p + "mlp.fc2.bias").c_str());
        ggml_tensor* g2 = clone_weight(ctx, ml, (p + "gamma_2").c_str());
        ggml_tensor* x3 = ggml_add(ctx, x2, layer_scale(ctx, m, g2));
        add("block_out", x3);
        return x3;
    }, out);

    if (!ok) { std::fprintf(stderr, "compute failed\n"); return 1; }
    report(caps);
    return 0;
}
