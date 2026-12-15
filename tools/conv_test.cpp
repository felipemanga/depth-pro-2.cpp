// Isolated test: ggml_conv_2d with the patch-embed weights on one patch.
// Usage: conv_test <model.gguf> <image>  — prints the first patch token vs
// a direct float64 computation done in Python (compare manually), plus the
// raw first values for inspection.
#include "model.hpp"
#include "backend.hpp"
#include "ggml_graph.hpp"
#include "vision_ops.hpp"
#include "image.hpp"
#include "common.hpp"
#include "ggml.h"
#include <cstdio>
#include <vector>
#include <cmath>

int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "Usage: %s <model.gguf> <image>\n", argv[0]); return 2; }
    dp2::ModelLoader ml;
    if (!ml.load(argv[1])) { std::fprintf(stderr, "load failed\n"); return 1; }
    {
        ggml_tensor* w = ml.tensor("encoder.patch_embed.proj.weight");
        std::printf("weight tensor: type=%d (0=F32 1=F16) ne=[%lld %lld %lld %lld]\n",
                    (int)w->type, (long long)w->ne[0], (long long)w->ne[1],
                    (long long)w->ne[2], (long long)w->ne[3]);
    }
    dp2::Image img = dp2::load_image(argv[2]);
    if (img.empty()) { std::fprintf(stderr, "image failed\n"); return 1; }

    // Normalize the top-left 16x16 patch into [16, 16, 3, 1].
    const float MEAN[3] = {0.485f, 0.456f, 0.406f};
    const float STD[3] = {0.229f, 0.224f, 0.225f};
    std::vector<float> patch(16 * 16 * 3);
    for (int c = 0; c < 3; ++c)
        for (int y = 0; y < 16; ++y)
            for (int x = 0; x < 16; ++x)
                patch[x + y * 16 + c * 256] =
                    (img.row(y)[x * 3 + c] / 255.0f - MEAN[c]) / STD[c];

    std::vector<float> out;
    bool ok = dp2::run_graph(0, 4, [&](ggml_context* ctx) -> ggml_tensor* {
        ggml_tensor* x = dp2::graph_input_tensor(ctx, GGML_TYPE_F32, 4,
            (int64_t[]){16, 16, 3, 1}, patch.data(), patch.size() * sizeof(float));
        return dp2::conv2d(ctx, x, ml, "encoder.patch_embed.proj.weight",
                           "encoder.patch_embed.proj.bias", 16, 16, 16, 16, 0, 0);
    }, out);
    if (!ok) { std::fprintf(stderr, "graph failed\n"); return 1; }
    {
        FILE* f = std::fopen("/tmp/opencode/patch-in.f32", "wb");
        if (f) { std::fwrite(patch.data(), sizeof(float), patch.size(), f); std::fclose(f); }
    }
    std::printf("out nelements %zu\n", out.size());
    std::printf("input first 8 (x=0..7,y=0): ");
    for (int x = 0; x < 8; ++x) std::printf("%.7f ", patch[x]);
    std::printf("\ninput first 8 (x=0,y=0..7, c=0): ");
    for (int y = 0; y < 8; ++y) std::printf("%.7f ", patch[y * 16]);
    std::printf("\nout first 8: ");
    for (int i = 0; i < 8 && i < (int)out.size(); ++i) std::printf("%.7f ", out[i]);
    std::printf("\n");
    return 0;
}
