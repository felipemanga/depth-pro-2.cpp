// Probe ggml conv2d accuracy: constant input and thread variation.
#include "model.hpp"
#include "backend.hpp"
#include "ggml_graph.hpp"
#include "vision_ops.hpp"
#include "common.hpp"
#include "ggml.h"
#include <cstdio>
#include <vector>
#include <string>

int main(int argc, char** argv) {
    dp2::ModelLoader ml;
    if (!ml.load(argv[1])) return 1;
    const int nth = argc > 2 ? std::atoi(argv[2]) : 4;

    // Constant input: every pixel 128 -> normalized per channel.
    const float MEAN[3] = {0.485f, 0.456f, 0.406f};
    const float STD[3] = {0.229f, 0.224f, 0.225f};
    std::vector<float> patch(16 * 16 * 3);
    for (int c = 0; c < 3; ++c) {
        const float v = (128.0f / 255.0f - MEAN[c]) / STD[c];
        for (int i = 0; i < 256; ++i) patch[i + c * 256] = v;
    }
    std::vector<float> out;
    const bool nobias = argc > 3 && std::string(argv[3]) == "nobias";
    bool ok = dp2::run_graph(0, nth, [&](ggml_context* ctx) -> ggml_tensor* {
        ggml_tensor* x = dp2::graph_input_tensor(ctx, GGML_TYPE_F32, 4,
            (int64_t[]){16, 16, 3, 1}, patch.data(), patch.size() * sizeof(float));
        return dp2::conv2d(ctx, x, ml, "encoder.patch_embed.proj.weight",
                           nobias ? nullptr : "encoder.patch_embed.proj.bias",
                           16, 16, 16, 16, 0, 0);
    }, out);
    if (!ok) { std::fprintf(stderr, "graph failed\n"); return 1; }
    std::printf("nth=%d constant-input out[:6]: ", nth);
    for (int i = 0; i < 6; ++i) std::printf("%.7f ", out[i]);
    std::printf("\n");
    return 0;
}
