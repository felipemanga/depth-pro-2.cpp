// One-hot conv probe: input 1.0 at exactly one (x, y, c), 0 elsewhere.
// The conv output at channel n must equal w[n, c, kh, kw] + bias[n] exactly.
#include "model.hpp"
#include "backend.hpp"
#include "ggml_graph.hpp"
#include "vision_ops.hpp"
#include "common.hpp"
#include "ggml.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "Usage: %s <model.gguf> <x> <y> <c>\n", argv[0]); return 2; }
    dp2::ModelLoader ml;
    if (!ml.load(argv[1])) return 1;
    const int x = std::atoi(argv[2]), y = std::atoi(argv[3]), c = std::atoi(argv[4]);

    std::vector<float> patch(16 * 16 * 3, 0.0f);
    patch[x + y * 16 + c * 256] = 1.0f;

    std::vector<float> out;
    bool ok = dp2::run_graph(0, 1, [&](ggml_context* ctx) -> ggml_tensor* {
        ggml_tensor* t = dp2::graph_input_tensor(ctx, GGML_TYPE_F32, 4,
            (int64_t[]){16, 16, 3, 1}, patch.data(), patch.size() * sizeof(float));
        return dp2::conv2d(ctx, t, ml, "encoder.patch_embed.proj.weight",
                           "encoder.patch_embed.proj.bias", 16, 16, 16, 16, 0, 0);
    }, out);
    if (!ok) { std::fprintf(stderr, "graph failed\n"); return 1; }
    // Print the first 8 output channels for Python comparison.
    std::printf("onehot x=%d y=%d c=%d out[:8]: ", x, y, c);
    for (int i = 0; i < 8 && i < (int)out.size(); ++i) std::printf("%.9f ", out[i]);
    std::printf("\n");
    return 0;
}
