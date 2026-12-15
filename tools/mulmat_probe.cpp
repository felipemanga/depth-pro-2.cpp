// Isolation probe: (1) dump the weight bytes C++ sees, (2) run mul_mat with a
// constant im2col-style vector and compare against fp64 offline.
#include "model.hpp"
#include "backend.hpp"
#include "ggml_graph.hpp"
#include "common.hpp"
#include "ggml.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cmath>

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "Usage: %s <model.gguf>\n", argv[0]); return 2; }
    dp2::ModelLoader ml;
    if (!ml.load(argv[1])) return 1;

    // (1) The weight bytes as C++ sees them, in tensor flat order.
    std::vector<float> w;
    dp2::weight_to_host_f32(ml, "encoder.patch_embed.proj.weight", w);
    std::printf("weight nelements %zu\n", w.size());
    {
        FILE* f = std::fopen("/tmp/opencode/w-flat.f32", "wb");
        if (f) { std::fwrite(w.data(), sizeof(float), w.size(), f); std::fclose(f); }
    }
    ggml_tensor* t = ml.tensor("encoder.patch_embed.proj.weight");
    std::printf("weight type=%d ne=[%lld %lld %lld %lld] nb=[%zu %zu %zu %zu]\n",
                (int)t->type, (long long)t->ne[0], (long long)t->ne[1],
                (long long)t->ne[2], (long long)t->ne[3],
                t->nb[0], t->nb[1], t->nb[2], t->nb[3]);
    // Raw bytes at the tensor's data pointer, before any graph run.
    {
        FILE* f = std::fopen("/tmp/opencode/w-rawdata.f32", "wb");
        if (f) {
            std::fwrite(t->data, 1, ggml_nbytes(t), f);
            std::fclose(f);
            std::printf("dumped raw data %zu bytes\n", ggml_nbytes(t));
        }
    }

    // (2) mul_mat with a constant per-channel vector, K=768, N=384.
    const float MEAN[3] = {0.485f, 0.456f, 0.406f};
    const float STD[3] = {0.229f, 0.224f, 0.225f};
    std::vector<float> a(768);
    for (int k = 0; k < 768; ++k) {
        const int c = k / 256;  // im2col order: k = ic*256 + ky*16 + kx
        a[k] = (128.0f / 255.0f - MEAN[c]) / STD[c];
    }
    std::vector<float> out;
    bool ok = dp2::run_graph(0, 1, [&](ggml_context* ctx) -> ggml_tensor* {
        ggml_tensor* B = dp2::graph_input_tensor(ctx, GGML_TYPE_F32, 2,
            (int64_t[]){768, 384}, w.data(), w.size() * sizeof(float));
        ggml_tensor* A = dp2::graph_input_tensor(ctx, GGML_TYPE_F32, 2,
            (int64_t[]){768, 1}, a.data(), a.size() * sizeof(float));
        // mul_mat(B [K,N], A [K,M]) -> [N, M]
        return ggml_mul_mat(ctx, B, A);
    }, out);
    if (!ok) { std::fprintf(stderr, "graph failed\n"); return 1; }
    std::printf("mul_mat out[:6]: ");
    for (int i = 0; i < 6; ++i) std::printf("%.7f ", out[i]);
    std::printf("\n");
    return 0;
}
