// Minimal repro: does capturing an intermediate tensor corrupt the compute?
// Graph: x -> add(a) -> t1 -> add(b) -> t2 (output); capture t1.
#include "backend.hpp"
#include "ggml_graph.hpp"
#include "common.hpp"
#include "ggml.h"
#include <cstdio>
#include <cmath>
#include <vector>
#include <string>

int main(int argc, char** argv) {
    const bool capture = !(argc > 1 && std::string(argv[1]) == "nocap");
    const int n = 4096;
    std::vector<float> x(n, 1.0f), a(n, 2.0f), b(n, 3.0f);

    std::vector<float> cap;
    std::vector<float> out;
    dp2::Backend& be = dp2::global_backend();
    bool ok = be.compute([&](ggml_context* ctx) -> ggml_tensor* {
        ggml_tensor* tx = dp2::graph_input_tensor(ctx, GGML_TYPE_F32, 1,
            (int64_t[]){n}, x.data(), x.size() * sizeof(float));
        ggml_tensor* ta = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
        dp2::add_graph_input(ta, a.data(), a.size() * sizeof(float));
        ggml_tensor* t1 = ggml_add(ctx, tx, ta);          // = 3.0
        if (capture) be.register_capture(t1, &cap);
        ggml_tensor* tb = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
        dp2::add_graph_input(tb, b.data(), b.size() * sizeof(float));
        ggml_tensor* t2 = ggml_add(ctx, t1, tb);          // = 6.0
        return t2;
    }, out);
    if (!ok) { std::fprintf(stderr, "compute failed\n"); return 1; }

    size_t bad_out = 0, bad_cap = 0;
    for (size_t i = 0; i < out.size(); ++i) if (std::fabs(out[i] - 6.0f) > 1e-6f) ++bad_out;
    for (float v : cap) if (std::fabs(v - 3.0f) > 1e-6f) ++bad_cap;
    std::printf("capture=%d out n=%zu bad=%zu (out[0]=%.4f)  cap n=%zu bad=%zu (cap[0]=%.4f)\n",
                (int)capture, out.size(), bad_out, out.empty() ? 0.f : out[0],
                cap.size(), bad_cap, cap.empty() ? 0.f : cap[0]);
    return 0;
}
