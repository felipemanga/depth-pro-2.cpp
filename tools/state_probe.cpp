// Bisect the process-state difference: CLI sequence vs debug_stages extras.
#include "predict.hpp"
#include "model.hpp"
#include "backend.hpp"
#include "ggml_graph.hpp"
#include "image.hpp"
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>

static constexpr float MEAN[3] = {0.485f, 0.456f, 0.406f};
static constexpr float STD[3] = {0.229f, 0.224f, 0.225f};

static std::vector<float> preprocess(const dp2::Image& img, int pad_w, int pad_h) {
    const int W = img.w, H = img.h;
    const int Wp = W + pad_w, Hp = H + pad_h;
    std::vector<float> out((size_t)Wp * Hp * 3);
    for (int c = 0; c < 3; ++c)
        for (int y = 0; y < Hp; ++y) {
            const uint8_t* row = img.row(std::min(y, H - 1));
            for (int x = 0; x < Wp; ++x) {
                const uint8_t px = row[std::min(x, W - 1) * 3 + c];
                out[x + (size_t)y * Wp + (size_t)c * Wp * Hp] = (px / 255.0f - MEAN[c]) / STD[c];
            }
        }
    return out;
}

static void report(const char* label, const dp2::Prediction& pred) {
    size_t nan = 0; float mn = 1e30f, mx = -1e30f;
    for (float v : pred.inverse_depth) {
        if (std::isnan(v)) ++nan;
        else { mn = std::min(mn, v); mx = std::max(mx, v); }
    }
    std::printf("%-28s n=%zu nan=%zu range=[%.4f, %.4f]\n", label,
                pred.inverse_depth.size(), nan,
                pred.inverse_depth.empty() ? 0.f : mn,
                pred.inverse_depth.empty() ? 0.f : mx);
}

int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "Usage: %s <model.gguf> <image>\n", argv[0]); return 2; }
    const std::string model = argv[1], image_path = argv[2];
    const int mode = argc > 3 ? std::atoi(argv[3]) : 0;
    // mode 0: CLI sequence. 1: + extra ModelLoader load first.
    // 2: + preprocess first. 3: + global_backend() first. 4: all extras.

    dp2::Image img = dp2::load_image(image_path);
    if (img.empty()) { std::fprintf(stderr, "image failed\n"); return 1; }

    if (mode >= 1) {
        dp2::ModelLoader extra;
        if (!extra.load(model)) { std::fprintf(stderr, "extra load failed\n"); return 1; }
    }
    if (mode >= 2) {
        const dp2::ModelLoader probe;
        std::vector<float> x = preprocess(img, 0, 0);
        std::printf("preprocess done (%zu floats)\n", x.size());
    }
    if (mode >= 3) {
        std::printf("device: %s\n", dp2::global_backend().device_name());
    }

    dp2::DepthPro2 net;
    if (!net.load(model)) { std::fprintf(stderr, "net load failed\n"); return 1; }
    report("predict", net.predict(img, 1000.0f));
    if (mode >= 1) {
        report("predict again", net.predict(img, 1000.0f));
    }
    return 0;
}
