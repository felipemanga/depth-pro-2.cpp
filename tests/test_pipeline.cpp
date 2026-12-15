// Copyright 2026 depth-pro-2.cpp contributors
// Licensed under the Apache License, Version 2.0

// Numerical check of the C++ pipeline against a Python reference dump
// (tools/dump_reference.py). Usage:
//   test_pipeline <reference-dir> <model.gguf> <image>
//
// The reference directory holds meta.txt ("preset W H focallength_px"),
// inverse_depth.f32 and depth.f32, raw float32 row-major arrays.

#include "predict.hpp"
#include "image.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <cmath>
#include <algorithm>

namespace {

struct Stats {
    double corr = 0.0;
    double max_rel = 0.0;
    double mean_rel = 0.0;
    double max_abs = 0.0;
};

Stats compare(const std::vector<float>& a, const std::vector<float>& b) {
    Stats s;
    const size_t n = std::min(a.size(), b.size());
    if (n == 0) return s;
    double sa = 0, sb = 0;
    for (size_t i = 0; i < n; ++i) { sa += a[i]; sb += b[i]; }
    sa /= n; sb /= n;
    double cov = 0, va = 0, vb = 0;
    for (size_t i = 0; i < n; ++i) {
        const double da = a[i] - sa, db = b[i] - sb;
        cov += da * db; va += da * da; vb += db * db;
    }
    s.corr = (va > 0 && vb > 0) ? cov / std::sqrt(va * vb) : 1.0;
    size_t count = 0;
    for (size_t i = 0; i < n; ++i) {
        const double rel = std::fabs((double)a[i] - (double)b[i]) / std::max(1e-6, (double)std::fabs(b[i]));
        s.max_rel = std::max(s.max_rel, rel);
        s.mean_rel += rel;
        s.max_abs = std::max(s.max_abs, std::fabs((double)a[i] - (double)b[i]));
        ++count;
    }
    s.mean_rel /= count;
    return s;
}

std::vector<float> read_f32(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { std::fprintf(stderr, "cannot open %s\n", path.c_str()); std::exit(2); }
    std::fseek(f, 0, SEEK_END);
    const long n = std::ftell(f) / (long)sizeof(float);
    std::fseek(f, 0, SEEK_SET);
    std::vector<float> v(n);
    if (std::fread(v.data(), sizeof(float), n, f) != (size_t)n) {
        std::fprintf(stderr, "short read on %s\n", path.c_str());
        std::exit(2);
    }
    std::fclose(f);
    return v;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "Usage: %s <reference-dir> <model.gguf> <image>\n", argv[0]);
        return 2;
    }
    const std::string ref = argv[1], model = argv[2], image_path = argv[3];

    // meta.txt: "preset W H focallength_px"
    int ref_w = 0, ref_h = 0;
    double ref_fpx = 0;
    {
        FILE* f = std::fopen((ref + "/meta.txt").c_str(), "r");
        if (!f) { std::fprintf(stderr, "cannot open %s/meta.txt\n", ref.c_str()); return 2; }
        char preset[64];
        if (std::fscanf(f, "%63s %d %d %lf", preset, &ref_w, &ref_h, &ref_fpx) != 4) {
            std::fprintf(stderr, "bad meta.txt\n");
            return 2;
        }
        std::fclose(f);
    }

    dp2::Image img = dp2::load_image(image_path);
    if (img.empty()) { std::fprintf(stderr, "cannot load image %s\n", image_path.c_str()); return 2; }
    if (img.w != ref_w || img.h != ref_h) {
        std::fprintf(stderr, "image %dx%d != reference %dx%d\n", img.w, img.h, ref_w, ref_h);
        return 2;
    }

    dp2::DepthPro2 net;
    if (!net.load(model)) { std::fprintf(stderr, "cannot load model %s\n", model.c_str()); return 1; }
    dp2::Prediction pred = net.predict(img);

    if (pred.inverse_depth.empty()) { std::fprintf(stderr, "prediction failed\n"); return 1; }

    const std::vector<float> ref_inv = read_f32(ref + "/inverse_depth.f32");
    const std::vector<float> ref_depth = read_f32(ref + "/depth.f32");

    int failures = 0;
    auto check = [&](const char* what, bool ok, const std::string& detail) {
        std::printf("%-22s %s  (%s)\n", what, ok ? "PASS" : "FAIL", detail.c_str());
        if (!ok) ++failures;
    };

    // Focal length: the FOV regression is smooth; 0.5% keeps the test stable
    // against fp32 accumulation-order differences without hiding real errors.
    const double f_rel = std::fabs(pred.focallength_px - ref_fpx) / ref_fpx;
    char buf[256];
    std::snprintf(buf, sizeof(buf), "cpp %.2f px vs ref %.2f px (%.4f%%)",
                  pred.focallength_px, ref_fpx, 100 * f_rel);
    check("focallength_px", f_rel < 5e-3, buf);

    Stats si = compare(pred.inverse_depth, ref_inv);
    std::snprintf(buf, sizeof(buf), "corr %.6f, max rel %.2e, mean rel %.2e, max abs %.2e",
                  si.corr, si.max_rel, si.mean_rel, si.max_abs);
    check("inverse_depth", si.corr > 0.9999 && si.max_rel < 2e-2, buf);

    Stats sd = compare(pred.depth, ref_depth);
    std::snprintf(buf, sizeof(buf), "corr %.6f, max rel %.2e, mean rel %.2e, max abs %.2e",
                  sd.corr, sd.max_rel, sd.mean_rel, sd.max_abs);
    check("depth", sd.corr > 0.9999 && sd.max_rel < 2e-2, buf);

    std::printf("%s\n", failures ? "FAILED" : "All checks passed.");
    return failures ? 1 : 0;
}
