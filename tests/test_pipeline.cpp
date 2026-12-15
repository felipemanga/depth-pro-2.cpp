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
#include "ggml_graph.hpp"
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
    double mean_rel = 0.0;
    double p999_rel = 0.0;  // 99.9th-percentile relative error
    double max_rel = 0.0;
    double max_abs = 0.0;
    size_t n = 0;           // pixels compared
};

// Compare a[] and b[] over the pixels where valid[i] != 0.
//
// The reference image is ~46% infinite-depth sky: inverse_depth is exactly 0
// there and depth is infinite. Cross-implementation fp32 relative error is
// unbounded at sky and near-zero pixels (the ReLU boundary, and the 1/inv tail
// of depth), so a raw max-rel over every pixel is meaningless. The caller
// restricts the comparison to the non-degenerate region and uses the mean and
// 99.9th-percentile relative error, which describe real accuracy without being
// held hostage by a handful of degenerate pixels.
Stats compare_masked(const std::vector<float>& a, const std::vector<float>& b,
                     const std::vector<unsigned char>& valid) {
    Stats s;
    const size_t n = std::min(a.size(), b.size());
    std::vector<double> rels;
    rels.reserve(n);
    double sa = 0, sb = 0;
    size_t cnt = 0;
    for (size_t i = 0; i < n; ++i) {
        if (valid[i]) { sa += a[i]; sb += b[i]; ++cnt; }
    }
    if (cnt == 0) return s;
    sa /= (double)cnt; sb /= (double)cnt;
    double cov = 0, va = 0, vb = 0;
    for (size_t i = 0; i < n; ++i) {
        if (!valid[i]) continue;
        const double da = (double)a[i] - sa, db = (double)b[i] - sb;
        cov += da * db; va += da * da; vb += db * db;
    }
    s.corr = (va > 0 && vb > 0) ? cov / std::sqrt(va * vb) : 1.0;
    for (size_t i = 0; i < n; ++i) {
        if (!valid[i]) continue;
        const double diff = std::fabs((double)a[i] - (double)b[i]);
        const double rel = diff / std::max(1e-6, std::fabs((double)b[i]));
        rels.push_back(rel);
        s.mean_rel += rel;
        s.max_rel = std::max(s.max_rel, rel);
        s.max_abs = std::max(s.max_abs, diff);
    }
    s.mean_rel /= (double)rels.size();
    if (!rels.empty()) {
        const size_t idx = (size_t)(0.999 * (double)(rels.size() - 1));
        std::nth_element(rels.begin(), rels.begin() + idx, rels.end());
        s.p999_rel = rels[idx];
    }
    s.n = cnt;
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

    // Backend-aware tail tolerance. The CUDA backend runs F32 matmuls in TF32
    // (ggml hardcodes CUBLAS_TF32_TENSOR_OP_MATH and the f32.tf32.tf32 MMA
    // path), which inflates the relative-error tail several-fold over CPU fp32
    // while leaving correlation and mean error essentially unchanged. Gate the
    // p99.9 tail with a TF32-aware bound on GPU (about 2x the observed tail on
    // the reference image) and the strict fp32 bound on CPU; corr and mean-rel
    // keep the same tight bounds on both.
    const std::string dev = net.device_name();
    const bool on_gpu = dev != "cpu";
    const double p999_thr = on_gpu ? 1.5e-1 : 2e-2;
    std::printf("device: %s  (p99.9 tail gate %.1e, %s)\n",
                dev.c_str(), p999_thr, on_gpu ? "TF32" : "fp32");

    // Focal length: the FOV regression is smooth; 0.5% keeps the test stable
    // against fp32 accumulation-order differences without hiding real errors.
    const double f_rel = std::fabs(pred.focallength_px - ref_fpx) / ref_fpx;
    char buf[256];
    std::snprintf(buf, sizeof(buf), "cpp %.2f px vs ref %.2f px (%.4f%%)",
                  pred.focallength_px, ref_fpx, 100 * f_rel);
    check("focallength_px", f_rel < 5e-3, buf);

    // The reference is ~46% infinite-depth sky (inverse_depth exactly 0, depth
    // infinite). Compare over the non-degenerate region where both inverse
    // depths are positive, and confirm the two implementations agree on where
    // the sky is so the mask cannot hide a real mismatch.
    const size_t N = pred.inverse_depth.size();
    std::vector<unsigned char> valid(N, 0);
    size_t sky_disagree = 0;
    for (size_t i = 0; i < N; ++i) {
        const bool ref_sky = (ref_inv[i] == 0.0f);
        const bool cpp_sky = (pred.inverse_depth[i] == 0.0f);
        if (ref_sky != cpp_sky) ++sky_disagree;
        valid[i] = (!ref_sky && !cpp_sky) ? 1 : 0;
    }
    const double sky_pct = 100.0 * (double)sky_disagree / (double)N;
    std::snprintf(buf, sizeof(buf), "%.4f%% (%zu px) disagree on sky", sky_pct, sky_disagree);
    check("sky_agreement", sky_pct < 1.0, buf);

    Stats si = compare_masked(pred.inverse_depth, ref_inv, valid);
    std::snprintf(buf, sizeof(buf),
                  "corr %.6f, mean rel %.2e, p99.9 rel %.2e over %zu px",
                  si.corr, si.mean_rel, si.p999_rel, si.n);
    check("inverse_depth", si.corr > 0.9999 && si.mean_rel < 2e-2 && si.p999_rel < p999_thr, buf);

    // depth = focal/(width*inverse_depth) is ill-conditioned at the near-zero
    // tail: a few huge-depth pixels dominate its variance, so its correlation
    // is reported but not gated (the inverse-depth corr above verifies
    // structure). Mean and tail relative error are the meaningful checks.
    Stats sd = compare_masked(pred.depth, ref_depth, valid);
    std::snprintf(buf, sizeof(buf),
                  "mean rel %.2e, p99.9 rel %.2e over %zu px (corr %.3f, ungated)",
                  sd.mean_rel, sd.p999_rel, sd.n, sd.corr);
    check("depth", sd.mean_rel < 2e-2 && sd.p999_rel < p999_thr, buf);

    std::printf("%s\n", failures ? "FAILED" : "All checks passed.");
    const int rc = failures ? 1 : 0;
    // Free the process-global Backend (and its CUDA buffers) while the driver
    // is still alive. Left to static destruction at exit, the CUDA driver may
    // already be unloading, and the cudaFree inside ~Backend then aborts with
    // "driver shutting down". CPU has no cudaFree and is unaffected; this only
    // matters for the GPU backend.
    dp2::shutdown_backend();
    return rc;
}
