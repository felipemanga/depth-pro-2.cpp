// Copyright 2026 depth-pro-2.cpp contributors
// Licensed under the Apache License, Version 2.0

#include "predict.hpp"
#include "image.hpp"
#include "common.hpp"
#include "turbo_lut.hpp"
#include "ggml_graph.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <chrono>
#include <algorithm>
#include <sys/stat.h>

// Room above the nearest point that fixes the color scale, for nearer ones.
static constexpr float COLOR_HEADROOM = 0.2f;

static void print_usage(const char* prog) {
    std::fprintf(stderr, "Usage: %s <command> [options]\n", prog);
    std::fprintf(stderr, "\nCommands:\n");
    std::fprintf(stderr, "  predict  <model.gguf> <image> [-o out.png] [--focal F] [-t threads]\n");
    std::fprintf(stderr, "  info     <model.gguf>\n");
    std::fprintf(stderr, "  bench    <model.gguf> <image> [-n iterations] [-t threads]\n");
    std::fprintf(stderr, "\nOptions:\n");
    std::fprintf(stderr, "  -o <path>        Output colored depth image (default: <name>-depth.png)\n");
    std::fprintf(stderr, "  --focal <f_px>   Use this focal length in pixels instead of estimating\n");
    std::fprintf(stderr, "  --dump-depth <p> Also write inverse depth as raw float32 (W*H)\n");
    std::fprintf(stderr, "  -t <n>           Number of CPU threads (default: auto)\n");
    std::fprintf(stderr, "  -n <n>           Benchmark iterations (default: 5)\n");
}

static bool file_exists(const std::string& path) {
    struct stat buf;
    return stat(path.c_str(), &buf) == 0;
}

static std::string stem_of(const std::string& path) {
    size_t slash = path.find_last_of('/');
    std::string name = slash == std::string::npos ? path : path.substr(slash + 1);
    size_t dot = name.find_last_of('.');
    return dot == std::string::npos ? name : name.substr(0, dot);
}

// Color-map inverse depth from 0, at infinite depth, to scale as RGB, as the
// Python CLI's colorize: dark blue is infinitely far.
static std::vector<uint8_t> colorize(const std::vector<float>& inverse_depth,
                                     int w, int h, float& scale_out) {
    float high = 0.0f;
    for (float v : inverse_depth) high = std::max(high, v);
    const float scale = high > 0.0f ? high * (1.0f + COLOR_HEADROOM) : 1.0f;
    scale_out = scale;
    std::vector<uint8_t> rgb((size_t)w * h * 3);
    const float k = 256.0f / scale;
    for (size_t i = 0; i < inverse_depth.size(); ++i) {
        int idx = (int)std::clamp(inverse_depth[i] * k, 0.0f, 255.0f);
        rgb[i * 3 + 0] = TURBO_LUT[idx][0];
        rgb[i * 3 + 1] = TURBO_LUT[idx][1];
        rgb[i * 3 + 2] = TURBO_LUT[idx][2];
    }
    return rgb;
}

static int cmd_info(const std::string& model_path) {
    dp2::DepthPro2 net;
    if (!net.load(model_path)) {
        DP2_LOG("Failed to load model: %s", model_path.c_str());
        return 1;
    }
    const dp2::DP2Config& cfg = net.config();
    std::printf("Model:        %s\n", cfg.preset.c_str());
    std::printf("Backbone:     embed_dim=%u depth=%u heads=%u patch=%u prefix=%u\n",
                cfg.embed_dim, cfg.depth, cfg.num_heads, cfg.patch_size, cfg.num_prefix);
    std::printf("Reassembled:  blocks=[");
    for (size_t i = 0; i < cfg.reassembled_blocks.size(); ++i)
        std::printf("%s%d", i ? ", " : "", cfg.reassembled_blocks[i]);
    std::printf("] dims=[");
    for (size_t i = 0; i < cfg.dims_reassemble.size(); ++i)
        std::printf("%s%u", i ? ", " : "", cfg.dims_reassemble[i]);
    std::printf("] dim_decoder=%u\n", cfg.dim_decoder);
    std::printf("Cross-frame:  blocks=[");
    for (size_t i = 0; i < cfg.cross_frame_blocks.size(); ++i)
        std::printf("%s%d", i ? ", " : "", cfg.cross_frame_blocks[i]);
    std::printf("]\n");
    if (cfg.has_fov) {
        std::printf("FOV:          trunk embed=%u depth=%u heads=%u; head dim=%u depth=%u heads=%u\n",
                    cfg.fov_embed_dim, cfg.fov_depth, cfg.fov_num_heads,
                    cfg.fov_dim, cfg.fov_head_depth, cfg.fov_head_heads);
    } else {
        std::printf("FOV:          none\n");
    }
    return 0;
}

static int run_predict(const std::string& model_path, const std::string& image_path,
                       const std::string& out_path, float focal, const std::string& dump_path,
                       int threads, bool bench, int bench_iters) {
    dp2::Image img = dp2::load_image(image_path);
    if (img.empty()) {
        DP2_LOG("Failed to load image: %s", image_path.c_str());
        return 1;
    }
    dp2::DepthPro2 net;
    if (!net.load(model_path)) {
        DP2_LOG("Failed to load model: %s", model_path.c_str());
        return 1;
    }
    if (threads > 0) net.set_num_threads(threads);
    std::printf("Device: %s\n", net.device_name());

    auto t0 = std::chrono::steady_clock::now();
    dp2::Prediction pred = net.predict(img, focal);
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    if (pred.inverse_depth.empty()) {
        DP2_LOG("Prediction failed");
        return 1;
    }

    if (bench) {
        // Warm a second run so the first is not penalised by lazy init.
        double total = ms;
        for (int i = 1; i < bench_iters; ++i) {
            auto b0 = std::chrono::steady_clock::now();
            pred = net.predict(img, focal);
            auto b1 = std::chrono::steady_clock::now();
            total += std::chrono::duration<double, std::milli>(b1 - b0).count();
        }
        std::printf("Average over %d runs: %.1f ms (%.2f fps)\n",
                    bench_iters, total / bench_iters, 1000.0 * bench_iters / total);
        return 0;
    }

    float scale = 1.0f;
    std::vector<uint8_t> rgb = colorize(pred.inverse_depth, pred.width, pred.height, scale);
    const std::string out = out_path.empty() ? stem_of(image_path) + "-depth.png" : out_path;
    if (!dp2::save_image(out, rgb, pred.width, pred.height)) {
        DP2_LOG("Failed to write %s", out.c_str());
        return 1;
    }
    std::printf("Wrote %s\n", out.c_str());
    if (pred.has_focal) {
        std::printf("Focal length: %.1f px (%s)\n", pred.focallength_px,
                    focal > 0.0f ? "given" : "estimated");
    } else {
        std::printf("Focal length: unknown (model has no FOV head and none given)\n");
    }
    if (!dump_path.empty()) {
        FILE* f = std::fopen(dump_path.c_str(), "wb");
        if (f) {
            std::fwrite(pred.inverse_depth.data(), sizeof(float), pred.inverse_depth.size(), f);
            std::fclose(f);
            std::printf("Wrote %s (raw float32 inverse depth, %dx%d)\n",
                        dump_path.c_str(), pred.width, pred.height);
        }
    }
    if (!pred.depth.empty()) {
        // 5th to 95th percentile of the finite depths, as the Python summary.
        std::vector<float> finite;
        finite.reserve(pred.depth.size());
        for (float d : pred.depth) if (std::isfinite(d)) finite.push_back(d);
        std::sort(finite.begin(), finite.end());
        if (!finite.empty()) {
            auto pct = [&](double p) {
                size_t i = (size_t)(p * (finite.size() - 1));
                return finite[i];
            };
            std::printf("Depth: %.2f m to %.2f m (5th to 95th percentile)\n",
                        pct(0.05), pct(0.95));
        }
    }
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage(argv[0]);
        return 1;
    }
    const std::string cmd = argv[1];

    if (cmd == "info") {
        if (argc < 3) { print_usage(argv[0]); return 1; }
        return cmd_info(argv[2]);
    }

    if (cmd == "predict" || cmd == "bench") {
        if (argc < 4) { print_usage(argv[0]); return 1; }
        std::string model = argv[2], image = argv[3];
        std::string out, dump;
        float focal = 0.0f;
        int threads = 0, iters = 5;
        for (int i = 4; i < argc; ++i) {
            const char* a = argv[i];
            if (!std::strcmp(a, "-o") && i + 1 < argc) out = argv[++i];
            else if (!std::strcmp(a, "--focal") && i + 1 < argc) focal = (float)std::atof(argv[++i]);
            else if (!std::strcmp(a, "--dump-depth") && i + 1 < argc) dump = argv[++i];
            else if (!std::strcmp(a, "-t") && i + 1 < argc) threads = std::atoi(argv[++i]);
            else if (!std::strcmp(a, "-n") && i + 1 < argc) iters = std::atoi(argv[++i]);
            else { std::fprintf(stderr, "Unknown option: %s\n", a); return 1; }
        }
        if (!file_exists(image)) {
            DP2_LOG("Image not found: %s", image.c_str());
            return 1;
        }
        const int rc = run_predict(model, image, out, focal, dump, threads,
                                   cmd == "bench", iters);
        // Free the process-global Backend while the CUDA driver is still alive;
        // otherwise its cudaFree during exit-time static destruction aborts with
        // "driver shutting down" (GPU only; see tests/test_pipeline.cpp).
        dp2::shutdown_backend();
        return rc;
    }

    print_usage(argv[0]);
    return 1;
}
