// Dump C++ buffered-video outputs for offline comparison against the Python
// reference (compare_clip.py / tools/dump_clip_reference.py).
//
// Usage: dump_video <model.gguf> <frames-dir> <out-dir> [options]
//   --mode clip|stream|norm|all   what to run (default: all)
//   --clip-start N                first clip frame (default 0)
//   --clip-len T                  clip length (default 4)
//   --window W                    session window (default 4)
//   --overlap O                   session overlap (default 2)
//
// frames-dir holds meta.txt ("W H F") and uint8.raw (F*H*W*3 uint8 RGB,
// row-major), the shared input dumped by the Python harness.
//
// Outputs under out-dir:
//   clip/inverse_depth.f32   T*W*H inverse depth (clip stage)
//   clip/norm.f32            T*3*Hp*Wp normalized input (the C++ preprocess)
//   stream/inverse_depth.f32 F*W*H inverse depth (session stage)
//   stream/depth.f32         F*W*H metric depth (zeros where no focal)
//   stream/focal.f32         F per-emitted-frame focal (NaN where none)
#include "predict.hpp"
#include "stream.hpp"
#include "image.hpp"
#include "ggml_graph.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace {

void ensure_dir(const std::string& path) {
    std::error_code ec;
    std::filesystem::create_directories(path, ec);
}


bool read_meta(const std::string& path, int& w, int& h, int& f) {
    std::FILE* fp = std::fopen(path.c_str(), "r");
    if (!fp) return false;
    if (std::fscanf(fp, "%d %d %d", &w, &h, &f) != 3) { std::fclose(fp); return false; }
    std::fclose(fp);
    return true;
}

bool write_f32(const std::string& path, const std::vector<float>& v) {
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    if (!v.empty()) std::fwrite(v.data(), sizeof(float), v.size(), f);
    std::fclose(f);
    return true;
}

// Read the dumped uint8 frames into Images.
bool load_frames(const std::string& dir, int w, int h, int f, std::vector<dp2::Image>& out) {
    std::FILE* fp = std::fopen((dir + "/uint8.raw").c_str(), "rb");
    if (!fp) { std::fprintf(stderr, "cannot open %s/uint8.raw\n", dir.c_str()); return false; }
    std::fseek(fp, 0, SEEK_END);
    const long bytes = std::ftell(fp);
    std::fseek(fp, 0, SEEK_SET);
    const size_t fh = (size_t)w * h * 3;
    if ((size_t)bytes != fh * (size_t)f) {
        std::fprintf(stderr, "uint8.raw is %ld bytes, expected %zu\n", bytes, fh * (size_t)f);
        std::fclose(fp);
        return false;
    }
    out.resize(f);
    for (int i = 0; i < f; ++i) {
        out[i].w = w;
        out[i].h = h;
        out[i].data.resize(fh);
        if (std::fread(out[i].data.data(), 1, fh, fp) != fh) {
            std::fprintf(stderr, "short read on uint8.raw at frame %d\n", i);
            std::fclose(fp);
            return false;
        }
    }
    std::fclose(fp);
    return true;
}

} // namespace

int main(int argc, char** argv) {
    const char* model = nullptr;
    const char* frames_dir = nullptr;
    const char* out_dir = nullptr;
    const char* mode = "all";
    int clip_start = 0, clip_len = 4, window = 4, overlap = 2;
    float fpx = 0.0f;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--mode") && i + 1 < argc) mode = argv[++i];
        else if (!std::strcmp(argv[i], "--clip-start") && i + 1 < argc) clip_start = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--clip-len") && i + 1 < argc) clip_len = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--window") && i + 1 < argc) window = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--overlap") && i + 1 < argc) overlap = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--fpx") && i + 1 < argc) fpx = std::atof(argv[++i]);
        else if (!model) model = argv[i];
        else if (!frames_dir) frames_dir = argv[i];
        else if (!out_dir) out_dir = argv[i];
        else { std::fprintf(stderr, "unexpected argument %s\n", argv[i]); return 2; }
    }
    if (!model || !frames_dir || !out_dir) {
        std::fprintf(stderr, "Usage: %s <model.gguf> <frames-dir> <out-dir> "
                             "[--mode clip|stream|norm|fov|all] [--clip-start N] [--clip-len T] "
                             "[--window W] [--overlap O] [--fpx F]\n", argv[0]);
        return 2;
    }

    int fw = 0, fh = 0, nframes = 0;
    if (!read_meta((std::string(frames_dir) + "/meta.txt").c_str(), fw, fh, nframes)) {
        std::fprintf(stderr, "cannot read %s/meta.txt\n", frames_dir);
        return 2;
    }
    std::vector<dp2::Image> frames;
    if (!load_frames(frames_dir, fw, fh, nframes, frames)) return 2;

    dp2::DepthPro2 net;
    if (!net.load(model)) { std::fprintf(stderr, "model load failed\n"); return 1; }

    const bool do_norm = !std::strcmp(mode, "norm") || !std::strcmp(mode, "all") ||
                         !std::strcmp(mode, "clip");
    const bool do_clip = !std::strcmp(mode, "clip") || !std::strcmp(mode, "all");
    const bool do_stream = !std::strcmp(mode, "stream") || !std::strcmp(mode, "all");
    const bool do_fov = !std::strcmp(mode, "fov");
    const int mult = (int)net.config().input_multiple;
    const int pad_w = (mult - fw % mult) % mult;
    const int pad_h = (mult - fh % mult) % mult;

    int rc = 0;
    if (do_norm) {
        // The normalized input the C++ pipeline computes for the clip frames,
        // for the bit-exact check against the Python transform's output.
        std::vector<float> norm;
        for (int t = clip_start; t < clip_start + clip_len && t < nframes; ++t) {
            std::vector<float> x;
            dp2::normalize_image(frames[t], pad_w, pad_h, x);
            norm.insert(norm.end(), x.begin(), x.end());
        }
        ensure_dir(std::string(out_dir) + "/clip");
        const std::string path = std::string(out_dir) + "/clip/norm.f32";
        if (!write_f32(path, norm)) { std::fprintf(stderr, "cannot write %s\n", path.c_str()); rc = 1; }
        else std::printf("norm: %zu floats -> %s\n", norm.size(), path.c_str());
    }
    if (do_clip) {
        if (clip_start + clip_len > nframes) {
            std::fprintf(stderr, "clip [%d, %d) exceeds %d frames\n",
                         clip_start, clip_start + clip_len, nframes);
            rc = 1;
        } else {
            std::vector<dp2::Image> clip(frames.begin() + clip_start,
                                         frames.begin() + clip_start + clip_len);
            std::vector<float> inv;
            if (!net.predict_clip(clip, inv)) {
                std::fprintf(stderr, "predict_clip failed\n");
                rc = 1;
            } else {
                ensure_dir(std::string(out_dir) + "/clip");
                const std::string path = std::string(out_dir) + "/clip/inverse_depth.f32";
                if (!write_f32(path, inv)) { std::fprintf(stderr, "cannot write %s\n", path.c_str()); rc = 1; }
                else std::printf("clip: T=%d %dx%d -> %s\n", clip_len, fw, fh, path.c_str());
            }
        }
    }
    if (do_stream) {
        std::unique_ptr<dp2::DepthStream> sess = net.stream(window, overlap, fpx);
        if (!sess) { std::fprintf(stderr, "stream() rejected window=%d overlap=%d\n", window, overlap); return 1; }
        std::vector<std::vector<float>> invs, deps;
        std::vector<float> focals;
        auto collect = [&](const std::vector<dp2::Prediction>& preds) {
            for (const dp2::Prediction& p : preds) {
                invs.push_back(p.inverse_depth);
                deps.push_back(p.depth);
                focals.push_back(p.has_focal ? p.focallength_px : std::nan(""));
            }
        };
        for (const dp2::Image& img : frames) collect(sess->step(img));
        collect(sess->flush());
        if ((int)invs.size() != nframes) {
            std::fprintf(stderr, "session emitted %zu predictions, expected %d\n",
                         invs.size(), nframes);
            rc = 1;
        } else {
            std::vector<float> inv_all, dep_all;
            for (const auto& v : invs) inv_all.insert(inv_all.end(), v.begin(), v.end());
            for (const auto& v : deps) {
                if (v.empty()) dep_all.insert(dep_all.end(), (size_t)fw * fh, 0.0f);
                else dep_all.insert(dep_all.end(), v.begin(), v.end());
            }
            const std::string dir = std::string(out_dir) + "/stream";
            ensure_dir(dir);
            std::FILE* fp = std::fopen((dir + "/meta.txt").c_str(), "w");
            if (fp) { std::fprintf(fp, "%d %d %d\n", fw, fh, nframes); std::fclose(fp); }
            if (!write_f32(dir + "/inverse_depth.f32", inv_all)) rc = 1;
            if (!write_f32(dir + "/depth.f32", dep_all)) rc = 1;
            if (!write_f32(dir + "/focal.f32", focals)) rc = 1;
            if (!rc) std::printf("stream: %d frames window=%d overlap=%d focal[0]=%.3f -> %s\n",
                                 nframes, window, overlap, focals.empty() ? 0.0f : focals[0], dir.c_str());
        }
    }
    if (do_fov) {
        // Per-frame FOV angles (hfov, vfov degrees), one estimate_fov per frame.
        std::vector<float> angles;
        for (const dp2::Image& img : frames) {
            dp2::FovAngles a;
            if (!net.estimate_fov(img, a)) {
                std::fprintf(stderr, "estimate_fov failed\n");
                rc = 1;
                break;
            }
            angles.push_back(a.hfov_deg);
            angles.push_back(a.vfov_deg);
        }
        ensure_dir(std::string(out_dir) + "/fov");
        const std::string path = std::string(out_dir) + "/fov/angles.f32";
        if (!write_f32(path, angles)) rc = 1;
        else std::printf("fov: %d frames -> %s\n", nframes, path.c_str());
    }
    dp2::shutdown_backend();
    return rc;
}
