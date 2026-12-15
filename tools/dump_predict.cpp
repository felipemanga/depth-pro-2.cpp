// Dump a library prediction (inverse depth, depth, focal) for offline analysis.
// Usage: dump_predict <model.gguf> <image> <outdir>
#include "predict.hpp"
#include "image.hpp"
#include <cstdio>
#include <string>
#include <vector>

namespace {
bool write_f32(const std::string& path, const std::vector<float>& v) {
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    if (!v.empty()) std::fwrite(v.data(), sizeof(float), v.size(), f);
    std::fclose(f);
    return true;
}
} // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "Usage: %s <model.gguf> <image> <outdir>\n", argv[0]);
        return 2;
    }
    dp2::Image img = dp2::load_image(argv[2]);
    if (img.empty()) { std::fprintf(stderr, "image load failed\n"); return 1; }
    dp2::DepthPro2 net;
    if (!net.load(argv[1])) { std::fprintf(stderr, "model load failed\n"); return 1; }
    dp2::Prediction pred = net.predict(img);  // no focal given -> FOV estimation
    const std::string out = argv[3];
    write_f32(out + "/inverse_depth.f32", pred.inverse_depth);
    write_f32(out + "/depth.f32", pred.depth);
    if (std::FILE* f = std::fopen((out + "/focal.txt").c_str(), "w")) {
        std::fprintf(f, "%.10f\n", pred.focallength_px);
        std::fclose(f);
    }
    std::printf("focal=%.4f has_focal=%d inv_n=%zu depth_n=%zu\n",
                pred.focallength_px, (int)pred.has_focal,
                pred.inverse_depth.size(), pred.depth.size());
    return 0;
}