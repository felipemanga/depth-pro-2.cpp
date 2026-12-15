// Copyright 2026 depth-pro-2.cpp contributors
// Licensed under the Apache License, Version 2.0

// The buffered-mode video session: the C++ mirror of the Python reference's
// depth_pro_2.streaming.DepthStream (buffered path) and model.stream().

#include "stream.hpp"
#include "predict.hpp"
#include "common.hpp"
#include <algorithm>
#include <cmath>
#include <deque>
#include <vector>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace dp2 {

struct DepthStream::Impl {
    DepthPro2* model = nullptr;
    int window = 0;
    int overlap = 0;
    int clip = 0;  // buffered mode: clips of `window` frames
    // The focal length: given, or estimated and kept once a window is in.
    float f_px = 0.0f;
    bool f_px_set = false;
    int width = 0, height = 0;  // the session's frame size
    // The FOV estimates so far: per-frame angles of every clip, in order
    // (Python's _fovs list, concatenated to its row count).
    std::vector<FovAngles> fovs;
    // The frames not yet returned are the last len(frames) + new_count; the
    // held ones are predicted (Python's _frames deque, _held and _new).
    std::deque<Image> frames;
    std::vector<std::vector<float>> held;  // predictions not yet returned
    int new_count = 0;

    // Python's DepthStream._focal_length: the focal length given, else the
    // median estimate so far, kept once a window is in. False when no focal
    // length is known (the model carries no FOV head).
    bool focal_length(const std::vector<Image>& clip_frames, float& f_out) {
        if (f_px_set) {
            f_out = f_px;
            return true;
        }
        const DP2Config& cfg = model->config();
        if (!cfg.has_fov) return false;
        // The FOV estimator is per-frame — batched in Python, one frame at a
        // time here — so the same angles come out per frame.
        for (const Image& img : clip_frames) {
            FovAngles a;
            if (!model->estimate_fov(img, a)) {
                DP2_LOG("DepthStream: FOV estimation failed");
                return false;
            }
            fovs.push_back(a);
        }
        // median_focal_length_px: the lower median (torch.median) of the
        // accumulated angles, then the focal length at the shorter side.
        const size_t m = fovs.size();
        std::vector<float> hs(m), vs(m);
        for (size_t i = 0; i < m; ++i) {
            hs[i] = fovs[i].hfov_deg;
            vs[i] = fovs[i].vfov_deg;
        }
        const size_t mid = (m - 1) / 2;
        std::nth_element(hs.begin(), hs.begin() + mid, hs.end());
        std::nth_element(vs.begin(), vs.begin() + mid, vs.end());
        const int w = clip_frames[0].w, h = clip_frames[0].h;
        float f;
        if (w < h) {
            f = 0.5f * w / std::tan(hs[mid] * (float)M_PI / 180.0f / 2.0f);
        } else {
            f = 0.5f * h / std::tan(vs[mid] * (float)M_PI / 180.0f / 2.0f);
        }
        // Python freezes once the accumulated angle rows reach the window.
        if (m >= (size_t)window) {
            f_px = f;
            f_px_set = true;
        }
        f_out = f;
        return true;
    }

    // Python's DepthStream._emit: return the first `count` predictions held,
    // with depth from focal length f (has_f false: depth stays empty).
    std::vector<Prediction> emit(int count, float f, bool has_f) {
        std::vector<Prediction> out;
        if (count < 0) count = 0;
        if (count > (int)held.size()) count = (int)held.size();
        const size_t fh = (size_t)width * height;
        for (int i = 0; i < count; ++i) {
            Prediction p;
            p.width = width;
            p.height = height;
            p.inverse_depth = held[i];
            p.has_focal = has_f;
            p.focallength_px = has_f ? f : 0.0f;
            if (has_f) {
                // depth = f_px / (width * inverse_depth), the original width.
                p.depth.assign(fh, 0.0f);
                const float denom_w = (float)width;
                for (size_t j = 0; j < fh; ++j) {
                    p.depth[j] = f / (denom_w * held[i][j]);
                }
            }
            out.push_back(std::move(p));
        }
        held.erase(held.begin(), held.begin() + count);
        return out;
    }

    // Python's DepthStream._predict: predict the last `length` frames;
    // return those finished, all but the last `keep`.
    std::vector<Prediction> predict(int length, int keep) {
        // The last `length` frames of the session, oldest first.
        std::vector<Image> clip_frames;
        clip_frames.reserve(length);
        for (auto it = frames.rbegin();
             it != frames.rend() && (int)clip_frames.size() < length; ++it) {
            clip_frames.push_back(*it);
        }
        std::reverse(clip_frames.begin(), clip_frames.end());
        if ((int)clip_frames.size() != length) {
            DP2_LOG("DepthStream: asked for %d frames, have %zu", length, clip_frames.size());
            return {};
        }

        std::vector<float> inv;
        if (!model->predict_clip(clip_frames, inv)) {
            DP2_LOG("DepthStream: clip prediction failed");
            return {};
        }
        const size_t fh = (size_t)width * height;

        float f = 0.0f;
        const bool has_f = focal_length(clip_frames, f);

        // Drop the frames already returned (Python's slice, negative-aware).
        const long drop = (long)length - (long)held.size() - (long)new_count;
        long start = drop >= 0 ? drop : (long)length + drop;
        if (start < 0) start = 0;
        if (start > length) start = length;
        const float* inv_dropped = inv.data() + (size_t)start * fh;
        const size_t inv_n = (size_t)(length - start);  // frames, not floats

        const int held_count = (int)held.size();
        new_count = 0;
        if (held_count > 0) {
            // Cross-fade the held frames with the new clip's predictions,
            // with no scale fit: its error would accumulate over a long
            // video. blend_ramp: linspace(1, 0, held+2)[1:-1].
            const float denom = (float)(held_count + 1);
            for (int i = 0; i < held_count; ++i) {
                const float wgt = 1.0f - (float)(i + 1) / denom;
                const float* fresh = inv_dropped + (size_t)i * fh;
                for (size_t j = 0; j < fh; ++j) {
                    held[i][j] = wgt * held[i][j] + (1.0f - wgt) * fresh[j];
                }
            }
        }
        for (size_t i = (size_t)held_count; i < inv_n; ++i) {
            held.push_back(std::vector<float>(inv_dropped + i * fh,
                                              inv_dropped + (i + 1) * fh));
        }
        return emit((int)held.size() - keep, f, has_f);
    }
};

DepthStream::DepthStream(DepthPro2* model, int window, int overlap, float f_px)
    : impl_(std::make_unique<Impl>()) {
    impl_->model = model;
    impl_->window = window;
    impl_->overlap = overlap;
    impl_->clip = window;  // buffered mode
    if (f_px > 0.0f) {
        impl_->f_px = f_px;
        impl_->f_px_set = true;
    }
}

DepthStream::~DepthStream() = default;

std::vector<Prediction> DepthStream::step(const Image& frame) {
    Impl& s = *impl_;
    if (frame.empty()) {
        DP2_LOG("DepthStream: empty frame");
        return {};
    }
    if (!s.frames.empty() && (frame.w != s.frames.back().w || frame.h != s.frames.back().h)) {
        // The Python reference raises; here the frame is logged and dropped.
        DP2_LOG("DepthStream: frame %dx%d != %dx%d; open a new stream for "
                "frames of another size", frame.w, frame.h, s.frames.back().w, s.frames.back().h);
        return {};
    }
    if (s.width == 0) {
        s.width = frame.w;
        s.height = frame.h;
    }
    s.frames.push_back(frame);
    if ((int)s.frames.size() > s.clip) s.frames.pop_front();
    ++s.new_count;
    if ((int)s.held.size() + s.new_count < s.clip) return {};
    return s.predict((int)s.frames.size(), s.overlap);
}

std::vector<Prediction> DepthStream::flush() {
    Impl& s = *impl_;
    if (s.new_count == 0) {
        // The frames held come from a full clip, so the focal length is set.
        return s.emit((int)s.held.size(), s.f_px, s.f_px_set);
    }
    // With overlap, the last clip is pulled back to a full window over
    // frames already returned.
    return s.predict(s.overlap ? (int)s.frames.size() : s.new_count, 0);
}

std::unique_ptr<DepthStream> DepthPro2::stream(int window, int overlap, float f_px) {
    if (window < 1) {
        DP2_LOG("stream: window must be at least 1, got %d", window);
        return nullptr;
    }
    if (overlap < 0 || overlap >= window) {
        DP2_LOG("stream: overlap must be from 0 to window - 1 = %d, got %d",
                window - 1, overlap);
        return nullptr;
    }
    return std::make_unique<DepthStream>(this, window, overlap, f_px);
}

} // namespace dp2
