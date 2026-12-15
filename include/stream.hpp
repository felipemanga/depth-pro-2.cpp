// Copyright 2026 depth-pro-2.cpp contributors
// Licensed under the Apache License, Version 2.0

#pragma once
#include "predict.hpp"
#include <memory>
#include <vector>

namespace dp2 {

// A buffered-mode video session over one video, returning each frame's
// prediction once, in order, never revised — the C++ mirror of the Python
// reference's depth_pro_2.streaming.DepthStream in buffered mode.
//
// Predict clips of `window` frames overlapping by `overlap` and cross-fade
// the overlaps. A frame is returned once its clip is done, so it also sees
// later frames of the clip. Open one session per video: its recent frames
// and focal length carry over after flush().
//
// The DepthPro2 passed to the constructor must outlive the session.
class DepthStream {
public:
    DepthStream(DepthPro2* model, int window, int overlap, float f_px);
    ~DepthStream();
    DepthStream(const DepthStream&) = delete;
    DepthStream& operator=(const DepthStream&) = delete;

    // Add the next normalized frame; return the predictions it finishes.
    // Frames of one size only: a frame of another size is logged and
    // dropped (the Python reference raises).
    std::vector<Prediction> step(const Image& frame);

    // End the video; return the predictions not yet returned.
    std::vector<Prediction> flush();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace dp2
