// Copyright 2026 depth-pro-2.cpp contributors (infrastructure adapted from depth-anything-v2.cpp, Apache 2.0)
// Licensed under the Apache License, Version 2.0

#pragma once
#include <functional>
#include <vector>

struct ggml_context;
struct ggml_tensor;

namespace dp2 {

// One-shot graph runner via the process-global persistent Backend.
bool run_graph(size_t mem_bytes, int n_threads,
               const std::function<ggml_tensor*(ggml_context*)>& build,
               std::vector<float>& out);

// Variant: post-extraction callback receives output data
bool run_graph(size_t mem_bytes, int n_threads,
               const std::function<ggml_tensor*(ggml_context*)>& build,
               const std::function<void(const std::vector<float>&)>& extract);

// Non-locked variant for nested calls
bool run_graph_sync(size_t mem_bytes, int n_threads,
                     const std::function<ggml_tensor*(ggml_context*)>& build,
                     std::vector<float>& out);

void set_num_threads(int n);
int  num_threads();

class Backend;
Backend& global_backend();
void shutdown_backend();

} // namespace dp2
