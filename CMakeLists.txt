cmake_minimum_required(VERSION 3.14..3.18)
project(depth_pro_2 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenMP QUIET)
if (OPENMP_FOUND)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")
endif()

option(DP2_CUDA   "Enable CUDA backend" OFF)
option(DP2_METAL  "Enable Metal backend" OFF)
option(DP2_VULKAN "Enable Vulkan backend" OFF)

if (DP2_CUDA)
    add_compile_definitions(GGML_USE_CUDA)
endif()
if (DP2_METAL)
    add_compile_definitions(GGML_USE_METAL)
endif()
if (DP2_VULKAN)
    add_compile_definitions(GGML_USE_VULKAN)
endif()

set(GGML_CUDA   ${DP2_CUDA})
set(GGML_METAL  ${DP2_METAL})
set(GGML_VULKAN ${DP2_VULKAN})
set(GGML_NATIVE ON)
add_subdirectory(third_party/ggml)

add_library(depth-pro-2 STATIC
    src/backend.cpp
    src/ggml_graph.cpp
    src/model.cpp
    src/image.cpp
    src/vision_ops.cpp
    src/encoder.cpp
    src/decoder.cpp
    src/fov.cpp
    src/predict.cpp
    src/stream.cpp
)
target_include_directories(depth-pro-2 PUBLIC include PRIVATE src)
target_link_libraries(depth-pro-2 PUBLIC ggml)
if (OPENMP_FOUND)
    target_link_libraries(depth-pro-2 PRIVATE OpenMP::OpenMP_CXX)
endif()

add_subdirectory(examples/cli)
enable_testing()
add_subdirectory(tests)

add_executable(debug_stages tools/debug_stages.cpp)
target_link_libraries(debug_stages PRIVATE depth-pro-2)

add_executable(conv_test tools/conv_test.cpp)
target_link_libraries(conv_test PRIVATE depth-pro-2)

add_executable(conv_probe tools/conv_probe.cpp)
target_link_libraries(conv_probe PRIVATE depth-pro-2)

add_executable(mulmat_probe tools/mulmat_probe.cpp)
target_link_libraries(mulmat_probe PRIVATE depth-pro-2)

add_executable(onehot_probe tools/onehot_probe.cpp)
target_link_libraries(onehot_probe PRIVATE depth-pro-2)

add_executable(eva_probe tools/eva_probe.cpp)
target_link_libraries(eva_probe PRIVATE depth-pro-2)

add_executable(capture_probe tools/capture_probe.cpp)
target_link_libraries(capture_probe PRIVATE depth-pro-2)

add_executable(state_probe tools/state_probe.cpp)
target_link_libraries(state_probe PRIVATE depth-pro-2)

add_executable(dump_predict tools/dump_predict.cpp)
target_link_libraries(dump_predict PRIVATE depth-pro-2)

add_executable(dump_video tools/dump_video.cpp)
target_link_libraries(dump_video PRIVATE depth-pro-2)
