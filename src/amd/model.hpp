#pragma once

#include "kernel_abi.hpp"
#include <cstdint>
#include <span>
#include <string_view>

namespace okuflow::amd {

// Generated only from the six pinned source graphs. Instructions live in
// read-only program data. The separate, verified asset contains numbers only.
// Slot 0 is the model input, instruction i writes slot i+1.
enum class Op {
    conv, depthwise, transpose, max_concat, stem_join, mean, scale, up_add, pyramid,
    pool, norm, attention, add, classes
};

struct Step {
    Op op;
    int x, y, z, t;
    int channels, height, width, stride_y, stride_x;
    Activation activation;
    std::uint32_t weights, affine; // byte offsets, packed half values and FP32 scale/bias
    float parameter;
};

struct Recipe {
    std::string_view name, source_sha256, weights_sha256;
    std::size_t bytes;
    // Calibrated packages store the mean of every wide projection's inputs.
    bool detector, calibrated;
    std::span<const Step> steps;
};

} // namespace okuflow::amd
