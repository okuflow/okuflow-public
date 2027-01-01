#pragma once

#include <array>
#include <cstdlib>
#include <string_view>

namespace okuflow {

// Preference is a starting point, not a claim about available hardware.
// Inference and image processing own independent instances and failure state.
// Amd requests native HIP for both effects and text when built.
enum class ComputeBackend { Nvidia, Amd, DirectX, Vulkan, Cpu };
inline constexpr std::array kComputeOrder{
    ComputeBackend::Nvidia, ComputeBackend::Amd, ComputeBackend::DirectX, ComputeBackend::Vulkan,
    ComputeBackend::Cpu};

inline ComputeBackend PreferredComputeBackend() {
    static const auto preferred = [] {
        const auto* value = std::getenv("OKUFLOW_BACKEND");
        const std::string_view token = value ? value : "";
        if (token == "cpu") return ComputeBackend::Cpu;
        if (token == "vulkan") return ComputeBackend::Vulkan;
        if (token == "amd") return ComputeBackend::Amd;
        if (token == "directml" || token == "directcompute") return ComputeBackend::DirectX;
        return ComputeBackend::Nvidia;
    }();
    return preferred;
}

} // namespace okuflow
