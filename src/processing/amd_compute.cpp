#include "compute.hpp"

#if OKUFLOW_AMD_EFFECTS
#include "adapter.hpp"
#include "okuflow/common/compute_backend.hpp"

#include <cstring>
#include <utility>
#endif

namespace okuflow::processing {
#if OKUFLOW_AMD_EFFECTS
namespace {

class AmdCompute final : public Compute {
    amd::Runtime runtime_{amd::compiled_targets(),
                          amd::RadeonLuid(PreferredComputeBackend() == ComputeBackend::Amd)};
    amd::Kernel kernel_{};
    amd::Buffer staging_, source_, previous_, target_, parameters_;

public:
    AmdCompute() {
        runtime_.load_module(amd::code_object(runtime_.info().architecture));
        kernel_ = runtime_.kernel("image_pass");
    }

    bool Run(unsigned width, unsigned height, std::span<const std::uint8_t> bgra,
             std::span<const std::uint8_t> history, std::span<const Pass> passes,
             std::span<std::uint8_t> output) override {
        if (!width || !height || width > 16384 || height > 16384 || passes.empty() || passes.size() > 128)
            return false;
        const auto bytes = std::size_t(width)*height*4;
        if (bgra.size() < bytes || output.size() < bytes || (!history.empty() && history.size() < bytes))
            return false;
        for (const auto& pass : passes)
            if (pass.words[0] != width || pass.words[1] != height) return false;

        runtime_.activate();
        const auto reserve = [&](amd::Buffer& buffer, std::size_t size, bool host = false) {
            if (buffer.size() >= size && (buffer.size() <= 64u*1024*1024 || size > buffer.size()/4)) return;
            buffer = {};
            buffer = host ? runtime_.allocate_host(size) : runtime_.allocate(size);
        };
        const auto parameterOffset = history.empty() ? bytes : 2*bytes;
        reserve(staging_, parameterOffset + passes.size_bytes(), true);
        reserve(source_, bytes);
        reserve(target_, bytes);
        if (!history.empty()) reserve(previous_, bytes);
        reserve(parameters_, passes.size_bytes());

        // One stream owns all transfers. No caller memory is ever borrowed
        // asynchronously. Only a fully synchronized result replaces output.
        auto* host = static_cast<std::byte*>(staging_.data());
        std::memcpy(host, bgra.data(), bytes);
        std::memcpy(host+parameterOffset, passes.data(), passes.size_bytes());
        runtime_.upload(source_.data(), host, bytes);
        runtime_.upload(parameters_.data(), host+parameterOffset, passes.size_bytes());
        if (!history.empty()) {
            std::memcpy(host+bytes, history.data(), bytes);
            runtime_.upload(previous_.data(), host+bytes, bytes);
        }
        void* source = source_.data();
        void* target = target_.data();
        void* previous = history.empty() ? source : previous_.data();
        for (std::size_t i=0; i<passes.size(); ++i) {
            auto* parameters = static_cast<std::byte*>(parameters_.data()) + i*sizeof(Pass);
            void* args[]{&source, &previous, &target, &parameters};
            // The largest LDS user is a tile of 16 rows, including both blur halos.
            constexpr unsigned scratchBytes = 16 * (16 + 2*50) * sizeof(unsigned);
            runtime_.launch(kernel_, {(width+15)/16, (height+15)/16}, {256}, args, scratchBytes);
            std::swap(source, target);
        }
        runtime_.download(host, source, bytes);
        runtime_.synchronize();
        std::memcpy(output.data(), host, bytes);
        return true;
    }
};

} // namespace
#endif

std::unique_ptr<Compute> CreateAmdCompute() {
#if OKUFLOW_AMD_EFFECTS
    try { return std::make_unique<AmdCompute>(); }
    catch (const amd::NoDeviceError&) {}
#endif
    return {};
}
} // namespace okuflow::processing
