#pragma once

#include "model.hpp"
#include "hip_runtime.hpp"
#include <span>
#include <vector>

namespace okuflow::amd {

// The fused detector head uses two LDS tiles. Require room for both
// before accepting work, even on a page that only needs the Tiny model.
inline constexpr unsigned heatmap_shared_bytes = 8192;

struct ModelVerificationError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

[[nodiscard]] const Recipe& recipe_for(std::string_view name);
[[nodiscard]] const Recipe& recipe_by_source(std::string_view digest, bool detector);

// RDNA 2 has signed four-byte dot products. On later targets keep the
// existing half-precision matrix path. Only a package with calibrated
// input means uses INT8. Without them the Medium recognizer drops accents.
// INT8 detection merged columns on a page that FP16 reads in order, and the
// Small recognizer gained no measurable time.
enum class ProjectionMath { standard, prefer_int8 };

// Both networks share a single module, stream and activation workspace.
class Program {
public:
    explicit Program(Runtime& runtime, ProjectionMath math = ProjectionMath::standard);
    [[nodiscard]] bool packs_int8() const noexcept { return fn_.byte_product != nullptr; }
    // Synthetic known answers on the actual module before it reads a picture.
    void verify();
    Runtime& runtime;
    Buffer scratch;
    std::uint64_t launches{}, int8_projections{};

private:
    friend class Network;
    struct Functions {
        Kernel stem, stem_join, pointwise, convolve, heatmap,
            depthwise, max_concat, channel_mean, scale, residual, up_add, pyramid,
            pool, normalize, attention, filter_strip, dense_pointwise, narrow, convolve16, convolve32, convolve64,
            class_scores, merge_scores;
        Kernel quant_filter{}, quant_rows{}, byte_product{};
    } fn_{};
};

// Keep the exact hashed bytes and their recipe together. The digest is that of
// the supplied bytes. A mismatch with the recipe refuses the model.
class VerifiedWeights {
public:
    VerifiedWeights(const Recipe& recipe, std::span<const std::byte> bytes, std::string_view sha256);
    [[nodiscard]] bool detector() const noexcept { return recipe_.detector; }

private:
    friend class Network;
    const Recipe& recipe_;
    std::vector<std::byte> bytes_;
};

class Network {
public:
    Network(Program& program, VerifiedWeights weights);
    // restore_padding is for shortened rows of an originally 1024-wide
    // recognizer input. Raw numerical fixtures can use real narrow models.
    void prepare(int batch, int height, int width, bool restore_padding = false);
    [[nodiscard]] int output_channels() const noexcept { return recipe_.steps.back().channels; }
    [[nodiscard]] std::size_t input_bytes() const noexcept { return input_bytes_; }
    [[nodiscard]] std::size_t output_bytes() const noexcept { return output_bytes_; }
    [[nodiscard]] std::size_t arena_bytes() const noexcept { return arena_bytes_; }

    // Device buffers must remain valid until the stream drains. A detector
    // writes its FP32 map. A recognizer writes one ClassScore for each step.
    void run(void* input, void* output);

private:
    Program& program_;
    const Recipe& recipe_;
    Buffer weights_;
    void pack_projections();
    [[nodiscard]] bool uses_int8() const noexcept {
        return program_.packs_int8() && recipe_.calibrated;
    }
    enum class Packing { pending, incomplete, ready };
    Packing packing_{Packing::pending};
    // Packed inputs share the ordinary, cleared activation arena.
    static constexpr std::size_t no_row = static_cast<std::size_t>(-1);
    std::vector<std::size_t> byte_rows_;
    std::vector<Parameters> shapes_;
    std::vector<std::size_t> offsets_;
    std::size_t input_bytes_{}, output_bytes_{}, arena_bytes_{};
    std::size_t parts_offset_{};
    bool restore_padding_{};
};

} // namespace okuflow::amd
