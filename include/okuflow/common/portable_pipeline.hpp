#pragma once

#include "okuflow/common/compute_backend.hpp"
#include "okuflow/common/processing_settings.hpp"
#include <array>
#include <functional>
#include <memory>
#include <vector>

namespace okuflow::processing {

std::uint64_t AppearanceSignature(const ProcessingSettings& settings);

struct ScreenCorrection {
    using Corners = std::array<float, 8>;
    Corners corners{};
    bool paused{}, detect{}, immediate{};
};

struct EnlargedScene {
    unsigned width{}, height{};
    std::vector<std::uint8_t> pixels;
};

// The owner polls completions on its presentation clock. No vendor call runs
// under the mailbox lock or on the thread that submits/receives frames.
class PortablePipeline {
public:
    struct Key {
        std::uint64_t epoch{}, sequence{}, appearance{};
        unsigned width{}, height{};
        int rotation{};
        // A decoder generation changes on seeks, including forward seeks.
        std::uint64_t request{}, archive{};
        std::int64_t pts100ns{};
        bool media{}, playing{};
        bool operator==(const Key&) const = default;
        bool Continues(const Key& prior) const;
        bool SameSource(const Key& prior) const;
    };
    struct Result {
        Key key;
        std::vector<std::uint8_t> pixels;
        std::vector<std::uint8_t> analysis;
        std::shared_ptr<const EnlargedScene> enlarged;
        ComputeBackend backend{ComputeBackend::Cpu};
        float focusScore{-1.0f};
        bool held{}, composite{}, success{};
        ScreenCorrection::Corners corners{};
        bool corrected{};
    };
    using Completion = std::function<void(Result&&)>;

    PortablePipeline() = default;
    PortablePipeline(const PortablePipeline&) = delete;
    PortablePipeline& operator=(const PortablePipeline&) = delete;
    ~PortablePipeline();
    void Submit(Key key, ProcessingSettings settings, std::vector<std::uint8_t> pixels,
                Completion completion);
    void Reset();
    void Drain();
    bool Busy() const;
    // Called on the submission thread. The worker only sees a snapshot.
    KeystoneTrackingState Tracking() const;
    void PauseTracking(bool paused);
    bool StepCorrection(int direction);
    std::uint64_t Appearance(const ProcessingSettings& settings) const;
    void ClearCorrections();
private:
    struct State;
    std::shared_ptr<State> state_;
    std::vector<ScreenCorrection::Corners> corrections_;
    Key lastKey_{};
    std::size_t position_{};
    std::uint64_t revision_{};
    bool paused_{}, detect_{};
    void ForgetCorners();
    void Remember(const ScreenCorrection::Corners& corners);
};

} // namespace okuflow::processing
