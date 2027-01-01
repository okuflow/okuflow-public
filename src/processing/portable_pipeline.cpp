#include "okuflow/common/portable_pipeline.hpp"
#include "compute.hpp"
#include "effects.hpp"
#include "geometry.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <mutex>
#include <optional>
#include <thread>
#include <type_traits>
#include <utility>

namespace okuflow::processing {

std::uint64_t AppearanceSignature(const ProcessingSettings& s) {
    std::uint64_t signature = 14695981039346656037ull;
    const auto mix = [&](auto value) {
        using T = decltype(value);
        const auto bits = [&]() -> std::uint64_t {
            if constexpr (std::is_floating_point_v<T>) return std::bit_cast<std::uint32_t>(value);
            else return static_cast<std::uint64_t>(value);
        }();
        signature = (signature ^ bits) * 1099511628211ull;
    };
    // Explicit members, never struct padding, pointers, frame-clock diagnostics
    // or view-only geometry. Every actual effect setting participates.
    mix(s.enableBlackWhite); mix(s.blackWhiteThreshold);
    mix(s.enableBlur); mix(s.blurRadius); mix(s.blurSigma);
    mix(s.enableSpatialSharpen); mix(s.spatialUpscaler); mix(s.spatialSharpness); mix(s.stagingFormat);
    mix(s.enableTemporalSmoothing); mix(s.temporalSmoothingAlpha);
    mix(s.enableStabilization); mix(s.enableBumpHold);
    mix(s.displayColorTransform); mix(s.displayColorLutGeneration);
    mix(s.textForegroundBgra); mix(s.textBackgroundBgra); mix(s.contrast); mix(s.brightness);
    mix(s.enableKeystone); mix(s.enableAutoContrast); mix(s.autoContrastStrength);
    mix(s.enableAutoTextClarity); mix(s.enableBackgroundFlatten); mix(s.backgroundFlattenStrength);
    mix(s.enableAdaptiveBinarization); mix(s.sauvolaStrength); mix(s.binarizationSoftness);
    mix(s.textPolarityMode); mix(s.strokeWeight); mix(s.enableSmartSharpen); mix(s.smartSharpenStrength);
    mix(s.enableClahe); mix(s.claheClipLimit); mix(s.enableTwoColorText);
    mix(s.enableTextHysteresis); mix(s.textHysteresisStrength); mix(s.enableSelectiveSharpen);
    mix(s.enableFocusDetection); mix(s.focusThreshold); mix(s.enableGlareSuppression); mix(s.glareSuppressionStrength);
    mix(s.enableMlSuperRes); mix(s.mlSuperResStrength); mix(s.mlSuperResUltra1440p);
    mix(s.enableMlSuperRes && !s.mlSuperResUltra1440p && s.zoomAmount >= 1.33f);
    return signature;
}

namespace {
// Keep analysis, temporal history and all annotation coordinates at native
// size. Only the display sampler sees this optional larger image.
std::shared_ptr<EnlargedScene> ZoomTarget(const ProcessingSettings& s, unsigned w, unsigned h) {
    if (!s.enableMlSuperRes || (!s.mlSuperResUltra1440p && !(s.zoomAmount >= 1.33f))) return {};
    const bool wide = w >= h;
    const unsigned major = s.mlSuperResUltra1440p ? 2560 : 4096;
    const unsigned minor = s.mlSuperResUltra1440p ? 1440 : 2160;
    const double scale = std::min({2.0, double(wide ? major : minor)/w, double(wide ? minor : major)/h});
    if (scale <= 1) return {};
    auto result = std::make_shared<EnlargedScene>();
    result->width = unsigned(std::round(scale*w));
    result->height = unsigned(std::round(scale*h));
    return result;
}

struct Job {
    PortablePipeline::Key key;
    ProcessingSettings settings;
    std::array<std::uint32_t, 256> lut{};
    std::vector<std::uint8_t> pixels;
    PortablePipeline::Completion completion;
    std::uint64_t generation{};
    bool hasLut{};
    ScreenCorrection correction;
    std::uint64_t revision{};
};
struct Finished {
    PortablePipeline::Result result;
    PortablePipeline::Completion completion;
    std::uint64_t revision{};
};

class Processor {
public:
    void Run(Job& job, PortablePipeline::Result& result) {
        const auto& key = job.key;
        auto& s = job.settings;
        s.displayColorLut = job.hasLut ? job.lut.data() : nullptr;
        if (!key.width || !key.height || key.width > 32768 || key.height > 32768 ||
            job.pixels.size() != std::size_t(key.width) * key.height * 4) return;
        if (generation_ != job.generation || !key.Continues(last_)) {
            geometry_.Reset();
            effects_ = {};
            history_.clear();
        } else if (key.appearance != last_.appearance) {
            // Never blend two display recipes. Geometry tracks the source independently.
            history_.clear();
        }
        generation_ = job.generation;
        last_ = key;
        if (!geometry_.Apply(key.width, key.height, job.pixels, s, result.analysis, job.correction))
            result.analysis = std::move(job.pixels);
        result.held = geometry_.Held();
        if (s.enableKeystone) {
            result.corners = geometry_.Corners();
            result.corrected = true;
        }
        const auto text = s.TextClarityStages();
        const bool rememberMask = text.hysteresis && (text.adaptive || (text.smartSharpen && text.selectiveSharpen));
        const bool remember = s.enableTemporalSmoothing || rememberMask;
        result.composite = result.held || (remember && !history_.empty());
        const auto passes = BuildPasses(s, key.width, key.height, result.analysis, !history_.empty(), &effects_);
        result.focusScore = effects_.focusScore;
        auto zoom = ZoomTarget(s, key.width, key.height);
        if (passes.empty() && !zoom) {
            result.pixels = std::move(result.analysis);
            result.success = true;
        } else {
            if (passes.empty()) result.pixels = result.analysis;
            else result.pixels.resize(result.analysis.size());
            const auto now = std::chrono::steady_clock::now();
            for (const auto backend : kComputeOrder) {
                if (backend < preferred_ || backend < ComputeBackend::Amd) continue;
                auto& slot = slots_[static_cast<std::size_t>(backend)];
                if (now < slot.retry) continue;
                try {
                    if (!slot.executor) {
                        switch (backend) {
                        case ComputeBackend::Amd: slot.executor = CreateAmdCompute(); break;
                        case ComputeBackend::DirectX: slot.executor = CreateDirectXCompute(); break;
                        case ComputeBackend::Vulkan: slot.executor = CreateVulkanCompute(); break;
                        case ComputeBackend::Cpu: slot.executor = CreateCpuCompute(); break;
                        default: break;
                        }
                    }
                    bool complete = slot.executor && (passes.empty() || slot.executor->Run(
                        key.width, key.height, result.analysis, history_, passes, result.pixels));
                    if (complete && zoom) {
                        // Allocate the extra display buffer before dispatch. If
                        // it cannot fit, the base scene remains usable.
                        try {
                            zoom->pixels.resize(std::size_t(zoom->width)*zoom->height*4);
                        } catch (const std::bad_alloc&) {
                            zoom.reset();
                        }
                        if (zoom && Enlarge(*slot.executor, key.width, key.height, result.pixels,
                                            zoom->width, zoom->height, s.mlSuperResStrength, zoom->pixels))
                            result.enlarged = std::move(zoom);
                        else if (zoom && backend != ComputeBackend::Cpu)
                            complete = false;
                    }
                    if (complete) {
                        slot.failures = 0;
                        result.backend = backend;
                        result.success = true;
                        // Do not retain a second device after the preferred one recovers.
                        for (const auto lower : kComputeOrder)
                            if (lower > backend) slots_[static_cast<std::size_t>(lower)].executor.reset();
                        break;
                    }
                } catch (...) {
                    slot.executor.reset();
                }
                // A missing adapter should not be probed every frame. A live
                // executor gets one retry after loss before we recreate it.
                if (backend != ComputeBackend::Cpu) {
                    slot.failures = std::min(slot.failures + 1u, 5u);
                    if (slot.failures > 1) slot.executor.reset();
                    const auto seconds = slot.executor ? 2u : (5u << slot.failures);
                    slot.retry = std::chrono::steady_clock::now() + std::chrono::seconds(seconds);
                }
            }
        }
        if (remember && result.success) history_ = result.pixels;
        else history_.clear();
        if (rememberMask && result.success)
            for (std::size_t i = 3; i < result.pixels.size(); i += 4) result.pixels[i] = 255;
    }
private:
    Geometry geometry_;
    EffectState effects_;
    std::vector<std::uint8_t> history_;
    PortablePipeline::Key last_{};
    std::uint64_t generation_{};
    struct Slot {
        std::unique_ptr<Compute> executor;
        std::chrono::steady_clock::time_point retry{};
        unsigned failures{};
    };
    const ComputeBackend preferred_{PreferredComputeBackend()};
    std::array<Slot, kComputeOrder.size()> slots_;
};
} // namespace

struct PortablePipeline::State {
    static constexpr auto kIdleRelease = std::chrono::seconds(10);
    mutable std::mutex mutex;
    std::condition_variable wake;
    std::optional<Job> pending;
    std::optional<Finished> ready;
    std::uint64_t generation{1};
    bool stop{}, running{};

    void Work() {
        std::optional<Processor> processor;
        for (;;) {
            std::unique_lock lock(mutex);
            const auto due = [&] { return stop || pending; };
            // Reset fences results by generation, and Processor drops its
            // source history on a new generation. Keep the device and its
            // retry backoff across sources; cancelling one frame must not
            // make the following frame start cold. Release them only after
            // the pipeline stays unused.
            if (!processor) wake.wait(lock, due);
            else if (!wake.wait_for(lock, kIdleRelease, due)) {
                lock.unlock();
                processor.reset();
                continue;
            }
            if (stop) return;
            auto job = std::move(*pending);
            pending.reset();
            running = true;
            lock.unlock();
            Finished frame{{}, std::move(job.completion), job.revision};
            frame.result.key = job.key;
            try {
                if (!processor) processor.emplace();
                processor->Run(job, frame.result);
            }
            catch (...) { frame.result.success = false; }
            if (!frame.result.success)
                frame.result.pixels = frame.result.analysis.empty()
                    ? std::move(job.pixels) : std::move(frame.result.analysis);
            lock.lock();
            running = false;
            if (stop) return;
            if (generation == job.generation) ready = std::move(frame);
        }
    }
};

bool PortablePipeline::Key::SameSource(const Key& prior) const {
    return epoch == prior.epoch && rotation == prior.rotation && width == prior.width &&
           height == prior.height && media == prior.media && request == prior.request && archive == prior.archive;
}

bool PortablePipeline::Key::Continues(const Key& prior) const {
    if (!SameSource(prior) || sequence <= prior.sequence) return false;
    if (!media) return true;
    return playing && prior.playing && pts100ns > prior.pts100ns &&
           std::uint64_t(pts100ns) - std::uint64_t(prior.pts100ns) <= 5'000'000;
}

KeystoneTrackingState PortablePipeline::Tracking() const {
    return {paused_, position_ > 0, paused_ && !detect_ && !corrections_.empty(), detect_,
            corrections_.empty() ? 0 : int(position_ + 1), int(corrections_.size())};
}

void PortablePipeline::ClearCorrections() {
    if (!corrections_.empty() || paused_ || detect_) ++revision_;
    ForgetCorners();
}

void PortablePipeline::ForgetCorners() {
    corrections_.clear();
    position_ = 0;
    paused_ = detect_ = false;
}

void PortablePipeline::Remember(const ScreenCorrection::Corners& corners) {
    if (!corrections_.empty()) {
        const auto& prior = corrections_[position_];
        float delta = 0;
        for (std::size_t i = 0; i < 8; i += 2)
            delta = std::max(delta, std::hypot(prior[i]-corners[i], prior[i+1]-corners[i+1]));
        if (delta < 0.75f) return;
        corrections_.resize(position_+1);
    }
    corrections_.push_back(corners);
    if (corrections_.size() > 32) corrections_.erase(corrections_.begin());
    position_ = corrections_.size()-1;
}

void PortablePipeline::PauseTracking(bool paused) {
    if (paused_ == paused && !detect_) return;
    paused_ = paused;
    detect_ = false;
    ++revision_;
}

bool PortablePipeline::StepCorrection(int direction) {
    if (!direction || corrections_.empty() || detect_) return false;
    if (direction < 0) {
        if (!position_) return false;
        --position_;
    } else if (position_+1 < corrections_.size()) ++position_;
    else detect_ = true;
    paused_ = true;
    ++revision_;
    return true;
}

std::uint64_t PortablePipeline::Appearance(const ProcessingSettings& settings) const {
    return AppearanceSignature(settings) ^ (settings.enableKeystone ? revision_ : 0);
}

PortablePipeline::~PortablePipeline() {
    if (!state_) return;
    std::lock_guard lock(state_->mutex);
    state_->stop = true;
    state_->pending.reset();
    state_->ready.reset();
    state_->wake.notify_one();
}
void PortablePipeline::Reset() {
    ClearCorrections();
    lastKey_ = {};
    if (!state_) return;
    std::lock_guard lock(state_->mutex);
    ++state_->generation;
    state_->pending.reset();
    state_->ready.reset();
}
void PortablePipeline::Submit(Key key, ProcessingSettings settings,
                              std::vector<std::uint8_t> pixels, Completion completion) {
    if (!state_) {
        auto state = std::make_shared<State>();
        std::thread([state] { state->Work(); }).detach();
        state_ = std::move(state);
    }
    Job job{key, settings, {}, std::move(pixels), std::move(completion)};
    if (!settings.enableKeystone || !key.SameSource(lastKey_)) {
        // Identity is already fenced by the source key. Clearing an old
        // source must not supersede the first submission of the new one.
        ForgetCorners();
    }
    lastKey_ = key;
    job.revision = revision_;
    job.correction.immediate = key.media && !key.playing;
    if (paused_ && !corrections_.empty()) job.correction = {
        corrections_[position_], true, detect_, job.correction.immediate};
    job.hasLut = settings.displayColorLut != nullptr;
    if (job.hasLut)
        std::copy_n(settings.displayColorLut, job.lut.size(), job.lut.begin());
    job.settings.displayColorLut = nullptr;
    std::lock_guard lock(state_->mutex);
    job.generation = state_->generation;
    state_->pending = std::move(job);
    state_->wake.notify_one();
}
void PortablePipeline::Drain() {
    if (!state_) return;
    std::unique_lock lock(state_->mutex);
    auto ready = std::exchange(state_->ready, std::nullopt);
    lock.unlock();
    if (!ready) return;
    const auto& result = ready->result;
    if (result.corrected && result.success && ready->revision == revision_ &&
        result.key.SameSource(lastKey_) && (!paused_ || detect_)) {
        if (corrections_.empty()) {
            const float right = float(result.key.width-1), bottom = float(result.key.height-1);
            Remember({0,0,right,0,right,bottom,0,bottom});
        }
        Remember(result.corners);
        detect_ = false;
    }
    if (ready->completion) ready->completion(std::move(ready->result));
}
bool PortablePipeline::Busy() const {
    if (!state_) return false;
    std::lock_guard lock(state_->mutex);
    return state_->running || state_->pending || state_->ready;
}

} // namespace okuflow::processing
