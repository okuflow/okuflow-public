#include "../src/processing/effects.hpp"
#include "okuflow/common/portable_pipeline.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <string_view>
#include <thread>

using namespace okuflow;
using namespace okuflow::processing;
using Image = std::vector<std::uint8_t>;

namespace {
void Check(bool valid, const char* error) {
    if (!valid) {
        std::cerr << error << '\n';
        std::exit(1);
    }
}

Image Pattern(unsigned w, unsigned h, unsigned seed) {
    Image input(w * h * 4);
    for (unsigned i = 0; i < input.size(); i += 4) {
        for (unsigned c = 0; c < 3; ++c) {
            seed = 1664525u * seed + 1013904223u;
            input[i+c] = std::uint8_t(seed >> 24);
        }
        input[i+3] = 255;
    }
    return input;
}

void CheckPasses(Compute& cpu, Compute& candidate, unsigned w, unsigned h) {
    const auto input = Pattern(w,h,41);
    const auto history = Pattern(w,h,13);
    Image expected(input.size()), actual(input.size());
    std::array<std::uint32_t,256> lut{};
    for (unsigned i = 0; i < 256; ++i) lut[i] = 0xff000000u | i << 16 | ((255-i) << 8);
    auto compare = [&](const ProcessingSettings& settings, const char* name, int tolerance = 0) {
        EffectState state;
        const auto passes = BuildPasses(settings,w,h,input,true,&state);
        Check(!passes.empty(), "Missing passes");
        Check(cpu.Run(w,h,input,history,passes,expected), "CPU reference failed");
        Check(expected != input, "Pass had no effect on test pattern");
        Check(candidate.Run(w,h,input,history,passes,actual), "Compute failed");
        int maxError = 0;
        for (std::size_t i = 0; i < actual.size(); ++i)
            maxError = std::max(maxError,std::abs(int(expected[i])-int(actual[i])));
        std::cout << name << " " << w << "x" << h << " passes=" << passes.size()
                  << " max byte error=" << maxError << std::endl;
        Check(maxError <= tolerance, "Results differ");
        if (settings.enableFocusDetection) Check(state.focusScore > 0.f, "No focus measurement");
    };
    ProcessingSettings s;
    Check(BuildPasses(s,w,h,input,false).empty(),"Identity must bypass compute");
    s.enableBlur = true;
    s.blurRadius = 7;
    s.blurSigma = 2.1f;
    compare(s,"gaussian",1);
    s.enableAutoContrast = true;
    s.contrast = 1.2f;
    s.brightness = 0.05f;
    s.enableTemporalSmoothing = true;
    compare(s,"levels+temporal",2);
    s = {};
    s.enableBlackWhite = true;
    s.displayColorLut = lut.data();
    s.displayColorTransform = DisplayColorTransform::kLumaLut;
    compare(s,"palette");
    s = {};
    s.enableSpatialSharpen = true;
    compare(s,"nis",2);
    s.spatialUpscaler = SpatialUpscaler::kFsrEasuRcas;
    compare(s,"rcas",2);
    s = {};
    s.enableAutoTextClarity = s.enableSmartSharpen = s.enableFocusDetection = true;
    s.enableBackgroundFlatten = s.enableGlareSuppression = s.enableSelectiveSharpen = true;
    s.enableClahe = true;
    // Seven passes quantize intermediate BGRA8 values independently. A
    // one-level luma difference can span three levels after local contrast.
    compare(s,"text",3);
    s.enableTextHysteresis = true;
    s.strokeWeight = -1;
    compare(s,"selective thin with mask history",3);
    const auto thin = actual;
    s.strokeWeight = 1;
    compare(s,"selective bold with mask history",3);
    bool strokeVisible = false;
    for (std::size_t i = 0; i < actual.size(); ++i)
        if (i%4 != 3 && thin[i] != actual[i]) strokeVisible = true;
    Check(strokeVisible, "Selective stroke weight changed only the mask");
    s.enableAdaptiveBinarization = s.enableTwoColorText = true;
    s.strokeWeight = 1;
    compare(s,"adaptive",2);

    for (const auto width : {2*w, w+w/3}) {
        const auto height = width == 2*w ? 2*h : h+h/3;
        Check(Enlarge(cpu,w,h,input,width,height,.7f,expected), "Reference zoom failed");
        Check(Enlarge(candidate,w,h,input,width,height,.7f,actual), "Zoom failed");
        int error = 0;
        for (std::size_t i = 0; i < actual.size(); ++i)
            error = std::max(error,std::abs(int(expected[i])-int(actual[i])));
        std::cout << "zoom " << width << "x" << height << " max byte error=" << error << std::endl;
        Check(error <= 1, "Zoom interpolation differs");
        Check(Enlarge(candidate,w,h,input,width,height,0.f,actual) && actual != expected, "Zoom strength ignored");
    }
    const Image pixel{10,40,250,255};
    Check(Enlarge(candidate,1,1,pixel,2,2,1.f,actual), "Tiny zoom failed");
    for (unsigned i = 0; i < 16; ++i) Check(actual[i] == pixel[i%4], "Constant zoom changed");
    Check(!Enlarge(candidate,w,h,input,w-1,h,1.f,actual), "Accepted a smaller output");
    Check(!Enlarge(candidate,w,h,input,4096,4096,1.f,actual), "Accepted oversized zoom");
}

void CheckMailbox(ComputeBackend expectedBackend) {
    PortablePipeline pipeline;
    ProcessingSettings s;
    s.enableTemporalSmoothing = true;
    s.temporalSmoothingAlpha = 0.5f;
    s.displayColorTransform = DisplayColorTransform::kInvert;
    const auto appearance = AppearanceSignature(s);
    const auto pixels = Pattern(61,47,5);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    const auto drain = [&] {
        while (pipeline.Busy() && std::chrono::steady_clock::now() < deadline) {
            pipeline.Drain();
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        Check(!pipeline.Busy(),"Worker did not complete");
    };
    for (unsigned i = 1; i <= 20; ++i)
        pipeline.Submit({1,i,appearance,61,47},s,pixels,[](auto&&) { Check(false,"Stale completion"); });
    pipeline.Reset();
    const auto owner = std::this_thread::get_id();
    int calls = 0;
    for (unsigned i = 1; i <= 2; ++i) {
        pipeline.Submit({2,i,appearance,61,47},s,pixels,[&](PortablePipeline::Result&& result) {
            ++calls;
            Check(std::this_thread::get_id() == owner,"Callback delivered on worker");
            Check(result.success && result.key.epoch == 2 && result.key.sequence == i,"Wrong result");
            Check(result.backend == expectedBackend,"Requested backend did not run");
            Check(result.composite == (i == 2),"History crossed reset or was lost");
            Check(result.analysis == pixels && result.pixels != pixels,"Analysis must stay neutral");
        });
        drain();
    }
    Check(calls == 2,"Completion lost");
    // Media seeks and superseded frames reset the pipeline between samples.
    // Every accepted frame after a reset must still complete, without history.
    for (unsigned i = 1; i <= 8; ++i) {
        pipeline.Submit({3,i,appearance,61,47},s,pixels,[](auto&&) { Check(false,"Cancelled completion"); });
        pipeline.Reset();
        pipeline.Submit({3,i,appearance,61,47},s,pixels,[&](PortablePipeline::Result&& result) {
            ++calls;
            Check(result.success && result.key.sequence == i && !result.composite,"Wrong result after reset");
        });
        drain();
    }
    Check(calls == 10,"Reset lost the next frame");

    s = {};
    s.enableAutoTextClarity = s.enableSmartSharpen = s.enableSelectiveSharpen = true;
    s.enableTextHysteresis = true;
    s.textHysteresisStrength = .25f;
    s.enableMlSuperRes = true;
    s.zoomAmount = 1.25f;
    const auto native = AppearanceSignature(s);
    s.zoomAmount = 1.33f;
    Check(native != AppearanceSignature(s), "Zoom crossing reused native scene");
    PortablePipeline::Key key{4,1,AppearanceSignature(s),61,47,0,1,1,0,true,true};
    const auto frame = [&](bool expectedHistory) {
        bool seen = false;
        pipeline.Submit(key,s,pixels,[&](PortablePipeline::Result&& result) {
            seen = true;
            Check(result.success && result.backend == expectedBackend, "Display backend failed");
            Check(result.composite == expectedHistory, "Ink history crossed a playback boundary");
            Check(result.analysis == pixels, "Zoom affected OCR input");
            Check(result.enlarged && result.enlarged->width == 122 && result.enlarged->height == 94,
                  "Expected a separate zoom image");
            for (std::size_t i = 3; i < result.pixels.size(); i+=4)
                Check(result.pixels[i] == 255, "Ink mask leaked into display alpha");
        });
        drain();
        Check(seen,"Playback frame lost");
        ++key.sequence;
        key.pts100ns += 330000;
    };
    frame(false);
    frame(true);
    ++key.request;
    frame(false);
    ++key.archive;
    frame(false);
    key.pts100ns += 5000000;
    frame(false);
    key.pts100ns -= 660000;
    frame(false);
    key.playing = false;
    frame(false);
    key.playing = true;
    frame(false);
    frame(true);
    s = {};
    s.enableMlSuperRes = s.mlSuperResUltra1440p = true;
    key.appearance = AppearanceSignature(s);
    frame(false);
}
} // namespace

int main(int argc, char** argv) {
    const std::string_view backend = argc > 1 ? argv[1] : "cpu";
    auto cpu = CreateCpuCompute();
    auto candidate = backend == "amd" ? CreateAmdCompute() :
                     backend == "directcompute" ? CreateDirectXCompute() :
                     backend == "vulkan" ? CreateVulkanCompute() : CreateCpuCompute();
    if (!candidate) {
        std::cerr << backend << " unavailable\n";
        return 77;
    }
    CheckPasses(*cpu,*candidate,37,29);
    CheckPasses(*cpu,*candidate,129,74);
    CheckMailbox(backend == "amd" ? ComputeBackend::Amd :
                 backend == "directcompute" ? ComputeBackend::DirectX :
                 backend == "vulkan" ? ComputeBackend::Vulkan : ComputeBackend::Cpu);
    return 0;
}
