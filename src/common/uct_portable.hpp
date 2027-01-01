#pragma once

#include "okuflow/common/uct_paddle.hpp"
#include "okuflow/common/compute_backend.hpp"

namespace okuflow::uct {

// Worker-confined, synchronous tensor sessions. The shared Paddle path owns
// pixels, geometry, cancellation, decoding and the selected dictionary.
std::unique_ptr<PaddleInferenceSession> OpenDirectMlSession(const QString& root, const QByteArray& model,
                                                    bool detector);
std::unique_ptr<PaddleInferenceSession> OpenVulkanSession(const QString& root, bool detector);

// Opt-in native AMD path. Both networks run through HIP on one Radeon. Throws
// with a plain reason if the build, card, driver or installed models do not fit.
struct PaddleSessions {
    std::unique_ptr<PaddleInferenceSession> detector, recognizer;
    QString detail;
};
bool AmdBackendBuilt();
PaddleSessions OpenAmdSessions(const QString& root, const PaddleAssets& assets);

struct PaddleCandidate {
    ComputeBackend backend;
    std::unique_ptr<Recognizer> recognizer;
};
std::vector<PaddleCandidate> PaddleCandidates(const ModelSettings& settings,
                                              const QString& preparationCache = {},
                                              ComputeBackend first = PreferredComputeBackend());

} // namespace okuflow::uct
