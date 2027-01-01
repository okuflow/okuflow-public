#include "uct_portable.hpp"

#if OKUFLOW_UCT_AMD && defined(_WIN32)
#include "adapter.hpp"
#include "network.hpp"
#include "padding.hpp"

#include <QCryptographicHash>
#include <QDir>
#include <QFile>

#include <algorithm>
#include <cstring>
#endif

#include <stdexcept>

namespace okuflow::uct
{
#if OKUFLOW_UCT_AMD && defined(_WIN32)
namespace
{
constexpr unsigned kRecognizerBatch = 8;
constexpr unsigned kCanvas = amd::padding::full;

// One HIP device, stream and activation workspace for both networks. The
// host buffers are page-locked and owned here, so a lost GPU can never write
// into memory that the application has reused.
struct Engine
{
    amd::Runtime runtime;
    amd::Program program;
    amd::Buffer hostInput, hostOutput, input, output;

    explicit Engine(std::uint64_t luid)
        : runtime(amd::compiled_targets(), luid), program(runtime, amd::ProjectionMath::prefer_int8)
    {
        program.verify();
    }

    static void Reserve(amd::Buffer &buffer, std::size_t bytes, auto allocate)
    {
        if (buffer.size() >= bytes)
            return;
        buffer = {};
        buffer = allocate(bytes);
    }

    // Returns after the output has arrived in host memory. The caller checks
    // cancellation between calls, so no GPU work outlives its input.
    const void *Run(amd::Network &network, std::span<const float> pixels)
    {
        const auto in = network.input_bytes(), out = network.output_bytes();
        if (pixels.size_bytes() != in)
            throw std::runtime_error("Unsupported AMD OCR tensor size.");
        const auto host = [&](std::size_t bytes) { return runtime.allocate_host(bytes); };
        const auto device = [&](std::size_t bytes) { return runtime.allocate(bytes); };
        Reserve(hostInput, in, host);
        Reserve(input, in, device);
        Reserve(hostOutput, out, host);
        Reserve(output, out, device);
        std::memcpy(hostInput.data(), pixels.data(), in);
        runtime.upload(input.data(), hostInput.data(), in);
        network.run(input.data(), output.data());
        runtime.download(hostOutput.data(), output.data(), out);
        runtime.synchronize();
        return hostOutput.data();
    }
};

amd::VerifiedWeights LoadWeights(const QString &root, const QByteArray &sourceSha256, bool detector)
{
    const auto &recipe = amd::recipe_by_source(
        {sourceSha256.constData(), std::size_t(sourceSha256.size())}, detector);
    QFile file(QDir(root).filePath("amd/" + QString::fromLatin1(recipe.name.data(), qsizetype(recipe.name.size())) +
                                   ".bin"));
    if (!file.open(QIODevice::ReadOnly) || file.size() != qint64(recipe.bytes))
        throw std::runtime_error("The AMD text models are not installed.");
    const QByteArray bytes = file.read(file.size());
    const QByteArray digest = QCryptographicHash::hash(bytes, QCryptographicHash::Sha256).toHex();
    return {recipe, std::as_bytes(std::span(bytes.constData(), std::size_t(bytes.size()))),
            {digest.constData(), std::size_t(digest.size())}};
}

class Detector final : public PaddleInferenceSession
{
  public:
    Detector(std::shared_ptr<Engine> engine, amd::VerifiedWeights weights)
        : engine_(std::move(engine)), network_(engine_->program, std::move(weights))
    {
        // The largest input. Later shapes reuse this workspace.
        const std::vector<float> blank(3 * 960 * 960);
        Run(blank, std::array<std::int64_t, 4>{1, 3, 960, 960});
    }
    PaddleTensor Run(std::span<const float> data, std::span<const std::int64_t> shape) override
    {
        if (shape.size() != 4 || shape[0] != 1 || shape[1] != 3 || shape[2] < 32 || shape[2] > 960 ||
            shape[3] < 32 || shape[3] > 960)
            throw std::runtime_error("Unsupported AMD OCR tensor shape.");
        engine_->runtime.activate();
        network_.prepare(1, int(shape[2]), int(shape[3]));
        const auto *map = static_cast<const float *>(engine_->Run(network_, data));
        PaddleTensor result{{map, map + shape[2] * shape[3]}, {1, 1, shape[2], shape[3]}};
        if (!std::all_of(result.data.begin(), result.data.end(),
                         [](float value) { return value >= -0.01f && value <= 1.01f; }))
            throw std::runtime_error("Invalid PaddleOCR probability.");
        return result;
    }

  private:
    std::shared_ptr<Engine> engine_;
    amd::Network network_;
};

class LineReader final : public PaddleInferenceSession
{
  public:
    LineReader(std::shared_ptr<Engine> engine, amd::VerifiedWeights weights)
        : engine_(std::move(engine)), network_(engine_->program, std::move(weights))
    {
    }
    PaddleTensor Run(std::span<const float>, std::span<const std::int64_t>) override
    {
        throw std::logic_error("The AMD recognizer returns the best classes only.");
    }
    int RowCapacity() const override { return kRecognizerBatch; }
    // Small and Medium restore neutral columns to a 1024-pixel canvas.
    int RowWidth(int validWidth) const override
    {
        // Tiny's sequence convolutions consume the actual row extent. Use
        // the same three input sizes and neutral margin as DirectML.
        if (network_.output_channels() == 6906)
            return validWidth <= 224 ? 256 : validWidth <= 480 ? 512 : kCanvas;
        return int(amd::padding::input_width(unsigned(std::clamp(validWidth, 1, int(kCanvas)))));
    }
    PaddleBestSteps ReadRows(std::span<const float> pixels, int rows, int width) override
    {
        if (rows < 1 || rows > int(kRecognizerBatch) || width < 1 || !amd::padding::supported(unsigned(width)))
            throw std::runtime_error("Unsupported AMD OCR row shape.");
        engine_->runtime.activate();
        const bool restore = network_.output_channels() != 6906;
        network_.prepare(rows, 48, width, restore);
        const auto *scores = static_cast<const amd::ClassScore *>(engine_->Run(network_, pixels));
        PaddleBestSteps result;
        result.rows = rows;
        result.steps = restore ? int(amd::padding::readout_width(unsigned(width)) / 8) : width / 8;
        result.classes = network_.output_channels();
        result.best.reserve(std::size_t(rows) * result.steps);
        for (int i = 0; i < rows * result.steps; ++i)
        {
            if (scores[i].id >= unsigned(result.classes) || !(scores[i].probability >= 0 && scores[i].probability <= 1.01f))
                throw std::runtime_error("Invalid PaddleOCR probability.");
            result.best.push_back({int(scores[i].id), std::min(scores[i].probability, 1.f)});
        }
        return result;
    }

  private:
    std::shared_ptr<Engine> engine_;
    amd::Network network_;
};
} // namespace

bool AmdBackendBuilt()
{
    return true;
}

PaddleSessions OpenAmdSessions(const QString &root, const PaddleAssets &assets)
{
    // Refuse unsupported or missing models before the driver is loaded.
    auto detector = LoadWeights(root, assets.detectorSha256, true);
    auto recognizer = LoadWeights(root, assets.recognizerSha256, false);
    auto engine = std::make_shared<Engine>(amd::RadeonLuid(PreferredComputeBackend() == ComputeBackend::Amd));
    PaddleSessions sessions;
    const auto &info = engine->runtime.info();
    sessions.detail = QStringLiteral("%1 (%2), HIP %3.").arg(QString::fromStdString(info.name),
        QString::fromStdString(info.architecture)).arg(info.runtime_version);
    sessions.detector = std::make_unique<Detector>(engine, std::move(detector));
    sessions.recognizer = std::make_unique<LineReader>(engine, std::move(recognizer));
    return sessions;
}
#else
bool AmdBackendBuilt()
{
    return false;
}
PaddleSessions OpenAmdSessions(const QString &, const PaddleAssets &)
{
    throw std::runtime_error("This build has no AMD adapter.");
}
#endif
} // namespace okuflow::uct
