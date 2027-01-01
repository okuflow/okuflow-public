#include "uct_portable.hpp"
#include "uct_formula_ort.hpp"
#include "uct_onnx_edit.hpp"

#include <stdexcept>

#if OKUFLOW_UCT_ORT && defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <onnxruntime_c_api.h>

#include <QByteArray>
#include <QCryptographicHash>
#include <QDir>
#include <QFile>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#endif

namespace okuflow::uct
{
#if OKUFLOW_UCT_ORT && defined(_WIN32)
namespace
{
using Microsoft::WRL::ComPtr;

// Both providers use the same pinned NuGet runtime and matching SDK.
constexpr std::uint32_t kApiVersion = 24;
constexpr std::string_view kRuntimeVersion = "1.24.4";
static_assert(ORT_API_VERSION == kApiVersion);

constexpr qint64 kMaxModelBytes = 512ll * 1024 * 1024;
constexpr std::size_t kMaxOutputElements = 64ull * 1024 * 1024;
// One image needs a context shape plus a few crop shapes.
constexpr std::size_t kMaxDetectorGraphs = 4;
// Short lines use a shorter canvas. Each width is one compiled graph.
constexpr std::array kRowWidths{256, 512, 1024};
constexpr int kRowMargin = 32; // neutral columns to the right of the text
constexpr std::size_t kMaxRecognizerGraphs = kRowWidths.size();

struct RuntimeFile
{
    const char *name;
    const char *sha256;
};
constexpr RuntimeFile kDirectMl{"DirectML.dll",
                                "9c9e6d822561c6c41b90e6994b3e8857cf1d66dbfb1e0c4c799c7c89b4e92da1"};
constexpr RuntimeFile kOnnxRuntime{"onnxruntime.dll",
                                   "e7eedec6a6f26dc39dc948276a75ef6d2bee3fff944d874ceed0bbd3b97bff40"};
constexpr RuntimeFile kProvidersShared{"onnxruntime_providers_shared.dll",
                                       "265c8daf29637cb259cac8be9f08f2cd45f3883f0f0e4949cbfddd5b4cbec3b6"};

struct Release
{
    const OrtApi *api{};
    void operator()(OrtStatus *value) const noexcept { api->ReleaseStatus(value); }
    void operator()(OrtSession *value) const noexcept { api->ReleaseSession(value); }
    void operator()(OrtSessionOptions *value) const noexcept { api->ReleaseSessionOptions(value); }
    void operator()(OrtMemoryInfo *value) const noexcept { api->ReleaseMemoryInfo(value); }
    void operator()(OrtValue *value) const noexcept { api->ReleaseValue(value); }
    void operator()(OrtTypeInfo *value) const noexcept { api->ReleaseTypeInfo(value); }
    void operator()(OrtTensorTypeAndShapeInfo *value) const noexcept
    {
        api->ReleaseTensorTypeAndShapeInfo(value);
    }
};
template <class T> using Handle = std::unique_ptr<T, Release>;
template <class T> Handle<T> Own(const OrtApi &api, T *value)
{
    return Handle<T>(value, Release{&api});
}

void Check(const OrtApi &api, OrtStatus *status, const char *operation)
{
    if (!status)
        return;
    const auto owned = Own(api, status);
    throw std::runtime_error(std::string(operation) + ": " + api.GetErrorMessage(status));
}

// Denies writes, renames and deletes from hashing until the loader has mapped
// the same file.
class VerifiedFile
{
  public:
    VerifiedFile(const QString &directory, const RuntimeFile &pin)
        : path_(QDir::toNativeSeparators(QDir(directory).filePath(QLatin1String(pin.name)))
                    .toStdWString())
    {
        file_ = CreateFileW(path_.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                            FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (file_ == INVALID_HANDLE_VALUE)
            throw std::runtime_error(std::string("Pinned DirectML runtime file is missing: ") +
                                     pin.name);
        try
        {
            QCryptographicHash hash(QCryptographicHash::Sha256);
            std::vector<char> buffer(1024 * 1024);
            DWORD read{};
            do
            {
                if (!ReadFile(file_, buffer.data(), DWORD(buffer.size()), &read, nullptr))
                    throw std::runtime_error(
                        std::string("Cannot read DirectML runtime file: ") + pin.name);
                hash.addData(QByteArrayView(buffer.data(), qsizetype(read)));
            } while (read);
            if (hash.result().toHex() != pin.sha256)
                throw std::runtime_error(std::string("Pinned DirectML runtime file has changed: ") +
                                         pin.name);
        }
        catch (...)
        {
            CloseHandle(file_);
            throw;
        }
    }
    ~VerifiedFile() { CloseHandle(file_); }
    VerifiedFile(const VerifiedFile &) = delete;
    VerifiedFile &operator=(const VerifiedFile &) = delete;

    // The module is deliberately never freed. DirectML, the GPU driver and
    // ONNX Runtime may own threads that outlive the last session.
    HMODULE Load() const
    {
        const HMODULE module =
            LoadLibraryExW(path_.c_str(), nullptr,
                           LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
        if (!module)
            throw std::runtime_error("DirectML runtime library cannot be loaded (error " +
                                     std::to_string(GetLastError()) + ").");
        return module;
    }

  private:
    std::wstring path_;
    HANDLE file_{INVALID_HANDLE_VALUE};
};

using AppendDirectMl = OrtStatus *(ORT_API_CALL *)(OrtSessionOptions *, int);

struct Runtime
{
    const OrtApi *api{};
    AppendDirectMl append{};
    OrtEnv *environment{};
};

// Loaded once per process and never torn down, so neither static destruction
// nor a retired worker can race the vendor libraries.
const Runtime &LoadRuntime(const QString &path, bool gpu)
{
    const QString directory = QDir(path).absolutePath();
    struct State
    {
        std::mutex mutex;
        QString directory;
        Runtime runtime;
        bool graphicsLoaded{};
    };
    static State &state = *new State;

    const std::lock_guard lock(state.mutex);
    const bool same = state.runtime.environment &&
                      state.directory.compare(directory, Qt::CaseInsensitive) == 0;
    if (state.runtime.environment && !same)
        throw std::runtime_error("Cannot mix ONNX Runtime installations.");
    if (gpu && (!same || !state.graphicsLoaded)) {
        const VerifiedFile directMl(directory, kDirectMl);
        const VerifiedFile providersShared(directory, kProvidersShared);
        const HMODULE sharedModule = providersShared.Load();
        if (GetModuleHandleW(L"onnxruntime_providers_shared.dll") != sharedModule)
            throw std::runtime_error("Another ONNX provider library is already loaded.");
        const HMODULE directMlModule = directMl.Load();
        if (GetModuleHandleW(L"DirectML.dll") != directMlModule)
            throw std::runtime_error("Another DirectML.dll is already loaded in this process.");
        state.graphicsLoaded = true;
    }
    if (same) return state.runtime;
    const VerifiedFile onnxRuntime(directory, kOnnxRuntime);
    const HMODULE module = onnxRuntime.Load();
    if (GetModuleHandleW(L"onnxruntime.dll") != module)
        throw std::runtime_error("Another onnxruntime.dll is already loaded.");
    using GetApiBase = const OrtApiBase *(ORT_API_CALL *)();
    const auto getBase = reinterpret_cast<GetApiBase>(GetProcAddress(module, "OrtGetApiBase"));
    Runtime runtime;
    runtime.append = reinterpret_cast<AppendDirectMl>(
        GetProcAddress(module, "OrtSessionOptionsAppendExecutionProvider_DML"));
    const OrtApiBase *base = getBase ? getBase() : nullptr;
    if (!base || !runtime.append || kRuntimeVersion != base->GetVersionString())
        throw std::runtime_error("The loaded ONNX Runtime is not the pinned DirectML build.");
    runtime.api = base->GetApi(kApiVersion);
    if (!runtime.api)
        throw std::runtime_error("ONNX Runtime DirectML API version mismatch.");
    const OrtApi &api = *runtime.api;
    Check(api, api.CreateEnv(ORT_LOGGING_LEVEL_ERROR, "OkuFlow UCT DirectML", &runtime.environment),
          "ONNX Runtime DirectML environment");
    if (OrtStatus *status = api.DisableTelemetryEvents(runtime.environment))
    {
        const auto owned = Own(api, status);
        const std::string message = api.GetErrorMessage(status);
        api.ReleaseEnv(runtime.environment);
        throw std::runtime_error("ONNX Runtime telemetry cannot be disabled: " + message);
    }
    state.directory = directory;
    state.runtime = runtime;
    return state.runtime;
}

struct Adapter
{
    LUID luid{};
    UINT vendor{};
    std::string name;
    ComPtr<IDXGIAdapter3> memory; // null when video memory cannot be queried
};

bool SameLuid(const LUID &a, const LUID &b)
{
    return a.LowPart == b.LowPart && a.HighPart == b.HighPart;
}

ComPtr<IDXGIFactory1> CreateFactory()
{
    ComPtr<IDXGIFactory1> factory;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory))))
        throw std::runtime_error("DXGI is unavailable for DirectML.");
    return factory;
}

// Hardware adapters, fastest first where DXGI 1.6 can rank them.
std::vector<Adapter> HardwareAdapters()
{
    const auto factory = CreateFactory();
    ComPtr<IDXGIFactory6> ranked;
    (void)factory.As(&ranked);
    std::vector<Adapter> result;
    for (UINT i = 0;; ++i)
    {
        ComPtr<IDXGIAdapter1> adapter;
        const HRESULT found =
            ranked ? ranked->EnumAdapterByGpuPreference(i, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
                                                        IID_PPV_ARGS(&adapter))
                   : factory->EnumAdapters1(i, &adapter);
        if (FAILED(found))
            break;
        DXGI_ADAPTER_DESC1 desc{};
        if (FAILED(adapter->GetDesc1(&desc)) || (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) ||
            (desc.VendorId == 0x1414 && desc.DeviceId == 0x8c)) // Microsoft Basic Render Driver
            continue;
        if (std::any_of(result.begin(), result.end(), [&](const auto& known) {
                return SameLuid(desc.AdapterLuid, known.luid);
            })) continue;
        Adapter entry{desc.AdapterLuid, desc.VendorId, QString::fromWCharArray(desc.Description).toStdString(), {}};
        (void)adapter.As(&entry.memory);
        result.push_back(std::move(entry));
    }
    return result;
}

// The provider takes an EnumAdapters1 index, which differs from the ranked
// order and can shift when a GPU is added or removed. Resolve it on each use.
int AdapterIndex(const LUID &luid)
{
    const auto factory = CreateFactory();
    ComPtr<IDXGIAdapter1> adapter;
    for (UINT i = 0; SUCCEEDED(factory->EnumAdapters1(i, adapter.ReleaseAndGetAddressOf())); ++i)
    {
        DXGI_ADAPTER_DESC1 desc{};
        if (SUCCEEDED(adapter->GetDesc1(&desc)) && SameLuid(desc.AdapterLuid, luid))
            return int(i);
    }
    throw std::runtime_error("The selected DirectML adapter is no longer present.");
}

struct Shape
{
    std::int64_t height{}, width{};
    bool operator==(const Shape &) const = default;
};

struct Graph
{
    Shape shape;
    Handle<OrtSession> session;
    std::string input;
    std::vector<std::string> outputs;
};

// The precision and output of the graph, best first. An adapter that cannot
// compile one of them gets the next. FP32 with all scores is the pinned file.
std::vector<GraphEdit> GraphEdits(bool detector)
{
    std::vector<GraphEdit> result{{true, !detector}, {false, !detector}, {}};
    if (qEnvironmentVariable("OKUFLOW_UCT_DIRECTML_PRECISION") == "fp32")
        result.erase(result.begin());
    if (detector) result.pop_back(); // the same as plain FP32
    return result;
}

class DirectMlSession final : public PaddleInferenceSession
{
    using Outputs = std::vector<Handle<OrtValue>>;

    static float Probability(float value)
    {
        if (!(value >= -0.01f && value <= 1.01f))
            throw std::runtime_error("Invalid PaddleOCR probability.");
        return value;
    }

    auto Guarded(const Shape &size, std::span<const float> data, std::span<const std::int64_t> shape, auto read)
    {
        const Graph &graph = GraphFor(size);
        try
        {
            return read(RunGraph(graph, data, shape));
        }
        catch (...)
        {
            // A failed run may leave recorded commands behind, and a removed
            // device invalidates every graph on it.
            graphs_.clear();
            throw;
        }
    }

  public:
    DirectMlSession(const QString &root, const QByteArray &model, bool detector)
        : detector_(detector), runtime_(LoadRuntime(QDir(root).absoluteFilePath("directml"), true)), api_(*runtime_.api)
    {
        // Shapes compile later, so keep the bytes that were just verified
        // rather than reopening a path that model setup may replace.
        if (model.isEmpty() || model.size() > kMaxModelBytes)
            throw std::runtime_error("Invalid PaddleOCR model size.");

        // Compiling a common shape is the adapter's compatibility check, and
        // the graph stays cached. The detector shape is a 16:9 screen's context.
        const Shape first = detector ? Shape{544, 960} : Shape{48, 1024};
        std::string failures;
        for (auto &adapter : HardwareAdapters())
        {
            adapter_ = std::move(adapter);
            for (const auto edit : GraphEdits(detector))
            {
                try
                {
                    edit_ = edit;
                    model_ = model;
                    if (edit.halfPrecision || edit.bestClass)
                    {
                        auto changed = EditPaddleGraph(model, edit);
                        if (edit.bestClass && changed.classes <= 0)
                            throw std::runtime_error("The PaddleOCR class count is not fixed.");
                        model_ = std::move(changed.model);
                        classes_ = changed.classes;
                    }
                    // One run too, because a driver may only refuse the work there.
                    graphs_.push_front(Compile(first));
                    const std::vector<float> blank(std::size_t(3 * first.height * first.width));
                    (void)RunGraph(graphs_.front(), blank, std::array<std::int64_t, 4>{1, 3, first.height, first.width});
                    return;
                }
                catch (const std::runtime_error &error)
                {
                    graphs_.clear();
                    failures += " " + adapter_.name + (edit.halfPrecision ? " (FP16): " : " (FP32): ") + error.what();
                }
            }
        }
        throw std::runtime_error(failures.empty()
                                     ? "No hardware adapter is available for DirectML."
                                     : "No adapter can run PaddleOCR with DirectML." + failures);
    }

    // Returns only after the output has been copied to host memory. The caller
    // checks cancellation between calls, so no GPU work outlives its input.
    PaddleTensor Run(std::span<const float> data, std::span<const std::int64_t> shape) override
    {
        const auto side = [](std::int64_t value, std::int64_t maximum) {
            return value >= 32 && value <= maximum && value % 32 == 0;
        };
        if (shape.size() != 4 || shape[0] != 1 || shape[1] != 3 ||
            !(detector_ ? side(shape[2], 960) && side(shape[3], 960)
                        : shape[2] == 48 && side(shape[3], 1024)) ||
            data.size() != std::size_t(3 * shape[2] * shape[3]))
            throw std::runtime_error("Unsupported DirectML OCR tensor shape.");
        if (edit_.bestClass)
            throw std::logic_error("This recognizer returns the best classes only.");
        return Guarded({shape[2], shape[3]}, data, shape, [&](const Outputs &outputs) {
            PaddleTensor result;
            result.shape = Dimensions(outputs[0].get(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
            const auto values = Values<float>(outputs[0].get(), result.shape);
            result.data.reserve(values.size());
            for (const float value : values) result.data.push_back(Probability(value));
            return result;
        });
    }

    // DirectML gains nothing from a larger batch on the measured cards, and
    // one row at a time keeps cancellation quick.
    int RowCapacity() const override { return edit_.bestClass ? 1 : 0; }

    int RowWidth(int validWidth) const override
    {
        for (const int width : kRowWidths)
            if (validWidth + kRowMargin <= width)
                return width;
        return kRowWidths.back();
    }

    PaddleBestSteps ReadRows(std::span<const float> pixels, int rows, int width) override
    {
        if (!edit_.bestClass || rows != 1 || std::find(kRowWidths.begin(), kRowWidths.end(), width) == kRowWidths.end() || pixels.size() != std::size_t(3 * 48 * width))
            throw std::runtime_error("Unsupported DirectML OCR row shape.");
        const std::array<std::int64_t, 4> shape{1, 3, 48, width};
        return Guarded({48, width}, pixels, shape, [&](const Outputs &outputs) {
            const auto size = Dimensions(outputs[0].get(), ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64);
            if (size.size() != 2 || size[0] != rows || size[1] != width / 8 ||
                size != Dimensions(outputs[1].get(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT))
                throw std::runtime_error("Unexpected PaddleOCR output dimensions.");
            const auto ids = Values<std::int64_t>(outputs[0].get(), size);
            const auto scores = Values<float>(outputs[1].get(), size);
            PaddleBestSteps result{rows, int(size[1]), classes_, {}};
            result.best.reserve(ids.size());
            for (std::size_t i = 0; i < ids.size(); ++i)
            {
                if (ids[i] < 0 || ids[i] >= classes_)
                    throw std::runtime_error("Invalid PaddleOCR class.");
                result.best.push_back({int(ids[i]), std::clamp(Probability(scores[i]), 0.f, 1.f)});
            }
            return result;
        });
    }

  private:
    Graph Compile(const Shape &shape)
    {
        OrtSessionOptions *rawOptions{};
        Check(api_, api_.CreateSessionOptions(&rawOptions), "DirectML session options");
        const auto options = Own(api_, rawOptions);
        const auto set = [&](OrtStatus *status) { Check(api_, status, "DirectML session options"); };
        // DirectML requires sequential execution without memory patterns.
        set(api_.DisableMemPattern(rawOptions));
        set(api_.SetSessionExecutionMode(rawOptions, ORT_SEQUENTIAL));
        set(api_.SetSessionGraphOptimizationLevel(rawOptions, ORT_ENABLE_ALL));
        set(api_.SetIntraOpNumThreads(rawOptions, 1));
        set(api_.SetInterOpNumThreads(rawOptions, 1));
        // Fail instead of quietly running any node on the CPU.
        set(api_.AddSessionConfigEntry(rawOptions, "session.disable_cpu_ep_fallback", "1"));
        // Every pinned tier uses these symbolic names. Fixed dimensions let
        // the Shape and Slice nodes fold away before partitioning.
        set(api_.AddFreeDimensionOverrideByName(rawOptions, "DynamicDimension.0", 1));
        if (detector_)
        {
            set(api_.AddFreeDimensionOverrideByName(rawOptions, "DynamicDimension.1", shape.height));
            set(api_.AddFreeDimensionOverrideByName(rawOptions, "DynamicDimension.2", shape.width));
        }
        else
        {
            set(api_.AddFreeDimensionOverrideByName(rawOptions, "DynamicDimension.1", shape.width));
        }
        Check(api_, runtime_.append(rawOptions, AdapterIndex(adapter_.luid)), "DirectML provider");

        OrtSession *rawSession{};
        Check(api_,
              api_.CreateSessionFromArray(runtime_.environment, model_.constData(),
                                          std::size_t(model_.size()), rawOptions, &rawSession),
              "DirectML model compilation");
        Graph graph{shape, Own(api_, rawSession), {}, {}};
        const std::size_t expectedOutputs = edit_.bestClass ? 2 : 1;

        std::size_t inputs{}, outputs{};
        Check(api_, api_.SessionGetInputCount(rawSession, &inputs), "PaddleOCR graph inputs");
        Check(api_, api_.SessionGetOutputCount(rawSession, &outputs), "PaddleOCR graph outputs");
        if (inputs != 1 || outputs != expectedOutputs)
            throw std::runtime_error("Unexpected PaddleOCR graph I/O.");
        OrtTypeInfo *rawInput{};
        Check(api_, api_.SessionGetInputTypeInfo(rawSession, 0, &rawInput), "PaddleOCR graph input");
        const auto inputType = Own(api_, rawInput);
        const std::vector<std::int64_t> expected{1, 3, shape.height, shape.width};
        if (FloatShape(rawInput) != expected)
            throw std::runtime_error("PaddleOCR input does not accept the requested fixed shape.");

        OrtAllocator *allocator{}; // process-wide default, not owned
        Check(api_, api_.GetAllocatorWithDefaultOptions(&allocator), "ONNX Runtime allocator");
        const auto take = [&](char *name) {
            auto release = [&](char *value) {
                if (OrtStatus *status = api_.AllocatorFree(allocator, value))
                    api_.ReleaseStatus(status);
            };
            const std::unique_ptr<char, decltype(release)> owned(name, release);
            return std::string(name);
        };
        char *name{};
        Check(api_, api_.SessionGetInputName(rawSession, 0, allocator, &name),
              "PaddleOCR input name");
        graph.input = take(name);
        for (std::size_t i = 0; i < outputs; ++i)
        {
            name = nullptr;
            Check(api_, api_.SessionGetOutputName(rawSession, i, allocator, &name),
                  "PaddleOCR output name");
            graph.outputs.push_back(take(name));
        }
        if (edit_.bestClass && (graph.outputs[0] != kBestIdOutput || graph.outputs[1] != kBestScoreOutput))
            throw std::runtime_error("Unexpected PaddleOCR graph I/O.");
        return graph;
    }

    std::vector<std::int64_t> Dimensions(const OrtTensorTypeAndShapeInfo *info,
                                         ONNXTensorElementDataType expected) const
    {
        ONNXTensorElementDataType type{};
        std::size_t rank{};
        Check(api_, api_.GetTensorElementType(info, &type), "PaddleOCR tensor type");
        if (type != expected)
            throw std::runtime_error("Unexpected PaddleOCR tensor type.");
        Check(api_, api_.GetDimensionsCount(info, &rank), "PaddleOCR tensor rank");
        std::vector<std::int64_t> result(rank);
        Check(api_, api_.GetDimensions(info, result.data(), rank), "PaddleOCR tensor shape");
        return result;
    }

    std::vector<std::int64_t> FloatShape(const OrtTypeInfo *type) const
    {
        const OrtTensorTypeAndShapeInfo *info{}; // owned by type
        Check(api_, api_.CastTypeInfoToTensorInfo(type, &info), "PaddleOCR tensor type");
        if (!info)
            throw std::runtime_error("PaddleOCR graph I/O must be tensors.");
        return Dimensions(info, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
    }

    std::vector<std::int64_t> Dimensions(const OrtValue *value, ONNXTensorElementDataType type) const
    {
        OrtTensorTypeAndShapeInfo *info{};
        Check(api_, api_.GetTensorTypeAndShape(value, &info), "PaddleOCR output");
        const auto owned = Own(api_, info);
        return Dimensions(info, type);
    }

    // The host copy that ONNX Runtime returned, valid as long as the value.
    template <class T>
    std::span<const T> Values(OrtValue *value, const std::vector<std::int64_t> &shape) const
    {
        std::size_t count = 1;
        for (const auto side : shape)
        {
            if (side <= 0 || std::size_t(side) > kMaxOutputElements / count)
                throw std::runtime_error("Invalid or oversized PaddleOCR output.");
            count *= std::size_t(side);
        }
        void *data{};
        Check(api_, api_.GetTensorMutableData(value, &data), "PaddleOCR output data");
        return {static_cast<const T *>(data), count};
    }

    bool AboveBudget() const
    {
        DXGI_QUERY_VIDEO_MEMORY_INFO info{};
        return adapter_.memory &&
               SUCCEEDED(adapter_.memory->QueryVideoMemoryInfo(
                   0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info)) &&
               info.CurrentUsage > info.Budget / 4 * 3;
    }

    const Graph &GraphFor(const Shape &shape)
    {
        const auto found = std::find_if(graphs_.begin(), graphs_.end(),
                                        [&](const Graph &graph) { return graph.shape == shape; });
        if (found != graphs_.end())
        {
            graphs_.splice(graphs_.begin(), graphs_, found);
            return graphs_.front();
        }
        // Make room first, so the old and new graphs do not both peak.
        const std::size_t limit = detector_ ? kMaxDetectorGraphs : kMaxRecognizerGraphs;
        while (!graphs_.empty() && (graphs_.size() >= limit || AboveBudget()))
            graphs_.pop_back();
        graphs_.push_front(Compile(shape));
        return graphs_.front();
    }

    Outputs RunGraph(const Graph &graph, std::span<const float> data,
                          std::span<const std::int64_t> shape) const
    {
        OrtMemoryInfo *rawMemory{};
        Check(api_, api_.CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &rawMemory),
              "DirectML host memory");
        const auto memory = Own(api_, rawMemory);
        OrtValue *rawInput{};
        Check(api_,
              api_.CreateTensorWithDataAsOrtValue(
                  rawMemory, const_cast<float *>(data.data()), data.size_bytes(), shape.data(),
                  shape.size(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &rawInput),
              "DirectML input tensor");
        const auto input = Own(api_, rawInput);
        const OrtValue *const inputs[]{rawInput};
        const char *const inputNames[]{graph.input.c_str()};
        std::vector<const char *> names;
        for (const auto &name : graph.outputs) names.push_back(name.c_str());
        // Null outputs ask ONNX Runtime for host tensors.
        std::vector<OrtValue *> raw(names.size());
        OrtStatus *const status = api_.Run(graph.session.get(), nullptr, inputNames, inputs, 1,
                                           names.data(), names.size(), raw.data());
        Outputs outputs;
        for (auto *value : raw) outputs.push_back(Own(api_, value));
        Check(api_, status, "DirectML inference");
        return outputs;
    }

    bool detector_{};
    const Runtime &runtime_; // process lifetime
    const OrtApi &api_;
    int classes_{};
    QByteArray model_;
    GraphEdit edit_;
    Adapter adapter_;
    std::list<Graph> graphs_; // most recently used first
};
} // namespace

OrtRuntime LoadOrtRuntime(const QString& directory, bool directMl)
{
    const auto& runtime = LoadRuntime(directory, directMl);
    return {runtime.api, runtime.environment};
}

std::vector<DirectMlAdapter> DirectMlAdapters()
{
    std::vector<DirectMlAdapter> result;
    for (const auto& adapter : HardwareAdapters())
        result.push_back({adapter.name, (std::uint64_t(std::uint32_t(adapter.luid.HighPart)) << 32) |
                                         adapter.luid.LowPart, adapter.vendor});
    return result;
}

void AppendDirectMlProvider(OrtSessionOptions* options, std::uint64_t luid)
{
    const auto& runtime = LoadRuntime(QDir(DefaultPaddleRoot()).absoluteFilePath("directml"), true);
    const LUID id{DWORD(luid), LONG(luid >> 32)};
    Check(*runtime.api, runtime.append(options, AdapterIndex(id)), "DirectML provider");
}
#endif

std::unique_ptr<PaddleInferenceSession> OpenDirectMlSession(const QString &root, const QByteArray &model,
                                                    bool detector)
{
#if OKUFLOW_UCT_ORT && defined(_WIN32)
    return std::make_unique<DirectMlSession>(root, model, detector);
#else
    Q_UNUSED(root);
    Q_UNUSED(model);
    Q_UNUSED(detector);
    throw std::runtime_error("This build has no DirectML adapter.");
#endif
}
} // namespace okuflow::uct
