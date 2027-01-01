#include "hip_runtime.hpp"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <limits>
#include <new>
#include <string_view>
#include <utility>
#include <vector>

namespace okuflow::amd {
namespace {

// ABI of hipGetDevicePropertiesR0600 on Windows x64, from HIP 6 and 7
// hip_runtime_api.h. Use ONLY that versioned export with this layout.
// hipDeviceGetAttribute no longer exposes the GCN architecture name.
struct Properties {
    char name[256];
    std::byte uuid[16];
    std::uint64_t luid;
    std::byte node_and_padding[8];
    std::size_t total_bytes, shared_bytes;
    int registers, warp_size;
    std::size_t pitch;
    int threads, block[3], grid[3];
    std::byte unused1[40];
    int compute_units;
    std::byte unused2[768];
    char arch[256];
    std::byte unused3[56];
};

struct DriverFile {
    int major;
    const wchar_t* name;
};
constexpr std::array system_drivers{
    DriverFile{7, L"amdhip64_7.dll"},
    DriverFile{6, L"amdhip64_6.dll"},
};
static_assert(sizeof(Properties) == 1472 && offsetof(Properties, luid) == 272 &&
              offsetof(Properties, total_bytes) == 288 && offsetof(Properties, warp_size) == 308 &&
              offsetof(Properties, threads) == 320 && offsetof(Properties, compute_units) == 388 &&
              offsetof(Properties, arch) == 1160);

} // namespace

struct Runtime::Driver {
    HMODULE handle{};

    // The library is deliberately never freed. The driver may own threads
    // that outlive the last stream.
    explicit Driver(DriverFile file) {
        // Use the display driver's runtime even on machines with a developer SDK.
        handle = LoadLibraryExW(file.name, nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!handle) {
            const auto error = GetLastError();
            throw NoDeviceError("AMD HIP driver unavailable in System32 (Windows error " +
                                std::to_string(error) + ").");
        }
    }
    Driver(const Driver&) = delete;
    Driver& operator=(const Driver&) = delete;

    template<class Function> Function require(const char* name) const {
        const auto address = GetProcAddress(handle, name);
        if (!address) throw NoDeviceError(std::string("AMD HIP driver lacks ") + name + ".");
        return std::bit_cast<Function>(address);
    }
};

namespace {
template<std::size_t N>
std::string_view text(const char (&value)[N]) {
    const auto end = std::find(value, value + N, '\0');
    if (end == value + N) return {};
    return {value, static_cast<std::size_t>(end - value)};
}

// LLVM ELF EF_AMDGPU_MACH_AMDGCN_* values are not consecutive within a
// family. Never substitute a similar GPU or use an architecture override.
struct Target {
    std::string_view name;
    unsigned char machine;
};
constexpr Target targets[]{
    {"gfx1030", 0x36}, {"gfx1031", 0x37}, {"gfx1032", 0x38}, {"gfx1033", 0x39},
    {"gfx1034", 0x3e}, {"gfx1035", 0x3d}, {"gfx1036", 0x45},
    {"gfx1100", 0x41}, {"gfx1101", 0x46}, {"gfx1102", 0x47}, {"gfx1103", 0x44},
    {"gfx1150", 0x43}, {"gfx1151", 0x4a}, {"gfx1152", 0x55}, {"gfx1153", 0x58},
    {"gfx1200", 0x48}, {"gfx1201", 0x4e},
};

bool includes(std::span<const std::string_view> names, std::string_view name) {
    return std::find(names.begin(), names.end(), name) != names.end();
}
} // namespace

std::span<const std::string_view> supported_architectures() noexcept {
    static constexpr auto names = [] {
        std::array<std::string_view, std::size(targets)> result{};
        for (std::size_t i = 0; i < result.size(); ++i) result[i] = targets[i].name;
        return result;
    }();
    return names;
}

std::string_view code_architecture(std::span<const std::byte> bytes) noexcept {
    // hipModuleLoadData takes a pointer without a length. Check the ELF64
    // AMD HSA v5 header and the final section table emitted by ld.lld.
    constexpr unsigned char prefix[]{0x7f, 'E', 'L', 'F', 2, 1, 1, 64, 3};
    if (bytes.size() < 64 || std::memcmp(bytes.data(), prefix, sizeof prefix) != 0) return {};
    const auto field = [&](std::size_t offset) {
        std::uint16_t value;
        std::memcpy(&value, bytes.data() + offset, sizeof value);
        return value;
    };
    std::uint64_t table;
    std::memcpy(&table, bytes.data() + 40, sizeof table);
    if (field(16) != 3 || field(18) != 224 || field(52) != 64 || field(58) != 64 || !field(60) ||
        table < 64 || table > bytes.size() || bytes.size() - table != 64u * field(60)) return {};
    // These objects are compiled for concrete targets, without feature flags.
    if (bytes[49] != std::byte{} || field(50) != 0) return {};
    for (const auto& target : targets)
        if (bytes[48] == std::byte{target.machine}) return target.name;
    return {};
}

struct Runtime::State : std::enable_shared_from_this<Runtime::State> {
    std::shared_ptr<const Driver> driver;
    // Public HIP C API. Stream, event, module and function handles are opaque.
    const char* (WINAPI* hipGetErrorString)(int) =
        driver->require<decltype(hipGetErrorString)>("hipGetErrorString");
#define OKUFLOW_HIP(name, ...) int (WINAPI* name)(__VA_ARGS__) = driver->require<decltype(name)>(#name)
    OKUFLOW_HIP(hipInit, unsigned);
    OKUFLOW_HIP(hipRuntimeGetVersion, int*);
    OKUFLOW_HIP(hipDriverGetVersion, int*);
    OKUFLOW_HIP(hipGetDeviceCount, int*);
    OKUFLOW_HIP(hipGetDevicePropertiesR0600, Properties*, int);
    OKUFLOW_HIP(hipDeviceGetPCIBusId, char*, int, int);
    OKUFLOW_HIP(hipGetDevice, int*);
    OKUFLOW_HIP(hipSetDevice, int);
    OKUFLOW_HIP(hipMemGetInfo, std::size_t*, std::size_t*);
    OKUFLOW_HIP(hipStreamCreateWithFlags, void**, unsigned);
    OKUFLOW_HIP(hipStreamSynchronize, void*);
    OKUFLOW_HIP(hipStreamDestroy, void*);
    OKUFLOW_HIP(hipModuleLoadData, void**, const void*);
    OKUFLOW_HIP(hipModuleUnload, void*);
    OKUFLOW_HIP(hipModuleGetFunction, void**, void*, const char*);
    OKUFLOW_HIP(hipModuleLaunchKernel, void*, unsigned, unsigned, unsigned, unsigned, unsigned,
                unsigned, unsigned, void*, void**, void**);
    OKUFLOW_HIP(hipMalloc, void**, std::size_t);
    OKUFLOW_HIP(hipFree, void*);
    OKUFLOW_HIP(hipHostMalloc, void**, std::size_t, unsigned);
    OKUFLOW_HIP(hipHostFree, void*);
    OKUFLOW_HIP(hipMemcpyAsync, void*, const void*, std::size_t, int, void*);
    OKUFLOW_HIP(hipMemsetAsync, void*, int, std::size_t, void*);
#undef OKUFLOW_HIP

    DeviceInfo info;
    Properties props{};
    void* stream{};
    void* module{};
    std::vector<std::byte> code;

    bool lost{};

    explicit State(std::shared_ptr<const Driver> loaded) : driver(std::move(loaded)) {}
    // Without proof that the stream has stopped, nothing it may use can be
    // released. Keep this state, its code and every buffer for good.
    void quarantine() noexcept {
        if (std::exchange(lost, true)) return;
        if (auto self = weak_from_this().lock())
            (void)new (std::nothrow) std::shared_ptr<State>(std::move(self));
    }
    // A wait may report an earlier asynchronous error. Only a second,
    // successful wait proves that the stream has stopped.
    int drain() noexcept {
        const int status = hipStreamSynchronize(stream);
        if (status && hipStreamSynchronize(stream)) quarantine();
        return status;
    }
    // The last reference can disappear on another thread. Preserve that
    // thread's current device across cleanup.
    template<class Action> void cleanup(Action action) noexcept {
        if (lost) return;
        int previous{-1};
        if (hipGetDevice(&previous)) previous = -1;
        if (previous != info.ordinal && hipSetDevice(info.ordinal)) return quarantine();
        action();
        if (previous >= 0 && previous != info.ordinal) hipSetDevice(previous);
    }
    ~State() {
        if (!stream) return;
        cleanup([&] {
            drain();
            if (lost) return;
            if (module) hipModuleUnload(module);
            hipStreamDestroy(stream);
        });
    }

    void select(int ordinal, std::span<const std::string_view> compiled, std::uint64_t required_luid) {
        int count{};
        startup(hipInit(0), "hipInit");
        startup(hipRuntimeGetVersion(&info.runtime_version), "hipRuntimeGetVersion");
        startup(hipDriverGetVersion(&info.driver_version), "hipDriverGetVersion");
        startup(hipGetDeviceCount(&count), "hipGetDeviceCount");
        if (count <= 0 || ordinal >= count) throw NoDeviceError("Requested AMD HIP device unavailable.");
        std::string detected;
        for (int i = 0; i < count; ++i) {
            if (ordinal != -1 && ordinal != i) continue;
            Properties p{};
            const auto status = hipGetDevicePropertiesR0600(&p, i);
            if (status) {
                if (ordinal == i || count == 1) startup(status, "hipGetDevicePropertiesR0600");
                continue;
            }
            const auto id = text(p.arch);
            const auto arch = id.substr(0, id.find(':'));
            detected += " " + std::string(text(p.name)) + " (" + std::string(id) + ")";
            if (!includes(supported_architectures(), arch) || !includes(compiled, arch) ||
                (required_luid && required_luid != p.luid) || text(p.name).empty() ||
                p.compute_units <= 0 || p.total_bytes == 0 || p.shared_bytes == 0 ||
                (p.warp_size != 32 && p.warp_size != 64) || p.threads < 256 || p.block[0] < 256)
                continue;
            char pci[64]{};
            startup(hipDeviceGetPCIBusId(pci, sizeof pci, i), "hipDeviceGetPCIBusId");
            info.ordinal = i;
            info.name = text(p.name);
            info.architecture = arch;
            info.target_id = id;
            info.pci_bus_id = text(pci);
            info.luid = p.luid;
            info.total_bytes = p.total_bytes;
            info.shared_bytes_per_block = p.shared_bytes;
            info.compute_units = p.compute_units;
            info.warp_size = p.warp_size;
            info.max_threads_per_block = p.threads;
            props = p;
            startup(hipSetDevice(i), "hipSetDevice");
            constexpr unsigned non_blocking = 1;
            // A failed creation leaves the output unspecified. Do not attempt
            // to drain or destroy that handle on an ordinary startup decline.
            void* created{};
            startup(hipStreamCreateWithFlags(&created, non_blocking), "hipStreamCreateWithFlags");
            if (!created) throw NoDeviceError("AMD HIP did not return a stream.");
            stream = created;
            return;
        }
        throw NoDeviceError("No AMD HIP device matches the available code and adapter." + detected);
    }

    std::string failure(int status, const char* operation) const {
        const char* message = hipGetErrorString(status);
        return std::string(operation) + " failed (HIP " + std::to_string(status) + ", " +
               (message ? message : "unknown error") + ").";
    }
    void startup(int status, const char* operation) const {
        if (status) throw NoDeviceError(failure(status, operation));
    }
};

Runtime::Runtime(int ordinal) : Runtime(ordinal, supported_architectures()) {}
Runtime::Runtime(std::span<const std::string_view> compiled_targets, std::uint64_t required_luid)
    : Runtime(-1, compiled_targets, required_luid) {}
Runtime::Runtime(int ordinal, std::span<const std::string_view> compiled_targets,
                 std::uint64_t required_luid) {
    if (ordinal < -1) throw std::invalid_argument("Invalid HIP device ordinal.");
    if (GetEnvironmentVariableW(L"HSA_OVERRIDE_GFX_VERSION", nullptr, 0))
        throw NoDeviceError("AMD HIP architecture override is unsupported.");
    if (std::none_of(compiled_targets.begin(), compiled_targets.end(), [](auto name) {
            return includes(supported_architectures(), name);
        })) throw NoDeviceError("No supported AMD HIP code objects available.");
    std::string reasons;
    for (const auto file : system_drivers) {
        try {
            auto candidate = std::make_shared<State>(std::make_shared<Driver>(file));
            candidate->select(ordinal, compiled_targets, required_luid);
            state_ = std::move(candidate);
            return;
        } catch (const NoDeviceError& error) {
            reasons += " HIP " + std::to_string(file.major) + " " + error.what();
        }
    }
    throw NoDeviceError("AMD driver selection failed." + reasons);
}

Runtime::~Runtime() = default;
const DeviceInfo& Runtime::info() const noexcept { return state_->info; }
bool Runtime::lost() const noexcept { return state_->lost; }
void Runtime::check(int status, const char* operation) const {
    if (status) throw HipError(state_->failure(status, operation));
}
void Runtime::activate() const {
    if (lost()) throw HipError("The AMD GPU stopped responding.");
    check(state_->hipSetDevice(info().ordinal), "hipSetDevice");
}
std::size_t Runtime::free_bytes() const {
    std::size_t available{}, total{};
    check(state_->hipMemGetInfo(&available, &total), "hipMemGetInfo");
    return available;
}

void Runtime::load_module(std::span<const std::byte> trusted_hsaco) {
    if (state_->module) throw std::logic_error("AMD HIP module is already loaded.");
    if (code_architecture(trusted_hsaco) != info().architecture)
        throw std::invalid_argument("Expected a " + info().architecture + " HSA v5 code object.");
    state_->code.assign(trusted_hsaco.begin(), trusted_hsaco.end());
    void* module{};
    check(state_->hipModuleLoadData(&module, state_->code.data()), "hipModuleLoadData");
    if (!module) throw HipError("HIP returned no module.");
    state_->module = module;
}

Kernel Runtime::kernel(const char* name) const {
    if (!state_->module || !name || !*name) throw std::invalid_argument("Missing HIP module or kernel name.");
    Kernel function{};
    check(state_->hipModuleGetFunction(&function, state_->module, name), "hipModuleGetFunction");
    if (!function) throw HipError(std::string("HIP returned no kernel for ") + name + ".");
    return function;
}

void Runtime::launch(Kernel function, Dim3 grid, Dim3 block, void** args, unsigned shared_bytes) const {
    const auto& p = state_->props;
    const auto valid = [&](unsigned groups, unsigned threads, unsigned axis) {
        return groups && threads && p.grid[axis] > 0 && p.block[axis] > 0 &&
               groups <= static_cast<unsigned>(p.grid[axis]) && threads <= static_cast<unsigned>(p.block[axis]) &&
               groups <= std::numeric_limits<unsigned>::max() / threads;
    };
    if (!function || !state_->module || !valid(grid.x, block.x, 0) || !valid(grid.y, block.y, 1) ||
        !valid(grid.z, block.z, 2) || shared_bytes > p.shared_bytes ||
        static_cast<std::uint64_t>(block.x) * block.y * block.z > static_cast<unsigned>(p.threads))
        throw std::invalid_argument("Invalid AMD HIP kernel launch.");
    check(state_->hipModuleLaunchKernel(function, grid.x, grid.y, grid.z, block.x, block.y, block.z,
                                        shared_bytes, state_->stream, args, nullptr), "hipModuleLaunchKernel");
}

int detail::allocation_status(int status) {
    constexpr int hip_error_out_of_memory = 2;
    if (status == hip_error_out_of_memory) throw std::bad_alloc{};
    return status;
}

Buffer Runtime::allocate_impl(std::size_t bytes, bool host) const {
    if (!bytes) throw std::invalid_argument("Empty HIP allocation.");
    void* ptr{};
    const int status = host ? state_->hipHostMalloc(&ptr, bytes, 0) : state_->hipMalloc(&ptr, bytes);
    check(detail::allocation_status(status), host ? "hipHostMalloc" : "hipMalloc");
    if (!ptr) throw std::bad_alloc();
    Buffer result;
    result.ptr_.reset(ptr, [state = state_, host](void* memory) noexcept {
        state->cleanup([&] {
            // An exception may release a transfer buffer before the caller's next
            // fence. Drain this stream first, also for page-locked host memory.
            state->drain();
            if (state->lost) return;
            if (host) state->hipHostFree(memory);
            else state->hipFree(memory);
        });
    });
    result.size_ = bytes;
    return result;
}

Buffer Runtime::allocate(std::size_t bytes) const { return allocate_impl(bytes, false); }
Buffer Runtime::allocate_host(std::size_t bytes) const { return allocate_impl(bytes, true); }

void Runtime::transfer(void* dst, const void* src, std::size_t bytes, int kind) const {
    if (!bytes) return;
    if (!dst || !src) throw std::invalid_argument("Missing HIP copy buffer.");
    const int status = state_->hipMemcpyAsync(dst, src, bytes, kind, state_->stream);
    // A failed transfer may be the first report of a prior asynchronous fault.
    if (status) state_->drain();
    check(status, "hipMemcpyAsync");
}

void Runtime::upload(void* dst, const void* src, std::size_t bytes) const { transfer(dst, src, bytes, 1); }
void Runtime::download(void* dst, const void* src, std::size_t bytes) const { transfer(dst, src, bytes, 2); }
void Runtime::copy(void* dst, const void* src, std::size_t bytes) const { transfer(dst, src, bytes, 3); }
void Runtime::zero(void* dst, std::size_t bytes) const {
    if (!bytes) return;
    if (!dst) throw std::invalid_argument("Missing HIP zero-fill buffer.");
    check(state_->hipMemsetAsync(dst, 0, bytes, state_->stream), "hipMemsetAsync");
}

void Runtime::synchronize() const {
    check(state_->drain(), "hipStreamSynchronize");
}

} // namespace okuflow::amd
