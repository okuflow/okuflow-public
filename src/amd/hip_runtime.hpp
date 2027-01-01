#pragma once

// Small Windows x64 HIP driver interface. No HIP SDK headers or import
// libraries are needed. All submissions use one nonblocking stream.
// Imported from OkuRead, see docs/uct_amd.md for the source and the changes.
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

namespace okuflow::amd {

// This computer cannot use the AMD path. DirectML follows.
struct NoDeviceError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct HipError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct DeviceInfo {
    int ordinal{}, runtime_version{}, driver_version{}, compute_units{}, warp_size{}, max_threads_per_block{};
    std::string name, pci_bus_id, architecture, target_id; // architecture omits optional target features
    std::size_t total_bytes{}, shared_bytes_per_block{};
    std::uint64_t luid{}; // zero if unavailable
};

// ISA names describe a code-generation capability, not official Windows SKU
// support. The runtime still requires a matching installed driver and object.
[[nodiscard]] std::span<const std::string_view> supported_architectures() noexcept;
[[nodiscard]] std::string_view code_architecture(std::span<const std::byte> hsaco) noexcept;

namespace detail {
// Translate allocation failures without requiring a driver or allocating a diagnostic.
[[nodiscard]] int allocation_status(int status);
}

struct Dim3 {
    unsigned x{1}, y{1}, z{1};
};

using Kernel = void*;

class Buffer {
public:
    Buffer() = default;
    Buffer(Buffer&&) noexcept = default;
    Buffer& operator=(Buffer&&) noexcept = default;
    [[nodiscard]] void* data() const noexcept { return ptr_.get(); }
    [[nodiscard]] std::size_t size() const noexcept { return ptr_ ? size_ : 0; }

private:
    friend class Runtime;
    std::shared_ptr<void> ptr_;
    std::size_t size_{};
};

// Use on one worker thread at a time. Call activate() if changing threads or
// after a different runtime has changed the calling thread's current HIP device.
class Runtime {
public:
    explicit Runtime(int ordinal = -1); // -1 selects the first compatible device
    Runtime(int ordinal, std::span<const std::string_view> compiled_targets,
            std::uint64_t required_luid = 0);
    Runtime(std::span<const std::string_view> compiled_targets, std::uint64_t required_luid);
    Runtime(const Runtime&) = delete;
    Runtime& operator=(const Runtime&) = delete;
    ~Runtime();

    [[nodiscard]] const DeviceInfo& info() const noexcept;
    [[nodiscard]] std::size_t free_bytes() const;
    void activate() const;

    // Load one trusted build artifact. The runtime checks the target and
    // envelope only. The caller must establish the identity of the code.
    void load_module(std::span<const std::byte> trusted_hsaco);
    [[nodiscard]] Kernel kernel(const char* name) const;
    void launch(Kernel function, Dim3 grid, Dim3 block, void** args, unsigned shared_bytes = 0) const;

    // Both allocation APIs report HIP out-of-memory as std::bad_alloc.
    [[nodiscard]] Buffer allocate(std::size_t bytes) const;
    [[nodiscard]] Buffer allocate_host(std::size_t bytes) const; // pinned
    // Copies and kernels are stream-ordered. Host memory must come from
    // allocate_host() and stay untouched until completion.
    void upload(void* dst, const void* src, std::size_t bytes) const;
    void download(void* dst, const void* src, std::size_t bytes) const;
    void copy(void* dst, const void* src, std::size_t bytes) const; // device to device
    void zero(void* dst, std::size_t bytes) const;
    // Throws a HIP error if any submitted work failed. When the driver cannot
    // even prove that the stream has stopped, this runtime is lost. It then
    // refuses new work and keeps every allocation, because the GPU may still
    // use the memory. The application continues with another backend.
    void synchronize() const;
    [[nodiscard]] bool lost() const noexcept;

private:
    struct Driver;
    struct State;
    std::shared_ptr<State> state_;
    void check(int status, const char* operation) const;
    Buffer allocate_impl(std::size_t bytes, bool host) const;
    void transfer(void* dst, const void* src, std::size_t bytes, int kind) const;
};

} // namespace okuflow::amd
