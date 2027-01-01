// HIP runtime test, imported from OkuRead (docs/uct_amd.md). Without a usable
// Radeon it returns 77, which CTest reports as skipped.
#include "amd_test_object.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <iostream>
#include <limits>
#include <new>
#include <string_view>
#include <utility>
#include <vector>

namespace {
using namespace okuflow::amd;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

template<class Exception, class Action>
void rejects(Action action) {
    try {
        action();
    } catch (const Exception&) {
        return;
    }
    throw std::runtime_error("Invalid AMD HIP request accepted.");
}

void verify_allocation_errors() {
    // Exercise the same translation used for device and pinned allocations
    // without asking the driver to exhaust host memory or VRAM.
    rejects<std::bad_alloc>([] { (void)detail::allocation_status(2); });
    for (int status : {0, 1, 3, 700})
        require(detail::allocation_status(status) == status, "Non-OOM HIP status changed.");
}

void verify_object(std::string_view arch, std::span<const std::byte> code) {
    require(!arch.empty() && arch == code_architecture(code), "Unexpected code object architecture.");
    require(code_architecture(code.first(code.size() - 1)).empty(), "Truncated object accepted.");
    std::vector<std::byte> invalid(code.begin(), code.end());
    invalid[48] = std::byte{0};
    require(code_architecture(invalid).empty(), "Invalid architecture accepted.");
    std::cout << "PASS object=" << arch << '\n';
}

int validate(Runtime& rt, std::span<const std::byte> object) {
    std::vector<std::byte> code(object.begin(), object.end());
    const auto& info = rt.info();
    std::cout << "AMD HIP device=" << info.ordinal << " name=" << info.name << " pci=" << info.pci_bus_id
              << " architecture=" << info.architecture << " target_id=" << info.target_id << " luid=" << info.luid
              << " compute_units=" << info.compute_units << " warp_size=" << info.warp_size
              << " max_threads_per_block=" << info.max_threads_per_block
              << " shared_bytes_per_block=" << info.shared_bytes_per_block
              << " runtime=" << info.runtime_version << " hip_driver=" << info.driver_version
              << " total_bytes=" << info.total_bytes << " free_bytes=" << rt.free_bytes() << std::endl;
    require(!rt.lost(), "A new HIP runtime reports a lost stream.");
    const auto targets = supported_architectures();
    require(std::find(targets.begin(), targets.end(), info.architecture) != targets.end(),
            "Unrecognized AMD HIP device architecture.");
    rejects<NoDeviceError>([] { Runtime unavailable(std::numeric_limits<int>::max()); });
    const std::array<std::string_view, 1> compiled{info.architecture};
    if (info.luid) {
        Runtime matched(compiled, info.luid);
        require(matched.info().luid == info.luid, "GPU LUID selection failed.");
        rejects<NoDeviceError>([&] { Runtime wrong(info.ordinal, compiled, ~info.luid); });
    }
    rejects<std::invalid_argument>([&] { (void)rt.kernel("verify_vector"); });
    rejects<std::invalid_argument>([&] { (void)rt.allocate(0); });
    rejects<std::invalid_argument>([&] { rt.upload(nullptr, nullptr, 1); });
    rejects<std::invalid_argument>([&] { rt.load_module(std::span(code).first(code.size() - 1)); });
    code[48] ^= std::byte{1};
    rejects<std::invalid_argument>([&] { rt.load_module(code); });
    code[48] ^= std::byte{1};
    rt.load_module(code);
    rejects<std::logic_error>([&] { rt.load_module(code); });
    const auto kernel = rt.kernel("verify_vector");
    rejects<std::invalid_argument>([&] { rt.launch(kernel, {0}, {256}, nullptr); });
    rejects<std::invalid_argument>([&] { rt.launch(kernel, {1}, {256, 256}, nullptr); });

    // Last block has three values. The remaining lanes must preserve a
    // different guard pattern on each buffer, including across repeated runs.
    unsigned count = 256 * 1024 + 3;
    const unsigned blocks = (count + 255) / 256;
    const unsigned extent = blocks * 256;
    const auto bytes = extent * sizeof(unsigned);
    constexpr unsigned guard = 0x4bf02d61;
    auto host = rt.allocate_host(bytes);
    auto buffer = rt.allocate(bytes);
    auto a = std::move(buffer);
    auto b = rt.allocate(bytes);
    require(!buffer.data() && !buffer.size() && a.data() && a.size() == bytes, "HIP buffer move failed.");
    auto* values = static_cast<unsigned*>(host.data());
    std::fill_n(values, extent, guard);
    for (unsigned i = 0; i < count; ++i) values[i] = 17u + 1579u * i;
    rt.upload(a.data(), values, bytes);
    rt.zero(b.data(), bytes);
    rt.copy(b.data(), a.data(), count * sizeof(unsigned));
    void* input = b.data();
    void* output = a.data();
    constexpr unsigned passes = 65;
    rt.synchronize();
    const auto start = std::chrono::steady_clock::now();
    for (unsigned pass = 0; pass < passes; ++pass) {
        void* args[]{&input, &output, &count, &pass};
        rt.launch(kernel, {blocks}, {256}, args);
        std::swap(input, output);
    }
    rt.synchronize();
    const auto wall = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start);
    rt.download(values, input, bytes);
    rt.synchronize();
    for (unsigned i = 0; i < count; ++i) {
        unsigned expected = 17u + 1579u * i;
        for (unsigned pass = 0; pass < passes; ++pass) expected = (expected ^ (pass + i)) * 31u + 7u;
        if (values[i] != expected) throw std::runtime_error("Wrong HIP result at index " + std::to_string(i));
    }
    for (unsigned i = count; i < extent; ++i) require(values[i] == guard, "HIP guard changed.");
    rt.download(values, output, bytes);
    rt.synchronize();
    for (unsigned i = count; i < extent; ++i) require(values[i] == 0, "HIP zero-fill guard changed.");
    std::cout << "PASS HIP launches=" << passes << " checked_values=" << count
              << " checked_guards=" << 2 * (extent - count) << " wall_ms=" << wall.count() << '\n';
    return 0;
}
} // namespace

int main(int argc, char** argv) {
    try {
        verify_allocation_errors();
        if (argc == 2 && std::string_view(argv[1]) == "--verify-allocation-errors") {
            std::cout << "PASS HIP synthetic allocation errors\n";
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--verify-no-device") {
            rejects<NoDeviceError>([] { Runtime empty(-1, {}); });
            rejects<NoDeviceError>([] {
                constexpr std::array<std::string_view, 1> unsupported{"gfx-invalid"};
                Runtime mismatch(unsupported, 0);
            });
            rejects<std::invalid_argument>([] { Runtime invalid(-2); });
            std::cout << "PASS unsupported target and invalid ordinal rejected before driver load.\n";
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--verify-objects") {
            require(!compiled_targets().empty() && code_object("gfx-invalid").empty(), "Invalid AMD target list.");
            for (auto target : compiled_targets()) verify_object(target, code_object(target));
            return 0;
        }
        if (argc != 1) throw std::invalid_argument("Unknown argument.");
        return test::run(validate);
    } catch (const std::exception& error) {
        std::cerr << "FAIL " << error.what() << '\n';
        return 1;
    }
}
