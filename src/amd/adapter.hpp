#pragma once

#include "hip_runtime.hpp"
#include "objects.hpp"

#include <dxgi1_6.h>
#include <wrl/client.h>

namespace okuflow::amd {

// Automatic selection follows Windows. An explicit AMD request may use
// a secondary Radeon. Bind the HIP device by LUID, never by enumeration index.
inline std::uint64_t RadeonLuid(bool explicitAmd) {
    using Microsoft::WRL::ComPtr;
    ComPtr<IDXGIFactory1> factory;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory))))
        throw NoDeviceError("DXGI is unavailable for AMD HIP.");
    ComPtr<IDXGIFactory6> ranked;
    (void)factory.As(&ranked);
    for (UINT i = 0;; ++i) {
        ComPtr<IDXGIAdapter1> adapter;
        const HRESULT hr = ranked ? ranked->EnumAdapterByGpuPreference(
            i, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&adapter)) :
            factory->EnumAdapters1(i, &adapter);
        if (FAILED(hr)) break;
        DXGI_ADAPTER_DESC1 desc{};
        if (FAILED(adapter->GetDesc1(&desc)) || (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) ||
            (desc.VendorId == 0x1414 && desc.DeviceId == 0x8c)) continue;
        const auto luid = (std::uint64_t(std::uint32_t(desc.AdapterLuid.HighPart)) << 32) |
                          desc.AdapterLuid.LowPart;
        if (desc.VendorId == 0x1002 && luid) return luid;
        if (!explicitAmd) break;
    }
    throw NoDeviceError("No eligible AMD Radeon adapter.");
}

} // namespace okuflow::amd
