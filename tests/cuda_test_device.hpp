#pragma once

#include <cuda_runtime_api.h>
#include <cstdio>

// Only unavailable hardware or a missing/unsupported driver can skip a device
// fixture. Initialization and execution errors must still fail publication.
inline int CheckCudaTestDevice(int* count = nullptr)
{
    int devices = 0;
    const auto status = cudaGetDeviceCount(&devices);
    if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver ||
        (status == cudaSuccess && devices == 0)) {
        std::fprintf(stderr, "CUDA device unavailable (runtime status %d).\n", static_cast<int>(status));
        return 77;
    }
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA device enumeration failed: %s\n", cudaGetErrorString(status));
        return 1;
    }
    if (count) *count = devices;
    return 0;
}
