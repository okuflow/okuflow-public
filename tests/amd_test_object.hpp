#pragma once

// Selects a Radeon for the small test kernel that the build embeds.
#include "amd/hip_runtime.hpp"
#include "amd/objects.hpp"

#include <cstdlib>
#include <iostream>
#include <optional>
#include <string>

namespace okuflow::amd::test {

// 77 is the skip code. OKUFLOW_TEST_REQUIRE_AMD turns a skip into a failure.
inline int unavailable(const std::string& reason) {
    if (std::getenv("OKUFLOW_TEST_REQUIRE_AMD")) throw std::runtime_error("AMD execution required: " + reason);
    std::cout << "SKIP " << reason << '\n';
    return 77;
}

template<class Probe>
int run(Probe probe) {
    const auto targets = compiled_targets();
    if (targets.empty()) throw std::runtime_error("Missing AMD test objects.");
    for (auto target : targets)
        if (target.empty() || code_architecture(code_object(target)) != target)
            throw std::runtime_error("Invalid embedded AMD test object.");
    std::optional<Runtime> rt;
    try {
        rt.emplace(targets, 0);
    } catch (const NoDeviceError& error) {
        return unavailable(error.what());
    }
    // A runtime decline after initial selection is a test failure.
    return probe(*rt, code_object(rt->info().architecture));
}

} // namespace okuflow::amd::test
