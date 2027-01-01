#pragma once

#include <cstddef>
#include <span>
#include <string_view>

namespace okuflow::amd {

// Defined by the generated translation unit. Only exact, compiled targets
// are eligible. The returned views live for the lifetime of the worker.
[[nodiscard]] std::span<const std::string_view> compiled_targets() noexcept;
[[nodiscard]] std::span<const std::byte> code_object(std::string_view architecture) noexcept;

} // namespace okuflow::amd
