#pragma once

namespace okuflow::amd::padding {

// Like the TensorRT compact Medium plan, keep the real right border and
// restore omitted neutral columns before any operation that mixes them
// with the label. Small and Medium use this layout. The largest
// horizontal support is Medium's [-55,+59] at the last gate, [-59,+67]
// at the average pool. Leave an interior column beyond that support.
inline constexpr unsigned full = 1024;
inline constexpr unsigned gate_edge = 16;
inline constexpr unsigned pool_edge = 9;
inline constexpr unsigned margin = 144;
inline constexpr unsigned alignment = 32;
inline constexpr unsigned minimum = 192;
static_assert(margin >= (gate_edge + 1)*4 + 55 && (gate_edge + 1)*4 > 59);
static_assert(margin >= (pool_edge + 1)*8 + 59 && (pool_edge + 1)*8 > 67);

constexpr unsigned input_width(unsigned columns) {
    if (columns >= full - margin) return full;
    const auto rounded = (columns + margin + alignment - 1) / alignment * alignment;
    return rounded < minimum ? minimum : rounded;
}

constexpr bool supported(unsigned width) {
    return width >= minimum && width <= full && !(width % alignment);
}

// The independent class projection needs only the CTC prefix. Keep at
// least one spare timestep for a label that ends partway through a step.
constexpr unsigned readout_width(unsigned width) {
    return width == full ? full : width - 128;
}

// Interior positions read one padding feature repeatedly. The trailing
// edge still sees its original distances from the right border.
constexpr unsigned source(unsigned i, unsigned width, unsigned total, unsigned edge) {
    const unsigned middle = width - edge - 1;
    return i < middle ? i : i >= total - edge ? width - (total - i) : middle;
}

} // namespace okuflow::amd::padding
