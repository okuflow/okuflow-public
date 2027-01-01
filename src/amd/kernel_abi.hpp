#pragma once

// Shared by the host compiler and the standalone AMDGPU compiler. Only
// fixed-size scalars cross the module boundary, with pointers passed separately.
namespace okuflow::amd {
enum class Activation { none, relu, gelu, silu, hard, sigmoid, hard_swish };
struct Parameters {
    unsigned n, h, w, c, oh, ow, oc;
    unsigned kh, kw, sy, sx;
    Activation activation;
    float factor;
};
static_assert(sizeof(Parameters) == 52);

// Rows and columns of blank pixels, or map cells, that a detector tile left
// out. Each one repeats the column or row this far inside the tensor.
struct Margins {
    unsigned left, top, right, bottom, column, row;
};
static_assert(sizeof(Margins) == 24);

// Each output owns its input column pairs in the verified filter. The
// repack consumes half those bytes plus three FP32 values per output.
// 128 lanes share a 64 x 128 tile with eight four-byte values per load.
constexpr bool byte_projection(Parameters p) {
    return p.kh == 1 && p.kw == 1 && p.sy == 1 && p.sx == 1 && p.h == p.oh && p.w == p.ow &&
           p.c >= 128 && p.c <= 2048 && p.c%32 == 0 && p.oc >= 128 && p.oc <= 2048 && p.oc%128 == 0;
}

// The launch grid and the unrolled depthwise filter must agree on the
// number of output pixels that share an input window.
constexpr unsigned strip_width(unsigned side) { return side == 9 ? 8u : 4u; }

// A partial group or a group that crosses rows needs per-pixel masking.
// All lanes in a full 64-wide group take the same path, including at
// the first and last rows of an image in a batch.
constexpr bool spatial_strip(const Parameters& p, unsigned row, unsigned column) {
    return p.oc == 64 && column == 0 && p.kh == 3 && p.kw == 3 && p.sy == p.sx &&
           ((p.sx == 1 && p.c == 256) || (p.sx == 2 && p.c == 128)) &&
           ((p.h | p.w | p.oh | p.ow) & 1u) == 0 &&
           p.oh*p.sy == p.h && p.ow*p.sx == p.w && row+64 <= p.n*p.oh*p.ow &&
           p.ow >= 64 && row%p.ow <= p.ow-64;
}

struct Window {
    unsigned destination;
    bool reuse, refresh;
};
constexpr Window spatial_window(unsigned stride, unsigned tap_x, unsigned lane_pair) {
    const unsigned shift = stride == 1 ? tap_x : tap_x/2;
    return {(lane_pair + 64 - shift) & 63u, stride == 1 || tap_x != 1,
            tap_x == 0 || lane_pair+1 == shift};
}

// Keep the reach of each LDS strip and both launch grids in one place.
// A block of 128 positions crosses at most two row boundaries at width 64.
// Add a complete halo per row for the largest (7 by 7) spatial filter.
inline constexpr unsigned spatial_rows = 128;
inline constexpr unsigned spatial_pitch = spatial_rows + 3 * 6;
inline constexpr unsigned spatial_bytes = (16 * spatial_pitch + 2 * 16 * 32) * sizeof(float);
constexpr bool horizontal_strip(const Parameters& p) {
    return p.c == 32 && p.oc == 32 && p.h >= 2 && p.w >= 64 && p.w%8 == 0 &&
           p.oh == p.h && p.ow == p.w && p.sy == 1 && p.sx == 1 &&
           p.kh == p.kw && (p.kh == 3 || p.kh == 5 || p.kh == 7);
}

// The Small recognizer has three spatial layers with a multiple of 24
// input channels. Each lane computes four positions and six outputs.
constexpr bool packed_stem_shape(const Parameters& p) {
    return p.kh == p.kw && p.sx == p.sy && p.activation == Activation::relu &&
           ((p.c == 48 && p.oc == 24 && p.kh == 2 && p.sx == 1) ||
            (p.c == 24 && p.oc == 48 && p.kh == 2 && p.sx == 1) ||
            (p.c == 96 && p.oc == 48 && p.kh == 3 && p.sx == 2));
}
constexpr unsigned packed_stem_rows(unsigned outputs) { return outputs == 24 ? 128 : 64; }
constexpr unsigned packed_stem_window(unsigned outputs) {
    return 12 * (packed_stem_rows(outputs) + 4 + outputs);
}
constexpr unsigned packed_stem_bytes(unsigned outputs) {
    return 2 * packed_stem_window(outputs) * sizeof(float);
}

// Medium detector. The three smaller levels share one FP32 workspace.
// Each level starts a new workgroup, including a partial last block.
inline constexpr unsigned pyramid_pitch = 68;
inline constexpr unsigned pyramid_panel = 8 * (pyramid_pitch + 64);
inline constexpr unsigned pyramid_bytes = 2 * pyramid_panel * sizeof(float);
constexpr unsigned pyramid_entries(unsigned pixels) { return pixels/4 + pixels/16 + pixels/64; }
constexpr unsigned pyramid_groups(unsigned rows) { return (rows + 63)/64; }
constexpr unsigned projection_groups(unsigned pixels) {
    return pyramid_groups(pixels/4) + pyramid_groups(pixels/16) + pyramid_groups(pixels/64);
}
constexpr unsigned projection_bytes(unsigned pixels) {
    return pyramid_entries(pixels) * 9 * 64 * sizeof(float);
}


// The two pinned recognizers have eight heads of 15 or 24 channels. For
// full rows one group shares the keys and values across eight queries.
constexpr bool grouped_attention(unsigned steps, unsigned channels) {
    return steps == 128 && (channels == 120 || channels == 192);
}
constexpr unsigned attention_pitch(unsigned head_width) {
    return head_width | 1u;
}
constexpr unsigned attention_bytes(unsigned steps, unsigned channels) {
    return grouped_attention(steps, channels)
        ? (128 * attention_pitch(channels/8) + 8 * 129) * sizeof(float)
        : 256 * sizeof(float);
}

// Wave32 WMMA. A wave computes four 16x16 products. RDNA 3 duplicates
// each input in both half-waves and interleaves the output. RDNA 4
// splits each input along K and the output along M.
template<unsigned elements>
struct MatrixLane {
    static_assert(elements == 8 || elements == 16);
    unsigned thread;
    constexpr unsigned row_base() const { return thread/64*32; }
    constexpr unsigned column() const { return thread/32%2*32 + thread%16; }
    constexpr unsigned input_row(unsigned block) const { return block*16 + thread%16; }
    constexpr unsigned input_offset() const { return (16-elements)*(thread/16%2); }
    constexpr unsigned output_row(unsigned i) const {
        const unsigned half = thread/16%2;
        return elements == 8 ? i/8*16 + half*8 + i%8 : 2*i + half;
    }
};

// RDNA 2 uses double-buffered panels. For long reductions reuse each
// input over 128 columns when the entire grid fits. Tail groups keep
// the original masked kernel. Keep the device entry point a leaf so
// the offline checker can follow every path to its LDS barriers.
#if defined(__AMDGCN__)
[[clang::always_inline]]
#endif
constexpr bool wide_panel(unsigned rows, unsigned channels, unsigned columns) {
    return rows%64 == 0 && columns%128 == 0 && channels >= 128 && channels%16 == 0;
}
constexpr unsigned tall_tiles(unsigned rows, unsigned channels) {
    return channels >= 64 ? rows/128 : 0;
}
constexpr unsigned panel_bytes(unsigned height, unsigned width) {
    return 2 * 8 * (height + 4 + width) * sizeof(float);
}
struct DenseGrid {
    unsigned x, y, bytes;
};
constexpr DenseGrid dense_grid(bool rdna2, unsigned rows, unsigned channels, unsigned columns) {
    if (rdna2 && wide_panel(rows, channels, columns))
        return {columns/128, rows/64, panel_bytes(64, 128)};
    if (rdna2 && columns == 96 && rows%64 == 0)
        return {1, rows/64, panel_bytes(64, 96)};
    const unsigned large = rdna2 ? tall_tiles(rows, channels) : 0;
    // WMMA reads directly from global memory and uses no dynamic LDS.
    return {columns/64, large + (rows-128*large+63)/64, large ? panel_bytes(128, 64) : rdna2 ? 4224u : 0u};
}

// One partial for a 64-class panel, then just the class and two posterior
// probabilities needed by CTC. Only the latter crosses to host memory.
struct ClassPart {
    float peak;
    unsigned id;
    float sum, space;
};
struct ClassScore {
    unsigned id;
    float probability, space;
};
static_assert(sizeof(ClassPart) == 16 && sizeof(ClassScore) == 12);
} // namespace okuflow::amd
