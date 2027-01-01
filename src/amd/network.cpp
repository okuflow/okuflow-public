#include "network.hpp"
#include "objects.hpp"
#include "padding.hpp"
#include "recipes.hpp"
#include <algorithm>
#include <cstring>
#include <utility>

namespace okuflow::amd {
namespace {

constexpr unsigned div_up(unsigned value, unsigned unit) { return (value + unit - 1) / unit; }

struct Shape {
    unsigned h, w, c;
    bool operator==(const Shape&) const = default;
};

Shape infer(const Step& step, Shape x) {
    const auto channels = static_cast<unsigned>(step.channels);
    switch (step.op) {
    case Op::conv:
    case Op::depthwise:
        return {div_up(x.h, step.stride_y), div_up(x.w, step.stride_x), channels};
    case Op::transpose:
    case Op::up_add: return {2*x.h, 2*x.w, channels};
    case Op::pyramid: return {8*x.h, 8*x.w, channels};
    case Op::mean: return {1, 1, channels};
    case Op::pool: return {x.h/3, x.w/2, channels};
    default: return {x.h, x.w, channels};
    }
}

// Assign the first aligned hole large enough for each live tensor. A layer
// cannot overwrite an input it reads. Branches keep their slots until the
// last consumer finishes, including across the two transformer blocks.
struct Region {
    std::size_t begin, end, last;
};

std::size_t reserve(std::vector<Region>& live, std::size_t index, std::size_t last, std::size_t size) {
    std::erase_if(live, [=](const Region& r) { return r.last < index; });
    size = (size + 255) & ~std::size_t{255};
    std::size_t begin = 0;
    auto it = live.begin();
    for (; it != live.end() && it->begin < begin + size; ++it) begin = it->end;
    live.insert(it, {begin, begin+size, last});
    return begin;
}

struct Dispatch {
    Program& program;

    template<class... Args>
    void operator()(Kernel fn, unsigned groups, unsigned columns, unsigned lds,
                    Parameters p, Args... args) const {
        void* parameters[] = {&args..., &p};
        program.runtime.launch(fn, Dim3{groups, columns}, Dim3{128}, parameters, lds);
        ++program.launches;
    }
};

} // namespace

const Recipe& recipe_for(std::string_view name) {
    for (const auto& recipe : recipes)
        if (recipe.name == name) return recipe;
    throw ModelVerificationError("Unknown AMD OCR model.");
}

const Recipe& recipe_by_source(std::string_view digest, bool detector) {
    for (const auto& recipe : recipes)
        if (recipe.source_sha256 == digest && recipe.detector == detector) return recipe;
    throw ModelVerificationError("No AMD model matches this source pin.");
}

Program::Program(Runtime& device, ProjectionMath math) : runtime(device) {
    constexpr auto required = std::max(heatmap_shared_bytes, attention_bytes(128, 192));
    static_assert(required >= panel_bytes(128, 64) && required >= panel_bytes(64, 96) &&
                  required >= panel_bytes(64, 128) && required >= spatial_bytes &&
                  required >= packed_stem_bytes(24) && required >= packed_stem_bytes(48) &&
                  required >= pyramid_bytes);
    if (device.info().warp_size != 32 || device.info().shared_bytes_per_block < required)
        throw NoDeviceError("AMD OCR requires wave32 and sufficient shared memory.");
    device.load_module(code_object(device.info().architecture));
    fn_ = {device.kernel("stem"), device.kernel("stem_join"), device.kernel("pointwise"), device.kernel("convolve"),
           device.kernel("heatmap"),
           device.kernel("depthwise"), device.kernel("max_concat"), device.kernel("channel_mean"),
           device.kernel("scale"), device.kernel("residual"), device.kernel("up_add"),
           device.kernel("pyramid"), device.kernel("pool"), device.kernel("normalize"),
           device.kernel("attention"), device.kernel("filter_strip"),
           device.kernel("dense_pointwise"), device.kernel("narrow"),
           device.kernel("convolve16"), device.kernel("convolve32"), device.kernel("convolve64"),
           device.kernel("class_scores"), device.kernel("merge_scores")};
    if (math == ProjectionMath::prefer_int8 && device.info().architecture.starts_with("gfx103")) {
        fn_.quant_filter = device.kernel("quant_filter");
        fn_.quant_rows = device.kernel("quant_rows");
        fn_.byte_product = device.kernel("byte_product");
    }
}

VerifiedWeights::VerifiedWeights(const Recipe& recipe, std::span<const std::byte> bytes, std::string_view sha256)
    : recipe_(recipe) {
    if (bytes.size() != recipe.bytes || sha256 != recipe.weights_sha256)
        throw ModelVerificationError("The AMD text model does not match its pinned SHA-256.");
    bytes_.assign(bytes.begin(), bytes.end());
}

Network::Network(Program& program, VerifiedWeights weights)
    : program_(program), recipe_(weights.recipe_) {
    if (weights.bytes_.size() != recipe_.bytes) throw ModelVerificationError("Missing verified AMD weights.");
    weights_ = program.runtime.allocate(recipe_.bytes);
    const auto staging = program.runtime.allocate_host(recipe_.bytes);
    std::memcpy(staging.data(), weights.bytes_.data(), recipe_.bytes);
    program.runtime.upload(weights_.data(), staging.data(), recipe_.bytes);
    program.runtime.synchronize();
}

// Only the private device copy changes. Every linear layer has its own
// output-major affine table immediately after its packed filter, followed
// by the calibrated mean of each input channel. Verify all destinations
// before enqueueing a single destructive conversion.
void Network::pack_projections() {
    const auto steps = recipe_.steps;
    for (std::size_t i=1; i<steps.size(); ++i) {
        if (byte_rows_[i] == no_row) continue;
        const auto& step = steps[i];
        const auto& p = shapes_[i];
        const auto filter_end = step.weights + std::size_t{2}*p.c*p.oc;
        if (!step.weights || step.weights%16 || filter_end != step.affine ||
            filter_end + std::size_t{8}*p.oc + std::size_t{2}*p.c > recipe_.bytes)
            throw std::logic_error("Invalid AMD projection filter offsets.");
        for (const auto& other : steps) {
            if (&other == &step) continue;
            const auto overlaps = [&](std::size_t begin) {
                return begin >= step.weights && begin < filter_end;
            };
            if (overlaps(other.weights) || overlaps(other.affine))
                throw std::logic_error("Shared AMD projection filter.");
        }
    }
    // A failed launch can leave part of the network converted. Never
    // issue a second conversion or consume these weights after failure.
    packing_ = Packing::incomplete;
    auto* base = static_cast<std::byte*>(weights_.data());
    const Dispatch issue{program_};
    for (std::size_t i=1; i<steps.size(); ++i) {
        if (byte_rows_[i] == no_row) continue;
        const auto& p = shapes_[i];
        issue(program_.fn_.quant_filter, p.oc/128, 1, 0, p,
              base+steps[i].weights, base+steps[i].affine, base+steps[i].affine+std::size_t{8}*p.oc);
    }
    program_.runtime.synchronize();
    packing_ = Packing::ready;
}

void Network::prepare(int batch, int height, int width, bool restore_padding) {
    if (packing_ == Packing::incomplete)
        throw std::logic_error("Incomplete AMD projection conversion.");
    const auto side = [](int v) { return v >= 32 && v <= 960 && v % 32 == 0; };
    const bool valid = recipe_.detector
        ? batch >= 1 && batch <= 2 && side(height) && side(width)
        : batch >= 1 && batch <= 16 && height == 48 && width >= 8 && width <= 1024 && width % 8 == 0;
    if (!valid || (restore_padding && (recipe_.detector || !padding::supported(static_cast<unsigned>(width)))))
        throw std::invalid_argument("Unsupported AMD OCR tensor shape.");
    const auto n = static_cast<unsigned>(batch);
    const auto h = static_cast<unsigned>(height);
    const auto w = static_cast<unsigned>(width);
    if (input_bytes_ && shapes_[0].n == n && shapes_[0].h == h && shapes_[0].w == w &&
        restore_padding_ == restore_padding) return;

    input_bytes_ = 0;
    arena_bytes_ = 0;
    restore_padding_ = restore_padding;
    const auto readout = restore_padding ? padding::readout_width(w) : w;
    const auto steps = recipe_.steps;
    if (steps.size() < 3 || steps.back().op != (recipe_.detector ? Op::transpose : Op::classes) ||
        (recipe_.detector && steps[steps.size()-2].op != Op::transpose))
        throw std::logic_error("AMD OCR output head mismatch.");
    const auto& stem = steps.front();
    if (stem.op != Op::conv || stem.x || stem.y || stem.height != 3 || stem.width != 3 ||
        stem.stride_x != 2 || stem.stride_y != 2 || (stem.activation != Activation::relu && stem.activation != Activation::gelu) ||
        (stem.channels != 16 && stem.channels != 24 && stem.channels != 48 && stem.channels != 64))
        throw std::logic_error("AMD input convolution mismatch.");
    std::vector<std::size_t> last(steps.size()+1);
    for (std::size_t i=0; i<steps.size(); ++i) {
        const Step& s = steps[i];
        if (s.op == Op::pyramid && s.channels == 256) {
            // Medium projects the coarse features first. Keep all four
            // source maps alive through the following fine convolution.
            if (!recipe_.detector || i+4 != steps.size())
                throw std::logic_error("Unexpected AMD pyramid position.");
            const auto& conv = steps[i+1];
            if (conv.op != Op::conv || conv.x != static_cast<int>(i+1) || conv.channels != 64 ||
                conv.y || conv.z || conv.t || conv.height != 3 || conv.width != 3 ||
                conv.stride_x != 1 || conv.stride_y != 1 || conv.activation != Activation::relu)
                throw std::logic_error("Unexpected AMD pyramid convolution.");
            for (auto slot : {s.x, s.y, s.z, s.t}) last.at(slot) = i+2;
            continue;
        }
        last.at(s.x) = i+1;
        for (auto extra : {s.y, s.z, s.t})
            if (extra) last.at(extra) = i+1;
    }
    std::vector<Shape> slots{{h,w,4}};
    if (last[0] != 1) throw std::logic_error("AMD input has additional consumers.");
    std::vector<Region> live;
    shapes_.resize(steps.size());
    offsets_.resize(steps.size());
    if (uses_int8()) byte_rows_.assign(steps.size(),no_row);
    for (std::size_t i=0; i<steps.size(); ++i) {
        const Step& s = steps[i];
        const Shape x = slots.at(s.x);
        Shape out = infer(s, x);
        // These are fixed kernel contracts, including the row count in
        // attention's shared memory and the compact classifier's last slot.
        if (s.op == Op::transpose) {
            // The fused head keeps its intermediate on chip. There must
            // be exactly two terminal transposes with a direct connection.
            const bool first = i+2 == steps.size() && x.c%16 == 0 && (out.c == 16 || out.c == 32 || out.c == 64) &&
                               s.activation == Activation::relu;
            const bool second = i+1 == steps.size() && s.x == static_cast<int>(i) && out.c == 1 &&
                                s.activation == Activation::sigmoid;
            if (!recipe_.detector || s.y || s.z || s.t || s.height != 2 || s.width != 2 ||
                s.stride_x != 2 || s.stride_y != 2 || !(first || second))
                throw std::logic_error("AMD detector head shape mismatch.");
        }
        if (s.op == Op::attention && (x.h != 1 || x.w > 128 || x.c != 3*out.c ||
                                     out.c % 8 || out.c/8 > 128))
            throw std::logic_error("AMD attention shape mismatch.");
        if (s.op == Op::classes && (recipe_.detector || i+1 != steps.size() ||
                                    x.h != 1 || x.w > 128 || x.c % 2 || (out.c != 18710 && out.c != 6906)))
            throw std::logic_error("AMD classifier shape mismatch.");
        if (s.op == Op::pool && (x.h != 3 || x.w != w/4 || x.c != out.c))
            throw std::logic_error("AMD recognition pool shape mismatch.");
        if (s.op == Op::depthwise && x.c != out.c)
            throw std::logic_error("AMD depthwise shape mismatch.");
        if (s.op == Op::max_concat && (x.c % 8 || x.c*2 != out.c || x != slots.at(s.y)))
            throw std::logic_error("AMD stem shape mismatch.");
        if (s.op == Op::pyramid && (x.c % 8 || x.c*4 != out.c ||
            slots.at(s.y) != Shape{x.h*2,x.w*2,x.c} || slots.at(s.z) != Shape{x.h*4,x.w*4,x.c} ||
            slots.at(s.t) != Shape{out.h,out.w,x.c}))
            throw std::logic_error("AMD pyramid shape mismatch.");
        if (s.op == Op::scale && (x.c % 8 || out != x || slots.at(s.y) != Shape{1,1,x.c}))
            throw std::logic_error("AMD channel scaling shape mismatch.");
        if (s.op == Op::mean && (x.c % 8 || (restore_padding && x.w != w/4)))
            throw std::logic_error("AMD channel reduction shape mismatch.");
        if (s.op == Op::conv && s.width == 1 && s.height == 1 && (s.stride_x != 1 || s.stride_y != 1))
            throw std::logic_error("AMD pointwise stride mismatch.");
        if (restore_padding && s.op == Op::pool) {
            out.w = padding::full/8;
        }
        if (restore_padding && s.op == Op::classes) {
            if (x.w != padding::full/8) throw std::logic_error("AMD recognition readout shape mismatch.");
            out.w = readout/8;
        }
        if (s.op == Op::stem_join) {
            if (x.c != 32 || out.c != 128 || slots.at(s.y) != Shape{x.h,x.w,64})
                throw std::logic_error("AMD stem join shape mismatch.");
        } else if (s.y && s.op != Op::max_concat && s.op != Op::pyramid) {
            const Shape other = s.op == Op::scale ? Shape{1,1,x.c} : out;
            if (other != slots.at(s.y)) throw std::logic_error("AMD residual shape mismatch.");
        }
        shapes_[i] = {n, x.h, x.w, x.c, out.h, out.w, out.c,
            static_cast<unsigned>(s.height), static_cast<unsigned>(s.width),
            static_cast<unsigned>(s.stride_y), static_cast<unsigned>(s.stride_x),
            s.activation, s.parameter};
        const Shape tensor = slots[i];
        if (i && !(recipe_.detector && i+1 == steps.size())) {
            // Replace the expanded FP16 concatenation with the nine
            // FP32 tables consumed in the second pass.
            const std::size_t bytes = steps[i-1].op == Op::pyramid && tensor.c == 256
                ? projection_bytes(n*tensor.h*tensor.w)
                : std::size_t{2} * n * tensor.h * tensor.w * tensor.c;
            offsets_[i] = reserve(live, i, last[i], bytes);
            arena_bytes_ = std::max(arena_bytes_, live.back().end);
        }
        if (!byte_rows_.empty() && i && s.op == Op::conv && byte_projection(shapes_[i])) {
            // The row includes a scale and an origin. Its bytes stay live
            // across the projection, including the write to slot i+1.
            const auto bytes = std::size_t{n}*x.h*x.w*(x.c+8);
            byte_rows_[i] = reserve(live, i+1, i+1, bytes);
            arena_bytes_ = std::max(arena_bytes_, live.back().end);
        }
        slots.push_back(out);
    }
    const Shape expected = recipe_.detector ? Shape{h,w,1} : Shape{1,readout/8,static_cast<unsigned>(steps.back().channels)};
    if (!recipe_.detector) {
        const auto rows = n*expected.w;
        const auto bytes = rows * div_up(expected.c, 64) * sizeof(ClassPart);
        // The final projection still reads its input during this dispatch.
        parts_offset_ = reserve(live, steps.size(), steps.size(), bytes);
        arena_bytes_ = std::max(arena_bytes_, live.back().end);
    }
    if (slots.back() != expected || arena_bytes_ > 768u*1024*1024)
        throw std::logic_error("AMD OCR tensor bounds exceeded.");
    if (!byte_rows_.empty() && packing_ == Packing::pending) pack_projections();
    input_bytes_ = sizeof(float)*n*h*w*3;
    output_bytes_ = recipe_.detector ? sizeof(float)*n*expected.h*expected.w
                                     : sizeof(ClassScore)*n*expected.w;
}

void Network::run(void* input, void* output) {
    if (!input_bytes_ || !input || !output || input == output)
        throw std::invalid_argument("Invalid AMD OCR tensors.");
    auto& scratch = program_.scratch;
    if (arena_bytes_ > scratch.size()) {
        // The previous call has finished. Release its smaller allocation
        // first so growing from a Tiny to a Medium tile does not need both.
        scratch = {};
        scratch = program_.runtime.allocate(arena_bytes_);
    }
    const auto at = [&](std::size_t slot) -> void* {
        return static_cast<std::byte*>(scratch.data()) + offsets_[slot];
    };
    const auto& fn = program_.fn_;
    const bool rdna2 = program_.runtime.info().architecture.starts_with("gfx103");
    const Dispatch issue{program_};
    for (std::size_t i=0; i<shapes_.size(); ++i) {
        const auto& s = recipe_.steps[i];
        const Parameters p = shapes_[i];
        const bool final = i+1 == shapes_.size();
        void* dst = final ? output : at(i+1);
        void* x = at(s.x);
        void* y = s.y ? at(s.y) : nullptr;
        auto* weights = static_cast<std::byte*>(weights_.data()) + s.weights;
        auto* affine = static_cast<std::byte*>(weights_.data()) + s.affine;
        if (!i) {
            issue(fn.stem, div_up(p.n*p.oh*p.ow,64), 1, 4608, p, input, weights, affine, dst);
            continue;
        }
        const unsigned linear = div_up(p.n*p.oh*p.ow*p.c, 128);
        const unsigned vectors = div_up(linear, 8);
        switch (s.op) {
        case Op::transpose: {
            const auto& last = recipe_.steps[++i];
            auto* base = static_cast<std::byte*>(weights_.data());
            issue(fn.heatmap, div_up(p.n*p.h*p.w,64), p.oc/16, heatmap_shared_bytes, p,
                  x, weights, affine, base+last.weights, base+last.affine, output);
            break;
        }
        case Op::conv:
        case Op::classes: {
            const bool classes = s.op == Op::classes;
            const unsigned rows = p.n*p.oh*p.ow;
            const unsigned columns = p.oc;
            const bool point = p.kh == 1 && p.kw == 1;
            if (!byte_rows_.empty() && byte_rows_[i] != no_row) {
                auto* packed = static_cast<std::byte*>(scratch.data()) + byte_rows_[i];
                issue(fn.quant_rows, div_up(rows,4), 1, 0, p, x, packed, 1u);
                issue(fn.byte_product, columns/128, div_up(rows,64), panel_bytes(64,128),
                      p, packed, weights, y, dst);
                ++program_.int8_projections;
                break;
            }
            if (classes) {
                auto* parts = static_cast<std::byte*>(scratch.data()) + parts_offset_;
                issue(fn.class_scores, div_up(rows, 64), div_up(columns, 64),
                      4096, p, x, weights, affine, y, parts);
                issue(fn.merge_scores, rows, 1, 512, p, parts, dst);
                break;
            }
            if (s.op == Op::conv && p.c <= 16 && p.c%4 == 0 && (columns == 8 || columns == 16) &&
                p.activation == Activation::relu && !y) {
                issue(fn.narrow, div_up(rows, 128), 1, 0, p, x, weights, affine, dst);
                break;
            }
            if (s.op == Op::conv && p.c%16 == 0 && columns == 16) {
                issue(fn.convolve16, div_up(rows, 64), 1, 2688, p, x, weights, affine, y, dst);
                break;
            }
            if (s.op == Op::conv && p.c%16 == 0 && (columns == 32 || (!point && columns == 64))) {
                const bool slim = columns == 32;
                const bool strip = rdna2 && horizontal_strip(p);
                const unsigned bytes = strip ? spatial_bytes : slim ? 3200 : 4224;
                issue(slim ? fn.convolve32 : fn.convolve64,
                      div_up(rows, strip ? spatial_rows : 64), 1, bytes, p, x, weights, affine, y, dst);
                break;
            }
            if (s.op == Op::conv && point && p.c%16 == 0 &&
                (columns%64 == 0 || (rdna2 && columns == 96 && rows%64 == 0))) {
                const auto grid = dense_grid(rdna2, rows, p.c, columns);
                issue(fn.dense_pointwise, grid.x, grid.y, grid.bytes, p, x, weights, affine, y, dst);
                break;
            }
            if (rdna2 && s.op == Op::conv && !y && packed_stem_shape(p)) {
                issue(fn.convolve, div_up(rows, packed_stem_rows(columns)), 1,
                      packed_stem_bytes(columns), p, x, weights, affine, y, dst);
                break;
            }
            issue(point ? fn.pointwise : fn.convolve, div_up(rows, 64), div_up(columns, 64), 4096,
                  p, x, weights, affine, y, dst);
            break;
        }
        case Op::depthwise:
            if (p.sx == 1 && p.sy == 1 && p.c%4 == 0 && !y && p.activation == Activation::none &&
                p.kh == p.kw && (p.kh == 3 || p.kh == 5 || p.kh == 9)) {
                const unsigned strips = p.n*p.h*div_up(p.w, strip_width(p.kh))*(p.c/4);
                issue(fn.filter_strip, div_up(strips, 128), 1, 0, p, x, weights, affine, dst);
            } else {
                issue(fn.depthwise, linear, 1, 0, p, x, weights, affine, y, dst);
            }
            break;
        case Op::stem_join:
            issue(fn.stem_join, div_up(p.n*p.h*p.w,64), 1, 4224, p, x, weights, affine, y, dst);
            break;
        case Op::max_concat: issue(fn.max_concat, vectors, 1, 0, p, x, y, dst); break;
        case Op::mean: {
            issue(fn.channel_mean, div_up(p.n*p.c,16), 1, 2048, p, x, dst,
                  restore_padding_ ? padding::full/4 : p.w, Margins{});
            break;
        }
        case Op::scale: issue(fn.scale, vectors, 1, 0, p, x, y, dst); break;
        case Op::up_add: issue(fn.up_add, vectors, 1, 0, p, x, y, dst); break;
        case Op::pyramid: {
            void* empty = nullptr;
            if (p.oc != 256) {
                issue(fn.pyramid, vectors, 1, 0, p, x, y, at(s.z), at(s.t), dst, empty, empty, empty);
                break;
            }
            const auto& conv = recipe_.steps[++i];
            const auto rows = p.n*p.oh*p.ow;
            auto* base = static_cast<std::byte*>(weights_.data());
            issue(fn.pyramid, projection_groups(rows), 9, pyramid_bytes, shapes_[i],
                  x, y, at(s.z), at(s.t), dst, base+conv.weights, base+conv.affine, empty);
            issue(fn.pyramid, pyramid_groups(rows), 1, pyramid_bytes, shapes_[i],
                  x, y, at(s.z), at(s.t), dst, base+conv.weights, base+conv.affine, at(i+1));
            break;
        }
        case Op::pool: issue(fn.pool, linear, 1, 0, p, x, dst); break;
        case Op::norm: issue(fn.normalize, p.n*p.w, 1, 512, p, x, affine, dst); break;
        case Op::attention: {
            const unsigned groups = p.n*p.w*(grouped_attention(p.w, p.oc) ? 1 : 8);
            issue(fn.attention, groups, 1, attention_bytes(p.w, p.oc), p, x, dst);
            break;
        }
        case Op::add: issue(fn.residual, linear, 1, 0, p, x, y, dst); break;
        }
    }
}

} // namespace okuflow::amd
