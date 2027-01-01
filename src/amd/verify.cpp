#include "network.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <new>
#include <vector>

namespace okuflow::amd {
namespace {
using Half = std::uint16_t;

// Fixtures use small integers and exact halves or quarters. Rebase the
// exponent without F16C or rounding a reference value.
Half exact(int value, unsigned fractional_bits = 0) {
    if (!value) return 0;
    if (value < -2048 || value > 2048) throw std::logic_error("AMD validation value out of range.");
    const auto bits = std::bit_cast<std::uint32_t>(static_cast<float>(value));
    const auto magnitude = ((bits & 0x7fffffffu) - 0x38000000u) >> 13;
    return static_cast<Half>(((bits >> 16) & 0x8000u) | (magnitude - (fractional_bits << 10)));
}

float unpack(Half value) {
    const int e = (value >> 10) & 31;
    if (e == 31) throw NoDeviceError("Nonfinite AMD validation result.");
    const int m = (value & 1023) + (e ? 1024 : 0);
    return std::ldexp(static_cast<float>(value & 0x8000 ? -m : m), (e ? e : 1) - 25);
}

unsigned packed(unsigned k, unsigned column, unsigned columns) {
    return (k/2*columns+column)*2+k%2;
}

// Reuse one heap-backed fixture and one device allocation. A full padded
// output tile is safe to inspect even if a kernel fails to mask its tail.
struct Fixture {
    Half input[128*3*192];
    Half weights[9*32*64];
    float affine[2*(4*64+4)];
    Half result[128*256+32];
    Half residual[128*192];
};
} // namespace

// Exercise the shipped kernels on generated tensors before accepting a
// command. No OCR model, desktop input or device-specific golden is involved.
void Program::verify() {
    constexpr Half guard = 0x7bff; // 65504, outside every generated result
    const auto pinned = runtime.allocate_host(sizeof(Fixture));
    auto* host = new (pinned.data()) Fixture{};
    auto device = runtime.allocate(sizeof(Fixture));
    auto* base = static_cast<std::byte*>(device.data());
    void* x = base + offsetof(Fixture, input);
    void* b = base + offsetof(Fixture, weights);
    void* a = base + offsetof(Fixture, affine);
    void* skip = base + offsetof(Fixture, residual);
    void* y = base + offsetof(Fixture, result);
    const auto upload = [&](bool residual = false) {
        std::fill_n(host->result, std::size(host->result), guard);
        runtime.upload(base, host, residual ? sizeof(Fixture) : offsetof(Fixture, residual));
    };
    const auto run = [&](Kernel fn, Dim3 grid, unsigned lds, Parameters p, auto... args) {
        void* parameters[]{&args..., &p};
        runtime.launch(fn, grid, Dim3{128}, parameters, lds);
    };
    const auto read = [&](unsigned elements) {
        runtime.download(host->result, y, sizeof(host->result));
        runtime.synchronize();
        for (auto i=elements; i<std::size(host->result); ++i)
            if (host->result[i] != guard) throw NoDeviceError("AMD validation output guard changed.");
    };

    // Keep a scalar NHWC input and an independent output-major filter for
    // the reference. Only the device copy pairs adjacent reduction channels.
    std::vector<std::int16_t> input(std::size(host->input)), filter(std::size(host->weights));
    unsigned state = 12345;
    const auto sample = [&] {
        constexpr std::int16_t values[]{-2, -1, 1, 2};
        state = state*1664525u + 1013904223u;
        return values[state >> 30];
    };
    const auto product = [&](Kernel fn, Dim3 grid, unsigned lds, Parameters p, bool residual = false) {
        const bool strip = fn == fn_.filter_strip, stem = fn == fn_.stem, join = fn == fn_.stem_join;
        const bool gelu = p.activation == Activation::gelu;
        const unsigned channels = strip ? 1 : p.c, inner = p.kh*p.kw*channels, cols = join ? p.oc/2 : p.oc;
        const unsigned plane = p.h*p.w, rows = p.n*p.oh*p.ow;
        // Include an exact cancellation across three different K tiles.
        // Rounding each partial accumulator to FP16 would lose the unit.
        const bool cancellation = fn == fn_.dense_pointwise && p.c == 80 && cols == 192;
        if (p.n*plane*(stem ? 6 : p.c) > input.size() || cols*inner > filter.size() || 2*cols > std::size(host->affine) ||
            rows*p.oc > std::size(host->residual))
            throw std::logic_error("AMD validation fixture too small.");
        const auto gain = [&](unsigned c) { return gelu ? 1 : p.kh == 1 ? 1 + int(c%4) : (c%2 ? -1 : 1); };
        const auto bias = [&](unsigned c) { return int(c/4) - int(cols/8); };
        const auto prior = [&](unsigned i) { return residual ? int((7*i + i/17)%13) - 6 : 0; };
        const auto pool = [](unsigned i) { return int((71*i + 19*(i/64))%251); };
        for (unsigned i=0; i<p.n*plane*p.c; ++i) {
            input[i] = stem && i%4 == 3 ? 0 : sample();
            if (cancellation && i%p.c <= 32 && i%p.c%16 == 0) input[i] = 1;
            if (stem) {
                // FP32 planar RGB with a sub-ULP perturbation that must
                // disappear on conversion to the zero-padded half vector.
                if (i%4 == 3) continue;
                const auto index = (i/4/plane*3 + i%4)*plane + i/4%plane;
                const float pixel = input[i] + 0x1p-13f;
                std::memcpy(host->input+2*index, &pixel, sizeof(pixel));
            } else host->input[i] = exact(input[i], gelu ? 1 : 0);
        }
        for (unsigned c=0; c<cols; ++c) {
            host->affine[2*c] = static_cast<float>(gain(c));
            host->affine[2*c+1] = static_cast<float>(bias(c)) * (gelu ? .125f : 1.f);
            for (unsigned k=0; k<inner; ++k) {
                const auto index = strip ? k*cols+c : packed(k, c, cols);
                filter[c*inner+k] = stem && k%4 == 3 ? 0 : sample();
                if (cancellation && c == 96)
                    filter[c*inner+k] = k == 0 ? 2048 : k == 16 ? 1 : k == 32 ? -2048 : 0;
                host->weights[index] = exact(filter[c*inner+k], gelu ? 2 : 0);
            }
        }
        if (residual || join)
            for (unsigned i=0; i<rows*cols; ++i) host->residual[i] = exact(join ? pool(i) : prior(i));
        upload(residual || join);
        if (strip || stem) run(fn, grid, lds, p, x, b, a, y);
        else run(fn, grid, lds, p, x, b, a, residual || join ? skip : nullptr, y);
        read(rows*p.oc);
        for (unsigned r=0; r<rows; ++r) {
            const unsigned image = r/(p.oh*p.ow), oy = r/p.ow%p.oh, ox = r%p.ow;
            for (unsigned c=0; c<cols; ++c) {
                int sum = 0;
                for (unsigned tap=0; tap<p.kh*p.kw; ++tap) {
                    const int iy = int(oy*p.sy + tap/p.kw) - int((p.kh-1)/2);
                    const int ix = int(ox*p.sx + tap%p.kw) - int((p.kw-1)/2);
                    if (iy < 0 || ix < 0 || iy >= int(p.h) || ix >= int(p.w)) continue;
                    const auto pixel = (image*plane + unsigned(iy)*p.w + unsigned(ix))*p.c + (strip ? c : 0);
                    const auto offset = c*inner + tap*channels;
                    for (unsigned k=0; k<channels; ++k) sum += input[pixel+k]*filter[offset+k];
                }
                auto i = r*p.oc+c;
                if (join) {
                    int peak = 0;
                    for (unsigned dy=0; dy<2 && oy+dy<p.h; ++dy)
                        for (unsigned dx=0; dx<2 && ox+dx<p.w; ++dx)
                            peak = std::max(peak, pool((r+dy*p.w+dx)*cols+c));
                    if (host->result[i] != exact(peak)) throw NoDeviceError("AMD stem pool validation failed.");
                    i += cols;
                }
                int expected = sum*gain(c) + bias(c);
                if (gelu) {
                    // Compare the approximation against analytic GELU, allowing
                    // its maximum error on the eighth-step grid plus FP16 rounding.
                    const float t = static_cast<float>(expected)*.125f;
                    const float ref = .5f*t*(1.f+std::erf(t*.7071067812f));
                    if (!(std::abs(unpack(host->result[i])-ref) < .00035f + .0005f*std::abs(ref)))
                        throw NoDeviceError("AMD GELU validation failed.");
                    continue;
                }
                if (p.activation == Activation::relu && expected < 0) expected = 0;
                if (host->result[i] != exact(expected + prior(i)))
                    throw NoDeviceError(stem ? "AMD RGB stem validation failed." :
                        join ? "AMD joined convolution validation failed." : strip ? "AMD strip validation failed." :
                        p.kh == 1 ? "AMD dense validation failed." : "AMD spatial validation failed.");
            }
        }
    };
    // Both dense grids cross column panels. Exercise a partial second row
    // tile, five reduction windows and a signed residual applied after ReLU.
    const bool rdna2 = runtime.info().architecture.starts_with("gfx103");
    const unsigned tail_bytes = rdna2 ? 4224u : 0u;
    product(fn_.dense_pointwise, {3,2}, tail_bytes, {1,1,113,80,1,113,192,1,1,1,1,Activation::relu,0}, true);
    product(fn_.dense_pointwise, {2,1}, tail_bytes, {1,1,49,48,1,49,128,1,1,1,1,Activation::none,0});
    // One double-buffered tile followed by a full and a masked tail, or
    // four WMMA groups on hardware with matrix instructions.
    const auto mixed = dense_grid(rdna2, 213, 64, 64);
    product(fn_.dense_pointwise, {mixed.x,mixed.y}, mixed.bytes,
            {1,1,213,64,1,213,64,1,1,1,1,Activation::relu,0}, true);
    if (rdna2) {
        const auto wide = dense_grid(true, 192, 96, 96);
        product(fn_.dense_pointwise, {wide.x,wide.y}, wide.bytes,
                {1,1,192,96,1,192,96,1,1,1,1,Activation::none,0}, true);
    }
    product(fn_.convolve16, {}, 2688, {1,5,7,32,5,7,16,3,3,1,1,Activation::none,0});
    product(fn_.convolve32, {}, 3200, {1,3,5,32,3,5,32,3,3,1,1,Activation::none,0});
    product(fn_.convolve64, {}, 4224, {1,5,7,32,5,7,64,3,3,1,1,Activation::none,0});
    // Share a packed filter across the sparse tests. The reference uses
    // one selected channel per tap so cost stays small at worker startup.
    std::vector<Half> sparse(9*256*64);
    auto packed_weights = runtime.allocate(sparse.size()*sizeof(Half));
    if (rdna2) {
        if (packs_int8()) {
            // Exercise a partial second panel and a channel count that
            // leaves some lanes with one more vector. The two extrema
            // yield an exact unit quantization step in each nonzero row.
            // A quarter-step weight rounds to zero. Its channel averages 8,
            // which must reappear as an exact shift of 2 in the bias.
            constexpr unsigned rows = 69, width = 256, channels = 160;
            constexpr Parameters p{1,3,23,channels,3,23,width,1,1,1,1,Activation::relu,0};
            static_assert(byte_projection(p));
            auto packed_rows = runtime.allocate(rows*(channels+8));
            const auto first = [](unsigned j) { return 1+(j*53)%(channels-2); };
            const auto second = [](unsigned j) { return 1+(j*53+117)%(channels-2); };
            const auto rounded = [](unsigned j) { return 1+(j*53+60)%(channels-2); };
            for (unsigned k=0; k<channels; ++k) host->weights[k] = exact(8);
            for (unsigned col=0; col<width; ++col) {
                if (col) {
                    sparse[packed(first(col),col,width)] = exact(127);
                    sparse[packed(second(col),col,width)] = exact(-32);
                    sparse[packed(rounded(col),col,width)] = exact(1,2);
                }
                host->affine[2*col] = col%2 ? 1.f : -1.f;
                host->affine[2*col+1] = static_cast<float>(int(col%9)-4);
            }
            for (unsigned i=0; i<rows*channels; ++i) {
                const unsigned j = i%channels, kind = (i/channels)%4;
                // Include positive, negative, mixed and all-zero rows.
                const int center = kind == 1 ? 127 : kind == 2 ? -127 : 0;
                const int value = !kind ? 0 : !j ? center+127 : j == channels-1 ? center-127 :
                                  (int((i*7+i/channels)%10) - (kind == 3 ? 5 : 0)) * (kind == 2 ? -1 : 1);
                host->input[i] = exact(input[i] = static_cast<std::int16_t>(value));
            }
            for (unsigned i=0; i<rows*width; ++i) host->residual[i] = exact(int(i%7)-3);
            upload(true);
            runtime.upload(packed_weights.data(),sparse.data(),channels*width*sizeof(Half));
            run(fn_.quant_filter,{width/128},0,p,packed_weights.data(),a,b);
            run(fn_.quant_rows,{(rows+3)/4},0,p,x,packed_rows.data(),1u);
            run(fn_.byte_product,{width/128,(rows+63)/64},panel_bytes(64,128),p,
                packed_rows.data(),packed_weights.data(),skip,y);
            read(rows*width);
            for (unsigned i=0; i<rows*width; ++i) {
                const unsigned col = i%width, row = i/width*channels;
                const int dot = col ? 127*input[row+first(col)]-32*input[row+second(col)]+2 : 0;
                const int value = (col%2 ? dot : -dot)+int(col%9)-4;
                if (host->result[i] != exact(std::max(value,0)+int(i%7)-3))
                    throw NoDeviceError("AMD generated signed byte panel mismatch.");
            }
            std::fill(sparse.begin(),sparse.end(),Half{});
        }
        // Both directions of the Small stem include a partial last tile.
        product(fn_.convolve, {2}, packed_stem_bytes(24), {2,5,13,48,5,13,24,2,2,1,1,Activation::relu,0});
        product(fn_.convolve, {2}, packed_stem_bytes(48), {1,5,13,24,5,13,48,2,2,1,1,Activation::relu,0});
        // Cross both axes of the 64-by-128 grid. The second vector
        // load must follow the physical filter stride, even in panel 1.
        const auto panel = dense_grid(true, 128, 128, 256);
        for (unsigned i=0; i<128*128; ++i) host->input[i] = exact(input[i] = sample());
        const auto channel = [](unsigned col) { return (col*37+col/128)%128; };
        for (unsigned col=0; col<256; ++col) {
            host->affine[2*col] = 1.f;
            host->affine[2*col+1] = static_cast<float>(col);
            sparse[packed(channel(col),col,256)] = exact(1);
        }
        upload();
        runtime.upload(packed_weights.data(), sparse.data(), 128*256*sizeof(Half));
        run(fn_.dense_pointwise, {panel.x,panel.y}, panel.bytes,
            {1,1,128,128,1,128,256,1,1,1,1,Activation::none,0},
            x, packed_weights.data(), a, static_cast<void*>(nullptr), y);
        read(128*256);
        for (unsigned i=0; i<128*256; ++i)
            if (host->result[i] != exact(input[i/256*128+channel(i%256)] + int(i%256)))
                throw NoDeviceError("AMD wide panel validation failed.");
        // Cross a row and an image at widths that do not divide 128.
        // Also cover the last stride-two, 96-channel stem projection.
        const auto spatial = [&](Kernel fn, unsigned groups, unsigned bytes, Parameters p) {
            const auto select = [p](unsigned tap, unsigned col) { return (tap*53 + col*17)%p.c; };
            const unsigned rows = p.n*p.oh*p.ow, taps = p.kh*p.kw;
            const unsigned count = taps*p.c*p.oc;
            if (count > sparse.size() || p.n*p.h*p.w*p.c > input.size() || rows*p.oc > std::size(host->residual))
                throw std::logic_error("AMD spatial validation fixture too small.");
            std::fill_n(sparse.begin(), count, Half{});
            for (unsigned i=0; i<p.n*p.h*p.w*p.c; ++i) host->input[i] = exact(input[i] = sample());
            for (unsigned col=0; col<p.oc; ++col) {
                host->affine[2*col] = 1.f;
                host->affine[2*col+1] = -1.f;
                for (unsigned tap=0; tap<taps; ++tap)
                    sparse[packed(tap*p.c+select(tap,col),col,p.oc)] = exact(1);
            }
            const bool residual = fn == fn_.convolve32;
            const auto prior = [residual](unsigned i) { return residual ? int((7*i + i/17)%13) - 6 : 0; };
            if (residual)
                for (unsigned i=0; i<rows*p.oc; ++i) host->residual[i] = exact(prior(i));
            upload(residual);
            runtime.upload(packed_weights.data(), sparse.data(), count*sizeof(Half));
            run(fn, {groups}, bytes, p, x, packed_weights.data(), a, residual ? skip : nullptr, y);
            read(rows*p.oc);
            for (unsigned i=0; i<rows*p.oc; ++i) {
                const unsigned pixel = i/p.oc, image = pixel/(p.oh*p.ow);
                int sum = -1;
                for (unsigned tap=0; tap<taps; ++tap) {
                    const auto row = pixel/p.ow%p.oh*p.sy + tap/p.kw - p.kh/2;
                    const auto col = pixel%p.ow*p.sx + tap%p.kw - p.kw/2;
                    if (row < p.h && col < p.w)
                        sum += input[((image*p.h+row)*p.w+col)*p.c+select(tap,i%p.oc)];
                }
                if (p.activation == Activation::relu) sum = std::max(0, sum);
                if (host->result[i] != exact(sum + prior(i)))
                    throw NoDeviceError("AMD spatial window validation failed.");
            }
        };
        for (unsigned stride : {1u,2u})
            spatial(fn_.convolve64, 2, 4224, {1,2*stride,64*stride,256/stride,2,64,64,3,3,stride,stride,Activation::none,0});
        spatial(fn_.convolve, 2, packed_stem_bytes(48), {2,10,22,96,5,11,48,3,3,2,2,Activation::relu,0});
        for (unsigned side : {3u,5u,7u})
            spatial(fn_.convolve32, 3, spatial_bytes, {2,2,72,32,2,72,32,side,side,1,1,Activation::relu,0});
    }
    // Reconstruct each output directly from the four unexpanded maps.
    // Three short coarse groups, two images and non-square tiles expose
    // errors in the level offsets, partial group masks and border padding.
    {
        constexpr unsigned h = 8, w = 16, images = 2, pixels = images*h*w;
        constexpr unsigned starts[] = {0, pixels/64, pixels/64+pixels/16, pyramid_entries(pixels)};
        const auto select = [](unsigned level, unsigned tap, unsigned col) {
            return (level*13+tap*53+col*17)%64;
        };
        std::fill(sparse.begin(), sparse.end(), Half{});
        for (unsigned i=0; i<(starts[3]+pixels)*64; ++i) host->input[i] = exact(input[i] = sample());
        for (unsigned col=0; col<64; ++col) {
            host->affine[2*col] = col%2 ? 1.f : -1.f;
            host->affine[2*col+1] = static_cast<float>(int(col%9)-4);
            for (unsigned tap=0; tap<9; ++tap)
                for (unsigned level=0; level<4; ++level) {
                    const auto k = tap*256+level*64+select(level,tap,col);
                    sparse[packed(k,col,64)] = exact(1);
                }
        }
        const auto level_at = [&](unsigned j) { return base + offsetof(Fixture,input) + starts[j]*64*sizeof(Half); };
        constexpr auto bytes = projection_bytes(pixels);
        auto table = runtime.allocate(bytes + 128);
        auto* tail = static_cast<std::byte*>(table.data()) + bytes;
        constexpr std::size_t tail_count = 64;
        const auto extra = runtime.allocate_host((sparse.size() + tail_count)*sizeof(Half));
        auto* filters = static_cast<Half*>(extra.data());
        auto* sentinel = filters + sparse.size();
        std::copy(sparse.begin(), sparse.end(), filters);
        std::fill_n(sentinel, tail_count, guard);
        upload();
        runtime.upload(packed_weights.data(), filters, sparse.size()*sizeof(Half));
        runtime.upload(tail, sentinel, tail_count*sizeof(Half));
        const Parameters p{images,h,w,256,h,w,64,3,3,1,1,Activation::relu,0};
        run(fn_.pyramid, {projection_groups(pixels),9}, pyramid_bytes, p, level_at(0), level_at(1),
            level_at(2), level_at(3), table.data(), packed_weights.data(), a, static_cast<void*>(nullptr));
        run(fn_.pyramid, {pyramid_groups(pixels)}, pyramid_bytes, p, level_at(0), level_at(1),
            level_at(2), level_at(3), table.data(), packed_weights.data(), a, y);
        read(pixels*64);
        runtime.synchronize();
        std::fill_n(sentinel, tail_count, Half{});
        runtime.download(sentinel, tail, tail_count*sizeof(Half));
        runtime.synchronize();
        for (std::size_t i=0; i<tail_count; ++i)
            if (sentinel[i] != guard) throw NoDeviceError("AMD pyramid workspace guard changed.");
        for (unsigned i=0; i<pixels*64; ++i) {
            const auto pixel = i/64, channel = i%64, image = pixel/(h*w);
            int sum = 0;
            for (unsigned tap=0; tap<9; ++tap) {
                const auto iy = pixel/w%h + tap/3 - 1, ix = pixel%w + tap%3 - 1;
                if (iy >= h || ix >= w) continue;
                for (unsigned level=0; level<4; ++level) {
                    const unsigned scale = 8 >> level;
                    const auto row = (image*h + iy)/scale;
                    const auto j = starts[level] + row*(w/scale) + ix/scale;
                    sum += input[j*64 + select(level,tap,channel)];
                }
            }
            const auto expected = std::max(0, (channel%2 ? sum : -sum) + int(channel%9) - 4);
            if (host->result[i] != exact(expected)) throw NoDeviceError("AMD pyramid validation failed.");
        }
    }
    // Each shape has a full interior window and a partial final strip.
    for (unsigned side : {3u, 5u, 9u}) {
        const unsigned span = strip_width(side);
        const unsigned strips = 9*((21+span-1)/span)*(32/4);
        product(fn_.filter_strip, {(strips+127)/128}, 0, {1,9,21,32,9,21,32,side,side,1,1,Activation::none,0});
    }
    // Check channel and batch indexing in a partial workgroup.
    for (unsigned i=0; i<2*3*7*16; ++i) host->input[i] = exact(input[i] = sample());
    for (unsigned i=0; i<2*16; ++i) host->weights[i] = exact(filter[i] = sample(), 2);
    upload();
    run(fn_.scale, {}, 0, {2,3,7,16,3,7,16,1,1,1,1,Activation::none,1.f}, x, b, y);
    read(2*3*7*16);
    for (unsigned i=0; i<2*3*7*16; ++i)
        if (host->result[i] != exact(input[i]*(4+filter[i/(3*7*16)*16+i%16]), 2))
            throw NoDeviceError("AMD channel scaling validation failed.");
    product(fn_.dense_pointwise, {}, tail_bytes, {1,1,5,16,1,5,64,1,1,1,1,Activation::gelu,0});
    for (unsigned cols : {16u, 24u, 48u, 64u})
        product(fn_.stem, {2}, 4608, {2,10,14,4,5,7,cols,3,3,2,2,Activation::relu,0});
    product(fn_.stem_join, {2}, 4224, {2,5,7,32,5,7,128,2,2,1,1,Activation::relu,0});

    // Each detector head fuses two stride-two transposes. Tiny packs four
    // phases in one tile, Medium assigns a separate tile to each phase.
    for (unsigned channels : {16u, 32u, 64u}) {
        constexpr unsigned rows = 2*5*7;
        const unsigned cols = 4*channels, last = cols*channels;
        for (unsigned i=0; i<rows*channels; ++i) {
            input[i] = sample();
            host->input[i] = exact(input[i]);
        }
        for (unsigned c=0; c<cols+4; ++c) {
            const unsigned start = c < cols ? 0 : last;
            const unsigned column = c < cols ? c : c-cols;
            for (unsigned k=0; k<channels; ++k) {
                const auto pos = start + packed(k, column, c < cols ? cols : 4);
                filter[c*channels+k] = sample();
                host->weights[pos] = exact(filter[c*channels+k]);
            }
            host->affine[2*c] = .0625f;
            host->affine[2*c+1] = c < cols ? float(int(c%channels%7)-3)*.0625f + 0x1p-14f
                                           : float(int(column)-1)*.125f;
        }
        void* final_filter = static_cast<std::byte*>(b) + last*sizeof(Half);
        void* final_affine = static_cast<std::byte*>(a) + 2*cols*sizeof(float);
        upload();
        run(fn_.heatmap, {2,channels/16}, heatmap_shared_bytes,
            {2,5,7,channels,10,14,channels,2,2,2,2,Activation::relu,0}, x, b, a, final_filter, final_affine, y);
        read(rows*16*2); // sixteen FP32 probabilities per input pixel
        for (unsigned r=0; r<rows; ++r) {
            for (unsigned phase=0; phase<4; ++phase) {
                float sums[4]{};
                for (unsigned c=0; c<channels; ++c) {
                    int dot = int(c%7)-3;
                    const auto offset = (phase*channels+c)*channels;
                    for (unsigned k=0; k<channels; ++k) dot += input[r*channels+k]*filter[offset+k];
                    // The 2^-14 offset survives FP16 rounding only at zero
                    // and 1/16. At 2/16 and 3/16 ties round to even.
                    const float mid = dot < 0 ? 0.f : float(dot)*.0625f + (dot <= 1 ? 0x1p-14f : 0.f);
                    for (unsigned j=0; j<4; ++j) sums[j] += mid*filter[last+j*channels+c];
                }
                for (unsigned j=0; j<4; ++j) {
                    const auto oy = r/7*4 + phase/2*2 + j/2, ox = r%7*4 + phase%2*2 + j%2;
                    const float logit = sums[j]*.0625f + float(int(j)-1)*.125f;
                    float observed;
                    std::memcpy(&observed, host->result+2*(oy*28+ox), sizeof(observed));
                    if (!(std::abs(observed - 1.f/(1.f+std::exp(-logit))) < .000002f))
                        throw NoDeviceError("AMD detector heatmap validation failed.");
                }
            }
        }
    }

    // Column 47 repeats 192 extra times when restoring the neutral interior.
    // The opposite impulse in the final column must appear exactly once.
    for (unsigned row=0; row<4; ++row)
        for (unsigned col=0; col<64; ++col)
            for (unsigned c=0; c<32; ++c)
                host->input[(row*64+col)*32+c] = exact(int(row/2*32+c+2*(row%2)) - 16 +
                                                        (col == 47 ? 16 : col == 63 ? -16 : 0));
    for (unsigned width : {64u, 256u}) {
        upload();
        run(fn_.channel_mean, {4}, 2048, {2,2,64,32,1,1,32,1,1,1,1,Activation::none,0}, x, y, width, Margins{});
        read(64);
        for (unsigned i=0; i<64; ++i)
            if (host->result[i] != exact(int(i) - 15 + (width == 256 ? 12 : 0)))
                throw NoDeviceError("AMD channel reduction validation failed.");
    }
    // Blank cells that a detector tile left out: the first row counts five
    // times and the second three times. The first column counts 41 times and
    // the last column, with its impulse, 25 times.
    run(fn_.channel_mean, {4}, 2048, {2,2,64,32,1,1,32,1,1,1,1,Activation::none,0}, x, y, 64u, Margins{40,4,24,2,0,0});
    read(64);
    for (unsigned i=0; i<64; ++i)
        if (host->result[i] != exact(4*int(i) - 64 + 3 - 12, 2))
            throw NoDeviceError("AMD blank margin validation failed.");

    // Eight odd-width heads. Batch zero averages four distinct values.
    // Batch one selects a different key per query and head: a logit gap
    // of 256 makes every other exponential exactly zero in FP32.
    std::fill_n(host->input, 8*360, Half{});
    for (unsigned step=0; step<8; ++step) {
        auto* qkv = host->input + step*360;
        for (unsigned head=0; head<8; ++head) {
            if (step >= 4) qkv[head*15+14 - 4*((step+head+1)%4)] = exact(32);
            qkv[120+head*15+14 - 4*(step%4)] = exact(32);
        }
        for (unsigned c=0; c<120; ++c) qkv[240+c] = exact(int(step*120+c+1));
    }
    upload();
    run(fn_.attention, {8*8}, 1024, {2,1,4,360,1,4,120,1,1,1,1,Activation::none,.25f}, x, y);
    read(8*120);
    for (unsigned i=0; i<8*120; ++i) {
        const auto c = i%120, step = i/120;
        const auto start = step < 4 ? 180u : (4 + (step+c/15+1)%4)*120;
        if (host->result[i] != exact(int(start+c+1))) throw NoDeviceError("AMD attention validation failed.");
    }

    // Full rows use all eight queries in each group. One query averages
    // the 128 keys, the other seven select distinct keys across the row.
    // A seven-bit signed code gives every wrong key a logit gap >= 256.
    for (unsigned channels : {120u, 192u}) {
        const unsigned width = channels/8;
        std::fill_n(host->input, 128*3*channels, Half{});
        for (unsigned step=0; step<128; ++step) {
            auto* qkv = host->input + step*3*channels;
            for (unsigned head=0; head<8; ++head) {
                const auto target = (step + 17*head)%128;
                for (unsigned bit=0; bit<7; ++bit) {
                    const auto c = (head+1)*width - 1 - 2*bit;
                    if (step%8) qkv[c] = exact((target >> bit) & 1 ? 32 : -32);
                    qkv[channels+c] = exact((step >> bit) & 1 ? 32 : -32);
                }
            }
            for (unsigned c=0; c<channels; ++c)
                qkv[2*channels+c] = exact(int(step) - 64 + int(c%47));
        }
        upload();
        run(fn_.attention, {128}, attention_bytes(128, channels),
            {1,1,128,3*channels,1,128,channels,1,1,1,1,Activation::none,.125f}, x, y);
        read(128*channels);
        for (unsigned i=0; i<128*channels; ++i) {
            const auto step = i/channels, c = i%channels;
            const auto target = (step + 17*(c/width))%128;
            const auto result = step%8 ? exact(int(target) - 64 + int(c%47)) : exact(2*int(c%47)-1, 1);
            if (host->result[i] != result) throw NoDeviceError("AMD grouped attention validation failed.");
        }
    }

    // Two sequences with shortened readout, the Small projection's
    // 120 input channels and the real classifier's 22-class final panel.
    // Selectors in the first ten channels fix the target logits after a
    // dense dot over the remaining channels. Omitted timesteps stay noisy.
    constexpr unsigned winner[]{0,63,64,127,128,149,3,101,12,143};
    const auto target = [&](unsigned r, unsigned c) {
        if (c == winner[r] || (r == 6 && c == 149) || (r == 7 && c == 143) || (r == 8 && c == 13))
            return 24 + int(r);
        return int((c*17+r*13+c*r)%31)-16;
    };
    for (unsigned r=0; r<16; ++r) {
        for (unsigned k=0; k<120; ++k) {
            const auto i = r*120+k;
            input[i] = k < 10 && r%8 < 5 ? std::int16_t(k == r/8*5+r%8) : sample();
            host->input[i] = exact(input[i]);
        }
    }
    for (unsigned c=0; c<150; ++c) {
        const int bias = int(c%7)-3;
        host->affine[2*c] = .125f;
        host->affine[2*c+1] = float(bias)*.125f;
        for (unsigned k=10; k<120; ++k) {
            filter[k] = sample();
            host->weights[packed(k,c,150)] = exact(filter[k]);
        }
        for (unsigned r=0; r<10; ++r) {
            int dot = bias;
            for (unsigned k=10; k<120; ++k) dot += input[(r+r/5*3)*120+k]*filter[k];
            host->weights[packed(r,c,150)] = exact(target(r,c)-dot);
        }
    }
    constexpr unsigned part_words = 10*3*sizeof(ClassPart)/sizeof(Half);
    std::fill_n(host->residual, part_words+32, guard);
    upload(true);
    const Parameters p{2,1,8,120,1,5,150,1,1,1,1,Activation::none,0};
    void* no_skip = nullptr;
    run(fn_.class_scores, {1,3}, 4096, p, x, b, a, no_skip, skip);
    run(fn_.merge_scores, {10}, 512, p, skip, y);
    runtime.download(host->residual, skip, (part_words+32)*sizeof(Half));
    std::array<ClassScore, 10> scores{};
    read(sizeof(scores)/sizeof(Half));
    std::memcpy(scores.data(), host->result, sizeof(scores));
    for (unsigned i=part_words; i<part_words+32; ++i)
        if (host->residual[i] != guard) throw NoDeviceError("AMD class panel guard changed.");
    for (unsigned r=0; r<scores.size(); ++r) {
        const int peak = target(r, winner[r]);
        double mass = 0;
        // Check losing panels too. Incorrect maxima or IDs there may never
        // reach the merged result for this particular set of rows.
        for (unsigned panel=0; panel<3; ++panel) {
            const unsigned first = panel*64, end = std::min(150u, first+64);
            unsigned best = first;
            double subtotal = 0;
            for (unsigned c=first; c<end; ++c) {
                if (target(r,c) > target(r,best)) best = c;
                subtotal += std::exp((target(r,c)-peak)*.125);
            }
            mass += subtotal;
            ClassPart part;
            std::memcpy(&part, host->residual + (r*3+panel)*sizeof(part)/sizeof(Half), sizeof(part));
            const int local = target(r,best);
            const double local_mass = subtotal*std::exp((peak-local)*.125);
            if (part.id != best || part.peak != float(local)*.125f ||
                part.space != (panel == 2 ? float(target(r,149))*.125f : 0.f) ||
                !(std::abs(part.sum-local_mass) < .0001))
                throw NoDeviceError("AMD class panel validation failed.");
        }
        const double space = std::exp((target(r,149)-peak)*.125)/mass;
        const auto& score = scores[r];
        if (score.id != winner[r] || !(std::abs(score.probability-1./mass) < .00001 &&
                                       std::abs(score.space-space) < .00001))
            throw NoDeviceError("AMD class reduction validation failed.");
    }
}

} // namespace okuflow::amd
