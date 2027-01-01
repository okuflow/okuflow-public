// Offline AMDGPU device code. No Windows SDK, HIP headers, device libraries
// or runtime compiler are needed. A block has 128 threads on every target.
#include "kernel_abi.hpp"
#include "padding.hpp"

using namespace okuflow::amd;
using u32 = unsigned;
using Half = _Float16;
using Pair = Half __attribute__((ext_vector_type(2)));
using Half4 = Half __attribute__((ext_vector_type(4)));
using Half8 = Half __attribute__((ext_vector_type(8)));
using Float4 = float __attribute__((ext_vector_type(4)));
using Float8 = float __attribute__((ext_vector_type(8)));
using Float2 = float __attribute__((ext_vector_type(2)));
#define GLOBAL __attribute__((address_space(1)))
#define LOCAL __attribute__((address_space(3)))
#define DEVICE static inline __attribute__((always_inline))
#define KERNEL extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(128, 128)))
#define UNROLL _Pragma("unroll")
extern LOCAL float scratch[] __attribute__((aligned(16)));

DEVICE u32 lane() { return __builtin_amdgcn_workitem_id_x(); }
DEVICE u32 group() { return __builtin_amdgcn_workgroup_id_x(); }
DEVICE u32 item() { return group() * 128 + lane(); }
DEVICE void sync() {
    // Inter-wave scratch sharing needs LDS memory ordering as well as
    // execution convergence. No global memory is communicated here.
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}
DEVICE float maximum(float a, float b) { return __builtin_fmaxf(a, b); }
DEVICE float exponential(float x) { return __builtin_amdgcn_exp2f(1.4426950408889634f * x); }
DEVICE float logistic(float x) { return __builtin_amdgcn_rcpf(1.f + exponential(-x)); }

// Exercise the actual packed arithmetic and both directions of the shared
// buffer handoff before ORP3 readiness. Inputs are generated, never pixels.
KERNEL void verify_execution(const GLOBAL Pair* x, GLOBAL float* y) {
    const u32 i = lane();
    y[i] = __builtin_amdgcn_fdot2(x[i], Pair{2, -1}, 1.f, false);
}
DEVICE float activate(float x, Parameters p) {
    switch (p.activation) {
    case Activation::none: return x;
    case Activation::relu: return maximum(x, 0.f);
    case Activation::gelu: {
        // Same bounded GELU approximation as the CUDA backbone. Accumulate
        // in FP32 and round to the storage format only at the final store.
        float t = __builtin_fminf(__builtin_fabsf(x), 4.f) * .5f - 1.f;
        float a = .01466f;
        a = a*t - .0854f; a = a*t + .03058f; a = a*t + .245f; a = a*t - .3096f;
        a = a*t + .0116f; a = a*t + .2189f; a = a*t - .1713f; a = a*t + .04544f;
        return maximum(x, 0.f) - a;
    }
    case Activation::silu: return x * logistic(x);
    case Activation::hard: return maximum(0.f, __builtin_fminf(1.f, p.factor * x + .5f));
    case Activation::hard_swish: return x * maximum(0.f, __builtin_fminf(1.f, p.factor * x + .5f));
    case Activation::sigmoid: return logistic(x);
    }
    return x;
}

template<bool Max = false>
DEVICE float reduce(float a) {
    const u32 i = lane();
    scratch[i] = a;
    sync();
    UNROLL
    for (u32 step = 64; step; step /= 2) {
        if (i < step)
            scratch[i] = Max ? maximum(scratch[i], scratch[i + step]) : scratch[i] + scratch[i + step];
        sync();
    }
    a = scratch[0];
    sync();
    return a;
}

// The pinned stems start with a stride-two RGB convolution. Read
// directly from DXIL's FP32 planes, round once to packed half pairs and
// consume them immediately. Each wave shares a panel of filter weights.
template<bool tiny>
DEVICE void stem_block(const GLOBAL float* input, const GLOBAL Half8* filter,
                 const GLOBAL Float2* affine, GLOBAL Half4* out, Parameters p) {
    const u32 tid = lane(), plane = p.h*p.w, rows = p.n*p.oh*p.ow;
    const u32 first = 64*group(), row = first + tid%64;
    const u32 ox = (row%p.ow)*2, oy = (row/p.ow%p.oh)*2;
    const u32 base = row/(p.oh*p.ow)*3*plane;
    auto* tile = reinterpret_cast<LOCAL Half4*>(scratch);
    UNROLL
    for (u32 step=0; step<5; ++step) {
        const u32 tap = 2*step + tid/64;
        if (tap >= 9) break;
        const u32 ix = ox + tap%3 - 1, iy = oy + tap/3 - 1;
        const u32 pos = base + iy*p.w + ix;
        Half4 rgb{};
        if (row < rows && ix < p.w && iy < p.h)
            rgb = __builtin_convertvector((Float4{input[pos],input[pos+plane],input[pos+2*plane],0}), Half4);
        tile[tap*64+tid%64] = rgb;
    }
    sync();
    constexpr u32 lanes = tiny ? 4 : 16, per_lane = lanes/2;
    const u32 col = tid%lanes, stride = p.oc/4;
    if (col >= stride) return;
    Float4 sum[per_lane] = {};
    UNROLL
    for (u32 tap=0; tap<9; ++tap) {
        const auto a = filter[(2*tap)*stride+col];
        const auto b = filter[(2*tap+1)*stride+col];
        UNROLL
        for (u32 i=0; i<per_lane; ++i) {
            const auto rgb = tile[tap*64 + (tid/lanes)*per_lane + i];
            UNROLL
            for (u32 k=0; k<4; ++k) {
                float value = __builtin_amdgcn_fdot2(rgb.s01, Pair{a[k*2],a[k*2+1]}, sum[i][k], false);
                sum[i][k] = __builtin_amdgcn_fdot2(rgb.s23, Pair{b[k*2],b[k*2+1]}, value, false);
            }
        }
    }
    Float4 gain, bias;
    UNROLL
    for (u32 k=0; k<4; ++k) {
        const auto a = affine[col*4+k];
        gain[k] = a.x;
        bias[k] = a.y;
    }
    UNROLL
    for (u32 i=0; i<per_lane; ++i) {
        const u32 r = first + (tid/lanes)*per_lane + i;
        if (r < rows) {
            auto value = sum[i]*gain+bias;
            if (p.activation == Activation::gelu) {
                UNROLL
                for (u32 k=0; k<4; ++k) value[k] = activate(value[k], p);
            } else value = __builtin_elementwise_maxnum(value, Float4{});
            out[r*stride+col] = __builtin_convertvector(value, Half4);
        }
    }
}

KERNEL void stem(const GLOBAL float* input, const GLOBAL Half8* filter,
                 const GLOBAL Float2* affine, GLOBAL Half4* out, Parameters p) {
    if (p.oc == 16) stem_block<true>(input,filter,affine,out,p);
    else stem_block<false>(input,filter,affine,out,p);
}

// A row of a class tile occupies 16 consecutive lanes within one wave32.
// All 16 execute each exchange, including the final partial class panel.
DEVICE float exchange(float value, u32 peer) {
    const u32 index = (lane() & 16u) | peer;
    const int bits = __builtin_amdgcn_ds_bpermute(index * 4, __builtin_bit_cast(int, value));
    return __builtin_bit_cast(float, bits);
}
// Only lane 0 in each 16-lane row consumes the final sum and winning
// ID. Shifts read lane i+d, so each live lane receives its original XOR
// partner in exactly the same 8,4,2,1 order. Replicate the peak separately.
template<u32 d, bool Max>
DEVICE float fold_stage(float value) {
    const int bits = __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, value),
                                              0x100 + d, 0xf, 0xf, true);
    const float other = __builtin_bit_cast(float, bits);
    return Max ? maximum(value, other) : value + other;
}
template<u32 d>
DEVICE u32 lowest_class(u32 id) {
    const u32 other = static_cast<u32>(__builtin_amdgcn_mov_dpp(static_cast<int>(id),
                                                               0x100 + d, 0xf, 0xf, true));
    return id < other ? id : other;
}
template<bool Max>
DEVICE float fold_row(float value) {
    value = fold_stage<8,Max>(value);
    value = fold_stage<4,Max>(value);
    value = fold_stage<2,Max>(value);
    return fold_stage<1,Max>(value);
}

DEVICE void score_panel(const float* acc, const GLOBAL Float2* bias, GLOBAL ClassPart* parts,
                        u32 row, u32 first, u32 classes) {
    const u32 col = first + (lane()%16)*4;
    float values[4];
    float peak = -__builtin_inff();
    bool valid = true;
    UNROLL
    for (u32 j=0; j<4; ++j) {
        float x = -__builtin_inff();
        if (col+j < classes) {
            const Float2 a = bias[col+j];
            x = acc[j]*a.x + a.y;
            valid &= __builtin_isfinite(x);
        }
        values[j] = x;
        peak = maximum(peak, x);
    }
    peak = exchange(fold_row<true>(peak), 0);
    float mass = valid ? 0.f : __builtin_nanf("");
    u32 id = classes;
    UNROLL
    for (u32 j=0; j<4; ++j) {
        mass += exponential(values[j] - peak);
        if (values[j] == peak && id == classes) id = col+j;
    }
    mass = fold_row<false>(mass);
    const u32 winner = lowest_class<1>(lowest_class<2>(lowest_class<4>(lowest_class<8>(id))));
    float space = 0;
    if (first + 64 >= classes)
        space = exchange(values[(classes-1)%4], (classes-1)%64/4);
    if (lane()%16 == 0)
        parts[row*((classes+63)/64) + first/64] = {peak, static_cast<u32>(winner), mass, space};
}

enum class Product { pointwise, dense, spatial, spatial16, spatial32, spatial64, join, transpose, classes, scores };

// A block computes 64 positions by 16, 32 or 64 channels. Each lane holds
// two, four or eight rows of four FP32 accumulators. Both operands are paired
// along K. Fixed tap and reduction order makes the result batch invariant.
template<Product mode>
DEVICE void product(const GLOBAL Pair* __restrict a, const GLOBAL Pair* __restrict b,
                    const GLOBAL Float2* __restrict bias, const GLOBAL Half* skip,
                    GLOBAL void* out, Parameters p, const GLOBAL Half4* last_filter = nullptr,
                    const GLOBAL Float2* last_affine = nullptr) {
    constexpr bool small = mode == Product::spatial16;
    constexpr bool slim = small || mode == Product::spatial32;
    constexpr bool join = mode == Product::join;
    constexpr bool spatial = mode == Product::spatial || slim || mode == Product::spatial64 || join;
    constexpr u32 panel = small ? 16 : slim ? 32 : 64, x_lanes = panel/4, row_count = panel/8;
    constexpr bool dense = mode == Product::dense;
    constexpr bool aligned = dense || slim || mode == Product::spatial64 || join || mode == Product::transpose;
    constexpr u32 pitch = aligned ? 68 : 64;
    constexpr bool transpose = mode == Product::transpose;
    const u32 tid = lane();
    // Dense maps have many output panels. Enumerate those first, keeping
    // the same 64 input positions hot across adjacent workgroups.
    const u32 gy = __builtin_amdgcn_workgroup_id_y();
    const u32 rows = p.n * (transpose ? p.h * p.w : p.oh * p.ow);
    // Each completed large group below has covered two ordinary row tiles.
    const u32 m0 = (dense ? gy + tall_tiles(rows, p.c) : group()) * 64;
    const u32 n0 = (dense ? group() : gy) * 64;
    const u32 cols = transpose ? 4 * p.oc : join ? 64 : p.oc;
    const u32 k2 = p.c / 2;
    auto* at = reinterpret_cast<LOCAL Pair*>(scratch);
    auto* bt = at + 8 * pitch;
    float acc[row_count][4] = {};
    const auto multiply_tile = [&] {
        UNROLL
        for (u32 k = 0; k < 8; ++k) {
            const auto* source = reinterpret_cast<LOCAL Half8*>(at + k*pitch);
            Half8 a0{};
            if (small) a0.lo = reinterpret_cast<LOCAL Half4*>(at + k*pitch)[tid/x_lanes];
            else a0 = source[tid/x_lanes];
            const Half8 a1 = slim ? Half8{} : source[tid/16 + 8];
            const Half8 b0 = reinterpret_cast<LOCAL Half8*>(bt + k*panel)[tid%x_lanes];
            const Pair frag[] = {b0.s01, b0.s23, b0.s45, b0.s67};
            const Pair tile[] = {a0.s01, a0.s23, a0.s45, a0.s67, a1.s01, a1.s23, a1.s45, a1.s67};
            UNROLL
            for (u32 i=0; i<row_count; ++i) {
                UNROLL
                for (u32 j=0; j<4; ++j)
                    acc[i][j] = __builtin_amdgcn_fdot2(tile[i], frag[j], acc[i][j], false);
            }
        }
    };
    // Load the next dense tile into registers while this one is in LDS.
    // One aligned 16-byte read per operand and lane. All branches that
    // enclose a sync are uniform within the group, including the tail.
    if (dense && k2 >= 32 && rows >= 64) {
        const u32 m = m0 + tid/2;
        const u32 off = 4*(tid%2)*pitch + tid/2;
        const auto* ap = reinterpret_cast<const GLOBAL Half8*>(a) + (m<rows ? m : 0)*(k2/4) + tid%2;
        const auto* bp = reinterpret_cast<const GLOBAL Half8*>(b) + (tid/16)*(cols/4) + n0/4 + tid%16;
        Half8 left = *ap, right = *bp;
        for (u32 base = 8; base <= k2; base += 8) {
            at[off] = left.s01;
            at[off+pitch] = left.s23;
            at[off+2*pitch] = left.s45;
            at[off+3*pitch] = left.s67;
            reinterpret_cast<LOCAL Half8*>(bt)[tid] = right;
            sync();
            if (base < k2) {
                left = ap[base/4];
                right = bp[base*(cols/4)];
            }
            multiply_tile();
            sync();
        }
#if !defined(__GFX11__) && !defined(__GFX12__)
    } else if (mode == Product::spatial64 && spatial_strip(p, m0, n0)) {
        // Every thread agrees on this full horizontal strip. Two lanes
        // load one 16-channel pixel slice and each supplies four pairs.
        const u32 q = tid/2, h = tid%2;
        const u32 x0 = m0%p.ow, row = m0/p.ow;
        const u32 y = row%p.oh, image = row/p.oh;
        const u32 blocks = p.c/16;
        constexpr u32 keep = 4;
        Half8 saved[keep]{};
        #pragma clang loop unroll(disable)
        for (u32 tap = 0; tap < 9; ++tap) {
            const u32 dx = tap%3, iy = y*p.sy + tap/3 - 1;

            // Rotate input pixels by moving their LDS destination. For
            // stride one, the left pixel of column q is the center of q-1
            // and the right of q-2. Each advance needs only one new halo.
            // For stride two, left(q) is right(q-1). Center is independent.
            const auto window = spatial_window(p.sx, dx, q);
            const u32 dst = window.destination;
            const u32 ix = (x0 + dst)*p.sx + dx - 1;
            const bool valid = ix < p.w && iy < p.h;
            const u32 pixel = valid ? (image*p.h + iy)*p.w + ix : 0;
            const auto* ap = reinterpret_cast<const GLOBAL Half8*>(a) + pixel*(blocks*2) + h;
            const auto* bp = reinterpret_cast<const GLOBAL Half8*>(b) + tap*blocks*128 + tid;
            const auto publish = [&](Half8 v, Half8 w) {
                const u32 off = 4*h*pitch + dst;
                at[off] = v.s01;
                at[off+pitch] = v.s23;
                at[off+2*pitch] = v.s45;
                at[off+3*pitch] = v.s67;
                reinterpret_cast<LOCAL Half8*>(bt)[tid] = w;
                sync();
            };

            if (window.reuse) {
                // The lane pair that wrapped past zero now supplies pixel
                // 63. All other pairs retain their previous input. On dx=0
                // all pairs refresh, including at a change of source row.
                if (window.refresh) {
                    UNROLL
                    for (u32 j = 0; j < keep; ++j)
                        saved[j] = valid ? ap[2*j] : Half8{};
                }
                Half8 w = *bp;
                UNROLL
                for (u32 j = 0; j < keep; ++j) {
                    publish(saved[j], w);
                    if (j + 1 < keep) w = bp[(j+1)*128];
                    multiply_tile();
                    sync();
                }
            }
            const u32 start = window.reuse ? keep : 0;

            if (start < blocks) {
                Half8 v = ap[2*start], w = bp[128*start];
                #pragma clang loop unroll(disable)
                for (u32 next = start+1; next <= blocks; ++next) {
                    publish(valid ? v : Half8{}, w);
                    if (next < blocks) {
                        v = ap[2*next];
                        w = bp[128*next];
                    }
                    multiply_tile();
                    sync();
                }
            }
        }
#endif
    } else {
        const auto taps = spatial ? p.kh * p.kw : 1u;
        for (u32 tap = 0; tap < taps; ++tap) {
            // Compute the four row origins once per spatial tap. Unsigned
            // coordinate checks mask the top/left halo without a negative index.
            u32 row_index[4];
            UNROLL
            for (u32 i = 0; i < 4; ++i) {
                u32 m = m0 + tid / 8 + 16*i;
                if (spatial) {
                    const u32 x = m % p.ow, plane_row = m / p.ow;
                    const u32 y = plane_row % p.oh, image = plane_row / p.oh;
                    const u32 iy = y*p.sy + tap / p.kw - (p.kh - 1) / 2;
                    const u32 ix = x*p.sx + tap % p.kw - (p.kw - 1) / 2;
                    m = iy < p.h && ix < p.w && m < rows ? (image*p.h+iy)*p.w+ix : ~0u;
                }
                if ((mode == Product::classes || mode == Product::scores) && p.w != p.ow)
                    m = m/p.ow*p.w + m%p.ow;
                row_index[i] = m;
            }
            for (u32 start = 0; start < k2; start += 8) {
                const u32 ai = start + tid % 8, bn = n0 + tid % panel;
                // Issue a whole window of loads before consuming any. Selecting
                // an in-range address even for a masked lane avoids serializing
                // each load and its LDS store behind a divergent branch.
                Pair left[4], right[4];
                UNROLL
                for (u32 i=0; i<4; ++i) {
                    const u32 row = row_index[i];
                    left[i] = a[(row < p.n*p.h*p.w ? row : 0)*k2 + (aligned || ai < k2 ? ai : 0)];
                    const u32 bk = start + tid/panel + (128/panel)*i;
                    right[i] = i < panel/16
                        ? b[(tap*k2 + (aligned || bk < k2 ? bk : 0))*cols + (aligned || bn < cols ? bn : 0)]
                        : Pair{};
                }
                // Keep the loads unconditional even when the compiler can
                // prove that a masked result will not contribute to the dot.
                __asm__ volatile("" : : "v"(left[0]), "v"(left[1]), "v"(left[2]), "v"(left[3]),
                                        "v"(right[0]), "v"(right[1]), "v"(right[2]), "v"(right[3]));
                UNROLL
                for (u32 i=0; i<4; ++i) {
                    const bool valid = (aligned || ai < k2) && (!spatial || row_index[i] != ~0u);
                    at[(tid % 8)*pitch + tid / 8 + 16*i] = valid ? left[i] : Pair{};
                    if (i < panel/16) bt[tid+128*i] = right[i];
                }
                sync();
                multiply_tile();
                sync();
            }
        }
    }
    if (mode == Product::scores) {
        UNROLL
        for (u32 i=0; i<8; ++i) {
            const u32 row = m0 + (tid/16)*4 + i%4 + 32*(i/4);
            if (row < rows)
                score_panel(acc[i], bias, static_cast<GLOBAL ClassPart*>(out), row, n0, cols);
        }
        return;
    }
    if (aligned || (mode != Product::classes && cols%4 == 0)) {
        const auto col = n0 + (tid%x_lanes)*4;
        if (!aligned && col >= cols) return;
        Float2 affine[4];
        UNROLL
        for (u32 j=0; j<4; ++j) affine[j] = bias[col+j];
        UNROLL
        for (u32 i=0; i<row_count; ++i) {
            const auto row = m0 + (tid/x_lanes)*(small ? 2 : 4) + i%4 + 32*(i/4);
            if (row >= rows) continue;
            const auto pos = (row*cols+col)/4;
            const auto prior = !join && skip ? reinterpret_cast<const GLOBAL Half4*>(skip)[pos] : Half4{};
            Half4 result;
            UNROLL
            for (u32 j=0; j<4; ++j)
                result[j] = activate(acc[i][j]*affine[j].x + affine[j].y, p) + static_cast<float>(prior[j]);
            if (transpose) {
                // Preserve the intermediate FP16 rounding between the
                // two stride-two transposes, entirely in shared memory.
                const auto r = row - m0;
                reinterpret_cast<LOCAL Half4*>(scratch)[r*16 + ((r+tid%16)&15)] = result;
            } else if (join) {
                const auto* source = reinterpret_cast<const GLOBAL Half4*>(skip);
                const auto ox = row%p.w, oy = row/p.w%p.h;
                Half4 v = source[pos];
                if (ox+1 < p.w) v = __builtin_elementwise_maxnum(v,source[pos+16]);
                if (oy+1 < p.h) {
                    v = __builtin_elementwise_maxnum(v,source[pos+16*p.w]);
                    if (ox+1 < p.w) v = __builtin_elementwise_maxnum(v,source[pos+16*(p.w+1)]);
                }
                static_cast<GLOBAL Half4*>(out)[pos+row*16] = v;
                static_cast<GLOBAL Half4*>(out)[pos+row*16+16] = result;
            } else static_cast<GLOBAL Half4*>(out)[pos] = result;
        }
        if (transpose) {
            sync();
            // One pair of lanes per 2x2 output. Tiny packs all four
            // subpixels of the first transpose into one 64-column tile.
            const u32 r = tid%64, row = m0 + r, half = tid/64;
            if (row >= rows) return;
            for (u32 phase=0; phase<64; phase+=p.oc) {
                Float2 sum{};
                for (u32 j=0; j<p.oc/4; ++j) {
                    const auto v = reinterpret_cast<LOCAL Half4*>(scratch)[r*16 + ((r+phase/4+j)&15)];
                    const auto f = last_filter[4*j+half], g = last_filter[4*j+half+2];
                    sum.x = __builtin_amdgcn_fdot2(v.s01,f.s01,sum.x,false);
                    sum.y = __builtin_amdgcn_fdot2(v.s01,f.s23,sum.y,false);
                    sum.x = __builtin_amdgcn_fdot2(v.s23,g.s01,sum.x,false);
                    sum.y = __builtin_amdgcn_fdot2(v.s23,g.s23,sum.y,false);
                }
                const auto c = (n0+phase)/p.oc;
                const u32 pixel = (row/p.w*2+c/2)*p.ow + (row%p.w)*2+c%2;
                for (u32 k=0; k<2; ++k) {
                    const auto a = last_affine[2*half+k];
                    sum[k] = logistic(sum[k]*a.x+a.y);
                }
                static_cast<GLOBAL Float2*>(out)[pixel+(pixel/p.ow+half)*p.ow] = sum;
            }
        }
        return;
    }
    UNROLL
    for (u32 j=0; j<4; ++j) {
        const u32 c = n0 + (tid%x_lanes)*4 + j;
        if (c >= cols) continue;
        const Float2 affine = bias[c];
        UNROLL
        for (u32 i=0; i<row_count; ++i) {
            const u32 row = m0 + (tid/x_lanes)*4 + i%4 + 32*(i/4);
            if (row >= rows) continue;
            const u32 dst = row*cols+c;
            float v = activate(acc[i][j]*affine.x + affine.y, p);
            if (skip) v += static_cast<float>(skip[dst]);
            if (mode == Product::classes)
                static_cast<GLOBAL float*>(out)[dst] = v;
            else
                static_cast<GLOBAL Half*>(out)[dst] = v;
        }
    }
}

#define PRODUCT(name, mode) \
    KERNEL void name(const GLOBAL Pair* a, const GLOBAL Pair* b, const GLOBAL Float2* bias, \
                     const GLOBAL Half* skip, GLOBAL void* out, Parameters p) { \
        product<Product::mode>(a,b,bias,skip,out,p); \
    }
PRODUCT(pointwise, pointwise)
#if defined(__GFX11__) || defined(__GFX12__)
// One wave computes a 32x32 square from four 16x16 products. Keep the
// same packed weights and 64x64 dispatch as the RDNA 2 dot-product path.
#if defined(__GFX12__)
using MatrixInput = Half8;
constexpr unsigned fragment_size = 8;
#else
using MatrixInput = Half __attribute__((ext_vector_type(16)));
constexpr unsigned fragment_size = 16;
#endif
KERNEL void dense_pointwise(const GLOBAL Pair* a, const GLOBAL Pair* b, const GLOBAL Float2* bias,
                            const GLOBAL Half* skip, GLOBAL Half* out, Parameters p) {
    const MatrixLane<fragment_size> tile{lane()};
    const u32 first = __builtin_amdgcn_workgroup_id_y()*64 + tile.row_base();
    const u32 rows = p.n*p.h*p.w;
    if (first >= rows) return; // uniform within this wave
    const u32 col = group()*64 + tile.column();
    Float8 accum[2][2] = {};
    for (u32 k=0; k<p.c; k+=16) {
        MatrixInput left[2], right[2];
        const u32 offset = k + tile.input_offset();
        UNROLL
        for (u32 block=0; block<2; ++block) {
            const u32 row = first + tile.input_row(block);
            left[block] = reinterpret_cast<const GLOBAL MatrixInput*>(a)[
                ((row < rows ? row : 0)*p.c + offset)/fragment_size];
            UNROLL
            for (u32 pair=0; pair<fragment_size/2; ++pair) {
                const auto w = b[(offset/2 + pair)*p.oc + col + block*16];
                right[block][2*pair] = w.x;
                right[block][2*pair+1] = w.y;
            }
        }
        UNROLL
        for (u32 i=0; i<2; ++i) {
            UNROLL
            for (u32 j=0; j<2; ++j) {
#if defined(__GFX12__)
                accum[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(left[i], right[j], accum[i][j]);
#else
                accum[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(left[i], right[j], accum[i][j]);
#endif
            }
        }
    }
    UNROLL
    for (u32 j=0; j<2; ++j) {
        const u32 c = col + j*16;
        const Float2 affine = bias[c];
        UNROLL
        for (u32 r=0; r<16; ++r) {
            const u32 row = first + tile.output_row(r);
            if (row >= rows) continue;
            const u32 index = row*p.oc+c;
            const float value = activate(accum[r/8][j][r%8]*affine.x + affine.y, p);
            out[index] = value + (skip ? static_cast<float>(skip[index]) : 0.f);
        }
    }
}
#else
// Each lane updates either an 8x8 or a 4x12 block. Stage 16 reduction
// channels at a time. Alternating two LDS panels lets the next write
// overlap other waves' last reads without an extra barrier. The input
// and filter use the same packed pairs and accumulation order as product().
template<u32 width>
DEVICE void full_panel(const GLOBAL Pair* a, const GLOBAL Pair* b, const GLOBAL Float2* bias,
                       const GLOBAL Half* skip, GLOBAL void* out, Parameters p) {
    static_assert(width == 64 || width == 96 || width == 128);
    constexpr u32 height = width == 64 ? 128 : 64;
    constexpr u32 pitch = height + 4, panel = 8*(pitch+width);
    constexpr u32 lanes = width == 128 ? 16 : 8;
    constexpr u32 nr = width == 96 ? 4 : 8, nc = width/lanes;
    const u32 tid = lane(), m = __builtin_amdgcn_workgroup_id_y()*height;
    const u32 n = width == 96 ? 0 : group()*width;
    const u32 r = tid/lanes, l = tid%lanes, k2 = p.c/2, cols = width == 96 ? 96 : p.oc;
    const u32 off = 4*(tid%2)*pitch + tid/2;
    const auto* ap = reinterpret_cast<const GLOBAL Half8*>(a) + (m+tid/2)*(k2/4) + tid%2;
    const auto* bp = reinterpret_cast<const GLOBAL Half8*>(b) +
                     (width == 96 ? tid : (tid/(width/4))*(cols/4) + n/4 + tid%(width/4));
    Half8 left = *ap, right = *bp;
    // All variants stage 64 input rows and 128 filter vectors. The
    // additional load completes the taller input or the wider filter.
    Half8 extra = width == 64 ? ap[64*(k2/4)] :
                  width == 128 ? bp[cols] : (tid < 64 ? bp[128] : Half8{});
    float sum[nr][nc]{};
    for (u32 base=8, buffer=0; base<=k2; base+=8, buffer^=panel) {
        auto* aa = reinterpret_cast<LOCAL Pair*>(scratch) + buffer;
        auto* bb = aa + 8*pitch;
        aa[off] = left.s01;
        aa[off+pitch] = left.s23;
        aa[off+2*pitch] = left.s45;
        aa[off+3*pitch] = left.s67;
        reinterpret_cast<LOCAL Half8*>(bb)[tid] = right;
        if (width == 128) {
            reinterpret_cast<LOCAL Half8*>(bb)[128+tid] = extra;
        } else if (width == 96) {
            if (tid < 64) reinterpret_cast<LOCAL Half8*>(bb)[128+tid] = extra;
        } else {
            aa[off+64] = extra.s01;
            aa[off+64+pitch] = extra.s23;
            aa[off+64+2*pitch] = extra.s45;
            aa[off+64+3*pitch] = extra.s67;
        }
        sync();
        if (base < k2) {
            left = ap[base/4];
            right = bp[base*(cols/4)];
            if (width == 64) extra = ap[64*(k2/4)+base/4];
            else if (width == 128) extra = bp[base*(cols/4)+cols];
            else if (tid < 64) extra = bp[base*(cols/4)+128];
        }
        UNROLL
        for (u32 k=0; k<8; ++k) {
            const auto* src = reinterpret_cast<LOCAL Half8*>(aa+k*pitch);
            const auto* filter = reinterpret_cast<LOCAL Half8*>(bb+k*width);
            const Half8 x = src[r], y = nr == 4 ? Half8{} : src[r+height/8];
            const Half8 u = filter[l], v = filter[l+lanes], w = nc == 12 ? filter[l+16] : Half8{};
            const Pair lhs[]{x.s01,x.s23,x.s45,x.s67,y.s01,y.s23,y.s45,y.s67};
            const Pair rhs[]{u.s01,u.s23,u.s45,u.s67,v.s01,v.s23,v.s45,v.s67,w.s01,w.s23,w.s45,w.s67};
            UNROLL
            for (u32 i=0; i<nr; ++i) {
                UNROLL
                for (u32 j=0; j<nc; ++j)
                    sum[i][j] = __builtin_amdgcn_fdot2(lhs[i], rhs[j], sum[i][j], false);
            }
        }
    }
    UNROLL
    for (u32 part=0; part<nc/4; ++part) {
        const auto col = n + 4*l + part*4*lanes;
        Float2 affine[4];
        UNROLL
        for (u32 j=0; j<4; ++j) affine[j] = bias[col+j];
        UNROLL
        for (u32 i=0; i<nr; ++i) {
            const auto row = m + 4*r + i%4 + (height/2)*(i/4);
            const auto pos = (row*cols+col)/4;
            const auto prior = skip ? reinterpret_cast<const GLOBAL Half4*>(skip)[pos] : Half4{};
            Half4 result;
            UNROLL
            for (u32 j=0; j<4; ++j)
                result[j] = activate(sum[i][4*part+j]*affine[j].x + affine[j].y, p) + static_cast<float>(prior[j]);
            static_cast<GLOBAL Half4*>(out)[pos] = result;
        }
    }
}

KERNEL void dense_pointwise(const GLOBAL Pair* a, const GLOBAL Pair* b, const GLOBAL Float2* bias,
                            const GLOBAL Half* skip, GLOBAL void* out, Parameters p) {
    if (wide_panel(p.n*p.h*p.w, p.c, p.oc))
        return full_panel<128>(a, b, bias, skip, out, p);
    if (p.oc == 96) {
        // A narrow tail requires the general pointwise kernel. A malformed
        // grid must never write a full 96-column panel beyond that tail.
        if (__builtin_amdgcn_workgroup_id_y() < p.n*p.h*p.w/64)
            full_panel<96>(a, b, bias, skip, out, p);
        return;
    }
    if (__builtin_amdgcn_workgroup_id_y() < tall_tiles(p.n*p.h*p.w, p.c))
        return full_panel<64>(a, b, bias, skip, out, p);
    product<Product::dense>(a, b, bias, skip, out, p);
}
#endif
// Small's 24- and 48-channel spatial layers use a 24-channel K slice.
// Each lane covers four pixels and three pairs of output channels.
template <u32 channels, u32 cols, u32 side, u32 stride>
DEVICE void packed_stem(const GLOBAL Pair* a, const GLOBAL Pair* b, const GLOBAL Float2* bias, GLOBAL void* out,
                        Parameters p) {
    constexpr u32 lanes = cols / 6, rows = packed_stem_rows(cols), pitch = rows + 4;
    constexpr u32 span = packed_stem_window(cols), chunks = channels / 24;
    static_assert(rows * lanes == 128 * 4 && channels % 24 == 0);
    constexpr u32 input_loads = (rows * 3 + 127) / 128, weight_loads = (cols * 3 + 127) / 128;
    const u32 tid = lane(), base = group() * rows, first = tid / lanes * 4;
    auto* input = reinterpret_cast<const GLOBAL Half8*>(a);
    auto* weights = reinterpret_cast<const GLOBAL Half8*>(b);
    float acc[4][6]{};
    const auto fetch = [&](u32 lane_id, u32 tap, u32 part) {
        const u32 m = base + lane_id / 3;
        const u32 px = m % p.ow, line = m / p.ow, x = px * stride + tap % side - (side - 1) / 2;
        const u32 y = (line % p.oh) * stride + tap / side - (side - 1) / 2;
        const u32 pos = (line / p.oh * p.h + y) * p.w + x;
        const bool valid = m < p.n * p.oh * p.ow && x < p.w && y < p.h;
        Half8 val = input[(valid ? pos : 0) * (channels / 8) + part * 3 + lane_id % 3];
        return valid ? val : Half8{};
    };
    const auto put = [&](LOCAL Pair* dst, u32 lane_id, Half8 v) {
        const u32 i = lane_id / 3 + (lane_id % 3) * 4 * pitch;
        dst[i] = v.s01;
        dst[i + pitch] = v.s23;
        dst[i + 2 * pitch] = v.s45;
        dst[i + 3 * pitch] = v.s67;
    };
#pragma clang loop unroll(disable)
    for (u32 j = 0; j < side * side * chunks; ++j) {
        auto* x = reinterpret_cast<LOCAL Pair*>(scratch) + span * (j % 2);
        auto* f = x + 12 * pitch;
        // One vector holds eight channels. The output dimension
        // selects 64 or 128 rows, with a partial final transfer.
        Half8 left[input_loads]{}, right[weight_loads]{};
        UNROLL
        for (u32 t = 0; t < input_loads; ++t) {
            const u32 q = tid + 128 * t;
            if (q < rows * 3) left[t] = fetch(q, j / chunks, j % chunks);
        }
        UNROLL
        for (u32 t = 0; t < weight_loads; ++t) {
            const u32 q = tid + 128 * t;
            if (q < cols * 3) right[t] = weights[j * cols * 3 + q];
        }
        UNROLL
        for (u32 t = 0; t < input_loads; ++t) {
            const u32 q = tid + 128 * t;
            if (q < rows * 3) put(x, q, left[t]);
        }
        UNROLL
        for (u32 t = 0; t < weight_loads; ++t) {
            const u32 q = tid + 128 * t;
            if (q < cols * 3) reinterpret_cast<LOCAL Half8*>(f)[q] = right[t];
        }
        sync();
        UNROLL
        for (u32 k = 0; k < 12; ++k) {
            const Half8 v = *reinterpret_cast<LOCAL Half8*>(x + k * pitch + first);
            const Pair lhs[] = {v.s01, v.s23, v.s45, v.s67};
            UNROLL
            for (u32 t = 0; t < 3; ++t) {
                const Half4 rhs = reinterpret_cast<LOCAL Half4*>(f + k * cols)[tid % lanes + t * lanes];
                UNROLL
                for (u32 i = 0; i < 4; ++i) {
                    acc[i][2 * t] = __builtin_amdgcn_fdot2(lhs[i], rhs.s01, acc[i][2 * t], false);
                    acc[i][2 * t + 1] = __builtin_amdgcn_fdot2(lhs[i], rhs.s23, acc[i][2 * t + 1], false);
                }
            }
        }
    }
    UNROLL
    for (u32 t = 0; t < 3; ++t) {
        const auto col = tid % lanes + t * lanes;
        const auto u = bias[2 * col], v = bias[2 * col + 1];
        UNROLL
        for (u32 i = 0; i < 4; ++i) {
            const auto row = base + first + i;
            if (row < p.n * p.oh * p.ow) {
                const float p0 = maximum(acc[i][t * 2] * u.x + u.y, 0.f);
                const float p1 = maximum(acc[i][t * 2 + 1] * v.x + v.y, 0.f);
                static_cast<GLOBAL Pair*>(out)[row * (cols / 2) + col] =
                    Pair{static_cast<Half>(p0), static_cast<Half>(p1)};
            }
        }
    }
}

KERNEL void convolve(const GLOBAL Pair* a, const GLOBAL Pair* b, const GLOBAL Float2* bias, const GLOBAL Half* skip,
                     GLOBAL void* out, Parameters p) {
#if !defined(__GFX11__) && !defined(__GFX12__)
    if (!skip && packed_stem_shape(p)) {
        if (p.oc == 24) return packed_stem<48, 24, 2, 1>(a, b, bias, out, p);
        if (p.c == 24) return packed_stem<24, 48, 2, 1>(a, b, bias, out, p);
        return packed_stem<96, 48, 3, 2>(a, b, bias, out, p);
    }
#endif
    product<Product::spatial>(a, b, bias, skip, out, p);
}

PRODUCT(convolve16, spatial16)

KERNEL void convolve32(const GLOBAL Pair* a, const GLOBAL Pair* b, const GLOBAL Float2* bias,
                       const GLOBAL Half* skip, GLOBAL void* out, Parameters p) {
#if !defined(__GFX11__) && !defined(__GFX12__)
    if (horizontal_strip(p)) {
        const u32 tid = lane(), m0 = group() * spatial_rows;
        auto* at = reinterpret_cast<LOCAL Pair*>(scratch);
        float acc[8][4]{};

        constexpr u32 strip = spatial_pitch;
        const u32 halo = p.kh - 1, radius = halo / 2;
        const u32 first = m0 / p.w, x0 = m0 % p.w, y0 = first % p.h;
        // The flattened output block covers at most three rows. Insert a
        // complete halo at each break so no horizontal read can wrap.
        const auto breaks = [&](u32 x) -> u32 { return (x >= p.w) + (x >= 2 * p.w); };
        const u32 count = spatial_rows + (breaks(x0 + spatial_rows - 1) + 1) * halo;
        const u32 q = (tid / 8) * 8;
        const u32 origin = q + breaks(x0 + q) * halo;
        const auto* input = reinterpret_cast<const GLOBAL Half8*>(a);
        const auto* filter = reinterpret_cast<const GLOBAL Half8*>(b);
        auto* weights = reinterpret_cast<LOCAL Half8*>(at + 16 * strip);
        // Store 16 planes of channel pairs. Four neighboring lanes load
        // all 32 channels of a pixel, then share them across taps.
        const auto fetch = [&](u32 j, u32 dy) -> Half8 {
            const u32 u = x0 + j, width = p.w + halo;
            const u32 jump = (u >= width) + (u >= 2 * width);
            const u32 line = first + jump;
            const u32 x = u - jump * width - radius;
            const u32 y = y0 + jump >= p.h ? y0 + jump - p.h : y0 + jump;
            const u32 iy = y + dy - radius;
            if (line >= p.n * p.h || x >= p.w || iy >= p.h) return Half8{};
            return input[((line - y + iy) * p.w + x) * 4 + tid % 4];
        };
        const auto put = [&](u32 j, Half8 v) {
            const u32 off = 4 * (tid % 4) * strip + j;
            at[off] = v.s01;
            at[off + strip] = v.s23;
            at[off + 2 * strip] = v.s45;
            at[off + 3 * strip] = v.s67;
        };
        const u32 offset = tid / 4;
        u32 tap = 0;
        Half8 next = filter[tid];
#pragma clang loop unroll(disable)
        for (u32 dy = 0; dy < p.kh; ++dy) {
            const Half8 lo = fetch(offset, dy), hi = fetch(offset + 32, dy);
            const Half8 third = fetch(offset + 64, dy), last = fetch(offset + 96, dy);
            const u32 tail = offset + spatial_rows;
            const Half8 extra = tail < count ? fetch(tail, dy) : Half8{};
            put(offset, lo);
            put(offset + 32, hi);
            put(offset + 64, third);
            put(offset + 96, last);
            if (tail < count) put(tail, extra);
#pragma clang loop unroll(disable)
            for (u32 dx = 0; dx < p.kw; ++dx, ++tap) {
                auto* w = weights + (tap & 1u) * 128;
                w[tid] = next;
                sync();
                if (tap + 1 < p.kh * p.kw) next = filter[(tap + 1) * 128 + tid];
                UNROLL
                for (u32 k = 0; k < 16; ++k) {
                    // dx is in 4-byte pairs. Do not assume a vector-aligned
                    // input address for shifted columns.
                    const auto* src = at + k * strip + origin + dx;
                    const Half8 v = w[k * 8 + tid % 8];
                    const Pair rhs[] = {v.s01, v.s23, v.s45, v.s67};
                    UNROLL
                    for (u32 i = 0; i < 8; ++i) {
                        const Pair value = src[i];
                        UNROLL
                        for (u32 c = 0; c < 4; ++c)
                            acc[i][c] = __builtin_amdgcn_fdot2(value, rhs[c], acc[i][c], false);
                    }
                }
            }
            sync();
        }

        const u32 col = tid % 8 * 4;
        Float2 affine[4];
        UNROLL
        for (u32 j = 0; j < 4; j++) affine[j] = bias[col + j];
        UNROLL
        for (u32 i = 0; i < 8; i++) {
            const u32 row = m0 + q + i;
            if (row >= p.n * p.h * p.w) continue;
            const auto pos = (row * 32 + col) / 4;
            const auto prior = skip ? reinterpret_cast<const GLOBAL Half4*>(skip)[pos] : Half4{};
            Half4 result;
            UNROLL
            for (u32 j = 0; j < 4; j++)
                result[j] = activate(acc[i][j] * affine[j].x + affine[j].y, p) + static_cast<float>(prior[j]);
            static_cast<GLOBAL Half4*>(out)[pos] = result;
        }
        return;
    }
#endif
    product<Product::spatial32>(a, b, bias, skip, out, p);
}

PRODUCT(convolve64, spatial64)
PRODUCT(stem_join, join)
KERNEL void heatmap(const GLOBAL Pair* x, const GLOBAL Pair* weights, const GLOBAL Float2* bias,
                    const GLOBAL Half4* filter, const GLOBAL Float2* affine, GLOBAL Float2* output, Parameters p) {
    product<Product::transpose>(x,weights,bias,nullptr,output,p,filter,affine);
}
PRODUCT(classifier, classes)
PRODUCT(class_scores, scores)

// Rescale each range to the maximum across the entire class row. As in
// TensorRT's class plugin, ties go to the lowest ID and any nonfinite logit
// makes the final posterior invalid, so the decoder will reject the row.
KERNEL void merge_scores(const GLOBAL ClassPart* parts, GLOBAL ClassScore* out, Parameters p) {
    const u32 count = (p.oc+63)/64, start = group()*count;
    float peak = -__builtin_inff();
    for (u32 i=lane(); i<count; i+=128) peak = maximum(peak, parts[start+i].peak);
    peak = reduce<true>(peak);
    u32 id = p.oc;
    float mass = 0.f;
    for (u32 i=lane(); i<count; i+=128) {
        ClassPart v = parts[start+i];
        mass += v.sum * exponential(v.peak - peak);
        if (v.peak == peak && v.id < id) id = v.id;
    }
    id = static_cast<u32>(-reduce<true>(-static_cast<float>(id)));
    const float probability = __builtin_amdgcn_rcpf(reduce(mass));
    if (!lane()) {
        const float space = exponential(parts[start+count-1].space - peak)*probability;
        out[group()] = {id, probability, space};
    }
}

// Short spatial filters in the Tiny stem and head use 8 or 16 channels.
// Each lane computes one pixel. The wave reads the same small weight panel.
template<u32 channels>
DEVICE void small_spatial(const GLOBAL Half4* x, const __attribute__((address_space(4))) Half8* weights,
                          const GLOBAL Float2* affine, GLOBAL Half4* out, Parameters p) {
    const u32 row = item();
    if (row >= p.n*p.oh*p.ow) return;
    const u32 ox = row%p.ow, oy = row/p.ow%p.oh, image = row/(p.oh*p.ow);
    constexpr u32 sets = channels/4;
    Float4 acc[sets] = {};
    for (u32 tap=0; tap<p.kh*p.kw; ++tap) {
        const u32 ix = ox*p.sx + tap%p.kw - (p.kw-1)/2;
        const u32 iy = oy*p.sy + tap/p.kw - (p.kh-1)/2;
        if (ix >= p.w || iy >= p.h) continue;
        const u32 base = ((image*p.h+iy)*p.w+ix)*(p.c/4);
        for (u32 k=0; k<p.c/4; ++k) {
            const auto v = x[base+k];
            const Pair pair[] = {v.s01, v.s23};
            UNROLL
            for (u32 i=0; i<2; ++i) {
                UNROLL
                for (u32 j=0; j<sets; ++j) {
                    const auto w = weights[(tap*(p.c/2)+2*k+i)*sets+j];
                    acc[j][0] = __builtin_amdgcn_fdot2(pair[i], w.s01, acc[j][0], false);
                    acc[j][1] = __builtin_amdgcn_fdot2(pair[i], w.s23, acc[j][1], false);
                    acc[j][2] = __builtin_amdgcn_fdot2(pair[i], w.s45, acc[j][2], false);
                    acc[j][3] = __builtin_amdgcn_fdot2(pair[i], w.s67, acc[j][3], false);
                }
            }
        }
    }
    UNROLL
    for (u32 j=0; j<sets; ++j) {
        UNROLL
        for (u32 i=0; i<4; ++i) {
            const auto a = affine[4*j+i];
            acc[j][i] = maximum(acc[j][i]*a.x+a.y, 0.f);
        }
        out[row*sets+j] = __builtin_convertvector(acc[j], Half4);
    }
}

KERNEL void narrow(const GLOBAL Half4* x, const __attribute__((address_space(4))) Half8* weights,
                   const GLOBAL Float2* bias, GLOBAL Half4* out, Parameters p) {
    if (p.oc == 8) small_spatial<8>(x, weights, bias, out, p);
    else small_spatial<16>(x, weights, bias, out, p);
}

KERNEL void depthwise(const GLOBAL Half* x, const GLOBAL Half* weights, const GLOBAL Float2* bias,
                      const GLOBAL Half* skip, GLOBAL Half* out, Parameters p) {
    const u32 i = item();
    if (i >= p.n*p.oh*p.ow*p.c) return;
    const u32 channel = i % p.c, pixel = i / p.c;
    const u32 ox = pixel % p.ow, oy = (pixel / p.ow) % p.oh;
    const u32 image = pixel / (p.ow*p.oh);
    const Float2 a = bias[channel];
    float sum = 0;
    for (u32 dy=0; dy<p.kh; ++dy) {
        const u32 iy = oy*p.sy + dy - p.kh/2;
        if (iy >= p.h) continue;
        for (u32 dx=0; dx<p.kw; ++dx) {
            const u32 ix = ox*p.sx + dx - p.kw/2;
            if (ix < p.w)
                sum += static_cast<float>(x[((image*p.h+iy)*p.w+ix)*p.c+channel]) *
                       static_cast<float>(weights[(dy*p.kw+dx)*p.c+channel]);
        }
    }
    const float result = activate(sum*a.x + a.y, p);
    out[i] = result + (skip ? static_cast<float>(skip[i]) : 0.f);
}

// A lane filters four channels over adjacent output positions. Slide the
// input row through registers so repeated taps do not reread the same pixel.
// Keep the original dy,dx accumulation order, including on the border.
template<u32 side>
DEVICE void strip(const GLOBAL Half4* x, const GLOBAL Half4* filter, const GLOBAL Float2* bias,
                  GLOBAL Half4* out, Parameters p) {
    constexpr u32 span = strip_width(side);
    const u32 i = item(), packs = p.c/4, strips = (p.w+span-1)/span;
    if (i >= p.n*p.h*strips*packs) return;
    const u32 channel = i%packs, r = i/packs, start = r%strips*span;
    const u32 line = r/strips, y = line%p.h;
    Float4 sum[span] = {};
    #pragma clang loop unroll(disable)
    for (u32 dy=0; dy<side; ++dy) {
        const u32 iy = y+dy-side/2;
        if (iy >= p.h) continue;
        const u32 base = ((line+dy-side/2)*p.w)*packs+channel;
        Half4 pixels[side+span-1], weights[side];
        if (start >= side/2 && start+span+side/2 <= p.w) {
            const auto* q = x+base+(start-side/2)*packs;
            UNROLL
            for (u32 k=0; k<side+span-1; ++k) pixels[k] = q[k*packs];
        } else {
            UNROLL
            for (u32 k=0; k<side+span-1; ++k) {
                const u32 ix = start+k-side/2;
                pixels[k] = ix < p.w ? x[base+ix*packs] : Half4{};
            }
        }
        UNROLL
        for (u32 k=0; k<side; ++k)
            weights[k] = filter[(dy*side+k)*packs+channel];
        UNROLL
        for (u32 k=0; k<side; ++k) {
            const auto w = __builtin_convertvector(weights[k], Float4);
            UNROLL
            for (u32 j=0; j<span; ++j)
                sum[j] += w * __builtin_convertvector(pixels[k+j], Float4);
        }
    }
    Float4 gain, offset;
    UNROLL
    for (u32 k=0; k<4; ++k) {
        const auto a = bias[4*channel+k];
        gain[k] = a.x;
        offset[k] = a.y;
    }
    UNROLL
    for (u32 j=0; j<span; ++j)
        if (start+j < p.w) {
            // Keep the half conversion in the same place on full and
            // masked stores. Sinking it into the tail changes FMA rounding.
            Half4 result = __builtin_convertvector(sum[j]*gain+offset, Half4);
            __asm__ volatile("" : "+v"(result));
            out[(line*p.w+start+j)*packs+channel] = result;
        }
}

KERNEL void filter_strip(const GLOBAL Half4* x, const GLOBAL Half4* filter, const GLOBAL Float2* bias,
                         GLOBAL Half4* out, Parameters p) {
    if (p.kh == 9) strip<9>(x, filter, bias, out, p);
    else if (p.kh == 5) strip<5>(x, filter, bias, out, p);
    else strip<3>(x, filter, bias, out, p);
}

KERNEL void max_concat(const GLOBAL Half8* x, const GLOBAL Half8* branch, GLOBAL Half8* out, Parameters p) {
    const u32 i = item(), plane = p.h*p.w;
    p.c /= 8;
    p.oc /= 8;
    if (i >= p.n*plane*p.c) return;
    const u32 row = i/p.c, ox = row%p.w, oy = (row/p.w)%p.h;
    const u32 dest = row*p.oc + i%p.c;
    Half8 v = x[i];
    if (ox + 1 < p.w) v = __builtin_elementwise_maxnum(v, x[i+p.c]);
    if (oy + 1 < p.h) {
        v = __builtin_elementwise_maxnum(v, x[i+p.w*p.c]);
        if (ox + 1 < p.w) v = __builtin_elementwise_maxnum(v, x[i+(p.w+1)*p.c]);
    }
    out[dest] = v;
    out[dest+p.c] = branch[i];
}

template<bool restore>
DEVICE void mean_impl(const GLOBAL Half4* x, GLOBAL Half4* out, Margins cut, Parameters p) {
    const u32 full_width = restore ? padding::full/4 : p.w;
    // Four lanes cover adjacent channels of one pixel. Each one accumulates
    // four partials so the 128-way tree still sums in the same order.
    const u32 plane = p.h*full_width, packs = p.c/4, tid = lane();
    const u32 col = group()*4 + tid%4;
    // Small has 24 channels. Inactive lanes must still reach every barrier.
    const u32 bounded = col < p.n*packs ? col : 0;
    const u32 base = (bounded/packs)*p.h*p.w*packs + bounded%packs;
    const auto position = [&](u32 pixel) {
        if (restore)
            pixel = pixel/256*p.w + padding::source(pixel%256, p.w, 256, padding::gate_edge);
        return base + pixel*packs;
    };
    Float4 sum[4] = {};
    u32 i = tid/4;
    for (; i+96 < plane; i+=128) {
        UNROLL
        for (u32 k=0; k<4; ++k)
            sum[k] += __builtin_convertvector(x[position(i+32*k)], Float4);
    }
    UNROLL
    for (u32 k=0; k<4; ++k)
        if (i+32*k < plane)
            sum[k] += __builtin_convertvector(x[position(i+32*k)], Float4);
    auto* shared = reinterpret_cast<LOCAL Float4*>(scratch);
    sum[0] = (sum[0]+sum[2]) + (sum[1]+sum[3]);
    float cells = static_cast<float>(plane);
    if (!restore && (cut.left | cut.top | cut.right | cut.bottom)) {
        // Every cell that the tile left out repeats a blank row, a blank
        // column, or both. First the four sides, then the four corners.
        const u32 xs[2] = {cut.column, p.w-1-cut.column}, ys[2] = {cut.row, p.h-1-cut.row};
        const float wide[2] = {static_cast<float>(cut.left), static_cast<float>(cut.right)};
        const float high[2] = {static_cast<float>(cut.top), static_cast<float>(cut.bottom)};
        const u32 sides = 2*(p.h+p.w);
        for (i = tid/4; i < sides+4; i+=32) {
            u32 row, column;
            float weight;
            if (i < 2*p.h) {
                row = i%p.h; column = xs[i/p.h]; weight = wide[i/p.h];
            } else if (i < sides) {
                const u32 k = i-2*p.h;
                row = ys[k/p.w]; column = k%p.w; weight = high[k/p.w];
            } else {
                const u32 k = i-sides;
                row = ys[k/2]; column = xs[k%2]; weight = high[k/2]*wide[k%2];
            }
            sum[0] += __builtin_convertvector(x[base+(row*p.w+column)*packs], Float4)*weight;
        }
        cells = static_cast<float>((p.h+cut.top+cut.bottom)*(p.w+cut.left+cut.right));
    }
    shared[tid] = sum[0];
    sync();
    UNROLL
    for (u32 step=64; step>=4; step/=2) {
        if (tid < step) shared[tid] += shared[tid+step];
        sync();
    }
    if (tid < 4 && col < p.n*packs) out[col] = __builtin_convertvector(shared[tid]/cells, Half4);
}

KERNEL void channel_mean(const GLOBAL Half4* x, GLOBAL Half4* out, u32 full_width, Margins cut, Parameters p) {
    if (p.w == full_width) mean_impl<false>(x, out, cut, p);
    else mean_impl<true>(x, out, cut, p);
}

KERNEL void scale(const GLOBAL Half8* x, const GLOBAL Half8* gates, GLOBAL Half8* out, Parameters p) {
    p.c /= 8;
    const u32 i = item(), plane = p.h*p.w;
    if (i >= p.n*plane*p.c) return;
    const u32 g = i/(plane*p.c)*p.c + i%p.c;
    const Float8 gain = p.factor + __builtin_convertvector(gates[g], Float8);
    out[i] = __builtin_convertvector(__builtin_convertvector(x[i], Float8)*gain, Half8);
}

KERNEL void residual(const GLOBAL Half* x, const GLOBAL Half* y, GLOBAL Half* out, Parameters p) {
    const u32 i = item();
    if (i < p.n*p.h*p.w*p.c) out[i] = static_cast<float>(x[i]) + static_cast<float>(y[i]);
}

KERNEL void up_add(const GLOBAL Half8* x, const GLOBAL Half8* y, GLOBAL Half8* out, Parameters p) {
    p.c /= 8;
    const u32 i = item();
    if (i >= p.n*p.oh*p.ow*p.c) return;
    const u32 row = i/p.c, small = (row/p.ow/2)*p.w + row%p.ow/2;
    out[i] = x[small*p.c+i%p.c] + y[i];
}

// Pre-project each low-resolution level into nine tap tables. Each
// projected vector is reused for 4, 16 or 64 full-resolution pixels.
// Keep the coarse partial sums in FP32 before final affine / activation.
template <bool project>
DEVICE void pyramid_part(const GLOBAL Half8* a, const GLOBAL Half8* b, const GLOBAL Half8* c, const GLOBAL Half8* d,
                         GLOBAL Float4* table, const GLOBAL Half8* weights, const GLOBAL Float2* bias,
                         GLOBAL Half4* out, Parameters p) {
    constexpr u32 pitch = pyramid_pitch, span = pyramid_panel;
    const u32 tid = lane(), channel = tid % 16, pixel = tid / 2;
    const u32 total = p.n * p.h * p.w, large = total / 4, medium = total / 16, small = total / 64;
    const u32 phase = __builtin_amdgcn_workgroup_id_y();
    const u32 g = group(), ga = pyramid_groups(large), gb = pyramid_groups(medium);
    // Coarse tiles cannot straddle levels. Pack the largest first,
    // using the matching 64-channel slice of the original 3x3 weights.
    const u32 region = g < ga ? 0 : g < ga + gb ? 1 : 2;
    const auto* selected = region == 0 ? c : region == 1 ? b : a;
    const u32 base = region == 0 ? 0 : region == 1 ? large : large + medium;
    const u32 end = base + (region == 0 ? large : region == 1 ? medium : small);
    const u32 slot = project ? base + 64 * (g - (region == 0 ? 0 : region == 1 ? ga : ga + gb)) : 64 * g;
    const u32 row = slot + pixel, index = row - base;
    const u32 scale = project ? 2 - region : 3;
    const auto* input = project ? selected : d;
    const u32 entries = pyramid_entries(total);
    const u32 off = (tid % 2) * 4 * pitch + pixel;
    float sum[8][4]{};
    const u32 x = row % p.w, y = row / p.w, sy = y % p.h;
    const u32 taps = project ? 1 : 9;
#pragma clang loop unroll(disable)
    for (u32 k = 0; k < taps; ++k) {
        const u32 tap = project ? phase : k;
        const u32 ix = x + tap % 3 - 1, iy = sy + tap / 3 - 1;
        const bool valid = project ? row < end : ix < p.w && iy < p.h && row < total;
        const u32 pos = project ? index : (y + tap / 3 - 1) * p.w + ix;
        auto* src = input + (valid ? pos : 0) * 8 + tid % 2;
        auto* filter = weights + (tap * 4 + scale) * 512 + tid;
// Unrolling all four panels here spills the accumulators.
#pragma clang loop unroll(disable)
        for (u32 z = 0; z < 4; ++z) {
            Half8 v = src[z * 2];
            Half8 w = filter[z * 128];
            auto* left = reinterpret_cast<LOCAL Pair*>(scratch) + span * (z % 2);
            auto* right = reinterpret_cast<LOCAL Half8*>(left + 8 * pitch);
            if (!valid) v = Half8{};
            left[off] = v.s01;
            left[off + pitch] = v.s23;
            left[off + 2 * pitch] = v.s45;
            left[off + 3 * pitch] = v.s67;
            right[tid] = w;
            sync();
            UNROLL
            for (u32 j = 0; j < 8; ++j) {
                const auto* cols = reinterpret_cast<LOCAL Half8*>(left + j * pitch);
                const Half8 u = cols[tid / 16], v2 = cols[tid / 16 + 8], t = right[j * 16 + channel];
                const Pair lhs[] = {u.s01, u.s23, u.s45, u.s67, v2.s01, v2.s23, v2.s45, v2.s67};
                const Pair rhs[] = {t.s01, t.s23, t.s45, t.s67};
                UNROLL
                for (u32 i = 0; i < 8; ++i) {
                    UNROLL
                    for (u32 j2 = 0; j2 < 4; ++j2)
                        sum[i][j2] = __builtin_amdgcn_fdot2(lhs[i], rhs[j2], sum[i][j2], false);
                }
            }
        }
    }
    Float4 gain{}, offset{};
    if (!project) {
        UNROLL
        for (u32 j = 0; j < 4; ++j) {
            auto f = bias[channel * 4 + j];
            gain[j] = f.x;
            offset[j] = f.y;
        }
    }
    UNROLL
    for (u32 i = 0; i < 8; ++i) {
        const u32 m = slot + 4 * (tid / 16) + i % 4 + 32 * (i / 4);
        Float4 v{sum[i][0], sum[i][1], sum[i][2], sum[i][3]};
        if (project) {
            if (m < end) table[(phase * entries + m) * 16 + channel] = v;
        } else if (m < total) {
            // Test the local y coordinate before looking up a neighbour.
            // Absolute y then selects the right image in each level.
            const u32 xx = m % p.w, yy = m / p.w;
            Float4 prior{};
#pragma clang loop unroll(disable)
            for (u32 j = 0; j < 9; ++j) {
                const u32 u = xx + j % 3 - 1, v0 = yy + j / 3 - 1;
                const bool inside = u < p.w && yy % p.h + j / 3 - 1 < p.h;
                const u32 t0 = inside ? u : 0, t1 = inside ? v0 : 0;
                const auto* q = table + 16 * j * entries + channel;
                auto get = [&](u32 shift, u32 level) {
                    return q[16 * (level + (t1 >> shift) * (p.w >> shift) + (t0 >> shift))];
                };
                const Float4 z = get(3, large + medium) + get(2, large) + get(1, 0);
                if (inside) prior += z;
            }
            v = (v + prior) * gain + offset;
            out[m * 16 + channel] = __builtin_convertvector(__builtin_elementwise_maxnum(v, Float4{}), Half4);
        }
    }
}

// The original concatenation remains available to the smaller detector.
// The two Medium passes use the same stream and disjoint destinations.
KERNEL void pyramid(const GLOBAL Half8* a, const GLOBAL Half8* b, const GLOBAL Half8* c, const GLOBAL Half8* d,
                    GLOBAL Half8* out, const GLOBAL Half8* weights, const GLOBAL Float2* bias, GLOBAL Half4* dest,
                    Parameters p) {
    if (weights) {
        auto* table = reinterpret_cast<GLOBAL Float4*>(out);
        if (!dest) return pyramid_part<true>(a, b, c, d, table, weights, bias, dest, p);
        return pyramid_part<false>(a, b, c, d, table, weights, bias, dest, p);
    }
    p.c /= 8;
    p.oc /= 8;
    const u32 i = item();
    if (i >= p.n * p.oh * p.ow * p.c) return;
    const u32 row = i / p.c, y = row / p.ow, x = row % p.ow, ch = i % p.c;
    const u32 o = row * p.oc + ch;
    out[o] = a[(y / 8 * (p.ow / 8) + x / 8) * p.c + ch];
    out[o + p.c] = b[(y / 4 * (p.ow / 4) + x / 4) * p.c + ch];
    out[o + 2 * p.c] = c[(y / 2 * (p.ow / 2) + x / 2) * p.c + ch];
    out[o + 3 * p.c] = d[i];
}

KERNEL void pool(const GLOBAL Half* x, GLOBAL Half* out, Parameters p) {
    const u32 i = item();
    if (i >= p.n*p.ow*p.c) return;
    const u32 col = i/p.c%p.ow;
    const u32 src = p.w == 2*p.ow ? col : padding::source(col, p.w/2, p.ow, padding::pool_edge);
    const u32 offset = (i/p.c/p.ow*3*p.w + src*2)*p.c + i%p.c;
    float sum = 0;
    UNROLL
    for (u32 y=0; y<3; ++y) {
        const u32 base = offset + y*p.w*p.c;
        sum += static_cast<float>(x[base]) + static_cast<float>(x[base+p.c]);
    }
    out[i] = sum * (1.f / 6.f);
}

KERNEL void normalize(const GLOBAL Half* x, const GLOBAL Float2* affine, GLOBAL Half* out, Parameters p) {
    const u32 base = group() * p.c;
    float sum = 0;
    for (u32 k=lane(); k<p.c; k+=128) sum += static_cast<float>(x[base+k]);
    const float mean = reduce(sum) / static_cast<float>(p.c);
    sum = 0;
    for (u32 k=lane(); k<p.c; k+=128) {
        const float d = static_cast<float>(x[base+k])-mean;
        sum += d*d;
    }
    const float factor = __builtin_amdgcn_rsqf(reduce(sum) / static_cast<float>(p.c) + p.factor);
    for (u32 k=lane(); k<p.c; k+=128) {
        const Float2 a = affine[k];
        out[base+k] = (static_cast<float>(x[base+k])-mean)*factor*a.x + a.y;
    }
}

// Match reduce()'s 64,32,16,8,4,2,1 order. Each lane holds eight
// timesteps spaced 16 apart, so only the last four steps cross lanes.
template<bool Max>
DEVICE float attention_reduce(const float (&values)[8]) {
    float part[4];
    UNROLL
    for (u32 i=0; i<4; ++i)
        part[i] = Max ? maximum(values[i], values[i+4]) : values[i] + values[i+4];
    UNROLL
    for (u32 step=2; step; step/=2) {
        UNROLL
        for (u32 i=0; i<step; ++i)
            part[i] = Max ? maximum(part[i], part[i+step]) : part[i] + part[i+step];
    }
    return exchange(fold_row<Max>(part[0]), 0);
}

template<u32 width>
DEVICE void eight_queries(const GLOBAL Half* qkv, GLOBAL Half* out, Parameters p) {
    constexpr u32 pitch = attention_pitch(width);
    constexpr u32 channels = width*8;
    const u32 row = lane()/16, col = lane()%16;
    const u32 step = group()/8*8 + row, head = group()%8;
    const u32 q = step*(3*channels) + head*width;
    const u32 base = (step/128)*128*(3*channels) + head*width;
    auto* weights = scratch + 128*pitch;
    // The odd stride spreads consecutive keys over distinct LDS banks.
    // Never read across the odd-width head of the Small recognizer.
    const auto stage = [&](u32 offset) {
        UNROLL
        for (u32 i=0; i<128; i+=8) {
            const u32 k = i + row;
            UNROLL
            for (u32 c=0; c<width; c+=16) {
                if (c+col < width)
                    scratch[k*pitch+c+col] = static_cast<float>(qkv[base+k*(3*channels)+offset+c+col]);
            }
        }
    };
    stage(channels);
    sync();
    float dot[8]{};
    UNROLL
    for (u32 k=0; k<width; ++k) {
        const float x = static_cast<float>(qkv[q+k]);
        UNROLL
        for (u32 i=0; i<8; ++i) dot[i] += x*scratch[(i*16+col)*pitch+k];
    }
    sync();
    stage(2*channels); // reuse the keys' space for values
    UNROLL
    for (u32 i=0; i<8; ++i) {
        dot[i] *= p.factor;
        // Use the same rounded logit for the peak and subtraction. Without
        // this register boundary the compiler can contract only the latter.
        __asm__ volatile("" : "+v"(dot[i]));
    }
    const float peak = attention_reduce<true>(dot);
    UNROLL
    for (u32 i=0; i<8; ++i) dot[i] = exponential(dot[i]-peak);
    const float den = attention_reduce<false>(dot);
    UNROLL
    for (u32 i=0; i<8; ++i) weights[129*row+i*16+col] = dot[i]/den;
    sync();
    UNROLL
    for (u32 c=0; c<width; c+=16) {
        if (c+col >= width) continue;
        float v = 0.f;
        #pragma clang loop unroll_count(16)
        for (u32 k=0; k<128; ++k) v += weights[row*129+k]*scratch[k*pitch+c+col];
        out[step*channels+head*width+c+col] = v;
    }
}

KERNEL void attention(const GLOBAL Half* qkv, GLOBAL Half* out, Parameters p) {
    if (grouped_attention(p.w, p.oc)) {
        if (p.oc == 120) return eight_queries<15>(qkv, out, p);
        return eight_queries<24>(qkv, out, p);
    }
    // Short sequences keep one query and one head per group.
    const u32 step = group()/8, head = group()%8, ts = p.w, width = p.oc/8;
    const u32 q = step*p.c + head*width;
    const u32 base = (step/ts)*ts*p.c + head*width;
    const u32 j = lane();
    float dot = 0.f;
    if (j < ts)
        for (u32 k=0; k<width; ++k)
            dot += static_cast<float>(qkv[q+k]) * static_cast<float>(qkv[base+j*p.c+p.oc+k]);
    const float score = j < ts ? dot*p.factor : -__builtin_inff();
    const float exp = exponential(score - reduce<true>(score));
    const float den = reduce(exp);
    scratch[128+j] = exp / den;
    sync();
    if (j < width) {
        float v = 0;
        for (u32 k=0; k<ts; ++k)
            v += scratch[128+k] * static_cast<float>(qkv[base+k*p.c+2*p.oc+j]);
        out[step*p.oc + head*width+j] = v;
    }
}

KERNEL void softmax(GLOBAL float* scores, Parameters p) {
    const u32 base = group()*p.oc;
    float peak = -__builtin_inff();
    for (u32 k=lane(); k<p.oc; k+=128) peak = maximum(peak, scores[base+k]);
    peak = reduce<true>(peak);
    float sum = 0;
    for (u32 k=lane(); k<p.oc; k+=128) sum += exponential(scores[base+k] - peak);
    const float inverse = __builtin_amdgcn_rcpf(reduce(sum));
    for (u32 k=lane(); k<p.oc; k+=128) scores[base+k] = exponential(scores[base+k]-peak) * inverse;
}

#if !defined(__GFX11__) && !defined(__GFX12__)
// Signed DOT4 projection for RDNA 2. One weight scale per output and one
// activation scale per input row. Retain the FP32 affine and residual.
using Signed4 = signed char __attribute__((ext_vector_type(4)));
using Int4 = int __attribute__((ext_vector_type(4)));
DEVICE int pack_bytes(Float4 value) {
    auto lo = __builtin_elementwise_maxnum(value, Float4{-127, -127, -127, -127});
    auto hi = __builtin_elementwise_minnum(lo, Float4{127, 127, 127, 127});
    return __builtin_bit_cast(int, __builtin_convertvector(__builtin_elementwise_roundeven(hi), Signed4));
}
DEVICE float high(Float4 v) { return maximum(maximum(v.x, v.y), maximum(v.z, v.w)); }
DEVICE float wave_max(float x) {
    auto bits = __builtin_bit_cast(int, fold_row<true>(x));
    const auto a = __builtin_amdgcn_readlane(bits, 0);
    const auto b = __builtin_amdgcn_readlane(bits, 16);
    return maximum(__builtin_bit_cast(float, a), __builtin_bit_cast(float, b));
}
// Read pairs 2*k and 2*k+1 before overwriting pair k with four bytes.
// Each lane owns a complete column, including the three trailing FP32
// planes. No lane writes another lane's source, even across workgroups.
KERNEL void quant_filter(GLOBAL int* packed, const GLOBAL Float2* affine, const GLOBAL Half4* means, Parameters p) {
    const auto col = item();
    if (col >= p.oc) return;
    auto load = [&](u32 k) {
        const auto a = __builtin_bit_cast(Pair, packed[2 * k * p.oc + col]);
        const auto b = __builtin_bit_cast(Pair, packed[(2 * k + 1) * p.oc + col]);
        return __builtin_convertvector((Half4{a.x, a.y, b.x, b.y}), Float4);
    };
    float peak = 0;
    for (u32 k = 0; k < p.c / 4; ++k) peak = maximum(peak, high(__builtin_elementwise_abs(load(k))));
    const float scale = peak / 127.f, inv = peak ? 127.f / peak : 0;
    int total = 0;
    // Activations rarely average zero, so rounding a filter mostly shifts
    // its output by a constant. Move that shift into the FP32 bias.
    float shift = 0;
    for (u32 k = 0; k < p.c / 4; ++k) {
        const auto exact = load(k) * inv;
        const int v = pack_bytes(exact);
        packed[k * p.oc + col] = v;
        total = __builtin_amdgcn_sdot4(v, 0x01010101, total, false);
        const auto lost = (exact - __builtin_convertvector(__builtin_bit_cast(Signed4, v), Float4)) *
                          __builtin_convertvector(means[k], Float4);
        shift += lost.x + lost.y + lost.z + lost.w;
    }
    auto* meta = packed + (p.c / 4) * p.oc;
    // Copy each component before a bit cast. Clang reads component zero
    // when __builtin_bit_cast takes a swizzled vector element directly.
    const auto a = affine[col];
    const float gain = scale * a.x, origin = a.y + gain * shift;
    meta[col] = __builtin_bit_cast(int, gain);
    meta[p.oc + col] = __builtin_bit_cast(int, gain * float(total));
    meta[2 * p.oc + col] = __builtin_bit_cast(int, origin);
}
KERNEL void quant_rows(const GLOBAL Half4* in, GLOBAL int* packed, unsigned offset, Parameters p) {
    const u32 row = item() / 32, tid = lane() % 32, rows = p.n * p.h * p.w;
    if (row >= rows) return;
    const auto* v = in + row * (p.c / 4);
    float top = 0, negative = 0;
    for (u32 k = tid; k < p.c / 4; k += 32) {
        auto data = __builtin_convertvector(v[k], Float4);
        top = maximum(top, high(data));
        negative = maximum(negative, high(-data));
    }
    top = wave_max(top);
    negative = wave_max(negative);
    // Include zero even for a one-sided range. Offsetting a positive
    // row uses all 255 signed levels. The metadata restores its weighted
    // sum in FP32 before the original activation and residual.
    const float center = offset ? .5f * (top - negative) : 0.f;
    const float peak = offset ? .5f * (top + negative) : maximum(top, negative);
    const float inv = peak ? 127.f / peak : 0;
    if (!tid) reinterpret_cast<GLOBAL Float2*>(packed + rows * (p.c / 4))[row] = Float2{peak / 127.f, center};
    for (u32 k = tid; k < p.c / 4; k += 32) {
        auto data = __builtin_convertvector(v[k], Float4);
        packed[row * (p.c / 4) + k] = pack_bytes((data - center) * inv);
    }
}
KERNEL void byte_product(const GLOBAL int* values, const GLOBAL int* weights, const GLOBAL Half4* skip,
                         GLOBAL Half4* out, Parameters p) {
    constexpr u32 height = 64, width = 128, pitch = 68, panel = 8 * (pitch + width);
    const u32 tid = lane(), m = __builtin_amdgcn_workgroup_id_y() * height, n = group() * width;
    const u32 r = tid / 16, l = tid % 16, k4 = p.c / 4, cols = p.oc, rows = p.n * p.h * p.w;
    const u32 off = 4 * (tid % 2) * pitch + tid / 2;
    // Complete lanes must participate in each barrier. Redirect a final
    // partial panel's reads to a valid row, then suppress those stores.
    const u32 inside = m + tid / 2 < rows ? m + tid / 2 : 0;
    const auto* ap = reinterpret_cast<const GLOBAL Int4*>(values) + inside * (k4 / 4) + tid % 2;
    const auto* bp = reinterpret_cast<const GLOBAL Int4*>(weights) + tid / 32 * (cols / 4) + n / 4 + tid % 32;
    const auto* gains = reinterpret_cast<const GLOBAL Float2*>(values + rows * k4);
    const auto* meta = reinterpret_cast<const GLOBAL Float4*>(weights + cols * k4);
    Int4 left = *ap, right = *bp, extra = bp[cols];
    // 2,048 products of two values in [-127,127] fit in a signed int.
    int sum[8][8]{};
#pragma clang loop unroll(disable)
    for (u32 base = 8, buffer = 0; base <= k4; base += 8, buffer ^= panel) {
        auto* aa = reinterpret_cast<LOCAL int*>(scratch) + buffer;
        auto* bb = aa + 8 * pitch;
        aa[off] = left.x;
        aa[off + pitch] = left.y;
        aa[off + 2 * pitch] = left.z;
        aa[off + 3 * pitch] = left.w;
        reinterpret_cast<LOCAL Int4*>(bb)[tid] = right;
        reinterpret_cast<LOCAL Int4*>(bb)[tid + 128] = extra;
        sync();
        if (base < k4) {
            left = ap[base / 4];
            right = bp[base * (cols / 4)];
            extra = bp[base * (cols / 4) + cols];
        }
        UNROLL
        for (u32 k = 0; k < 8; ++k) {
            const auto* src = reinterpret_cast<LOCAL Int4*>(aa + k * pitch);
            const auto* filter = reinterpret_cast<LOCAL Int4*>(bb + k * width);
            const Int4 x = src[r], y = src[r + 8], u = filter[l], v = filter[l + 16];
            const int a[] = {x.x, x.y, x.z, x.w, y.x, y.y, y.z, y.w};
            const int b[] = {u.x, u.y, u.z, u.w, v.x, v.y, v.z, v.w};
            UNROLL
            for (u32 i = 0; i < 8; i++) {
                UNROLL
                for (u32 j = 0; j < 8; j++) sum[i][j] = __builtin_amdgcn_sdot4(a[i], b[j], sum[i][j], false);
            }
        }
    }
    UNROLL
    for (u32 part = 0; part < 2; ++part) {
        const auto col = n + 4 * l + part * 64;
        const auto scale = meta[col / 4], correction = meta[(cols + col) / 4], offset = meta[(2 * cols + col) / 4];
        UNROLL
        for (u32 i = 0; i < 8; ++i) {
            const auto row = m + 4 * r + i % 4 + 32 * (i / 4);
            if (row >= rows) continue;
            const auto pos = (row * cols + col) / 4;
            const auto prior = skip ? skip[pos] : Half4{};
            const auto g = gains[row];
            Half4 result;
            UNROLL
            for (u32 j = 0; j < 4; ++j) {
                const auto gain = g.x * scale[j];
                const auto bias = g.y * correction[j] + offset[j];
                const auto z = float(sum[i][4 * part + j]) * gain + bias;
                result[j] = activate(z, p) + float(prior[j]);
            }
            out[pos] = result;
        }
    }
}
#endif

#include "effects.hpp"
