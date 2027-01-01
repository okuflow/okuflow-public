// Compile the very same pass functions as DirectCompute and Vulkan. All
// resources are per dispatch. The line buffers share one LDS allocation,
// since only one kind of filter runs in a workgroup.
namespace image_effects {
using uint = unsigned;
using uint2 = uint __attribute__((ext_vector_type(2)));
using uint3 = uint __attribute__((ext_vector_type(3)));
using uint4 = uint __attribute__((ext_vector_type(4)));
using int2 = int __attribute__((ext_vector_type(2)));
using int3 = int __attribute__((ext_vector_type(3)));
using float2 = Float2;
using float3 = float __attribute__((ext_vector_type(3)));
using float4 = Float4;

template<class T, class U> DEVICE T vector_cast(U a) {
    if constexpr (__is_same(T,U)) return a;
    else return __builtin_convertvector(a, T);
}
template<class T, class U, class V, class... More> DEVICE T vector_cast(U x, V y, More... rest) {
    using Scalar = __typeof__(T{}[0]);
    return T{Scalar(x), Scalar(y), Scalar(rest)...};
}
DEVICE float dot(float2 a, float2 b) { return a.x*b.x + a.y*b.y; }
DEVICE float dot(float3 a, float3 b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
DEVICE float saturate(float a) { return __builtin_fminf(1.f, __builtin_fmaxf(0.f,a)); }
DEVICE int3 sign(int3 a) { return (a<0) - (a>0); }
DEVICE bool any(int2 a) { return a.x || a.y; }
DEVICE bool all(int2 a) { return a.x && a.y; }
DEVICE float lerp(float a, float b, float t) { return a + (b-a)*t; }
DEVICE float abs(float a) { return __builtin_fabsf(a); }
DEVICE float sqrt(float a) { return __builtin_sqrtf(a); }
DEVICE float exp(float a) { return exponential(a); }
DEVICE float2 floor(float2 a) { return __builtin_elementwise_floor(a); }
DEVICE float asfloat(uint a) { return __builtin_bit_cast(float, a); }
template<class T> DEVICE T min(T a, T b) { return __builtin_elementwise_min(a,b); }
template<class T> DEVICE T max(T a, T b) { return __builtin_elementwise_max(a,b); }
template<class T> DEVICE T clamp(T x, T lo, T hi) { return min(max(x,lo),hi); }
DEVICE float3 clamp(float3 x, float lo, float hi) { return clamp<float3>(x,lo,hi); }
DEVICE int2 clamp(int2 x, int lo, int hi) { return clamp<int2>(x,lo,hi); }

struct Shader {
    const GLOBAL uint *source, *history;
    GLOBAL uint* target;
    const GLOBAL uint4* params;
    LOCAL uint* blurLines;
    LOCAL uint2 *boxCore, *boxLeft, *boxRight;

#define OKUFLOW_HIP_SHADER 1
#define GroupMemoryBarrierWithGroupSync sync
#define uint2(...) vector_cast<uint2>(__VA_ARGS__)
#define uint3(...) vector_cast<uint3>(__VA_ARGS__)
#define uint4(...) vector_cast<uint4>(__VA_ARGS__)
#define int2(...) vector_cast<int2>(__VA_ARGS__)
#define int3(...) vector_cast<int3>(__VA_ARGS__)
#define float2(...) vector_cast<float2>(__VA_ARGS__)
#define float3(...) vector_cast<float3>(__VA_ARGS__)
#define float4(...) vector_cast<float4>(__VA_ARGS__)
#include "../processing/effects.hlsl"
#undef float4
#undef float3
#undef float2
#undef int3
#undef int2
#undef uint4
#undef uint3
#undef uint2
#undef GroupMemoryBarrierWithGroupSync
#undef OKUFLOW_HIP_SHADER
};

extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256,256)))
void image_pass(const GLOBAL uint* input, const GLOBAL uint* previous, GLOBAL uint* output,
                const GLOBAL uint4* params) {
    auto* box = reinterpret_cast<LOCAL uint2*>(scratch);
    Shader shader{input,previous,output,params,reinterpret_cast<LOCAL uint*>(scratch),box,box+256,box+512};
    const int2 local{int(lane()%16),int(lane()/16)};
    const int2 origin{int(group()*16),int(__builtin_amdgcn_workgroup_id_y()*16)};
    shader.Run(origin+local,local);
}
} // namespace image_effects
