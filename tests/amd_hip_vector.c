// Standalone AMDGPU code object for amd_hip_runtime_tests. Exercise buffer
// arguments, scalar arguments, a partial workgroup and dependent dispatches.
typedef __attribute__((address_space(1))) unsigned device_uint;

#ifdef __cplusplus
extern "C"
#endif
__attribute__((amdgpu_kernel)) void verify_vector(
    const device_uint* input, device_uint* output, unsigned count, unsigned pass) {
    const unsigned i = __builtin_amdgcn_workgroup_id_x() * 256u + __builtin_amdgcn_workitem_id_x();
    if (i < count) output[i] = (input[i] ^ (pass + i)) * 31u + 7u;
}
