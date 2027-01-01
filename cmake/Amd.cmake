# Native AMD (HIP) text recognition. Clang and LLD only run during the build.
# The Windows display driver supplies the matching runtime, so no AMD SDK is
# needed and the program still starts on a computer without an AMD card.
find_package(Python3 REQUIRED COMPONENTS Interpreter)
find_program(OKUFLOW_AMD_CLANG NAMES clang-21 clang HINTS "${OKUFLOW_SHARED_WORK_DIR}/sdk/llvm-21/bin" REQUIRED)
find_program(OKUFLOW_AMD_LLD NAMES ld.lld-21 ld.lld HINTS "${OKUFLOW_SHARED_WORK_DIR}/sdk/llvm-21/bin" REQUIRED)
find_program(OKUFLOW_AMD_OBJDUMP NAMES llvm-objdump-21 llvm-objdump
    HINTS "${OKUFLOW_SHARED_WORK_DIR}/sdk/llvm-21/bin" REQUIRED)
execute_process(COMMAND "${OKUFLOW_AMD_CLANG}" --print-targets
    OUTPUT_VARIABLE _amd_backends RESULT_VARIABLE _amd_status TIMEOUT 15)
if(NOT _amd_status STREQUAL "0" OR NOT _amd_backends MATCHES "amdgcn[ \t]+-")
    message(FATAL_ERROR "${OKUFLOW_AMD_CLANG} has no AMDGPU backend (amdgcn). Set OKUFLOW_AMD_CLANG.")
endif()
execute_process(COMMAND "${OKUFLOW_AMD_CLANG}" --version
    OUTPUT_VARIABLE _amd_version RESULT_VARIABLE _amd_status TIMEOUT 15)
if(NOT _amd_status STREQUAL "0" OR NOT _amd_version MATCHES "clang version 21\\.")
    message(WARNING "The AMD kernels were measured with Clang 21. Run the AMD device tests with ${OKUFLOW_AMD_CLANG}.")
endif()
set(OKUFLOW_AMD_TARGETS "" CACHE STRING "AMD GPU subset for development builds (empty builds every supported GPU)")
set(_amd_select)
if(OKUFLOW_AMD_TARGETS)
    set(_amd_select --targets ${OKUFLOW_AMD_TARGETS})
endif()
set(_amd_src "${PROJECT_SOURCE_DIR}/src/amd")
set(_amd_compile "${PROJECT_SOURCE_DIR}/tools/amd/compile.py")
set(_amd_out "${CMAKE_BINARY_DIR}/generated/amd")
# --check-lds verifies the order of shared-memory accesses in the linked code.
add_custom_command(OUTPUT "${_amd_out}/objects.cpp"
    COMMAND "${Python3_EXECUTABLE}" -B "${_amd_compile}" --source "${_amd_src}/kernels.cpp"
        --clang "${OKUFLOW_AMD_CLANG}" --lld "${OKUFLOW_AMD_LLD}" --output "${_amd_out}/objects.cpp"
        --check-lds --objdump "${OKUFLOW_AMD_OBJDUMP}" ${_amd_select}
    DEPENDS "${_amd_src}/effects.hpp" "${PROJECT_SOURCE_DIR}/src/processing/effects.hlsl"
        "${_amd_compile}" "${_amd_src}/kernels.cpp" "${_amd_src}/kernel_abi.hpp" "${_amd_src}/padding.hpp"
        "${OKUFLOW_AMD_CLANG}" "${OKUFLOW_AMD_LLD}" "${OKUFLOW_AMD_OBJDUMP}"
    VERBATIM)
add_library(okuflow_amd STATIC "${_amd_src}/hip_runtime.cpp" "${_amd_src}/network.cpp" "${_amd_src}/verify.cpp"
    "${_amd_out}/objects.cpp")
target_include_directories(okuflow_amd PUBLIC "${_amd_src}" PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_compile_definitions(okuflow_amd PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN UNICODE _UNICODE)
target_compile_options(okuflow_amd PRIVATE $<$<CXX_COMPILER_ID:MSVC>:/utf-8>)
set_target_properties(okuflow_amd PROPERTIES AUTOMOC OFF AUTOUIC OFF AUTORCC OFF)
