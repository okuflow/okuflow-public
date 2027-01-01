# Native AMD (HIP) tests, only with OKUFLOW_ENABLE_AMD. They need no model, no
# AMD SDK and no AMD card: the device check skips without a usable Radeon.
if(NOT OKUFLOW_ENABLE_AMD)
    return()
endif()
find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(_amd_test_dir "${CMAKE_BINARY_DIR}/generated/amd-tests")
set(_amd_test_select)
if(OKUFLOW_AMD_TARGETS)
    set(_amd_test_select --targets ${OKUFLOW_AMD_TARGETS})
endif()
# The kernel compiler takes C++ sources only.
configure_file(amd_hip_vector.c "${_amd_test_dir}/vector.cpp" COPYONLY)
add_custom_command(OUTPUT "${_amd_test_dir}/objects.cpp"
    COMMAND "${Python3_EXECUTABLE}" -B "${PROJECT_SOURCE_DIR}/tools/amd/compile.py"
        --source "${_amd_test_dir}/vector.cpp" --clang "${OKUFLOW_AMD_CLANG}" --lld "${OKUFLOW_AMD_LLD}"
        --output "${_amd_test_dir}/objects.cpp" ${_amd_test_select}
    DEPENDS "${PROJECT_SOURCE_DIR}/tools/amd/compile.py" "${_amd_test_dir}/vector.cpp"
        "${OKUFLOW_AMD_CLANG}" "${OKUFLOW_AMD_LLD}"
    VERBATIM)
add_executable(amd_hip_runtime_tests amd_hip_runtime_tests.cpp "${PROJECT_SOURCE_DIR}/src/amd/hip_runtime.cpp"
    "${_amd_test_dir}/objects.cpp")
target_include_directories(amd_hip_runtime_tests PRIVATE "${PROJECT_SOURCE_DIR}/src" "${PROJECT_SOURCE_DIR}/src/amd")
target_compile_definitions(amd_hip_runtime_tests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN UNICODE _UNICODE)
set_target_properties(amd_hip_runtime_tests PROPERTIES AUTOMOC OFF AUTOUIC OFF AUTORCC OFF)
foreach(_case verify-allocation-errors verify-no-device verify-objects)
    add_test(NAME uct_amd_${_case} COMMAND amd_hip_runtime_tests --${_case})
    set_tests_properties(uct_amd_${_case} PROPERTIES TIMEOUT 30 LABELS "headless")
endforeach()
add_test(NAME uct_amd_hip_runtime COMMAND amd_hip_runtime_tests)
set_tests_properties(uct_amd_hip_runtime PROPERTIES TIMEOUT 60 LABELS "gpu" RUN_SERIAL TRUE SKIP_RETURN_CODE 77)
add_test(NAME uct_amd_model_tool COMMAND "${Python3_EXECUTABLE}" -B "${PROJECT_SOURCE_DIR}/tools/amd/test_compile.py")
set_tests_properties(uct_amd_model_tool PROPERTIES TIMEOUT 120 LABELS "headless")
