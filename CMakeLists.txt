# 3.25: check_ipo_supported(LANGUAGES CUDA) and FetchContent DOWNLOAD_EXTRACT_TIMESTAMP.
cmake_minimum_required(VERSION 3.25)

# Build/performance tuning knobs (can be overridden with -D)
option(DA_ENABLE_IPO "Enable C++ IPO/LTO for release builds when supported" ON)
option(
    DA_AUTO_DETECT_CUDA_ARCH
    "Detect CUDA compute capability via nvidia-smi when CMAKE_CUDA_ARCHITECTURES is unset"
    ON
)
set(
    DA_DEFAULT_CUDA_ARCHITECTURES "75;80;86;89;90;100;120"
    CACHE STRING
    "CUDA architectures to build when auto-detection is unavailable. Plain numbers the \
compiler cannot target are dropped; the oldest and newest also embed PTX. Entries with a \
suffix (e.g. 90-virtual) are used as-is."
)

project(digitalannealer LANGUAGES CXX)

# ---------------------------------------------------------------------------------------
# CUDA toolchain setup. Everything below runs before enable_language(CUDA): the host
# compiler and the architectures must be known before CMake identifies the CUDA compiler,
# which otherwise caches nvcc's defaults (e.g. sm_75 on CUDA 13) as if the user chose them.
# ---------------------------------------------------------------------------------------

# Locate the CUDA compiler the way CMake does: CMAKE_CUDA_COMPILER, then the CUDACXX
# environment variable, then nvcc on PATH or in $CUDA_PATH/bin.
function(da_find_cuda_compiler out_var)
    if(DEFINED CMAKE_CUDA_COMPILER AND NOT "${CMAKE_CUDA_COMPILER}" STREQUAL "")
        set(_da_compiler "${CMAKE_CUDA_COMPILER}")
    elseif(NOT "$ENV{CUDACXX}" STREQUAL "")
        get_filename_component(_da_compiler "$ENV{CUDACXX}" PROGRAM)
    else()
        # Cached as CMAKE_CUDA_COMPILER, so enable_language(CUDA) uses this same compiler.
        find_program(CMAKE_CUDA_COMPILER NAMES nvcc PATHS "$ENV{CUDA_PATH}/bin")
        set(_da_compiler "${CMAKE_CUDA_COMPILER}")
        if(NOT CMAKE_CUDA_COMPILER)
            unset(CMAKE_CUDA_COMPILER CACHE) # Let enable_language(CUDA) report it.
        endif()
    endif()
    if(_da_compiler AND NOT IS_ABSOLUTE "${_da_compiler}")
        find_program(_da_compiler_path NAMES "${_da_compiler}" NO_CACHE)
        set(_da_compiler "${_da_compiler_path}")
    endif()
    if(_da_compiler AND EXISTS "${_da_compiler}")
        get_filename_component(_da_name "${_da_compiler}" NAME_WE)
        if(_da_name STREQUAL "nvcc")
            set(${out_var} "${_da_compiler}" PARENT_SCOPE)
            return()
        endif()
    endif()
    set(${out_var} "" PARENT_SCOPE)
endfunction()

# Compile the host side of .cu files with the same compiler as the .cpp files when nvcc
# accepts it. Otherwise nvcc falls back to its own default (gcc on PATH) and the module mixes
# two host toolchains, e.g. nvc++ for bindings and g++ for kernels when CXX=nvc++.
function(da_setup_cuda_host_compiler nvcc)
    if(DEFINED CMAKE_CUDA_HOST_COMPILER OR NOT "$ENV{CUDAHOSTCXX}" STREQUAL "")
        return() # Explicit user choice.
    endif()
    if(EXISTS "${CMAKE_PLATFORM_INFO_DIR}/CMakeCUDACompiler.cmake")
        return() # This build tree already identified CUDA; its host compiler is fixed.
    endif()
    if(NOT nvcc)
        return()
    endif()
    if(NOT "${CMAKE_CXX_COMPILER_ARG1}" STREQUAL "")
        # CXX was given with arguments, e.g. "ccache g++": CMAKE_CXX_COMPILER alone is not
        # a usable -ccbin. (Prefer CMAKE_CXX_COMPILER_LAUNCHER for ccache.)
        message(
            STATUS
            "CXX has arguments (${CMAKE_CXX_COMPILER} ${CMAKE_CXX_COMPILER_ARG1}); nvcc keeps "
            "its default host compiler. Set CUDAHOSTCXX to choose it."
        )
        return()
    endif()

    # nvcc rejects host compilers newer than it supports; check before handing it over.
    set(_da_dir "${CMAKE_BINARY_DIR}/CMakeFiles/DaCudaHostCompilerCheck")
    file(MAKE_DIRECTORY "${_da_dir}")
    file(WRITE "${_da_dir}/check.cu" "__global__ void da_check() {}\nint main() { return 0; }\n")
    separate_arguments(_da_flags UNIX_COMMAND "$ENV{CUDAFLAGS} ${CMAKE_CUDA_FLAGS}")
    execute_process(
        COMMAND "${nvcc}" -ccbin "${CMAKE_CXX_COMPILER}" ${_da_flags} -c check.cu -o check.o
        WORKING_DIRECTORY "${_da_dir}"
        RESULT_VARIABLE _da_result
        OUTPUT_VARIABLE _da_output
        ERROR_VARIABLE _da_output
        TIMEOUT 120
    )
    if(_da_result EQUAL 0)
        set(CMAKE_CUDA_HOST_COMPILER "${CMAKE_CXX_COMPILER}" CACHE FILEPATH "Host compiler for nvcc")
    else()
        string(REGEX MATCH "[^\n]*error[^\n]*" _da_error "${_da_output}")
        message(
            WARNING
            "nvcc rejected ${CMAKE_CXX_COMPILER} as its host compiler, so .cu files use nvcc's "
            "default host compiler while .cpp files use ${CMAKE_CXX_COMPILER}. Set CXX or "
            "CUDAHOSTCXX to a compiler this CUDA version supports.\n${_da_error}"
        )
    endif()
endfunction()

# Real architectures (e.g. 75;80;...) that nvcc can generate code for, oldest first.
# Empty when nvcc cannot be queried; callers then skip filtering.
function(da_cuda_supported_architectures nvcc out_var)
    set(${out_var} "" PARENT_SCOPE)
    if(NOT nvcc)
        return()
    endif()
    execute_process(
        COMMAND "${nvcc}" --list-gpu-code
        OUTPUT_VARIABLE _da_codes
        RESULT_VARIABLE _da_result
        ERROR_QUIET
        TIMEOUT 30
    )
    if(NOT _da_result EQUAL 0)
        return()
    endif()
    string(REGEX MATCHALL "sm_[0-9]+" _da_codes "${_da_codes}")
    list(TRANSFORM _da_codes REPLACE "^sm_" "")
    list(REMOVE_DUPLICATES _da_codes)
    list(SORT _da_codes COMPARE NATURAL)
    set(${out_var} "${_da_codes}" PARENT_SCOPE)
endfunction()

# Compute capabilities of the visible GPUs (e.g. 80) via nvidia-smi.
# We prefer runtime detection because CMake's "native" can resolve to old defaults
# depending on toolchain configuration.
function(da_detect_gpu_architectures out_var)
    set(${out_var} "" PARENT_SCOPE)
    if(NOT DA_AUTO_DETECT_CUDA_ARCH)
        return()
    endif()

    find_program(DA_NVIDIA_SMI nvidia-smi)
    if(NOT DA_NVIDIA_SMI)
        return()
    endif()

    execute_process(
        COMMAND "${DA_NVIDIA_SMI}" --query-gpu=compute_cap --format=csv,noheader
        OUTPUT_VARIABLE _da_compute_caps
        OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE _da_compute_caps_result
        ERROR_QUIET
        TIMEOUT 10
    )
    if(NOT _da_compute_caps_result EQUAL 0 OR _da_compute_caps STREQUAL "")
        return()
    endif()

    string(REPLACE "\n" ";" _da_compute_caps_list "${_da_compute_caps}")
    set(_da_detected "")
    foreach(_da_cap IN LISTS _da_compute_caps_list)
        string(STRIP "${_da_cap}" _da_cap)
        if(_da_cap MATCHES "^([0-9]+)\\.([0-9]+)$")
            list(APPEND _da_detected "${CMAKE_MATCH_1}${CMAKE_MATCH_2}")
        endif()
    endforeach()

    list(REMOVE_DUPLICATES _da_detected)
    set(${out_var} "${_da_detected}" PARENT_SCOPE)
endfunction()

# CMAKE_CUDA_ARCHITECTURES entry whose code runs on GPU compute capability `gpu` (e.g. 87):
# the GPU's own arch when nvcc supports it (SASS + PTX); otherwise the newest supported arch
# below it, as SASS when the major version matches (binary compatible) or else as PTX for
# the driver to JIT-compile. Empty when nvcc supports nothing old enough.
function(da_cuda_arch_for_gpu gpu supported out_var)
    if(NOT supported OR gpu IN_LIST supported)
        set(${out_var} "${gpu}" PARENT_SCOPE)
        return()
    endif()
    set(_da_best "")
    foreach(_da_arch IN LISTS supported)
        if(_da_arch LESS_EQUAL gpu)
            set(_da_best "${_da_arch}")
        endif()
    endforeach()
    if(_da_best STREQUAL "")
        set(${out_var} "" PARENT_SCOPE)
        return()
    endif()
    math(EXPR _da_gpu_major "${gpu} / 10")
    math(EXPR _da_best_major "${_da_best} / 10")
    if(_da_gpu_major EQUAL _da_best_major)
        message(STATUS "GPU sm_${gpu}: building binary-compatible sm_${_da_best}")
        set(${out_var} "${_da_best}" PARENT_SCOPE)
    else()
        message(
            WARNING
            "GPU sm_${gpu} is not supported by this CUDA compiler; embedding compute_${_da_best} "
            "PTX, which the driver JIT-compiles at load time."
        )
        set(${out_var} "${_da_best}-virtual" PARENT_SCOPE)
    endif()
endfunction()

# Fallback list: SASS for every listed architecture nvcc supports, plus PTX for the oldest
# (so any newer GPU, including other major versions, can JIT it) and the newest (best JIT
# result on future GPUs). Entries with a suffix are kept as-is.
function(da_cuda_fallback_architectures supported out_var)
    set(_da_plain "")
    set(_da_suffixed "")
    foreach(_da_arch IN LISTS DA_DEFAULT_CUDA_ARCHITECTURES)
        if(NOT _da_arch MATCHES "^[0-9]+$")
            list(APPEND _da_suffixed "${_da_arch}")
        elseif(NOT supported OR _da_arch IN_LIST supported)
            list(APPEND _da_plain "${_da_arch}")
        endif()
    endforeach()
    list(REMOVE_DUPLICATES _da_plain)
    list(SORT _da_plain COMPARE NATURAL)
    list(LENGTH _da_plain _da_count)
    if(_da_count GREATER 2)
        list(POP_FRONT _da_plain _da_oldest)
        list(POP_BACK _da_plain _da_newest)
        list(TRANSFORM _da_plain APPEND "-real")
        set(_da_plain ${_da_oldest} ${_da_plain} ${_da_newest})
    endif()
    set(${out_var} ${_da_plain} ${_da_suffixed} PARENT_SCOPE)
endfunction()

# Choose CMAKE_CUDA_ARCHITECTURES unless the user did. A value this function cached earlier
# (recorded in DA_RESOLVED_CUDA_ARCHITECTURES) is re-resolved on every configure, so changes
# to the DA_* options or to the visible GPUs take effect in an existing build tree.
function(da_setup_cuda_architectures nvcc)
    if(NOT "$ENV{CUDAARCHS}" STREQUAL "")
        return() # Explicit user choice; CMake reads it in enable_language(CUDA).
    endif()
    if(
        DEFINED CMAKE_CUDA_ARCHITECTURES
        AND NOT "${CMAKE_CUDA_ARCHITECTURES}" STREQUAL ""
        AND NOT "${CMAKE_CUDA_ARCHITECTURES}" STREQUAL "${DA_RESOLVED_CUDA_ARCHITECTURES}"
    )
        return() # Explicit user choice (-D, cache edit or toolchain file).
    endif()

    da_cuda_supported_architectures("${nvcc}" _da_supported)
    da_detect_gpu_architectures(_da_gpus)

    set(_da_arches "")
    set(_da_unbuildable "")
    foreach(_da_gpu IN LISTS _da_gpus)
        da_cuda_arch_for_gpu("${_da_gpu}" "${_da_supported}" _da_arch)
        if(_da_arch)
            list(APPEND _da_arches "${_da_arch}")
        else()
            list(APPEND _da_unbuildable "sm_${_da_gpu}")
        endif()
    endforeach()
    # SASS + PTX for an arch already covers its PTX-only entry.
    foreach(_da_arch IN LISTS _da_arches)
        if(_da_arch MATCHES "^[0-9]+$")
            list(REMOVE_ITEM _da_arches "${_da_arch}-virtual")
        endif()
    endforeach()
    list(REMOVE_DUPLICATES _da_arches)

    if(_da_unbuildable)
        list(JOIN _da_unbuildable ", " _da_unbuildable)
        list(GET _da_supported 0 _da_oldest_supported)
        set(
            _da_reason
            "this CUDA compiler targets sm_${_da_oldest_supported} and newer, so it cannot build \
for GPU ${_da_unbuildable}"
        )
        if(_da_arches)
            message(WARNING "Skipping GPU: ${_da_reason}.")
        else()
            message(
                FATAL_ERROR
                "No visible GPU can be targeted: ${_da_reason}. Use an older CUDA toolkit, or "
                "set CMAKE_CUDA_ARCHITECTURES (or -DDA_AUTO_DETECT_CUDA_ARCH=OFF) to build for "
                "other GPUs."
            )
        endif()
    endif()

    if(_da_arches)
        message(STATUS "Auto-detected CMAKE_CUDA_ARCHITECTURES=${_da_arches}")
    else()
        da_cuda_fallback_architectures("${_da_supported}" _da_arches)
        if(_da_arches)
            message(STATUS "Using fallback CMAKE_CUDA_ARCHITECTURES=${_da_arches}")
        else()
            set(_da_arches native)
            message(STATUS "Using CMAKE_CUDA_ARCHITECTURES=native")
        endif()
    endif()

    set(CMAKE_CUDA_ARCHITECTURES "${_da_arches}" CACHE STRING "CUDA architectures" FORCE)
    set(
        DA_RESOLVED_CUDA_ARCHITECTURES "${_da_arches}"
        CACHE INTERNAL "CMAKE_CUDA_ARCHITECTURES as last chosen by this project"
    )
endfunction()

da_find_cuda_compiler(_da_nvcc)
da_setup_cuda_host_compiler("${_da_nvcc}")
da_setup_cuda_architectures("${_da_nvcc}")

if(CMAKE_CXX_COMPILER_ID STREQUAL "NVHPC")
    message(
        STATUS
        "Host compiler is NVHPC: the module will depend on NVHPC runtime libraries and "
        "target this CPU. Configure with CXX=g++ for a portable build."
    )
endif()

enable_language(CUDA)

# Main build is in src/
add_subdirectory(src)

# Optional: Build C++ tests
option(BUILD_TESTS "Build C++ tests" OFF)
if(BUILD_TESTS)
    enable_testing()
    include(FetchContent)
    FetchContent_Declare(
        googletest
        URL https://github.com/google/googletest/archive/refs/tags/v1.14.0.zip
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )
    FetchContent_MakeAvailable(googletest)

    add_subdirectory(tests/cpp)
endif()
