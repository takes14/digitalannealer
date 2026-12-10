# Part of the top-level project, which sets up the CUDA toolchain (host compiler and
# architectures) and the DA_* options; configure the repository root, not this directory.

# C++ standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# CUDA standard
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Find packages
find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)

# Resolve pybind11 installed via Python package managers (e.g. uv/pip)
if(NOT pybind11_DIR)
    execute_process(
        COMMAND ${Python_EXECUTABLE} -m pybind11 --cmakedir
        OUTPUT_VARIABLE _pybind11_cmakedir
        OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE _pybind11_cmakedir_result
    )
    if(_pybind11_cmakedir_result EQUAL 0 AND EXISTS "${_pybind11_cmakedir}")
        list(PREPEND CMAKE_PREFIX_PATH "${_pybind11_cmakedir}")
    endif()
endif()

find_package(pybind11 CONFIG REQUIRED)
find_package(CUDAToolkit REQUIRED)

# Enable IPO for the pybind11 module only when both C++ and CUDA toolchains support it.
# _core links against da_kernels (CUDA device objects); if the CUDA linker path does not
# support LTO flags the final link step will fail even when C++ IPO alone is fine.
set(_da_enable_ipo_release OFF)
if(DA_ENABLE_IPO)
    include(CheckIPOSupported)
    check_ipo_supported(RESULT _da_ipo_cxx_ok OUTPUT _da_ipo_cxx_err LANGUAGES CXX)
    check_ipo_supported(RESULT _da_ipo_cuda_ok OUTPUT _da_ipo_cuda_err LANGUAGES CUDA)
    if(_da_ipo_cxx_ok AND _da_ipo_cuda_ok)
        set(_da_enable_ipo_release ON)
    elseif(NOT _da_ipo_cxx_ok)
        message(STATUS "C++ IPO disabled (${CMAKE_CXX_COMPILER_ID}): ${_da_ipo_cxx_err}")
    else()
        message(STATUS "CUDA IPO disabled: ${_da_ipo_cuda_err}")
    endif()
endif()

# Link exactly one CUDA runtime. CMake adds the runtime selected by
# CMAKE_CUDA_RUNTIME_LIBRARY to CUDA links on its own, so linking CUDA::cudart (shared) as
# well would put two runtimes in the module. Static (the default) also drops the
# libcudart.so dependency, so the module loads wherever a recent enough driver is present.
if(NOT DEFINED CMAKE_CUDA_RUNTIME_LIBRARY)
    set(CMAKE_CUDA_RUNTIME_LIBRARY Static)
endif()
string(TOLOWER "${CMAKE_CUDA_RUNTIME_LIBRARY}" _da_cuda_runtime)
if(_da_cuda_runtime STREQUAL "shared")
    set(_da_cudart_target CUDA::cudart)
elseif(_da_cuda_runtime STREQUAL "static")
    set(_da_cudart_target CUDA::cudart_static)
else()
    set(_da_cudart_target "")
endif()

# Kernel library
add_library(da_kernels STATIC
    ${CMAKE_CURRENT_SOURCE_DIR}/kernels/da_update_dense.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/kernels/da_update_sparse.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/kernels/pt_exchange.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/engine/da_engine.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/engine/pt_engine.cu
)
target_include_directories(da_kernels PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
)
# Kernels use only the header-only cuRAND device API (curand_kernel.h): take its include
# directories (math_libs/ in the NVIDIA HPC SDK) without linking libcurand. CUDA::curand
# exists only when the library was found; the toolkit include directories suffice otherwise.
if(TARGET CUDA::curand)
    target_include_directories(da_kernels SYSTEM PUBLIC
        $<TARGET_PROPERTY:CUDA::curand,INTERFACE_INCLUDE_DIRECTORIES>
    )
else()
    target_include_directories(da_kernels SYSTEM PUBLIC ${CUDAToolkit_INCLUDE_DIRS})
endif()
target_link_libraries(da_kernels PUBLIC ${_da_cudart_target})
set_target_properties(da_kernels PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    POSITION_INDEPENDENT_CODE ON
)

# ---- CUDA performance flags (Release builds only) ----
# --use_fast_math: single-instruction __logf/__expf in hot kernel loops
# --expt-relaxed-constexpr: allow constexpr in device code
target_compile_options(da_kernels PRIVATE
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Release>>:--use_fast_math>
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
)

# Python module
# pybind11_add_module links pybind11::lto in Release unless CMAKE_INTERPROCEDURAL_OPTIMIZATION
# is defined. Its interface flags also reach the nvcc device-link step, which turns
# cmake_device_link.o into a GCC LTO object and leaves fatbinData undefined at import time.
# Defining the variable keeps IPO under DA_ENABLE_IPO (the per-config property set below
# takes precedence) while respecting an explicit -DCMAKE_INTERPROCEDURAL_OPTIMIZATION.
if(NOT DEFINED CMAKE_INTERPROCEDURAL_OPTIMIZATION)
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION OFF)
endif()
pybind11_add_module(_core
    ${CMAKE_CURRENT_SOURCE_DIR}/bindings/main.cpp
)
target_include_directories(_core PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
)
target_link_libraries(_core PRIVATE
    da_kernels
)
if(_da_enable_ipo_release)
    set_property(TARGET _core PROPERTY INTERPROCEDURAL_OPTIMIZATION_RELEASE ON)
endif()

# Install the Python module
install(TARGETS _core DESTINATION digitalannealer)
