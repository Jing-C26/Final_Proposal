cmake_minimum_required(VERSION 3.18)
project(krill_chen_grain_growth LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(phasefield_field_io src/field_io.cpp)
target_include_directories(phasefield_field_io PUBLIC include)

add_library(phasefield_common
    src/read.cpp
    src/initialization.cpp
    src/output.cpp
    src/postprocess.cpp
    src/cpu_solver.cpp
    src/driver.cpp
)
target_include_directories(phasefield_common PUBLIC include)
target_link_libraries(phasefield_common PUBLIC phasefield_field_io)

if(MSVC)
    target_compile_options(phasefield_common PRIVATE /W4 /O2)
else()
    target_compile_options(phasefield_common PRIVATE -O3 -Wall -Wextra -Wpedantic)
endif()
add_executable(phasefield_cpu src/main_cpu.cpp)
target_link_libraries(phasefield_cpu PRIVATE phasefield_common)

# Standalone tool: numerical difference between two full-field files.
add_executable(phasefield_compare src/compare_main.cpp)
target_link_libraries(phasefield_compare PRIVATE phasefield_field_io)
if(NOT MSVC)
    target_compile_options(phasefield_compare PRIVATE -O2 -Wall -Wextra -Wpedantic)
endif()

find_package(OpenMP)
if(OpenMP_CXX_FOUND)
    add_executable(phasefield_omp src/main_omp.cpp src/omp_solver.cpp)
    target_link_libraries(phasefield_omp PRIVATE phasefield_common OpenMP::OpenMP_CXX)
    if(MSVC)
        target_compile_options(phasefield_omp PRIVATE /W4 /O2)
    else()
        target_compile_options(phasefield_omp PRIVATE -O3 -Wall -Wextra -Wpedantic)
    endif()
else()
    message(STATUS "OpenMP not found: skipping phasefield_omp")
endif()

include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    add_executable(phasefield_cuda
        src/main_cuda.cpp
        src/cuda_solver.cu
        src/cuda_dense.cu
        src/cuda_field_transfer.cu
        src/cuda_stream.cu
        src/cuda_snapshots.cu
        src/cuda_sparse.cu
    )
    target_include_directories(phasefield_cuda PRIVATE include src)
    target_link_libraries(phasefield_cuda PRIVATE phasefield_common CUDA::cudart)
    set_target_properties(phasefield_cuda PROPERTIES
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED ON
    )
    target_compile_options(phasefield_cuda PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-O3>
    )
    add_executable(phasefield_grains
        src/grains_main.cu
        src/grain_gpu.cu
        src/grain_input.cpp
        src/grain_tracking.cpp
        src/grain_output.cpp
    )
    target_link_libraries(phasefield_grains PRIVATE phasefield_field_io CUDA::cudart)
    set_target_properties(phasefield_grains PROPERTIES
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED ON
    )
    target_compile_options(phasefield_grains PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-O3>
    )
else()
    message(STATUS "CUDA compiler not found: building the CPU reference only")
endif()
# End of build configuration.
