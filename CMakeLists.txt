cmake_minimum_required(VERSION 3.18)
project(cuda-matrix-optimizer LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

option(BUILD_TESTS "Build test targets" ON)

set(SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src)
set(INCLUDE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/include)

add_library(cuda_matrix_optimizer STATIC
    ${SRC_DIR}/cpu_matmul.cpp
    ${SRC_DIR}/gpu_matmul_naive.cu
    ${SRC_DIR}/gpu_matmul_optimized.cu
    ${SRC_DIR}/utils.cpp
)

target_include_directories(cuda_matrix_optimizer PUBLIC ${INCLUDE_DIR})
include_directories(/opt/cuda/include)

set_target_properties(cuda_matrix_optimizer PROPERTIES CUDA_SEPARABLE_COMPILATION ON)

add_executable(cuda-matrix-optimizer ${SRC_DIR}/main.cpp)
target_link_libraries(cuda-matrix-optimizer PRIVATE cuda_matrix_optimizer)

if(BUILD_TESTS)
    enable_testing()
    add_executable(test_correctness tests/test_correctness.cpp)
    target_link_libraries(test_correctness PRIVATE cuda_matrix_optimizer)
    add_test(NAME correctness COMMAND test_correctness)
endif()
