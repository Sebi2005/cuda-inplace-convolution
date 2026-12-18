cmake_minimum_required(VERSION 3.24)

project(CUDAConvolution LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

add_executable(CUDAConvolution main.cu)

set_target_properties(CUDAConvolution PROPERTIES
        CUDA_ARCHITECTURES native
)

add_executable(generate_input generate_input.cpp)