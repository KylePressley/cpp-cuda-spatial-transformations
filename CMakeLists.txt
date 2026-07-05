cmake_minimum_required(VERSION 3.18)
project(TacticalSpatialTransforms LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED)
add_executable(spatial_transform kernel.cu)

set_target_properties(spatial_transform PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_ARCHITECTURES "75;80;86"
)
