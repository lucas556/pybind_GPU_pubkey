cmake_minimum_required(VERSION 3.24)
project(cuda_prefix_filter LANGUAGES CXX CUDA)

set(PYBIND11_FINDPYTHON ON)
find_package(Python 3.8 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(_cuda_prefix MODULE NO_EXTRAS prefix_filter.cu)
set_target_properties(_cuda_prefix PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
