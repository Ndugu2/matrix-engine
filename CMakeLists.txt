cmake_minimum_required(VERSION 3.16)
project(matrix_engine CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Release build by default for accurate benchmark numbers
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Aggressive optimisation flags (mirrors real HPC projects)
if(MSVC)
    add_compile_options(/O2 /W4 /arch:AVX2)
else()
    add_compile_options(-O3 -Wall -Wextra -march=native -funroll-loops)
endif()

include_directories(include)

add_executable(matrix_engine
    src/main.cpp
    src/matrix.cpp
    src/benchmark.cpp
)

message(STATUS "Build type : ${CMAKE_BUILD_TYPE}")
message(STATUS "Compiler   : ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}")
