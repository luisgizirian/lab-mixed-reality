cmake_minimum_required(VERSION 3.18)
project(GPUBoids LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(USE_UNIFORM_GRID "Enable uniform grid neighbor search optimization" ON)

# Allow user to specify build type
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# CUDA settings
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Ampere tuning flags (sm_86 for some Ampere cards, adjust if needed)
if (NOT DEFINED CUDA_ARCH)
  set(CUDA_ARCH 86)
endif()
set(CMAKE_CUDA_ARCHITECTURES ${CUDA_ARCH})

find_package(CUDAToolkit REQUIRED)

add_library(boids_lib
  src/boids.cu
)

target_include_directories(boids_lib PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include ${CUDAToolkit_INCLUDE_DIRS})

if(USE_UNIFORM_GRID)
  target_compile_definitions(boids_lib PUBLIC USE_UNIFORM_GRID=1)
endif()

add_executable(gpu_boids src/main.cpp)

set_target_properties(boids_lib PROPERTIES POSITION_INDEPENDENT_CODE ON)

set_source_files_properties(src/boids.cu PROPERTIES LANGUAGE CUDA)

# Faster math
target_compile_options(boids_lib PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>)

# Link
target_link_libraries(gpu_boids PRIVATE boids_lib CUDA::cudart)

# Install target (optional)
install(TARGETS gpu_boids RUNTIME DESTINATION bin)

message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")
message(STATUS "CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}")
message(STATUS "Uniform grid: ${USE_UNIFORM_GRID}")
