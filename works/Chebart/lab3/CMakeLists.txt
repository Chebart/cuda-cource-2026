cmake_minimum_required(VERSION 3.20)
project(lab3 LANGUAGES CXX CUDA)

find_package(CUDAToolkit REQUIRED)
include(FetchContent)

FetchContent_Declare(
  lodepng
  GIT_REPOSITORY https://github.com/lvandeve/lodepng.git
  GIT_TAG ed6fe5825c6a4fbb7f58ab35a4231c7543cd452a)
FetchContent_MakeAvailable(lodepng)

add_library(lodepng STATIC "${lodepng_SOURCE_DIR}/lodepng.cpp")
target_include_directories(lodepng SYSTEM PUBLIC "${lodepng_SOURCE_DIR}")

add_executable(submission src/main.cu src/kernels_baseline.cu src/kernels_optimized.cu src/utils.cu)
add_executable(submission_baseline EXCLUDE_FROM_ALL src/main.cu src/kernels_baseline.cu
                                                    src/utils.cu)
target_compile_definitions(submission_baseline PRIVATE SOBEL_BASELINE)

foreach(target submission submission_baseline)
  target_include_directories(${target} PRIVATE include)
  target_link_libraries(${target} PRIVATE CUDA::cudart lodepng)
  target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
  set_target_properties(
    ${target}
    PROPERTIES CXX_STANDARD 17
               CXX_STANDARD_REQUIRED ON
               CUDA_STANDARD 17
               CUDA_STANDARD_REQUIRED ON)
endforeach()

if(TARGET CUDA::nppif AND TARGET CUDA::nppc)
  add_library(npp_reference STATIC EXCLUDE_FROM_ALL src/npp_reference.cu)
  target_include_directories(npp_reference PUBLIC include)
  target_link_libraries(npp_reference PUBLIC CUDA::cudart CUDA::nppif CUDA::nppc)
  set_target_properties(npp_reference PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)

  add_executable(check_sobel EXCLUDE_FROM_ALL src/validation.cu src/utils.cu)
  target_link_libraries(check_sobel PRIVATE npp_reference lodepng)
  set_target_properties(check_sobel PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
endif()
