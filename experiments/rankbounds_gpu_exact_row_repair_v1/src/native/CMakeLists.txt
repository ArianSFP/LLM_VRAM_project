cmake_minimum_required(VERSION 3.16)
project(rankbounds_q8_row_backend C CXX)

set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
set(GGML_CPU_ALL_VARIANTS OFF CACHE BOOL "" FORCE)
set(GGML_CPU_REPACK OFF CACHE BOOL "" FORCE)
set(GGML_AVX ON CACHE BOOL "" FORCE)
set(GGML_AVX2 ON CACHE BOOL "" FORCE)
set(GGML_FMA ON CACHE BOOL "" FORCE)
set(GGML_F16C ON CACHE BOOL "" FORCE)
set(GGML_AVX_VNNI OFF CACHE BOOL "" FORCE)
set(GGML_AVX512 OFF CACHE BOOL "" FORCE)
set(GGML_AVX512_VBMI OFF CACHE BOOL "" FORCE)
set(GGML_AVX512_VNNI OFF CACHE BOOL "" FORCE)
set(GGML_AVX512_BF16 OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)

add_subdirectory("${CMAKE_CURRENT_LIST_DIR}/../../vendor/llama.cpp/ggml" "${CMAKE_BINARY_DIR}/ggml")

add_executable(q8_row_backend q8_row_backend.c)
target_include_directories(q8_row_backend PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../vendor/llama.cpp/ggml/include"
    "${CMAKE_CURRENT_LIST_DIR}/../../vendor/llama.cpp/ggml/src"
    "${CMAKE_CURRENT_LIST_DIR}/../../vendor/llama.cpp/ggml/src/ggml-cpu"
)
target_link_libraries(q8_row_backend PRIVATE ggml-cpu)

