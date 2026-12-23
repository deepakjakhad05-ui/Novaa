cmake_minimum_required(VERSION 3.22.1)
project("llama_nova")

set(CMAKE_CXX_STANDARD 17)
set(LLAMA_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../../llama.cpp")

add_subdirectory("${LLAMA_DIR}" llama_build EXCLUDE_FROM_ALL)

add_library(llama_nova SHARED
    native-lib.cpp
)

target_include_directories(llama_nova PRIVATE
    "${LLAMA_DIR}/include"
    "${LLAMA_DIR}/ggml/include"
)

target_link_libraries(llama_nova
    llama
    ggml
    log
    android
)
