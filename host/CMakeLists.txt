# Standalone build for the PC-side ModelHost ; not part of the ESP-IDF build.
#   cmake -S host -B host/build
#   cmake --build host/build --config Release
# Run from the repo root so the relative models/ paths resolve
# (Windows: the exe lands in host/build/Release/ModelHost.exe).
cmake_minimum_required(VERSION 3.20)
project(ModelHost CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release) # single-config generators; VS picks via --config
endif()

add_executable(ModelHost ModelHost.cpp)
target_include_directories(ModelHost PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../main
    ${CMAKE_CURRENT_SOURCE_DIR}/../main/tensor
    ${CMAKE_CURRENT_SOURCE_DIR}/../main/llama2)

if(WIN32)
    target_link_libraries(ModelHost PRIVATE ws2_32) # kissnet needs winsock
endif()
