cmake_minimum_required(VERSION 3.15)
project(fast_text_splitter LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 CONFIG REQUIRED)
find_package(Threads REQUIRED)

pybind11_add_module(_core cpp/bindings.cpp cpp/splitter.cpp)
target_include_directories(_core PRIVATE cpp)
target_link_libraries(_core PRIVATE Threads::Threads)
install(TARGETS _core DESTINATION fast_text_splitter)
