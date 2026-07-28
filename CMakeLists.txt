cmake_minimum_required(VERSION 3.15)
project(WireBrain CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Directorios de cabecera
include_directories(include)

# Configurar el directorio de salida de los binarios directamente en la raiz del proyecto
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR})
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR})

# 1. Biblioteca Dinamica (DLL)
add_library(wirebrain SHARED
    src/Matrix.cpp
    src/NeuralNetwork.cpp
    src/api.cpp
)
set_target_properties(wirebrain PROPERTIES PREFIX "")

if(WIN32)
    target_link_options(wirebrain PRIVATE -static)
endif()

# 2. Ejecutable de pruebas
add_executable(main
    src/Matrix.cpp
    src/NeuralNetwork.cpp
    src/Dataset.cpp
    src/main.cpp
)
