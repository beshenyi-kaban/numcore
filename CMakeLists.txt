cmake_minimum_required(VERSION 3.16)
project(numcore VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Compiler warnings
if (MSVC)
    add_compile_options(/W4)
else()
    add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# ---- Interface (header-only) library ----------------------------------------

add_library(numcore INTERFACE)
target_include_directories(numcore INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

# ---- Examples ----------------------------------------------------------------

add_executable(linear_regression examples/linear_regression.cpp)
target_link_libraries(linear_regression PRIVATE numcore)

add_executable(pca_demo examples/pca_demo.cpp)
target_link_libraries(pca_demo PRIVATE numcore)

# ---- Tests -------------------------------------------------------------------

enable_testing()

add_executable(numcore_tests tests/test_suite.cpp)
target_link_libraries(numcore_tests PRIVATE numcore)

add_test(NAME numcore_tests COMMAND numcore_tests)

# ---- Install -----------------------------------------------------------------

include(GNUInstallDirs)

install(TARGETS numcore EXPORT numcoreTargets)
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(EXPORT numcoreTargets
    FILE numcoreTargets.cmake
    NAMESPACE numcore::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/numcore
)
