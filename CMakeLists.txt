cmake_minimum_required(VERSION 3.18)

project(ozaki
    VERSION 1.0.0
    DESCRIPTION "Ozaki Scheme II FP64 DGEMM Emulation Library & Combinatorial Scheme Optimizer"
    LANGUAGES CXX)

option(OZAKI_BUILD_TESTS "Build unit test suite" ON)
set(OZAKI_ENABLE_CUDA "AUTO" CACHE STRING "Enable CUDA/cuBLASLt backend: AUTO, ON, OFF")
set_property(CACHE OZAKI_ENABLE_CUDA PROPERTY STRINGS AUTO ON OFF)

# Auto-detect the host GPU architecture when not explicitly specified by the user
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
    if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.24")
        set(CMAKE_CUDA_ARCHITECTURES "native" CACHE STRING "CUDA SM architectures (default: native host GPU)")
    else()
        set(CMAKE_CUDA_ARCHITECTURES "all-major" CACHE STRING "CUDA SM architectures")
    endif()
endif()

# Detect / enable CUDA
set(OZAKI_USE_CUDA OFF)
if(OZAKI_ENABLE_CUDA STREQUAL "ON")
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    set(OZAKI_USE_CUDA ON)
elseif(OZAKI_ENABLE_CUDA STREQUAL "AUTO")
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        find_package(CUDAToolkit QUIET)
        if(CUDAToolkit_FOUND)
            set(OZAKI_USE_CUDA ON)
        endif()
    endif()
endif()

if(OZAKI_USE_CUDA)
    message(STATUS "ozaki: CUDA backend ENABLED (architectures: ${CMAKE_CUDA_ARCHITECTURES}, CUDA ${CUDAToolkit_VERSION})")
else()
    message(STATUS "ozaki: CUDA backend DISABLED (building portable C++17 CPU core + optimizer + certifier)")
endif()

# Core C++17 library sources
set(OZAKI_CORE_SOURCES
    src/bigint.cpp
    src/alphabet.cpp
    src/form.cpp
    src/exactness.cpp
    src/optimizer.cpp
    src/certifier.cpp
    src/crt.cpp
    src/cpu_backend.cpp
    src/engine.cpp
    src/blas_dropin.cpp
    src/signal_ops.cpp
    src/small_solver.cpp
)

if(OZAKI_USE_CUDA)
    list(APPEND OZAKI_CORE_SOURCES
        src/cuda/cuda_kernels.cu
        src/cuda/cuda_backend.cu
        src/cuda/cublas_dropin.cu
        src/cuda/cuda_signal_ops.cu
        src/cuda/cuda_small_solver.cu
    )
else()
    list(APPEND OZAKI_CORE_SOURCES
        src/cuda/cuda_stub.cpp
    )
endif()

add_library(ozaki ${OZAKI_CORE_SOURCES})
add_library(ozaki::ozaki ALIAS ozaki)

target_compile_features(ozaki PUBLIC cxx_std_17)
set_target_properties(ozaki PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
    POSITION_INDEPENDENT_CODE ON
)

target_include_directories(ozaki
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)

if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(ozaki PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>
    )
endif()

if(OZAKI_USE_CUDA)
    set_target_properties(ozaki PROPERTIES
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED ON
        CUDA_SEPARABLE_COMPILATION OFF
    )
    target_compile_definitions(ozaki PUBLIC OZAKI_ENABLE_CUDA=1)
    target_link_libraries(ozaki PUBLIC CUDA::cudart CUDA::cublas CUDA::cublasLt)
    target_compile_options(ozaki PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -O3>
    )
endif()

find_package(Threads REQUIRED)
target_link_libraries(ozaki PUBLIC Threads::Threads)

# Unit tests
if(OZAKI_BUILD_TESTS)
    enable_testing()

    set(OZAKI_CPU_TESTS
        test_bigint
        test_alphabet
        test_form
        test_exactness
        test_optimizer
        test_certifier
        test_crt
        test_engine
        test_blas_dropin
        test_signal_ops
        test_double_float
    )

    foreach(test_name ${OZAKI_CPU_TESTS})
        add_executable(${test_name} tests/${test_name}.cpp)
        target_link_libraries(${test_name} PRIVATE ozaki::ozaki)
        set_target_properties(${test_name} PROPERTIES
            CXX_STANDARD 17
            CXX_STANDARD_REQUIRED ON
            CXX_EXTENSIONS OFF
        )
        add_test(NAME ${test_name} COMMAND ${test_name})
    endforeach()

    if(OZAKI_USE_CUDA)
        add_executable(test_cuda_dgemm tests/test_cuda_dgemm.cu)
        target_link_libraries(test_cuda_dgemm PRIVATE ozaki::ozaki CUDA::cudart CUDA::cublas CUDA::cublasLt)
        set_target_properties(test_cuda_dgemm PROPERTIES
            CUDA_STANDARD 17
            CUDA_STANDARD_REQUIRED ON
        )
        add_test(NAME test_cuda_dgemm COMMAND test_cuda_dgemm)

        add_executable(test_cuda_signal_ops tests/test_cuda_signal_ops.cu)
        target_link_libraries(test_cuda_signal_ops PRIVATE ozaki::ozaki CUDA::cudart)
        set_target_properties(test_cuda_signal_ops PROPERTIES
            CUDA_STANDARD 17
            CUDA_STANDARD_REQUIRED ON
        )
        add_test(NAME test_cuda_signal_ops COMMAND test_cuda_signal_ops)

        add_executable(test_cuda_signal_2d_sweep tests/test_cuda_signal_2d_sweep.cu)
        target_link_libraries(test_cuda_signal_2d_sweep PRIVATE ozaki::ozaki CUDA::cudart)
        set_target_properties(test_cuda_signal_2d_sweep PROPERTIES
            CUDA_STANDARD 17
            CUDA_STANDARD_REQUIRED ON
        )
        add_test(NAME test_cuda_signal_2d_sweep COMMAND test_cuda_signal_2d_sweep)

        add_executable(test_cuda_emulation tests/test_cuda_emulation.cu)
        target_link_libraries(test_cuda_emulation PRIVATE ozaki::ozaki CUDA::cudart)
        set_target_properties(test_cuda_emulation PROPERTIES
            CUDA_STANDARD 17
            CUDA_STANDARD_REQUIRED ON
        )
        add_test(NAME test_cuda_emulation COMMAND test_cuda_emulation)
    endif()
endif()

# Install & CMake package export (for easy find_package(ozaki) in downstream projects)
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

install(TARGETS ozaki
    EXPORT ozakiTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)
install(DIRECTORY include/ozaki DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

install(EXPORT ozakiTargets
    FILE ozakiTargets.cmake
    NAMESPACE ozaki::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/ozaki
)

configure_package_config_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/cmake/ozakiConfig.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/ozakiConfig.cmake
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/ozaki
)

write_basic_package_version_file(
    ${CMAKE_CURRENT_BINARY_DIR}/ozakiConfigVersion.cmake
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)

install(FILES
    ${CMAKE_CURRENT_BINARY_DIR}/ozakiConfig.cmake
    ${CMAKE_CURRENT_BINARY_DIR}/ozakiConfigVersion.cmake
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/ozaki
)
