cmake_minimum_required(VERSION 3.24)

# Use the configured host compiler or the active C++ toolchain.
if(UNIX AND NOT DEFINED CMAKE_CUDA_HOST_COMPILER)
    if(DEFINED ENV{CUDAHOSTCXX} AND NOT "$ENV{CUDAHOSTCXX}" STREQUAL "")
        set(_fpt_host_compiler "$ENV{CUDAHOSTCXX}")
    elseif(DEFINED CMAKE_CXX_COMPILER AND NOT "${CMAKE_CXX_COMPILER}" STREQUAL "")
        set(_fpt_host_compiler "${CMAKE_CXX_COMPILER}")
    elseif(DEFINED ENV{CXX} AND NOT "$ENV{CXX}" STREQUAL "")
        set(_fpt_host_compiler "$ENV{CXX}")
    else()
        find_program(_fpt_host_compiler NAMES g++ REQUIRED NO_CACHE)
    endif()
    set(CMAKE_CUDA_HOST_COMPILER "${_fpt_host_compiler}" CACHE FILEPATH
        "Host C++ compiler used by nvcc")
endif()
if(UNIX AND CMAKE_CUDA_HOST_COMPILER)
    set(ENV{CUDAHOSTCXX} "${CMAKE_CUDA_HOST_COMPILER}")
    message(STATUS "CUDA host compiler: ${CMAKE_CUDA_HOST_COMPILER}")
endif()

# Double precision atomicAdd requires compute capability 6.0 or higher.
# The defaults target A40 and L40 GPUs.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "86;89" CACHE STRING
        "CUDA architectures for A40 and L40 nodes")
endif()

project(LBMRW_test3Dporous_CUDA_FPT LANGUAGES C CXX CUDA)

# Place the executable in the build directory.
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

set(LBMRW_ROOT "${CMAKE_CURRENT_LIST_DIR}/.." CACHE PATH
    "LBMRW source root containing src/")
# Diagnose an incomplete src deployment before the main source is compiled.
foreach(_required CudaFlowD3Q15.cuh CudaFlowD3Q15.cu D3Q15Core.h Geometry3D.h
        PeriodicDispersionCuda.cuh PeriodicDispersionCuda.cu PeriodicDispersion.h
        FptTailPolicy.h FptClock.h)
    if(NOT EXISTS "${LBMRW_ROOT}/src/${_required}")
        message(FATAL_ERROR "Missing shared 3D source/header: ${LBMRW_ROOT}/src/${_required}")
    endif()
endforeach()
find_package(CUDAToolkit REQUIRED)
# Locate the HDF5 C and high level libraries under the same installation prefix.
set(FPT_HDF5_ROOT "" CACHE PATH "Optional HDF5 installation prefix; otherwise use the loaded h5cc")
# Search for shared libraries directly, without invoking the HDF5 compiler wrapper.
function(fpt_find_hdf5_prefix prefix)
    # Recheck on every configure so a module switch cannot reuse old paths.
    foreach(var FPT_HDF5_INCLUDE_DIR FPT_HDF5_C_LIBRARY FPT_HDF5_HL_LIBRARY)
        unset(${var})
        unset(${var} CACHE)
    endforeach()
    set(CMAKE_FIND_LIBRARY_SUFFIXES "${CMAKE_SHARED_LIBRARY_SUFFIX}")
    find_path(FPT_HDF5_INCLUDE_DIR NAMES hdf5.h
        PATHS "${prefix}"
        PATH_SUFFIXES include include/hdf5/serial include/hdf5/openmpi
        NO_DEFAULT_PATH)
    set(_lib_dirs "${prefix}/lib" "${prefix}/lib64")
    if(CMAKE_LIBRARY_ARCHITECTURE)
        list(APPEND _lib_dirs "${prefix}/lib/${CMAKE_LIBRARY_ARCHITECTURE}"
            "${prefix}/lib/${CMAKE_LIBRARY_ARCHITECTURE}/hdf5/serial"
            "${prefix}/lib/${CMAKE_LIBRARY_ARCHITECTURE}/hdf5/openmpi")
    endif()
    find_library(FPT_HDF5_C_LIBRARY NAMES hdf5 hdf5-shared
        PATHS ${_lib_dirs} NO_DEFAULT_PATH)
    find_library(FPT_HDF5_HL_LIBRARY NAMES hdf5_hl hdf5_hl-shared
        PATHS ${_lib_dirs} NO_DEFAULT_PATH)
    if(FPT_HDF5_INCLUDE_DIR AND
       EXISTS "${FPT_HDF5_INCLUDE_DIR}/hdf5_hl.h" AND
       FPT_HDF5_C_LIBRARY AND FPT_HDF5_HL_LIBRARY)
        set(_fpt_direct_hdf5 TRUE PARENT_SCOPE)
    endif()
endfunction()

set(_fpt_direct_hdf5 FALSE)
set(_hdf5_prefix "")
if(FPT_HDF5_ROOT)
    set(_hdf5_prefix "${FPT_HDF5_ROOT}")
elseif(HDF5_ROOT)
    set(_hdf5_prefix "${HDF5_ROOT}")
elseif(DEFINED ENV{HDF5_ROOT} AND NOT "$ENV{HDF5_ROOT}" STREQUAL "")
    set(_hdf5_prefix "$ENV{HDF5_ROOT}")
else()
    unset(_fpt_h5cc CACHE)
    find_program(_fpt_h5cc NAMES h5cc h5pcc)
    if(_fpt_h5cc)
        get_filename_component(_hdf5_bin "${_fpt_h5cc}" DIRECTORY)
        get_filename_component(_hdf5_prefix "${_hdf5_bin}/.." ABSOLUTE)
    endif()
endif()

if(UNIX AND _hdf5_prefix)
    fpt_find_hdf5_prefix("${_hdf5_prefix}")
endif()

if(_fpt_direct_hdf5)
    set(HDF5_INCLUDE_DIRS "${FPT_HDF5_INCLUDE_DIR}")
    set(HDF5_LIBRARIES "${FPT_HDF5_C_LIBRARY}")
    set(HDF5_HL_LIBRARIES "${FPT_HDF5_HL_LIBRARY}")
    set(HDF5_DEFINITIONS "")

    # Parallel HDF5 requires MPI headers and the MPI C library.
    file(STRINGS "${FPT_HDF5_INCLUDE_DIR}/H5pubconf.h" _parallel_hdf5
        REGEX "^#[ \t]*define[ \t]+H5_HAVE_PARALLEL[ \t]+1([ \t]|$)")
    if(_parallel_hdf5)
        find_package(MPI REQUIRED COMPONENTS C)
        list(APPEND HDF5_LIBRARIES MPI::MPI_C)
    endif()

    # Verify the actual headers and both APIs with the selected compiler.
    include(CheckCSourceCompiles)
    set(CMAKE_REQUIRED_INCLUDES ${HDF5_INCLUDE_DIRS})
    set(CMAKE_REQUIRED_LIBRARIES ${HDF5_HL_LIBRARIES} ${HDF5_LIBRARIES})
    unset(FPT_HDF5_LINK_OK CACHE)
    check_c_source_compiles("
        #include <hdf5.h>
        #include <hdf5_hl.h>
        int main(void) {
            hid_t f = H5Fcreate(\"probe.h5\", H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
            hsize_t dims[1] = {1};
            double value[1] = {0.0};
            herr_t rc = H5LTmake_dataset_double(f, \"probe\", 1, dims, value);
            H5Fclose(f);
            return rc < 0;
        }" FPT_HDF5_LINK_OK)
    unset(CMAKE_REQUIRED_INCLUDES)
    unset(CMAKE_REQUIRED_LIBRARIES)
    if(NOT FPT_HDF5_LINK_OK)
        message(FATAL_ERROR
            "HDF5 files were located but the C/HL compile-and-link test failed. "
            "Check the loaded compiler/runtime modules and CMakeFiles configure logs. "
            "Include: ${HDF5_INCLUDE_DIRS}; libraries: ${HDF5_HL_LIBRARIES};${HDF5_LIBRARIES}")
    endif()
    message(STATUS "HDF5 discovery: direct shared libraries from ${_hdf5_prefix}")
else()
    if(FPT_HDF5_ROOT)
        message(FATAL_ERROR
            "FPT_HDF5_ROOT=${FPT_HDF5_ROOT} must contain hdf5.h, hdf5_hl.h "
            "and both shared libraries libhdf5 and libhdf5_hl.")
    endif()
    # Retain standard discovery for other installation layouts.
    set(HDF5_NO_FIND_PACKAGE_CONFIG_FILE TRUE)
    set(HDF5_USE_STATIC_LIBRARIES OFF)
    find_package(HDF5 MODULE REQUIRED COMPONENTS C HL)
    message(STATUS "HDF5 discovery: FindHDF5 module (${HDF5_VERSION})")
endif()


add_library(lbmrw_flow3d_cuda STATIC "${LBMRW_ROOT}/src/CudaFlowD3Q15.cu")
target_include_directories(lbmrw_flow3d_cuda PUBLIC "${LBMRW_ROOT}/src")
target_link_libraries(lbmrw_flow3d_cuda PUBLIC CUDA::cudart)
set_target_properties(lbmrw_flow3d_cuda PROPERTIES CUDA_SEPARABLE_COMPILATION ON)

add_library(lbmrw_particle_cuda STATIC "${LBMRW_ROOT}/src/PeriodicDispersionCuda.cu")
target_include_directories(lbmrw_particle_cuda PUBLIC "${LBMRW_ROOT}/src")
target_link_libraries(lbmrw_particle_cuda PUBLIC CUDA::cudart)
set_target_properties(lbmrw_particle_cuda PROPERTIES CUDA_SEPARABLE_COMPILATION ON)

add_executable(cuda_fpt_residence_3d cuda_fpt_residence_3d.cu)
target_include_directories(cuda_fpt_residence_3d PRIVATE
    "${LBMRW_ROOT}/src" ${HDF5_INCLUDE_DIRS})
target_link_libraries(cuda_fpt_residence_3d PRIVATE
    lbmrw_flow3d_cuda lbmrw_particle_cuda
    ${HDF5_HL_LIBRARIES} ${HDF5_LIBRARIES})
target_compile_definitions(cuda_fpt_residence_3d PRIVATE USE_HDF5)
target_compile_options(cuda_fpt_residence_3d PRIVATE ${HDF5_DEFINITIONS})

# Preserve absolute HDF5 library paths for the compute-node runtime.
set(_fpt_hdf5_runtime_dirs "")
foreach(_library IN LISTS HDF5_HL_LIBRARIES HDF5_LIBRARIES)
    if(IS_ABSOLUTE "${_library}")
        get_filename_component(_library_dir "${_library}" DIRECTORY)
        list(APPEND _fpt_hdf5_runtime_dirs "${_library_dir}")
    endif()
endforeach()
list(REMOVE_DUPLICATES _fpt_hdf5_runtime_dirs)
set_property(TARGET cuda_fpt_residence_3d APPEND PROPERTY BUILD_RPATH "${_fpt_hdf5_runtime_dirs}")
set_target_properties(cuda_fpt_residence_3d PROPERTIES
    INSTALL_RPATH "${_fpt_hdf5_runtime_dirs}" INSTALL_RPATH_USE_LINK_PATH TRUE)
message(STATUS "HDF5 include: ${HDF5_INCLUDE_DIRS}")
message(STATUS "HDF5 C library: ${HDF5_LIBRARIES}")
message(STATUS "HDF5 HL library: ${HDF5_HL_LIBRARIES}")

message(STATUS "LBMRW test3Dporous CUDA FPT root: ${LBMRW_ROOT}")
message(STATUS "Legacy MechSys targets are excluded from this build")

message(STATUS "3D geometry reader: src/Geometry3D.h; flow: CUDA MRT-D3Q15")
