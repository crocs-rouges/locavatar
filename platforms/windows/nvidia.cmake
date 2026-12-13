# Windows + NVIDIA (CUDA) platform configuration for LocAvatar.
#
# Mirrors platforms/linux/nvidia.cmake: the engine is the same code base, only
# the toolchain and library naming differ.

set(CMAKE_CUDA_ARCHITECTURES 89 CACHE STRING "CUDA architectures (89 for RTX 4090, 120 for RTX 5090)")
enable_language(CUDA)

if(CMAKE_CUDA_ARCHITECTURES MATCHES "(^|;)120" AND CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 12.8)
    message(FATAL_ERROR "The RTX 5090 build requires CUDA Toolkit 12.8 or newer.")
endif()

# MSVC host compiler settings. /bigobj is required by the flash-attention and
# cutlass translation units; /utf-8 keeps source literals intact.
add_compile_options(
    $<$<COMPILE_LANGUAGE:CXX>:/bigobj>
    $<$<COMPILE_LANGUAGE:CXX>:/EHsc>
    $<$<COMPILE_LANGUAGE:CXX>:/utf-8>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/EHsc>
)

# OpenSSL is not part of the Windows SDK; point this at a prebuilt package.
set(OPENSSL_ROOT_DIR "" CACHE PATH "OpenSSL installation root (OpenSSL::Crypto is required)")
