set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED TRUE)

if (OPTIMIZE_LINK_TIME)
    if (MSVC)
        include(CheckIPOSupported)
        check_ipo_supported(RESULT ipo_supported_result LANGUAGES C CXX)
        if (ipo_supported_result)
            set(CMAKE_INTERPROCEDURAL_OPTIMIZATION TRUE)
            message(STATUS "Using link-time optimization")
        else()
            message(FATAL_ERROR "Compiler does not support link-time optimization")
        endif()
    else()
        # Use plain -flto (fat objects) to match the autotools build.
        # Set as variables applied to asycore, settings objects and all
        # subdirectory targets (gc, vma, prc, tinyexr). Diagnostic builds
        # confirmed the forked 3D render child (-noV) works with those targets
        # under LTO, so the earlier per-target exclusion was a red herring and
        # LTO is now applied uniformly.
        set(ASY_LTO_COMPILE_OPTIONS -flto)
        set(ASY_LTO_LINK_OPTIONS -flto)
        message(STATUS "Using link-time optimization (-flto, all targets)")
    endif()
endif()

if (TARGET_X86_64_V3_OR_HIGHER STREQUAL "ON")
    if (MSVC)
        add_compile_options(/arch:AVX2)
    else()
        add_compile_options(-march=x86-64-v3)
    endif()
    message(STATUS "x86-64-v3 targeting: forced ON")
elseif (TARGET_X86_64_V3_OR_HIGHER STREQUAL "OFF")
    message(STATUS "x86-64-v3 targeting: disabled")
else()
    # AUTO: detect AVX2 support on the build CPU
    set(ACCEPTABLE_X86_ARCHITECTURE_FLAGS AMD64 x86 x86_64 x86-64 i386 i686)
    if (NOT CMAKE_SYSTEM_PROCESSOR IN_LIST ACCEPTABLE_X86_ARCHITECTURE_FLAGS)
        message(STATUS "Not an x86 architecture (${CMAKE_SYSTEM_PROCESSOR}), x86-64-v3 targeting not applicable")
    elseif (MSVC AND CMAKE_SIZEOF_VOID_P EQUAL 4)
        # /arch:AVX2, and the _xgetbv the probe relies on, are x64-only.
        message(STATUS "32-bit MSVC build, x86-64-v3 targeting not applicable")
    else()
        # MSVC has no __builtin_cpu_supports, so ask the CPU and the OS
        # directly: XCR0 bits 1 and 2 report whether the OS has enabled the
        # SSE/AVX state AVX2 needs (bits 5-7 are AVX-512 state, so they must not
        # be part of this test). Merely compiling an intrinsics test would pass
        # on any x64 host and force /arch:AVX2 everywhere. The source is kept in
        # a variable so the run test and the fallback compile test below agree.
        if (MSVC)
            set(ASY_AVX2_PROBE_SOURCE "
                #include <intrin.h>
                int main() {
                    int info[4];
                    __cpuidex(info, 1, 0);
                    if (!(info[2] & (1 << 27)) || !(info[2] & (1 << 28))) return 1;
                    __cpuidex(info, 7, 0);
                    if (!(info[1] & (1 << 5))) return 1;
                    return (_xgetbv(0) & 0x6) == 0x6 ? 0 : 1;
                }
            ")
            include(CheckCXXSourceRuns)
            check_cxx_source_runs("${ASY_AVX2_PROBE_SOURCE}" HAVE_BUILD_CPU_AVX2)
        else()
            set(ASY_AVX2_PROBE_SOURCE "
                #include <stdlib.h>
                int main() {
                    return __builtin_cpu_supports(\"avx2\") ? 0 : 1;
                }
            ")
            include(CheckCSourceRuns)
            check_c_source_runs("${ASY_AVX2_PROBE_SOURCE}" HAVE_BUILD_CPU_AVX2)
        endif()

        if (HAVE_BUILD_CPU_AVX2)
            if (MSVC)
                add_compile_options(/arch:AVX2)
                message(STATUS "Build CPU supports AVX2, targeting x86-64-v3 (/arch:AVX2)")
            else()
                include(CheckCCompilerFlag)
                check_c_compiler_flag(-march=x86-64-v3 COMPILER_SUPPORTS_X86_64_V3)
                if (COMPILER_SUPPORTS_X86_64_V3)
                    add_compile_options(-march=x86-64-v3)
                    message(STATUS "Build CPU supports AVX2, targeting x86-64-v3")
                else()
                    message(STATUS "Build CPU supports AVX2 but compiler lacks -march=x86-64-v3, using baseline")
                endif()
            endif()
        else()
            # A probe that does not compile answers the same as one that ran and
            # said no, so compile it separately to tell the cases apart.
            if (MSVC)
                include(CheckCXXSourceCompiles)
                check_cxx_source_compiles("${ASY_AVX2_PROBE_SOURCE}" ASY_AVX2_PROBE_BUILDS)
            else()
                include(CheckCSourceCompiles)
                check_c_source_compiles("${ASY_AVX2_PROBE_SOURCE}" ASY_AVX2_PROBE_BUILDS)
            endif()
            if (ASY_AVX2_PROBE_BUILDS)
                message(STATUS "Build CPU does not support AVX2, using baseline x86-64")
            else()
                message(STATUS "AVX2 probe is not compilable with this toolchain, using baseline x86-64")
            endif()
        endif()
    endif()
endif()
