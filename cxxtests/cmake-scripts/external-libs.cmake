# Use directly downloaded library because vcpkg's version has some
# linking issues with windows + clang64-msys2

if (DOWNLOAD_GTEST_FROM_SRC)
    include(FetchContent)
    # A release tarball, not GIT_REPOSITORY. The tag is pinned, so a clone buys
    # nothing, and it leaves a .git directory in the build tree that makes
    # re-configures fragile: FetchContent tries to update the existing checkout
    # on the next run, and anything guarding that .git turns the update into a
    # hard failure. URL_HASH also makes the download verifiable. This matches
    # the winflexbison fetch in cmake-scripts/external-libs.cmake.
    FetchContent_Declare(
            googletest
            URL https://github.com/google/googletest/archive/refs/tags/v1.14.0.tar.gz
            URL_HASH SHA256=8ad598c73ad796e0d8280b082cebd82a630d73e73cd3c70057938a6501bba5d7
    )

    if (WIN32)
        set(gtest_force_shared_crt ON CACHE INTERNAL "Force shared CRT")
    endif()

    FetchContent_MakeAvailable(googletest)
else()
    find_package(GTest REQUIRED)
endif()
