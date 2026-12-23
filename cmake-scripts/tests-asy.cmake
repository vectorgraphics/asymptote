# ---- asy tests ------

set(ASY_ASYLANG_TEST_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/tests)
set(ASY_ASYLANG_TEST_SCRATCH_DIR ${ASY_ASYLANG_TEST_ROOT}/out/)

add_test(
        NAME bundled.asy.checktests
        COMMAND ${PY3_INTERPRETER} ${ASY_ASYLANG_TEST_ROOT}/run_asy_tests.py
            --asy $<TARGET_FILE:asy>
            --asy-base-dir=${ASY_BUILD_BASE_DIR}
        WORKING_DIRECTORY ${ASY_ASYLANG_TEST_ROOT}
)
set_property(
        TEST bundled.asy.checktests
        PROPERTY LABELS asy-check-tests
)

set_property(
        TARGET asy
        APPEND
        PROPERTY ADDITIONAL_CLEAN_FILES ${ASY_ASYLANG_TEST_SCRATCH_DIR}
)

add_test(
        NAME bundled.asy.collections_errors
        COMMAND ${PY3_INTERPRETER} ${ASY_ASYLANG_TEST_ROOT}/test_collections_errors.py
            --asy $<TARGET_FILE:asy>
            --asy-base-dir=${ASY_BUILD_BASE_DIR}
        WORKING_DIRECTORY ${ASY_ASYLANG_TEST_ROOT}
)
set_property(
        TEST bundled.asy.collections_errors
        PROPERTY LABELS asy-check-tests
)

add_test(
        NAME bundled.asy.surface_errors
        COMMAND ${PY3_INTERPRETER} ${ASY_ASYLANG_TEST_ROOT}/test_surface_errors.py
            --asy $<TARGET_FILE:asy>
            --asy-base-dir=${ASY_BUILD_BASE_DIR}
        WORKING_DIRECTORY ${ASY_ASYLANG_TEST_ROOT}
)
set_property(
        TEST bundled.asy.surface_errors
        PROPERTY LABELS asy-check-tests
)

# ---- getExecutablePath() smoke test ------
# Exercises the <exedir>/base candidate on its own, and is the prerequisite for
# any wider sysdir test: a wrong exedir would invalidate every case of one.
add_test(
        NAME bundled.asy.executable_path
        COMMAND ${PY3_INTERPRETER} ${ASY_ASYLANG_TEST_ROOT}/test_executable_path.py
            --asy $<TARGET_FILE:asy>
            --asy-base-dir ${ASY_BUILD_BASE_DIR}
        WORKING_DIRECTORY ${ASY_ASYLANG_TEST_ROOT}
)
set_property(
        TEST bundled.asy.executable_path
        PROPERTY LABELS asy-check-tests
)

# ---- sysdir-resolution matrix ------
# Covers the whole resolver, not just the one candidate above: decoy layouts,
# launch routes, the -sysdir / -dir / ASYMPTOTE_SYSDIR overrides and the
# compiled-in fallback.  The ctan/* rows need asy-ctan, which
# asy-with-basefiles does not pull in -- hence asy-check-test-deps; without it
# those rows report themselves skipped and the rest still run.
# Pass --compiled-in only when the compiled-in sysdir is the build's own base
# directory.  When it points elsewhere (e.g. a system install) the fallback
# scenario would mix binary and base-file versions, which is meaningless.
# Omitting the flag lets test_relocatable.py take the safe resolution-only
# path for the fallback (see a54202b).
if(ASYMPTOTE_SYSDIR_VALUE STREQUAL "${ASY_BUILD_BASE_DIR}")
    set(_ASY_RELOC_COMPILED_IN "--compiled-in=${ASYMPTOTE_SYSDIR_VALUE}")
else()
    set(_ASY_RELOC_COMPILED_IN "")
endif()
add_test(
        NAME bundled.asy.relocatable
        COMMAND ${PY3_INTERPRETER} ${ASY_ASYLANG_TEST_ROOT}/test_relocatable.py
            --asy $<TARGET_FILE:asy>
            --asy-base-dir ${ASY_BUILD_BASE_DIR}
            --asy-ctan $<TARGET_FILE:asy-ctan>
            ${_ASY_RELOC_COMPILED_IN}
        WORKING_DIRECTORY ${ASY_ASYLANG_TEST_ROOT}
)
set_property(
        TEST bundled.asy.relocatable
        PROPERTY LABELS asy-check-tests
)

# ---- TeX Live license lookup ------
# asy-ctan finds its license files under kpsewhich's TEXMFMAIN.  Needs
# asy-check-test-deps for asy-ctan; without it the test reports a skip.
add_test(
        NAME bundled.asy.texlive_licenses
        COMMAND ${PY3_INTERPRETER} ${ASY_ASYLANG_TEST_ROOT}/test_texlive_licenses.py
            --asy $<TARGET_FILE:asy>
            --asy-ctan $<TARGET_FILE:asy-ctan>
            --licenses ${ASY_BUILD_LICENSES_DIR}
        WORKING_DIRECTORY ${ASY_ASYLANG_TEST_ROOT}
)
set_tests_properties(
        bundled.asy.texlive_licenses
        PROPERTIES LABELS asy-check-tests SKIP_RETURN_CODE 77
)

add_test(
        NAME bundled.asy.render3d
        COMMAND ${PY3_INTERPRETER} ${ASY_ASYLANG_TEST_ROOT}/test_render3d.py
            --asy $<TARGET_FILE:asy>
            --asy-base-dir=${ASY_BUILD_BASE_DIR}
        WORKING_DIRECTORY ${ASY_ASYLANG_TEST_ROOT}
)
set_tests_properties(
        bundled.asy.render3d
        PROPERTIES LABELS asy-check-tests SKIP_RETURN_CODE 77
)
