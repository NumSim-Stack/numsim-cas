cmake_minimum_required(VERSION 3.22)

project(numsim_tenscas_test)

enable_testing()
include(CTest)

# GoogleTest v1.15.2: installed, else fetched.
include(NumSimGoogleTest)
numsim_googletest()

# Kept instead of numsim_add_test: the sanitizer build instruments the library
# too (NUMSIM_TENSCAS_SANITIZERS), and each suite also runs once as a whole process.
include(GoogleTest)
# GTest::gtest is provided both by find_package(GTest) and by googletest's
# own CMake; the bare `gtest` name only exists in the latter and otherwise
# degrades to a raw -lgtest link flag.
macro(add_numsim_tenscas_test TARGET_NAME)
    add_executable(${TARGET_NAME} ${ARGN})
    target_link_libraries(${TARGET_NAME} PRIVATE GTest::gtest NumSim_TensCAS)
    gtest_discover_tests(${TARGET_NAME} DISCOVERY_TIMEOUT 30)
endmacro()

# The test headers are compiled in a few units grouped by area: fewer than one
# per header for the clean build, more than one for the rebuild after an edit.
# A new test header is one #include line in the matching units/*.cpp.
file(GLOB NUMSIM_TENSCAS_TEST_HEADERS CONFIGURE_DEPENDS "*.h")
file(GLOB NUMSIM_TENSCAS_TEST_UNITS CONFIGURE_DEPENDS "units/*.cpp")
# Headers without tests of their own; the fuzz headers belong to another binary.
set(NUMSIM_TENSCAS_TEST_HELPERS
    cas_test_helpers.h
    NumericalDiffHelpers.h
    ScalarFixture.h
    ScalarProgramHelpers.h
    SealTestHelpers.h
    TensorDataHelpers.h
)
include(${CMAKE_CURRENT_SOURCE_DIR}/CheckTestUnits.cmake)
numsim_tenscas_check_test_units("${NUMSIM_TENSCAS_TEST_HEADERS}"
    "${NUMSIM_TENSCAS_TEST_HELPERS}"
    "${NUMSIM_TENSCAS_TEST_UNITS};${CMAKE_CURRENT_SOURCE_DIR}/main.cpp")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    ${NUMSIM_TENSCAS_TEST_UNITS} ${CMAKE_CURRENT_SOURCE_DIR}/main.cpp)

add_numsim_tenscas_test(numsim_tenscas_test
    main.cpp
    ${NUMSIM_TENSCAS_TEST_UNITS}
    ${NUMSIM_TENSCAS_TEST_HEADERS}
)
target_include_directories(numsim_tenscas_test
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

add_numsim_tenscas_test(numsim_tenscas_fuzz_test
    FuzzyTensorDiffTest.cpp
    cas_test_helpers.h
)

add_numsim_tenscas_test(numsim_tenscas_library_constant_test LibraryConstantTest.cpp)

# Changes the global depth limit and starts a thread with a small stack.
add_numsim_tenscas_test(numsim_tenscas_depth_limit_test ExpressionDepthTest.cpp)

# Differential value sweep; its test-side library lives in sweep/.
file(GLOB NUMSIM_TENSCAS_SWEEP_HEADERS CONFIGURE_DEPENDS "sweep/*.h")
add_numsim_tenscas_test(numsim_tenscas_sweep_test
    ValueSweepTest.cpp
    ${NUMSIM_TENSCAS_SWEEP_HEADERS}
)
# Debug builds sweep the first fifth of the recipes to stay within a minute.
target_compile_definitions(numsim_tenscas_sweep_test
    PRIVATE $<$<CONFIG:Debug>:NUMSIM_TENSCAS_SWEEP_DIVISOR=5>)

# Replaces the global operator new to count allocations, so it has its own
# executable. A Windows DLL allocates through its own operator new, which
# the replacement does not reach.
if(NOT (WIN32 AND BUILD_SHARED_LIBS))
  add_numsim_tenscas_test(numsim_tenscas_complexity_test ComplexityTest.cpp)
  numsim_target_warnings(numsim_tenscas_complexity_test WERROR)
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(numsim_tenscas_complexity_test PRIVATE -Wuninitialized -Werror=uninitialized -pedantic)
  elseif(CMAKE_CXX_COMPILER_ID MATCHES "MSVC")
    target_compile_options(numsim_tenscas_complexity_test PRIVATE /WX /bigobj /Zc:preprocessor)
  endif()
endif()

# The version test compares version.h with these. The parent's version is named
# explicitly: the project() call above resets PROJECT_VERSION.
target_compile_definitions(numsim_tenscas_test PRIVATE
    NUMSIM_TENSCAS_EXPECTED_VERSION="${NumSim_TensCAS_VERSION}"
    NUMSIM_TENSCAS_EXPECTED_VERSION_MAJOR=${NumSim_TensCAS_VERSION_MAJOR}
    NUMSIM_TENSCAS_EXPECTED_VERSION_MINOR=${NumSim_TensCAS_VERSION_MINOR}
    NUMSIM_TENSCAS_EXPECTED_VERSION_PATCH=${NumSim_TensCAS_VERSION_PATCH})

# Lets the umbrella-header coverage test walk the shipped headers.
target_compile_definitions(numsim_tenscas_test
    PRIVATE NUMSIM_TENSCAS_INCLUDE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../include")

foreach(target numsim_tenscas_test numsim_tenscas_fuzz_test numsim_tenscas_library_constant_test
        numsim_tenscas_sweep_test numsim_tenscas_depth_limit_test)
    numsim_target_warnings(${target} WERROR)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(${target} PRIVATE -Wuninitialized -Werror=uninitialized -pedantic -Wno-error=comment -Wno-error=overloaded-virtual -Wno-error=pessimizing-move)
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "MSVC")
        target_compile_options(${target} PRIVATE /WX /bigobj /Zc:preprocessor)
    endif()
endforeach()

# Parser tests (issue #214) — only enabled when the parser is built.
# ParserTest.h is always in the source list (for IDE visibility) but
# its body is gated on NUMSIM_TENSCAS_PARSER_ENABLED, defined here.
if(NUMSIM_TENSCAS_BUILD_PARSER)
    target_compile_definitions(numsim_tenscas_test PRIVATE NUMSIM_TENSCAS_PARSER_ENABLED)
    target_link_libraries(numsim_tenscas_test PRIVATE NumSim_TensCAS::Parser)
    # The src-private decimal-literal reader is tested directly.
    target_include_directories(numsim_tenscas_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../src/numsim_tenscas/parser)
    target_compile_definitions(numsim_tenscas_sweep_test PRIVATE NUMSIM_TENSCAS_PARSER_ENABLED)
    target_link_libraries(numsim_tenscas_sweep_test PRIVATE NumSim_TensCAS::Parser)
    target_compile_definitions(numsim_tenscas_depth_limit_test PRIVATE NUMSIM_TENSCAS_PARSER_ENABLED)
    target_link_libraries(numsim_tenscas_depth_limit_test PRIVATE NumSim_TensCAS::Parser)
endif()

# Public API manifest (#615): the dump tool lists the API from the
# library's own lists; the test fails when docs/public_api.json or
# docs/public-api.md is stale. It needs the parser's function registry.
# The header scan fails when a public entry in include/ has no row.
add_test(NAME PublicApi.HeadersAreListed
         COMMAND ${CMAKE_COMMAND} -DSOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}/..
                 -P ${CMAKE_CURRENT_SOURCE_DIR}/public_api/api_coverage.cmake)
# The scan run over planted shapes must report exactly the marked names.
set(NUMSIM_TENSCAS_SCAN_FIXTURE ${CMAKE_CURRENT_SOURCE_DIR}/public_api/scan_fixture)
add_test(NAME PublicApi.HeaderScanFixture
         COMMAND ${CMAKE_COMMAND} -DHEADERS=${NUMSIM_TENSCAS_SCAN_FIXTURE}/planted.txt
                 -DMANIFEST=${NUMSIM_TENSCAS_SCAN_FIXTURE}/manifest.json -Dinternal= -Dunlisted=
                 -P ${CMAKE_CURRENT_SOURCE_DIR}/public_api/api_coverage.cmake)
set_tests_properties(PublicApi.HeaderScanFixture PROPERTIES
  PASS_REGULAR_EXPRESSION
  "missing: baz_error:tenscas_error[;]foo_error:tenscas_error[;]bar_error:tenscas_error[;]plain_class[;]derived_class[;]choice[;]primary_only[;]fn_erf[;]is_after_deprecated[;]is_after_short_detail[;]constrained[;]operator<[;]alias_of[;]small[;]quux[;]swapped[;]qux[;]table[;]limit\n")
add_test(NAME PublicApi.HeaderScanStopsAtUnclosedDetail
         COMMAND ${CMAKE_COMMAND} -DHEADERS=${NUMSIM_TENSCAS_SCAN_FIXTURE}/unclosed.txt
                 -DMANIFEST=${NUMSIM_TENSCAS_SCAN_FIXTURE}/manifest.json -Dinternal= -Dunlisted=
                 -P ${CMAKE_CURRENT_SOURCE_DIR}/public_api/api_coverage.cmake)
set_tests_properties(PublicApi.HeaderScanStopsAtUnclosedDetail PROPERTIES
                     PASS_REGULAR_EXPRESSION "has no closing comment")
if(NUMSIM_TENSCAS_BUILD_PARSER)
  add_executable(numsim_tenscas_public_api_dump public_api/public_api_dump.cpp)
  target_link_libraries(numsim_tenscas_public_api_dump PRIVATE NumSim_TensCAS
                        NumSim_TensCAS::Parser)
  set(NUMSIM_TENSCAS_PUBLIC_API_FILES ${CMAKE_CURRENT_SOURCE_DIR}/../docs/public_api.json
                                  ${CMAKE_CURRENT_SOURCE_DIR}/../docs/public-api.md)
  add_test(NAME PublicApi.ManifestIsCurrent
           COMMAND numsim_tenscas_public_api_dump --check
                   ${NUMSIM_TENSCAS_PUBLIC_API_FILES})
  add_custom_target(update_public_api
    COMMAND numsim_tenscas_public_api_dump --write ${NUMSIM_TENSCAS_PUBLIC_API_FILES}
    COMMENT "Regenerating docs/public_api.json and docs/public-api.md")
endif()

# The changelog assembly script tests itself; skipped without Python.
find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND)
  add_test(NAME Tools.AssembleChangelog
           COMMAND Python3::Interpreter
                   ${CMAKE_CURRENT_SOURCE_DIR}/../tools/assemble_changelog.py
                   --self-test)
endif()

# A sanitizer build must stop on undefined behaviour: the canary overflows a
# signed int and has to fail with a UBSan report.
if(NUMSIM_TENSCAS_SANITIZERS)
  add_executable(numsim_tenscas_sanitizer_canary SanitizerCanary.cpp)
  target_link_libraries(numsim_tenscas_sanitizer_canary PRIVATE NumSim_TensCAS)
  add_test(NAME SanitizerCanary.SignedOverflowStops
           COMMAND ${CMAKE_COMMAND}
                   -DCANARY=$<TARGET_FILE:numsim_tenscas_sanitizer_canary>
                   -P ${CMAKE_CURRENT_SOURCE_DIR}/CheckSanitizerCanary.cmake)
endif()

# Package install smoke test (PR #84): verifies that a downstream consumer
# can find_package(NumSim_TensCAS) from the install tree. Pure CMake test
# (no C++ compilation step). Gated on NUMSIM_TENSCAS_ENABLE_PACKAGE_SMOKE_TEST
# because it requires a fully populated install prefix.
if(NUMSIM_TENSCAS_ENABLE_PACKAGE_SMOKE_TEST)
  add_test(
    NAME numsim_tenscas_package_smoke
    COMMAND
      ${CMAKE_COMMAND}
      -DNUMSIM_TENSCAS_SOURCE_DIR=${CMAKE_SOURCE_DIR}
      -DNUMSIM_TENSCAS_BINARY_DIR=${CMAKE_BINARY_DIR}
      -DTEST_CONFIG=$<CONFIG>
      -P ${CMAKE_CURRENT_SOURCE_DIR}/package_smoke/package_smoke_test.cmake
  )
endif()
