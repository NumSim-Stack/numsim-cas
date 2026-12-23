cmake_minimum_required(VERSION 3.22)

project(numsim_cas_test)

enable_testing()
include(CTest)

# GoogleTest v1.15.2: installed, else fetched.
include(NumSimGoogleTest)
numsim_googletest()

# Kept instead of numsim_add_test: the sanitizer build instruments the library
# too (NUMSIM_CAS_SANITIZERS), and each suite also runs once as a whole process.
include(GoogleTest)
# GTest::gtest is provided both by find_package(GTest) and by googletest's
# own CMake; the bare `gtest` name only exists in the latter and otherwise
# degrades to a raw -lgtest link flag.
macro(add_numsim_cas_test TARGET_NAME)
    add_executable(${TARGET_NAME} ${ARGN})
    target_link_libraries(${TARGET_NAME} PRIVATE GTest::gtest NumSim_CAS)
    gtest_discover_tests(${TARGET_NAME} DISCOVERY_TIMEOUT 30)
endmacro()

# One translation unit per test header, so an edit recompiles only that header.
# Globbed, so a new test header cannot silently drop out; only the headers
# listed here (no tests of their own) and the fuzz headers get no unit.
file(GLOB NUMSIM_CAS_TEST_HEADERS CONFIGURE_DEPENDS "*.h")
set(NUMSIM_CAS_TEST_HELPERS
    cas_test_helpers.h
    NumericalDiffHelpers.h
    ScalarFixture.h
    ScalarProgramHelpers.h
    SealTestHelpers.h
    TensorDataHelpers.h
)
set(NUMSIM_CAS_TEST_SOURCES)
foreach(header_path IN LISTS NUMSIM_CAS_TEST_HEADERS)
    get_filename_component(header ${header_path} NAME)
    if(header IN_LIST NUMSIM_CAS_TEST_HELPERS OR header MATCHES "^Fuzzy")
        continue()
    endif()
    get_filename_component(name ${header} NAME_WE)
    set(source ${CMAKE_CURRENT_BINARY_DIR}/units/${name}.cpp)
    file(CONFIGURE OUTPUT ${source} CONTENT "#include \"${header}\"\n")
    list(APPEND NUMSIM_CAS_TEST_SOURCES ${source})
endforeach()

add_numsim_cas_test(numsim_cas_test
    main.cpp
    ${NUMSIM_CAS_TEST_SOURCES}
    ${NUMSIM_CAS_TEST_HEADERS}
)
target_include_directories(numsim_cas_test
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

add_numsim_cas_test(numsim_cas_fuzz_test
    FuzzyTensorDiffTest.cpp
    cas_test_helpers.h
)

add_numsim_cas_test(numsim_cas_library_constant_test LibraryConstantTest.cpp)

# Lets the umbrella-header coverage test walk the shipped headers.
target_compile_definitions(numsim_cas_test
    PRIVATE NUMSIM_CAS_INCLUDE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../include")

foreach(target numsim_cas_test numsim_cas_fuzz_test numsim_cas_library_constant_test)
    numsim_target_warnings(${target} WERROR)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        # Deprecation warnings stay visible but don't fail the build.
        # Step 7 of the SymPy assumption-system redesign marked the
        # legacy assume(holder, tag) and assume_*(holder) helpers as
        # [[deprecated]] in favor of expression_holder::assumption().
        # ~200 existing test call sites use them and would all become
        # errors under -Werror; downgrade just this one warning so the
        # soft-deprecation signal stays present without breaking CI.
        target_compile_options(${target} PRIVATE -Wuninitialized -Werror=uninitialized -pedantic -Wno-error=comment -Wno-error=overloaded-virtual -Wno-error=pessimizing-move -Wno-error=deprecated-declarations)
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "MSVC")
        target_compile_options(${target} PRIVATE /WX /bigobj /Zc:preprocessor)
    endif()
endforeach()

# Parser tests (issue #214) — only enabled when the parser is built.
# ParserTest.h is always in the source list (for IDE visibility) but
# its body is gated on NUMSIM_CAS_PARSER_ENABLED, defined here.
if(NUMSIM_CAS_BUILD_PARSER)
    target_compile_definitions(numsim_cas_test PRIVATE NUMSIM_CAS_PARSER_ENABLED)
    target_link_libraries(numsim_cas_test PRIVATE NumSim_CAS::Parser)
endif()

# Package install smoke test (PR #84): verifies that a downstream consumer
# can find_package(NumSim_CAS) from the install tree. Pure CMake test
# (no C++ compilation step). Gated on NUMSIM_CAS_ENABLE_PACKAGE_SMOKE_TEST
# because it requires a fully populated install prefix.
if(NUMSIM_CAS_ENABLE_PACKAGE_SMOKE_TEST)
  add_test(
    NAME numsim_cas_package_smoke
    COMMAND
      ${CMAKE_COMMAND}
      -DNUMSIM_CAS_SOURCE_DIR=${CMAKE_SOURCE_DIR}
      -DNUMSIM_CAS_BINARY_DIR=${CMAKE_BINARY_DIR}
      -DTEST_CONFIG=$<CONFIG>
      -P ${CMAKE_CURRENT_SOURCE_DIR}/package_smoke/package_smoke_test.cmake
  )
endif()
