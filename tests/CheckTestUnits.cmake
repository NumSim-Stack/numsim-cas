# Fails the configure unless every test header is included by exactly one unit
# in units/, so none drops out of the build or registers its tests twice.
function(numsim_tenscas_check_test_units headers helpers units)
    set(included)
    foreach(unit IN LISTS units)
        file(STRINGS ${unit} lines REGEX "^#include \"")
        foreach(line IN LISTS lines)
            string(REGEX REPLACE "^#include \"([^\"]+)\".*" "\\1" header "${line}")
            list(APPEND included ${header})
        endforeach()
    endforeach()

    set(errors)
    foreach(header_path IN LISTS headers)
        get_filename_component(header ${header_path} NAME)
        if(header IN_LIST helpers OR header MATCHES "^Fuzzy")
            continue()
        endif()
        set(count 0)
        foreach(entry IN LISTS included)
            if(entry STREQUAL header)
                math(EXPR count "${count} + 1")
            endif()
        endforeach()
        if(NOT count EQUAL 1)
            string(APPEND errors
                "\n  ${header} is included ${count} times by units/*.cpp")
        endif()
        # A test header pulled in by another header would land in a second unit.
        foreach(other_path IN LISTS headers)
            file(STRINGS ${other_path} nested
                 REGEX "^#include \"${header}\"")
            if(nested)
                get_filename_component(other ${other_path} NAME)
                string(APPEND errors "\n  ${other} includes ${header}")
            endif()
        endforeach()
    endforeach()

    if(errors)
        message(FATAL_ERROR
            "Each test header needs exactly one include in tests/units/*.cpp "
            "(or an entry in NUMSIM_TENSCAS_TEST_HELPERS):${errors}")
    endif()
endfunction()
