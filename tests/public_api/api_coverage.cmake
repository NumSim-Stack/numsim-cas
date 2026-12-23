cmake_minimum_required(VERSION 3.22)
# Fails when include/ declares, outside a detail namespace, a query, factory
# or helper (is_*, make_*, remove_*, assume_*, P_*) or an error class that
# neither docs/public_api.json nor `internal` below names; an error must also
# be listed with the base its header declares. Deprecated entries are skipped.
# Usage: cmake -DSOURCE_DIR=<repo> -P api_coverage.cmake
set(internal
    # helpers of the simplifiers and the number layer
    is_constant is_constant_one is_constant_zero is_exact is_identity_sum
    is_integer_exponent is_provably_skew is_scalar_constant make_function
    make_tensor_data
    # C++ type tests, not bindable
    is_same is_same_r)

file(READ "${SOURCE_DIR}/docs/public_api.json" manifest)
set(listed)
foreach(key hand_kept parser_functions errors)
  string(JSON count LENGTH "${manifest}" ${key})
  math(EXPR last "${count} - 1")
  foreach(i RANGE ${last})
    string(JSON name GET "${manifest}" ${key} ${i} name)
    if(key STREQUAL "errors")
      string(JSON base GET "${manifest}" ${key} ${i} base)
      string(APPEND name ":${base}")
    endif()
    list(APPEND listed "${name}")
  endforeach()
endforeach()

set(id "[a-zA-Z0-9_]")
set(entry "((is|make|remove|assume)_[a-z0-9_]+|P_[a-z0-9_]+)")
set(found)
file(GLOB_RECURSE headers "${SOURCE_DIR}/include/numsim_cas/*.h")
foreach(header IN LISTS headers)
  file(READ "${header}" text)
  set(text "\n${text}")
  # Cut each detail namespace; clang-format closes it with its name.
  while(text MATCHES "\nnamespace ([a-z_:]*detail) {")
    set(ns "${CMAKE_MATCH_1}")
    string(FIND "${text}" "\nnamespace ${ns} {" begin)
    string(FIND "${text}" "\n} // namespace ${ns}\n" end)
    if(end LESS begin)
      message(FATAL_ERROR "${header}: no end for namespace ${ns}")
    endif()
    string(SUBSTRING "${text}" 0 ${begin} head)
    string(SUBSTRING "${text}" ${end} -1 tail)
    string(LENGTH "\n} // namespace ${ns}" close)
    string(SUBSTRING "${tail}" ${close} -1 tail)
    set(text "${head}${tail}")
  endwhile()
  # Comment out deprecated declarations (attribute, optional line, name).
  string(REGEX REPLACE "\n\\[\\[deprecated[^\n]*\n([^\n(]*\n)?" "\n//" text
                       "${text}")
  # A declaration starts in column 0; its first parenthesis follows the name.
  string(REGEX MATCHALL "\n([^ \n;(#/][^\n;(]*[^a-zA-Z0-9_\n;(])?${entry}\\("
                        decls "${text}")
  foreach(decl IN LISTS decls)
    string(REGEX REPLACE ".*[^a-zA-Z0-9_](${entry})\\($" "\\1" name "${decl}")
    list(APPEND found "${name}")
  endforeach()
  string(REGEX MATCHALL "\nclass ${id}+_error : public [a-zA-Z0-9_:]+" errors
                        "${text}")
  foreach(error IN LISTS errors)
    string(REGEX REPLACE "\nclass (${id}+) : public (.+)" "\\1:\\2" name
                         "${error}")
    list(APPEND found "${name}")
  endforeach()
endforeach()

list(REMOVE_DUPLICATES found)
set(missing)
foreach(name IN LISTS found)
  if(NOT name IN_LIST listed AND NOT name IN_LIST internal)
    list(APPEND missing "${name}")
  endif()
endforeach()
set(stale)
foreach(name IN LISTS internal)
  if(NOT name IN_LIST found)
    list(APPEND stale "${name}")
  endif()
endforeach()
if(missing OR stale)
  message(FATAL_ERROR
          "Not in docs/public_api.json (add a hand-kept row and run the "
          "update_public_api target, or list it as internal): ${missing}\n"
          "Internal names no header declares: ${stale}")
endif()
list(LENGTH found count)
message(STATUS "${count} public names are listed")
