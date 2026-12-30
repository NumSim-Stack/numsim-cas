cmake_minimum_required(VERSION 3.22)
# Fails when include/ declares, outside a detail namespace, a query, factory
# or helper (is_*, make_*, remove_*, assume_*, P_*), a function object
# (`inline constexpr X_fn name{}` or `using detail::name;`) or an error class
# that neither docs/public_api.json nor `internal` below names; an error must
# also be listed with the base its header declares. Deprecated entries are
# skipped. Usage: cmake -DSOURCE_DIR=<repo> -P api_coverage.cmake; the tests
# of the scan itself pass -DHEADERS=, -DMANIFEST= and -Dinternal=.
if(NOT DEFINED internal)
  set(internal
      # helpers of the simplifiers and the number layer
      is_constant is_constant_one is_constant_zero is_exact is_identity_sum
      is_integer_exponent is_one is_provably_singular is_provably_skew
      is_scalar_constant make_function make_tensor_data
      # C++ type tests, not bindable
      is_same is_same_r)
endif()
if(NOT DEFINED MANIFEST)
  set(MANIFEST "${SOURCE_DIR}/docs/public_api.json")
endif()
if(NOT DEFINED HEADERS)
  file(GLOB_RECURSE HEADERS "${SOURCE_DIR}/include/numsim_tenscas/*.h")
endif()

file(READ "${MANIFEST}" manifest)
set(listed)
foreach(key hand_kept parser_functions errors)
  string(JSON count LENGTH "${manifest}" ${key})
  if(count EQUAL 0)
    continue()
  endif()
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
foreach(header IN LISTS HEADERS)
  file(READ "${header}" text)
  set(text "\n${text}")
  # Cut each detail namespace: one-line ones first, then blocks, which
  # clang-format closes with their name.
  string(REGEX REPLACE "\nnamespace [a-z_:]*detail {[^\n]*}" "\n" text
                       "${text}")
  while(text MATCHES "\nnamespace ([a-z_:]*detail) {")
    set(ns "${CMAKE_MATCH_1}")
    set(open "\nnamespace ${ns} {")
    set(close "\n} // namespace ${ns}\n")
    string(FIND "${text}" "${open}" begin)
    string(FIND "${text}" "${close}" end)
    string(SUBSTRING "${text}" ${begin} -1 rest)
    string(LENGTH "${open}" skip)
    string(SUBSTRING "${rest}" ${skip} -1 rest)
    string(FIND "${rest}" "${open}" next)
    if(next GREATER_EQUAL 0)
      math(EXPR next "${begin} + ${skip} + ${next}")
    else()
      set(next "${end}")
    endif()
    if(end LESS begin OR next LESS end)
      message(FATAL_ERROR "${header}: namespace ${ns} has no closing comment")
    endif()
    string(SUBSTRING "${text}" 0 ${begin} head)
    string(LENGTH "${close}" skip)
    math(EXPR end "${end} + ${skip} - 1")
    string(SUBSTRING "${text}" ${end} -1 tail)
    set(text "${head}${tail}")
  endwhile()
  # Comment out deprecated declarations: an attribute alone on its line with
  # the lines up to the name, or a declaration on the attribute's line.
  string(REGEX REPLACE "\n\\[\\[deprecated[^\n]*\\]\\]\n([^\n(]*\n)?" "\n//"
                       text "${text}")
  string(REGEX REPLACE "\n\\[\\[deprecated" "\n//" text "${text}")
  # A declaration starts in column 0; its first parenthesis follows the name.
  string(REGEX MATCHALL "\n([^ \n;(#/][^\n;(]*[^a-zA-Z0-9_\n;(])?${entry}\\("
                        decls "${text}")
  foreach(decl IN LISTS decls)
    string(REGEX REPLACE ".*[^a-zA-Z0-9_](${entry})\\($" "\\1" name "${decl}")
    list(APPEND found "${name}")
  endforeach()
  string(REGEX MATCHALL "\n(inline constexpr ${id}+_fn |using detail::)${id}+"
                        objects "${text}")
  foreach(object IN LISTS objects)
    string(REGEX REPLACE ".*[ :](${id}+)$" "\\1" name "${object}")
    list(APPEND found "${name}")
  endforeach()
  string(REGEX MATCHALL
         "\n(class|struct) ${id}+_error( final)? : public [a-zA-Z0-9_:]+"
         errors "${text}")
  foreach(error IN LISTS errors)
    string(REGEX REPLACE "\n[a-z]+ (${id}+)( final)? : public (.+)" "\\1:\\3"
                         name "${error}")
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
  message(STATUS "missing: ${missing}")
  message(FATAL_ERROR
          "Not in docs/public_api.json (add a hand-kept row and run the "
          "update_public_api target, or list it as internal): ${missing}\n"
          "Internal names no header declares: ${stale}")
endif()
list(LENGTH found count)
message(STATUS "${count} public names are listed")
