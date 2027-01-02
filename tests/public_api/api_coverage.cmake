cmake_minimum_required(VERSION 3.22)
# Fails when a header in include/ declares, at column 0 and outside a detail
# namespace, a class, enum, function, operator, alias, concept or variable that
# neither docs/public_api.json, `internal` nor `unlisted` names; an error class
# must be listed with the base its header declares. Deprecated entries are
# skipped. Usage: cmake -DSOURCE_DIR=<repo> -P api_coverage.cmake; the tests
# of the scan itself pass -DHEADERS=, -DMANIFEST=, -Dinternal= and -Dunlisted=.
if(NOT DEFINED internal)
  set(internal
      # helpers of the simplifiers and the number layer
      is_constant is_constant_one is_constant_zero is_exact is_identity_sum
      is_integer_exponent is_one is_provably_singular is_provably_skew
      is_scalar_constant make_function make_tensor_data
      # C++ type tests, not bindable
      is_same is_same_r)
endif()
if(NOT DEFINED unlisted)
  include("${CMAKE_CURRENT_LIST_DIR}/unlisted_names.cmake")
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

# The nodes and the facts' tag types are rows of their own sections.
string(JSON count ERROR_VARIABLE error LENGTH "${manifest}" nodes)
if(NOT error)
  math(EXPR last "${count} - 1")
  foreach(i RANGE ${last})
    string(JSON length LENGTH "${manifest}" nodes ${i} nodes)
    math(EXPR length "${length} - 1")
    foreach(j RANGE ${length})
      string(JSON name GET "${manifest}" nodes ${i} nodes ${j})
      list(APPEND listed "${name}")
    endforeach()
  endforeach()
endif()
foreach(key scalar_facts tensor_facts)
  string(JSON count ERROR_VARIABLE error LENGTH "${manifest}" ${key})
  if(error)
    continue()
  endif()
  math(EXPR last "${count} - 1")
  foreach(i RANGE ${last})
    string(JSON name GET "${manifest}" ${key} ${i} name)
    list(APPEND listed "${name}")
  endforeach()
endforeach()

set(id "[a-zA-Z0-9_]")
# What may precede a name within a declaration's line.
set(pre "[^\n({$=]*")
set(found)
foreach(header IN LISTS HEADERS)
  file(READ "${header}" text)
  set(text "\n${text}")
  # Cut each detail namespace: one-line ones first, then blocks, which
  # clang-format closes with their name.
  string(REGEX REPLACE "\nnamespace [a-z_:]*detail[a-z_:]* {[^\n]*}" "\n" text
                       "${text}")
  while(text MATCHES "\nnamespace ([a-z_:]*detail[a-z_:]*) {")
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
  # Drop what only looks like a declaration: preprocessor lines, literals and
  # comments.
  string(REPLACE "\\\n" " " text "${text}")
  string(REGEX REPLACE "\n *#[^\n]*" "\n" text "${text}")
  string(REGEX REPLACE "'(\\\\.|[^'\\\n])'" "0" text "${text}")
  string(REGEX REPLACE "\"(\\\\.|[^\"\\\n])*\"" "0" text "${text}")
  string(REGEX REPLACE "//[^\n]*" "" text "${text}")
  string(FIND "${text}" "/*" begin)
  while(begin GREATER_EQUAL 0)
    string(SUBSTRING "${text}" 0 ${begin} head)
    string(SUBSTRING "${text}" ${begin} -1 rest)
    string(FIND "${rest}" "*/" end)
    if(end LESS 0)
      message(FATAL_ERROR "${header}: unclosed block comment")
    endif()
    math(EXPR end "${end} + 2")
    string(SUBSTRING "${rest}" ${end} -1 tail)
    set(text "${head}${tail}")
    string(FIND "${text}" "/*" begin)
  endwhile()
  # Semicolons and brackets would split or glue CMake list items.
  string(REPLACE ";" "$" text "${text}")
  string(REPLACE "[" "%" text "${text}")
  string(REPLACE "]" "&" text "${text}")
  # Join continuation lines; a declaration then starts at column 0.
  string(REGEX REPLACE "\n(public|private|protected):" " " text "${text}")
  string(REGEX REPLACE "\n +" " " text "${text}")
  # Comment out deprecated declarations: an attribute alone on its line with
  # the lines up to the name, or a declaration on the attribute's line.
  string(REGEX REPLACE "\n%%deprecated[^\n]*&&\n([^\n(]*\n)?" "\n#" text
                       "${text}")
  string(REGEX REPLACE "\n((class|struct|enum class) )?%%deprecated" "\n#" text
                       "${text}")
  string(REGEX REPLACE "%%[^\n&]*&& *" "" text "${text}")
  # Template argument lists become @, which also marks specializations.
  set(before "")
  while(NOT before STREQUAL text)
    set(before "${text}")
    string(REGEX REPLACE "<[^<>\n${}]*>" "@" text "${text}")
  endwhile()
  # Requires clauses hold the only parentheses before a function's name.
  set(before "")
  while(NOT before STREQUAL text)
    set(before "${text}")
    string(REGEX REPLACE "requires *\\(([^()\n$]*)\\(([^()\n$]*)\\)"
                         "requires (\\1\\2" text "${text}")
  endwhile()
  string(REGEX REPLACE "requires *\\([^()\n$]*\\)" "" text "${text}")
  string(REPLACE "decltype(auto)" "auto" text "${text}")

  # Error classes, with their base.
  string(REGEX MATCHALL
         "\n(class|struct) ${id}+_error( final)? : public [a-zA-Z0-9_:]+"
         errors "${text}")
  foreach(error IN LISTS errors)
    string(REGEX REPLACE "\n[a-z]+ (${id}+)( final)? : public (.+)" "\\1:\\3"
                         name "${error}")
    list(APPEND found "${name}")
  endforeach()
  # Definitions of other classes and enums; `Name@ {` is a specialization.
  string(REGEX MATCHALL
         "\n([^ \n#{}]${pre}[ @&)])?(class|struct|union|enum) ${id}+( final)?[ \n]*({|:[^:])"
         classes "${text}")
  foreach(decl IN LISTS classes)
    string(REGEX REPLACE "( final)?[ \n]*({|:.)$" "" decl "${decl}")
    string(REGEX REPLACE "^.*[^a-zA-Z0-9_]" "" name "${decl}")
    if(NOT name MATCHES "_error$")
      list(APPEND found "${name}")
    endif()
  endforeach()
  # Primary templates that only their specializations define.
  string(REGEX MATCHALL "\ntemplate ?@ (class|struct) ${id}+ *\\$" primaries
                        "${text}")
  foreach(decl IN LISTS primaries)
    string(REGEX REPLACE " *.$" "" decl "${decl}")
    string(REGEX REPLACE "^.*[^a-zA-Z0-9_]" "" name "${decl}")
    list(APPEND found "${name}")
  endforeach()
  # Classes the function tag macros define.
  string(REGEX MATCHALL "\nNUMSIM_TENSCAS_[A-Z_]*FUNCTION_TAG\\(${id}+" tags
                        "${text}")
  foreach(tag IN LISTS tags)
    string(REGEX REPLACE "^.*\\(" "fn_" name "${tag}")
    list(APPEND found "${name}")
  endforeach()
  # Functions: the first parenthesis follows the name. A name after `::` is a
  # member defined out of its class.
  string(REGEX MATCHALL
         "\n([^ \n$(#{}]${pre}[^a-zA-Z0-9_:~\n({$=])?${id}+\\(" functions
         "${text}")
  foreach(decl IN LISTS functions)
    string(REGEX REPLACE "\\($" "" decl "${decl}")
    string(REGEX REPLACE "^.*[^a-zA-Z0-9_]" "" name "${decl}")
    if(NOT name MATCHES
       "^(operator|static_assert|requires|decltype|alignas|NUMSIM_.*)$")
      list(APPEND found "${name}")
    endif()
  endforeach()
  string(REGEX MATCHALL
         "\n([^ \n#{}]${pre}[ &*@])?operator *(\\(\\)|[-+*/%&|^!=<>~]+)\\(" operators
         "${text}")
  foreach(decl IN LISTS operators)
    string(REGEX REPLACE "^.*operator *(.+)\\($" "operator\\1" name "${decl}")
    list(APPEND found "${name}")
  endforeach()
  # Aliases, concepts and using-declarations.
  string(REGEX MATCHALL "\n([^ \n#{}]${pre}[ @])?(using|concept) ${id}+ *=" aliases
                        "${text}")
  foreach(decl IN LISTS aliases)
    string(REGEX REPLACE " *=$" "" decl "${decl}")
    string(REGEX REPLACE "^.*[^a-zA-Z0-9_]" "" name "${decl}")
    list(APPEND found "${name}")
  endforeach()
  string(REGEX MATCHALL "\nusing [a-zA-Z0-9_:@]*::${id}+\\$" uses "${text}")
  foreach(decl IN LISTS uses)
    string(REGEX REPLACE "^.*::(${id}+).$" "\\1" name "${decl}")
    list(APPEND found "${name}")
  endforeach()
  # Variables, which include the function objects.
  string(REGEX MATCHALL
         "\n([^ \n#{}]${pre}[ @&])?(constexpr|constinit|const|extern|static|inline) (${pre}[ *&@])?${id}+( *=| *{| *\\$| *%)"
         variables "${text}")
  foreach(decl IN LISTS variables)
    string(REGEX REPLACE " *[={$%]$" "" decl "${decl}")
    string(REGEX REPLACE "^.*[^a-zA-Z0-9_]" "" name "${decl}")
    if(NOT name STREQUAL "operator")
      list(APPEND found "${name}")
    endif()
  endforeach()
endforeach()

list(REMOVE_DUPLICATES found)
set(missing)
foreach(name IN LISTS found)
  if(NOT name IN_LIST listed
     AND NOT name IN_LIST internal
     AND NOT name IN_LIST unlisted)
    list(APPEND missing "${name}")
  endif()
endforeach()
set(stale)
foreach(name IN LISTS internal)
  if(NOT name IN_LIST found)
    list(APPEND stale "${name}")
  endif()
endforeach()
# An unlisted name that got a row leaves the list, so the list only shrinks.
foreach(name IN LISTS unlisted)
  if(NOT name IN_LIST found OR name IN_LIST listed)
    list(APPEND stale "${name}")
  endif()
endforeach()
if(missing OR stale)
  message(STATUS "missing: ${missing}")
  message(FATAL_ERROR
          "Not in docs/public_api.json (add a hand-kept row and run the "
          "update_public_api target, or list it as internal): ${missing}\n"
          "Internal or unlisted names that no header declares, or unlisted "
          "names that now have a row: ${stale}")
endif()
list(LENGTH found count)
message(STATUS "${count} public names are listed")
