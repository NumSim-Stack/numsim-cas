# Plain timing programs (no benchmark library); build in Release.
add_executable(nary_append nary_append.cpp)
target_link_libraries(nary_append PRIVATE NumSim_CAS)
add_executable(number_arith number_arith.cpp)
target_link_libraries(number_arith PRIVATE NumSim_CAS)
