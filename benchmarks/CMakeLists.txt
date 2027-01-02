# Plain timing programs (no benchmark library); build in Release.
add_executable(nary_append nary_append.cpp)
target_link_libraries(nary_append PRIVATE NumSim_TensCAS)
add_executable(number_arith number_arith.cpp)
target_link_libraries(number_arith PRIVATE NumSim_TensCAS)
add_executable(print_order print_order.cpp)
target_link_libraries(print_order PRIVATE NumSim_TensCAS)
