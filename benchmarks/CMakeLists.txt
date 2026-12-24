# Plain timing programs (no benchmark library); build in Release.
add_executable(nary_append nary_append.cpp)
target_link_libraries(nary_append PRIVATE NumSim_CAS)
