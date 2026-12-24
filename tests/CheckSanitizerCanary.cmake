# Runs the sanitizer canary: it must exit non-zero with a UBSan
# signed-overflow report, otherwise the sanitizer build would not catch UB.
execute_process(COMMAND "${CANARY}" RESULT_VARIABLE rc
                OUTPUT_VARIABLE out ERROR_VARIABLE out)
if(rc EQUAL 0)
  message(FATAL_ERROR "canary exited 0, UB did not stop it:\n${out}")
endif()
if(NOT out MATCHES "runtime error: signed integer overflow")
  message(FATAL_ERROR "canary failed (${rc}) without a UBSan report:\n${out}")
endif()
message(STATUS "canary stopped by UBSan (exit ${rc})")
