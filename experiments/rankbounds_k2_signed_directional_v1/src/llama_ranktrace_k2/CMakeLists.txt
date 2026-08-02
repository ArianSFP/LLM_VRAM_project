set(TARGET llama-ranktrace-k2)

add_executable(${TARGET}
    llama-ranktrace.cpp
    sha256.cpp
    trace-writer.cpp
)

target_link_libraries(${TARGET} PRIVATE
    llama
    ${CMAKE_THREAD_LIBS_INIT}
)

target_compile_features(${TARGET} PRIVATE cxx_std_17)

# This source tree is intentionally pinned to the experiment's validated
# llama.cpp revision.  The build script refuses any other vendor HEAD.
target_compile_definitions(${TARGET} PRIVATE
    RANKTRACE_LLAMA_COMMIT="0e4a0362239713ea95a6864a17a8de4b0ad90d62"
    RANKTRACE_Q8_REPACK_DISABLED=1
)

if(WIN32)
    target_link_libraries(${TARGET} PRIVATE psapi)
endif()

if(UNIX AND NOT APPLE)
    target_compile_definitions(${TARGET} PRIVATE RANKTRACE_LINUX_TELEMETRY=1)
endif()

install(TARGETS ${TARGET} RUNTIME)
