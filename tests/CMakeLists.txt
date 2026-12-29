find_package(Threads REQUIRED)

llama_add_compile_flags()

function(llama_build source)
    set(options)
    set(oneValueArgs)
    set(multiValueArgs LINK)
    cmake_parse_arguments(LLAMA_BUILD "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    set(TEST_SOURCES ${source} ${LLAMA_BUILD_UNPARSED_ARGUMENTS})

    if (NOT LLAMA_BUILD_LINK)
        set(LLAMA_BUILD_LINK llama-common)
    endif()

    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_TARGET ${LLAMA_TEST_NAME})
    else()
        get_filename_component(TEST_TARGET ${source} NAME_WE)
    endif()

    add_executable(${TEST_TARGET} ${TEST_SOURCES})
    target_compile_features(${TEST_TARGET} PRIVATE cxx_std_17)
    target_link_libraries(${TEST_TARGET} PRIVATE ${LLAMA_BUILD_LINK})
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS ${TEST_TARGET} RUNTIME)
    endif()
endfunction()

function(llama_build_and_test source)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS LINK)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    set(TEST_SOURCES ${source} ${LLAMA_TEST_UNPARSED_ARGUMENTS})

    if (NOT LLAMA_TEST_LINK)
        set(LLAMA_TEST_LINK llama-common)
    endif()

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_TARGET ${LLAMA_TEST_NAME})
    else()
        get_filename_component(TEST_TARGET ${source} NAME_WE)
    endif()

    add_executable(${TEST_TARGET} ${TEST_SOURCES})
    target_compile_features(${TEST_TARGET} PRIVATE cxx_std_17)
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS ${TEST_TARGET} RUNTIME)
    endif()
    target_link_libraries(${TEST_TARGET} PRIVATE ${LLAMA_TEST_LINK})

    add_test(
        NAME ${TEST_TARGET}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND $<TARGET_FILE:${TEST_TARGET}>
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_TARGET} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

# Core backend and custom kernel tests
set(LLAMA_TEST_NAME test-backend-ops)
llama_build(test-backend-ops/main.cpp
            test-backend-ops/common.cpp
            test-backend-ops/gemm.cpp
            test-backend-ops/conv.cpp
            test-backend-ops/attention.cpp
            test-backend-ops/recurrent.cpp
            test-backend-ops/fusion.cpp
            test-backend-ops/other.cpp
            test-backend-ops/example.cpp
            LINK ggml Threads::Threads)
unset(LLAMA_TEST_NAME)

llama_build_and_test(test-moe-cache-ops.cpp)
llama_build_and_test(test-kv-window.cpp LINK ggml)
llama_build_and_test(test-tiled-mulmat.cpp LABEL "main behavior backend" LINK ggml)
llama_build_and_test(test-graph-replay.cpp LABEL "main behavior backend" LINK ggml)

# Memory, batching, and mmap tests
llama_build_and_test(test-batch-alloc.cpp LABEL behavior LINK llama)
target_include_directories(test-batch-alloc PRIVATE
    ${PROJECT_SOURCE_DIR}/src/model
    ${PROJECT_SOURCE_DIR}/src/memory
    ${PROJECT_SOURCE_DIR}/src/runtime
)
llama_build_and_test(test-kpool.cpp LABEL behavior)
target_include_directories(test-kpool PRIVATE
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/src/model
    ${PROJECT_SOURCE_DIR}/src/memory
    ${PROJECT_SOURCE_DIR}/src/runtime
)
llama_build_and_test(test-llama-mmap.cpp ${PROJECT_SOURCE_DIR}/src/runtime/llama-impl.cpp ${PROJECT_SOURCE_DIR}/src/model/llama-mmap.cpp LABEL behavior)
target_include_directories(test-llama-mmap PRIVATE ${PROJECT_SOURCE_DIR}/src/model ${PROJECT_SOURCE_DIR}/src/runtime)
target_compile_definitions(test-llama-mmap PRIVATE LLAMA_BUILD)

# Sampling, chat templates, Jinja, and tool-call parsing tests
llama_build_and_test(test-sampling.cpp LABEL behavior)
llama_build_and_test(test-reasoning-budget.cpp LABEL behavior)
llama_build_and_test(test-jinja.cpp LABEL behavior)
llama_build_and_test(test-json-schema.cpp LABEL behavior)
llama_build_and_test(test-json-schema-to-grammar.cpp LABEL behavior)
llama_build_and_test(test-chat-peg-parser.cpp peg-parser/simple-tokenize.cpp LABEL behavior)
llama_build_and_test(test-chat-auto-parser.cpp LABEL behavior WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
llama_build_and_test(
    test-peg-parser.cpp
    peg-parser/simple-tokenize.cpp
    peg-parser/test-basic.cpp
    peg-parser/test-gbnf-generation.cpp
    peg-parser/test-json-parser.cpp
    peg-parser/test-python-dict-parser.cpp
    peg-parser/test-unicode.cpp
    peg-parser/tests.h
    LABEL behavior
)

# GGML core tests
llama_build_and_test(test-gguf.cpp LABEL behavior LINK ggml)
llama_build_and_test(test-alloc.cpp LABEL "behavior backend" LINK ggml)
