llama_add_compile_flags()

#
# libraries
#

# llama

file(GLOB LLAMA_MODELS_SOURCES "models/*.cpp")

set(LLAMA_CORE_SOURCES
    model/llama-arch.cpp
    model/llama-chat.cpp
    model/llama-hparams.cpp
    model/llama-mmap.cpp
    model/llama-model-loader.cpp
    model/llama-model.cpp
    model/llama-vocab-regex.cpp
    model/llama-vocab.cpp
    model/unicode-data.cpp
    model/unicode.cpp
    memory/llama-kv-cache-iswa.cpp
    memory/llama-kv-cache.cpp
    memory/llama-memory-hybrid-idx.cpp
    memory/llama-memory-hybrid.cpp
    memory/llama-memory-recurrent.cpp
    memory/llama-memory.cpp
    moe/moe-cache-borrow.cpp
    moe/moe-cache-copy.cpp
    moe/moe-cache-host.cpp
    moe/moe-cache.cpp
    runtime/llama-batch.cpp
    runtime/llama-context.cpp
    runtime/llama-cparams.cpp
    runtime/llama-grammar.cpp
    runtime/llama-graph.cpp
    runtime/llama-impl.cpp
    runtime/llama-io.cpp
    runtime/llama-sampler.cpp
    runtime/llama.cpp
)

add_library(llama
            ../include/llama.h
            ${LLAMA_CORE_SOURCES}
            model/unicode.h
            ${LLAMA_MODELS_SOURCES}
            )

set_target_properties(llama PROPERTIES
    VERSION ${LLAMA_VERSION_BASE}
    SOVERSION ${LLAMA_VERSION_MAJOR}
    MACHO_CURRENT_VERSION 0 # keep macOS linker from seeing oversized version number
    UNITY_BUILD ON
    UNITY_BUILD_BATCH_SIZE 16
)

# exclude non-model sources from unity build
set_source_files_properties(${LLAMA_CORE_SOURCES} ../include/llama.h model/unicode.h
    PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)

configure_file(runtime/llama-version.h.in ${CMAKE_CURRENT_BINARY_DIR}/llama-version.h @ONLY)

target_include_directories(llama PRIVATE
    .
    model
    models
    memory
    moe
    runtime
    ${CMAKE_CURRENT_BINARY_DIR}
)
target_include_directories(llama PUBLIC ../include)
target_compile_features   (llama PRIVATE cxx_std_17) # don't bump

find_package(Threads REQUIRED)
target_link_libraries(llama PUBLIC ggml PRIVATE Threads::Threads)

if (BUILD_SHARED_LIBS)
    set_target_properties(llama PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(llama PRIVATE LLAMA_BUILD)
    target_compile_definitions(llama PUBLIC  LLAMA_SHARED)
endif()
