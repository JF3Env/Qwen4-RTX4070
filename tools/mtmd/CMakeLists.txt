# mtmd

set(MTMD_VIDEO_HELP "enable video support in mtmd (requires ffmpeg binary in PATH)")

set(MTMD_VIDEO ON CACHE BOOL "${MTMD_VIDEO_HELP}")
# TODO: add MTMD_VIDEO_METHOD in the future to select between ffmpeg and other backends

if (MTMD_VIDEO AND NOT LLAMA_SUBPROCESS)
    message(STATUS "Disabling MTMD_VIDEO because LLAMA_SUBPROCESS is OFF")
    set(MTMD_VIDEO OFF CACHE BOOL "${MTMD_VIDEO_HELP}" FORCE)
endif()

find_package(Threads REQUIRED)

set(MTMD_CORE_SOURCES
    mtmd.cpp
    mtmd-image.cpp
    mtmd.h
    mtmd-internal.h
    mtmd-helper.cpp
    mtmd-helper-common.h
    mtmd-helper.h
    mtmd-model.cpp
    mtmd-subcontext.cpp
    mtmd-graph.cpp
    mtmd-subcontext.h
    mtmd-impl.h
    mtmd-model.h
    mtmd-graph.h
)

if (MTMD_VIDEO)
    list(APPEND MTMD_CORE_SOURCES mtmd-helper-video-ffmpeg.cpp)
endif()

add_library(mtmd
            ${MTMD_CORE_SOURCES}
            models/models.h
            models/qwen3vl.cpp
            )

set_target_properties(mtmd PROPERTIES
    VERSION ${LLAMA_VERSION_BASE}
    SOVERSION ${LLAMA_VERSION_MAJOR}
    MACHO_CURRENT_VERSION 0 # keep macOS linker from seeing oversized version number
    UNITY_BUILD ON
    UNITY_BUILD_BATCH_SIZE 16
)

# exclude non-model sources from unity build
set_source_files_properties(${MTMD_CORE_SOURCES}
    PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)

target_link_libraries     (mtmd PUBLIC ggml llama)
target_link_libraries     (mtmd PRIVATE Threads::Threads vendor::hash vendor::wuffs vendor::sheredom)
target_include_directories(mtmd PUBLIC  .)
target_compile_features   (mtmd PRIVATE cxx_std_17)

# for M_PI, set here because a unity batch can include <cmath> before the source that needs it
target_compile_definitions(mtmd PRIVATE _USE_MATH_DEFINES)

if (MTMD_VIDEO)
    target_compile_definitions(mtmd PRIVATE MTMD_VIDEO)
endif()

if (BUILD_SHARED_LIBS)
    set_target_properties     (mtmd PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(mtmd PRIVATE LLAMA_BUILD)
    target_compile_definitions(mtmd PUBLIC  LLAMA_SHARED)

    # export all symbols so that internal components can be tested by test-mtmd-impl
    set_target_properties     (mtmd PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)
endif()

set(MTMD_PUBLIC_HEADERS
    ${CMAKE_CURRENT_SOURCE_DIR}/mtmd.h
    ${CMAKE_CURRENT_SOURCE_DIR}/mtmd-helper.h
    )

set_target_properties(mtmd
    PROPERTIES
    PUBLIC_HEADER "${MTMD_PUBLIC_HEADERS}")

install(TARGETS mtmd LIBRARY PUBLIC_HEADER)

if (TARGET BUILD_INFO)
    add_dependencies(mtmd        BUILD_INFO)
endif()

# if mtmd is linked against llama-common, we throw an error
if (TARGET mtmd)
    get_target_property(libs mtmd LINK_LIBRARIES)
    if (libs AND "llama-common" IN_LIST libs)
        message(FATAL_ERROR "mtmd is designed to be a public library.\n"
                            "It must not link against llama-common")
    endif()
endif()
