add_subdirectory(hash)
add_subdirectory(nlohmann)

# only used by server
if (LLAMA_BUILD_COMMON)
    add_subdirectory(cpp-httplib)
endif()
