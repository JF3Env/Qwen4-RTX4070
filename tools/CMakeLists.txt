find_package(Threads REQUIRED)

llama_add_compile_flags()

add_subdirectory(mtmd)
add_subdirectory(perplexity)
add_subdirectory(server)
