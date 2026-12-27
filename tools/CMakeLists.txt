find_package(Threads REQUIRED)

llama_add_compile_flags()

add_subdirectory(imatrix)
add_subdirectory(llama-bench)
add_subdirectory(mtmd)
add_subdirectory(perplexity)
add_subdirectory(quantize)
add_subdirectory(server)
