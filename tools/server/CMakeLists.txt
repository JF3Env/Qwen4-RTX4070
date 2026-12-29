add_executable(llama-server
    server.cpp
    server-chat.cpp
    server-common.cpp
    server-context.cpp
    server-http.cpp
    server-loop.cpp
    server-queue.cpp
    server-routes.cpp
    server-schema.cpp
    server-slot-sched.cpp
    server-task.cpp
)

target_include_directories(llama-server PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${PROJECT_SOURCE_DIR})
target_link_libraries     (llama-server PRIVATE llama-common cpp-httplib vendor::hash ${CMAKE_THREAD_LIBS_INIT})
target_compile_features   (llama-server PRIVATE cxx_std_17)

install(TARGETS llama-server RUNTIME)
