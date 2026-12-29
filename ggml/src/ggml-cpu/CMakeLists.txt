function(ggml_add_cpu_backend_variant_impl tag_name)
    if (tag_name)
        set(GGML_CPU_NAME ggml-cpu-${tag_name})
    else()
        set(GGML_CPU_NAME ggml-cpu)
    endif()

    ggml_add_backend_library(${GGML_CPU_NAME})

    list (APPEND GGML_CPU_SOURCES
        ggml-cpu/ggml-cpu.c
        ggml-cpu/ggml-cpu.cpp
        ggml-cpu/quants.c
        ggml-cpu/quants.h
        ggml-cpu/tiled/tiled.cpp
        ggml-cpu/tiled/tiled.h
        ggml-cpu/tiled/tiled-kernel.cpp
        ggml-cpu/tiled/tiled-kernel.h
        ggml-cpu/ggml-cpu-impl.h
        ggml-cpu/common.h
        ggml-cpu/binary-ops.h
        ggml-cpu/binary-ops.cpp
        ggml-cpu/unary-ops.h
        ggml-cpu/unary-ops.cpp
        ggml-cpu/simd-mappings.h
        ggml-cpu/vec.h
        ggml-cpu/vec.cpp
        ggml-cpu/ops.h
        ggml-cpu/ops.cpp
        ggml-cpu/arch/x86/quants.c
    )

    target_compile_features(${GGML_CPU_NAME} PRIVATE c_std_11 cxx_std_17)
    target_include_directories(${GGML_CPU_NAME} PRIVATE . ggml-cpu)

    if (GGML_OPENMP_ENABLED)
        target_compile_definitions(${GGML_CPU_NAME} PRIVATE GGML_USE_OPENMP)
        target_link_libraries(${GGML_CPU_NAME} PRIVATE ${GGML_OPENMP_TARGET_C} ${GGML_OPENMP_TARGET_CXX})
    endif()

    if (GGML_NATIVE)
        list(APPEND ARCH_FLAGS -march=native)
    else()
        if (GGML_SSE42)
            list(APPEND ARCH_FLAGS -msse4.2)
            list(APPEND ARCH_DEFINITIONS GGML_SSE42)
        endif()
        if (GGML_F16C)
            list(APPEND ARCH_FLAGS -mf16c)
            list(APPEND ARCH_DEFINITIONS GGML_F16C)
        endif()
        if (GGML_FMA)
            list(APPEND ARCH_FLAGS -mfma)
            list(APPEND ARCH_DEFINITIONS GGML_FMA)
        endif()
        if (GGML_BMI2)
            list(APPEND ARCH_FLAGS -mbmi2)
            list(APPEND ARCH_DEFINITIONS GGML_BMI2)
        endif()
        if (GGML_AVX)
            list(APPEND ARCH_FLAGS -mavx)
            list(APPEND ARCH_DEFINITIONS GGML_AVX)
        endif()
        if (GGML_AVX2)
            list(APPEND ARCH_FLAGS -mavx2)
            list(APPEND ARCH_DEFINITIONS GGML_AVX2)
        endif()
        if (GGML_AVX_VNNI)
            list(APPEND ARCH_FLAGS -mavxvnni)
            list(APPEND ARCH_DEFINITIONS GGML_AVX_VNNI)
        endif()
    endif()

    message(STATUS "Adding CPU backend ${GGML_CPU_NAME}: ${ARCH_FLAGS} ${ARCH_DEFINITIONS}")
    target_sources(${GGML_CPU_NAME} PRIVATE ${GGML_CPU_SOURCES})
    target_compile_options(${GGML_CPU_NAME} PRIVATE ${ARCH_FLAGS})
    target_compile_definitions(${GGML_CPU_NAME} PRIVATE ${ARCH_DEFINITIONS})
endfunction()
