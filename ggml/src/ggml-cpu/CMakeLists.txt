function(ggml_add_cpu_backend_variant_impl tag_name)
    if (tag_name)
        set(GGML_CPU_NAME ggml-cpu-${tag_name})
    else()
        set(GGML_CPU_NAME ggml-cpu)
    endif()

    ggml_add_backend_library(${GGML_CPU_NAME})

    list (APPEND GGML_CPU_SOURCES
        ggml-cpu/runtime/ggml-cpu.c
        ggml-cpu/runtime/ggml-cpu.cpp
        ggml-cpu/runtime/ggml-cpu-impl.h
        ggml-cpu/runtime/simd-mappings.h
        ggml-cpu/runtime/common.h
        ggml-cpu/ops/ops.h
        ggml-cpu/ops/ops.cpp
        ggml-cpu/ops/binary-ops.h
        ggml-cpu/ops/binary-ops.cpp
        ggml-cpu/ops/unary-ops.h
        ggml-cpu/ops/unary-ops.cpp
        ggml-cpu/ops/vec.h
        ggml-cpu/ops/vec.cpp
        ggml-cpu/ops/simd-gemm.h
        ggml-cpu/quants/quants.h
        ggml-cpu/quants/quants.c
        ggml-cpu/quants/x86-quants.c
        ggml-cpu/tiled/tiled.cpp
        ggml-cpu/tiled/tiled.h
        ggml-cpu/tiled/tiled-kernel.cpp
        ggml-cpu/tiled/tiled-kernel.h
        ggml-cpu/moe-fast/moe-fast-x86.h
        ggml-cpu/moe-fast/moe-fast-common.h
        ggml-cpu/moe-fast/moe-fast-q4k-asm.h
        ggml-cpu/moe-fast/moe-fast-q5k-asm.h
        ggml-cpu/moe-fast/moe-fast-q6k-asm.h
        ggml-cpu/moe-fast/moe-fast-reduce-asm.h
    )

    target_compile_features(${GGML_CPU_NAME} PRIVATE c_std_11 cxx_std_17)
    target_include_directories(${GGML_CPU_NAME} PRIVATE
        core
        ggml-cpu
        ggml-cpu/runtime
        ggml-cpu/ops
        ggml-cpu/quants
        ggml-cpu/tiled
        ggml-cpu/moe-fast
    )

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
