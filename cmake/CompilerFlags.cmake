function(compiler_flags target)
    if(NOT MSVC)
        target_compile_options(${target} PRIVATE -Wall -Wextra -pedantic)

        if(${CMAKE_CXX_COMPILER_ID} STREQUAL "GNU")
            # Suppress the following warnings:
            #   * -Wmaybe-uninitialized (false positives from Eigen's GEMM kernel
            #     with autodiff types)
            #   * -Wpsabi (notes about a GCC 10.1 ABI change on aarch64)
            target_compile_options(
                ${target}
                PRIVATE -Wno-maybe-uninitialized -Wno-psabi
            )
        elseif(${CMAKE_CXX_COMPILER_ID} MATCHES "Clang")
            # Suppress the following warnings:
            #   * -Wtautological-compare (false positives from Matrix's
            #     requires-clause after alias template deduction guides
            #     substitute template arguments into it)
            target_compile_options(${target} PRIVATE -Wno-tautological-compare)
        endif()
    else()
        # Suppress the following warnings:
        #   * C4244: lossy conversion
        #   * C4251: missing dllexport/dllimport attribute on data member
        target_compile_options(${target} PRIVATE /wd4244 /wd4251)
    endif()
    set_property(TARGET ${target} PROPERTY COMPILE_WARNING_AS_ERROR ON)

    target_compile_features(${target} PUBLIC cxx_std_23)
    if(MSVC)
        target_compile_options(${target} PUBLIC /utf-8 /bigobj)
        target_compile_options(${target} PRIVATE /MP)
    endif()
endfunction()
