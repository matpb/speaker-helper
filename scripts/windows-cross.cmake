# CMAKE_PROJECT_INCLUDE of the Windows cross build.
# No toolset version: InstallRequiredSystemLibraries would query a Windows host and fail on Linux.
unset(MSVC_TOOLSET_VERSION)
# The xwin toolchain file empties CMake's default Windows import libraries; ggml-cpu reads the registry.
link_libraries(advapi32)
# DLLs with their own static CRT cannot share a FILE* (crash 0xC0000409 at model load),
# so NeMo-Speech.cpp's SHARED libraries are built static and linked into the exe with ggml.
if(NOT COMMAND _add_library)
    function(add_library name)
        set(_args ${ARGN})
        list(GET _args 0 _type)
        if(_type STREQUAL "SHARED" AND name MATCHES "^nemo_speech_")
            list(REMOVE_AT _args 0)
            list(PREPEND _args STATIC)
        endif()
        _add_library(${name} ${_args})
    endfunction()
endif()
