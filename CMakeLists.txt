# required cmake version
cmake_minimum_required(VERSION 3.24)
set(CMAKE_CXX_STANDARD 17)

if(WIN32)
        set(CMAKE_CXX_COMPILER "icx-cl")
        set(CMAKE_C_COMPILER "icx-cl")
else()
        set(CMAKE_CXX_COMPILER "icpx")
        set(CMAKE_C_COMPILER "icx")
endif()

# Set default build type to Release before project() initializes the toolchain.
if (NOT DEFINED CMAKE_BUILD_TYPE OR CMAKE_BUILD_TYPE STREQUAL "")
    message (STATUS "Default CMAKE_BUILD_TYPE not set using Release")
    set (CMAKE_BUILD_TYPE "Release" CACHE
        STRING "Choose the type of build, options are: None Debug Release RelWithDebInfo MinSizeRel"
        FORCE)
endif()

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
project (Alia C CXX)

include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/AliaRuntimeDllSelection.cmake")
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/AliaSyclPch.cmake")

option(ALIA_ENABLE_SYCL_PCH
    "Enable bundled SYCL precompiled headers for IntelLLVM Ninja builds" ON)
if(ALIA_ENABLE_SYCL_PCH AND WIN32 AND MSVC AND CMAKE_GENERATOR MATCHES "Ninja")
    set(CMAKE_DEPFILE_FLAGS_CXX "-QMMD -QMT <OBJECT> -QMF <DEP_FILE>")
endif()

option(ALIA_ALLOW_LEGACY_ONEAPI_BASELINE
    "Allow the temporary oneAPI 2025.3 comparison build" OFF)
option(ALIA_SYCL_AOT_DG2
    "Compile Alia + Aurex SYCL/ESIMD kernels AOT for Intel Arc DG2 (A770)" OFF)
option(ALIA_SYCL_NO_RDC
    "Disable SYCL relocatable device code (-fno-sycl-rdc) so AOT ocloc runs per-TU in parallel and links in seconds" ON)
set(ALIA_SYCL_DEVICE_CODE_SPLIT "per_kernel" CACHE STRING
    "SYCL device code split mode (per_kernel, per_source, auto, off)")
set(ALIA_SYCL_MAX_PARALLEL_LINK_JOBS "16" CACHE STRING
    "Max parallel device-code link jobs passed to -fsycl-max-parallel-link-jobs (0 = compiler default)")

file(READ "${CMAKE_CURRENT_SOURCE_DIR}/VERSION.txt" ALIA_VERSION_RAW)
string(STRIP "${ALIA_VERSION_RAW}" ALIA_PUBLIC_API_VERSION)
if(NOT ALIA_PUBLIC_API_VERSION MATCHES "^[0-9]+\\.[0-9]+\\.[0-9]+$")
    message(FATAL_ERROR "Invalid VERSION.txt file contents: '${ALIA_PUBLIC_API_VERSION}'")
endif()
set_property(DIRECTORY APPEND PROPERTY
    CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/VERSION.txt")
set(ALIA_PUBLIC_ABI_VERSION "1")
add_compile_definitions("ALIA_VERSION=\"${ALIA_PUBLIC_API_VERSION}\"")
find_package(Git QUIET)

function(alia_register_git_configure_dependency git_path_name)
    execute_process(
        COMMAND "${GIT_EXECUTABLE}" rev-parse --git-path "${git_path_name}"
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        RESULT_VARIABLE path_result
        OUTPUT_VARIABLE metadata_path
        ERROR_QUIET
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    if(NOT path_result EQUAL 0 OR metadata_path STREQUAL "")
        return()
    endif()

    cmake_path(SET metadata_path NORMALIZE "${metadata_path}")
    if(NOT IS_ABSOLUTE "${metadata_path}")
        cmake_path(
            ABSOLUTE_PATH metadata_path
            BASE_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
            NORMALIZE
        )
    endif()
    if(EXISTS "${metadata_path}")
        set_property(DIRECTORY APPEND PROPERTY
            CMAKE_CONFIGURE_DEPENDS "${metadata_path}")
    endif()
endfunction()

if(Git_FOUND)
    execute_process(
        COMMAND "${GIT_EXECUTABLE}" rev-parse HEAD
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        RESULT_VARIABLE ALIA_GIT_REVISION_RESULT
        OUTPUT_VARIABLE ALIA_GIT_REVISION
        ERROR_QUIET
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    alia_register_git_configure_dependency(HEAD)
    execute_process(
        COMMAND "${GIT_EXECUTABLE}" symbolic-ref -q HEAD
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        RESULT_VARIABLE ALIA_GIT_SYMBOLIC_REF_RESULT
        OUTPUT_VARIABLE ALIA_GIT_SYMBOLIC_REF
        ERROR_QUIET
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    if(ALIA_GIT_SYMBOLIC_REF_RESULT EQUAL 0)
        alia_register_git_configure_dependency("${ALIA_GIT_SYMBOLIC_REF}")
    endif()
    alia_register_git_configure_dependency(packed-refs)
endif()
string(LENGTH "${ALIA_GIT_REVISION}" ALIA_GIT_REVISION_LENGTH)
if(NOT Git_FOUND OR
   NOT ALIA_GIT_REVISION_RESULT EQUAL 0 OR
   NOT ALIA_GIT_REVISION MATCHES "^[0-9a-fA-F]+$" OR
   NOT ALIA_GIT_REVISION_LENGTH EQUAL 40)
    set(ALIA_GIT_REVISION "git-unavailable")
    message(WARNING
        "Git revision is unavailable; using deterministic ALIA_BUILD_ID fallback")
endif()
set(ALIA_BUILD_ID
    "alia-${ALIA_PUBLIC_API_VERSION}-abi${ALIA_PUBLIC_ABI_VERSION}-${ALIA_GIT_REVISION}")
add_library(AliaBuildIdentity INTERFACE)
target_compile_definitions(AliaBuildIdentity INTERFACE
    "ALIA_BUILD_ID=\"${ALIA_BUILD_ID}\"")

if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
    message(FATAL_ERROR "Alia requires the Intel oneAPI DPC++/C++ Compiler")
endif()

if(CMAKE_CXX_COMPILER_VERSION VERSION_LESS "2026.1" AND
   NOT ALIA_ALLOW_LEGACY_ONEAPI_BASELINE)
    message(FATAL_ERROR
        "Alia requires IntelLLVM >= 2026.1; use "
        "-DALIA_ALLOW_LEGACY_ONEAPI_BASELINE=ON only for the controlled 2025.3 comparison build")
endif()

if(MSVC)
    # --- Base flags ---
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -ffast-math /Qstd=c++17 /EHsc /Qftz")
else()
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -ffast-math -std=c++17")
endif()

# oneDNN (dnnl) is the supported route to the XMX units: its GPU matmul lowers
# to DPAS, while bf16 joint_matrix trips an IGC "Divide by zero" on this stack.
find_path(ALIA_DNNL_INCLUDE_DIR
    NAMES oneapi/dnnl/dnnl.hpp
    HINTS
        "$ENV{DNNLROOT}/include"
        "$ENV{ONEAPI_ROOT}/dnnl/latest/include"
    PATH_SUFFIXES include
)
find_library(ALIA_DNNL_LIBRARY
    NAMES dnnl
    HINTS
        "$ENV{DNNLROOT}/lib"
        "$ENV{ONEAPI_ROOT}/dnnl/latest/lib"
)
if(NOT ALIA_DNNL_INCLUDE_DIR OR NOT ALIA_DNNL_LIBRARY)
    message(FATAL_ERROR "oneDNN (dnnl) was not found; set DNNLROOT to the oneAPI dnnl install")
endif()
get_filename_component(ALIA_DNNL_LIB_DIR "${ALIA_DNNL_LIBRARY}" DIRECTORY)
get_filename_component(ALIA_DNNL_ROOT "${ALIA_DNNL_LIB_DIR}/.." ABSOLUTE)
set(ALIA_DNNL_BIN_DIR "${ALIA_DNNL_ROOT}/bin")
message(STATUS "oneDNN: ${ALIA_DNNL_ROOT}")

set(ALIA_SYCL_BACKEND_OPTS
    "-Xfinalizer -SBIDBundle -Xfinalizer -SWSBDepReduction -Xfinalizer -nopresched -Xfinalizer -twoSrcBundleBCR")
if(ALIA_SYCL_AOT_DG2)
    set(ALIA_SYCL_XS_ARG
        "SHELL:-Xs \"-device dg2 -options \\\"-ze-intel-enable-auto-large-GRF-mode ${ALIA_SYCL_BACKEND_OPTS}\\\"\"")
else()
    set(ALIA_SYCL_XS_ARG
        "SHELL:-Xs \"${ALIA_SYCL_BACKEND_OPTS}\"")
endif()

set(ALIA_SYCL_USE_NO_RDC OFF)
if(ALIA_SYCL_NO_RDC AND ALIA_SYCL_AOT_DG2)
    set(ALIA_SYCL_USE_NO_RDC ON)
endif()

set(ALIA_SYCL_RDC_COMPILE_OPTS)
set(ALIA_SYCL_LINK_OPTS -fsycl)
if(ALIA_SYCL_USE_NO_RDC)
    # With -fno-sycl-rdc under DG2 AOT, ocloc runs per-TU during compilation (-c), producing
    # final device binaries inside each .obj. Linking uses plain -fsycl to avoid Windows
    # icx-cl 2026.2 'error: empty table'.
    list(APPEND ALIA_SYCL_RDC_COMPILE_OPTS -fno-sycl-rdc "${ALIA_SYCL_XS_ARG}")
else()
    # Under JIT (ALIA_SYCL_AOT_DG2=OFF) or explicit RDC AOT (ALIA_SYCL_NO_RDC=OFF),
    # sycl-post-link and clang-offload-wrapper run at link time, and icx-cl ignores -Xs
    # during -c. Always forward target/backend options on the link line so -Xfinalizer
    # flags are preserved.
    if(ALIA_SYCL_AOT_DG2)
        list(APPEND ALIA_SYCL_LINK_OPTS -fsycl-targets=spir64_gen)
    endif()
    list(APPEND ALIA_SYCL_LINK_OPTS "${ALIA_SYCL_XS_ARG}")
    list(APPEND ALIA_SYCL_LINK_OPTS "-fsycl-device-code-split=${ALIA_SYCL_DEVICE_CODE_SPLIT}")
    if(ALIA_SYCL_MAX_PARALLEL_LINK_JOBS GREATER 0)
        list(APPEND ALIA_SYCL_LINK_OPTS
            "-fsycl-max-parallel-link-jobs=${ALIA_SYCL_MAX_PARALLEL_LINK_JOBS}")
    endif()
endif()

set(ALIA_SYCL_SPLIT_OPT "-fsycl-device-code-split=${ALIA_SYCL_DEVICE_CODE_SPLIT}")

add_library(AliaSyclOptions INTERFACE)
# Attention and block-score ops call oneDNN directly; every SYCL target that
# compiles those ops needs the import library, not just AliaCoreOps.
target_link_libraries(AliaSyclOptions INTERFACE ${ALIA_DNNL_LIBRARY})
target_compile_options(AliaSyclOptions INTERFACE
    -fsycl
    $<$<BOOL:${ALIA_SYCL_AOT_DG2}>:-fsycl-targets=spir64_gen>
    ${ALIA_SYCL_RDC_COMPILE_OPTS}
    ${ALIA_SYCL_SPLIT_OPT}
    $<$<BOOL:${MSVC}>:-fsycl-default-sub-group-size=16>
)
target_link_options(AliaSyclOptions INTERFACE
    ${ALIA_SYCL_LINK_OPTS}
)
if(WIN32 AND MSVC)
    get_filename_component(ALIA_SYCL_COMPILER_BIN_DIR "${CMAKE_CXX_COMPILER}" DIRECTORY)
    file(GLOB ALIA_SYCL_CANDIDATE_DLLS LIST_DIRECTORIES FALSE
        "${ALIA_SYCL_COMPILER_BIN_DIR}/sycl*.dll")
    set(ALIA_SYCL_RUNTIME_DLL "")
    string(TOUPPER "${CMAKE_BUILD_TYPE}" ALIA_SYCL_BUILD_TYPE_UPPER)
    set(ALIA_SYCL_DLL_PATTERN "^sycl[0-9]+\\.dll$")
    if(ALIA_SYCL_BUILD_TYPE_UPPER STREQUAL "DEBUG")
        set(ALIA_SYCL_DLL_PATTERN "^sycl[0-9]+d\\.dll$")
    endif()
    foreach(ALIA_SYCL_CANDIDATE IN LISTS ALIA_SYCL_CANDIDATE_DLLS)
        get_filename_component(ALIA_SYCL_CANDIDATE_NAME "${ALIA_SYCL_CANDIDATE}" NAME)
        string(TOLOWER "${ALIA_SYCL_CANDIDATE_NAME}" ALIA_SYCL_CANDIDATE_LOWER)
        if(ALIA_SYCL_CANDIDATE_LOWER MATCHES "${ALIA_SYCL_DLL_PATTERN}")
            set(ALIA_SYCL_RUNTIME_DLL "${ALIA_SYCL_CANDIDATE_NAME}")
            break()
        endif()
    endforeach()

    add_library(AliaSyclEarlyEnv STATIC src/core/SyclRuntimeEarlyInit.cpp)
    target_include_directories(AliaSyclEarlyEnv PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_compile_options(AliaSyclEarlyEnv PRIVATE -fno-sycl -Wno-unused-command-line-argument)
    target_link_libraries(AliaSyclOptions INTERFACE AliaSyclEarlyEnv delayimp.lib)
    target_link_options(AliaSyclOptions INTERFACE
        "/Qoption,link,/INCLUDE:alia_early_sycl_env_init_ptr")
    if(ALIA_SYCL_RUNTIME_DLL)
        message(STATUS "Delay-loading ${ALIA_SYCL_RUNTIME_DLL} for pre-UR Level Zero defaults")
        target_link_options(AliaSyclOptions INTERFACE
            "/Qoption,link,/DELAYLOAD:${ALIA_SYCL_RUNTIME_DLL}")
    endif()
endif()
# Enable >4GB device allocations on Intel GPUs (passed through to IGC via -Xs)
# NOTE: regresses decode ~10% on Arc A770.  Keep for reference; enable only if
# >4GB buffers are actually needed (e.g. >13B models on 16GB GPUs).
# set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -Xs -ze-intel-greater-than-4GB-buffer-required")
# set(CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS} -Xs -ze-intel-greater-than-4GB-buffer-required")

# ============================================================
# Source file lists
# ============================================================

set(CHAT_SOURCES
    src/chat/AssistantOutputParser.cpp
    src/chat/BuiltinTemplates.cpp
    src/chat/ChatFormatter.cpp
    src/chat/ChatJson.cpp
    src/chat/ChatStreamJson.cpp
    src/chat/ChatSessionState.cpp
    src/chat/ChatTemplateEngine.cpp
    src/chat/StructuredStreamParser.cpp
    src/chat/ToolPolicy.cpp
)

set(JINJA_SOURCES
    src/templates/jinja/lexer.cpp
    src/templates/jinja/parser.cpp
    src/templates/jinja/runtime.cpp
    src/templates/jinja/jinja_string.cpp
    src/templates/jinja/jinja_unicode.cpp
    src/templates/jinja/value.cpp
)

# Core CPU-only library sources (no SYCL / GPU runtime dependency)
set(CORE_CPU_SOURCES
    ${CHAT_SOURCES}
    ${JINJA_SOURCES}
    src/engine/AsrText.cpp
    src/memory/LargePages.cpp
    src/core/ExecutionTrace.cpp
    src/utils/Tokenizer.cpp
    src/utils/ModelConfig.cpp
    src/utils/ModelSpec.cpp
    src/utils/MemoryMappedFile.cpp
    src/utils/ForceAlignerPostProcess.cpp
    src/utils/Base64.cpp
    src/utils/JsonParser.cpp
    src/vision/DetectionRenderer.cpp
    src/audio/AudioPreprocessor.cpp
    src/profile/Profiling.cpp
)

# Core SYCL/Aurex operator sources (no model backends)
set(CORE_OPS_SOURCES
    src/core/ContextAurex.cpp
    src/memory/KVCache.cpp
    src/utils/SafeTensors.cpp
    src/lora/LoraLoader.cpp
    src/ops/Linear.cpp
    src/ops/Bnb4BitLinear.cpp
    src/ops/Projection.cpp
    src/ops/NormOps.cpp
    src/ops/AttentionOps.cpp
    src/ops/ElementwiseOps.cpp
    src/ops/VisionOps.cpp
    src/ops/SamplingOps.cpp
    src/ops/Transpose.cpp
    src/ops/ConvOps.cpp
    src/ops/GatedDeltaNetOps.cpp
    src/ops/GdnChunkOps.cpp
    src/ops/HyperConnectionOps.cpp
    src/ops/MoeRouterOps.cpp
    src/ops/MoeDecodeOps.cpp
    src/ops/MoePrefillOps.cpp
    src/ops/MoeExpertXmx.cpp
    src/ops/Qwen4ExpCpuExpertOps.cpp
    src/ops/QsaIndexerOps.cpp
    src/ops/QsaKvStreamOps.cpp
)

# Family-scoped model & engine source lists (acyclic DAG)
set(MODEL_DENSE_SOURCES
    src/models/Qwen3Backend.cpp
)

set(MODEL_QWEN35_SOURCES
    src/models/Qwen35HybridBackend.cpp
    src/vision/Qwen35VisionEncoder.cpp
)

set(MODEL_QWEN4EXP_ARENA_SOURCES
    src/models/Qwen4ExpExpertExecutor.cpp
    src/models/Qwen4ExpExpertReader.cpp
    src/models/Qwen4ExpHostArena.cpp
    src/models/Qwen4ExpAdaptiveCache.cpp
)

set(MODEL_QWEN4EXP_SOURCES
    src/models/Qwen4ExpPle.cpp
    src/models/Qwen4ExpLoader.cpp
    src/models/Qwen4ExpSession.cpp
    src/models/Qwen4ExpMoeDispatch.cpp
    src/models/Qwen4ExpForward.cpp
    src/models/Qwen4ExpL0Decode.cpp
    src/models/Qwen4ExpMtpDraft.cpp
    src/models/Qwen4ExpMtpRuntime.cpp
    src/models/Qwen4ExpPrefill.cpp
)

set(MODEL_AUDIO_SOURCES
    src/models/Qwen3ASRBackend.cpp
    src/models/Qwen3ForceAlignerBackend.cpp
    src/models/Qwen3TTSBackend.cpp
    src/audio/Qwen3ASRAudioEncoder.cpp
    src/audio/SpeakerEncoder.cpp
    src/audio/GpuSpeakerEncoder.cpp
    src/audio/MimiEncoder.cpp
)

set(MODEL_DIFFUSION_SOURCES
    src/models/DiffusionGemmaBnb4Backend.cpp
    src/generation/DiffusionGemmaGenerator.cpp
    src/vision/Gemma4VisionEncoder.cpp
    src/vision/Yolo26Detector.cpp
)

set(ENGINE_SOURCES
    src/engine/EngineLoad.cpp
    src/engine/EngineContext.cpp
    src/engine/EngineGeneration.cpp
    src/engine/EngineAudio.cpp
    src/engine/EngineAudioCache.cpp
    src/engine/EngineBenchmark.cpp
    src/engine/EngineDetection.cpp
    src/inference/Model.cpp
    src/inference/Session.cpp
    src/inference/Request.cpp
    src/inference/Scheduler.cpp
    src/profile/Device.cpp
    src/api/alia_api.cpp
    src/bench/Benchmark.cpp
)

# Model backends, engine, inference runtime, vision/audio towers, CLI-facing API
set(MODEL_SOURCES
    ${MODEL_DENSE_SOURCES}
    ${MODEL_QWEN35_SOURCES}
    ${MODEL_QWEN4EXP_ARENA_SOURCES}
    ${MODEL_QWEN4EXP_SOURCES}
    ${MODEL_AUDIO_SOURCES}
    ${MODEL_DIFFUSION_SOURCES}
    ${ENGINE_SOURCES}
)

set(LIB_SOURCES
    ${CORE_CPU_SOURCES}
    ${CORE_OPS_SOURCES}
    ${MODEL_SOURCES}
)

# CLI-only sources
set(CLI_SOURCES
    src/cli/CLI.cpp
)

# Lightweight chat tests
set(CHAT_TEST_SOURCES
    ${CHAT_SOURCES}
    ${JINJA_SOURCES}
    tests/chat/ChatTestMain.cpp
    tests/chat/AssistantOutputParserTests.cpp
    tests/chat/ChatJsonTests.cpp
    tests/chat/ChatStreamJsonTests.cpp
    tests/chat/ChatTemplateEngineTests.cpp
    tests/chat/ChatFormatterTests.cpp
    tests/chat/ThinkingBudgetControllerTests.cpp
    tests/chat/StructuredStreamParserTests.cpp
    tests/chat/ToolPolicyTests.cpp
)

# Third-party
set(SIMDJSON_SOURCES
    third_party/simdjson/simdjson.cpp
)

set(SOXR_SOURCES
    third_party/soxr/soxr.c
    third_party/soxr/data-io.c
    third_party/soxr/dbesi0.c
    third_party/soxr/filter.c
    third_party/soxr/cr.c
    third_party/soxr/cr32.c
    third_party/soxr/cr64.c
    third_party/soxr/fft4g32.c
    third_party/soxr/fft4g64.c
    third_party/soxr/vr32.c
)

# ============================================================
# Include directories
# ============================================================
include_directories(${PROJECT_SOURCE_DIR}/include)
include_directories(${PROJECT_SOURCE_DIR}/third_party/soxr)
include_directories(${PROJECT_SOURCE_DIR}/src/utils)
include_directories(${PROJECT_SOURCE_DIR}/src/core)
include_directories(${PROJECT_SOURCE_DIR}/src/ops)
include_directories(${PROJECT_SOURCE_DIR}/src/memory)
include_directories(${PROJECT_SOURCE_DIR}/src/models)
include_directories(${PROJECT_SOURCE_DIR}/src/audio)
include_directories(${PROJECT_SOURCE_DIR}/src/bench)
include_directories(${PROJECT_SOURCE_DIR}/src/lora)
include_directories(${PROJECT_SOURCE_DIR}/src)
include_directories(${PROJECT_SOURCE_DIR}/third_party/dr_libs)
include_directories(${PROJECT_SOURCE_DIR}/src/templates/jinja)

# Optional Level Zero SDK support for device-polled host USM. The Context API
# fails closed at runtime when this is unavailable.
set(ALIA_LEVEL_ZERO_ROOT "" CACHE PATH "Level Zero SDK root")
if(WIN32)
    file(GLOB ALIA_LEVEL_ZERO_SDK_CANDIDATES LIST_DIRECTORIES true
        "C:/Program Files/LevelZeroSDK/*")
    list(SORT ALIA_LEVEL_ZERO_SDK_CANDIDATES COMPARE NATURAL ORDER DESCENDING)
endif()
find_path(ALIA_LEVEL_ZERO_INCLUDE_DIR
    NAMES level_zero/ze_api.h
    HINTS
        "${ALIA_LEVEL_ZERO_ROOT}"
        "$ENV{LEVEL_ZERO_ROOT}"
        "$ENV{ZE_ROOT}"
        ${ALIA_LEVEL_ZERO_SDK_CANDIDATES}
    PATH_SUFFIXES include
)
find_library(ALIA_LEVEL_ZERO_LOADER_LIBRARY
    NAMES ze_loader
    HINTS
        "${ALIA_LEVEL_ZERO_ROOT}"
        "$ENV{LEVEL_ZERO_ROOT}"
        "$ENV{ZE_ROOT}"
        ${ALIA_LEVEL_ZERO_SDK_CANDIDATES}
    PATH_SUFFIXES lib
)
if(ALIA_LEVEL_ZERO_INCLUDE_DIR AND ALIA_LEVEL_ZERO_LOADER_LIBRARY)
    add_library(AliaLevelZero INTERFACE)
    target_include_directories(AliaLevelZero INTERFACE
        "${ALIA_LEVEL_ZERO_INCLUDE_DIR}")
    target_compile_definitions(AliaLevelZero INTERFACE ALIA_HAS_LEVEL_ZERO=1)
    target_link_libraries(AliaLevelZero INTERFACE
        "${ALIA_LEVEL_ZERO_LOADER_LIBRARY}")
    message(STATUS "Level Zero SDK: ${ALIA_LEVEL_ZERO_LOADER_LIBRARY}")
else()
    message(STATUS
        "Level Zero SDK not found; alloc_host_uncached will fail closed")
endif()

# ============================================================
# Dependencies
# ============================================================
set(AUREX_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(AUREX_BUILD_BENCH OFF CACHE BOOL "" FORCE)
set(AUREX_BUILD_ONEDNN_BENCH OFF CACHE BOOL "" FORCE)
set(AUREX_SYCL_AOT_DG2 ${ALIA_SYCL_AOT_DG2} CACHE BOOL "" FORCE)
set(AUREX_SYCL_NO_RDC ${ALIA_SYCL_NO_RDC} CACHE BOOL "" FORCE)
set(AUREX_SYCL_DEVICE_CODE_SPLIT "${ALIA_SYCL_DEVICE_CODE_SPLIT}" CACHE STRING "" FORCE)
set(AUREX_SYCL_MAX_PARALLEL_LINK_JOBS "${ALIA_SYCL_MAX_PARALLEL_LINK_JOBS}" CACHE STRING "" FORCE)
if(ALIA_LEVEL_ZERO_INCLUDE_DIR AND ALIA_LEVEL_ZERO_LOADER_LIBRARY)
    set(AUREX_L0_INCLUDE_DIR "${ALIA_LEVEL_ZERO_INCLUDE_DIR}" CACHE PATH "" FORCE)
    set(AUREX_L0_LOADER_LIB "${ALIA_LEVEL_ZERO_LOADER_LIBRARY}" CACHE FILEPATH "" FORCE)
endif()
set(ALIA_AUREX_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../Aurex" CACHE PATH
    "Path to sibling Aurex source directory")
if(NOT EXISTS "${ALIA_AUREX_DIR}/CMakeLists.txt")
    message(FATAL_ERROR
        "Aurex source directory not found at '${ALIA_AUREX_DIR}'. "
        "Clone Aurex as a sibling directory (../Aurex) or pass -DALIA_AUREX_DIR=<path>.")
endif()
add_subdirectory("${ALIA_AUREX_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/aurex_build" EXCLUDE_FROM_ALL)
add_library(simdjson STATIC ${SIMDJSON_SOURCES})
target_include_directories(simdjson PUBLIC ${PROJECT_SOURCE_DIR}/third_party/simdjson)

add_library(soxr STATIC ${SOXR_SOURCES})
target_include_directories(soxr PUBLIC ${PROJECT_SOURCE_DIR}/third_party/soxr)
target_compile_definitions(soxr PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX SOXR_LIB=1)
set_target_properties(soxr PROPERTIES LINKER_LANGUAGE CXX)
if(WIN32)
    target_compile_options(soxr PRIVATE
        -fno-sycl
        -Wno-unused-command-line-argument)
endif()

if(WIN32)
    get_filename_component(ALIA_COMPILER_BIN_DIR "${CMAKE_CXX_COMPILER}" DIRECTORY)
    get_filename_component(ALIA_COMPILER_ROOT
        "${ALIA_COMPILER_BIN_DIR}/.." ABSOLUTE)
    add_library(simdjson_proxy STATIC ${SIMDJSON_SOURCES})
    target_compile_options(simdjson_proxy PRIVATE
        -fno-sycl
        -Wno-unused-command-line-argument)
    set_target_properties(simdjson_proxy PROPERTIES
        MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
    target_include_directories(simdjson_proxy PUBLIC
        ${PROJECT_SOURCE_DIR}/third_party/simdjson)
endif()

find_package(Threads REQUIRED)
find_package(TBB CONFIG REQUIRED)

# ============================================================
# Split Static Libraries: AliaCore (CPU) -> AliaCoreOps (SYCL Ops) -> Family Models -> AliaEngine
# AliaLib remains an aggregate INTERFACE library for backwards compatibility.
# ============================================================
add_library(AliaCore STATIC ${CORE_CPU_SOURCES})
target_compile_definitions(AliaCore PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN ALIA_STATIC_LIB)
target_compile_options(AliaCore PRIVATE -fno-sycl -Wno-unused-command-line-argument)
target_link_libraries(AliaCore PUBLIC simdjson soxr Threads::Threads)
if(WIN32)
    target_link_libraries(AliaCore PUBLIC windowscodecs ole32)
    target_link_directories(AliaCore PUBLIC "${ALIA_COMPILER_ROOT}/lib")
endif()
target_include_directories(AliaCore PUBLIC
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
)

add_library(AliaCoreOps STATIC ${CORE_OPS_SOURCES})
target_compile_definitions(AliaCoreOps PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN ALIA_STATIC_LIB)
target_link_libraries(AliaCoreOps PUBLIC AliaCore Aurex::aurex AliaSyclOptions)
target_link_libraries(AliaCoreOps PUBLIC TBB::tbb)
if(TARGET AliaLevelZero)
    target_link_libraries(AliaCoreOps PUBLIC AliaLevelZero)
endif()
target_include_directories(AliaCoreOps PUBLIC
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
    ${ALIA_DNNL_INCLUDE_DIR}
)
target_link_libraries(AliaCoreOps PUBLIC ${ALIA_DNNL_LIBRARY})

add_library(AliaModelDense STATIC ${MODEL_DENSE_SOURCES})
target_compile_definitions(AliaModelDense PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN ALIA_STATIC_LIB)
target_link_libraries(AliaModelDense PUBLIC AliaCoreOps)
target_include_directories(AliaModelDense PUBLIC
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
)

add_library(AliaModelQwen35 STATIC ${MODEL_QWEN35_SOURCES})
target_compile_definitions(AliaModelQwen35 PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN ALIA_STATIC_LIB)
target_link_libraries(AliaModelQwen35 PUBLIC AliaCoreOps)
target_include_directories(AliaModelQwen35 PUBLIC
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
)

add_library(AliaModelQwen4ExpArena STATIC ${MODEL_QWEN4EXP_ARENA_SOURCES})
target_compile_definitions(AliaModelQwen4ExpArena PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN ALIA_STATIC_LIB)
target_link_libraries(AliaModelQwen4ExpArena PUBLIC AliaCoreOps)
target_include_directories(AliaModelQwen4ExpArena PUBLIC
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
)

add_library(AliaModelQwen4Exp STATIC ${MODEL_QWEN4EXP_SOURCES})
target_compile_definitions(AliaModelQwen4Exp PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN ALIA_STATIC_LIB)
target_link_libraries(AliaModelQwen4Exp PUBLIC AliaModelQwen4ExpArena)
target_include_directories(AliaModelQwen4Exp PUBLIC
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
)

add_library(AliaModelAudio STATIC ${MODEL_AUDIO_SOURCES})
target_compile_definitions(AliaModelAudio PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN ALIA_STATIC_LIB)
target_link_libraries(AliaModelAudio PUBLIC AliaCoreOps)
target_include_directories(AliaModelAudio PUBLIC
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
)

add_library(AliaModelDiffusion STATIC ${MODEL_DIFFUSION_SOURCES})
target_compile_definitions(AliaModelDiffusion PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN ALIA_STATIC_LIB)
target_link_libraries(AliaModelDiffusion PUBLIC AliaCoreOps)
target_include_directories(AliaModelDiffusion PUBLIC
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
)

add_library(AliaEngine STATIC ${ENGINE_SOURCES})
target_compile_definitions(AliaEngine PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN ALIA_STATIC_LIB)
target_link_libraries(AliaEngine PUBLIC
    AliaModelDense
    AliaModelQwen35
    AliaModelQwen4Exp
    AliaModelAudio
    AliaModelDiffusion
)
target_include_directories(AliaEngine PUBLIC
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
)

add_library(AliaModels ALIAS AliaEngine)

add_library(AliaLib INTERFACE)
target_link_libraries(AliaLib INTERFACE AliaEngine)

alia_configure_sycl_pch()
set(ALIA_CORE_OPS_SYCL_PCH_SOURCES ${CORE_OPS_SOURCES})
list(REMOVE_ITEM ALIA_CORE_OPS_SYCL_PCH_SOURCES
    src/ops/Qwen4ExpCpuExpertOps.cpp
    src/core/ContextAurex.cpp
)
alia_enable_sycl_pch(AliaCoreOps SOURCES ${ALIA_CORE_OPS_SYCL_PCH_SOURCES})

alia_enable_sycl_pch(AliaModelDense SOURCES ${MODEL_DENSE_SOURCES})
alia_enable_sycl_pch(AliaModelQwen35 SOURCES ${MODEL_QWEN35_SOURCES})

set(ALIA_QWEN4EXP_ARENA_SYCL_PCH_SOURCES ${MODEL_QWEN4EXP_ARENA_SOURCES})
list(REMOVE_ITEM ALIA_QWEN4EXP_ARENA_SYCL_PCH_SOURCES
    src/models/Qwen4ExpExpertReader.cpp
)
alia_enable_sycl_pch(AliaModelQwen4ExpArena SOURCES ${ALIA_QWEN4EXP_ARENA_SYCL_PCH_SOURCES})

alia_enable_sycl_pch(AliaModelQwen4Exp SOURCES ${MODEL_QWEN4EXP_SOURCES})
alia_enable_sycl_pch(AliaModelAudio SOURCES ${MODEL_AUDIO_SOURCES})
alia_enable_sycl_pch(AliaModelDiffusion SOURCES ${MODEL_DIFFUSION_SOURCES})

set(ALIA_ENGINE_SYCL_PCH_SOURCES ${ENGINE_SOURCES})
list(REMOVE_ITEM ALIA_ENGINE_SYCL_PCH_SOURCES
    src/inference/Session.cpp
    src/inference/Request.cpp
    src/inference/Scheduler.cpp
)
alia_enable_sycl_pch(AliaEngine SOURCES ${ALIA_ENGINE_SYCL_PCH_SOURCES})

# ============================================================
# Shared Library: AliaShared
# ============================================================
if(WIN32)
    add_library(AliaShared SHARED
        src/proxy/AliaProxyApi.cpp
        src/proxy/ProxyEngine.cpp
        src/proxy/ProxyLogging.cpp
        src/proxy/LegacyTextSession.cpp
        src/proxy/LegacyInferenceBridge.cpp
        src/utils/Tokenizer.cpp
        src/utils/ModelSpec.cpp
        src/profile/Profiling.cpp
        ${CHAT_SOURCES}
        ${JINJA_SOURCES}
        src/runtime/RuntimeDirectory.cpp
        src/runtime/ChildEnvironment.cpp
        src/runtime/WorkerProcess.cpp
        src/ipc/IpcProtocol.cpp
        src/ipc/Win32Pipe.cpp
    )
    target_compile_options(AliaShared PRIVATE
        -fno-sycl
        -Wno-unused-command-line-argument
        /fp:precise)
    target_link_options(AliaShared PRIVATE -fno-sycl)
    set_target_properties(AliaShared PROPERTIES
        MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
    target_link_directories(AliaShared PRIVATE "${ALIA_COMPILER_ROOT}/lib")
    target_link_libraries(AliaShared PRIVATE simdjson_proxy AliaBuildIdentity)
else()
    set_target_properties(aurex simdjson soxr PROPERTIES POSITION_INDEPENDENT_CODE ON)
    add_library(AliaShared SHARED ${LIB_SOURCES})
    target_link_libraries(AliaShared PUBLIC Aurex::aurex simdjson soxr AliaSyclOptions
        TBB::tbb Threads::Threads)
    if(TARGET AliaLevelZero)
        target_link_libraries(AliaShared PRIVATE AliaLevelZero)
    endif()
endif()
target_compile_definitions(AliaShared PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN ALIA_BUILDING_DLL)
target_include_directories(AliaShared PUBLIC
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
)
set_target_properties(AliaShared PROPERTIES OUTPUT_NAME "AliaShared")

# ============================================================
# Executable: Alia
# ============================================================
add_executable(Alia src/main.cpp ${CLI_SOURCES})
target_compile_definitions(Alia PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN ALIA_STATIC_LIB)
target_link_libraries(Alia PRIVATE AliaLib)
alia_enable_sycl_pch(Alia SOURCES src/main.cpp ${CLI_SOURCES})

# ============================================================
# Executable: AliaChatTests
# ============================================================
add_executable(AliaChatTests ${CHAT_TEST_SOURCES})
target_compile_definitions(AliaChatTests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN ALIA_STATIC_LIB)
target_include_directories(AliaChatTests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/chat
)
target_link_libraries(AliaChatTests PRIVATE simdjson)
enable_testing()
add_test(NAME AliaChatTests COMMAND AliaChatTests)
set_tests_properties(AliaChatTests PROPERTIES LABELS "cpu;chat" TIMEOUT 60)

# Request validation must retain NaN/Inf checks despite the kernel-oriented
# global fast-math flags. Keep this override local to the host state machine.
if(MSVC)
    set_property(SOURCE src/inference/Request.cpp APPEND PROPERTY COMPILE_OPTIONS /fp:precise)
else()
    set_property(SOURCE src/inference/Request.cpp APPEND PROPERTY COMPILE_OPTIONS -fno-fast-math)
endif()

target_link_libraries(AliaShared PRIVATE Threads::Threads)
add_executable(AliaRequestStateTests
    tests/inference/RequestStateTests.cpp
    src/inference/Session.cpp
    src/inference/Request.cpp
    src/profile/Profiling.cpp
)
target_include_directories(AliaRequestStateTests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_definitions(AliaRequestStateTests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
target_compile_options(AliaRequestStateTests PRIVATE -fno-sycl)
target_link_options(AliaRequestStateTests PRIVATE -fno-sycl)
if(MSVC)
    target_compile_options(AliaRequestStateTests PRIVATE /fp:precise)
else()
    target_compile_options(AliaRequestStateTests PRIVATE -fno-fast-math)
endif()
target_link_libraries(AliaRequestStateTests PRIVATE Threads::Threads)
add_test(NAME AliaRequestStateTests COMMAND AliaRequestStateTests)
set_tests_properties(AliaRequestStateTests PROPERTIES LABELS "cpu;inference" TIMEOUT 30)

add_executable(AliaSchedulerTests
    tests/inference/SchedulerTests.cpp
    src/inference/Session.cpp
    src/inference/Request.cpp
    src/inference/Scheduler.cpp
    src/profile/Profiling.cpp
)
target_include_directories(AliaSchedulerTests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_definitions(AliaSchedulerTests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
target_compile_options(AliaSchedulerTests PRIVATE -fno-sycl)
target_link_options(AliaSchedulerTests PRIVATE -fno-sycl)
if(MSVC)
    target_compile_options(AliaSchedulerTests PRIVATE /fp:precise)
else()
    target_compile_options(AliaSchedulerTests PRIVATE -fno-fast-math)
endif()
target_link_libraries(AliaSchedulerTests PRIVATE Threads::Threads)
add_test(NAME AliaSchedulerTests COMMAND AliaSchedulerTests)
set_tests_properties(AliaSchedulerTests PROPERTIES LABELS "cpu;inference" TIMEOUT 60)

add_executable(AliaSessionBatchTests
    tests/inference/SessionBatchTests.cpp
    src/inference/Session.cpp
    src/inference/Request.cpp
    src/profile/Profiling.cpp)
target_include_directories(AliaSessionBatchTests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_definitions(AliaSessionBatchTests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
target_compile_options(AliaSessionBatchTests PRIVATE -fno-sycl)
target_link_options(AliaSessionBatchTests PRIVATE -fno-sycl)
if(MSVC)
    target_compile_options(AliaSessionBatchTests PRIVATE /fp:precise)
else()
    target_compile_options(AliaSessionBatchTests PRIVATE -fno-fast-math)
endif()
target_link_libraries(AliaSessionBatchTests PRIVATE Threads::Threads)
add_test(NAME AliaSessionBatchTests COMMAND AliaSessionBatchTests)
set_tests_properties(AliaSessionBatchTests PROPERTIES LABELS "cpu;inference;batch" TIMEOUT 30)

add_executable(AliaSessionMemoryTests tests/inference/SessionMemoryTests.cpp)
target_include_directories(AliaSessionMemoryTests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_definitions(AliaSessionMemoryTests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
target_compile_options(AliaSessionMemoryTests PRIVATE -fno-sycl)
target_link_options(AliaSessionMemoryTests PRIVATE -fno-sycl)
add_test(NAME AliaSessionMemoryTests COMMAND AliaSessionMemoryTests)
set_tests_properties(AliaSessionMemoryTests PROPERTIES LABELS "cpu;inference" TIMEOUT 30)

add_executable(AliaExecutionResourcesTests tests/inference/ExecutionResourcesTests.cpp)
target_compile_definitions(AliaExecutionResourcesTests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN ALIA_STATIC_LIB)
if(MSVC)
    target_compile_options(AliaExecutionResourcesTests PRIVATE /fp:precise)
else()
    target_compile_options(AliaExecutionResourcesTests PRIVATE -fno-fast-math)
endif()
target_link_libraries(AliaExecutionResourcesTests PRIVATE AliaLib)
add_test(NAME AliaExecutionResourcesTests COMMAND AliaExecutionResourcesTests)
set_tests_properties(AliaExecutionResourcesTests PROPERTIES
    LABELS "gpu;inference" RESOURCE_LOCK alia_gpu TIMEOUT 300)

add_executable(AliaLoraExecutionTests tests/inference/LoraExecutionTests.cpp)
target_compile_definitions(AliaLoraExecutionTests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN ALIA_STATIC_LIB)
if(MSVC)
    target_compile_options(AliaLoraExecutionTests PRIVATE /fp:precise)
else()
    target_compile_options(AliaLoraExecutionTests PRIVATE -fno-fast-math)
endif()
target_link_libraries(AliaLoraExecutionTests PRIVATE AliaCoreOps)
add_test(NAME AliaLoraExecutionFusedTests COMMAND AliaLoraExecutionTests fused)
add_test(NAME AliaLoraExecutionDnnlTests COMMAND AliaLoraExecutionTests dnnl)
set_tests_properties(AliaLoraExecutionFusedTests AliaLoraExecutionDnnlTests PROPERTIES
    LABELS "gpu;inference;lora" RESOURCE_LOCK alia_gpu TIMEOUT 120)

add_executable(AliaLayerReferenceTests tests/inference/LayerReferenceTests.cpp)
target_compile_definitions(AliaLayerReferenceTests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN ALIA_STATIC_LIB)
if(MSVC)
    target_compile_options(AliaLayerReferenceTests PRIVATE /fp:precise)
else()
    target_compile_options(AliaLayerReferenceTests PRIVATE -fno-fast-math)
endif()
target_link_libraries(AliaLayerReferenceTests PRIVATE AliaLib)
# Explicit --write/--compare inputs prevent a test from generating its own oracle.
add_test(NAME AliaLayerReferenceTests COMMAND AliaLayerReferenceTests)
set_tests_properties(AliaLayerReferenceTests PROPERTIES
    LABELS "gpu;inference;reference" RESOURCE_LOCK alia_gpu SKIP_RETURN_CODE 77 TIMEOUT 600)

set(_batch_link_Qwen3Batch AliaModelDense)
set(_batch_link_HybridBatch AliaModelQwen35)
set(_batch_link_BatchInference AliaLib)
set(_batch_link_DecodeRowProjection AliaCoreOps)
foreach(batchTarget IN ITEMS Qwen3Batch HybridBatch BatchInference DecodeRowProjection)
    add_executable(Alia${batchTarget}Tests tests/inference/${batchTarget}Tests.cpp)
    target_compile_definitions(Alia${batchTarget}Tests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN ALIA_STATIC_LIB)
    if(MSVC)
        target_compile_options(Alia${batchTarget}Tests PRIVATE /fp:precise)
    else()
        target_compile_options(Alia${batchTarget}Tests PRIVATE -fno-fast-math)
    endif()
    target_link_libraries(Alia${batchTarget}Tests PRIVATE ${_batch_link_${batchTarget}})
    add_test(NAME Alia${batchTarget}Tests COMMAND Alia${batchTarget}Tests)
    set_tests_properties(Alia${batchTarget}Tests PROPERTIES
        LABELS "gpu;inference;batch" RESOURCE_LOCK alia_gpu SKIP_RETURN_CODE 77 TIMEOUT 600)
endforeach()

add_executable(AliaModelAllocationTests tests/inference/ModelAllocationTests.cpp)
target_compile_definitions(AliaModelAllocationTests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN ALIA_STATIC_LIB)
if(MSVC)
    target_compile_options(AliaModelAllocationTests PRIVATE /fp:precise)
else()
    target_compile_options(AliaModelAllocationTests PRIVATE -fno-fast-math)
endif()
target_link_libraries(AliaModelAllocationTests PRIVATE AliaLib)
add_test(NAME AliaModelAllocationTests COMMAND AliaModelAllocationTests)
set_tests_properties(AliaModelAllocationTests PROPERTIES
    LABELS "gpu;inference" RESOURCE_LOCK alia_gpu SKIP_RETURN_CODE 77 TIMEOUT 1200)

add_executable(AliaQwen3SessionTests tests/inference/Qwen3SessionTests.cpp)
target_compile_definitions(AliaQwen3SessionTests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN ALIA_STATIC_LIB)
if(MSVC)
    target_compile_options(AliaQwen3SessionTests PRIVATE /fp:precise)
else()
    target_compile_options(AliaQwen3SessionTests PRIVATE -fno-fast-math)
endif()
target_link_libraries(AliaQwen3SessionTests PRIVATE AliaLib)
add_test(NAME AliaQwen3SessionTests COMMAND AliaQwen3SessionTests)
set_tests_properties(AliaQwen3SessionTests PROPERTIES
    LABELS "gpu;inference" RESOURCE_LOCK alia_gpu
    SKIP_RETURN_CODE 77 TIMEOUT 600)

add_executable(AliaQwen3SchedulerTests tests/inference/Qwen3SchedulerTests.cpp)
target_compile_definitions(AliaQwen3SchedulerTests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN ALIA_STATIC_LIB)
if(MSVC)
    target_compile_options(AliaQwen3SchedulerTests PRIVATE /fp:precise)
else()
    target_compile_options(AliaQwen3SchedulerTests PRIVATE -fno-fast-math)
endif()
target_link_libraries(AliaQwen3SchedulerTests PRIVATE AliaLib)
add_test(NAME AliaQwen3SchedulerTests COMMAND AliaQwen3SchedulerTests)
set_tests_properties(AliaQwen3SchedulerTests PROPERTIES
    LABELS "gpu;inference" RESOURCE_LOCK alia_gpu
    SKIP_RETURN_CODE 77 TIMEOUT 600)

add_executable(AliaQwen35SessionTests tests/inference/Qwen35SessionTests.cpp)
target_compile_definitions(AliaQwen35SessionTests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN ALIA_STATIC_LIB)
if(MSVC)
    target_compile_options(AliaQwen35SessionTests PRIVATE /fp:precise)
else()
    target_compile_options(AliaQwen35SessionTests PRIVATE -fno-fast-math)
endif()
target_link_libraries(AliaQwen35SessionTests PRIVATE AliaLib)
add_test(NAME AliaQwen35SessionTests COMMAND AliaQwen35SessionTests)
add_test(NAME AliaQwen35Bf16SessionTests COMMAND AliaQwen35SessionTests --storage bf16)
set_tests_properties(AliaQwen35SessionTests AliaQwen35Bf16SessionTests PROPERTIES
    LABELS "gpu;inference" RESOURCE_LOCK alia_gpu
    SKIP_RETURN_CODE 77 TIMEOUT 600)

add_executable(AliaQwen4ExpSessionTests tests/inference/Qwen4ExpSessionTests.cpp)
target_compile_definitions(AliaQwen4ExpSessionTests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN ALIA_STATIC_LIB)
target_link_libraries(AliaQwen4ExpSessionTests PRIVATE AliaLib)
add_test(NAME AliaQwen4ExpSessionTests COMMAND AliaQwen4ExpSessionTests)
set_tests_properties(AliaQwen4ExpSessionTests PROPERTIES
    LABELS "gpu;inference;qwen4exp" RESOURCE_LOCK alia_gpu
    SKIP_RETURN_CODE 77 TIMEOUT 300)

add_executable(AliaQwen35GroupedBf16Tests tests/inference/Qwen35GroupedBf16Tests.cpp)
target_compile_definitions(AliaQwen35GroupedBf16Tests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN ALIA_STATIC_LIB)
if(MSVC)
    target_compile_options(AliaQwen35GroupedBf16Tests PRIVATE /fp:precise)
else()
    target_compile_options(AliaQwen35GroupedBf16Tests PRIVATE -fno-fast-math)
endif()
target_link_libraries(AliaQwen35GroupedBf16Tests PRIVATE AliaModelQwen35)

add_executable(AliaDeferredLoggingTests
    tests/inference/DeferredLoggingTests.cpp
    src/profile/Profiling.cpp)
target_include_directories(AliaDeferredLoggingTests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_definitions(AliaDeferredLoggingTests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
target_compile_options(AliaDeferredLoggingTests PRIVATE -fno-sycl)
target_link_options(AliaDeferredLoggingTests PRIVATE -fno-sycl)
target_link_libraries(AliaDeferredLoggingTests PRIVATE Threads::Threads)
add_test(NAME AliaDeferredLoggingTests COMMAND AliaDeferredLoggingTests)
set_tests_properties(AliaDeferredLoggingTests PROPERTIES LABELS "cpu;inference" TIMEOUT 30)

find_program(ALIA_PWSH_EXECUTABLE NAMES pwsh)
if(ALIA_PWSH_EXECUTABLE)
    add_test(NAME AliaQwen35GroupedBf16Tests
        COMMAND "${ALIA_PWSH_EXECUTABLE}" -NoProfile -File
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/inference/Qwen35GroupedBf16Tests.ps1"
            -Executable "$<TARGET_FILE:AliaQwen35GroupedBf16Tests>"
            -OutputRoot "${CMAKE_CURRENT_BINARY_DIR}/Testing/Temporary")
    set_tests_properties(AliaQwen35GroupedBf16Tests PROPERTIES
        LABELS "gpu;inference" RESOURCE_LOCK alia_gpu TIMEOUT 600)
    add_test(NAME AliaTokenTraceComparisonTests
        COMMAND "${ALIA_PWSH_EXECUTABLE}" -NoProfile -File
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/inference/TokenTraceComparisonTests.ps1")
    set_tests_properties(AliaTokenTraceComparisonTests PROPERTIES LABELS "cpu;inference" TIMEOUT 120)
endif()
add_test(
    NAME AliaRuntimeDllSelectionCMakeTests
    COMMAND ${CMAKE_COMMAND} -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/cmake/RuntimeDllSelectionTests.cmake"
)
set_tests_properties(AliaRuntimeDllSelectionCMakeTests PROPERTIES LABELS "cpu;cmake" TIMEOUT 60)

add_executable(AliaBnb4BitLinearKernelTests
    tests/ops/Bnb4BitLinearKernelTests.cpp
    src/core/ContextAurex.cpp
    src/core/ExecutionTrace.cpp
    src/memory/LargePages.cpp)
target_compile_definitions(AliaBnb4BitLinearKernelTests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
target_include_directories(AliaBnb4BitLinearKernelTests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/simdjson
)
target_link_libraries(AliaBnb4BitLinearKernelTests PRIVATE
    Aurex::aurex simdjson AliaSyclOptions)
add_test(NAME AliaBnb4BitLinearKernelTests COMMAND AliaBnb4BitLinearKernelTests)
set_tests_properties(AliaBnb4BitLinearKernelTests PROPERTIES
    LABELS "gpu;ops" RESOURCE_LOCK alia_gpu TIMEOUT 180)

add_executable(AliaQsaAttentionProbe
    tests/ops/QsaAttentionProbe.cpp
    src/core/ContextAurex.cpp
    src/profile/Profiling.cpp
    src/core/ExecutionTrace.cpp
    src/memory/LargePages.cpp)
target_compile_definitions(AliaQsaAttentionProbe PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
target_include_directories(AliaQsaAttentionProbe PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/simdjson
)
target_link_libraries(AliaQsaAttentionProbe PRIVATE
    Aurex::aurex simdjson AliaSyclOptions)
add_executable(AliaH2DBandwidthProbe
    tests/ops/H2DBandwidthProbe.cpp
    src/core/ContextAurex.cpp
    src/profile/Profiling.cpp
    src/core/ExecutionTrace.cpp
    src/memory/LargePages.cpp)
target_compile_definitions(AliaH2DBandwidthProbe PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
target_include_directories(AliaH2DBandwidthProbe PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/simdjson
    ${ALIA_LEVEL_ZERO_INCLUDE_DIR}
)
target_link_libraries(AliaH2DBandwidthProbe PRIVATE
    Aurex::aurex simdjson AliaSyclOptions ${ALIA_LEVEL_ZERO_LOADER_LIBRARY})
add_executable(AliaKernelSubmitProbe
    tests/ops/KernelSubmitProbe.cpp
    src/core/ContextAurex.cpp
    src/core/ExecutionTrace.cpp
    src/memory/LargePages.cpp
    src/profile/Profiling.cpp)
target_compile_definitions(AliaKernelSubmitProbe PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
target_include_directories(AliaKernelSubmitProbe PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/simdjson
)
target_link_libraries(AliaKernelSubmitProbe PRIVATE
    Aurex::aurex simdjson AliaSyclOptions)
add_executable(AliaConvOpsKernelTests
    tests/ops/ConvOpsKernelTests.cpp
    src/core/ContextAurex.cpp
    src/core/ExecutionTrace.cpp
    src/memory/LargePages.cpp)
target_compile_definitions(AliaConvOpsKernelTests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
target_include_directories(AliaConvOpsKernelTests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/simdjson
)
target_link_libraries(AliaConvOpsKernelTests PRIVATE
    Aurex::aurex simdjson AliaSyclOptions)
add_test(NAME AliaConvOpsKernelTests COMMAND AliaConvOpsKernelTests)
set_tests_properties(AliaConvOpsKernelTests PROPERTIES
    LABELS "gpu;ops" RESOURCE_LOCK alia_gpu TIMEOUT 120)

add_executable(AliaYolo26InferRefAdapter tests/inferref/Yolo26InferRefAdapter.cpp)
target_compile_definitions(AliaYolo26InferRefAdapter PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN ALIA_STATIC_LIB)
target_include_directories(AliaYolo26InferRefAdapter PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(AliaYolo26InferRefAdapter PRIVATE AliaCoreOps)

add_executable(AliaDiffusionGemmaNf4InferRefAdapter
    tests/inferref/DiffusionGemmaNf4InferRefAdapter.cpp
    src/core/ContextAurex.cpp
    src/core/ExecutionTrace.cpp
    src/memory/LargePages.cpp)
target_compile_definitions(AliaDiffusionGemmaNf4InferRefAdapter PRIVATE
    NOMINMAX WIN32_LEAN_AND_MEAN)
target_include_directories(AliaDiffusionGemmaNf4InferRefAdapter PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/simdjson
)
target_link_libraries(AliaDiffusionGemmaNf4InferRefAdapter PRIVATE
    Aurex::aurex simdjson AliaSyclOptions)

add_executable(AliaQwen4ExpInferRefAdapter
    tests/inferref/Qwen4ExpInferRefAdapter.cpp
    src/core/ContextAurex.cpp
    src/core/ExecutionTrace.cpp
    src/memory/LargePages.cpp)
target_compile_definitions(AliaQwen4ExpInferRefAdapter PRIVATE
    NOMINMAX WIN32_LEAN_AND_MEAN)
target_include_directories(AliaQwen4ExpInferRefAdapter PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/simdjson
)
target_link_libraries(AliaQwen4ExpInferRefAdapter PRIVATE
    Aurex::aurex simdjson AliaSyclOptions)

add_executable(AliaQwen4ExpModelSpecTests
    tests/models/Qwen4ExpModelSpecTests.cpp
)
target_compile_definitions(AliaQwen4ExpModelSpecTests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN ALIA_STATIC_LIB)
target_include_directories(AliaQwen4ExpModelSpecTests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(AliaQwen4ExpModelSpecTests PRIVATE AliaCore AliaSyclOptions)
add_test(NAME AliaQwen4ExpModelSpecTests COMMAND AliaQwen4ExpModelSpecTests)
set_tests_properties(AliaQwen4ExpModelSpecTests PROPERTIES LABELS "cpu;modelspec" TIMEOUT 60)

add_executable(AliaQwen4ExpKernelTests
    tests/ops/Qwen4ExpKernelTests.cpp
)
target_compile_definitions(AliaQwen4ExpKernelTests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN ALIA_STATIC_LIB)
target_include_directories(AliaQwen4ExpKernelTests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/simdjson
)
target_link_libraries(AliaQwen4ExpKernelTests PRIVATE AliaCoreOps)
add_test(NAME AliaQwen4ExpKernelTests COMMAND AliaQwen4ExpKernelTests)
set_tests_properties(AliaQwen4ExpKernelTests PROPERTIES
    LABELS "gpu;ops;qwen4exp" RESOURCE_LOCK alia_gpu TIMEOUT 300)
add_executable(AliaGdnChunkTests tests/ops/GdnChunkTests.cpp)
target_compile_definitions(AliaGdnChunkTests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN ALIA_STATIC_LIB)
target_include_directories(AliaGdnChunkTests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(AliaGdnChunkTests PRIVATE AliaCoreOps)
add_test(NAME AliaGdnChunkTests COMMAND AliaGdnChunkTests --all)
set_tests_properties(AliaGdnChunkTests PROPERTIES
    LABELS "gpu;ops;qwen4_exp" RESOURCE_LOCK alia_gpu TIMEOUT 90)

add_executable(AliaQwen4ExpMoeBench
    perf/qwen4exp/q4e_moe_bench.cpp
    src/core/ExecutionTrace.cpp
)
target_compile_definitions(AliaQwen4ExpMoeBench PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN ALIA_STATIC_LIB)
target_include_directories(AliaQwen4ExpMoeBench PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/simdjson
)
target_link_libraries(AliaQwen4ExpMoeBench PRIVATE AliaCoreOps)

add_executable(AliaQwen4ExpGdnBench
    perf/qwen4exp/q4e_gdn_bench.cpp
    perf/qwen4exp/GdnPrefillVariant.cpp
    src/core/ExecutionTrace.cpp
)
target_compile_definitions(AliaQwen4ExpGdnBench PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN ALIA_STATIC_LIB)
target_include_directories(AliaQwen4ExpGdnBench PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/simdjson
)
target_link_libraries(AliaQwen4ExpGdnBench PRIVATE AliaCoreOps)

add_executable(AliaQwen4ExpDecodeMoeBench
    perf/qwen4exp/q4e_decode_moe_bench.cpp
    perf/qwen4exp/MoeDecodeVariant.cpp
    src/core/ExecutionTrace.cpp
)
target_compile_definitions(AliaQwen4ExpDecodeMoeBench PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN ALIA_STATIC_LIB)
target_include_directories(AliaQwen4ExpDecodeMoeBench PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/simdjson
)
target_link_libraries(AliaQwen4ExpDecodeMoeBench PRIVATE AliaCoreOps)

add_executable(AliaQwen4ExpPrefillSupplyBench perf/qwen4exp/q4e_prefill_supply_bench.cpp)
target_compile_definitions(AliaQwen4ExpPrefillSupplyBench PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN ALIA_STATIC_LIB)
target_include_directories(AliaQwen4ExpPrefillSupplyBench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(AliaQwen4ExpPrefillSupplyBench PRIVATE AliaCoreOps)

add_executable(AliaQwen4ExpPrefillBlockBench perf/qwen4exp/q4e_prefill_block_bench.cpp)
target_compile_definitions(AliaQwen4ExpPrefillBlockBench PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN ALIA_STATIC_LIB)
target_include_directories(AliaQwen4ExpPrefillBlockBench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(AliaQwen4ExpPrefillBlockBench PRIVATE AliaCoreOps)

add_executable(AliaQwen4ExpDecodeMiscBench
    perf/qwen4exp/q4e_decode_misc_bench.cpp
    perf/qwen4exp/HcDecodeVariant.cpp
)
target_compile_definitions(AliaQwen4ExpDecodeMiscBench PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN ALIA_STATIC_LIB)
target_include_directories(AliaQwen4ExpDecodeMiscBench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(AliaQwen4ExpDecodeMiscBench PRIVATE AliaCoreOps)

add_executable(AliaQwen4ExpCpuMoePrefillBench perf/qwen4exp/q4e_cpu_moe_prefill_bench.cpp)
target_compile_definitions(AliaQwen4ExpCpuMoePrefillBench PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN ALIA_STATIC_LIB)
target_include_directories(AliaQwen4ExpCpuMoePrefillBench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(AliaQwen4ExpCpuMoePrefillBench PRIVATE AliaCoreOps TBB::tbb)

add_executable(AliaQwen4ExpHostReadBench perf/qwen4exp/q4e_hostread_bench.cpp)
target_compile_definitions(AliaQwen4ExpHostReadBench PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN ALIA_STATIC_LIB)
target_include_directories(AliaQwen4ExpHostReadBench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(AliaQwen4ExpHostReadBench PRIVATE AliaCoreOps)

add_executable(AliaQwen4ExpArenaDmaBench perf/qwen4exp/q4e_arena_dma_bench.cpp)
target_compile_definitions(AliaQwen4ExpArenaDmaBench PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN ALIA_STATIC_LIB)
target_include_directories(AliaQwen4ExpArenaDmaBench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(AliaQwen4ExpArenaDmaBench PRIVATE AliaCoreOps)

add_executable(AliaQwen4ExpModuleTests
    tests/models/Qwen4ExpModuleTests.cpp
    src/core/ExecutionTrace.cpp
)
target_compile_definitions(AliaQwen4ExpModuleTests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN ALIA_STATIC_LIB)
target_include_directories(AliaQwen4ExpModuleTests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/simdjson
)
target_link_libraries(AliaQwen4ExpModuleTests PRIVATE AliaModelQwen4Exp)
add_test(NAME AliaQwen4ExpModuleTests COMMAND AliaQwen4ExpModuleTests)
set_tests_properties(AliaQwen4ExpModuleTests PROPERTIES
    LABELS "gpu;models;qwen4_exp" RESOURCE_LOCK alia_gpu TIMEOUT 300)

add_executable(AliaQwen4ExpGenerationTests tests/models/Qwen4ExpGenerationTests.cpp)
target_compile_definitions(AliaQwen4ExpGenerationTests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN ALIA_STATIC_LIB)
target_include_directories(AliaQwen4ExpGenerationTests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/simdjson
)
target_link_libraries(AliaQwen4ExpGenerationTests PRIVATE AliaLib)
if(NOT MSVC)
    target_compile_options(AliaQwen4ExpGenerationTests PRIVATE -mavx2 -mfma)
endif()
add_test(NAME AliaQwen4ExpGenerationTests COMMAND AliaQwen4ExpGenerationTests)
set_tests_properties(AliaQwen4ExpGenerationTests PROPERTIES
    LABELS "gpu;models;qwen4_exp;h6" RESOURCE_LOCK alia_gpu TIMEOUT 120)

add_executable(AliaQwen4ExpToleranceTests tests/models/Qwen4ExpToleranceTests.cpp)
target_compile_definitions(AliaQwen4ExpToleranceTests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN ALIA_STATIC_LIB)
target_include_directories(AliaQwen4ExpToleranceTests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/simdjson
)
target_link_libraries(AliaQwen4ExpToleranceTests PRIVATE AliaLib)
if(NOT MSVC)
    target_compile_options(AliaQwen4ExpToleranceTests PRIVATE -mavx2 -mfma)
endif()
add_test(NAME AliaQwen4ExpToleranceTests COMMAND AliaQwen4ExpToleranceTests)
set_tests_properties(AliaQwen4ExpToleranceTests PROPERTIES
    LABELS "gpu;models;qwen4_exp;tolerance" RESOURCE_LOCK alia_gpu TIMEOUT 180)

add_executable(AliaQwen4ExpCpuExpertTests
    tests/ops/Qwen4ExpCpuExpertTests.cpp
)
target_compile_definitions(AliaQwen4ExpCpuExpertTests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN ALIA_STATIC_LIB)
target_include_directories(AliaQwen4ExpCpuExpertTests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/simdjson
)
target_link_libraries(AliaQwen4ExpCpuExpertTests PRIVATE AliaCoreOps)
if(MSVC)
    target_compile_options(AliaQwen4ExpCpuExpertTests PRIVATE /arch:AVX2)
    set_source_files_properties(src/ops/Qwen4ExpCpuExpertOps.cpp PROPERTIES COMPILE_FLAGS "/arch:AVX2")
else()
    target_compile_options(AliaQwen4ExpCpuExpertTests PRIVATE -mavx2 -mfma)
    set_source_files_properties(src/ops/Qwen4ExpCpuExpertOps.cpp PROPERTIES COMPILE_FLAGS "-mavx2 -mfma")
endif()
add_test(NAME AliaQwen4ExpCpuExpertTests COMMAND AliaQwen4ExpCpuExpertTests)
set_tests_properties(AliaQwen4ExpCpuExpertTests PROPERTIES
    LABELS "gpu;ops;qwen4exp;h2a" RESOURCE_LOCK alia_gpu TIMEOUT 120)

add_executable(AliaQwen4ExpGpuQ8Tests tests/ops/Qwen4ExpGpuQ8Tests.cpp)
target_compile_definitions(AliaQwen4ExpGpuQ8Tests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN ALIA_STATIC_LIB)
target_include_directories(AliaQwen4ExpGpuQ8Tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/simdjson
)
target_link_libraries(AliaQwen4ExpGpuQ8Tests PRIVATE AliaCoreOps)
add_test(NAME AliaQwen4ExpGpuQ8Tests COMMAND AliaQwen4ExpGpuQ8Tests)
set_tests_properties(AliaQwen4ExpGpuQ8Tests PROPERTIES
    LABELS "gpu;ops;qwen4exp;q8" RESOURCE_LOCK alia_gpu SKIP_RETURN_CODE 77 TIMEOUT 120)
add_test(NAME AliaQwen4ExpGpuQ8FastTests COMMAND AliaQwen4ExpGpuQ8Tests)
set_tests_properties(AliaQwen4ExpGpuQ8FastTests PROPERTIES
    ENVIRONMENT "ALIA_Q4E_GPU_Q8_FAST_RTE=1"
    LABELS "gpu;ops;qwen4exp;q8" RESOURCE_LOCK alia_gpu SKIP_RETURN_CODE 77 TIMEOUT 120)

add_executable(AliaMoeExpertXmxTests tests/ops/MoeExpertXmxTests.cpp)
target_compile_definitions(AliaMoeExpertXmxTests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN ALIA_STATIC_LIB)
target_include_directories(AliaMoeExpertXmxTests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/simdjson
)
target_link_libraries(AliaMoeExpertXmxTests PRIVATE AliaCoreOps)
add_test(NAME AliaMoeExpertXmxTests COMMAND AliaMoeExpertXmxTests)
set_tests_properties(AliaMoeExpertXmxTests PROPERTIES
    LABELS "gpu;ops;qwen4exp;prefill_xmx" RESOURCE_LOCK alia_gpu TIMEOUT 300)

add_executable(AliaQwen4ExpExpertReaderTests
    tests/models/Qwen4ExpExpertReaderTests.cpp
)
target_compile_definitions(AliaQwen4ExpExpertReaderTests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN ALIA_STATIC_LIB)
target_include_directories(AliaQwen4ExpExpertReaderTests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/simdjson
)
target_link_libraries(AliaQwen4ExpExpertReaderTests PRIVATE AliaModelQwen4ExpArena)
add_test(NAME AliaQwen4ExpExpertReaderTests COMMAND AliaQwen4ExpExpertReaderTests)
set_tests_properties(AliaQwen4ExpExpertReaderTests PROPERTIES LABELS "cpu;models;qwen4_exp;h4" TIMEOUT 120)

add_executable(AliaQwen4ExpHostArenaTests
    tests/models/Qwen4ExpHostArenaTests.cpp
)
target_compile_definitions(AliaQwen4ExpHostArenaTests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN ALIA_STATIC_LIB)
target_include_directories(AliaQwen4ExpHostArenaTests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/simdjson
)
target_link_libraries(AliaQwen4ExpHostArenaTests PRIVATE AliaModelQwen4ExpArena)
add_test(NAME AliaQwen4ExpHostArenaTests COMMAND AliaQwen4ExpHostArenaTests)
set_tests_properties(AliaQwen4ExpHostArenaTests PROPERTIES
    LABELS "gpu;models;qwen4_exp;arena" RESOURCE_LOCK alia_gpu TIMEOUT 120)

add_executable(AliaQwen4ExpAdaptiveCacheTests
    tests/models/Qwen4ExpAdaptiveCacheTests.cpp
)
target_compile_definitions(AliaQwen4ExpAdaptiveCacheTests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN ALIA_STATIC_LIB)
target_include_directories(AliaQwen4ExpAdaptiveCacheTests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/simdjson
)
target_link_libraries(AliaQwen4ExpAdaptiveCacheTests PRIVATE AliaModelQwen4ExpArena)
add_test(NAME AliaQwen4ExpAdaptiveCacheTests COMMAND AliaQwen4ExpAdaptiveCacheTests)
set_tests_properties(AliaQwen4ExpAdaptiveCacheTests PROPERTIES
    LABELS "gpu;models;qwen4_exp;cache" RESOURCE_LOCK alia_gpu TIMEOUT 300)
add_test(NAME AliaQwen4ExpAdaptiveCacheStressTests COMMAND AliaQwen4ExpAdaptiveCacheTests --stress)
set_tests_properties(AliaQwen4ExpAdaptiveCacheStressTests PROPERTIES
    LABELS "gpu;models;qwen4exp;cache;stress" RESOURCE_LOCK alia_gpu TIMEOUT 300)

add_executable(AliaQwen4ExpArenaVerifyTests
    tests/models/Qwen4ExpArenaVerifyTests.cpp
)
target_compile_definitions(AliaQwen4ExpArenaVerifyTests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN ALIA_STATIC_LIB)
target_include_directories(AliaQwen4ExpArenaVerifyTests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/simdjson
)
target_link_libraries(AliaQwen4ExpArenaVerifyTests PRIVATE AliaModelQwen4ExpArena)
if(NOT MSVC)
    target_compile_options(AliaQwen4ExpArenaVerifyTests PRIVATE -mavx2 -mfma)
endif()

foreach(alia_sycl_test_target IN ITEMS
    AliaBnb4BitLinearKernelTests
    AliaQsaAttentionProbe
    AliaH2DBandwidthProbe
    AliaKernelSubmitProbe
    AliaConvOpsKernelTests
    AliaYolo26InferRefAdapter
    AliaDiffusionGemmaNf4InferRefAdapter
    AliaQwen4ExpInferRefAdapter
    AliaQwen4ExpKernelTests
    AliaGdnChunkTests
    AliaQwen4ExpMoeBench
    AliaQwen4ExpGdnBench
    AliaQwen4ExpDecodeMoeBench
    AliaQwen4ExpPrefillSupplyBench
    AliaQwen4ExpPrefillBlockBench
    AliaQwen4ExpDecodeMiscBench
    AliaQwen4ExpCpuMoePrefillBench
    AliaQwen4ExpHostReadBench
    AliaQwen4ExpArenaDmaBench
    AliaQwen4ExpModuleTests
    AliaQwen4ExpGenerationTests
    AliaQwen4ExpToleranceTests
    AliaQwen4ExpGpuQ8Tests
    AliaMoeExpertXmxTests
    AliaQwen4ExpHostArenaTests
    AliaQwen4ExpAdaptiveCacheTests
    AliaQwen4ExpArenaVerifyTests
)
    if(TARGET AliaLevelZero)
        target_link_libraries(${alia_sycl_test_target} PRIVATE AliaLevelZero)
    endif()
    get_target_property(alia_target_srcs ${alia_sycl_test_target} SOURCES)
    list(GET alia_target_srcs 0 alia_main_test_src)
    alia_enable_sycl_pch(${alia_sycl_test_target} SOURCES ${alia_main_test_src})
endforeach()
add_test(NAME AliaQwen4ExpArenaVerifyTests COMMAND AliaQwen4ExpArenaVerifyTests)
set_tests_properties(AliaQwen4ExpArenaVerifyTests PROPERTIES
    LABELS "gpu;models;qwen4_exp;verify" RESOURCE_LOCK alia_gpu TIMEOUT 300)

add_executable(AliaDiffusionGemmaModelSpecTests
    tests/models/DiffusionGemmaModelSpecTests.cpp
)
target_compile_definitions(AliaDiffusionGemmaModelSpecTests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN ALIA_STATIC_LIB)
target_include_directories(AliaDiffusionGemmaModelSpecTests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(AliaDiffusionGemmaModelSpecTests PRIVATE AliaCoreOps)
add_test(NAME AliaDiffusionGemmaModelSpecTests COMMAND AliaDiffusionGemmaModelSpecTests)
set_tests_properties(AliaDiffusionGemmaModelSpecTests PROPERTIES
    LABELS "gpu;models;ops" RESOURCE_LOCK alia_gpu TIMEOUT 120)

add_executable(AliaDiffusionGemmaFusionTests
    tests/ops/DiffusionGemmaFusionTests.cpp
)
target_compile_definitions(AliaDiffusionGemmaFusionTests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN ALIA_STATIC_LIB)
target_include_directories(AliaDiffusionGemmaFusionTests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(AliaDiffusionGemmaFusionTests PRIVATE AliaCoreOps)
add_test(NAME AliaDiffusionGemmaFusionTests COMMAND AliaDiffusionGemmaFusionTests)
set_tests_properties(AliaDiffusionGemmaFusionTests PROPERTIES
    LABELS "gpu;ops" RESOURCE_LOCK alia_gpu TIMEOUT 120)

add_executable(AliaDiffusionGemmaVisionTests
    tests/vision/DiffusionGemmaVisionTests.cpp
)
target_compile_definitions(AliaDiffusionGemmaVisionTests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN ALIA_STATIC_LIB)
target_include_directories(AliaDiffusionGemmaVisionTests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(AliaDiffusionGemmaVisionTests PRIVATE AliaModelDiffusion)
add_test(NAME AliaDiffusionGemmaVisionTests COMMAND AliaDiffusionGemmaVisionTests)
set_tests_properties(AliaDiffusionGemmaVisionTests PROPERTIES
    LABELS "gpu;vision" RESOURCE_LOCK alia_gpu TIMEOUT 180)

add_executable(AliaYolo26ModelSpecTests
    tests/vision/Yolo26ModelSpecTests.cpp
    src/utils/ModelSpec.cpp
)
target_compile_definitions(AliaYolo26ModelSpecTests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
target_include_directories(AliaYolo26ModelSpecTests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(AliaYolo26ModelSpecTests PRIVATE simdjson)
add_test(NAME AliaYolo26ModelSpecTests COMMAND AliaYolo26ModelSpecTests)
set_tests_properties(AliaYolo26ModelSpecTests PROPERTIES LABELS "cpu;modelspec;vision" TIMEOUT 30)

add_executable(AliaProjectionTests tests/ops/ProjectionTests.cpp)
target_compile_definitions(AliaProjectionTests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN ALIA_STATIC_LIB)
target_include_directories(AliaProjectionTests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(AliaProjectionTests PRIVATE AliaCoreOps)
add_test(NAME AliaProjectionTests COMMAND AliaProjectionTests)
set_tests_properties(AliaProjectionTests PROPERTIES
    LABELS "gpu;ops" RESOURCE_LOCK alia_gpu TIMEOUT 120)

add_executable(AliaEnvUtilsTests tests/utils/EnvUtilsTests.cpp)
target_compile_definitions(AliaEnvUtilsTests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN ALIA_STATIC_LIB)
target_include_directories(AliaEnvUtilsTests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(AliaEnvUtilsTests PRIVATE AliaCoreOps)
add_test(NAME AliaEnvUtilsTests COMMAND AliaEnvUtilsTests)
set_tests_properties(AliaEnvUtilsTests PROPERTIES
    LABELS "gpu;utils" RESOURCE_LOCK alia_gpu TIMEOUT 60)

add_executable(AliaExecutionPolicyTests tests/utils/ExecutionPolicyTests.cpp)
target_compile_definitions(AliaExecutionPolicyTests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
if(NOT MSVC)
    target_compile_options(AliaExecutionPolicyTests PRIVATE -fno-sycl -Wno-unused-command-line-argument)
    target_link_options(AliaExecutionPolicyTests PRIVATE -fno-sycl)
endif()
target_include_directories(AliaExecutionPolicyTests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
add_test(NAME AliaExecutionPolicyTests COMMAND AliaExecutionPolicyTests)
set_tests_properties(AliaExecutionPolicyTests PROPERTIES LABELS "cpu;utils" TIMEOUT 60)

add_executable(AliaSafeTensorsTests tests/utils/SafeTensorsTests.cpp)
target_compile_definitions(AliaSafeTensorsTests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN ALIA_STATIC_LIB)
target_include_directories(AliaSafeTensorsTests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(AliaSafeTensorsTests PRIVATE AliaCoreOps)
add_test(NAME AliaSafeTensorsTests COMMAND AliaSafeTensorsTests)
set_tests_properties(AliaSafeTensorsTests PROPERTIES
    LABELS "gpu;utils" RESOURCE_LOCK alia_gpu TIMEOUT 60)

add_executable(AliaTokenizerRegressionTests tests/utils/TokenizerRegressionTests.cpp)
target_compile_definitions(AliaTokenizerRegressionTests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN ALIA_STATIC_LIB)
target_compile_options(AliaTokenizerRegressionTests PRIVATE -fno-sycl -Wno-unused-command-line-argument)
target_link_options(AliaTokenizerRegressionTests PRIVATE -fno-sycl)
target_include_directories(AliaTokenizerRegressionTests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(AliaTokenizerRegressionTests PRIVATE AliaCore)
add_test(NAME AliaTokenizerRegressionTests COMMAND AliaTokenizerRegressionTests)
set_tests_properties(AliaTokenizerRegressionTests PROPERTIES LABELS "cpu;tokenizer" TIMEOUT 30)

add_executable(AliaMimiEncoderTests tests/audio/MimiEncoderTests.cpp)
target_compile_definitions(AliaMimiEncoderTests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN ALIA_STATIC_LIB)
target_include_directories(AliaMimiEncoderTests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(AliaMimiEncoderTests PRIVATE AliaModelAudio simdjson)
add_test(NAME AliaMimiEncoderTests COMMAND AliaMimiEncoderTests WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
set_tests_properties(AliaMimiEncoderTests PROPERTIES
    LABELS "gpu;audio" RESOURCE_LOCK alia_gpu TIMEOUT 180)

add_executable(AliaTTSVoiceCloneAlignmentTests tests/audio/TTSVoiceCloneAlignmentTests.cpp)
target_compile_definitions(AliaTTSVoiceCloneAlignmentTests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN ALIA_STATIC_LIB)
target_include_directories(AliaTTSVoiceCloneAlignmentTests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(AliaTTSVoiceCloneAlignmentTests PRIVATE AliaLib simdjson)
add_test(NAME AliaTTSVoiceCloneAlignmentTests COMMAND AliaTTSVoiceCloneAlignmentTests WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
set_tests_properties(AliaTTSVoiceCloneAlignmentTests PROPERTIES
    LABELS "gpu;audio" RESOURCE_LOCK alia_gpu TIMEOUT 300)

add_executable(AliaLoraLoaderTests tests/lora/LoraLoaderTests.cpp)
target_compile_definitions(AliaLoraLoaderTests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN ALIA_STATIC_LIB)
target_include_directories(AliaLoraLoaderTests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(AliaLoraLoaderTests PRIVATE AliaCoreOps)
add_test(NAME AliaLoraLoaderTests COMMAND AliaLoraLoaderTests)
set_tests_properties(AliaLoraLoaderTests PROPERTIES
    LABELS "gpu;lora" RESOURCE_LOCK alia_gpu TIMEOUT 60)

add_executable(AliaQwen35VisionWeightsTests tests/vision/Qwen35VisionWeightsTests.cpp)
target_compile_definitions(AliaQwen35VisionWeightsTests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
target_include_directories(AliaQwen35VisionWeightsTests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
add_test(NAME AliaQwen35VisionWeightsTests COMMAND AliaQwen35VisionWeightsTests)
set_tests_properties(AliaQwen35VisionWeightsTests PROPERTIES LABELS "cpu;vision" TIMEOUT 30)

add_executable(AliaIpcProtocolTests
    tests/runtime/IpcProtocolTests.cpp
    src/ipc/IpcProtocol.cpp
)
if(WIN32)
    target_sources(AliaIpcProtocolTests PRIVATE src/ipc/Win32Pipe.cpp)
endif()
target_compile_definitions(AliaIpcProtocolTests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
target_include_directories(AliaIpcProtocolTests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(AliaIpcProtocolTests PRIVATE simdjson)
add_test(NAME AliaIpcProtocolTests COMMAND AliaIpcProtocolTests)
set_tests_properties(AliaIpcProtocolTests PROPERTIES LABELS "cpu;ipc" TIMEOUT 30)

# IPC v2 is an internal ordinary-C++ API, independent of the legacy ABI and
# its whole-request WorkerProcess. None of these libraries loads a SYCL runtime.
add_library(AliaInferenceProtocol STATIC
    src/ipc/IpcProtocol.cpp
    src/ipc/InferenceProtocol.cpp)
target_compile_definitions(AliaInferenceProtocol PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
target_compile_options(AliaInferenceProtocol PRIVATE -fno-sycl -Wno-unused-command-line-argument)
target_include_directories(AliaInferenceProtocol PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(AliaInferenceProtocol PUBLIC simdjson)
if(WIN32)
    target_link_directories(AliaInferenceProtocol PUBLIC "${ALIA_COMPILER_ROOT}/lib")
endif()
if(MSVC)
    target_compile_options(AliaInferenceProtocol PRIVATE /fp:precise)
else()
    target_compile_options(AliaInferenceProtocol PRIVATE -fno-fast-math)
endif()

add_library(AliaInferenceWorkerCore STATIC src/worker/InferenceWorker.cpp)
target_compile_definitions(AliaInferenceWorkerCore PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
target_compile_options(AliaInferenceWorkerCore PRIVATE -fno-sycl -Wno-unused-command-line-argument)
target_include_directories(AliaInferenceWorkerCore PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(AliaInferenceWorkerCore PUBLIC AliaInferenceProtocol Threads::Threads)

add_executable(AliaInferenceProtocolTests tests/runtime/InferenceProtocolTests.cpp)
target_compile_definitions(AliaInferenceProtocolTests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
target_compile_options(AliaInferenceProtocolTests PRIVATE -fno-sycl -Wno-unused-command-line-argument)
target_link_options(AliaInferenceProtocolTests PRIVATE -fno-sycl)
target_link_libraries(AliaInferenceProtocolTests PRIVATE AliaInferenceProtocol)
if(MSVC)
    target_compile_options(AliaInferenceProtocolTests PRIVATE /fp:precise)
else()
    target_compile_options(AliaInferenceProtocolTests PRIVATE -fno-fast-math)
endif()
add_test(NAME AliaInferenceProtocolTests COMMAND AliaInferenceProtocolTests)
set_tests_properties(AliaInferenceProtocolTests PROPERTIES LABELS "cpu;ipc" TIMEOUT 30)

add_executable(AliaInferenceWorkerTests
    tests/runtime/InferenceWorkerTests.cpp
    src/inference/Session.cpp
    src/inference/Request.cpp
    src/inference/Scheduler.cpp
    src/profile/Profiling.cpp)
target_compile_definitions(AliaInferenceWorkerTests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
target_compile_options(AliaInferenceWorkerTests PRIVATE -fno-sycl -Wno-unused-command-line-argument)
target_link_options(AliaInferenceWorkerTests PRIVATE -fno-sycl)
target_link_libraries(AliaInferenceWorkerTests PRIVATE AliaInferenceWorkerCore)
add_test(NAME AliaInferenceWorkerTests COMMAND AliaInferenceWorkerTests)
set_tests_properties(AliaInferenceWorkerTests PROPERTIES LABELS "cpu;inference;ipc" TIMEOUT 90)

add_executable(AliaRuntimeFaultTests tests/inference/RuntimeFaultTests.cpp)
target_compile_definitions(AliaRuntimeFaultTests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
target_compile_options(AliaRuntimeFaultTests PRIVATE -fno-sycl -Wno-unused-command-line-argument)
target_link_options(AliaRuntimeFaultTests PRIVATE -fno-sycl)
target_include_directories(AliaRuntimeFaultTests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(AliaRuntimeFaultTests PRIVATE Threads::Threads)
if(WIN32)
    target_link_directories(AliaRuntimeFaultTests PRIVATE "${ALIA_COMPILER_ROOT}/lib")
endif()
add_test(NAME AliaRuntimeFaultTests COMMAND AliaRuntimeFaultTests)
set_tests_properties(AliaRuntimeFaultTests PROPERTIES LABELS "cpu;inference" TIMEOUT 30)

add_executable(AliaExecutionTraceTests
    tests/inference/ExecutionTraceTests.cpp
    src/core/ExecutionTrace.cpp)
target_compile_definitions(AliaExecutionTraceTests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
target_compile_options(AliaExecutionTraceTests PRIVATE -fno-sycl -Wno-unused-command-line-argument)
target_link_options(AliaExecutionTraceTests PRIVATE -fno-sycl)
target_include_directories(AliaExecutionTraceTests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(AliaExecutionTraceTests PRIVATE Threads::Threads)
if(WIN32)
    target_link_directories(AliaExecutionTraceTests PRIVATE "${ALIA_COMPILER_ROOT}/lib")
    set_target_properties(AliaExecutionTraceTests PROPERTIES
        MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
    target_link_libraries(AliaExecutionTraceTests PRIVATE simdjson_proxy)
else()
    target_link_libraries(AliaExecutionTraceTests PRIVATE simdjson)
endif()
add_test(NAME AliaExecutionTraceTests COMMAND AliaExecutionTraceTests)
set_tests_properties(AliaExecutionTraceTests PROPERTIES LABELS "cpu;inference;diagnostics" TIMEOUT 30)

if(WIN32)
    get_filename_component(ALIA_WORKER_COMPILER_BIN_DIR "${CMAKE_CXX_COMPILER}" DIRECTORY)
    get_filename_component(ALIA_WORKER_COMPILER_ROOT
        "${ALIA_WORKER_COMPILER_BIN_DIR}/.." ABSOLUTE)

    add_executable(AliaWorker
        src/worker/WorkerMain.cpp
        src/worker/CApiWorkerEngine.cpp
        src/worker/WorkerDispatcher.cpp
        src/worker/InferenceWorkerMain.cpp
        src/worker/SharedInferenceEngine.cpp
        src/ipc/Win32Pipe.cpp
    )
    target_compile_definitions(AliaWorker PRIVATE
        NOMINMAX
        WIN32_LEAN_AND_MEAN
        ALIA_STATIC_LIB
    )
    target_include_directories(AliaWorker PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    target_link_directories(AliaWorker PRIVATE
        "${ALIA_WORKER_COMPILER_ROOT}/lib")
    target_link_libraries(AliaWorker PRIVATE AliaLib simdjson AliaBuildIdentity AliaInferenceWorkerCore bcrypt)

    add_library(AliaInferenceClient STATIC
        src/runtime/InferenceClient.cpp
        src/runtime/InferencePipeTransport.cpp
        src/runtime/RuntimeDirectory.cpp
        src/runtime/ChildEnvironment.cpp
        src/ipc/Win32Pipe.cpp)
    target_compile_definitions(AliaInferenceClient PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
    target_compile_options(AliaInferenceClient PRIVATE -fno-sycl -Wno-unused-command-line-argument)
    target_link_libraries(AliaInferenceClient PUBLIC AliaInferenceProtocol Threads::Threads)
    if(MSVC)
        target_compile_options(AliaInferenceClient PRIVATE /fp:precise)
    else()
        target_compile_options(AliaInferenceClient PRIVATE -fno-fast-math)
    endif()

    # Public asynchronous token ABI uses the same CRT as InferenceClient.
    # The old MT proxy remains a separate DLL with its unchanged ABI.
    add_library(AliaInference SHARED src/runtime/AliaInferenceApi.cpp)
    target_compile_definitions(AliaInference PRIVATE
        NOMINMAX WIN32_LEAN_AND_MEAN ALIA_INFERENCE_BUILDING_DLL)
    target_include_directories(AliaInference PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_options(AliaInference PRIVATE -fno-sycl -Wno-unused-command-line-argument)
    target_link_options(AliaInference PRIVATE -fno-sycl)
    target_link_libraries(AliaInference PRIVATE AliaInferenceClient AliaBuildIdentity)
    if(MSVC)
        target_compile_options(AliaInference PRIVATE /fp:precise)
    else()
        target_compile_options(AliaInference PRIVATE -fno-fast-math)
    endif()

    add_executable(AliaInferenceClientTests tests/runtime/InferenceClientTests.cpp)
    target_compile_definitions(AliaInferenceClientTests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
    target_compile_options(AliaInferenceClientTests PRIVATE -fno-sycl -Wno-unused-command-line-argument)
    target_link_options(AliaInferenceClientTests PRIVATE -fno-sycl)
    target_link_libraries(AliaInferenceClientTests PRIVATE AliaInferenceClient)
    if(MSVC)
        target_compile_options(AliaInferenceClientTests PRIVATE /fp:precise)
    else()
        target_compile_options(AliaInferenceClientTests PRIVATE -fno-fast-math)
    endif()
    add_test(NAME AliaInferenceClientTests COMMAND AliaInferenceClientTests)
    set_tests_properties(AliaInferenceClientTests PROPERTIES LABELS "cpu;inference;ipc" TIMEOUT 90)

    add_executable(AliaQwen3IpcSessionTests tests/inference/Qwen3IpcSessionTests.cpp)
    target_compile_definitions(AliaQwen3IpcSessionTests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN ALIA_STATIC_LIB
        ALIA_IPC_WORKER_PATH="$<TARGET_FILE:AliaWorker>")
    target_link_libraries(AliaQwen3IpcSessionTests PRIVATE AliaLib AliaInferenceClient AliaBuildIdentity)
    if(MSVC)
        target_compile_options(AliaQwen3IpcSessionTests PRIVATE /fp:precise)
    else()
        target_compile_options(AliaQwen3IpcSessionTests PRIVATE -fno-fast-math)
    endif()
    add_dependencies(AliaQwen3IpcSessionTests AliaWorker)
    add_test(NAME AliaQwen3IpcSessionTests COMMAND AliaQwen3IpcSessionTests)
    add_test(NAME AliaQwen35IpcSessionTests COMMAND AliaQwen3IpcSessionTests --backend qwen35_nf4)
    add_test(NAME AliaQwen35Bf16IpcSessionTests COMMAND AliaQwen3IpcSessionTests --backend qwen35_bf16)
    set_tests_properties(AliaQwen3IpcSessionTests AliaQwen35IpcSessionTests AliaQwen35Bf16IpcSessionTests PROPERTIES
        LABELS "gpu;inference;ipc" RESOURCE_LOCK alia_gpu SKIP_RETURN_CODE 77 TIMEOUT 600)

    foreach(fixture IN ITEMS IpcBenchmark)
        add_executable(Alia${fixture} tests/inference/${fixture}.cpp)
        target_compile_definitions(Alia${fixture} PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN ALIA_STATIC_LIB
            ALIA_IPC_WORKER_PATH="$<TARGET_FILE:AliaWorker>")
        target_compile_options(Alia${fixture} PRIVATE -fno-sycl -Wno-unused-command-line-argument)
        target_link_options(Alia${fixture} PRIVATE -fno-sycl)
        target_link_libraries(Alia${fixture} PRIVATE AliaCore AliaInferenceClient AliaBuildIdentity)
        if(MSVC)
            target_compile_options(Alia${fixture} PRIVATE /fp:precise)
        else()
            target_compile_options(Alia${fixture} PRIVATE -fno-fast-math)
        endif()
        add_dependencies(Alia${fixture} AliaWorker)
    endforeach()
    add_executable(AliaFakeInferenceWorker
        tests/runtime/FakeInferenceWorkerMain.cpp
        src/worker/InferenceWorkerMain.cpp
        src/core/ExecutionTrace.cpp
        src/ipc/Win32Pipe.cpp
        src/inference/Session.cpp
        src/inference/Request.cpp
        src/inference/Scheduler.cpp
        src/profile/Profiling.cpp)
    target_compile_definitions(AliaFakeInferenceWorker PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
    target_compile_options(AliaFakeInferenceWorker PRIVATE -fno-sycl -Wno-unused-command-line-argument)
    target_link_options(AliaFakeInferenceWorker PRIVATE -fno-sycl)
    target_link_libraries(AliaFakeInferenceWorker PRIVATE AliaInferenceWorkerCore AliaBuildIdentity bcrypt winmm)

    add_executable(AliaInferenceCHeaderTests
        tests/runtime/InferenceCHeaderTests.c tests/runtime/InferenceCHeaderMain.cpp)
    target_compile_definitions(AliaInferenceCHeaderTests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
    target_compile_options(AliaInferenceCHeaderTests PRIVATE -fno-sycl -Wno-unused-command-line-argument)
    target_link_options(AliaInferenceCHeaderTests PRIVATE -fno-sycl)
    target_link_libraries(AliaInferenceCHeaderTests PRIVATE AliaInference)
    add_test(NAME AliaInferenceCHeaderTests COMMAND AliaInferenceCHeaderTests)
    set_tests_properties(AliaInferenceCHeaderTests PROPERTIES LABELS "cpu;inference;abi" TIMEOUT 15)
    add_executable(AliaInferenceCApiGpuTests tests/inference/InferenceCApiTests.cpp)
    target_compile_definitions(AliaInferenceCApiGpuTests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
    target_compile_options(AliaInferenceCApiGpuTests PRIVATE -fno-sycl -Wno-unused-command-line-argument)
    target_link_options(AliaInferenceCApiGpuTests PRIVATE -fno-sycl)
    target_link_libraries(AliaInferenceCApiGpuTests PRIVATE AliaInference AliaInferenceClient AliaBuildIdentity)
    if(MSVC)
        target_compile_options(AliaInferenceCApiGpuTests PRIVATE /fp:precise)
    else()
        target_compile_options(AliaInferenceCApiGpuTests PRIVATE -fno-fast-math)
    endif()
    add_dependencies(AliaInferenceCApiGpuTests AliaWorker)
    add_test(NAME AliaInferenceCApiGpuTests COMMAND AliaInferenceCApiGpuTests)
    set_tests_properties(AliaInferenceCApiGpuTests PROPERTIES
        LABELS "gpu;inference;abi;ipc" RESOURCE_LOCK alia_gpu SKIP_RETURN_CODE 77 TIMEOUT 600)
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
        add_test(NAME AliaInferenceCApiTests COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime/inference_c_api_tests.py
            --dll $<TARGET_FILE:AliaInference> --worker $<TARGET_FILE:AliaFakeInferenceWorker>)
        set_tests_properties(AliaInferenceCApiTests PROPERTIES LABELS "cpu;inference;abi;ipc" TIMEOUT 90)
        add_test(NAME AliaLegacyTextApiTests COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime/legacy_text_api_tests.py
            --dll $<TARGET_FILE:AliaShared> --worker $<TARGET_FILE:AliaFakeInferenceWorker>)
        set_tests_properties(AliaLegacyTextApiTests PROPERTIES LABELS "cpu;inference;abi;ipc" TIMEOUT 120)
    endif()

    add_executable(AliaLegacyTextSessionTests
        tests/runtime/LegacyTextSessionTests.cpp
        src/proxy/LegacyTextSession.cpp
        src/proxy/LegacyInferenceBridge.cpp
        src/proxy/ProxyLogging.cpp
        src/utils/Tokenizer.cpp
        src/utils/ModelSpec.cpp
        src/profile/Profiling.cpp
        ${CHAT_SOURCES} ${JINJA_SOURCES})
    target_compile_definitions(AliaLegacyTextSessionTests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN ALIA_STATIC_LIB)
    target_compile_options(AliaLegacyTextSessionTests PRIVATE -fno-sycl -Wno-unused-command-line-argument /fp:precise)
    target_link_options(AliaLegacyTextSessionTests PRIVATE -fno-sycl)
    set_target_properties(AliaLegacyTextSessionTests PROPERTIES
        MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
    target_include_directories(AliaLegacyTextSessionTests PRIVATE ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/src)
    target_link_directories(AliaLegacyTextSessionTests PRIVATE "${ALIA_COMPILER_ROOT}/lib")
    target_link_libraries(AliaLegacyTextSessionTests PRIVATE simdjson_proxy AliaBuildIdentity Threads::Threads)
    add_test(NAME AliaLegacyTextSessionTests COMMAND AliaLegacyTextSessionTests)
    set_tests_properties(AliaLegacyTextSessionTests PROPERTIES LABELS "cpu;inference;abi" TIMEOUT 30)

    add_executable(AliaInferencePipeTests tests/runtime/InferencePipeTests.cpp)
    target_compile_definitions(AliaInferencePipeTests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN
        ALIA_FAKE_INFERENCE_WORKER_PATH="$<TARGET_FILE:AliaFakeInferenceWorker>")
    target_compile_options(AliaInferencePipeTests PRIVATE -fno-sycl -Wno-unused-command-line-argument)
    target_link_options(AliaInferencePipeTests PRIVATE -fno-sycl)
    target_link_libraries(AliaInferencePipeTests PRIVATE AliaInferenceClient AliaBuildIdentity)
    add_dependencies(AliaInferencePipeTests AliaFakeInferenceWorker)
    add_test(NAME AliaInferencePipeTests COMMAND AliaInferencePipeTests)
    set_tests_properties(AliaInferencePipeTests PROPERTIES LABELS "cpu;inference;ipc" TIMEOUT 90)
    if(CMAKE_GENERATOR MATCHES "Ninja" AND Git_FOUND)
        add_test(
            NAME AliaBuildIdentityCMakeTests
            COMMAND ${CMAKE_COMMAND}
                "-DSOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}"
                "-DBINARY_DIR=${CMAKE_CURRENT_BINARY_DIR}"
                "-DGIT_EXECUTABLE=${GIT_EXECUTABLE}"
                "-DWORKER_FILE=$<TARGET_FILE:AliaWorker>"
                -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime/BuildIdentityCMakeTests.cmake"
        )
        set_tests_properties(AliaBuildIdentityCMakeTests PROPERTIES LABELS "cpu;cmake" TIMEOUT 60)
    endif()

    add_executable(AliaWorkerDispatcherTests
        tests/runtime/WorkerDispatcherTests.cpp
        src/worker/WorkerDispatcher.cpp
        src/ipc/IpcProtocol.cpp
    )
    target_compile_definitions(AliaWorkerDispatcherTests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
    target_compile_options(AliaWorkerDispatcherTests PRIVATE
        -fno-sycl
        -Wno-unused-command-line-argument)
    target_link_options(AliaWorkerDispatcherTests PRIVATE -fno-sycl)
    target_include_directories(AliaWorkerDispatcherTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    target_link_directories(AliaWorkerDispatcherTests PRIVATE
        "${ALIA_WORKER_COMPILER_ROOT}/lib")
    target_link_libraries(AliaWorkerDispatcherTests PRIVATE simdjson)
    add_test(NAME AliaWorkerDispatcherTests COMMAND AliaWorkerDispatcherTests)
    set_tests_properties(AliaWorkerDispatcherTests PROPERTIES LABELS "cpu;ipc" TIMEOUT 30)

    add_executable(AliaFakeWorker
        tests/runtime/FakeWorkerMain.cpp
        src/ipc/IpcProtocol.cpp
        src/ipc/Win32Pipe.cpp
    )
    target_compile_definitions(AliaFakeWorker PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
    target_compile_options(AliaFakeWorker PRIVATE
        -fno-sycl
        -Wno-unused-command-line-argument)
    target_link_options(AliaFakeWorker PRIVATE -fno-sycl)
    target_include_directories(AliaFakeWorker PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    get_filename_component(ALIA_FAKE_WORKER_COMPILER_BIN_DIR "${CMAKE_CXX_COMPILER}" DIRECTORY)
    get_filename_component(ALIA_FAKE_WORKER_COMPILER_ROOT
        "${ALIA_FAKE_WORKER_COMPILER_BIN_DIR}/.." ABSOLUTE)
    target_link_directories(AliaFakeWorker PRIVATE
        "${ALIA_FAKE_WORKER_COMPILER_ROOT}/lib")
    target_link_libraries(AliaFakeWorker PRIVATE simdjson)

    add_executable(AliaRuntimeIsolationTests
        tests/runtime/RuntimeIsolationTests.cpp
        src/runtime/RuntimeDirectory.cpp
        src/runtime/ChildEnvironment.cpp
        src/runtime/WorkerProcess.cpp
        src/ipc/IpcProtocol.cpp
        src/ipc/Win32Pipe.cpp
    )
    target_compile_definitions(AliaRuntimeIsolationTests PRIVATE
        NOMINMAX
        WIN32_LEAN_AND_MEAN
        ALIA_FAKE_WORKER_PATH=\"$<TARGET_FILE:AliaFakeWorker>\"
    )
    target_include_directories(AliaRuntimeIsolationTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    target_link_directories(AliaRuntimeIsolationTests PRIVATE
        "${ALIA_FAKE_WORKER_COMPILER_ROOT}/lib")
    target_link_libraries(AliaRuntimeIsolationTests PRIVATE simdjson)
    add_dependencies(AliaRuntimeIsolationTests AliaFakeWorker)
    add_test(NAME AliaRuntimeIsolationTests COMMAND AliaRuntimeIsolationTests)
    set_tests_properties(AliaRuntimeIsolationTests PROPERTIES LABELS "cpu;ipc;runtime" TIMEOUT 60)

    add_executable(AliaProxyAbiTests tests/runtime/ProxyAbiTests.cpp)
    target_compile_definitions(AliaProxyAbiTests PRIVATE
        NOMINMAX
        WIN32_LEAN_AND_MEAN
        ALIA_STATIC_LIB
        ALIA_PROXY_DLL_PATH="$<TARGET_FILE:AliaShared>"
        ALIA_FAKE_WORKER_PATH="$<TARGET_FILE:AliaFakeWorker>"
    )
    target_compile_options(AliaRuntimeIsolationTests PRIVATE
        -fno-sycl
        -Wno-unused-command-line-argument)
    target_link_options(AliaRuntimeIsolationTests PRIVATE -fno-sycl)
    target_compile_options(AliaProxyAbiTests PRIVATE
        -fno-sycl
        -Wno-unused-command-line-argument)
    target_link_options(AliaProxyAbiTests PRIVATE -fno-sycl)
    set_target_properties(AliaProxyAbiTests PROPERTIES
        MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
    target_include_directories(AliaProxyAbiTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )
    target_link_libraries(AliaProxyAbiTests PRIVATE AliaBuildIdentity)
    add_dependencies(AliaProxyAbiTests AliaShared AliaFakeWorker)
    add_test(NAME AliaProxyAbiTests COMMAND AliaProxyAbiTests)
    set_tests_properties(AliaProxyAbiTests PROPERTIES LABELS "cpu;abi;runtime" TIMEOUT 60)

    add_executable(AliaProxyLoggingTests
        tests/runtime/ProxyLoggingTests.cpp
        src/proxy/ProxyLogging.cpp)
    target_compile_definitions(AliaProxyLoggingTests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN ALIA_STATIC_LIB)
    target_compile_options(AliaProxyLoggingTests PRIVATE
        -fno-sycl
        -Wno-unused-command-line-argument)
    target_link_options(AliaProxyLoggingTests PRIVATE -fno-sycl)
    set_target_properties(AliaProxyLoggingTests PROPERTIES
        MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
    target_include_directories(AliaProxyLoggingTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_directories(AliaProxyLoggingTests PRIVATE
        "${ALIA_WORKER_COMPILER_ROOT}/lib")
    add_test(NAME AliaProxyLoggingTests COMMAND AliaProxyLoggingTests)
    set_tests_properties(AliaProxyLoggingTests PROPERTIES LABELS "cpu;runtime" TIMEOUT 30)
else()
    # Linux isolated inference Worker for AliaServer: IPC v2 over inherited
    # POSIX pipe descriptors. The legacy v1 whole-request protocol is Windows-only.
    add_executable(AliaWorker
        src/worker/WorkerMain.cpp
        src/worker/InferenceWorkerMain.cpp
        src/worker/SharedInferenceEngine.cpp
        src/ipc/Win32Pipe.cpp)
    target_compile_definitions(AliaWorker PRIVATE ALIA_STATIC_LIB)
    target_include_directories(AliaWorker PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(AliaWorker PRIVATE
        AliaLib simdjson AliaBuildIdentity AliaInferenceWorkerCore Threads::Threads)
    message(STATUS "AliaWorker build identity: ${ALIA_BUILD_ID}")
endif()

# ============================================================
# Post-build: Copy runtime DLL dependencies
# ============================================================
if(WIN32)
    get_filename_component(ALIA_COMPILER_BIN_DIR "${CMAKE_CXX_COMPILER}" DIRECTORY)
    get_filename_component(ALIA_COMPILER_VERSION_ROOT "${ALIA_COMPILER_BIN_DIR}/.." ABSOLUTE)
    get_filename_component(ALIA_COMPILER_VERSION "${ALIA_COMPILER_VERSION_ROOT}" NAME)
    get_filename_component(ALIA_COMPILER_COMPONENT_ROOT "${ALIA_COMPILER_VERSION_ROOT}/.." ABSOLUTE)
    get_filename_component(ALIA_ONEAPI_INSTALL_ROOT "${ALIA_COMPILER_COMPONENT_ROOT}/.." ABSOLUTE)
    set(ALIA_ONEAPI_SHARED_BIN_DIR "${ALIA_ONEAPI_INSTALL_ROOT}/${ALIA_COMPILER_VERSION}/bin")
    file(GLOB ALIA_ONEAPI_SHARED_HWLOC_DLLS LIST_DIRECTORIES FALSE
        "${ALIA_ONEAPI_SHARED_BIN_DIR}/libhwloc-*.dll")
    if(NOT IS_DIRECTORY "${ALIA_ONEAPI_SHARED_BIN_DIR}" OR NOT ALIA_ONEAPI_SHARED_HWLOC_DLLS)
        message(FATAL_ERROR
            "Resolved oneAPI shared runtime directory is invalid: ${ALIA_ONEAPI_SHARED_BIN_DIR}")
    endif()

    get_filename_component(ALIA_TBB_ROOT "${TBB_DIR}/../../.." ABSOLUTE)
    set(ALIA_TBB_BIN_DIR "${ALIA_TBB_ROOT}/bin")

    if(NOT EXISTS "${ALIA_TBB_BIN_DIR}/tbb12.dll")
        message(FATAL_ERROR "Resolved TBB runtime directory is invalid: ${ALIA_TBB_BIN_DIR}")
    endif()

    # Stage only dnnl.dll: the oneDNN bin directory also ships a private
    # vcruntime140.dll that would collide with the MSVC redistributable copy.
    set(ALIA_DNNL_STAGE_DIR "${CMAKE_BINARY_DIR}/../alia_dnnl_runtime")
    file(MAKE_DIRECTORY "${ALIA_DNNL_STAGE_DIR}")
    if(EXISTS "${ALIA_DNNL_BIN_DIR}/dnnl.dll")
        file(COPY "${ALIA_DNNL_BIN_DIR}/dnnl.dll" DESTINATION "${ALIA_DNNL_STAGE_DIR}")
    endif()

    set(ALIA_RUNTIME_SOURCE_DIRS
        "${ALIA_ONEAPI_SHARED_BIN_DIR}"
        "${ALIA_COMPILER_BIN_DIR}"
        "${ALIA_TBB_BIN_DIR}"
        "${ALIA_DNNL_STAGE_DIR}"
    )

    get_filename_component(ALIA_LINKER_BIN_DIR "${CMAKE_LINKER}" DIRECTORY)
    if(EXISTS "${ALIA_LINKER_BIN_DIR}/msvcp140.dll")
        get_filename_component(ALIA_MSVC_DIR "${ALIA_LINKER_BIN_DIR}/../../../../../.." ABSOLUTE)
        get_filename_component(ALIA_MSVC_TOOLS_VERSION "${ALIA_LINKER_BIN_DIR}/../../.." NAME)
        string(REGEX MATCH "^[0-9]+\\.[0-9]+" ALIA_MSVC_VERSION_PREFIX "${ALIA_MSVC_TOOLS_VERSION}")

        if(ALIA_MSVC_VERSION_PREFIX)
            file(GLOB ALIA_MSVC_REDIST_DIRS "${ALIA_MSVC_DIR}/Redist/MSVC/${ALIA_MSVC_VERSION_PREFIX}*/x64/Microsoft.VC*.CRT")
        endif()
        if(NOT ALIA_MSVC_REDIST_DIRS)
            file(GLOB ALIA_MSVC_REDIST_DIRS "${ALIA_MSVC_DIR}/Redist/MSVC/*/x64/Microsoft.VC*.CRT")
        endif()
        if(ALIA_MSVC_REDIST_DIRS)
            list(SORT ALIA_MSVC_REDIST_DIRS)
            list(REVERSE ALIA_MSVC_REDIST_DIRS)
            list(GET ALIA_MSVC_REDIST_DIRS 0 ALIA_MSVC_RUNTIME_DIR)
        else()
            set(ALIA_MSVC_RUNTIME_DIR "${ALIA_LINKER_BIN_DIR}")
        endif()
        list(APPEND ALIA_RUNTIME_SOURCE_DIRS "${ALIA_MSVC_RUNTIME_DIR}")
    endif()
    list(REMOVE_DUPLICATES ALIA_RUNTIME_SOURCE_DIRS)

    alia_select_runtime_dlls(
        OUTPUT_FILES ALIA_SELECTED_RUNTIME_DLLS
        DIRECTORIES ${ALIA_RUNTIME_SOURCE_DIRS}
    )

    set(ALIA_RUNTIME_SEARCH_DIRS)
    set(ALIA_RUNTIME_OVERLAY_SOURCE_DLLS)
    set(ALIA_RUNTIME_LOOKUP_DIR "${CMAKE_CURRENT_BINARY_DIR}/runtime_dependency_lookup")
    foreach(ALIA_RUNTIME_SOURCE_DIR IN LISTS ALIA_RUNTIME_SOURCE_DIRS)
        file(GLOB ALIA_RUNTIME_SOURCE_DLLS LIST_DIRECTORIES FALSE
            "${ALIA_RUNTIME_SOURCE_DIR}/*.dll")
        list(SORT ALIA_RUNTIME_SOURCE_DLLS CASE INSENSITIVE)
        set(ALIA_RUNTIME_SELECTED_FROM_DIR)
        foreach(ALIA_RUNTIME_SOURCE_DLL IN LISTS ALIA_RUNTIME_SOURCE_DLLS)
            list(FIND ALIA_SELECTED_RUNTIME_DLLS "${ALIA_RUNTIME_SOURCE_DLL}" ALIA_RUNTIME_SELECTED_INDEX)
            if(NOT ALIA_RUNTIME_SELECTED_INDEX EQUAL -1)
                list(APPEND ALIA_RUNTIME_SELECTED_FROM_DIR "${ALIA_RUNTIME_SOURCE_DLL}")
            endif()
        endforeach()

        list(LENGTH ALIA_RUNTIME_SOURCE_DLLS ALIA_RUNTIME_SOURCE_COUNT)
        list(LENGTH ALIA_RUNTIME_SELECTED_FROM_DIR ALIA_RUNTIME_SELECTED_COUNT)
        if(ALIA_RUNTIME_SOURCE_COUNT GREATER 0 AND
                ALIA_RUNTIME_SELECTED_COUNT EQUAL ALIA_RUNTIME_SOURCE_COUNT)
            list(APPEND ALIA_RUNTIME_SEARCH_DIRS "${ALIA_RUNTIME_SOURCE_DIR}")
        elseif(ALIA_RUNTIME_SELECTED_COUNT GREATER 0)
            list(APPEND ALIA_RUNTIME_OVERLAY_SOURCE_DLLS ${ALIA_RUNTIME_SELECTED_FROM_DIR})
        endif()
    endforeach()
    list(REMOVE_DUPLICATES ALIA_RUNTIME_SEARCH_DIRS)
    list(REMOVE_DUPLICATES ALIA_RUNTIME_OVERLAY_SOURCE_DLLS)

    if(ALIA_RUNTIME_OVERLAY_SOURCE_DLLS)
        set(ALIA_RUNTIME_LOOKUP_STAMP "${ALIA_RUNTIME_LOOKUP_DIR}/.ready")
        set(ALIA_PREPARE_RUNTIME_LOOKUP_TEMPLATE [=[
set(source_dlls [==[@ALIA_RUNTIME_OVERLAY_SOURCE_DLLS@]==])
set(lookup_dir [==[@ALIA_RUNTIME_LOOKUP_DIR@]==])
set(stamp_path [==[@ALIA_RUNTIME_LOOKUP_STAMP@]==])
file(REMOVE_RECURSE "${lookup_dir}")
file(MAKE_DIRECTORY "${lookup_dir}")
foreach(source_dll IN LISTS source_dlls)
    if(NOT EXISTS "${source_dll}")
        message(FATAL_ERROR "Selected runtime DLL no longer exists: ${source_dll}")
    endif()
    get_filename_component(source_name "${source_dll}" NAME)
    execute_process(
        COMMAND "@CMAKE_COMMAND@" -E copy_if_different
            "${source_dll}" "${lookup_dir}/${source_name}"
        COMMAND_ERROR_IS_FATAL ANY
    )
endforeach()
file(WRITE "${stamp_path}" "ready\n")
]=])
        string(CONFIGURE "${ALIA_PREPARE_RUNTIME_LOOKUP_TEMPLATE}" ALIA_PREPARE_RUNTIME_LOOKUP_SCRIPT @ONLY)
        file(GENERATE
            OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/prepare_runtime_dependency_lookup.cmake"
            CONTENT "${ALIA_PREPARE_RUNTIME_LOOKUP_SCRIPT}"
        )
        add_custom_command(
            OUTPUT "${ALIA_RUNTIME_LOOKUP_STAMP}"
            COMMAND "${CMAKE_COMMAND}" -P
                "${CMAKE_CURRENT_BINARY_DIR}/prepare_runtime_dependency_lookup.cmake"
            DEPENDS
                "${CMAKE_CURRENT_BINARY_DIR}/prepare_runtime_dependency_lookup.cmake"
                ${ALIA_RUNTIME_OVERLAY_SOURCE_DLLS}
            COMMENT "Preparing conflict-free runtime DLL lookup directory"
            VERBATIM
        )
        add_custom_target(AliaRuntimeDependencyLookup
            DEPENDS "${ALIA_RUNTIME_LOOKUP_STAMP}")
        list(APPEND ALIA_RUNTIME_SEARCH_DIRS "${ALIA_RUNTIME_LOOKUP_DIR}")
    endif()

    set(ALIA_ONEAPI_RUNTIME_ROOT_DLLS)
    foreach(ALIA_SELECTED_RUNTIME_DLL IN LISTS ALIA_SELECTED_RUNTIME_DLLS)
        get_filename_component(ALIA_SELECTED_RUNTIME_NAME "${ALIA_SELECTED_RUNTIME_DLL}" NAME)
        string(TOLOWER "${ALIA_SELECTED_RUNTIME_NAME}" ALIA_SELECTED_RUNTIME_KEY)
        if(NOT ALIA_SELECTED_RUNTIME_KEY MATCHES
                "^(sycl[0-9]+|ur_loader|ur_loader_shared|ur_win_proxy_loader|ur_adapter_opencl|ur_adapter_level_zero|ur_adapter_level_zero_v2|umf|xptifw|sycl-jit|opencl|intelocl64|common_clang64|libmmd.*|libhwloc-.*|tbb12|tbbbind|tbbbind_2_0|tbbbind_2_5|tbbmalloc|tbbmalloc_proxy|tcm|concrt140|msvcp140.*|vccorlib140|vcruntime140.*)\\.dll$")
            continue()
        endif()

        get_filename_component(ALIA_SELECTED_RUNTIME_DIR "${ALIA_SELECTED_RUNTIME_DLL}" DIRECTORY)
        list(FIND ALIA_RUNTIME_SEARCH_DIRS "${ALIA_SELECTED_RUNTIME_DIR}" ALIA_RUNTIME_DIRECT_DIR_INDEX)
        if(ALIA_RUNTIME_DIRECT_DIR_INDEX EQUAL -1)
            list(APPEND ALIA_ONEAPI_RUNTIME_ROOT_DLLS
                "${ALIA_RUNTIME_LOOKUP_DIR}/${ALIA_SELECTED_RUNTIME_NAME}")
        else()
            list(APPEND ALIA_ONEAPI_RUNTIME_ROOT_DLLS "${ALIA_SELECTED_RUNTIME_DLL}")
        endif()
    endforeach()
    list(REMOVE_DUPLICATES ALIA_ONEAPI_RUNTIME_ROOT_DLLS)

    set(ALIA_COPY_RUNTIME_DEPENDENCIES_TEMPLATE [=[
set(target_path "${TARGET_PATH}")
set(target_dir "${TARGET_DIR}")
set(target_kind "${TARGET_KIND}")

set(search_dirs [==[@ALIA_RUNTIME_SEARCH_DIRS@]==])
set(extra_root_dlls [==[@ALIA_ONEAPI_RUNTIME_ROOT_DLLS@]==])
if(HOST_ONLY)
    set(extra_root_dlls)
endif()

set(search_dll_names)
foreach(search_dir IN LISTS search_dirs)
    if(NOT IS_DIRECTORY "${search_dir}")
        message(FATAL_ERROR "Runtime dependency search directory does not exist: ${search_dir}")
    endif()
    file(GLOB search_dlls LIST_DIRECTORIES FALSE "${search_dir}/*.dll")
    foreach(search_dll IN LISTS search_dlls)
        get_filename_component(search_name "${search_dll}" NAME)
        string(TOLOWER "${search_name}" search_key)
        list(FIND search_dll_names "${search_key}" duplicate_index)
        if(NOT duplicate_index EQUAL -1)
            message(FATAL_ERROR
                "Runtime dependency search directories contain duplicate basename '${search_name}'.")
        endif()
        list(APPEND search_dll_names "${search_key}")
    endforeach()
endforeach()

set(common_dependency_args
    DIRECTORIES ${search_dirs}
    PRE_EXCLUDE_REGEXES "api-ms-win-.*" "ext-ms-.*"
    POST_EXCLUDE_REGEXES ".*[Ww][Ii][Nn][Dd][Oo][Ww][Ss][/\\][Ss][Yy][Ss][Tt][Ee][Mm]32[/\\].*"
)

set(resolved_deps)
set(unresolved_deps)
if(target_kind STREQUAL "EXECUTABLE")
    file(GET_RUNTIME_DEPENDENCIES
        EXECUTABLES "${target_path}"
        RESOLVED_DEPENDENCIES_VAR target_resolved_deps
        UNRESOLVED_DEPENDENCIES_VAR target_unresolved_deps
        ${common_dependency_args}
    )
elseif(target_kind STREQUAL "LIBRARY")
    file(GET_RUNTIME_DEPENDENCIES
        LIBRARIES "${target_path}"
        RESOLVED_DEPENDENCIES_VAR target_resolved_deps
        UNRESOLVED_DEPENDENCIES_VAR target_unresolved_deps
        ${common_dependency_args}
    )
else()
    message(FATAL_ERROR "Unsupported target kind: ${target_kind}")
endif()
list(APPEND resolved_deps ${target_resolved_deps})
list(APPEND unresolved_deps ${target_unresolved_deps})

if(extra_root_dlls)
    file(GET_RUNTIME_DEPENDENCIES
        LIBRARIES ${extra_root_dlls}
        RESOLVED_DEPENDENCIES_VAR extra_resolved_deps
        UNRESOLVED_DEPENDENCIES_VAR extra_unresolved_deps
        ${common_dependency_args}
    )
    list(APPEND resolved_deps ${extra_root_dlls} ${extra_resolved_deps})
    list(APPEND unresolved_deps ${extra_unresolved_deps})
endif()

list(REMOVE_DUPLICATES resolved_deps)

foreach(dep IN LISTS resolved_deps)
    if(HOST_ONLY)
        get_filename_component(host_dependency_name "${dep}" NAME)
        string(TOLOWER "${host_dependency_name}" host_dependency_name)
        if(host_dependency_name MATCHES "(sycl|dnnl|onednn|ze_loader|ur_adapter|ur_loader)")
            message(FATAL_ERROR "Host-only package depends on GPU runtime: ${dep}")
        endif()
    endif()
    if(EXISTS "${dep}")
        execute_process(
            COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${dep}" "${target_dir}"
            COMMAND_ERROR_IS_FATAL ANY
        )
    endif()
endforeach()

if(unresolved_deps)
    list(SORT unresolved_deps)
    list(REMOVE_DUPLICATES unresolved_deps)
    message(FATAL_ERROR "Unresolved runtime dependencies for ${target_path}: ${unresolved_deps}")
endif()
]=])
    string(CONFIGURE "${ALIA_COPY_RUNTIME_DEPENDENCIES_TEMPLATE}" ALIA_COPY_RUNTIME_DEPENDENCIES_SCRIPT @ONLY)
    file(GENERATE
        OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/copy_runtime_dependencies.cmake"
        CONTENT "${ALIA_COPY_RUNTIME_DEPENDENCIES_SCRIPT}"
    )

    function(copy_runtime_dependencies target target_kind)
        if(TARGET AliaRuntimeDependencyLookup)
            add_dependencies(${target} AliaRuntimeDependencyLookup)
        endif()
        add_custom_command(TARGET ${target} POST_BUILD
            COMMAND ${CMAKE_COMMAND}
                "-DTARGET_PATH=$<TARGET_FILE:${target}>"
                "-DTARGET_DIR=$<TARGET_FILE_DIR:${target}>"
                "-DTARGET_KIND=${target_kind}"
                -P "${CMAKE_CURRENT_BINARY_DIR}/copy_runtime_dependencies.cmake"
            COMMENT "Copying runtime DLLs for ${target}"
            VERBATIM
        )
    endfunction()

    copy_runtime_dependencies(Alia EXECUTABLE)

    set(ALIA_RELEASE_BIN_DIR "${CMAKE_BINARY_DIR}/Release/bin")
    set(ALIA_RELEASE_RUNTIME_DIR "${ALIA_RELEASE_BIN_DIR}/alia_runtime")
    set(ALIA_RELEASE_INCLUDE_DIR "${CMAKE_BINARY_DIR}/Release/include")
    set(ALIA_RELEASE_LIB_DIR "${CMAKE_BINARY_DIR}/Release/lib")

    add_custom_target(release
        COMMAND ${CMAKE_COMMAND} -E rm -rf "${ALIA_RELEASE_BIN_DIR}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${ALIA_RELEASE_RUNTIME_DIR}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${ALIA_RELEASE_RUNTIME_DIR}/licenses/soxr"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${ALIA_RELEASE_INCLUDE_DIR}" "${ALIA_RELEASE_LIB_DIR}"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_FILE:AliaShared>" "${ALIA_RELEASE_BIN_DIR}"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_FILE:AliaInference>" "${ALIA_RELEASE_BIN_DIR}"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_LINKER_FILE:AliaInference>" "${ALIA_RELEASE_LIB_DIR}"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "${PROJECT_SOURCE_DIR}/include/alia_inference.h" "${ALIA_RELEASE_INCLUDE_DIR}"
        COMMAND ${CMAKE_COMMAND}
            "-DTARGET_PATH=$<TARGET_FILE:AliaInference>"
            "-DTARGET_DIR=${ALIA_RELEASE_BIN_DIR}"
            "-DTARGET_KIND=LIBRARY"
            "-DHOST_ONLY=ON"
            -P "${CMAKE_CURRENT_BINARY_DIR}/copy_runtime_dependencies.cmake"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_FILE:Alia>" "${ALIA_RELEASE_RUNTIME_DIR}"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_FILE:AliaWorker>" "${ALIA_RELEASE_RUNTIME_DIR}"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "${PROJECT_SOURCE_DIR}/third_party/soxr/LICENCE" "${ALIA_RELEASE_RUNTIME_DIR}/licenses/soxr/"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "${PROJECT_SOURCE_DIR}/third_party/soxr/COPYING.LGPL" "${ALIA_RELEASE_RUNTIME_DIR}/licenses/soxr/"
        COMMAND ${CMAKE_COMMAND}
            "-DTARGET_PATH=$<TARGET_FILE:Alia>"
            "-DTARGET_DIR=${ALIA_RELEASE_RUNTIME_DIR}"
            "-DTARGET_KIND=EXECUTABLE"
            -P "${CMAKE_CURRENT_BINARY_DIR}/copy_runtime_dependencies.cmake"
        COMMAND ${CMAKE_COMMAND}
            "-DTARGET_PATH=$<TARGET_FILE:AliaWorker>"
            "-DTARGET_DIR=${ALIA_RELEASE_RUNTIME_DIR}"
            "-DTARGET_KIND=EXECUTABLE"
            -P "${CMAKE_CURRENT_BINARY_DIR}/copy_runtime_dependencies.cmake"
        COMMENT "Staging release binaries and third-party licenses in ${ALIA_RELEASE_BIN_DIR}"
        VERBATIM
    )
    add_dependencies(release Alia AliaShared AliaInference AliaWorker soxr)
endif()
