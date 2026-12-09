cmake_minimum_required(VERSION 3.24)

# Keep this a separate host-only project: the repository's top-level project
# selects the oneAPI compiler and owns the independently built Worker.
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreadedDLL" CACHE STRING "Server CRT linkage")
project(AliaServer LANGUAGES CXX)

if(WIN32)
    if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
        message(FATAL_ERROR "AliaServer requires ordinary Windows MSVC (cl.exe).")
    endif()
    if(NOT CMAKE_MSVC_RUNTIME_LIBRARY STREQUAL "MultiThreadedDLL")
        message(FATAL_ERROR "The pinned server dependencies require /MD.")
    endif()
elseif(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    message(FATAL_ERROR "AliaServer supports Windows (MSVC) and Linux (GCC/Clang).")
endif()
if(NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
    message(FATAL_ERROR "AliaServer requires a 64-bit toolchain.")
endif()

function(alia_detect_msvc_include_prefix)
    # Some MSVC installations emit UTF-8 even when CMake's ENCODING AUTO
    # selects the ANSI code page. Ninja compares raw bytes, so do not decode
    # the compiler's localized /showIncludes prefix or assume VSLANG works.
    set(probe_dir "${CMAKE_BINARY_DIR}/CMakeFiles/AliaShowIncludes")
    file(MAKE_DIRECTORY "${probe_dir}")
    file(WRITE "${probe_dir}/alia_server_include_probe.hpp" "#pragma once\n")
    file(WRITE "${probe_dir}/alia_server_include_probe.cpp"
        "#include \"alia_server_include_probe.hpp\"\nint alia_server_include_probe() { return 0; }\n")
    execute_process(
        COMMAND "${CMAKE_CXX_COMPILER}" /nologo /TP /c /std:c++17 /MD /utf-8
            /showIncludes /Foalia_server_include_probe.obj alia_server_include_probe.cpp
        WORKING_DIRECTORY "${probe_dir}"
        OUTPUT_VARIABLE probe_stdout
        ERROR_VARIABLE probe_stderr
        RESULT_VARIABLE probe_result
        TIMEOUT 20
        ENCODING NONE)
    file(WRITE "${probe_dir}/stdout.bin" "${probe_stdout}")
    file(WRITE "${probe_dir}/stderr.bin" "${probe_stderr}")
    if(NOT probe_result STREQUAL "0")
        message(FATAL_ERROR "MSVC /showIncludes probe failed (${probe_result}); see ${probe_dir}.")
    endif()
    # Match only our known header, with a drive-qualified or UNC path. Keep
    # the exact prefix whitespace, including the first include-depth indent.
    if(NOT "${probe_stdout}" MATCHES "(^|\n)([^\r\n]*[ \t])(([A-Za-z]:[/\\\\]|\\\\\\\\)[^\r\n]*alia_server_include_probe\\.hpp)\r?(\n|$)")
        message(FATAL_ERROR "Cannot identify MSVC /showIncludes output; see ${probe_dir}/stdout.bin.")
    endif()
    set(probe_prefix "${CMAKE_MATCH_2}")
    string(SHA256 probe_hash "${probe_prefix}")
    file(WRITE "${probe_dir}/prefix.bin" "${probe_prefix}")
    file(WRITE "${probe_dir}/prefix.sha256" "${probe_hash}\n")
    set(CMAKE_CL_SHOWINCLUDES_PREFIX "${probe_prefix}" PARENT_SCOPE)
    set(CMAKE_CXX_CL_SHOWINCLUDES_PREFIX "${probe_prefix}" PARENT_SCOPE)
    set(ALIA_SERVER_MSVC_DEPS_PREFIX_SHA256 "${probe_hash}" PARENT_SCOPE)
    message(STATUS "MSVC /showIncludes raw prefix SHA256: ${probe_hash}")
endfunction()

if(MSVC AND CMAKE_GENERATOR MATCHES "^Ninja")
    alia_detect_msvc_include_prefix()
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_CONFIGURATION_TYPES "Release" CACHE STRING "Server configurations" FORCE)
elseif(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Server configuration" FORCE)
elseif(NOT CMAKE_BUILD_TYPE STREQUAL "Release")
    message(FATAL_ERROR "The pinned server dependencies support Release builds only.")
endif()
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")

get_filename_component(ALIA_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
file(READ "${ALIA_REPO_ROOT}/VERSION.txt" ALIA_VERSION_RAW)
string(STRIP "${ALIA_VERSION_RAW}" ALIA_PUBLIC_API_VERSION)
if(NOT ALIA_PUBLIC_API_VERSION MATCHES "^[0-9]+\\.[0-9]+\\.[0-9]+$")
    message(FATAL_ERROR "Invalid VERSION.txt file contents: '${ALIA_PUBLIC_API_VERSION}'")
endif()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${ALIA_REPO_ROOT}/VERSION.txt")
string(REPLACE "." "\\." ALIA_VERSION_REGEX "${ALIA_PUBLIC_API_VERSION}")

set(ALIA_WORKER_BUILD_ID "" CACHE STRING "Exact build identity of the external Worker")
if(NOT ALIA_WORKER_BUILD_ID MATCHES "^alia-${ALIA_VERSION_REGEX}-abi1-([0-9a-f]+)$")
    message(FATAL_ERROR "ALIA_WORKER_BUILD_ID must match alia-${ALIA_PUBLIC_API_VERSION}-abi1-<40-hex-commit>.")
endif()
string(LENGTH "${CMAKE_MATCH_1}" ALIA_WORKER_COMMIT_LENGTH)
if(NOT ALIA_WORKER_COMMIT_LENGTH EQUAL 40)
    message(FATAL_ERROR "ALIA_WORKER_BUILD_ID must contain the full 40-character Worker commit.")
endif()

set(ALIA_FAKE_WORKER_PATH "" CACHE FILEPATH "External AliaFakeInferenceWorker.exe for pipe tests")
if(WIN32)
if(NOT IS_ABSOLUTE "${ALIA_FAKE_WORKER_PATH}" OR
   NOT EXISTS "${ALIA_FAKE_WORKER_PATH}" OR IS_DIRECTORY "${ALIA_FAKE_WORKER_PATH}")
    message(FATAL_ERROR "ALIA_FAKE_WORKER_PATH must name an existing absolute Worker executable.")
endif()
if(ALIA_FAKE_WORKER_PATH MATCHES "[\";\r\n]")
    message(FATAL_ERROR "ALIA_FAKE_WORKER_PATH cannot contain quotes, semicolons or line breaks.")
endif()
file(TO_CMAKE_PATH "${ALIA_FAKE_WORKER_PATH}" ALIA_FAKE_WORKER_PATH)
endif()
find_package(Threads REQUIRED)
if(NOT WIN32)
    # Linux: system JsonCpp/zlib/libuuid, pinned and patched Drogon/Trantor
    # from tools/server/dependencies-linux.sh.
    find_package(Trantor 1.5.24 EXACT CONFIG REQUIRED)
    find_package(Drogon 1.9.11 EXACT CONFIG REQUIRED)
    add_library(AliaServerJsonCpp INTERFACE)
    target_link_libraries(AliaServerJsonCpp INTERFACE Jsoncpp_lib)
    add_library(JsonCpp::JsonCpp ALIAS AliaServerJsonCpp)
else()
find_package(jsoncpp 1.9.6 EXACT CONFIG REQUIRED)
find_package(ZLIB 1.3.1 EXACT REQUIRED)
find_package(Trantor 1.5.24 EXACT CONFIG REQUIRED)
find_package(Drogon 1.9.11 EXACT CONFIG REQUIRED)
# JsonCpp's namespace target is an imported interface, not a static-library
# alias. Check its concrete target as well as the public forwarding interface.
if(NOT TARGET JsonCpp::JsonCpp)
    message(FATAL_ERROR "Missing pinned dependency target: JsonCpp::JsonCpp")
endif()
get_target_property(jsoncpp_link JsonCpp::JsonCpp INTERFACE_LINK_LIBRARIES)
if(NOT jsoncpp_link STREQUAL "jsoncpp_static")
    message(FATAL_ERROR "JsonCpp::JsonCpp must forward to the pinned jsoncpp_static target.")
endif()
foreach(dependency IN ITEMS jsoncpp_static Trantor::Trantor Drogon::Drogon)
    if(NOT TARGET ${dependency})
        message(FATAL_ERROR "Missing pinned dependency target: ${dependency}")
    endif()
    get_target_property(dependency_type ${dependency} TYPE)
    if(NOT dependency_type STREQUAL "STATIC_LIBRARY")
        message(FATAL_ERROR "The server requires static ${dependency} with the /MD runtime.")
    endif()
endforeach()
endif()

add_library(AliaServerBuildOptions INTERFACE)
target_compile_features(AliaServerBuildOptions INTERFACE cxx_std_17)
if(MSVC)
target_compile_definitions(AliaServerBuildOptions INTERFACE NOMINMAX WIN32_LEAN_AND_MEAN)
target_compile_options(AliaServerBuildOptions INTERFACE /W4 /utf-8 /EHsc /fp:precise /bigobj)
else()
target_compile_options(AliaServerBuildOptions INTERFACE -Wall -Wextra -fno-fast-math)
endif()
if(DEFINED ALIA_SERVER_MSVC_DEPS_PREFIX_SHA256)
    # Ninja does not include msvc_deps_prefix in its command hash. Changing a
    # bad prefix alone leaves existing zero-dependency objects "up to date".
    # Put the measured prefix in each command's identity to rebuild those
    # objects once, and again if the compiler's output locale ever changes.
    target_compile_definitions(AliaServerBuildOptions INTERFACE
        ALIA_SERVER_MSVC_DEPS_PREFIX_SHA256="${ALIA_SERVER_MSVC_DEPS_PREFIX_SHA256}")
endif()

add_library(AliaServerSimdjson STATIC "${ALIA_REPO_ROOT}/third_party/simdjson/simdjson.cpp")
target_include_directories(AliaServerSimdjson SYSTEM PUBLIC "${ALIA_REPO_ROOT}/third_party/simdjson")
target_link_libraries(AliaServerSimdjson PUBLIC AliaServerBuildOptions)

add_library(AliaServerProtocol STATIC
    "${ALIA_REPO_ROOT}/src/ipc/IpcProtocol.cpp"
    "${ALIA_REPO_ROOT}/src/ipc/InferenceProtocol.cpp")
target_include_directories(AliaServerProtocol PUBLIC
    "${ALIA_REPO_ROOT}/include"
    "${ALIA_REPO_ROOT}/src")
target_link_libraries(AliaServerProtocol PUBLIC AliaServerSimdjson)

add_library(AliaServerClient STATIC
    "${ALIA_REPO_ROOT}/src/runtime/InferenceClient.cpp"
    "${ALIA_REPO_ROOT}/src/runtime/InferencePipeTransport.cpp"
    "${ALIA_REPO_ROOT}/src/runtime/RuntimeDirectory.cpp"
    "${ALIA_REPO_ROOT}/src/runtime/ChildEnvironment.cpp"
    "${ALIA_REPO_ROOT}/src/runtime/WorkerProcess.cpp"
    "${ALIA_REPO_ROOT}/src/ipc/Win32Pipe.cpp")
target_link_libraries(AliaServerClient PUBLIC AliaServerProtocol Threads::Threads)

add_library(AliaServerChat STATIC
    "${ALIA_REPO_ROOT}/src/server/ChatCodec.cpp"
    "${ALIA_REPO_ROOT}/src/utils/Tokenizer.cpp"
    "${ALIA_REPO_ROOT}/src/profile/Profiling.cpp"
    "${ALIA_REPO_ROOT}/src/chat/AssistantOutputParser.cpp"
    "${ALIA_REPO_ROOT}/src/chat/BuiltinTemplates.cpp"
    "${ALIA_REPO_ROOT}/src/chat/ChatFormatter.cpp"
    "${ALIA_REPO_ROOT}/src/chat/ChatJson.cpp"
    "${ALIA_REPO_ROOT}/src/chat/ChatStreamJson.cpp"
    "${ALIA_REPO_ROOT}/src/chat/ChatSessionState.cpp"
    "${ALIA_REPO_ROOT}/src/chat/ChatTemplateEngine.cpp"
    "${ALIA_REPO_ROOT}/src/chat/StructuredStreamParser.cpp"
    "${ALIA_REPO_ROOT}/src/chat/ToolPolicy.cpp"
    "${ALIA_REPO_ROOT}/src/templates/jinja/lexer.cpp"
    "${ALIA_REPO_ROOT}/src/templates/jinja/parser.cpp"
    "${ALIA_REPO_ROOT}/src/templates/jinja/runtime.cpp"
    "${ALIA_REPO_ROOT}/src/templates/jinja/jinja_string.cpp"
    "${ALIA_REPO_ROOT}/src/templates/jinja/jinja_unicode.cpp"
    "${ALIA_REPO_ROOT}/src/templates/jinja/value.cpp")
target_include_directories(AliaServerChat PRIVATE "${ALIA_REPO_ROOT}/src/templates/jinja")
target_link_libraries(AliaServerChat PUBLIC AliaServerClient JsonCpp::JsonCpp)

set(ALIA_WEBUI_INPUT_DIR "${ALIA_REPO_ROOT}/src/server/webui")
set(ALIA_WEBUI_OUTPUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated")
set(ALIA_WEBUI_ASSETS
    "${ALIA_WEBUI_INPUT_DIR}/index.html"
    "${ALIA_WEBUI_INPUT_DIR}/app.css"
    "${ALIA_WEBUI_INPUT_DIR}/i18n.js"
    "${ALIA_WEBUI_INPUT_DIR}/markdown.js"
    "${ALIA_WEBUI_INPUT_DIR}/extras.js"
    "${ALIA_WEBUI_INPUT_DIR}/monitor.js"
    "${ALIA_WEBUI_INPUT_DIR}/app.js"
    "${ALIA_REPO_ROOT}/assets/logo.svg")
set(ALIA_WEBUI_GENERATED_HPP "${ALIA_WEBUI_OUTPUT_DIR}/WebUiAssets.hpp")
set(ALIA_WEBUI_GENERATED_CPP "${ALIA_WEBUI_OUTPUT_DIR}/WebUiAssets.cpp")

add_custom_command(
    OUTPUT "${ALIA_WEBUI_GENERATED_HPP}" "${ALIA_WEBUI_GENERATED_CPP}"
    COMMAND "${CMAKE_COMMAND}"
        "-DINPUT_DIR=${ALIA_WEBUI_INPUT_DIR}"
        "-DOUTPUT_DIR=${ALIA_WEBUI_OUTPUT_DIR}"
        "-DLOGO_PATH=${ALIA_REPO_ROOT}/assets/logo.svg"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/EmbedWebUi.cmake"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/EmbedWebUi.cmake" ${ALIA_WEBUI_ASSETS}
    COMMENT "Embedding offline WebUI assets into AliaServer"
    VERBATIM)

add_library(AliaServerCore STATIC
    "${ALIA_REPO_ROOT}/src/server/ServerConfig.cpp"
    "${ALIA_REPO_ROOT}/src/server/ServerLog.cpp"
    "${ALIA_REPO_ROOT}/src/server/SystemTelemetry.cpp"
    "${ALIA_REPO_ROOT}/src/server/MediaWorkerClient.cpp"
    "${ALIA_REPO_ROOT}/src/server/EnvCatalog.cpp"
    "${ALIA_REPO_ROOT}/src/utils/ModelSpec.cpp")
target_link_libraries(AliaServerCore PUBLIC AliaServerChat Drogon::Drogon)

add_executable(AliaServer
    "${ALIA_REPO_ROOT}/src/server/ServerMain.cpp"
    "${ALIA_REPO_ROOT}/src/server/HttpServer.cpp"
    "${ALIA_WEBUI_GENERATED_HPP}"
    "${ALIA_WEBUI_GENERATED_CPP}")
target_include_directories(AliaServer PRIVATE "${ALIA_WEBUI_OUTPUT_DIR}")
target_compile_definitions(AliaServer PRIVATE ALIA_WORKER_BUILD_ID="${ALIA_WORKER_BUILD_ID}")
target_link_libraries(AliaServer PRIVATE AliaServerCore)

enable_testing()
if(WIN32)
# Exercises the pinned Windows Trantor poller.
add_executable(AliaServerChannelTests "${ALIA_REPO_ROOT}/tests/server/ChannelTests.cpp")
target_link_libraries(AliaServerChannelTests PRIVATE AliaServerBuildOptions Trantor::Trantor)
add_test(NAME AliaServerChannelTests COMMAND AliaServerChannelTests)
set_tests_properties(AliaServerChannelTests PROPERTIES LABELS "cpu;server;transport" TIMEOUT 30)
endif()

add_executable(AliaServerChatTests "${ALIA_REPO_ROOT}/tests/server/ChatCodecTests.cpp")
target_link_libraries(AliaServerChatTests PRIVATE AliaServerChat)
add_test(NAME AliaServerChatTests COMMAND AliaServerChatTests)
set_tests_properties(AliaServerChatTests PROPERTIES LABELS "cpu;server;chat" TIMEOUT 60)

add_executable(AliaServerClientTests "${ALIA_REPO_ROOT}/tests/runtime/InferenceClientTests.cpp")
target_link_libraries(AliaServerClientTests PRIVATE AliaServerClient)
add_test(NAME AliaServerClientTests COMMAND AliaServerClientTests)
set_tests_properties(AliaServerClientTests PROPERTIES LABELS "cpu;server;ipc" TIMEOUT 90)

if(WIN32)
add_executable(AliaServerPipeTests "${ALIA_REPO_ROOT}/tests/runtime/InferencePipeTests.cpp")
target_compile_definitions(AliaServerPipeTests PRIVATE
    ALIA_BUILD_ID="${ALIA_WORKER_BUILD_ID}"
    ALIA_FAKE_INFERENCE_WORKER_PATH="${ALIA_FAKE_WORKER_PATH}")
target_link_libraries(AliaServerPipeTests PRIVATE AliaServerClient)
add_test(NAME AliaServerPipeTests COMMAND AliaServerPipeTests)
set_tests_properties(AliaServerPipeTests PROPERTIES LABELS "cpu;server;ipc" TIMEOUT 90)
endif()

add_executable(AliaServerV4Tests "${ALIA_REPO_ROOT}/tests/server/ServerV4Tests.cpp")
target_link_libraries(AliaServerV4Tests PRIVATE AliaServerCore)
add_test(NAME AliaServerV4Tests COMMAND AliaServerV4Tests)
set_tests_properties(AliaServerV4Tests PROPERTIES LABELS "cpu;server;v4" TIMEOUT 30)

if(NOT WIN32)
    # Host-only fake inference Worker: exercises the POSIX pipe transport and
    # the whole HTTP stack without a GPU. Its identity matches the real Worker.
    add_executable(AliaFakeInferenceWorker
        "${ALIA_REPO_ROOT}/tests/runtime/FakeInferenceWorkerMain.cpp"
        "${ALIA_REPO_ROOT}/src/worker/InferenceWorkerMain.cpp"
        "${ALIA_REPO_ROOT}/src/worker/InferenceWorker.cpp"
        "${ALIA_REPO_ROOT}/src/core/ExecutionTrace.cpp"
        "${ALIA_REPO_ROOT}/src/inference/Session.cpp"
        "${ALIA_REPO_ROOT}/src/inference/Request.cpp"
        "${ALIA_REPO_ROOT}/src/inference/Scheduler.cpp")
    target_compile_definitions(AliaFakeInferenceWorker PRIVATE ALIA_BUILD_ID="${ALIA_WORKER_BUILD_ID}")
    target_link_libraries(AliaFakeInferenceWorker PRIVATE AliaServerChat)
endif()

message(STATUS "AliaServer external Worker identity: ${ALIA_WORKER_BUILD_ID}")
message(STATUS "AliaServer fake Worker: ${ALIA_FAKE_WORKER_PATH}")
