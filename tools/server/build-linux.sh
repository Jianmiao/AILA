#!/usr/bin/env bash
# Build the Linux AliaWorker (oneAPI) and AliaServer (GCC/Clang) with matching
# build identities. Run with the oneAPI compiler environment already sourced.
#
# Usage: tools/server/build-linux.sh <alia-build-dir> [server-build-dir] [deps-prefix]
#   alia-build-dir    an existing configured Alia build (e.g. build-dg2)
#   server-build-dir  default: <alia-build-dir>/../build-server
#   deps-prefix       default: <repo>/../build-server-deps/prefix
#                     (create it with tools/server/dependencies-linux.sh)
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd -- "$script_dir/../.." && pwd)
alia_build=${1:?usage: build-linux.sh <alia-build-dir> [server-build-dir] [deps-prefix]}
alia_build=$(cd -- "$alia_build" && pwd)
server_build=${2:-"$alia_build/../build-server"}
deps_prefix=${3:-"$repo_root/../build-server-deps/prefix"}
jobs=${JOBS:-4}

if [[ ! -d $deps_prefix/lib/cmake/Drogon ]]; then
    echo "Missing Drogon/Trantor in $deps_prefix; run tools/server/dependencies-linux.sh first" >&2
    exit 1
fi

# Same derivation as the top-level CMakeLists.txt ALIA_BUILD_ID.
version=$(tr -d '[:space:]' <"$repo_root/VERSION.txt")
abi=$(sed -nE 's/^set\(ALIA_PUBLIC_ABI_VERSION "([0-9]+)"\)/\1/p' "$repo_root/CMakeLists.txt")
revision=$(git -C "$repo_root" rev-parse HEAD)
build_id="alia-$version-abi$abi-$revision"

cmake "$alia_build" >/dev/null
cmake --build "$alia_build" --target AliaWorker --parallel "$jobs"
if ! grep -qaF "$build_id" "$alia_build/AliaWorker"; then
    echo "AliaWorker does not carry build identity $build_id" >&2
    exit 1
fi

cmake -S "$script_dir" -B "$server_build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    "-DCMAKE_PREFIX_PATH=$(cd -- "$deps_prefix" && pwd)" \
    "-DALIA_WORKER_BUILD_ID=$build_id" >/dev/null
cmake --build "$server_build" --parallel "$jobs"

echo "AliaServer: $(cd -- "$server_build" && pwd)/AliaServer"
echo "AliaWorker: $alia_build/AliaWorker"
echo "Build identity: $build_id"
