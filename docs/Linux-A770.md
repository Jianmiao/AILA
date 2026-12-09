# Native Qwen4 inference on Linux with Arc A770

The standalone `Alia` executable loads the model directly. On CachyOS the build uses IntelLLVM 2026.2.1, the Intel compute runtime, Level Zero headers and loader, oneTBB, CMake and Ninja. Both `icx` and `icpx` must be on PATH. Install the compiler development files, including SYCL headers and device libraries.

Clone Aurex alongside Alia. From the Alia source directory, build the standalone executable for DG2. Set `ALIA_LEVEL_ZERO_ROOT` to the prefix containing `include/level_zero/ze_api.h` if the headers are outside the system include path.

```bash
cmake -S . -B build-dg2 -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DALIA_SYCL_AOT_DG2=ON \
    -DALIA_SYCL_DEVICE_CODE_SPLIT=per_source
cmake --build build-dg2 --target Alia --parallel 2
sycl-ls
```

Match the A770 device name to its Level Zero index in the output. If the A770 is listed as `[level_zero:1]`, start the CLI with the following command. Set the model path to the directory containing the BNB NF4 shards, their index, and the tokenizer-compat directory.

```bash
ONEAPI_DEVICE_SELECTOR=level_zero:1 build-dg2/Alia \
    --model /path/to/Qwen4-35B-A3B-BNB-NF4 \
    --max-seq 4096
```

The Linux expert arena uses SYCL host allocations by default. The optional explicit 2 MiB huge-page allocator uses Linux hugetlb and needs a reserved pool. Leave the PLE table file-backed on machines with limited RAM.
