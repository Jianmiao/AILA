# Native HTTP/SSE server on Linux

`AliaServer` is the native C++ OpenAI-compatible HTTP/SSE server with the
embedded WebUI and Monitor. It runs the model in an isolated `AliaWorker`
process over three inherited POSIX pipes, so `AliaServer` itself links no SYCL
or Level Zero libraries.

## Build

1. Build the pinned Drogon 1.9.11 and Trantor 1.5.24 dependencies once (requires
   system JsonCpp, zlib, and libuuid):

```bash
tools/server/dependencies-linux.sh
```

2. With the Intel oneAPI environment sourced and an existing Alia build
   directory (for example `build-dg2`), build `AliaWorker` and `AliaServer`
   with matching build identities:

```bash
tools/server/build-linux.sh build-dg2
```

## Run

Replace `level_zero:1` with the Arc device index shown by `sycl-ls` if the host
has more than one GPU:

```bash
ONEAPI_DEVICE_SELECTOR=level_zero:1 build-server/AliaServer \
    --model /path/to/Qwen4-35B-A3B-BNB-NF4 \
    --worker build-dg2/AliaWorker \
    --model-id alia-qwen4 --port 8081 --context 131072 --mtp
```

`GET /v1/models` returns `503` while loading and `200` once ready.
`POST /v1/chat/completions` supports streaming SSE, function tool calling,
reasoning output, and token usage reporting. The WebUI and Monitor are served
on the same port (`http://127.0.0.1:8081/`).

To run as a systemd user service, copy `tools/server/alia.service` to
`~/.config/systemd/user/alia.service`, edit the paths, and enable it:

```bash
systemctl --user daemon-reload
systemctl --user enable --now alia.service
journalctl --user -u alia.service -f
```
