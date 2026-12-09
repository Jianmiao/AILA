# Alia C API

The C API (`alia_api.h`) is the stable public interface for integrating Alia into any language with C FFI support. The shared library is `AliaShared.dll` (Windows).

## Windows Runtime Isolation

On Windows, `AliaShared.dll` is a lightweight C ABI proxy. It does not import the
oneAPI inference runtime. When `alia_engine_init` succeeds, that engine owns a
separate `AliaWorker.exe` worker process that loads the model and the oneAPI
runtime. Non-Windows builds retain the in-process implementation.

ASR and TTS stream handles retain shared ownership of the proxy engine. Destroying
the `AliaEngine` handle while one of those derived handles still exists therefore
does not necessarily stop the worker immediately; shutdown can be deferred until
the final derived handle is destroyed. Finish or cancel and destroy all ASR/TTS
streams before calling `alia_engine_destroy`.

Existing generation, ASR, forced-alignment, and caller-visible allocation rules
remain source-compatible. Memory returned by Alia must still be released with
the matching `alia_free_string`, `alia_free_samples`, or
`alia_free_aligned_words` function; do not free it with the host language's
allocator. The TTS streaming ABI changed in 0.1.7: `alia_synthesize_stream`
returns an `AliaTTSStream*`, and `alia_stream_wait` / `alia_stream_destroy` take
that stream handle instead of an `AliaEngine*`.

## YOLO26 object detection (0.2.0)

ABI v1 adds `AliaDetectionConfig`, `AliaPixelFormat`, and `AliaDetection`, plus
`alia_detect_file`, `alia_detect_encoded`, and `alia_detect_pixels`. Initialize
the config with `alia_default_detection_config()` so its `struct_size` and
reserved fields are correct. Returned arrays and their copied UTF-8 class names
belong to Alia and must be released with `alia_free_detections`.

```c
AliaDetectionConfig cfg = alia_default_detection_config();
cfg.confidence_threshold = 0.25f;
cfg.max_detections = 300;
AliaDetection* detections = NULL;
int count = 0;
int rc = alia_detect_file(engine, "image.jpg", &cfg, &detections, &count);
if (rc == ALIA_OK) {
    /* A zero count is a successful empty result. */
    alia_free_detections(detections, count);
}
```

Raw pixels (`alia_detect_pixels`) may be RGB8, BGR8, RGBA8, or BGRA8 and may have
padded rows (`byte_size >= (height - 1) * row_stride + width * channels`).
Encoded input (`alia_detect_encoded`) accepts JPEG or PNG bytes (`size_t` length).
Passing `NULL` for `config` uses `alia_default_detection_config()`. On Windows,
IPC attachments are bounded to 512 MiB. Both `out_detections` and `out_count`
must be non-NULL; on every detection failure they are reset to `NULL` and `0`.
The threshold must be finite and in `[0,1]`; the limit must be in `[1,300]`.
Calling detection on another model, or generation/ASR/TTS on a YOLO26 model,
reports `ALIA_ERR_MODEL_CAPABILITY` (numeric value 7).

On Windows the proxy sends encoded and raw images as bounded IPC attachments via
`vision.detect_encoded` and `vision.detect_pixels`; file requests use
`vision.detect_file`. Protocol and ABI remain version 1.

A recommended integration layout is:

```text
integration_root/
|-- AliaShared.dll
`-- alia_runtime/
    |-- AliaWorker.exe
    |-- Alia.exe
    `-- <oneAPI and other runtime DLLs>
```

Set `ALIA_RUNTIME_DLL_DIR=alia_runtime` before loading the proxy. A relative
value is resolved **relative to AliaShared.dll**, not relative to the process
working directory. An absolute directory is also accepted. The proxy normalizes
the selected directory to an absolute path internally. If the variable is unset
or empty, the proxy uses the directory containing `AliaShared.dll`; this supports
the legacy flat layout where the proxy, worker, and runtime DLLs are colocated.
That fallback is deployment compatibility only: because the proxy and private
runtime share one directory, a host that exposes that directory to its DLL search
path cannot keep the runtime hidden. Python, ComfyUI, and other embedding hosts
must use the split layout and set `ALIA_RUNTIME_DLL_DIR` explicitly.

Python hosts should expose only the directory containing `AliaShared.dll` to the
host DLL loader:

```python
import ctypes
import os

os.environ["ALIA_RUNTIME_DLL_DIR"] = "alia_runtime"
lib = ctypes.CDLL(r".\AliaShared.dll")
lib.alia_engine_create.restype = ctypes.c_void_p
engine = lib.alia_engine_create()
```

Set the environment variable before `ctypes.CDLL`. Do **not** call
`os.add_dll_directory("alia_runtime")` and do not add `alia_runtime` to the host
`PATH`: either action exposes the private oneAPI runtime to Python and defeats
the isolation. If the proxy itself is elsewhere, adding its directory with
`os.add_dll_directory` is acceptable; the runtime directory is not.

The child starts with its working directory set to the runtime directory and an
isolated `PATH` containing that directory plus Windows system directories. The
child also drops host GPU-runtime instrumentation variables (`XPTI_*`, `UR_*`,
`ZES_*`, `ZET_*`, `ZE_ENABLE_*`, `OCL_ICD_*`, `SYCL_CACHE_*`): hosts that have
initialized torch.xpu — ComfyUI in particular — set these for their own process,
and inheriting them would activate tracing layers and load the host's profiling
DLLs inside the isolated worker; an inherited `SYCL_CACHE_PERSISTENT=1`
additionally crashes the bundled DPC++ runtime at the first JIT build (issue
#4). Set `ALIA_WORKER_ENV_PASSTHROUGH` (see
`docs/Environment_Variables.md`) to forward specific scrubbed variables on
purpose. At
startup the proxy verifies the protocol, public ABI, build identity, executable
path, runtime directory, and child `PATH`. `alia_engine_init` reports missing
`AliaWorker.exe`, launch errors, handshake/build ID mismatch, timeout, and early
worker exit through `alia_last_error_code` and `alia_last_error_message`. A
failed or crashed worker is torn down; the proxy does not automatically retry an
operation. Callers may handle the error and explicitly initialize again where
their own recovery policy permits. Always deploy the proxy and worker from the
same release; cross-version worker compatibility is not promised.

The worker's current directory is the selected runtime directory. Under default
v1, `AliaShared.dll` forwards paths as-is to the worker (so relative `model_dir`,
audio/image, and output paths resolve relative to `ALIA_RUNTIME_DLL_DIR`, not the
host's current directory). Under `ALIA_LEGACY_TEXT_V2=1`, the host reads config
and tokenizer first, normalizes the model path, and may share one worker across
compatible Engines. For all embedded hosts, always pass absolute paths for model
directories, media files, and output files.

## Quick Example

```c
#include "alia_api.h"
#include <stdio.h>

int main() {
    // Create engine
    AliaEngine* engine = alia_engine_create();
    if (!engine) return 1;

    // Load model
    if (alia_engine_init(engine, "./models/qwen3.5-0.8B-bnb-nf4-offline", 4096) != 0) {
        printf("Init failed: %s\n", alia_last_error_message(engine));
        alia_engine_destroy(engine);
        return 1;
    }

    // Generate (blocking)
    AliaGenConfig cfg = alia_default_gen_config();
    cfg.max_new_tokens = 64;
    cfg.do_sample = 0;  // greedy

    char* response = alia_generate(engine, "Hello!", &cfg);
    if (response) {
        printf("%s\n", response);
        alia_free_string(response);
    }

    // Cleanup
    alia_engine_destroy(engine);
    return 0;
}
```

## API Reference

### Lifecycle

#### `alia_engine_create`

```c
AliaEngine* alia_engine_create(void);
```

Creates a new engine instance. Returns `NULL` on allocation failure. The engine is not yet initialized — call `alia_engine_init` before generation.

#### `alia_engine_init`

```c
int alia_engine_init(AliaEngine* engine, const char* model_dir, int max_seq_len);
```

Loads model weights and tokenizer from `model_dir`. `max_seq_len` sets the maximum context window length (e.g. 4096).

Returns `0` on success, non-zero on failure. On failure, call `alia_last_error_code` / `alia_last_error_message` for diagnostics.

The model directory must contain:
- `config.json` — model architecture configuration
- `tokenizer.json` (or `tokenizer_config.json` + vocab files) — tokenizer data
- `model.safetensors`, or `model.safetensors.index.json` together with all sharded `model-*.safetensors` files referenced by the index (both eager and lazy loaders read the index file when single-file `model.safetensors` is absent)

#### `alia_engine_destroy`

```c
void alia_engine_destroy(AliaEngine* engine);
```

Destroys the engine and frees all resources. Passing `NULL` is safe.

Destroy every `AliaTranscribeStream` derived from this engine first. Also wait
for or cancel, then destroy, every derived `AliaTTSStream`. Those handles retain
shared engine ownership, so worker process shutdown may otherwise be delayed
until the last stream handle is destroyed.

### Generation (Blocking)

#### `alia_generate`

```c
char* alia_generate(AliaEngine* engine, const char* prompt, const AliaGenConfig* config);
```

Generates a response for a single user message. Returns a newly allocated UTF-8 string. The caller must free it with `alia_free_string`. Returns `NULL` on error — check `alia_last_error_code` / `alia_last_error_message`.

`config` may be `NULL` to use defaults.

#### `alia_generate_messages`

```c
char* alia_generate_messages(AliaEngine* engine, const char* messages_json, const AliaGenConfig* config);
```

Generates a response from an OpenAI-style messages JSON. Same return/free semantics as `alia_generate`.

`messages_json` can be either a standard OpenAI-compatible JSON object with `"messages"` as the top-level key (which also allows passing generation/sampling parameters directly like `temperature`, `max_tokens` etc.), or a raw JSON array:

```json
{
  "messages": [
    {"role": "system", "content": "You are helpful."},
    {"role": "user",   "content": "Hello!"}
  ],
  "temperature": 0.7,
  "max_tokens": 128
}
```

Or backward-compatibly:

```json
[
  {"role": "system", "content": "You are helpful."},
  {"role": "user",   "content": "Hello!"}
]
```

Each message has a `role` (`"system"`, `"user"`, or `"assistant"`) and `content` (string or array of content parts). Content parts may include `text`, `image`, `audio`, and `video` types (including base64 encoded image Data URIs and input_audio payload, see README for details).

#### `alia_generate_chat_json`

```c
char* alia_generate_chat_json(AliaEngine* engine, const char* chat_request_json, const AliaGenConfig* config);
```

Generates from the same JSON shape as `alia_generate_messages`, then parses the assistant output into structured JSON. This API is intended for tool-calling and reasoning-aware callers that need more than raw assistant text.

The returned JSON has this shape:

```json
{
  "role": "assistant",
  "content": "final answer text",
  "reasoning_content": "optional hidden reasoning text",
  "tool_calls": [
    {
      "id": "call_0",
      "type": "function",
      "function": {
        "name": "search",
        "arguments": "{\"query\":\"cats\"}"
      }
    }
  ],
  "raw_text": "<think>...</think><tool_call>...</tool_call>",
  "finish_reason": "stop",
  "warnings": [],
  "metadata": {
    "template_name": "builtin:qwen3.5-fixed",
    "model_family": "qwen3.5-hybrid",
    "reasoning_budget_tokens": -1,
    "reasoning_budget_forced_close": false,
    "reasoning_budget_truncated": false,
    "tool_policy": "warn",
    "tool_choice": "auto"
  }
}
```

Alia only formats prompts and parses assistant tool calls. It does not execute tools. Callers should execute `tool_calls` externally, append tool results as `tool` messages, and call Alia again.

`finish_reason` is `"stop"` for EOS, `"length"` when `max_new_tokens` is
exhausted, `"loop_guard"` for repetitive decode early-stop, and `"tool_calls"`
when the structured result contains parsed tool calls. With `tool_policy` set
to `"strict"`, policy violations are returned as warnings and set
`finish_reason` to `"tool_policy"`.

The `metadata` object reports the selected chat template, model family,
effective reasoning budget, whether budget enforcement forced or attempted a
forced `</think>` close, and the effective tool policy/choice used for
validation.

Chat request JSON may include `reasoning_budget`, `thinking_budget`, or
`thinking_budget_tokens`. These fields are preferred for C API callers because
the legacy `AliaGenConfig` struct remains ABI-stable. It may also include
`tool_policy: "warn"` or `"strict"`; Alia still never executes tools in either
mode.

#### `alia_generate_chat_json_ex`

```c
char* alia_generate_chat_json_ex(AliaEngine* engine, const char* chat_request_json, const AliaGenConfigV2* config);
```

ABI-safe variant of `alia_generate_chat_json` that accepts `AliaGenConfigV2`.
Set `config->struct_size = sizeof(AliaGenConfigV2)` before calling. Passing
`NULL` uses defaults. Returned strings follow the same ownership rule and must
be freed with `alia_free_string`.

### Generation (Streaming)

#### `AliaChatStreamEventType`

```c
typedef enum AliaChatStreamEventType {
    ALIA_CHAT_STREAM_REASONING_DELTA = 0,
    ALIA_CHAT_STREAM_CONTENT_DELTA = 1,
    ALIA_CHAT_STREAM_TOOL_CALL_DELTA = 2,
    ALIA_CHAT_STREAM_WARNING = 3,
    ALIA_CHAT_STREAM_FINAL = 4
} AliaChatStreamEventType;
```

Structured chat streaming splits decoded assistant text into typed events:

- `ALIA_CHAT_STREAM_REASONING_DELTA` - text from `<think>...</think>`.
- `ALIA_CHAT_STREAM_CONTENT_DELTA` - visible assistant content.
- `ALIA_CHAT_STREAM_TOOL_CALL_DELTA` - a completed tool-call block with parsed call fields.
- `ALIA_CHAT_STREAM_WARNING` - warning event type for policy/parser warnings.
- `ALIA_CHAT_STREAM_FINAL` - final event with `finish_reason`, warnings, and canonical tool calls when present.

The current parser streams content/reasoning deltas as soon as marker boundaries
are safe, while tool-call deltas are emitted once the closing `</tool_call>` tag
arrives.

#### `AliaChatStreamEvent`

```c
typedef struct AliaChatStreamEvent {
    uint32_t struct_size;
    int type;
    const char* text;
    const char* tool_call_id;
    const char* tool_name;
    const char* arguments_delta;
    const char* finish_reason;
    const char* warnings_json;
    const char* tool_calls_json;
} AliaChatStreamEvent;
```

`struct_size` is set to `sizeof(AliaChatStreamEvent)` by Alia. String pointers
are UTF-8, may be `NULL` when the field is not present, and are valid only for
the duration of the callback. Copy any field that must outlive the callback.

`text` carries reasoning/content deltas and, for current tool-call events, the
completed Qwen-style `<tool_call>...</tool_call>` block. Tool-call events also
populate `tool_call_id`, `tool_name`, and `arguments_delta` when parsing
succeeds. `finish_reason`, `warnings_json`, and `tool_calls_json` are primarily
set on the final event; `warnings_json` is a JSON array string when present.
`tool_calls_json` is a JSON array string on final events when parsed tool calls
are present. Treat final events with `finish_reason == "tool_calls"` as the
handoff point: execute tools externally, append the assistant call and `tool`
results to `messages`, then start a second request. Alia does not execute tools
internally or keep the stream open while waiting for tool results.

#### `AliaChatStreamCallback`

```c
typedef int (*AliaChatStreamCallback)(
    const AliaChatStreamEvent* event,
    void* user_data
);
```

Return `0` to continue streaming. Return any non-zero value to abort generation;
the API returns `1` for this caller-requested abort.

#### `alia_generate_chat_json_stream_ex`

```c
int alia_generate_chat_json_stream_ex(
    AliaEngine* engine,
    const char* chat_request_json,
    const AliaGenConfigV2* config,
    AliaChatStreamCallback callback,
    void* user_data
);
```

Streams the same structured chat request shape accepted by
`alia_generate_chat_json_ex`, using `AliaGenConfigV2`. Set
`config->struct_size = sizeof(AliaGenConfigV2)` before passing a non-NULL
config.

Return codes:

- `0` - completed successfully.
- `1` - aborted because the callback returned non-zero.
- `-1` - invalid arguments, JSON/config error, or generation failure.

#### `alia_generate_stream`

```c
int alia_generate_stream(AliaEngine* engine, const char* prompt,
                         const AliaGenConfig* config,
                         AliaTokenCallback callback, void* user_data);
```

Generates with token-level streaming. The callback receives each token as a null-terminated UTF-8 string.

Returns:
- `0` — success
- `1` — aborted by callback (callback returned non-zero)
- `-1` — error

#### `alia_generate_messages_stream`

```c
int alia_generate_messages_stream(AliaEngine* engine, const char* messages_json,
                                  const AliaGenConfig* config,
                                  AliaTokenCallback callback, void* user_data);
```

Streaming version of `alia_generate_messages`. Same return values as `alia_generate_stream`.

#### `AliaTokenCallback`

```c
typedef int (*AliaTokenCallback)(const char* token_text, void* user_data);
```

- `token_text` — UTF-8 token string, valid only during the callback
- Return `0` to continue, non-zero to abort generation

### Audio Transcription (ASR)

#### `alia_transcribe`

```c
char* alia_transcribe(
    AliaEngine* engine,
    const char* wav_path,
    const AliaGenConfig* config,
    const char* forced_language,
    const char* system_prompt,
    float segment_sec,
    int past_text_conditioning,
    AliaTokenCallback token_callback,
    void* user_data,
    char** language_out
);
```

Transcribes an audio file (blocking). Supports WAV, MP3, FLAC, and other audio formats.
If the loaded model does not support ASR, ordinary v1 non-ASR models return `NULL` with `ALIA_ERR_RUNTIME` (6), while YOLO26 or the v2 legacy text adapter return `NULL` with `ALIA_ERR_MODEL_CAPABILITY` (7).

- `wav_path` — Path to the audio file (use an absolute path in split-layout hosts).
- `config` — Generation configuration (can be `NULL` for defaults).
- `forced_language` — Optional language name to force (e.g., `"Chinese"`, `"English"`). Set to `NULL` or `""` for auto-detection.
- `system_prompt` — Optional system prompt to guide/bias transcription (e.g., spelling/role bias). Can be `NULL`.
- `segment_sec` — Segment split duration in seconds. Set to `0.0` to disable segmentation and transcribe as a single chunk; negative or non-finite values are rejected (`ALIA_ERR_INVALID_ARGUMENT`).
- `past_text_conditioning` — `1` to enable past-text conditioning (uses previous transcript segment as historical context for next segment), `0` to disable.
- `token_callback` — Optional callback invoked after each decoded segment (may also deliver inter-segment space separators; note that offline `alia_transcribe` ignores the callback's return value and does not abort mid-transcription).
- `user_data` — Optional user-defined pointer passed back to `token_callback`.
- `language_out` — If not `NULL`, receives a newly allocated UTF-8 string containing the recognized/forced language name (e.g., `"Chinese"`, `"English"`). The caller **must** free this string with `alia_free_string()`.

Returns a newly allocated UTF-8 string containing the clean transcription text (stripped of control tags like `<asr_text>` and language prefixes). The caller **must** free the returned string with `alia_free_string()`. Returns `NULL` on error.

### Real-Time Streaming Input ASR (Online ASR)

Alia supports real-time streaming input ASR for live audio transcription (e.g., from a microphone). The user feeds mono 16kHz float PCM chunks, and Alia returns the incremental stable text and the temporary partial text (which updates as more audio is received).

#### `AliaTranscribeStream`

An opaque struct representing a real-time streaming ASR session.

#### `alia_transcribe_stream_create`

```c
AliaTranscribeStream* alia_transcribe_stream_create(
    AliaEngine* engine,
    const AliaGenConfig* config,
    const char* forced_language,
    const char* system_prompt
);
```

Creates a streaming ASR context. Returns `NULL` on error or if the loaded model does not support ASR.

- `engine` — Initialized engine handle.
- `config` — Generation configuration (can be `NULL` for defaults).
- `forced_language` — Optional language name to force (e.g., `"Chinese"`, `"English"`). Set to `NULL` or `""` for auto-detection.
- `system_prompt` — Optional system prompt to bias the stream transcription. Can be `NULL`.

#### `alia_transcribe_stream_feed`

```c
int alia_transcribe_stream_feed(
    AliaTranscribeStream* stream,
    const float* samples,
    int sample_count
);
```

Feeds raw PCM float 16kHz mono samples into the streaming ASR buffer.

- `stream` — Active stream context.
- `samples` — Array of float audio samples (16kHz, mono).
- `sample_count` — Number of float samples in the array.

Returns `0` (`ALIA_OK`) on success, non-zero on error.

#### `alia_transcribe_stream_get_text`

```c
int alia_transcribe_stream_get_text(
    AliaTranscribeStream* stream,
    char** out_stable,
    char** out_partial
);
```

Retrieves the current transcribed text.

- `stream` — Active stream context.
- `out_stable` — [out] Receives a newly allocated UTF-8 string containing the stable (finalized) transcription text. The caller **must** free this string with `alia_free_string()`. Can be `NULL`.
- `out_partial` — [out] Receives a newly allocated UTF-8 string containing the temporary (unstable) transcription text representing the latest active speech chunk. The caller **must** free this string with `alia_free_string()`. Can be `NULL`.

Returns `0` (`ALIA_OK`) on success, non-zero on error.

#### `alia_transcribe_stream_destroy`

```c
void alia_transcribe_stream_destroy(AliaTranscribeStream* stream);
```

Destroys the streaming ASR context and frees all associated memory. Passing `NULL` is safe.
The stream retains shared ownership of its proxy engine; destroy every ASR stream
before destroying its originating `AliaEngine` to avoid delaying worker shutdown.

### Text-to-Speech (TTS)

Alia supports Text-to-Speech (TTS) synthesis when loaded with a Qwen3-TTS model, with optional **zero-shot voice cloning**.

#### Quick Start: `alia_synthesize` (Recommended)

The simplest API — one call handles everything: tokenization, optional voice cloning, synthesis, and WAV file output. No manual memory management.

```c
// Default voice
alia_synthesize(engine, "Hello world!", NULL, NULL, NULL, NULL, NULL, "output.wav");

// Voice cloning from reference audio
alia_synthesize(engine, "你好世界", "./reference_speaker.wav", NULL, NULL, NULL, NULL, "cloned.wav");

// CustomVoice (named speaker)
alia_synthesize(engine, "Hello!", NULL, "vivian", NULL, NULL, NULL, "output.wav");

// VoiceDesign (style description)
alia_synthesize(engine, "Hello!", NULL, NULL, "A deep, warm voice", NULL, NULL, "output.wav");
```

#### `alia_synthesize`

```c
int alia_synthesize(
    AliaEngine* engine,
    const char* text,
    const char* reference_audio_path,   // NULL for default voice
    const char* speaker_name,         // NULL or named voice (e.g., "vivian", "ryan")
    const char* instruct_text,        // NULL or VoiceDesign style description
    const char* language,             // NULL/"auto" or language (chinese, english, japanese, korean)
    const AliaGenConfig* config,      // NULL for defaults
    const char* output_wav_path       // output WAV file (24kHz, mono, f32 PCM)
);
```

One-shot TTS synthesis: text + optional voice cloning/style → WAV file. Internally handles speaker embedding extraction (with automatic caching), tokenization, synthesis, and WAV writing in a single call. No `malloc`/`free` needed.

- `text` — UTF-8 text to synthesize.
- `reference_audio_path` — Optional reference audio (WAV/MP3/FLAC) for voice cloning. Pass `NULL` for default voice. Speaker embeddings are automatically cached in memory and on disk.
- `speaker_name` — Optional named speaker preset for CustomVoice (e.g., `"vivian"`, `"ryan"`). Pass `NULL` to use default or reference audio.
- `instruct_text` — Optional VoiceDesign style description (e.g., `"A deep, warm voice with a slow pace"`). Pass `NULL` if not using VoiceDesign.
- `language` — Optional language override (`"chinese"`, `"english"`, `"japanese"`, `"korean"`, `"auto"`). Pass `NULL` for auto-detection.
- `config` — Generation config (`NULL` for defaults).
- `output_wav_path` — Destination path for the output WAV file.

Returns `0` on success, non-zero on error. Note that on the TTS decode path, a repetition penalty equal to `1.0` is automatically raised to `1.1`.

#### `alia_synthesize_ex` & `alia_synthesize_stream_ex` (`AliaTTSOptions`)

For explicit In-Context Learning (ICL) voice cloning or voice-clone mode control, use the `_ex` variants with `AliaTTSOptions` initialized via `alia_tts_options_default()`:

```c
AliaTTSOptions opts = alia_tts_options_default();
opts.reference_text = "Reference audio transcript.";
opts.voice_clone_mode = ALIA_VOICE_CLONE_ICL; /* AUTO=0, ICL=1, XVECTOR_ONLY=2 */
int rc = alia_synthesize_ex(engine, "Hello!", ref_wav, NULL, NULL, "english",
                            NULL, &opts, out_wav);
```

- `ALIA_VOICE_CLONE_ICL` requires both `reference_audio_path` and non-empty `options->reference_text`.
- `alia_synthesize_stream_ex` accepts the same `const AliaTTSOptions* options` parameter alongside `callback` and `user_data`.

#### Low-Level APIs

For advanced use cases (custom audio post-processing, pre-tokenized input, separate embedding management):

| Function | Description |
|----------|-------------|
| `alia_extract_speaker_embedding` | Extract speaker embedding from reference audio |
| `alia_synthesize_text_to_wav` | Synthesize text → float PCM samples (caller frees with `alia_free_samples`) |
| `alia_synthesize_wav` | Synthesize pre-tokenized tokens → float PCM samples |
| `alia_decode_mimi_vocoder` | Decode discrete Mimi codes → float PCM samples |
| `alia_free_samples` | Free sample/embedding arrays |

#### Streaming TTS API

For real-time streaming speech synthesis with low-latency audio output.

`AliaTTSStream` is an opaque handle representing one asynchronous synthesis job.

##### `AliaAudioCallback`

```c
typedef void (*AliaAudioCallback)(const float* samples, int sample_count, void* user_data);
```

Callback invoked whenever a chunk of audio samples is ready. The `samples` pointer is valid only during the callback — copy the data if you need to keep it.

- `samples` — Float PCM audio samples (24kHz, mono).
- `sample_count` — Number of samples in this chunk.
- `user_data` — Opaque pointer passed through from the API call.

##### `alia_synthesize_stream`

```c
typedef struct AliaTTSStream AliaTTSStream;

AliaTTSStream* alia_synthesize_stream(
    AliaEngine* engine,
    const char* text,
    const char* reference_audio_path,
    const char* speaker_name,
    const char* instruct_text,
    const char* language,
    const AliaGenConfig* config,
    AliaAudioCallback callback,
    void* user_data
);
```

Starts asynchronous streaming TTS synthesis. Audio chunks are delivered via `callback` on a background thread as they become available. Internally, `alia_synthesize_stream` waits until the background request has been written (or exits early), so `callback` **may be invoked before `alia_synthesize_stream` returns the handle** — initialize all callback state and root managed delegates/objects before calling `alia_synthesize_stream`. Use `alia_stream_wait` from a non-callback thread to block until synthesis completes (calling `alia_stream_wait` from inside `callback` returns `ALIA_ERR_RUNTIME`).

Parameters match `alia_synthesize` with two additions:
- `callback` — Called for each audio chunk as it is generated. Must not be `NULL`.
- `user_data` — Opaque pointer passed to each callback invocation.

Returns a new stream handle when synthesis starts, or `NULL` on error. The caller
must eventually pass every returned handle to `alia_stream_destroy`.

##### `alia_stream_wait`

```c
int alia_stream_wait(AliaTTSStream* stream);
```

Blocks until that stream completes. Returns `0` on success, non-zero on error.
It is valid to destroy a stream without calling wait explicitly; destroy requests
cancellation and waits for the background operation to finish.

##### `alia_stream_destroy`

```c
void alia_stream_destroy(AliaTTSStream* stream);
```

Requests cancellation if synthesis is still in progress and frees the stream
handle. From a thread other than the stream's callback thread, it waits for the
background operation first. A reentrant call from the callback defers deletion
until that operation exits. Passing `NULL` is safe. This does not destroy the
`AliaEngine` handle. Destroy TTS streams before destroying their engine so worker
shutdown is deterministic.

#### Streaming Example

```c
#include "alia_api.h"
#include <stdio.h>

void audio_chunk(const float* samples, int count, void* user_data) {
    // Write PCM samples to audio device or file
    FILE* out = (FILE*)user_data;
    fwrite(samples, sizeof(float), count, out);
}

int main() {
    AliaEngine* engine = alia_engine_create();
    alia_engine_init(engine, "./models/Qwen3-TTS-12Hz-0.6B-CustomVoice", 4096);

    FILE* pcm_out = fopen("output.pcm", "wb");

    AliaTTSStream* stream = alia_synthesize_stream(engine,
        "Hello world!",        // text
        NULL,                  // reference_audio_path (default voice)
        "vivian",              // speaker_name (CustomVoice)
        NULL,                  // instruct_text
        NULL,                  // language (auto)
        NULL,                  // config (defaults)
        audio_chunk,           // callback
        pcm_out);              // user_data

    if (stream != NULL) {
        int rc = alia_stream_wait(stream); // block until done
        if (rc != 0) {
            fprintf(stderr, "Streaming TTS failed: %d\n", rc);
        }
        alia_stream_destroy(stream);
    }

    fclose(pcm_out);
    alia_engine_destroy(engine);
    return 0;
}
```

#### Reference Audio Requirements

| Requirement | Value |
|-------------|-------|
| **Format** | WAV, MP3, or FLAC |
| **Sample rate** | Any (auto-resampled to 24kHz) |
| **Channels** | Mono recommended (multi-channel is averaged) |
| **Duration** | ≥ 3 seconds of clear speech recommended |
| **Content** | Clean speech from the target speaker (minimal background noise) |
| **Encoding** | 16-bit PCM or 32-bit float |
| **Normalization** | [-1, 1] range, automatically handled |

#### `alia_extract_speaker_embedding`

```c
int alia_extract_speaker_embedding(
    AliaEngine* engine,
    const char* audio_path,
    float** out_embedding,
    int* out_embedding_dim
);
```

Extracts a speaker embedding from a reference audio file for TTS voice cloning. Uses the native C++ ECAPA-TDNN speaker encoder running on CPU — no Python or external dependencies required.

The engine must be initialized with a Qwen3-TTS model (the speaker encoder weights are loaded from the TTS model's `model.safetensors` file). The embedding dimension depends on the model: 1024 for 0.6B, 2048 for 1.7B.

- `engine` — Initialized engine handle (Qwen3-TTS model).
- `audio_path` — Path to the reference audio file (WAV, MP3, or FLAC).
- `out_embedding` — [out] Receives a newly allocated float array containing the speaker embedding. The caller **must** free this array with `alia_free_samples()`.
- `out_embedding_dim` — [out] Receives the dimension of the speaker embedding (1024 for 0.6B, 2048 for 1.7B).

Returns `0` (`ALIA_OK`) on success, non-zero on error.

#### `alia_synthesize_wav`

```c
int alia_synthesize_wav(
    AliaEngine* engine,
    const int* text_tokens,
    int text_tokens_len,
    const float* speaker_embedding,
    int speaker_embedding_len,
    const AliaGenConfig* config,
    float** out_samples,
    int* out_sample_count
);
```

Synthesizes raw audio samples from pre-tokenized text token IDs (blocking). Supports zero-shot voice cloning when `speaker_embedding` is provided.

Most users should prefer `alia_synthesize_text_to_wav()` for automatic tokenization.

- `engine` — Initialized engine handle.
- `text_tokens` — Array of text token IDs.
- `text_tokens_len` — Number of token IDs in the array.
- `speaker_embedding` — Optional float array of speaker clone embeddings. Pass the array returned by `alia_extract_speaker_embedding()`, or `NULL` for default voice.
- `speaker_embedding_len` — Length of speaker embedding array (1024 for 0.6B, 2048 for 1.7B, or `0` if `speaker_embedding` is `NULL`).
- `config` — Generation configuration (can be `NULL` for defaults). TTS auto-sets `repetition_penalty` to 1.1 if not explicitly configured to prevent autoregressive collapse.
- `out_samples` — [out] Receives a newly allocated array of float audio samples (24kHz PCM). The caller **must** free this array with `alia_free_samples()`.
- `out_sample_count` — [out] Receives the number of generated audio samples in `out_samples`.

Returns `0` (`ALIA_OK`) on success, non-zero on error.

#### `alia_synthesize_text_to_wav`

```c
int alia_synthesize_text_to_wav(
    AliaEngine* engine,
    const char* text,
    const float* speaker_embedding,
    int speaker_embedding_len,
    const AliaGenConfig* config,
    float** out_samples,
    int* out_sample_count
);
```

Synthesizes raw audio samples directly from a UTF-8 text string (blocking). The API automatically handles ChatML layout and tokenization. Supports zero-shot voice cloning.

- `engine` — Initialized engine handle.
- `text` — Null-terminated UTF-8 text prompt to synthesize.
- `speaker_embedding` — Optional float array of speaker clone embeddings (pass `NULL` for default voice). To clone a voice, pass the embedding from `alia_extract_speaker_embedding()`.
- `speaker_embedding_len` — Length of speaker embedding array (1024 for 0.6B, 2048 for 1.7B, or `0` if `speaker_embedding` is `NULL`).
- `config` — Generation configuration (can be `NULL` for defaults).
- `out_samples` — [out] Receives a newly allocated array of float audio samples (24000Hz PCM). The caller **must** free this array with `alia_free_samples()`.
- `out_sample_count` — [out] Receives the number of generated audio samples in `out_samples`.

Returns `0` (`ALIA_OK`) on success, non-zero on error.

#### `alia_free_samples`

```c
void alia_free_samples(float* samples);
```

Frees the float audio sample array returned by `alia_synthesize_wav`, `alia_decode_mimi_vocoder`, or `alia_extract_speaker_embedding`. Passing `NULL` is safe.

#### `alia_decode_mimi_vocoder`

```c
int alia_decode_mimi_vocoder(
    AliaEngine* engine,
    const int32_t* codes,
    int n_frames,
    float** out_samples,
    int* out_sample_count
);
```

Decodes discrete acoustic codes (shape `[n_frames, 16]`) back to raw audio samples using the Mimi Vocoder.

- `engine` — Initialized engine handle.
- `codes` — Flat array of discrete codes of shape `[n_frames, 16]`.
- `n_frames` — Number of audio frames.
- `out_samples` — [out] Receives a newly allocated array of decoded float audio samples. The caller **must** free this array with `alia_free_samples()`.
- `out_sample_count` — [out] Receives the number of decoded audio samples.

Returns `0` (`ALIA_OK`) on success, non-zero on error.

### Forced Alignment

Alia supports forced alignment (word-level timestamp alignment from audio + text) when loaded with a Qwen3-ForceAligner model.

#### `AliaAlignedWord`

```c
typedef struct {
    const char* text;    // UTF-8 word text
    int start_ms;        // start time in milliseconds
    int end_ms;          // end time in milliseconds
} AliaAlignedWord;
```

#### `alia_align`

```c
int alia_align(
    AliaEngine* engine,
    const float* audio_samples, int num_samples, int sample_rate,
    const char* text, const char* language,
    AliaAlignedWord** out_words, int* out_count
);
```

Runs forced alignment with built-in tokenization. Returns word-level timestamps.

- `audio_samples` — Mono float32 audio samples.
- `num_samples` — Number of audio samples.
- `sample_rate` — Audio sample rate in Hz (auto-resampled to 16kHz).
- `text` — UTF-8 transcript text to align.
- `language` — Language name (e.g., `"Chinese"`, `"English"`, `"Japanese"`, `"Korean"`). Controls CJK char-by-char vs space-delimited tokenization.
- `out_words` — [out] Receives array of `AliaAlignedWord` structs. Free with `alia_free_aligned_words`.
- `out_count` — [out] Number of aligned words.

Returns `0` on success, non-zero on error.

#### `alia_align_words`

```c
int alia_align_words(
    AliaEngine* engine,
    const float* audio_samples, int num_samples, int sample_rate,
    const char* const* words, int num_words,
    AliaAlignedWord** out_words, int* out_count
);
```

Runs forced alignment with **pre-tokenized** word list. Bypasses the built-in tokenizer — callers (e.g., Python) can use their own tokenizer (nagisa for Japanese, soynlp for Korean, etc.).

- `words` — Array of null-terminated UTF-8 word strings.
- `num_words` — Number of words in the array.
- Other parameters same as `alia_align`.

#### `alia_free_aligned_words`

```c
void alia_free_aligned_words(AliaAlignedWord* words, int count);
```

Frees the aligned word array returned by `alia_align` or `alia_align_words`. Passing `NULL` or `count=0` is safe.

#### ForceAligner Example (Python)

```python
class AliaAlignedWord(ctypes.Structure):
    _fields_ = [("text", ctypes.c_char_p), ("start_ms", ctypes.c_int), ("end_ms", ctypes.c_int)]

lib.alia_align.argtypes = [c_void_p, POINTER(c_float), c_int, c_int, c_char_p, c_char_p,
                            POINTER(POINTER(AliaAlignedWord)), POINTER(c_int)]
lib.alia_align.restype = c_int
lib.alia_free_aligned_words.argtypes = [POINTER(AliaAlignedWord), c_int]

# Single-shot alignment
engine = lib.alia_engine_create()
lib.alia_engine_init(engine, b"./models/Qwen3-ForcedAligner-0.6B-BNB-NF4", 512)

samples = (c_float * n)(*audio_data)
out_words = POINTER(AliaAlignedWord)()
out_count = c_int(0)
rc = lib.alia_align(engine, samples, n, 16000, b"hello world", b"English",
                     byref(out_words), byref(out_count))
if rc == 0:
    arr = ctypes.cast(out_words, POINTER(AliaAlignedWord * out_count.value)).contents
    for i in range(out_count.value):
        w = arr[i]
        print(f"{w.text.decode()} {w.start_ms}-{w.end_ms}ms")
    lib.alia_free_aligned_words(out_words, out_count.value)
```

### Memory Management

#### `alia_free_string`

```c
void alia_free_string(char* str);
```

Frees a string returned by `alia_generate` or `alia_generate_messages`. Passing `NULL` is safe.

### Configuration

#### `AliaGenConfig`

```c
typedef struct {
    int   max_new_tokens;       // default: 512
    float temperature;          // default: 0.6
    int   top_k;                // default: 20
    float top_p;                // default: 0.95
    float repetition_penalty;   // default: 1.0
    float presence_penalty;     // default: 0.0
    float frequency_penalty;    // default: 0.0
    int   do_sample;            // 0 = greedy, 1 = sampling
    int   decode_chunk_size;    // default: 12
    int   stream_chunk_size;    // default: 4
} AliaGenConfig;
```

#### `alia_default_gen_config`

```c
AliaGenConfig alia_default_gen_config(void);
```

Returns a config struct with sensible defaults. All fields can be overridden before passing to generation functions.

#### `AliaGenConfigV2`

```c
typedef struct {
    uint32_t struct_size;       // set to sizeof(AliaGenConfigV2)
    int   max_new_tokens;
    float temperature;
    int   top_k;
    float top_p;
    float repetition_penalty;
    float presence_penalty;
    float frequency_penalty;
    int   do_sample;
    int   decode_chunk_size;
    int   stream_chunk_size;
    int   thinking_budget_tokens; // -1 = disabled, 0 = no-think, >0 = budget
    uint64_t sampling_seed;
    int   use_fixed_seed;
    int   reserved[8];          // must be zero
} AliaGenConfigV2;
```

`AliaGenConfigV2` is append-safe: Alia reads only fields covered by
`struct_size`, so future fields can be added without changing old callers.

#### `alia_default_gen_config_v2`

```c
AliaGenConfigV2 alia_default_gen_config_v2(void);
```

Returns v2 defaults with `struct_size` initialized.

### Context Management

#### `alia_engine_reset_context`

```c
void alia_engine_reset_context(AliaEngine* engine);
```

Clears conversation history and KV cache. Use to start a fresh conversation without destroying/recreating the engine. Because the function returns `void`, check `alia_last_error_code(engine)` afterward to detect RPC or busy failures.

#### `alia_engine_context_length`

```c
int alia_engine_context_length(AliaEngine* engine);
```

Returns the current context length in tokens (prompt + generated). A return value of `0` may indicate an empty context, an uninitialized engine, an active stream, a `NULL` handle, or an RPC failure — check `alia_last_error_code(engine)` to disambiguate.

### Error Handling

#### `alia_last_error_code`

```c
int alia_last_error_code(AliaEngine* engine);
```

Returns the error code from the last API call on this engine. Returns `ALIA_ERR_INVALID_ARGUMENT` if engine is `NULL`.

#### `alia_last_error_message`

```c
const char* alia_last_error_message(AliaEngine* engine);
```

Returns a human-readable error message. The pointer is valid until the next API call on the same engine. Returns an empty string if engine is `NULL`.

### Error Codes

| Code | Constant | Description |
|------|----------|-------------|
| 0 | `ALIA_OK` | Success |
| 1 | `ALIA_ERR_INVALID_ARGUMENT` | Invalid argument (NULL pointer, etc.) |
| 2 | `ALIA_ERR_TEMPLATE` | Chat template rendering failed |
| 3 | `ALIA_ERR_JSON_PARSE` | JSON parse error |
| 4 | `ALIA_ERR_VISION_NOT_ENABLED` | Vision content in prompt but vision not enabled |
| 5 | `ALIA_ERR_CONTEXT_OVERFLOW` | Prompt exceeds context window |
| 6 | `ALIA_ERR_RUNTIME` | Generic runtime error |
| 7 | `ALIA_ERR_MODEL_CAPABILITY` | Operation unsupported by the loaded model (e.g., YOLO26 vs text/ASR/TTS, or media calls on v2 legacy text adapter) |

### Logging

#### `alia_set_log_callback`

```c
void alia_set_log_callback(AliaLogCallback callback, void* user_data);
```

Sets a global log callback. Pass `NULL` for `callback` to restore default stderr
logging. On Windows, worker log messages are delivered serially on a proxy-owned
dispatcher thread, not necessarily on the thread that made the API call. The
message pointer is valid only for the duration of the callback. Keep both the
callback and `user_data` alive until a later `alia_set_log_callback` call has
returned; when called outside the callback, replacement/unregistration waits for
an in-flight callback to finish. The callback must not let exceptions cross the
C ABI boundary.

#### `alia_set_log_level`

```c
void alia_set_log_level(int level);
```

Sets the minimum log level. Messages below this level are suppressed.

| Level | Description |
|-------|-------------|
| 0 | Debug |
| 1 | Info |
| 2 | Warning |
| 3 | Error |

#### `AliaLogCallback`

```c
typedef void (*AliaLogCallback)(int level, const char* message, void* user_data);
```

### Version

#### `alia_version`

```c
const char* alia_version(void);
```

Returns the library version string (currently `"0.3.0"`, matching `VERSION.txt`). The pointer is static and must not be freed.

## Language Bindings

### Python (ctypes)

```python
import ctypes, json, os

os.environ["ALIA_RUNTIME_DLL_DIR"] = "alia_runtime"
lib = ctypes.CDLL(r".\AliaShared.dll")

# Define AliaGenConfig
class AliaGenConfig(ctypes.Structure):
    _fields_ = [
        ("max_new_tokens", ctypes.c_int),
        ("temperature", ctypes.c_float),
        ("top_k", ctypes.c_int),
        ("top_p", ctypes.c_float),
        ("repetition_penalty", ctypes.c_float),
        ("presence_penalty", ctypes.c_float),
        ("frequency_penalty", ctypes.c_float),
        ("do_sample", ctypes.c_int),
        ("decode_chunk_size", ctypes.c_int),
        ("stream_chunk_size", ctypes.c_int),
    ]

class AliaGenConfigV2(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("max_new_tokens", ctypes.c_int),
        ("temperature", ctypes.c_float),
        ("top_k", ctypes.c_int),
        ("top_p", ctypes.c_float),
        ("repetition_penalty", ctypes.c_float),
        ("presence_penalty", ctypes.c_float),
        ("frequency_penalty", ctypes.c_float),
        ("do_sample", ctypes.c_int),
        ("decode_chunk_size", ctypes.c_int),
        ("stream_chunk_size", ctypes.c_int),
        ("thinking_budget_tokens", ctypes.c_int),
        ("sampling_seed", ctypes.c_uint64),
        ("use_fixed_seed", ctypes.c_int),
        ("reserved", ctypes.c_int * 8),
    ]

# Bind functions
TokenCallback = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p)
# For an optional NULL token callback, pass TokenCallback(), not None.
# Python 3.13 rejects None when argtypes contains a CFUNCTYPE.
lib.alia_engine_create.restype = ctypes.c_void_p
lib.alia_engine_init.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
lib.alia_engine_init.restype = ctypes.c_int
lib.alia_generate.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(AliaGenConfig)]
lib.alia_generate.restype = ctypes.c_void_p
lib.alia_default_gen_config.argtypes = []
lib.alia_default_gen_config.restype = AliaGenConfig
lib.alia_default_gen_config_v2.argtypes = []
lib.alia_default_gen_config_v2.restype = AliaGenConfigV2
lib.alia_generate_chat_json_ex.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(AliaGenConfigV2)]
lib.alia_generate_chat_json_ex.restype = ctypes.c_void_p
lib.alia_transcribe.argtypes = [
    ctypes.c_void_p,          # engine
    ctypes.c_char_p,          # wav_path
    ctypes.POINTER(AliaGenConfig), # config
    ctypes.c_char_p,          # forced_language
    ctypes.c_char_p,          # system_prompt
    ctypes.c_float,           # segment_sec
    ctypes.c_int,             # past_text_conditioning
    TokenCallback,            # token_callback
    ctypes.c_void_p,          # user_data
    ctypes.POINTER(ctypes.c_char_p) # language_out
]
lib.alia_transcribe.restype = ctypes.c_void_p
lib.alia_transcribe_stream_create.argtypes = [ctypes.c_void_p, ctypes.POINTER(AliaGenConfig), ctypes.c_char_p, ctypes.c_char_p]
lib.alia_transcribe_stream_create.restype = ctypes.c_void_p
lib.alia_transcribe_stream_feed.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int]
lib.alia_transcribe_stream_feed.restype = ctypes.c_int
lib.alia_transcribe_stream_get_text.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_char_p)]
lib.alia_transcribe_stream_get_text.restype = ctypes.c_int
lib.alia_transcribe_stream_destroy.argtypes = [ctypes.c_void_p]
lib.alia_transcribe_stream_destroy.restype = None
lib.alia_free_string.argtypes = [ctypes.c_void_p]
lib.alia_free_string.restype = None
lib.alia_engine_destroy.argtypes = [ctypes.c_void_p]
lib.alia_engine_destroy.restype = None

# TTS (simplified)
lib.alia_synthesize.argtypes = [
    ctypes.c_void_p,          # engine
    ctypes.c_char_p,          # text
    ctypes.c_char_p,          # reference_audio_path
    ctypes.c_char_p,          # speaker_name
    ctypes.c_char_p,          # instruct_text
    ctypes.c_char_p,          # language
    ctypes.POINTER(AliaGenConfig), # config
    ctypes.c_char_p,          # output_wav_path
]
lib.alia_synthesize.restype = ctypes.c_int

# TTS streaming
AliaAudioCallback = ctypes.CFUNCTYPE(None, ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_void_p)
lib.alia_synthesize_stream.argtypes = [
    ctypes.c_void_p,          # engine
    ctypes.c_char_p,          # text
    ctypes.c_char_p,          # reference_audio_path
    ctypes.c_char_p,          # speaker_name
    ctypes.c_char_p,          # instruct_text
    ctypes.c_char_p,          # language
    ctypes.POINTER(AliaGenConfig), # config
    AliaAudioCallback,        # callback
    ctypes.c_void_p,          # user_data
]
lib.alia_synthesize_stream.restype = ctypes.c_void_p  # AliaTTSStream*
lib.alia_stream_wait.argtypes = [ctypes.c_void_p]     # AliaTTSStream*
lib.alia_stream_wait.restype = ctypes.c_int
lib.alia_stream_destroy.argtypes = [ctypes.c_void_p]  # AliaTTSStream*
lib.alia_stream_destroy.restype = None

# TTS (low-level)
lib.alia_extract_speaker_embedding.argtypes = [
    ctypes.c_void_p,          # engine
    ctypes.c_char_p,          # audio_path
    ctypes.POINTER(ctypes.POINTER(ctypes.c_float)), # out_embedding
    ctypes.POINTER(ctypes.c_int)     # out_embedding_dim
]
lib.alia_extract_speaker_embedding.restype = ctypes.c_int
lib.alia_synthesize_wav.argtypes = [
    ctypes.c_void_p,          # engine
    ctypes.POINTER(ctypes.c_int),    # text_tokens
    ctypes.c_int,             # text_tokens_len
    ctypes.POINTER(ctypes.c_float),  # speaker_embedding
    ctypes.c_int,             # speaker_embedding_len
    ctypes.POINTER(AliaGenConfig), # config
    ctypes.POINTER(ctypes.POINTER(ctypes.c_float)), # out_samples
    ctypes.POINTER(ctypes.c_int)     # out_sample_count
]
lib.alia_synthesize_wav.restype = ctypes.c_int
lib.alia_free_samples.argtypes = [ctypes.POINTER(ctypes.c_float)]
lib.alia_free_samples.restype = None
lib.alia_decode_mimi_vocoder.argtypes = [
    ctypes.c_void_p,          # engine
    ctypes.POINTER(ctypes.c_int32), # codes
    ctypes.c_int,             # n_frames
    ctypes.POINTER(ctypes.POINTER(ctypes.c_float)), # out_samples
    ctypes.POINTER(ctypes.c_int)     # out_sample_count
]
lib.alia_decode_mimi_vocoder.restype = ctypes.c_int

# ForceAligner
class AliaAlignedWord(ctypes.Structure):
    _fields_ = [("text", ctypes.c_char_p), ("start_ms", ctypes.c_int), ("end_ms", ctypes.c_int)]

lib.alia_align.argtypes = [
    ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
    ctypes.c_char_p, ctypes.c_char_p,
    ctypes.POINTER(ctypes.POINTER(AliaAlignedWord)), ctypes.POINTER(ctypes.c_int)
]
lib.alia_align.restype = ctypes.c_int
lib.alia_align_words.argtypes = [
    ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_char_p), ctypes.c_int,
    ctypes.POINTER(ctypes.POINTER(AliaAlignedWord)), ctypes.POINTER(ctypes.c_int)
]
lib.alia_align_words.restype = ctypes.c_int
lib.alia_free_aligned_words.argtypes = [ctypes.POINTER(AliaAlignedWord), ctypes.c_int]
lib.alia_free_aligned_words.restype = None

# Use
engine = lib.alia_engine_create()
lib.alia_engine_init(engine, b"./models/qwen3.5-0.8B-bnb-nf4-offline", 4096)

cfg = lib.alia_default_gen_config()
cfg.max_new_tokens = 32
cfg.do_sample = 0

result = lib.alia_generate(engine, b"Hello!", ctypes.byref(cfg))
if result:
    print(ctypes.string_at(result).decode())
    lib.alia_free_string(result)

lib.alia_engine_destroy(engine)
```

##### ASR Without a Token Callback (Python)

When `TokenCallback` appears in `argtypes`, Python 3.13 does not accept `None`
for that argument. Construct a typed null function pointer with
`TokenCallback()` instead:

```python
# engine must already be initialized with an ASR model
cfg = lib.alia_default_gen_config()
language_out = ctypes.c_char_p()
transcript = lib.alia_transcribe(
    engine,
    b"input.wav",
    ctypes.byref(cfg),
    None,                 # forced_language: auto-detect
    None,                 # system_prompt
    0.0,                  # segment_sec
    0,                    # past_text_conditioning
    TokenCallback(),      # typed NULL: no token callback
    None,                 # user_data
    ctypes.byref(language_out),
)
if transcript:
    lib.alia_free_string(transcript)
if language_out.value:
    lib.alia_free_string(ctypes.cast(language_out, ctypes.c_void_p))
```

##### TTS Voice Cloning (Python)

```python
# 1. Init engine
engine = lib.alia_engine_create()
lib.alia_engine_init(engine, b"./models/Qwen3-TTS-12Hz-0.6B-Base", 4096)

# 2. One-shot synthesis with voice cloning
cfg = lib.alia_default_gen_config()
rc = lib.alia_synthesize(engine,
    b"Hello world!",                     # text
    b"./reference_speaker.wav",          # reference_audio_path (NULL for default)
    None,                                # speaker_name (NULL for none)
    None,                                # instruct_text (NULL for none)
    None,                                # language (NULL for auto)
    ctypes.byref(cfg),                   # config
    b"output.wav")                       # output_wav_path
if rc != 0:
    raise RuntimeError(f"TTS failed: {rc}")

# 3. Done — output.wav is ready
lib.alia_engine_destroy(engine)
```

##### Streaming TTS (Python)

```python
pcm_data = bytearray()

@AliaAudioCallback
def on_audio(samples_ptr, sample_count, user_data):
    # Accumulate PCM samples
    pcm_data.extend(ctypes.string_at(
        samples_ptr, sample_count * ctypes.sizeof(ctypes.c_float)))

# Start streaming synthesis
engine = lib.alia_engine_create()
lib.alia_engine_init(engine, b"./models/Qwen3-TTS-12Hz-0.6B-CustomVoice", 4096)

stream = lib.alia_synthesize_stream(engine,
    b"Hello world!",       # text
    None,                  # reference_audio_path
    b"vivian",             # speaker_name (CustomVoice)
    None,                  # instruct_text
    None,                  # language
    None,                  # config
    on_audio,              # callback
    None)                  # user_data
if stream:
    rc = lib.alia_stream_wait(stream)   # block until complete
    lib.alia_stream_destroy(stream)
    if rc != 0:
        raise RuntimeError(f"Streaming TTS failed: {rc}")

lib.alia_engine_destroy(engine)
```

See `test_api.py` in the repository root for a complete Python test script.

### C# (P/Invoke)

```csharp
using System;
using System.Runtime.InteropServices;

[StructLayout(LayoutKind.Sequential)]
struct AliaGenConfig {
    public int max_new_tokens;
    public float temperature;
    public int top_k;
    public float top_p;
    public float repetition_penalty;
    public float presence_penalty;
    public float frequency_penalty;
    public int do_sample;
    public int decode_chunk_size;
    public int stream_chunk_size;
}

// All Alia C API strings are UTF-8 (LPUTF8Str on .NET Core / .NET 5+);
// always declare CallingConvention.Cdecl explicitly.
class Alia {
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    delegate int AliaTokenCallback(IntPtr tokenText, IntPtr userData);
    [DllImport("AliaShared.dll", CallingConvention = CallingConvention.Cdecl)] static extern IntPtr alia_engine_create();
    [DllImport("AliaShared.dll", CallingConvention = CallingConvention.Cdecl)] static extern int alia_engine_init(IntPtr e, [MarshalAs(UnmanagedType.LPUTF8Str)] string dir, int maxSeq);
    [DllImport("AliaShared.dll", CallingConvention = CallingConvention.Cdecl)] static extern IntPtr alia_generate(IntPtr e, [MarshalAs(UnmanagedType.LPUTF8Str)] string prompt, ref AliaGenConfig cfg);
    [DllImport("AliaShared.dll", CallingConvention = CallingConvention.Cdecl)] static extern IntPtr alia_transcribe(
        IntPtr e,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string wavPath,
        ref AliaGenConfig cfg,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string forcedLang,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string systemPrompt,
        float segmentSec,
        int pastTextConditioning,
        AliaTokenCallback tokenCallback,
        IntPtr userData,
        out IntPtr langOut
    );
    [DllImport("AliaShared.dll", CallingConvention = CallingConvention.Cdecl)] static extern IntPtr alia_transcribe_stream_create(IntPtr e, ref AliaGenConfig cfg, [MarshalAs(UnmanagedType.LPUTF8Str)] string forcedLang, [MarshalAs(UnmanagedType.LPUTF8Str)] string systemPrompt);
    [DllImport("AliaShared.dll", CallingConvention = CallingConvention.Cdecl)] static extern int alia_transcribe_stream_feed(IntPtr s, float[] samples, int sampleCount);
    [DllImport("AliaShared.dll", CallingConvention = CallingConvention.Cdecl)] static extern int alia_transcribe_stream_get_text(IntPtr s, out IntPtr stableOut, out IntPtr partialOut);
    [DllImport("AliaShared.dll", CallingConvention = CallingConvention.Cdecl)] static extern void alia_transcribe_stream_destroy(IntPtr s);
    [DllImport("AliaShared.dll", CallingConvention = CallingConvention.Cdecl)] static extern void alia_free_string(IntPtr s);
    [DllImport("AliaShared.dll", CallingConvention = CallingConvention.Cdecl)] static extern void alia_engine_destroy(IntPtr e);

    // TTS APIs
    [DllImport("AliaShared.dll", CallingConvention = CallingConvention.Cdecl)] static extern int alia_synthesize(IntPtr e, [MarshalAs(UnmanagedType.LPUTF8Str)] string text, [MarshalAs(UnmanagedType.LPUTF8Str)] string speakerAudioPath, [MarshalAs(UnmanagedType.LPUTF8Str)] string speakerName, [MarshalAs(UnmanagedType.LPUTF8Str)] string instructText, [MarshalAs(UnmanagedType.LPUTF8Str)] string language, ref AliaGenConfig cfg, [MarshalAs(UnmanagedType.LPUTF8Str)] string outputWavPath);
    [DllImport("AliaShared.dll", CallingConvention = CallingConvention.Cdecl)] static extern int alia_extract_speaker_embedding(IntPtr e, [MarshalAs(UnmanagedType.LPUTF8Str)] string audioPath, out IntPtr outEmbedding, out int outEmbeddingDim);
    [DllImport("AliaShared.dll", CallingConvention = CallingConvention.Cdecl)] static extern int alia_synthesize_wav(IntPtr e, int[] textTokens, int textTokensLen, float[] speakerEmbedding, int speakerEmbeddingLen, ref AliaGenConfig cfg, out IntPtr outSamples, out int outSampleCount);
    [DllImport("AliaShared.dll", CallingConvention = CallingConvention.Cdecl)] static extern void alia_free_samples(IntPtr samples);
    [DllImport("AliaShared.dll", CallingConvention = CallingConvention.Cdecl)] static extern int alia_decode_mimi_vocoder(IntPtr e, int[] codes, int nFrames, out IntPtr outSamples, out int outSampleCount);

    // ForceAligner (for alia_align_words, marshal each word manually to UTF-8 IntPtr[] and free after the call)
    [StructLayout(LayoutKind.Sequential)] struct AliaAlignedWord { public IntPtr text; public int start_ms; public int end_ms; }
    [DllImport("AliaShared.dll", CallingConvention = CallingConvention.Cdecl)] static extern int alia_align(IntPtr e, float[] samples, int n, int sr, [MarshalAs(UnmanagedType.LPUTF8Str)] string text, [MarshalAs(UnmanagedType.LPUTF8Str)] string lang, out IntPtr outWords, out int outCount);
    [DllImport("AliaShared.dll", CallingConvention = CallingConvention.Cdecl)] static extern int alia_align_words(IntPtr e, float[] samples, int n, int sr, IntPtr[] utf8Words, int nWords, out IntPtr outWords, out int outCount);
    [DllImport("AliaShared.dll", CallingConvention = CallingConvention.Cdecl)] static extern void alia_free_aligned_words(IntPtr words, int count);

    // TTS Streaming
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    delegate void AliaAudioCallback(IntPtr samples, int sampleCount, IntPtr userData);
    [DllImport("AliaShared.dll", CallingConvention = CallingConvention.Cdecl)] static extern IntPtr alia_synthesize_stream(IntPtr e, [MarshalAs(UnmanagedType.LPUTF8Str)] string text, [MarshalAs(UnmanagedType.LPUTF8Str)] string speakerAudioPath, [MarshalAs(UnmanagedType.LPUTF8Str)] string speakerName, [MarshalAs(UnmanagedType.LPUTF8Str)] string instructText, [MarshalAs(UnmanagedType.LPUTF8Str)] string language, ref AliaGenConfig cfg, AliaAudioCallback callback, IntPtr userData);
    [DllImport("AliaShared.dll", CallingConvention = CallingConvention.Cdecl)] static extern int alia_stream_wait(IntPtr stream);
    [DllImport("AliaShared.dll", CallingConvention = CallingConvention.Cdecl)] static extern void alia_stream_destroy(IntPtr stream);

    static int RunStreamingTts(
        IntPtr engine,
        ref AliaGenConfig cfg,
        Action<IntPtr, int> consumeAudio
    ) {
        GCHandle userDataHandle = GCHandle.Alloc(consumeAudio);
        AliaAudioCallback callback = (samples, count, userData) => {
            var consume = (Action<IntPtr, int>)GCHandle.FromIntPtr(userData).Target;
            try {
                consume(samples, count);
            }
            catch {
                // Record/report the error; never throw through the native callback.
            }
        };
        IntPtr stream = IntPtr.Zero;
        try {
            stream = alia_synthesize_stream(
                engine, "Hello world!", null, null, null, null,
                ref cfg, callback, GCHandle.ToIntPtr(userDataHandle));
            if (stream == IntPtr.Zero) return -1;
            return alia_stream_wait(stream);
        }
        finally {
            try {
                if (stream != IntPtr.Zero) alia_stream_destroy(stream);
            }
            finally {
                GC.KeepAlive(callback); // keep the delegate rooted through destroy
                if (userDataHandle.IsAllocated) userDataHandle.Free();
            }
        }
    }
    // ... etc
}
```

Native code does not create a managed strong reference to an
`AliaAudioCallback` delegate or to an object represented by `userData`. Keep both
alive until `alia_stream_wait` has returned and `alia_stream_destroy` has
completed. The example keeps the delegate in a local variable and places
`GC.KeepAlive(callback)` after destroy; it roots managed state with `GCHandle`
and frees that handle only after destroy. Apply the same lifetime rule when
destroy cancels a stream instead of waiting for normal completion.

### Rust (FFI)

```rust
use std::ffi::{c_char, c_int, c_void};

#[repr(C)]
struct AliaGenConfig { /* ... same fields ... */ }

#[repr(C)]
struct AliaAlignedWord {
    text: *const c_char,
    start_ms: c_int,
    end_ms: c_int,
}

#[repr(C)]
struct AliaTTSStream {
    _private: [u8; 0],
}

type AliaTokenCallback = Option<unsafe extern "C" fn(
    token_text: *const c_char,
    user_data: *mut c_void,
) -> c_int>;

type AliaAudioCallback = unsafe extern "C" fn(
    samples: *const f32,
    sample_count: c_int,
    user_data: *mut c_void,
);

extern "C" {
    fn alia_engine_create() -> *mut c_void;
    fn alia_engine_init(engine: *mut c_void, model_dir: *const c_char, max_seq: c_int) -> c_int;
    fn alia_generate(engine: *mut c_void, prompt: *const c_char, config: *const AliaGenConfig) -> *mut c_char;
    fn alia_transcribe(
        engine: *mut c_void,
        wav_path: *const c_char,
        config: *const AliaGenConfig,
        forced_language: *const c_char,
        system_prompt: *const c_char,
        segment_sec: f32,
        past_text_conditioning: c_int,
        token_callback: AliaTokenCallback,
        user_data: *mut c_void,
        language_out: *mut *mut c_char,
    ) -> *mut c_char;
    fn alia_transcribe_stream_create(
        engine: *mut c_void,
        config: *const AliaGenConfig,
        forced_language: *const c_char,
        system_prompt: *const c_char,
    ) -> *mut c_void;
    fn alia_transcribe_stream_feed(stream: *mut c_void, samples: *const f32, sample_count: c_int) -> c_int;
    fn alia_transcribe_stream_get_text(stream: *mut c_void, out_stable: *mut *mut c_char, out_partial: *mut *mut c_char) -> c_int;
    fn alia_transcribe_stream_destroy(stream: *mut c_void);
    fn alia_free_string(s: *mut c_char);
    fn alia_engine_destroy(engine: *mut c_void);

    // TTS APIs
    fn alia_synthesize(
        engine: *mut c_void,
        text: *const c_char,
        reference_audio_path: *const c_char,
        speaker_name: *const c_char,
        instruct_text: *const c_char,
        language: *const c_char,
        config: *const AliaGenConfig,
        output_wav_path: *const c_char,
    ) -> c_int;
    fn alia_extract_speaker_embedding(
        engine: *mut c_void,
        audio_path: *const c_char,
        out_embedding: *mut *mut f32,
        out_embedding_dim: *mut c_int,
    ) -> c_int;
    fn alia_synthesize_wav(
        engine: *mut c_void,
        text_tokens: *const c_int,
        text_tokens_len: c_int,
        speaker_embedding: *const f32,
        speaker_embedding_len: c_int,
        config: *const AliaGenConfig,
        out_samples: *mut *mut f32,
        out_sample_count: *mut c_int,
    ) -> c_int;
    fn alia_free_samples(samples: *mut f32);
    fn alia_decode_mimi_vocoder(
        engine: *mut c_void,
        codes: *const i32,
        n_frames: c_int,
        out_samples: *mut *mut f32,
        out_sample_count: *mut c_int,
    ) -> c_int;

    // ForceAligner
    fn alia_align(
        engine: *mut c_void,
        audio_samples: *const f32,
        num_samples: c_int,
        sample_rate: c_int,
        text: *const c_char,
        language: *const c_char,
        out_words: *mut *mut AliaAlignedWord,
        out_count: *mut c_int,
    ) -> c_int;
    fn alia_align_words(
        engine: *mut c_void,
        audio_samples: *const f32,
        num_samples: c_int,
        sample_rate: c_int,
        words: *const *const c_char,
        num_words: c_int,
        out_words: *mut *mut AliaAlignedWord,
        out_count: *mut c_int,
    ) -> c_int;
    fn alia_free_aligned_words(words: *mut AliaAlignedWord, count: c_int);

    // TTS Streaming
    fn alia_synthesize_stream(
        engine: *mut c_void,
        text: *const c_char,
        reference_audio_path: *const c_char,
        speaker_name: *const c_char,
        instruct_text: *const c_char,
        language: *const c_char,
        config: *const AliaGenConfig,
        callback: AliaAudioCallback,
        user_data: *mut c_void,
    ) -> *mut AliaTTSStream;
    fn alia_stream_wait(stream: *mut AliaTTSStream) -> c_int;
    fn alia_stream_destroy(stream: *mut AliaTTSStream);
}
```

## Thread Safety

AliaEngine instances are **not thread-safe**. Each thread should create its own engine, or external synchronization must be provided. Multiple engines can operate independently in parallel.
