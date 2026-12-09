#include "alia_api.h"
#include "api/alia_internal.hpp"
#include "engine/Engine.hpp"
#include "chat/ChatJson.hpp"
#include "profile/Profiling.hpp"
#include "AudioPreprocessor.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <functional>
#include <limits>
#include <mutex>
#include <string>
#include <thread>

// ============================================================
// Version
// ============================================================
#ifdef ALIA_VERSION
static const char* ALIA_VERSION_STRING = ALIA_VERSION;
#else
static const char* ALIA_VERSION_STRING = "0.3.0";
#endif

// ============================================================
// Opaque handle wraps InferenceEngine
// ============================================================
struct AliaEngine {
    InferenceEngine engine;
};

// ============================================================
// Helper: Convert C config to C++ config
// ============================================================
static GenerationConfig to_cpp_config(const AliaGenConfig* c_config) {
    GenerationConfig cfg;
    if (!c_config) return cfg;

    cfg.max_new_tokens     = c_config->max_new_tokens;
    cfg.temperature        = c_config->temperature;
    cfg.top_k              = c_config->top_k;
    cfg.top_p              = c_config->top_p;
    cfg.repetition_penalty = c_config->repetition_penalty;
    cfg.presence_penalty   = c_config->presence_penalty;
    cfg.frequency_penalty  = c_config->frequency_penalty;
    cfg.do_sample          = (c_config->do_sample != 0);
    cfg.decode_chunk_size  = c_config->decode_chunk_size;
    cfg.stream_chunk_size  = c_config->stream_chunk_size;
    return cfg;
}

static bool v2_has_field(const AliaGenConfigV2* c_config, size_t offset, size_t size) {
    return c_config &&
           c_config->struct_size >= offset + size;
}

#define ALIA_V2_HAS_FIELD(config, field) \
    v2_has_field((config), offsetof(AliaGenConfigV2, field), sizeof((config)->field))

static GenerationConfig to_cpp_config_v2(const AliaGenConfigV2* c_config) {
    GenerationConfig cfg;
    if (!c_config) return cfg;

    if (ALIA_V2_HAS_FIELD(c_config, max_new_tokens)) {
        cfg.max_new_tokens = c_config->max_new_tokens;
    }
    if (ALIA_V2_HAS_FIELD(c_config, temperature)) {
        cfg.temperature = c_config->temperature;
    }
    if (ALIA_V2_HAS_FIELD(c_config, top_k)) {
        cfg.top_k = c_config->top_k;
    }
    if (ALIA_V2_HAS_FIELD(c_config, top_p)) {
        cfg.top_p = c_config->top_p;
    }
    if (ALIA_V2_HAS_FIELD(c_config, repetition_penalty)) {
        cfg.repetition_penalty = c_config->repetition_penalty;
    }
    if (ALIA_V2_HAS_FIELD(c_config, presence_penalty)) {
        cfg.presence_penalty = c_config->presence_penalty;
    }
    if (ALIA_V2_HAS_FIELD(c_config, frequency_penalty)) {
        cfg.frequency_penalty = c_config->frequency_penalty;
    }
    if (ALIA_V2_HAS_FIELD(c_config, do_sample)) {
        cfg.do_sample = (c_config->do_sample != 0);
    }
    if (ALIA_V2_HAS_FIELD(c_config, decode_chunk_size)) {
        cfg.decode_chunk_size = c_config->decode_chunk_size;
    }
    if (ALIA_V2_HAS_FIELD(c_config, stream_chunk_size)) {
        cfg.stream_chunk_size = c_config->stream_chunk_size;
    }
    if (ALIA_V2_HAS_FIELD(c_config, thinking_budget_tokens)) {
        cfg.thinking_budget_tokens = std::max(-1, c_config->thinking_budget_tokens);
    }
    if (ALIA_V2_HAS_FIELD(c_config, sampling_seed)) {
        cfg.sampling_seed = c_config->sampling_seed;
    }
    if (ALIA_V2_HAS_FIELD(c_config, use_fixed_seed)) {
        cfg.use_fixed_seed = (c_config->use_fixed_seed != 0);
    }
    return cfg;
}

#undef ALIA_V2_HAS_FIELD

static char* copy_string_result(const std::string& result) {
    char* out = static_cast<char*>(malloc(result.size() + 1));
    if (!out) return nullptr;
    memcpy(out, result.c_str(), result.size() + 1);
    return out;
}

static int to_c_error_code(EngineErrorCode code) {
    switch (code) {
        case EngineErrorCode::Ok: return ALIA_OK;
        case EngineErrorCode::InvalidArgument: return ALIA_ERR_INVALID_ARGUMENT;
        case EngineErrorCode::TemplateError: return ALIA_ERR_TEMPLATE;
        case EngineErrorCode::JsonParseError: return ALIA_ERR_JSON_PARSE;
        case EngineErrorCode::VisionNotEnabled: return ALIA_ERR_VISION_NOT_ENABLED;
        case EngineErrorCode::ContextOverflow: return ALIA_ERR_CONTEXT_OVERFLOW;
        case EngineErrorCode::ModelCapability: return ALIA_ERR_MODEL_CAPABILITY;
        default: return ALIA_ERR_RUNTIME;
    }
}

static int to_c_chat_stream_event_type(alia::chat::StructuredStreamEventType type) {
    switch (type) {
        case alia::chat::StructuredStreamEventType::ReasoningDelta:
            return ALIA_CHAT_STREAM_REASONING_DELTA;
        case alia::chat::StructuredStreamEventType::ContentDelta:
            return ALIA_CHAT_STREAM_CONTENT_DELTA;
        case alia::chat::StructuredStreamEventType::ToolCallDelta:
            return ALIA_CHAT_STREAM_TOOL_CALL_DELTA;
        case alia::chat::StructuredStreamEventType::Warning:
            return ALIA_CHAT_STREAM_WARNING;
        case alia::chat::StructuredStreamEventType::Final:
            return ALIA_CHAT_STREAM_FINAL;
    }
    return ALIA_CHAT_STREAM_CONTENT_DELTA;
}

static int run_streaming_call(AliaEngine* engine,
                              AliaTokenCallback callback,
                              void* user_data,
                              const std::function<void(bool&)>& invoke) {
    if (!engine || !callback) return -1;
    try {
        bool aborted = false;
        invoke(aborted);
        if (engine->engine.last_error_code() != EngineErrorCode::Ok) {
            return -1;
        }
        return aborted ? 1 : 0;
    } catch (const std::exception& e) {
        ALIA_LOG_ERROR("[C-API] Stream generate failed: %s", e.what());
        return -1;
    } catch (...) {
        ALIA_LOG_ERROR("[C-API] Stream generate failed: unknown exception");
        return -1;
    }
}

// ============================================================
// API Implementation
// ============================================================

ALIA_API const char* alia_version(void) {
    return ALIA_VERSION_STRING;
}

ALIA_API AliaEngine* alia_engine_create(void) {
    try {
        return new AliaEngine();
    } catch (...) {
        return nullptr;
    }
}

ALIA_API int alia_engine_init(AliaEngine* engine, const char* model_dir, int max_seq_len) {
    if (!engine || !model_dir) return -1;
    try {
        bool ok = engine->engine.init(std::string(model_dir), max_seq_len);
        return ok ? 0 : -1;
    } catch (const std::exception& e) {
        ALIA_LOG_ERROR("[C-API] Init failed: %s", e.what());
        return -1;
    } catch (...) {
        ALIA_LOG_ERROR("[C-API] Init failed: unknown exception");
        return -1;
    }
}

ALIA_API void alia_engine_destroy(AliaEngine* engine) {
    delete engine;
}

ALIA_API AliaGenConfig alia_default_gen_config(void) {
    AliaGenConfig cfg;
    cfg.max_new_tokens     = 512;
    cfg.temperature        = 0.6f;
    cfg.top_k              = 20;
    cfg.top_p              = 0.95f;
    cfg.repetition_penalty = 1.0f;
    cfg.presence_penalty   = 0.0f;
    cfg.frequency_penalty  = 0.0f;
    cfg.do_sample          = 1;
    cfg.decode_chunk_size  = 12;
    cfg.stream_chunk_size  = 4;
    return cfg;
}

ALIA_API AliaGenConfigV2 alia_default_gen_config_v2(void) {
    const AliaGenConfig base = alia_default_gen_config();
    AliaGenConfigV2 cfg{};
    cfg.struct_size = sizeof(AliaGenConfigV2);
    cfg.max_new_tokens = base.max_new_tokens;
    cfg.temperature = base.temperature;
    cfg.top_k = base.top_k;
    cfg.top_p = base.top_p;
    cfg.repetition_penalty = base.repetition_penalty;
    cfg.presence_penalty = base.presence_penalty;
    cfg.frequency_penalty = base.frequency_penalty;
    cfg.do_sample = base.do_sample;
    cfg.decode_chunk_size = base.decode_chunk_size;
    cfg.stream_chunk_size = base.stream_chunk_size;
    cfg.thinking_budget_tokens = -1;
    cfg.sampling_seed = 42;
    cfg.use_fixed_seed = 0;
    return cfg;
}

ALIA_API AliaDetectionConfig alia_default_detection_config(void) {
    AliaDetectionConfig config{};
    config.struct_size = sizeof(AliaDetectionConfig);
    config.confidence_threshold = 0.25f;
    config.max_detections = 300;
    return config;
}

static bool to_cpp_detection_config(const AliaDetectionConfig* source,
                                    DetectionConfig& destination) {
    if (!source) return true;
    if (source->struct_size < offsetof(AliaDetectionConfig, max_detections) +
                                  sizeof(source->max_detections)) return false;
    destination.confidence_threshold = source->confidence_threshold;
    destination.max_detections = source->max_detections;
    return std::isfinite(destination.confidence_threshold) &&
           destination.confidence_threshold >= 0.0f &&
           destination.confidence_threshold <= 1.0f &&
           destination.max_detections >= 1 && destination.max_detections <= 300;
}

static int copy_detection_result(const std::vector<Detection>& source,
                                 AliaDetection** out_detections, int* out_count) {
    if (source.empty()) return ALIA_OK;
    if (source.size() > static_cast<size_t>((std::numeric_limits<int>::max)())) {
        return ALIA_ERR_RUNTIME;
    }
    auto* output = static_cast<AliaDetection*>(
        std::calloc(source.size(), sizeof(AliaDetection)));
    if (!output) return ALIA_ERR_RUNTIME;
    for (size_t index = 0; index < source.size(); ++index) {
        output[index].struct_size = sizeof(AliaDetection);
        output[index].x1 = source[index].x1;
        output[index].y1 = source[index].y1;
        output[index].x2 = source[index].x2;
        output[index].y2 = source[index].y2;
        output[index].confidence = source[index].confidence;
        output[index].class_id = source[index].class_id;
        output[index].class_name = copy_string_result(source[index].class_name);
        if (!output[index].class_name) {
            for (size_t prior = 0; prior < index; ++prior) {
                std::free(const_cast<char*>(output[prior].class_name));
            }
            std::free(output);
            return ALIA_ERR_RUNTIME;
        }
    }
    *out_detections = output;
    *out_count = static_cast<int>(source.size());
    return ALIA_OK;
}

template <typename Invoke>
static int run_detection(AliaEngine* engine, const AliaDetectionConfig* config,
                         AliaDetection** out_detections, int* out_count, Invoke&& invoke) {
    if (out_detections) *out_detections = nullptr;
    if (out_count) *out_count = 0;
    if (!engine || !out_detections || !out_count) return ALIA_ERR_INVALID_ARGUMENT;
    DetectionConfig cpp_config;
    if (!to_cpp_detection_config(config, cpp_config)) return ALIA_ERR_INVALID_ARGUMENT;
    try {
        std::vector<Detection> detections = invoke(cpp_config);
        if (engine->engine.last_error_code() != EngineErrorCode::Ok) {
            return to_c_error_code(engine->engine.last_error_code());
        }
        return copy_detection_result(detections, out_detections, out_count);
    } catch (const std::exception& error) {
        ALIA_LOG_ERROR("[C-API] Detection failed: %s", error.what());
        return ALIA_ERR_RUNTIME;
    } catch (...) {
        ALIA_LOG_ERROR("[C-API] Detection failed: unknown exception");
        return ALIA_ERR_RUNTIME;
    }
}

ALIA_API int alia_detect_file(AliaEngine* engine, const char* image_path,
                              const AliaDetectionConfig* config,
                              AliaDetection** out_detections, int* out_count) {
    if (!image_path) {
        if (out_detections) *out_detections = nullptr;
        if (out_count) *out_count = 0;
        return ALIA_ERR_INVALID_ARGUMENT;
    }
    return run_detection(engine, config, out_detections, out_count,
        [&](const DetectionConfig& value) { return engine->engine.detect_file(image_path, value); });
}

ALIA_API int alia_detect_encoded(AliaEngine* engine, const void* encoded_bytes,
                                 size_t encoded_size, const AliaDetectionConfig* config,
                                 AliaDetection** out_detections, int* out_count) {
    if (!encoded_bytes || encoded_size == 0) {
        if (out_detections) *out_detections = nullptr;
        if (out_count) *out_count = 0;
        return ALIA_ERR_INVALID_ARGUMENT;
    }
    return run_detection(engine, config, out_detections, out_count,
        [&](const DetectionConfig& value) {
            return engine->engine.detect_encoded(
                static_cast<const uint8_t*>(encoded_bytes), encoded_size, value);
        });
}

ALIA_API int alia_detect_pixels(AliaEngine* engine, const void* pixels, size_t size_bytes,
                                int width, int height, int row_stride, AliaPixelFormat format,
                                const AliaDetectionConfig* config,
                                AliaDetection** out_detections, int* out_count) {
    if (!pixels || width <= 0 || height <= 0 || row_stride <= 0 ||
        format < ALIA_PIXEL_RGB8 || format > ALIA_PIXEL_BGRA8) {
        if (out_detections) *out_detections = nullptr;
        if (out_count) *out_count = 0;
        return ALIA_ERR_INVALID_ARGUMENT;
    }
    return run_detection(engine, config, out_detections, out_count,
        [&](const DetectionConfig& value) {
            ImageView image;
            image.data = static_cast<const uint8_t*>(pixels); image.size_bytes = size_bytes;
            image.width = width; image.height = height; image.row_stride = row_stride;
            image.format = static_cast<PixelFormat>(format);
            return engine->engine.detect_pixels(image, value);
        });
}

ALIA_API void alia_free_detections(AliaDetection* detections, int count) {
    if (!detections) return;
    for (int index = 0; index < count; ++index) {
        std::free(const_cast<char*>(detections[index].class_name));
    }
    std::free(detections);
}

ALIA_API char* alia_generate(AliaEngine* engine, const char* prompt, const AliaGenConfig* config) {
    if (!engine || !prompt) return nullptr;

    try {
        GenerationConfig cfg = to_cpp_config(config);
        std::string result = engine->engine.generate(std::string(prompt), cfg, nullptr);
        if (engine->engine.last_error_code() != EngineErrorCode::Ok) {
            return nullptr;
        }

        return copy_string_result(result);
    } catch (const std::exception& e) {
        ALIA_LOG_ERROR("[C-API] Generate failed: %s", e.what());
        return nullptr;
    } catch (...) {
        ALIA_LOG_ERROR("[C-API] Generate failed: unknown exception");
        return nullptr;
    }
}

ALIA_API char* alia_generate_messages(AliaEngine* engine, const char* messages_json,
                                      const AliaGenConfig* config) {
    if (!engine || !messages_json) return nullptr;
    try {
        GenerationConfig cfg = to_cpp_config(config);
        std::string result = engine->engine.generate_messages_json(std::string(messages_json), cfg, nullptr);
        if (engine->engine.last_error_code() != EngineErrorCode::Ok) {
            return nullptr;
        }
        return copy_string_result(result);
    } catch (const std::exception& e) {
        ALIA_LOG_ERROR("[C-API] Generate messages failed: %s", e.what());
        return nullptr;
    } catch (...) {
        ALIA_LOG_ERROR("[C-API] Generate messages failed: unknown exception");
        return nullptr;
    }
}

ALIA_API char* alia_generate_chat_json(AliaEngine* engine, const char* chat_request_json,
                                       const AliaGenConfig* config) {
    if (!engine || !chat_request_json) return nullptr;
    try {
        GenerationConfig cfg = to_cpp_config(config);
        std::string result = engine->engine.generate_chat_json(std::string(chat_request_json), cfg, nullptr);
        if (engine->engine.last_error_code() != EngineErrorCode::Ok) {
            return nullptr;
        }
        return copy_string_result(result);
    } catch (const std::exception& e) {
        ALIA_LOG_ERROR("[C-API] Generate chat JSON failed: %s", e.what());
        return nullptr;
    } catch (...) {
        ALIA_LOG_ERROR("[C-API] Generate chat JSON failed: unknown exception");
        return nullptr;
    }
}

ALIA_API char* alia_generate_chat_json_ex(AliaEngine* engine, const char* chat_request_json,
                                          const AliaGenConfigV2* config) {
    if (!engine || !chat_request_json) return nullptr;
    if (config && config->struct_size == 0) return nullptr;
    try {
        GenerationConfig cfg = to_cpp_config_v2(config);
        std::string result = engine->engine.generate_chat_json(std::string(chat_request_json), cfg, nullptr);
        if (engine->engine.last_error_code() != EngineErrorCode::Ok) {
            return nullptr;
        }
        return copy_string_result(result);
    } catch (const std::exception& e) {
        ALIA_LOG_ERROR("[C-API] Generate chat JSON v2 failed: %s", e.what());
        return nullptr;
    } catch (...) {
        ALIA_LOG_ERROR("[C-API] Generate chat JSON v2 failed: unknown exception");
        return nullptr;
    }
}

ALIA_API int alia_generate_chat_json_stream_ex(AliaEngine* engine,
                                               const char* chat_request_json,
                                               const AliaGenConfigV2* config,
                                               AliaChatStreamCallback callback,
                                               void* user_data) {
    if (!engine || !chat_request_json || !callback) return -1;
    if (config && config->struct_size == 0) return -1;

    try {
        GenerationConfig cfg = to_cpp_config_v2(config);
        alia::chat::ChatRequest request;
        std::string parse_error;
        if (!alia::chat::parse_chat_request_json(std::string(chat_request_json), cfg, request, &parse_error)) {
            ALIA_LOG_ERROR("[C-API] Structured chat stream parse failed: %s", parse_error.c_str());
            engine->engine.set_error(EngineErrorCode::JsonParseError, parse_error);
            return -1;
        }

        std::string warnings_json;
        std::string tool_calls_json;
        return engine->engine.generate_chat_request_stream(
            request,
            [&](const alia::chat::StructuredStreamEvent& cpp_event) {
                warnings_json.clear();
                tool_calls_json.clear();
                if (!cpp_event.warnings.empty()) {
                    warnings_json = "[";
                    for (size_t i = 0; i < cpp_event.warnings.size(); ++i) {
                        if (i != 0) {
                            warnings_json += ",";
                        }
                        warnings_json += alia::chat::json_escape_string(cpp_event.warnings[i]);
                    }
                    warnings_json += "]";
                }
                if (cpp_event.type == alia::chat::StructuredStreamEventType::Final &&
                    !cpp_event.tool_calls.empty()) {
                    tool_calls_json = alia::chat::tool_calls_to_json(cpp_event.tool_calls);
                }

                AliaChatStreamEvent event{};
                event.struct_size = sizeof(AliaChatStreamEvent);
                event.type = to_c_chat_stream_event_type(cpp_event.type);
                event.text = cpp_event.text.empty() ? nullptr : cpp_event.text.c_str();
                event.tool_call_id = cpp_event.tool_call_id.empty() ? nullptr : cpp_event.tool_call_id.c_str();
                event.tool_name = cpp_event.tool_name.empty() ? nullptr : cpp_event.tool_name.c_str();
                event.arguments_delta = cpp_event.arguments_delta.empty() ? nullptr : cpp_event.arguments_delta.c_str();
                event.finish_reason = cpp_event.finish_reason.empty() ? nullptr : cpp_event.finish_reason.c_str();
                event.warnings_json = warnings_json.empty() ? nullptr : warnings_json.c_str();
                event.tool_calls_json = tool_calls_json.empty() ? nullptr : tool_calls_json.c_str();
                return callback(&event, user_data) == 0;
            });
    } catch (const std::exception& e) {
        ALIA_LOG_ERROR("[C-API] Structured chat stream failed: %s", e.what());
        return -1;
    } catch (...) {
        ALIA_LOG_ERROR("[C-API] Structured chat stream failed: unknown exception");
        return -1;
    }
}

ALIA_API int alia_generate_messages_stream(AliaEngine* engine, const char* messages_json,
                                           const AliaGenConfig* config,
                                           AliaTokenCallback callback, void* user_data) {
    if (!engine || !messages_json || !callback) return -1;

    GenerationConfig cfg = to_cpp_config(config);
    return run_streaming_call(engine, callback, user_data, [&](bool& aborted) {
        engine->engine.generate_messages_json(std::string(messages_json), cfg,
            [&](const std::string& token_text) {
                if (!aborted) {
                    int ret = callback(token_text.c_str(), user_data);
                    if (ret != 0) aborted = true;
                }
            });
    });
}

int alia_internal_generate_messages_stream_v2(AliaEngine* engine, const char* messages_json,
                                              const AliaGenConfigV2* config,
                                              AliaTokenCallback callback, void* user_data) {
    if (!engine || !messages_json || !callback) return -1;
    if (config && config->struct_size == 0) return -1;

    GenerationConfig cfg = to_cpp_config_v2(config);
    return run_streaming_call(engine, callback, user_data, [&](bool& aborted) {
        engine->engine.generate_messages_json(std::string(messages_json), cfg,
            [&](const std::string& token_text) {
                if (!aborted) {
                    int ret = callback(token_text.c_str(), user_data);
                    if (ret != 0) aborted = true;
                }
            });
    });
}

void alia_internal_last_generation_stats(AliaEngine* engine,
                                         int* prompt_tokens,
                                         int* generated_tokens,
                                         std::string* finish_reason) {
    if (!engine) {
        if (prompt_tokens) *prompt_tokens = 0;
        if (generated_tokens) *generated_tokens = 0;
        if (finish_reason) finish_reason->clear();
        return;
    }
    if (prompt_tokens) *prompt_tokens = engine->engine.last_generation_prompt_tokens();
    if (generated_tokens) *generated_tokens = engine->engine.last_generation_generated_tokens();
    if (finish_reason) *finish_reason = engine->engine.last_generation_finish_reason();
}

ALIA_API int alia_generate_stream(AliaEngine* engine, const char* prompt,
                                   const AliaGenConfig* config,
                                   AliaTokenCallback callback, void* user_data) {
    if (!engine || !prompt || !callback) return -1;

    GenerationConfig cfg = to_cpp_config(config);
    return run_streaming_call(engine, callback, user_data, [&](bool& aborted) {
        engine->engine.generate(std::string(prompt), cfg,
            [&](const std::string& token_text) {
                if (!aborted) {
                    int ret = callback(token_text.c_str(), user_data);
                    if (ret != 0) aborted = true;
                }
            });
    });
}

ALIA_API void alia_free_string(char* str) {
    free(str);
}

ALIA_API void alia_set_log_callback(AliaLogCallback callback, void* user_data) {
    alia::set_log_callback(callback, user_data);
}

ALIA_API void alia_set_log_level(int level) {
    if (level >= 0 && level <= 3) {
        alia::set_log_level(static_cast<alia::LogLevel>(level));
    }
}

ALIA_API void alia_engine_reset_context(AliaEngine* engine) {
    if (engine) {
        engine->engine.reset_context();
    }
}

ALIA_API int alia_engine_context_length(AliaEngine* engine) {
    if (!engine) return 0;
    return engine->engine.context_length();
}

ALIA_API int alia_last_error_code(AliaEngine* engine) {
    if (!engine) return ALIA_ERR_INVALID_ARGUMENT;
    return to_c_error_code(engine->engine.last_error_code());
}

ALIA_API const char* alia_last_error_message(AliaEngine* engine) {
    static const char* kEmpty = "";
    if (!engine) return kEmpty;
    return engine->engine.last_error_message().c_str();
}

ALIA_API char* alia_transcribe(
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
) {
    if (language_out) {
        *language_out = nullptr;
    }
    if (!engine || !wav_path) {
        return nullptr;
    }

    try {
        GenerationConfig cfg = to_cpp_config(config);
        std::string cpp_lang;
        std::string cpp_forced = forced_language ? forced_language : "";
        std::string cpp_sys = system_prompt ? system_prompt : "";
        bool cpp_past = (past_text_conditioning != 0);

        std::function<void(const std::string&)> token_cb = nullptr;
        if (token_callback) {
            token_cb = [=](const std::string& token_text) {
                token_callback(token_text.c_str(), user_data);
            };
        }

        std::string result = engine->engine.transcribe(
            std::string(wav_path),
            cfg,
            &cpp_lang,
            cpp_forced,
            cpp_sys,
            segment_sec,
            cpp_past,
            token_cb
        );

        if (engine->engine.last_error_code() != EngineErrorCode::Ok) {
            return nullptr;
        }

        // Return recognized language if requested
        if (language_out && !cpp_lang.empty()) {
            char* out_lang = static_cast<char*>(malloc(cpp_lang.size() + 1));
            if (out_lang) {
                memcpy(out_lang, cpp_lang.c_str(), cpp_lang.size() + 1);
                *language_out = out_lang;
            }
        }

        // Return transcript text
        char* out_text = static_cast<char*>(malloc(result.size() + 1));
        if (!out_text) {
            // Cleanup language string if allocated
            if (language_out && *language_out) {
                free(*language_out);
                *language_out = nullptr;
            }
            return nullptr;
        }
        memcpy(out_text, result.c_str(), result.size() + 1);
        return out_text;
    } catch (const std::exception& e) {
        ALIA_LOG_ERROR("[C-API] Transcribe failed: %s", e.what());
        if (language_out && *language_out) {
            free(*language_out);
            *language_out = nullptr;
        }
        return nullptr;
    } catch (...) {
        ALIA_LOG_ERROR("[C-API] Transcribe failed: unknown exception");
        if (language_out && *language_out) {
            free(*language_out);
            *language_out = nullptr;
        }
        return nullptr;
    }
}

struct AliaTranscribeStream {
    AliaTranscribeStream(
        InferenceEngine* engine,
        const GenerationConfig& gen_config,
        const std::string& forced_language,
        const std::string& system_prompt
    ) : cpp_stream(engine, gen_config, forced_language, system_prompt) {}

    InferenceEngine::TranscribeStream cpp_stream;
};

ALIA_API AliaTranscribeStream* alia_transcribe_stream_create(
    AliaEngine* engine,
    const AliaGenConfig* config,
    const char* forced_language,
    const char* system_prompt
) {
    if (!engine) return nullptr;

    try {
        engine->engine.clear_error();

        if (engine->engine.model_spec().family != ModelFamily::Qwen3ASR) {
            engine->engine.set_error(
                engine->engine.model_spec().family == ModelFamily::Yolo26
                    ? EngineErrorCode::ModelCapability : EngineErrorCode::RuntimeError,
                "Model does not support ASR");
            return nullptr;
        }

        GenerationConfig cfg = to_cpp_config(config);
        std::string cpp_forced = forced_language ? forced_language : "";
        std::string cpp_sys = system_prompt ? system_prompt : "";

        return new AliaTranscribeStream(&(engine->engine), cfg, cpp_forced, cpp_sys);
    } catch (const std::exception& e) {
        ALIA_LOG_ERROR("[C-API] Create transcribe stream failed: %s", e.what());
        engine->engine.set_error(EngineErrorCode::RuntimeError, e.what());
        return nullptr;
    } catch (...) {
        ALIA_LOG_ERROR("[C-API] Create transcribe stream failed: unknown exception");
        engine->engine.set_error(EngineErrorCode::RuntimeError, "Unknown exception in stream creation");
        return nullptr;
    }
}

ALIA_API int alia_transcribe_stream_feed(
    AliaTranscribeStream* stream,
    const float* samples,
    int sample_count
) {
    if (!stream || !samples || sample_count <= 0) {
        return ALIA_ERR_INVALID_ARGUMENT;
    }

    try {
        stream->cpp_stream.feed_audio(samples, static_cast<size_t>(sample_count));
        return ALIA_OK;
    } catch (const std::exception& e) {
        ALIA_LOG_ERROR("[C-API] Stream feed failed: %s", e.what());
        return ALIA_ERR_RUNTIME;
    } catch (...) {
        ALIA_LOG_ERROR("[C-API] Stream feed failed: unknown exception");
        return ALIA_ERR_RUNTIME;
    }
}

ALIA_API int alia_transcribe_stream_get_text(
    AliaTranscribeStream* stream,
    char** out_stable,
    char** out_partial
) {
    if (out_stable) *out_stable = nullptr;
    if (out_partial) *out_partial = nullptr;

    if (!stream) {
        return ALIA_ERR_INVALID_ARGUMENT;
    }

    try {
        std::string stable;
        std::string partial;
        stream->cpp_stream.get_text(stable, partial);

        if (out_stable && !stable.empty()) {
            char* s = static_cast<char*>(malloc(stable.size() + 1));
            if (s) {
                memcpy(s, stable.c_str(), stable.size() + 1);
                *out_stable = s;
            }
        }

        if (out_partial && !partial.empty()) {
            char* p = static_cast<char*>(malloc(partial.size() + 1));
            if (p) {
                memcpy(p, partial.c_str(), partial.size() + 1);
                *out_partial = p;
            }
        }

        return ALIA_OK;
    } catch (const std::exception& e) {
        ALIA_LOG_ERROR("[C-API] Stream get text failed: %s", e.what());
        if (out_stable && *out_stable) { free(*out_stable); *out_stable = nullptr; }
        if (out_partial && *out_partial) { free(*out_partial); *out_partial = nullptr; }
        return ALIA_ERR_RUNTIME;
    } catch (...) {
        ALIA_LOG_ERROR("[C-API] Stream get text failed: unknown exception");
        if (out_stable && *out_stable) { free(*out_stable); *out_stable = nullptr; }
        if (out_partial && *out_partial) { free(*out_partial); *out_partial = nullptr; }
        return ALIA_ERR_RUNTIME;
    }
}

ALIA_API void alia_transcribe_stream_destroy(AliaTranscribeStream* stream) {
    if (stream) {
        delete stream;
    }
}


ALIA_API int alia_synthesize_wav(
    AliaEngine* engine,
    const int* text_tokens,
    int text_tokens_len,
    const float* speaker_embedding,
    int speaker_embedding_len,
    const AliaGenConfig* config,
    float** out_samples,
    int* out_sample_count
) {
    if (!engine || !text_tokens || text_tokens_len <= 0 || !out_samples || !out_sample_count) {
        return ALIA_ERR_INVALID_ARGUMENT;
    }

    try {
        GenerationConfig cpp_cfg = to_cpp_config(config);
        
        std::vector<int> tokens(text_tokens, text_tokens + text_tokens_len);
        std::vector<float> spk_emb;
        if (speaker_embedding && speaker_embedding_len > 0) {
            spk_emb.assign(speaker_embedding, speaker_embedding + speaker_embedding_len);
        }

        std::vector<float> samples;
        bool ok = engine->engine.synthesize_wav(tokens, spk_emb, cpp_cfg, samples);
        if (!ok) {
            return to_c_error_code(engine->engine.last_error_code());
        }

        float* c_arr = (float*)malloc(samples.size() * sizeof(float));
        if (!c_arr) {
            return ALIA_ERR_RUNTIME;
        }
        std::copy(samples.begin(), samples.end(), c_arr);

        *out_samples = c_arr;
        *out_sample_count = static_cast<int>(samples.size());

        return ALIA_OK;
    } catch (const std::exception& e) {
        ALIA_LOG_ERROR("[C-API] Synthesis WAV failed: %s", e.what());
        return ALIA_ERR_RUNTIME;
    } catch (...) {
        ALIA_LOG_ERROR("[C-API] Synthesis WAV failed: unknown exception");
        return ALIA_ERR_RUNTIME;
    }
}

ALIA_API int alia_synthesize_text_to_wav(
    AliaEngine* engine,
    const char* text,
    const float* speaker_embedding,
    int speaker_embedding_len,
    const AliaGenConfig* config,
    float** out_samples,
    int* out_sample_count
) {
    if (!engine || !text || !out_samples || !out_sample_count) {
        return ALIA_ERR_INVALID_ARGUMENT;
    }

    try {
        GenerationConfig cpp_cfg = to_cpp_config(config);
        
        std::vector<float> spk_emb;
        if (speaker_embedding && speaker_embedding_len > 0) {
            spk_emb.assign(speaker_embedding, speaker_embedding + speaker_embedding_len);
        }

        std::vector<float> samples;
        bool ok = engine->engine.synthesize_text_to_wav(text, spk_emb, cpp_cfg, samples);
        if (!ok) {
            return to_c_error_code(engine->engine.last_error_code());
        }

        float* c_arr = (float*)malloc(samples.size() * sizeof(float));
        if (!c_arr) {
            return ALIA_ERR_RUNTIME;
        }
        std::copy(samples.begin(), samples.end(), c_arr);

        *out_samples = c_arr;
        *out_sample_count = static_cast<int>(samples.size());

        return ALIA_OK;
    } catch (const std::exception& e) {
        ALIA_LOG_ERROR("[C-API] Synthesis text to WAV failed: %s", e.what());
        return ALIA_ERR_RUNTIME;
    } catch (...) {
        ALIA_LOG_ERROR("[C-API] Synthesis text to WAV failed: unknown exception");
        return ALIA_ERR_RUNTIME;
    }
}

ALIA_API void alia_free_samples(float* samples) {
    if (samples) {
        free(samples);
    }
}

ALIA_API int alia_decode_mimi_vocoder(
    AliaEngine* engine,
    const int32_t* codes,
    int n_frames,
    float** out_samples,
    int* out_sample_count
) {
    if (!engine || !codes || n_frames <= 0 || !out_samples || !out_sample_count) {
        return ALIA_ERR_INVALID_ARGUMENT;
    }

    try {
        std::vector<int32_t> codes_vec(codes, codes + n_frames * 16);
        std::vector<float> samples;
        
        bool ok = engine->engine.decode_mimi_vocoder(codes_vec, n_frames, samples);
        if (!ok) {
            return to_c_error_code(engine->engine.last_error_code());
        }

        float* c_arr = (float*)malloc(samples.size() * sizeof(float));
        if (!c_arr) {
            return ALIA_ERR_RUNTIME;
        }
        std::copy(samples.begin(), samples.end(), c_arr);

        *out_samples = c_arr;
        *out_sample_count = static_cast<int>(samples.size());

        return ALIA_OK;
    } catch (const std::exception& e) {
        ALIA_LOG_ERROR("[C-API] Decode Mimi Vocoder failed: %s", e.what());
        return ALIA_ERR_RUNTIME;
    } catch (...) {
        ALIA_LOG_ERROR("[C-API] Decode Mimi Vocoder failed: unknown exception");
        return ALIA_ERR_RUNTIME;
    }
}

ALIA_API int alia_synthesize(
    AliaEngine* engine,
    const char* text,
    const char* reference_audio_path,
    const char* speaker_name,
    const char* instruct_text,
    const char* language,
    const AliaGenConfig* config,
    const char* output_wav_path
) {
    return alia_synthesize_ex(
        engine, text, reference_audio_path, speaker_name, instruct_text,
        language, config, nullptr, output_wav_path
    );
}

ALIA_API AliaTTSOptions alia_tts_options_default(void) {
    AliaTTSOptions opts;
    std::memset(&opts, 0, sizeof(opts));
    opts.struct_size = static_cast<uint32_t>(sizeof(AliaTTSOptions));
    opts.voice_clone_mode = ALIA_VOICE_CLONE_AUTO;
    return opts;
}

static bool parse_tts_options(const AliaTTSOptions* in, std::string& out_ref_text, VoiceCloneMode& out_mode) {
    out_ref_text.clear();
    out_mode = VoiceCloneMode::Auto;
    if (!in) {
        return true;
    }
    if (in->struct_size != 0 && in->struct_size < sizeof(uint32_t)) {
        return false;
    }
    uint32_t sz = in->struct_size == 0 ? static_cast<uint32_t>(sizeof(AliaTTSOptions)) : in->struct_size;

    if (sz >= offsetof(AliaTTSOptions, reference_text) + sizeof(in->reference_text)) {
        if (in->reference_text) {
            out_ref_text = in->reference_text;
        }
    }
    if (sz >= offsetof(AliaTTSOptions, voice_clone_mode) + sizeof(in->voice_clone_mode)) {
        switch (in->voice_clone_mode) {
            case ALIA_VOICE_CLONE_ICL: out_mode = VoiceCloneMode::Icl; break;
            case ALIA_VOICE_CLONE_XVECTOR_ONLY: out_mode = VoiceCloneMode::XVectorOnly; break;
            case ALIA_VOICE_CLONE_AUTO: default: out_mode = VoiceCloneMode::Auto; break;
        }
    }
    if (sz >= sizeof(AliaTTSOptions)) {
        for (int i = 0; i < 6; ++i) {
            if (in->reserved[i] != 0) {
                return false;
            }
        }
    }
    return true;
}

ALIA_API int alia_synthesize_ex(
    AliaEngine* engine,
    const char* text,
    const char* reference_audio_path,
    const char* speaker_name,
    const char* instruct_text,
    const char* language,
    const AliaGenConfig* config,
    const AliaTTSOptions* options,
    const char* output_wav_path
) {
    if (!engine || !text || !output_wav_path) {
        return ALIA_ERR_INVALID_ARGUMENT;
    }
    std::string ref_text;
    VoiceCloneMode mode = VoiceCloneMode::Auto;
    if (!parse_tts_options(options, ref_text, mode)) {
        return ALIA_ERR_INVALID_ARGUMENT;
    }
    try {
        GenerationConfig cpp_cfg = to_cpp_config(config);

        std::vector<float> samples;
        bool ok = engine->engine.synthesizeSpeech(
            std::string(text),
            reference_audio_path ? std::string(reference_audio_path) : std::string(),
            speaker_name ? std::string(speaker_name) : std::string(),
            instruct_text ? std::string(instruct_text) : std::string(),
            language ? std::string(language) : std::string(),
            cpp_cfg,
            samples,
            ref_text,
            mode
        );

        if (!ok) {
            return to_c_error_code(engine->engine.last_error_code());
        }

        if (!save_wav(std::string(output_wav_path), samples, 24000)) {
            return ALIA_ERR_RUNTIME;
        }

        return ALIA_OK;
    } catch (const std::exception& e) {
        ALIA_LOG_ERROR("[C-API] alia_synthesize failed: %s", e.what());
        return ALIA_ERR_RUNTIME;
    } catch (...) {
        ALIA_LOG_ERROR("[C-API] alia_synthesize failed: unknown exception");
        return ALIA_ERR_RUNTIME;
    }
}

// ============================================================
// Streaming TTS API
struct AliaTTSStream {
    std::thread worker;
    std::shared_ptr<std::atomic<int>> status_code{std::make_shared<std::atomic<int>>(ALIA_OK)};
    std::shared_ptr<std::string> error_message{std::make_shared<std::string>()};
    std::mutex mutex;
    bool done = false;
};

ALIA_API AliaTTSStream* alia_synthesize_stream(
    AliaEngine* engine,
    const char* text,
    const char* reference_audio_path,
    const char* speaker_name,
    const char* instruct_text,
    const char* language,
    const AliaGenConfig* config,
    AliaAudioCallback callback,
    void* user_data
) {
    return alia_synthesize_stream_ex(
        engine, text, reference_audio_path, speaker_name, instruct_text,
        language, config, nullptr, callback, user_data
    );
}

ALIA_API AliaTTSStream* alia_synthesize_stream_ex(
    AliaEngine* engine,
    const char* text,
    const char* reference_audio_path,
    const char* speaker_name,
    const char* instruct_text,
    const char* language,
    const AliaGenConfig* config,
    const AliaTTSOptions* options,
    AliaAudioCallback callback,
    void* user_data
) {
    if (!engine || !text || !callback) return nullptr;
    std::string ref_text;
    VoiceCloneMode mode = VoiceCloneMode::Auto;
    if (!parse_tts_options(options, ref_text, mode)) {
        engine->engine.set_error(EngineErrorCode::InvalidArgument, "Invalid AliaTTSOptions");
        return nullptr;
    }
    auto* stream = new AliaTTSStream();

    GenerationConfig cpp_cfg = to_cpp_config(config);

    stream->worker = engine->engine.synthesizeSpeechStream(
        std::string(text),
        reference_audio_path ? std::string(reference_audio_path) : std::string(),
        speaker_name ? std::string(speaker_name) : std::string(),
        instruct_text ? std::string(instruct_text) : std::string(),
        language ? std::string(language) : std::string(),
        cpp_cfg,
        [callback, user_data](const float* samples, int count) {
            callback(samples, count, user_data);
        }, 4, ref_text, mode,
        stream->status_code, stream->error_message);

    if (engine->engine.last_error_code() != EngineErrorCode::Ok) {
        delete stream;
        return nullptr;
    }

    return stream;
}

ALIA_API int alia_stream_wait(AliaTTSStream* stream) {
    if (!stream) return ALIA_ERR_INVALID_ARGUMENT;
    if (stream->worker.joinable()) {
        stream->worker.join();
        stream->done = true;
    }
    int code = stream->status_code ? stream->status_code->load() : ALIA_OK;
    return code;
}

ALIA_API void alia_stream_destroy(AliaTTSStream* stream) {
    if (!stream) return;
    if (stream->worker.joinable()) stream->worker.join();
    delete stream;
}

ALIA_API int alia_extract_speaker_embedding(
    AliaEngine* engine,
    const char* audio_path,
    float** out_embedding,
    int* out_embedding_dim
) {
    if (!engine || !audio_path || !out_embedding || !out_embedding_dim) {
        return ALIA_ERR_INVALID_ARGUMENT;
    }

    try {
        std::vector<float> embedding;
        bool ok = engine->engine.extractSpeakerEmbedding(audio_path, embedding);
        if (!ok) {
            return to_c_error_code(engine->engine.last_error_code());
        }

        float* c_arr = (float*)malloc(embedding.size() * sizeof(float));
        if (!c_arr) {
            return ALIA_ERR_RUNTIME;
        }
        std::copy(embedding.begin(), embedding.end(), c_arr);

        *out_embedding = c_arr;
        *out_embedding_dim = static_cast<int>(embedding.size());

        return ALIA_OK;
    } catch (const std::exception& e) {
        ALIA_LOG_ERROR("[C-API] Extract speaker embedding failed: %s", e.what());
        return ALIA_ERR_RUNTIME;
    } catch (...) {
        ALIA_LOG_ERROR("[C-API] Extract speaker embedding failed: unknown exception");
        return ALIA_ERR_RUNTIME;
    }
}

ALIA_API int alia_align(
    AliaEngine* engine,
    const float* audio_samples, int num_samples, int sample_rate,
    const char* text, const char* language,
    AliaAlignedWord** out_words, int* out_count
) {
    if (out_words) *out_words = nullptr;
    if (out_count) *out_count = 0;

    if (!engine || !audio_samples || num_samples <= 0 || !text || !language) {
        return ALIA_ERR_INVALID_ARGUMENT;
    }
    if (!out_words || !out_count) {
        return ALIA_ERR_INVALID_ARGUMENT;
    }

    try {
        std::vector<float> samples(audio_samples, audio_samples + num_samples);
        auto result = engine->engine.align(samples, sample_rate,
                                           std::string(text),
                                           std::string(language));

        if (engine->engine.last_error_code() != EngineErrorCode::Ok) {
            return ALIA_ERR_RUNTIME;
        }

        int count = static_cast<int>(result.size());
        if (count == 0) {
            *out_count = 0;
            *out_words = nullptr;
            return 0;
        }

        auto* words = static_cast<AliaAlignedWord*>(malloc(count * sizeof(AliaAlignedWord)));
        if (!words) {
            return ALIA_ERR_RUNTIME;
        }
        memset(words, 0, count * sizeof(AliaAlignedWord));

        for (int i = 0; i < count; ++i) {
            char* txt = static_cast<char*>(malloc(result[i].text.size() + 1));
            if (txt) {
                memcpy(txt, result[i].text.c_str(), result[i].text.size() + 1);
            }
            words[i].text = txt;
            words[i].start_ms = result[i].start_ms;
            words[i].end_ms = result[i].end_ms;
        }

        *out_words = words;
        *out_count = count;
        return 0;
    } catch (const std::exception& e) {
        ALIA_LOG_ERROR("[C-API] Align failed: %s", e.what());
        return ALIA_ERR_RUNTIME;
    } catch (...) {
        ALIA_LOG_ERROR("[C-API] Align failed: unknown exception");
        return ALIA_ERR_RUNTIME;
    }
}

ALIA_API void alia_free_aligned_words(AliaAlignedWord* words, int count) {
    if (words) {
        for (int i = 0; i < count; ++i) {
            free(const_cast<char*>(words[i].text));
        }
        free(words);
    }
}

ALIA_API int alia_align_words(
    AliaEngine* engine,
    const float* audio_samples, int num_samples, int sample_rate,
    const char* const* words, int num_words,
    AliaAlignedWord** out_words, int* out_count
) {
    if (out_words) *out_words = nullptr;
    if (out_count) *out_count = 0;

    if (!engine || !audio_samples || num_samples <= 0 || !words || num_words <= 0) {
        return ALIA_ERR_INVALID_ARGUMENT;
    }
    if (!out_words || !out_count) {
        return ALIA_ERR_INVALID_ARGUMENT;
    }

    try {
        std::vector<float> samples(audio_samples, audio_samples + num_samples);
        std::vector<std::string> word_list;
        word_list.reserve(num_words);
        for (int i = 0; i < num_words; ++i) {
            word_list.emplace_back(words[i] ? words[i] : "");
        }

        auto result = engine->engine.align_words(samples, sample_rate, word_list);

        if (engine->engine.last_error_code() != EngineErrorCode::Ok) {
            return ALIA_ERR_RUNTIME;
        }

        int count = static_cast<int>(result.size());
        if (count == 0) {
            *out_count = 0;
            *out_words = nullptr;
            return 0;
        }

        auto* out = static_cast<AliaAlignedWord*>(malloc(count * sizeof(AliaAlignedWord)));
        if (!out) return ALIA_ERR_RUNTIME;
        memset(out, 0, count * sizeof(AliaAlignedWord));

        for (int i = 0; i < count; ++i) {
            char* txt = static_cast<char*>(malloc(result[i].text.size() + 1));
            if (txt) memcpy(txt, result[i].text.c_str(), result[i].text.size() + 1);
            out[i].text = txt;
            out[i].start_ms = result[i].start_ms;
            out[i].end_ms = result[i].end_ms;
        }

        *out_words = out;
        *out_count = count;
        return 0;
    } catch (const std::exception& e) {
        ALIA_LOG_ERROR("[C-API] align_words failed: %s", e.what());
        return ALIA_ERR_RUNTIME;
    } catch (...) {
        ALIA_LOG_ERROR("[C-API] align_words failed: unknown exception");
        return ALIA_ERR_RUNTIME;
    }
}
