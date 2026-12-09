#include "worker/CApiWorkerEngine.hpp"
#include "api/alia_internal.hpp"
#include "audio/AudioPreprocessor.hpp"

#include <atomic>
#include <limits>
#include <stdexcept>
#include <utility>

namespace alia::worker {

CApiWorkerEngine::CApiWorkerEngine() : engine_(alia_engine_create()) {
    if (engine_ == nullptr) {
        throw std::runtime_error("alia_engine_create failed");
    }
}

CApiWorkerEngine::~CApiWorkerEngine() {
    for (auto& [id, stream] : asr_streams_) {
        (void)id;
        alia_transcribe_stream_destroy(stream);
    }
    asr_streams_.clear();
    alia_engine_destroy(engine_);
    engine_ = nullptr;
}

int CApiWorkerEngine::init(const std::string& model, int max_seq_len) {
    return alia_engine_init(engine_, model.c_str(), max_seq_len);
}

void CApiWorkerEngine::reset_context() { alia_engine_reset_context(engine_); }

int CApiWorkerEngine::context_length() const { return alia_engine_context_length(engine_); }

int CApiWorkerEngine::last_error_code() const {
    if (local_error_code_ != ALIA_OK) return local_error_code_;
    return alia_last_error_code(engine_);
}

std::string CApiWorkerEngine::last_error_message() const {
    if (local_error_code_ != ALIA_OK) return local_error_message_;
    const char* message = alia_last_error_message(engine_);
    return message == nullptr ? std::string{} : std::string(message);
}

alia::worker::GenerationStats CApiWorkerEngine::last_generation_stats() const {
    alia::worker::GenerationStats stats;
    int prompt_tokens = 0;
    int generated_tokens = 0;
    std::string finish_reason;
    alia_internal_last_generation_stats(engine_, &prompt_tokens, &generated_tokens, &finish_reason);
    if (prompt_tokens < 0 || generated_tokens < 0 || finish_reason.empty()) {
        return stats;
    }
    stats.valid = true;
    stats.prompt_tokens = static_cast<uint32_t>(prompt_tokens);
    stats.generated_tokens = static_cast<uint32_t>(generated_tokens);
    stats.finish_reason = std::move(finish_reason);
    return stats;
}

void CApiWorkerEngine::set_log_level(int level) { alia_set_log_level(level); }

bool CApiWorkerEngine::generate_text(
    const alia::worker::TextGenerationRequest& request,
    std::string& output) {
    char* result = nullptr;
    switch (request.method) {
        case alia::worker::TextGenerationMethod::Generate:
            result = alia_generate(
                engine_,
                request.input.c_str(),
                request.has_config ? &request.config : nullptr);
            break;
        case alia::worker::TextGenerationMethod::GenerateMessages:
            result = alia_generate_messages(
                engine_,
                request.input.c_str(),
                request.has_config ? &request.config : nullptr);
            break;
        case alia::worker::TextGenerationMethod::GenerateChatJson:
            result = alia_generate_chat_json(
                engine_,
                request.input.c_str(),
                request.has_config ? &request.config : nullptr);
            break;
        case alia::worker::TextGenerationMethod::GenerateChatJsonEx:
            result = alia_generate_chat_json_ex(
                engine_,
                request.input.c_str(),
                request.has_v2_config ? &request.config_v2 : nullptr);
            break;
        case alia::worker::TextGenerationMethod::GenerateStream:
        case alia::worker::TextGenerationMethod::GenerateMessagesStream:
        case alia::worker::TextGenerationMethod::GenerateChatJsonStreamEx:
            return false;
    }
    if (!result) {
        output.clear();
        return false;
    }
    try {
        output.assign(result);
    } catch (...) {
        alia_free_string(result);
        throw;
    }
    alia_free_string(result);
    return true;
}

int CApiWorkerEngine::generate_stream(
    const alia::worker::TextGenerationRequest& request,
    const alia::worker::TokenStreamCallback& token_callback,
    const alia::worker::StructuredStreamCallback& structured_callback) {
    struct TokenContext {
        const alia::worker::TokenStreamCallback* callback;
    } token_context{&token_callback};
    struct StructuredContext {
        const alia::worker::StructuredStreamCallback* callback;
    } structured_context{&structured_callback};
    const auto token_adapter = [](const char* text, void* opaque) -> int {
        auto* context = static_cast<TokenContext*>(opaque);
        if (text == nullptr || !(*context->callback)(text)) {
            // The legacy in-process token API only suppresses later callbacks after
            // abort. Unwinding here also stops the underlying generation promptly;
            // dispatch_stream converts this caught C-API error to status 1 when the
            // control pipe cancellation flag is set.
            throw std::runtime_error("stream generation cancelled");
        }
        return 0;
    };
    const auto structured_adapter = [](const AliaChatStreamEvent* event, void* opaque) -> int {
        auto* context = static_cast<StructuredContext*>(opaque);
        return event != nullptr && (*context->callback)(*event) ? 0 : 1;
    };
    switch (request.method) {
        case alia::worker::TextGenerationMethod::GenerateStream:
            return alia_generate_stream(
                engine_, request.input.c_str(),
                request.has_config ? &request.config : nullptr,
                token_adapter, &token_context);
        case alia::worker::TextGenerationMethod::GenerateMessagesStream:
            if (request.has_v2_config) {
                return alia_internal_generate_messages_stream_v2(
                    engine_, request.input.c_str(),
                    &request.config_v2,
                    token_adapter, &token_context);
            }
            return alia_generate_messages_stream(
                engine_, request.input.c_str(),
                request.has_config ? &request.config : nullptr,
                token_adapter, &token_context);
        case alia::worker::TextGenerationMethod::GenerateChatJsonStreamEx:
            return alia_generate_chat_json_stream_ex(
                engine_, request.input.c_str(),
                request.has_v2_config ? &request.config_v2 : nullptr,
                structured_adapter, &structured_context);
        default:
            return -1;
    }
}

bool CApiWorkerEngine::transcribe(
    const alia::worker::AsrRequest& request,
    const std::function<void(std::string_view)>& token_callback,
    std::string& transcript,
    std::string& language) {
    struct Context {
        const std::function<void(std::string_view)>* callback;
    } context{&token_callback};
    const auto adapter = [](const char* text, void* opaque) -> int {
        auto* context = static_cast<Context*>(opaque);
        if (text != nullptr) (*context->callback)(text);
        return 0; // The public offline-ASR callback return is intentionally ignored.
    };
    char* language_result = nullptr;
    char* text = alia_transcribe(
        engine_, request.wav_path.c_str(), request.has_config ? &request.config : nullptr,
        request.has_forced_language ? request.forced_language.c_str() : nullptr,
        request.has_system_prompt ? request.system_prompt.c_str() : nullptr,
        request.segment_sec, request.past_text_conditioning,
        token_callback ? adapter : nullptr, &context, &language_result);
    if (!text) {
        if (language_result) alia_free_string(language_result);
        transcript.clear();
        language.clear();
        return false;
    }
    try {
        transcript.assign(text);
        language = language_result ? std::string(language_result) : std::string{};
    } catch (...) {
        alia_free_string(text);
        if (language_result) alia_free_string(language_result);
        throw;
    }
    alia_free_string(text);
    if (language_result) alia_free_string(language_result);
    return true;
}

bool CApiWorkerEngine::transcribe_stream_create(
    uint64_t id, const alia::worker::AsrStreamConfig& config) {
    if (asr_streams_.find(id) != asr_streams_.end()) return false;
    AliaTranscribeStream* stream = alia_transcribe_stream_create(
        engine_, config.has_config ? &config.config : nullptr,
        config.has_forced_language ? config.forced_language.c_str() : nullptr,
        config.has_system_prompt ? config.system_prompt.c_str() : nullptr);
    if (!stream) return false;
    asr_streams_.emplace(id, stream);
    return true;
}

bool CApiWorkerEngine::transcribe_stream_feed(uint64_t id, const float* samples, size_t count) {
    const auto found = asr_streams_.find(id);
    if (found == asr_streams_.end() || count > (std::numeric_limits<int>::max)()) return false;
    return alia_transcribe_stream_feed(
               found->second, samples, static_cast<int>(count)) == ALIA_OK;
}

bool CApiWorkerEngine::transcribe_stream_get_text(
    uint64_t id, std::string& stable, std::string& partial) {
    const auto found = asr_streams_.find(id);
    if (found == asr_streams_.end()) return false;
    char* stable_result = nullptr;
    char* partial_result = nullptr;
    const int status = alia_transcribe_stream_get_text(
        found->second, &stable_result, &partial_result);
    if (status != ALIA_OK) {
        if (stable_result) alia_free_string(stable_result);
        if (partial_result) alia_free_string(partial_result);
        return false;
    }
    try {
        stable = stable_result ? std::string(stable_result) : std::string{};
        partial = partial_result ? std::string(partial_result) : std::string{};
    } catch (...) {
        if (stable_result) alia_free_string(stable_result);
        if (partial_result) alia_free_string(partial_result);
        throw;
    }
    if (stable_result) alia_free_string(stable_result);
    if (partial_result) alia_free_string(partial_result);
    return true;
}

bool CApiWorkerEngine::transcribe_stream_destroy(uint64_t id) noexcept {
    const auto found = asr_streams_.find(id);
    if (found == asr_streams_.end()) return false;
    alia_transcribe_stream_destroy(found->second);
    asr_streams_.erase(found);
    return true;
}

bool CApiWorkerEngine::process_audio(
    const alia::worker::AudioRequest& request,
    std::vector<float>& output) {
    float* values = nullptr;
    int count = 0;
    int status = ALIA_ERR_RUNTIME;
    switch (request.method) {
        case alia::worker::AudioMethod::SynthesizeWav:
            status = alia_synthesize_wav(
                engine_, reinterpret_cast<const int*>(request.text_tokens.data()),
                static_cast<int>(request.text_tokens.size()),
                request.embedding.empty() ? nullptr : request.embedding.data(),
                static_cast<int>(request.embedding.size()),
                request.has_config ? &request.config : nullptr, &values, &count);
            break;
        case alia::worker::AudioMethod::SynthesizeTextToWav:
            status = alia_synthesize_text_to_wav(
                engine_, request.text.c_str(),
                request.embedding.empty() ? nullptr : request.embedding.data(),
                static_cast<int>(request.embedding.size()),
                request.has_config ? &request.config : nullptr, &values, &count);
            break;
        case alia::worker::AudioMethod::SynthesizeFile: {
            output.clear();
            AliaTTSOptions options = alia_tts_options_default();
            options.reference_text = request.has_reference_text ? request.reference_text.c_str() : nullptr;
            options.voice_clone_mode = static_cast<AliaVoiceCloneMode>(request.voice_clone_mode);
            return alia_synthesize_ex(
                engine_, request.text.c_str(),
                request.has_reference_audio_path ? request.reference_audio_path.c_str() : nullptr,
                request.has_speaker_name ? request.speaker_name.c_str() : nullptr,
                request.has_instruct_text ? request.instruct_text.c_str() : nullptr,
                request.has_language ? request.language.c_str() : nullptr,
                request.has_config ? &request.config : nullptr,
                &options,
                request.output_wav_path.c_str()) == ALIA_OK;
        }
        case alia::worker::AudioMethod::DecodeMimi:
            status = alia_decode_mimi_vocoder(
                engine_, request.codes.data(), request.frame_count, &values, &count);
            break;
        case alia::worker::AudioMethod::ExtractEmbedding:
            status = alia_extract_speaker_embedding(
                engine_, request.audio_path.c_str(), &values, &count);
            break;
        case alia::worker::AudioMethod::SynthesizeStream:
            return false;
    }
    if (status != ALIA_OK || count < 0 || (count > 0 && values == nullptr)) {
        if (values) alia_free_samples(values);
        output.clear();
        return false;
    }
    try {
        if (count == 0) output.clear();
        else output.assign(values, values + count);
    } catch (...) {
        if (values) alia_free_samples(values);
        throw;
    }
    if (values) alia_free_samples(values);
    return true;
}

int CApiWorkerEngine::synthesize_stream(
    const alia::worker::AudioRequest& request,
    const alia::worker::AudioStreamCallback& callback) {
    struct Context {
        const alia::worker::AudioStreamCallback* callback;
        std::atomic_bool accepted{true};
    } context{&callback};
    const auto adapter = [](const float* samples, int count, void* opaque) {
        auto* context = static_cast<Context*>(opaque);
        if (!context->accepted.load(std::memory_order_acquire)) return;
        bool accepted = false;
        try {
            accepted = samples != nullptr && count > 0 &&
                (*context->callback)(samples, static_cast<size_t>(count));
        } catch (...) {
            accepted = false;
        }
        context->accepted.store(accepted, std::memory_order_release);
    };
    AliaTTSOptions options = alia_tts_options_default();
    options.reference_text = request.has_reference_text ? request.reference_text.c_str() : nullptr;
    options.voice_clone_mode = static_cast<AliaVoiceCloneMode>(request.voice_clone_mode);
    AliaTTSStream* stream = alia_synthesize_stream_ex(
        engine_, request.text.c_str(),
        request.has_reference_audio_path ? request.reference_audio_path.c_str() : nullptr,
        request.has_speaker_name ? request.speaker_name.c_str() : nullptr,
        request.has_instruct_text ? request.instruct_text.c_str() : nullptr,
        request.has_language ? request.language.c_str() : nullptr,
        request.has_config ? &request.config : nullptr,
        &options,
        adapter, &context);
    if (!stream) return -1;
    const int status = alia_stream_wait(stream);
    alia_stream_destroy(stream);
    if (status != ALIA_OK) return -1;
    return context.accepted.load(std::memory_order_acquire) ? 0 : 1;
}

bool CApiWorkerEngine::align(
    const alia::worker::AlignmentRequest& request,
    std::vector<alia::worker::AlignedWordResult>& output) {
    local_error_code_ = ALIA_OK;
    local_error_message_.clear();
    AliaAlignedWord* words = nullptr;
    int count = 0;
    int status = ALIA_ERR_RUNTIME;
    if (request.method == alia::worker::AlignmentMethod::File) {
        AudioBuffer audio;
        std::string load_error;
        if (!load_audio(request.audio_path, audio, &load_error)) {
            local_error_code_ = ALIA_ERR_INVALID_ARGUMENT;
            local_error_message_ = load_error.empty() ? "Failed to decode audio file for alignment" : load_error;
            output.clear();
            return false;
        }
        std::vector<float> mono;
        if (audio.channels > 1) {
            const size_t frames = audio.samples.size() / static_cast<size_t>(audio.channels);
            mono.resize(frames);
            for (size_t i = 0; i < frames; ++i) {
                float sum = 0.0f;
                for (int c = 0; c < audio.channels; ++c) {
                    sum += audio.samples[i * static_cast<size_t>(audio.channels) + static_cast<size_t>(c)];
                }
                mono[i] = sum / static_cast<float>(audio.channels);
            }
        } else {
            mono = std::move(audio.samples);
        }
        if (mono.empty() || audio.sample_rate <= 0 ||
            mono.size() > static_cast<size_t>((std::numeric_limits<int>::max)())) {
            local_error_code_ = ALIA_ERR_INVALID_ARGUMENT;
            local_error_message_ = "Decoded audio for alignment is empty or invalid";
            output.clear();
            return false;
        }
        status = alia_align(
            engine_, mono.data(), static_cast<int>(mono.size()),
            audio.sample_rate, request.text.c_str(), request.language.c_str(),
            &words, &count);
    } else if (request.method == alia::worker::AlignmentMethod::Text) {
        status = alia_align(
            engine_, request.samples.data(), static_cast<int>(request.samples.size()),
            request.sample_rate, request.text.c_str(), request.language.c_str(),
            &words, &count);
    } else {
        std::vector<const char*> pointers;
        pointers.reserve(request.words.size());
        for (const std::string& word : request.words) pointers.push_back(word.c_str());
        status = alia_align_words(
            engine_, request.samples.data(), static_cast<int>(request.samples.size()),
            request.sample_rate, pointers.data(), static_cast<int>(pointers.size()),
            &words, &count);
    }
    if (status != ALIA_OK || count < 0 || (count > 0 && words == nullptr)) {
        if (words) alia_free_aligned_words(words, count > 0 ? count : 0);
        output.clear();
        return false;
    }
    try {
        output.clear();
        output.reserve(static_cast<size_t>(count));
        for (int index = 0; index < count; ++index) {
            if (!words[index].text) {
                alia_free_aligned_words(words, count);
                output.clear();
                return false;
            }
            output.push_back({words[index].text, words[index].start_ms, words[index].end_ms});
        }
    } catch (...) {
        if (words) alia_free_aligned_words(words, count);
        throw;
    }
    if (words) alia_free_aligned_words(words, count);
    return true;
}

bool CApiWorkerEngine::detect(const alia::worker::DetectionRequest& request,
            std::vector<alia::worker::DetectionResult>& output) {
    AliaDetection* detections = nullptr;
    int count = 0;
    int status = ALIA_ERR_INVALID_ARGUMENT;
    if (request.method == alia::worker::DetectionMethod::File) {
        status = alia_detect_file(engine_, request.path.c_str(), &request.config,
                                  &detections, &count);
    } else if (request.method == alia::worker::DetectionMethod::Encoded) {
        status = alia_detect_encoded(engine_, request.bytes.data(), request.bytes.size(),
                                     &request.config, &detections, &count);
    } else {
        status = alia_detect_pixels(engine_, request.bytes.data(), request.bytes.size(),
                                    request.width, request.height, request.row_stride,
                                    request.pixel_format, &request.config,
                                    &detections, &count);
    }
    if (status != ALIA_OK) {
        if (detections) alia_free_detections(detections, count);
        return false;
    }
    try {
        output.clear();
        output.reserve(static_cast<size_t>(count));
        for (int index = 0; index < count; ++index) {
            alia::worker::DetectionResult value;
            value.x1 = detections[index].x1; value.y1 = detections[index].y1;
            value.x2 = detections[index].x2; value.y2 = detections[index].y2;
            value.confidence = detections[index].confidence;
            value.class_id = detections[index].class_id;
            value.class_name = detections[index].class_name ? detections[index].class_name : "";
            output.push_back(std::move(value));
        }
    } catch (...) {
        alia_free_detections(detections, count);
        throw;
    }
    alia_free_detections(detections, count);
    return true;
}

} // namespace alia::worker
