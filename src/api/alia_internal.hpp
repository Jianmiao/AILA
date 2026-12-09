#pragma once

#include "alia_api.h"

#include <string>

// Internal worker-only hooks into AliaLib's in-process InferenceEngine without
// widening the public AliaShared C ABI export table.
int alia_internal_generate_messages_stream_v2(
    AliaEngine* engine,
    const char* messages_json,
    const AliaGenConfigV2* config,
    AliaTokenCallback callback,
    void* user_data);

void alia_internal_last_generation_stats(
    AliaEngine* engine,
    int* prompt_tokens,
    int* generated_tokens,
    std::string* finish_reason);
