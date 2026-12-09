#pragma pack(push, 1)
#include "alia_inference.h"
struct CallerPacking { char byte; double value; };
_Static_assert(sizeof(struct CallerPacking) == 9, "Public header must restore caller packing");
#pragma pack(pop)

#include <stddef.h>
#include <string.h>

/* These assertions run in a C translation unit, independent of C++ types. */
_Static_assert(sizeof(void*) == 8, "This Windows ABI fixture targets x64");
_Static_assert(sizeof(AliaInferenceClientHandle) == 8, "Handle width");
_Static_assert(sizeof(AliaInferenceError) == 1044, "Error layout");
_Static_assert(sizeof(AliaInferenceClientOptions) == 104, "Client options layout");
_Static_assert(sizeof(AliaInferenceModelOptions) == 88, "Model options layout");
_Static_assert(sizeof(AliaInferenceRequestOptions) == 152, "Request options layout");
_Static_assert(sizeof(AliaInferenceRequestPolicy) == 32, "Request policy layout");
_Static_assert(offsetof(AliaInferenceRequestPolicy, prefill_logits_policy) == 16, "Policy extension uses a reserved slot");
_Static_assert(sizeof(AliaInferenceProgress) == 1072, "Progress layout");
_Static_assert(sizeof(AliaInferenceEvent) == 1120, "Event layout");
_Static_assert(sizeof(AliaInferenceClientInfo) == 1160, "Client info layout");
_Static_assert(sizeof(AliaInferenceRuntimeMemoryInfo) == 120, "Runtime memory layout");
_Static_assert(offsetof(AliaInferenceRuntimeMemoryInfo, device_bytes) == 16, "Memory counter alignment");
_Static_assert(offsetof(AliaInferenceRuntimeMemoryInfo, epoch) == 80, "Memory epoch offset");
_Static_assert(sizeof(AliaInferenceLogEvent) == 1096, "Log event layout");
_Static_assert(offsetof(AliaInferenceLogEvent, event_ordinal) == 8, "Log ordinal alignment");
_Static_assert(offsetof(AliaInferenceLogEvent, message) == 65, "Log message offset");
_Static_assert(sizeof(AliaInferenceModelInfo) == 120, "Model info layout");
_Static_assert(sizeof(AliaInferenceSessionInfo) == 88, "Session info layout");
_Static_assert(sizeof(AliaInferenceRequestInfo) == 1160, "Request info layout");
_Static_assert(offsetof(AliaInferenceRequestOptions, stop_token_ids) == 80, "Pointer alignment");
_Static_assert(offsetof(AliaInferenceEvent, progress) == 48, "Embedded progress offset");
_Static_assert(ALIA_INFERENCE_QWEN3_NF4 == 1, "Qwen3 NF4 backend value");
_Static_assert(ALIA_INFERENCE_QWEN35_NF4 == 2, "Qwen3.5 NF4 backend value");
_Static_assert(ALIA_INFERENCE_QWEN35_BF16 == 3, "Qwen3.5 BF16 backend value");
_Static_assert(ALIA_INFERENCE_QWEN4EXP_NF4 == 4, "Qwen4Exp NF4 backend value");
_Static_assert(ALIA_INFERENCE_QWEN3_BF16 == 5, "Qwen3 BF16 backend value");

int alia_inference_c_header_checks(void) {
    struct ExtendedClient {
        AliaInferenceClientOptions options;
        uint64_t tail;
    } client;
    AliaInferenceRequestOptions request;
    AliaInferenceModelOptions model;
    AliaInferenceError error = {sizeof(error), ALIA_INFERENCE_ABI_VERSION};
    AliaInferenceSessionInfo session = {sizeof(session), ALIA_INFERENCE_ABI_VERSION};
    AliaInferenceLogEvent log = {sizeof(log), ALIA_INFERENCE_ABI_VERSION};
    AliaInferenceRuntimeMemoryInfo memory = {sizeof(memory), ALIA_INFERENCE_ABI_VERSION};
    AliaInferenceClientHandle handle = 123;
    memset(&client, 0xa5, sizeof(client));
    if (alia_inference_abi_version() != ALIA_INFERENCE_ABI_VERSION) return 1;
    if (!alia_inference_build_id() || !alia_inference_build_id()[0]) return 2;
    if (alia_inference_default_client_options(&client.options, sizeof(client)) != ALIA_INFERENCE_OK) return 3;
    if (client.options.struct_size != sizeof(client) || client.tail != UINT64_C(0xa5a5a5a5a5a5a5a5)) return 4;
    if (alia_inference_default_request_options(&request, sizeof(request)) != ALIA_INFERENCE_OK) return 5;
    if (request.thinking_budget_tokens != -1 || request.thinking_open_token_id != -1 ||
        request.thinking_close_token_id != -1 || request.thinking_close_token_count || request.stop_token_ids) return 6;
    if (alia_inference_default_model_options(&model, sizeof(model)) != ALIA_INFERENCE_OK) return 7;
    if (alia_inference_default_model_options(&model, sizeof(model) - 1) != ALIA_INFERENCE_INVALID_ARGUMENT) return 8;
    if (model.struct_size != sizeof(model) || model.max_sequence_length != 4096) return 9;
    if (alia_inference_client_start(NULL, NULL, &client.options, &handle, &error) != ALIA_INFERENCE_INVALID_ARGUMENT) return 10;
    if (handle || error.code != ALIA_INFERENCE_INVALID_ARGUMENT || !error.message[0]) return 11;
    if (alia_inference_client_release(0, &error) != ALIA_INFERENCE_OK || error.code || error.message[0]) return 12;
    if (alia_inference_session_reset(0, 0, &session, &error) != ALIA_INFERENCE_INVALID_HANDLE) return 13;
    if (alia_inference_session_truncate(0, 0, 0, &session, &error) != ALIA_INFERENCE_INVALID_HANDLE) return 14;
    if (alia_inference_request_prefill(0, NULL, 0, 1, 0, &handle, &error) != ALIA_INFERENCE_INVALID_HANDLE) return 15;
    if (handle) return 16;
    if (alia_inference_request_submit_with_policy(0, NULL, 0, NULL, NULL, 0, &handle, &error) != ALIA_INFERENCE_INVALID_HANDLE) return 17;
    if (alia_inference_client_read_log(0, 0, &log, &error) != ALIA_INFERENCE_INVALID_HANDLE) return 18;
    if (alia_inference_client_set_log_level(0, 0, 0, &error) != ALIA_INFERENCE_INVALID_HANDLE) return 19;
    if (alia_inference_client_set_log_level(0, 4, 0, &error) != ALIA_INFERENCE_INVALID_ARGUMENT) return 20;
    if (alia_inference_client_query_memory(0, 0, &memory, &error) != ALIA_INFERENCE_INVALID_HANDLE) return 21;
    --memory.struct_size;
    if (alia_inference_client_query_memory(0, 0, &memory, &error) != ALIA_INFERENCE_INVALID_ARGUMENT) return 22;
    handle = 123;
    if (alia_inference_client_start_with_batching("C:/alia-invalid-config", NULL, &client.options,
            0, &handle, &error) != ALIA_INFERENCE_INVALID_ARGUMENT || handle) return 23;
    client.options.max_active_requests = 1;
    handle = 123;
    if (alia_inference_client_start_with_batching("C:/alia-invalid-config", NULL, &client.options,
            2, &handle, &error) != ALIA_INFERENCE_INVALID_ARGUMENT || handle) return 24;
    if (client.tail != UINT64_C(0xa5a5a5a5a5a5a5a5)) return 25;
    client.options.reserved[0] = 1;
    handle = 123;
    if (alia_inference_client_start_with_batching("C:/alia-invalid-config", NULL, &client.options,
            1, &handle, &error) != ALIA_INFERENCE_INVALID_ARGUMENT || handle) return 26;
    return 0;
}
