#pragma once

#include "alia_api.h"

#include <memory>
#include <string_view>

namespace alia::proxy::logging {

struct SourceState;

using Source = std::shared_ptr<SourceState>;

Source create_source();
bool is_active(const Source& source) noexcept;
void invalidate(const Source& source) noexcept;
void await_quiescent(const Source& source) noexcept;
void retire(Source& current, Source& retired_head) noexcept;
void await_quiescent_chain(const Source& retired_head) noexcept;
void deactivate(const Source& source) noexcept;
void set_callback(AliaLogCallback callback, void* user_data) noexcept;
void set_level(int level) noexcept;
int level() noexcept;
void enqueue(const Source& source, int level, std::string_view message) noexcept;

} // namespace alia::proxy::logging
