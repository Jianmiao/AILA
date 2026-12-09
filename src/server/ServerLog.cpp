#include "server/ServerLog.hpp"

#ifdef _WIN32
#include <Windows.h>
#else
#include <chrono>
#include <ctime>
#endif
#include <json/json.h>
#include <trantor/utils/Logger.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <iostream>
#include <sstream>

namespace alia::server {
namespace {

std::string LowerAscii(std::string_view value) {
    std::string out;
    out.reserve(value.size());
    for (const unsigned char ch : value) {
        out.push_back(static_cast<char>(std::tolower(ch)));
    }
    return out;
}

std::string FormatLocalTimestamp() {
#ifndef _WIN32
    const auto now = std::chrono::system_clock::now();
    const std::time_t seconds = std::chrono::system_clock::to_time_t(now);
    const auto millis = std::chrono::duration_cast<std::chrono::milliseconds>(
        now.time_since_epoch()).count() % 1000;
    std::tm local{};
    localtime_r(&seconds, &local);
    char buf[48];
    std::snprintf(buf, sizeof(buf), "%04d-%02d-%02d %02d:%02d:%02d.%03d",
                  local.tm_year + 1900, local.tm_mon + 1, local.tm_mday,
                  local.tm_hour, local.tm_min, local.tm_sec, static_cast<int>(millis));
    return std::string(buf);
#else
    SYSTEMTIME st{};
    GetLocalTime(&st);
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%04u-%02u-%02u %02u:%02u:%02u.%03u",
                  static_cast<unsigned>(st.wYear),
                  static_cast<unsigned>(st.wMonth),
                  static_cast<unsigned>(st.wDay),
                  static_cast<unsigned>(st.wHour),
                  static_cast<unsigned>(st.wMinute),
                  static_cast<unsigned>(st.wSecond),
                  static_cast<unsigned>(st.wMilliseconds));
    return std::string(buf);
#endif
}

std::string SanitizeLogText(std::string_view raw) {
    while (!raw.empty() && (raw.back() == '\n' || raw.back() == '\r')) {
        raw.remove_suffix(1);
    }
    std::string out;
    out.reserve(raw.size());
    for (const char ch : raw) {
        if (ch == '\0') {
            continue;
        }
        if (ch == '\r') {
            continue;
        }
        if (ch == '\n') {
            out.append(" | ");
            continue;
        }
        out.push_back(ch);
    }
    return out;
}

void BridgeAliaLogCallback(int level, const char* message, void*) {
    if (!message) return;
    DefaultServerLog().Log(ClampWorkerLogLevel(level), "alia", message);
}

trantor::Logger::LogLevel ToTrantorLevel(alia::LogLevel level) noexcept {
    switch (level) {
        case alia::LogLevel::Verbose: return trantor::Logger::kTrace;
        case alia::LogLevel::Debug:   return trantor::Logger::kDebug;
        case alia::LogLevel::Info:    return trantor::Logger::kInfo;
        case alia::LogLevel::Warning: return trantor::Logger::kWarn;
        case alia::LogLevel::Error:   return trantor::Logger::kError;
    }
    return trantor::Logger::kWarn;
}

alia::LogLevel ParseTrantorLogLevel(std::string_view line) noexcept {
    if (line.find(" FATAL ") != std::string_view::npos || line.find(" ERROR ") != std::string_view::npos) {
        return alia::LogLevel::Error;
    }
    if (line.find(" WARN ") != std::string_view::npos) {
        return alia::LogLevel::Warning;
    }
    if (line.find(" INFO ") != std::string_view::npos) {
        return alia::LogLevel::Info;
    }
    if (line.find(" DEBUG ") != std::string_view::npos) {
        return alia::LogLevel::Debug;
    }
    if (line.find(" TRACE ") != std::string_view::npos) {
        return alia::LogLevel::Verbose;
    }
    return alia::LogLevel::Info;
}

} // namespace

bool IsValidLogLevelName(std::string_view value) noexcept {
    return value == "verbose" || value == "debug" || value == "info" ||
           value == "warning" || value == "error";
}

std::optional<alia::LogLevel> TryParseLogLevel(std::string_view value) noexcept {
    const std::string lower = LowerAscii(value);
    if (lower == "verbose" || lower == "trace" || lower == "-1") return alia::LogLevel::Verbose;
    if (lower == "debug" || lower == "0") return alia::LogLevel::Debug;
    if (lower == "info" || lower == "1") return alia::LogLevel::Info;
    if (lower == "warning" || lower == "warn" || lower == "2") return alia::LogLevel::Warning;
    if (lower == "error" || lower == "3") return alia::LogLevel::Error;
    return std::nullopt;
}

std::string CanonicalLogLevelName(alia::LogLevel level) noexcept {
    return alia::log_level_name(level);
}

std::string UpperLogLevelName(alia::LogLevel level) noexcept {
    switch (level) {
        case alia::LogLevel::Verbose: return "VERBOSE";
        case alia::LogLevel::Debug:   return "DEBUG";
        case alia::LogLevel::Info:    return "INFO";
        case alia::LogLevel::Warning: return "WARNING";
        case alia::LogLevel::Error:   return "ERROR";
    }
    return "INFO";
}

alia::LogLevel ClampWorkerLogLevel(int rawLevel) noexcept {
    if (rawLevel <= static_cast<int>(alia::LogLevel::Verbose)) return alia::LogLevel::Verbose;
    if (rawLevel == static_cast<int>(alia::LogLevel::Debug)) return alia::LogLevel::Debug;
    if (rawLevel == static_cast<int>(alia::LogLevel::Info)) return alia::LogLevel::Info;
    if (rawLevel == static_cast<int>(alia::LogLevel::Warning)) return alia::LogLevel::Warning;
    return alia::LogLevel::Error;
}

ServerLog::ServerLog(size_t maxEntries, bool stderrEnabled)
    : maxEntries_(std::max<size_t>(1, maxEntries)), stderrEnabled_(stderrEnabled) {}

ServerLog::~ServerLog() {
    CloseFile();
}

void ServerLog::SetLevel(alia::LogLevel level) noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    minLevel_ = level;
}

alia::LogLevel ServerLog::Level() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return minLevel_;
}

void ServerLog::SetStderrEnabled(bool enabled) noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    stderrEnabled_ = enabled;
}

bool ServerLog::OpenFile(const std::filesystem::path& path, std::string* errorOut) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (file_.is_open()) {
        file_.flush();
        file_.close();
    }
    filePath_.clear();
    if (path.empty()) {
        return true;
    }
    std::error_code ec;
    const auto parent = path.parent_path();
    if (!parent.empty()) {
        std::filesystem::create_directories(parent, ec);
        if (ec) {
            if (errorOut) *errorOut = "Cannot create log directory: " + ec.message();
            return false;
        }
    }
    file_.open(path, std::ios::binary | std::ios::app);
    if (!file_) {
        if (errorOut) *errorOut = "Cannot open log file: " + path.u8string();
        return false;
    }
    filePath_ = path;
    return true;
}

void ServerLog::CloseFile() noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    if (file_.is_open()) {
        file_.flush();
        file_.close();
    }
    filePath_.clear();
}

std::filesystem::path ServerLog::FilePath() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return filePath_;
}

void ServerLog::Log(alia::LogLevel level, std::string_view source, std::string_view message) {
    const std::string cleanMsg = SanitizeLogText(message);
    if (cleanMsg.empty()) {
        return;
    }
    const std::string cleanSrc = source.empty() ? std::string("server") : SanitizeLogText(source);
    const std::string ts = FormatLocalTimestamp();
    const std::string levelLower = CanonicalLogLevelName(level);
    const std::string levelUpper = UpperLogLevelName(level);

    std::string formatted;
    formatted.reserve(ts.size() + levelUpper.size() + cleanSrc.size() + cleanMsg.size() + 12);
    formatted.push_back('[');
    formatted.append(ts);
    formatted.append("] [");
    formatted.append(levelUpper);
    formatted.append("] [");
    formatted.append(cleanSrc);
    formatted.append("] ");
    formatted.append(cleanMsg);
    formatted.push_back('\n');

    ServerLogEntry observedCopy;
    Observer observerCopy;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (static_cast<int>(level) < static_cast<int>(minLevel_)) {
            return;
        }

        ServerLogEntry entry;
        entry.seq = nextSeq_++;
        entry.timestamp = ts;
        entry.level = levelLower;
        entry.source = cleanSrc;
        entry.message = cleanMsg;
        entry.numericLevel = static_cast<int>(level);

        if (observer_) {
            observedCopy = entry;
            observerCopy = observer_;
        }

        if (entries_.size() >= maxEntries_) {
            entries_.pop_front();
        }
        entries_.push_back(std::move(entry));

        if (stderrEnabled_) {
            std::cerr.write(formatted.data(), static_cast<std::streamsize>(formatted.size()));
            std::cerr.flush();
        }
        if (file_.is_open()) {
            file_.write(formatted.data(), static_cast<std::streamsize>(formatted.size()));
            file_.flush();
        }
    }
    if (observerCopy) {
        try {
            observerCopy(observedCopy);
        } catch (...) {}
    }
}

std::vector<ServerLogEntry> ServerLog::Query(uint64_t sinceSeq,
                                             size_t limit,
                                             std::optional<alia::LogLevel> minLevel,
                                             uint64_t* latestSeqOut) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (latestSeqOut) {
        *latestSeqOut = nextSeq_ > 1 ? nextSeq_ - 1 : 0;
    }
    const size_t boundedLimit = std::min<size_t>(std::max<size_t>(1, limit), maxEntries_);
    std::vector<ServerLogEntry> result;
    result.reserve(std::min(entries_.size(), boundedLimit));
    for (const auto& entry : entries_) {
        if (entry.seq <= sinceSeq) {
            continue;
        }
        if (minLevel && entry.numericLevel < static_cast<int>(*minLevel)) {
            continue;
        }
        result.push_back(entry);
    }
    if (result.size() > boundedLimit) {
        result.erase(result.begin(), result.begin() + static_cast<std::ptrdiff_t>(result.size() - boundedLimit));
    }
    return result;
}

Json::Value ServerLog::QueryJson(uint64_t sinceSeq,
                                 size_t limit,
                                 std::optional<alia::LogLevel> minLevel) const {
    uint64_t latestSeq = 0;
    const auto items = Query(sinceSeq, limit, minLevel, &latestSeq);
    Json::Value root(Json::objectValue);
    root["latest_seq"] = Json::UInt64(latestSeq);
    root["level"] = CanonicalLogLevelName(Level());
    Json::Value arr(Json::arrayValue);
    for (const auto& item : items) {
        Json::Value obj(Json::objectValue);
        obj["seq"] = Json::UInt64(item.seq);
        obj["timestamp"] = item.timestamp;
        obj["level"] = item.level;
        obj["source"] = item.source;
        obj["message"] = item.message;
        arr.append(std::move(obj));
    }
    root["entries"] = std::move(arr);
    return root;
}

void ServerLog::Clear() noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    entries_.clear();
}

void ServerLog::SetObserver(Observer observer) {
    std::lock_guard<std::mutex> lock(mutex_);
    observer_ = std::move(observer);
}

std::optional<ServerLogEntry> ServerLog::LatestEntry() const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (entries_.empty()) return std::nullopt;
    return entries_.back();
}

ServerLog& DefaultServerLog() {
    static ServerLog instance(ServerLog::kDefaultMaxEntries, true);
    return instance;
}

void InstallAliaLogBridge() {
    alia::set_log_callback(&BridgeAliaLogCallback, nullptr);
}

void InstallTrantorLogBridge() {
    trantor::Logger::setOutputFunction(
        [](const char* msg, const uint64_t len) {
            if (!msg || len == 0) return;
            std::string_view sv(msg, static_cast<size_t>(len));
            const auto lv = ParseTrantorLogLevel(sv);
            DefaultServerLog().Log(lv, "http", sv);
        },
        []() {});
}

void SyncLogLevelsToRuntime(alia::LogLevel level) {
    DefaultServerLog().SetLevel(level);
    alia::set_log_level(level);
    // Keep Trantor at Warn unless server is Info/Debug/Verbose, where Info is still noisy?
    // Actually Trantor kInfo logs socket/drogon info; let's map Warning/Error -> kWarn/kError,
    // Info -> kWarn (to avoid noisy Drogon startup/connection spam at Info), Debug -> kDebug, Verbose -> kTrace!
    const trantor::Logger::LogLevel trantorLv =
        (level == alia::LogLevel::Info) ? trantor::Logger::kWarn : ToTrantorLevel(level);
    trantor::Logger::setLogLevel(trantorLv);
}

} // namespace alia::server
