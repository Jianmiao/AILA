#pragma once

#include "profile/Profiling.hpp"

#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace Json {
class Value;
}

namespace alia::server {

struct ServerLogEntry {
    uint64_t seq = 0;
    std::string timestamp;
    std::string level;
    std::string source;
    std::string message;
    int numericLevel = 1;
};

bool IsValidLogLevelName(std::string_view value) noexcept;
std::optional<alia::LogLevel> TryParseLogLevel(std::string_view value) noexcept;
std::string CanonicalLogLevelName(alia::LogLevel level) noexcept;
std::string UpperLogLevelName(alia::LogLevel level) noexcept;
alia::LogLevel ClampWorkerLogLevel(int rawLevel) noexcept;

class ServerLog final {
public:
    static constexpr size_t kDefaultMaxEntries = 500;

    explicit ServerLog(size_t maxEntries = kDefaultMaxEntries, bool stderrEnabled = true);
    ~ServerLog();

    ServerLog(const ServerLog&) = delete;
    ServerLog& operator=(const ServerLog&) = delete;

    void SetLevel(alia::LogLevel level) noexcept;
    alia::LogLevel Level() const noexcept;

    void SetStderrEnabled(bool enabled) noexcept;
    bool OpenFile(const std::filesystem::path& path, std::string* errorOut = nullptr);
    void CloseFile() noexcept;
    std::filesystem::path FilePath() const;

    void Log(alia::LogLevel level, std::string_view source, std::string_view message);

    void Verbose(std::string_view source, std::string_view message) { Log(alia::LogLevel::Verbose, source, message); }
    void Debug(std::string_view source, std::string_view message) { Log(alia::LogLevel::Debug, source, message); }
    void Info(std::string_view source, std::string_view message) { Log(alia::LogLevel::Info, source, message); }
    void Warn(std::string_view source, std::string_view message) { Log(alia::LogLevel::Warning, source, message); }
    void Error(std::string_view source, std::string_view message) { Log(alia::LogLevel::Error, source, message); }

    std::vector<ServerLogEntry> Query(uint64_t sinceSeq = 0,
                                      size_t limit = kDefaultMaxEntries,
                                      std::optional<alia::LogLevel> minLevel = std::nullopt,
                                      uint64_t* latestSeqOut = nullptr) const;

    Json::Value QueryJson(uint64_t sinceSeq = 0,
                          size_t limit = kDefaultMaxEntries,
                          std::optional<alia::LogLevel> minLevel = std::nullopt) const;

    void Clear() noexcept;

    using Observer = std::function<void(const ServerLogEntry&)>;
    void SetObserver(Observer observer);
    std::optional<ServerLogEntry> LatestEntry() const;

private:
    const size_t maxEntries_;
    mutable std::mutex mutex_;
    alia::LogLevel minLevel_ = alia::LogLevel::Info;
    bool stderrEnabled_ = true;
    std::filesystem::path filePath_;
    std::ofstream file_;
    std::deque<ServerLogEntry> entries_;
    uint64_t nextSeq_ = 1;
    Observer observer_;
};

ServerLog& DefaultServerLog();
void InstallAliaLogBridge();
void InstallTrantorLogBridge();
void SyncLogLevelsToRuntime(alia::LogLevel level);

} // namespace alia::server
