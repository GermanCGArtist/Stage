#pragma once

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

class StageWorker {
public:
    enum class Result { frame, cancelled, error };
    enum class LoadPhase : std::uint8_t { idle, source, graphics, assets, world, frame };

    StageWorker() = default;
    ~StageWorker();
    StageWorker(const StageWorker&) = delete;
    StageWorker& operator=(const StageWorker&) = delete;

    Result render(const std::filesystem::path& executable, const std::string& request,
                  std::size_t frame_bytes, const std::function<bool()>& cancelled,
                  const std::function<void(LoadPhase)>& progress = {});

    // Sends a non-frame request. On success, `reply` holds the worker's JSON answer.
    Result command(const std::filesystem::path& executable, const std::string& request,
                   const std::function<bool()>& cancelled,
                   const std::function<void(int)>& percent = {},
                   std::chrono::seconds timeout = std::chrono::seconds(900));

    std::vector<std::uint8_t> pixels;
    float base_angles[2]{};
    std::string error;
    // JSON that describes the most recently loaded source.
    std::string info;
    std::string reply;

private:
    struct Handle {
        HANDLE value = nullptr;
        ~Handle() { reset(); }
        void reset() {
            if (value) CloseHandle(value);
            value = nullptr;
        }
    };

    bool start(const std::filesystem::path& executable);
    bool send(const std::filesystem::path& executable, const std::string& request);
    // Reads progress messages until a final response header arrives.
    bool read_header(std::uint8_t& status, std::uint32_t& size, const std::function<bool()>& cancelled,
                     std::chrono::steady_clock::time_point deadline,
                     const std::function<void(LoadPhase)>& progress,
                     const std::function<void(int)>& percent);
    void stop();
    bool read(void* output, std::size_t length, const std::function<bool()>& cancelled,
              std::chrono::steady_clock::time_point deadline);

    Handle process_;
    Handle input_;
    Handle output_;
    Handle output_ready_;
};
