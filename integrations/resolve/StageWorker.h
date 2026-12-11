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

    std::vector<std::uint8_t> pixels;
    float base_angles[2]{};
    std::string error;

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
    void stop();
    bool read(void* output, std::size_t length, const std::function<bool()>& cancelled,
              std::chrono::steady_clock::time_point deadline);

    Handle process_;
    Handle input_;
    Handle output_;
    Handle output_ready_;
};
