#include "StageWorker.h"

#include <algorithm>
#include <array>
#include <atomic>

using namespace std::chrono_literals;

namespace {
constexpr DWORD pipe_buffer_bytes = 64 * 1024;
constexpr DWORD read_chunk_bytes = 1024 * 1024;
constexpr auto abort_check_interval = 10ms;
std::atomic_uint64_t pipe_sequence{0};
}

StageWorker::~StageWorker() { stop(); }

bool StageWorker::start(const std::filesystem::path& executable) {
    auto failure = [&](const char* description) {
        const auto last_error = GetLastError();
        error = std::string(description) + " (Windows error " + std::to_string(last_error) + ")";
        stop();
        return false;
    };
    if (!std::filesystem::is_regular_file(executable)) {
        error = "The Stage render worker executable is missing from the OpenFX bundle.";
        return false;
    }

    SECURITY_ATTRIBUTES inheritable{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
    Handle child_input;
    Handle child_output;
    Handle child_errors;
    child_errors.value = CreateFileW(L"NUL", GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                     &inheritable, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (child_errors.value == INVALID_HANDLE_VALUE) {
        child_errors.value = nullptr;
        return failure("Could not redirect Stage worker diagnostics");
    }
    if (!CreatePipe(&child_input.value, &input_.value, &inheritable, pipe_buffer_bytes)
        || !SetHandleInformation(input_.value, HANDLE_FLAG_INHERIT, 0)) {
        return failure("Could not create the Stage worker input pipe");
    }

    // The host waits on overlapped reads. The inherited stdout handle is synchronous.
    const auto pipe_name = L"\\\\.\\pipe\\Stage.Resolve." + std::to_wstring(GetCurrentProcessId())
        + L"." + std::to_wstring(GetTickCount64()) + L"." + std::to_wstring(pipe_sequence++);
    output_.value = CreateNamedPipeW(pipe_name.c_str(),
        PIPE_ACCESS_INBOUND | FILE_FLAG_OVERLAPPED | FILE_FLAG_FIRST_PIPE_INSTANCE,
        PIPE_TYPE_BYTE | PIPE_REJECT_REMOTE_CLIENTS, 1, 0, pipe_buffer_bytes, 0, nullptr);
    if (output_.value == INVALID_HANDLE_VALUE) {
        output_.value = nullptr;
        return failure("Could not create the Stage worker output pipe");
    }
    child_output.value = CreateFileW(pipe_name.c_str(), GENERIC_WRITE, 0, &inheritable,
        OPEN_EXISTING, SECURITY_SQOS_PRESENT | SECURITY_IDENTIFICATION, nullptr);
    if (child_output.value == INVALID_HANDLE_VALUE) {
        child_output.value = nullptr;
        return failure("Could not open the Stage worker output pipe");
    }
    output_ready_.value = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (!output_ready_.value) {
        return failure("Could not create the Stage worker output event");
    }

    SIZE_T bytes = 0;
    InitializeProcThreadAttributeList(nullptr, 1, 0, &bytes);
    std::vector<std::max_align_t> storage((bytes + sizeof(std::max_align_t) - 1) / sizeof(std::max_align_t));
    auto* attributes = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(storage.data());
    if (!InitializeProcThreadAttributeList(attributes, 1, 0, &bytes)) {
        return failure("Could not initialize the Stage worker process");
    }
    HANDLE handles[] = {child_input.value, child_output.value, child_errors.value};
    PROCESS_INFORMATION process{};
    STARTUPINFOEXW startup{};
    startup.StartupInfo.cb = sizeof(startup);
    startup.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
    startup.StartupInfo.hStdInput = child_input.value;
    startup.StartupInfo.hStdOutput = child_output.value;
    startup.StartupInfo.hStdError = child_errors.value;
    startup.lpAttributeList = attributes;
    std::wstring command = L"\"" + executable.wstring() + L"\"";
    const bool created = UpdateProcThreadAttribute(attributes, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
                         handles, sizeof(handles), nullptr, nullptr)
        && CreateProcessW(executable.c_str(), command.data(), nullptr, nullptr, TRUE,
                          EXTENDED_STARTUPINFO_PRESENT | CREATE_NO_WINDOW, nullptr,
                          executable.parent_path().c_str(), &startup.StartupInfo, &process);
    const auto last_error = GetLastError();
    DeleteProcThreadAttributeList(attributes);
    if (!created) {
        SetLastError(last_error);
        return failure("Could not launch the Stage render worker");
    }
    process_.value = process.hProcess;
    CloseHandle(process.hThread);
    return true;
}

void StageWorker::stop() {
    input_.reset();
    output_.reset();
    output_ready_.reset();
    if (process_.value && WaitForSingleObject(process_.value, 100) == WAIT_TIMEOUT) {
        TerminateProcess(process_.value, 1);
        WaitForSingleObject(process_.value, 1000);
    }
    process_.reset();
}

bool StageWorker::read(void* output, std::size_t length, const std::function<bool()>& cancelled,
                       std::chrono::steady_clock::time_point deadline) {
    auto* target = static_cast<std::uint8_t*>(output);
    const auto timed_out = [&]() {
        return std::chrono::steady_clock::now() >= deadline;
    };
    const auto timeout = [&]() {
        error = "The Stage render worker timed out on this frame.";
        return false;
    };
    while (length > 0) {
        if (cancelled()) return false;
        if (timed_out()) return timeout();
        OVERLAPPED operation{};
        operation.hEvent = output_ready_.value;
        if (!ResetEvent(operation.hEvent)) break;
        const auto count = static_cast<DWORD>(std::min<std::size_t>(length, read_chunk_bytes));
        if (!ReadFile(output_.value, target, count, nullptr, &operation)) {
            if (GetLastError() != ERROR_IO_PENDING) break;
            DWORD wait_status;
            do {
                wait_status = WaitForSingleObject(operation.hEvent,
                    static_cast<DWORD>(abort_check_interval.count()));
            } while (wait_status == WAIT_TIMEOUT && !cancelled() && !timed_out());
            if (wait_status != WAIT_OBJECT_0) {
                CancelIoEx(output_.value, &operation);
                // Wait for cancellation to finish before releasing the buffer and OVERLAPPED.
                DWORD ignored = 0;
                GetOverlappedResult(output_.value, &operation, &ignored, TRUE);
                if (wait_status == WAIT_TIMEOUT && timed_out()) return timeout();
                if (wait_status == WAIT_FAILED) error = "Could not wait for the Stage worker response.";
                return false;
            }
        }
        DWORD received = 0;
        if (!GetOverlappedResult(output_.value, &operation, &received, FALSE)
            || !received) break;
        target += received;
        length -= received;
    }
    if (!length) return true;
    error = "The Stage render worker exited before sending a complete frame.";
    return false;
}

bool StageWorker::send(const std::filesystem::path& executable, const std::string& request) {
    error.clear();
    // An idle worker exits by itself to free its memory, so a failed write to an old one starts another.
    for (;;) {
        if (process_.value && WaitForSingleObject(process_.value, 0) == WAIT_OBJECT_0) stop();
        const bool reused = process_.value != nullptr;
        if (!reused && !start(executable)) return false;
        DWORD written = 0;
        if (WriteFile(input_.value, request.data(), static_cast<DWORD>(request.size()), &written, nullptr)
            && written == request.size()) return true;
        stop();
        if (!reused) {
            error = "Could not send the request to the Stage worker.";
            return false;
        }
    }
}

bool StageWorker::read_header(std::uint8_t& status, std::uint32_t& size,
                              const std::function<bool()>& cancelled,
                              std::chrono::steady_clock::time_point deadline,
                              const std::function<void(LoadPhase)>& progress,
                              const std::function<void(int)>& percent) {
    std::array<std::uint8_t, 5> header{};
    auto last_phase = LoadPhase::idle;
    for (;;) {
        if (!read(header.data(), header.size(), cancelled, deadline)) return false;
        status = header[0];
        size = std::uint32_t(header[1]) | (std::uint32_t(header[2]) << 8)
            | (std::uint32_t(header[3]) << 16) | (std::uint32_t(header[4]) << 24);
        if ((status == 2 || status == 4) && size == 1) {
            std::uint8_t value = 0;
            if (!read(&value, 1, cancelled, deadline)) return false;
            if (status == 2) {
                const auto phase = static_cast<LoadPhase>(value);
                if (phase <= last_phase || phase > LoadPhase::frame) {
                    error = "The Stage worker returned an invalid loading phase.";
                    return false;
                }
                last_phase = phase;
                if (progress) progress(phase);
            } else if (percent) {
                percent(std::min<int>(value, 100));
            }
            continue;
        }
        if (status == 5 && size <= 64 * 1024) {
            std::string text(size, '\0');
            if (!read(text.data(), text.size(), cancelled, deadline)) return false;
            info = std::move(text);
            continue;
        }
        return true;
    }
}

StageWorker::Result StageWorker::command(const std::filesystem::path& executable, const std::string& request,
                                        const std::function<bool()>& cancelled,
                                        const std::function<void(int)>& percent,
                                        std::chrono::seconds timeout) {
    reply.clear();
    if (cancelled()) return Result::cancelled;
    if (!send(executable, request)) return Result::error;
    auto failed = [&]() {
        stop();
        return cancelled() ? Result::cancelled : Result::error;
    };
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    std::uint8_t status = 0;
    std::uint32_t size = 0;
    if (!read_header(status, size, cancelled, deadline, {}, percent)) return failed();
    if ((status == 1 || status == 3) && size <= 1024 * 1024) {
        std::string text(size, '\0');
        if (!read(text.data(), text.size(), cancelled, deadline)) return failed();
        if (status == 3) {
            reply = std::move(text);
            return Result::frame;
        }
        error = std::move(text);
        return Result::error;
    }
    error = "The Stage worker returned an unexpected response. Reinstall Stage for Resolve.";
    return failed();
}

StageWorker::Result StageWorker::render(const std::filesystem::path& executable, const std::string& request,
                                       std::size_t frame_bytes, const std::function<bool()>& cancelled,
                                       const std::function<void(LoadPhase)>& progress) {
    if (cancelled()) return Result::cancelled;
    if (!send(executable, request)) return Result::error;
    auto failed = [&]() {
        stop();
        return cancelled() ? Result::cancelled : Result::error;
    };
    const auto deadline = std::chrono::steady_clock::now() + 300s;
    std::uint8_t status = 0;
    std::uint32_t payload_size = 0;
    if (!read_header(status, payload_size, cancelled, deadline, progress, {})) return failed();
    if (status == 0 && payload_size == frame_bytes + sizeof(base_angles)) {
        pixels.resize(frame_bytes);
        if (!read(base_angles, sizeof(base_angles), cancelled, deadline)) return failed();
        return read(pixels.data(), pixels.size(), cancelled, deadline) ? Result::frame : failed();
    }
    if (status == 1 && payload_size <= 64 * 1024) {
        std::string message(payload_size, '\0');
        if (!read(message.data(), message.size(), cancelled, deadline)) return failed();
        error = std::move(message);
        return Result::error;
    }
    error = "The Stage worker returned an unexpected response. Reinstall Stage for Resolve.";
    return failed();
}
