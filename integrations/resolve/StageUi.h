#pragma once

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <atomic>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace stage_ui {

std::wstring widen(std::string_view utf8);
std::string narrow(std::wstring_view wide);

// A dark, Stage-styled progress window that runs on its own thread. Resolve's
// UI thread may be busy while a source loads, so this window keeps animating.
class ProgressWindow {
public:
    ProgressWindow(HWND owner, std::wstring title, std::vector<std::wstring> steps);
    ~ProgressWindow();
    ProgressWindow(const ProgressWindow&) = delete;
    ProgressWindow& operator=(const ProgressWindow&) = delete;

    bool visible() const { return window_ready_.load(); }
    bool cancelled() const { return cancelled_.load(); }
    // Marks the steps before `index` as complete and animates step `index`.
    void set_step(int index);
    // A percentage between 0 and 100, or -1 for an animated bar.
    void set_percent(int percent);
    void set_detail(std::wstring detail);
    void close();

private:
    struct State;
    static LRESULT CALLBACK procedure(HWND window, UINT message, WPARAM wparam, LPARAM lparam);
    void run(HWND owner);
    void paint(HWND window, HDC target);

    std::shared_ptr<State> state_;
    std::atomic_bool cancelled_{false};
    std::atomic_bool window_ready_{false};
    std::atomic<HWND> window_{nullptr};
    std::thread thread_;
};

// Fills `pixels` (top-down RGBA8) with the generator's "choose a source" card.
void draw_empty_state(int width, int height, std::vector<std::uint8_t>& pixels);

// A small JSON reader for the worker's replies.
struct Json {
    enum class Type { null, boolean, number, string, array, object } type = Type::null;
    bool boolean = false;
    double number = 0;
    std::string string;
    std::vector<Json> array;
    std::map<std::string, Json> object;

    static std::optional<Json> parse(std::string_view text);
    const Json& operator[](const std::string& key) const;
    std::string text(const std::string& fallback = {}) const;
    double num(double fallback = 0) const { return type == Type::number ? number : fallback; }
    bool flag() const { return type == Type::boolean && boolean; }
};

} // namespace stage_ui
