#include "StageWorker.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <commdlg.h>
#include <cstdio>
#include <cstring>
#include <cwchar>
#include <iomanip>
#include <limits>
#include <locale>
#include <memory>
#include <mutex>
#include <optional>
#include <shlobj.h>
#include <sstream>
#include <string_view>
#include <utility>

#include "ofxImageEffect.h"
#include "ofxDrawSuite.h"
#include "ofxInteract.h"
#include "ofxKeySyms.h"
#include "ofxMessage.h"
#include "ofxParam.h"

namespace {
constexpr char project_parameter[] = "project";
constexpr char browse_parameter[] = "browse";
constexpr char replay_parameter[] = "browseReplay";
constexpr char reload_parameter[] = "reload";
constexpr char revision_parameter[] = "revision";
constexpr char clock_enabled[] = "useClock";
constexpr char rain_enabled[] = "useRain";
constexpr std::size_t max_frame_bytes = 128 * 1024 * 1024;

struct Control {
    const char* name;
    const char* label;
    double initial;
    double minimum;
    double maximum;
    double slider_minimum;
    double slider_maximum;
    double increment;
};

constexpr Control controls[] = {
    {"offset", "Source Offset (s)", 0, -86400, 86400, -60, 60, 0.1},
    {"x", "Camera X Offset", 0, -30000000, 30000000, -128, 128, 0.25},
    {"y", "Camera Y Offset", 0, -4096, 4096, -64, 64, 0.25},
    {"z", "Camera Z Offset", 0, -30000000, 30000000, -128, 128, 0.25},
    {"yaw", "Yaw Offset", 0, -3600, 3600, -180, 180, 0.5},
    {"pitch", "Pitch Offset", 0, -180, 180, -90, 90, 0.5},
    {"roll", "Roll Offset", 0, -3600, 3600, -180, 180, 0.5},
    {"fov", "FOV Offset", 0, -180, 180, -45, 45, 0.5},
    {"exposure", "Exposure Offset (EV)", 0, -16, 16, -4, 4, 0.05},
    {"time_of_day", "Time of Day (h)", 12, 0, 24, 0, 24, 0.1},
    {"rain", "Rain Amount", 0, 0, 1, 0, 1, 0.01},
};

using LoadPhase = StageWorker::LoadPhase;
constexpr const char* load_labels[] = {"", "Opening Stage source", "Starting graphics",
    "Loading Minecraft assets", "Preparing replay and terrain", "Rendering first frame"};
constexpr const wchar_t* wide_load_labels[] = {L"", L"Opening Stage source", L"Starting graphics",
    L"Loading Minecraft assets", L"Preparing replay and terrain", L"Rendering first frame"};
constexpr auto phase_count = static_cast<unsigned>(LoadPhase::frame);

HMODULE module;
OfxHost* host;
const OfxPropertySuiteV1* props;
const OfxImageEffectSuiteV1* effects;
const OfxParameterSuiteV1* params;
const OfxMessageSuiteV2* messages;
const OfxInteractSuiteV1* interacts;
const OfxDrawSuiteV1* draw;

void trace(const char* event, double value = 0) {
    wchar_t file[1024];
    const auto count = GetEnvironmentVariableW(L"STAGE_RESOLVE_TRACE", file, static_cast<DWORD>(std::size(file)));
    if (!count || count >= std::size(file)) return;
    FILE* out = nullptr;
    if (_wfopen_s(&out, file, L"a") == 0) {
        std::fprintf(out, "%s %.17g\n", event, value);
        std::fclose(out);
    }
}

struct Instance {
    StageWorker worker;
    std::mutex worker_mutex;
    std::atomic<LoadPhase> loading{LoadPhase::idle};
    std::string message;
    std::mutex camera_mutex;
    double camera_time = std::numeric_limits<double>::quiet_NaN();
    double base_yaw = 0;
    double base_pitch = 0;
};

struct Loading {
    std::atomic<LoadPhase>& phase;
    explicit Loading(Instance& state) : phase(state.loading) {}
    ~Loading() { phase.store(LoadPhase::idle); }
    void update(LoadPhase value) { phase.store(value); }
};

struct ImportProgress {
    HRESULT com = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);
    IProgressDialog* dialog = nullptr;

    explicit ImportProgress(HWND parent) {
        if (!parent || (FAILED(com) && com != RPC_E_CHANGED_MODE)) return;
        if (FAILED(CoCreateInstance(CLSID_ProgressDialog, nullptr, CLSCTX_INPROC_SERVER,
                                    IID_PPV_ARGS(&dialog)))) return;
        dialog->SetTitle(L"Loading Stage");
        if (FAILED(dialog->StartProgressDialog(parent, nullptr,
                PROGDLG_MODAL | PROGDLG_NOTIME | PROGDLG_NOMINIMIZE, nullptr))) {
            dialog->Release();
            dialog = nullptr;
            return;
        }
        update(LoadPhase::source);
    }

    ~ImportProgress() {
        close();
        if (SUCCEEDED(com)) CoUninitialize();
    }

    void close() {
        if (dialog) {
            dialog->StopProgressDialog();
            dialog->Release();
            dialog = nullptr;
        }
    }

    void update(LoadPhase phase) const {
        const auto step = static_cast<unsigned>(phase);
        wchar_t status[32];
        swprintf_s(status, L"Step %u of %u", step, phase_count);
        dialog->SetLine(1, wide_load_labels[step], FALSE, nullptr);
        dialog->SetLine(2, status, FALSE, nullptr);
        dialog->SetProgress(step - 1, phase_count);
    }
};

struct OutputImage {
    OfxPropertySetHandle image = nullptr;
    ~OutputImage() { if (image) effects->clipReleaseImage(image); }
};

void check(OfxStatus status) {
    if (status != kOfxStatOK) throw status;
}

OfxPropertySetHandle effect_properties(OfxImageEffectHandle effect) {
    OfxPropertySetHandle result;
    check(effects->getPropertySet(effect, &result));
    return result;
}

OfxParamHandle parameter(OfxImageEffectHandle effect, const char* name) {
    OfxParamSetHandle set;
    OfxParamHandle result;
    check(effects->getParamSet(effect, &set));
    check(params->paramGetHandle(set, name, &result, nullptr));
    return result;
}

template <class T>
T value_at(OfxImageEffectHandle effect, const char* name, double time) {
    T value{};
    check(params->paramGetValueAtTime(parameter(effect, name), time, &value));
    return value;
}

double number_at(OfxImageEffectHandle effect, const Control& control, double time) {
    const double value = value_at<double>(effect, control.name, time);
    return std::isfinite(value) ? std::clamp(value, control.minimum, control.maximum) : control.initial;
}

Instance* instance(OfxImageEffectHandle effect) {
    void* data = nullptr;
    check(props->propGetPointer(effect_properties(effect), kOfxPropInstanceData, 0, &data));
    return static_cast<Instance*>(data);
}

OfxPropertySetHandle define(OfxParamSetHandle set, const char* type,
                            const char* name, const char* label) {
    OfxPropertySetHandle property;
    check(params->paramDefine(set, type, name, &property));
    check(props->propSetString(property, kOfxPropLabel, 0, label));
    return property;
}

void define_parameters(OfxImageEffectHandle effect) {
    OfxParamSetHandle set;
    check(effects->getParamSet(effect, &set));
    const auto project = define(set, kOfxParamTypeString, project_parameter, "Stage Source");
    props->propSetString(project, kOfxParamPropStringMode, 0, kOfxParamStringIsFilePath);
    props->propSetInt(project, kOfxParamPropStringFilePathExists, 0, 1);
    props->propSetInt(project, kOfxParamPropAnimates, 0, 0);
    props->propSetInt(project, kOfxParamPropPluginMayWrite, 0, 1);
    define(set, kOfxParamTypePushButton, replay_parameter, "Import Flashback Replay");
    define(set, kOfxParamTypePushButton, browse_parameter, "Browse Stage Project");
    define(set, kOfxParamTypePushButton, reload_parameter, "Reload Stage Source");

    const auto revision = define(set, kOfxParamTypeInteger, revision_parameter, "Project Revision");
    props->propSetInt(revision, kOfxParamPropSecret, 0, 1);
    props->propSetInt(revision, kOfxParamPropAnimates, 0, 0);
    props->propSetInt(revision, kOfxParamPropPluginMayWrite, 0, 1);
    props->propSetInt(revision, kOfxParamPropEvaluateOnChange, 0, 1);

    for (const auto& control : controls) {
        if (std::strcmp(control.name, "time_of_day") == 0) {
            define(set, kOfxParamTypeBoolean, clock_enabled, "Override Time of Day");
        } else if (std::strcmp(control.name, "rain") == 0) {
            define(set, kOfxParamTypeBoolean, rain_enabled, "Override Rain");
        }
        const auto numeric = define(set, kOfxParamTypeDouble, control.name, control.label);
        props->propSetDouble(numeric, kOfxParamPropDefault, 0, control.initial);
        props->propSetDouble(numeric, kOfxParamPropMin, 0, control.minimum);
        props->propSetDouble(numeric, kOfxParamPropMax, 0, control.maximum);
        props->propSetDouble(numeric, kOfxParamPropDisplayMin, 0, control.slider_minimum);
        props->propSetDouble(numeric, kOfxParamPropDisplayMax, 0, control.slider_maximum);
        props->propSetDouble(numeric, kOfxParamPropIncrement, 0, control.increment);
        props->propSetInt(numeric, kOfxParamPropAnimates, 0, 1);
        props->propSetInt(numeric, kOfxParamPropPluginMayWrite, 0, 1);
    }
}

HWND resolve_window() {
    const auto window = GetForegroundWindow();
    DWORD owner_process = 0;
    GetWindowThreadProcessId(window, &owner_process);
    return owner_process == GetCurrentProcessId() ? window : nullptr;
}

std::string browse_source(bool replay) {
    std::wstring filename(32768, L'\0');
    OPENFILENAMEW dialog{};
    dialog.lStructSize = sizeof(dialog);
    dialog.hwndOwner = resolve_window();
    dialog.lpstrTitle = replay ? L"Import Flashback Replay" : L"Open Stage Project";
    dialog.lpstrFilter = replay ? L"Flashback replays (*.zip)\0*.zip\0"
                                 : L"Stage projects (*.stage.json)\0*.stage.json\0";
    dialog.lpstrFile = filename.data();
    dialog.nMaxFile = static_cast<DWORD>(filename.size());
    dialog.Flags = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR | OFN_EXPLORER;
    if (!GetOpenFileNameW(&dialog)) return {};
    const auto chars = static_cast<int>(std::wcslen(filename.c_str()));
    const int bytes = WideCharToMultiByte(CP_UTF8, 0, filename.c_str(), chars, nullptr, 0, nullptr, nullptr);
    std::string utf8(bytes, '\0');
    WideCharToMultiByte(CP_UTF8, 0, filename.c_str(), chars, utf8.data(), bytes, nullptr, nullptr);
    return utf8;
}

std::filesystem::path worker_path() {
    std::wstring path(32768, L'\0');
    const auto size = GetModuleFileNameW(module, path.data(), static_cast<DWORD>(path.size()));
    if (!size || size >= path.size()) return {};
    path.resize(size);
    return std::filesystem::path(path).parent_path().parent_path() / L"Resources" / L"stage-resolve-worker.exe";
}

void json_string(std::ostream& out, std::string_view value) {
    constexpr char hex[] = "0123456789abcdef";
    out << '"';
    for (const unsigned char ch : value) {
        if (ch == '"' || ch == '\\') out << '\\' << static_cast<char>(ch);
        else if (ch < 32) out << "\\u00" << hex[ch >> 4] << hex[ch & 15];
        else out << static_cast<char>(ch);
    }
    out << '"';
}

std::string frame_request(OfxImageEffectHandle effect, const char* path, double time,
                          double fps, int width, int height, std::optional<int> revision = {}) {
    std::ostringstream json;
    json.imbue(std::locale::classic());
    json << std::setprecision(std::numeric_limits<double>::max_digits10);
    json << "{\"project\":";
    json_string(json, path);
    json << ",\"progress\":true,\"revision\":"
         << (revision ? *revision : value_at<int>(effect, revision_parameter, time))
         << ",\"width\":" << width << ",\"height\":" << height
         << ",\"seconds\":" << time / fps + number_at(effect, controls[0], time)
         << ",\"position\":[" << number_at(effect, controls[1], time) << ','
         << number_at(effect, controls[2], time) << ',' << number_at(effect, controls[3], time) << ']';
    for (std::size_t index = 4; index < std::size(controls); ++index) {
        const auto& control = controls[index];
        json << ",\"" << control.name << "\":";
        const bool disabled = (index == 9 && !value_at<int>(effect, clock_enabled, time))
            || (index == 10 && !value_at<int>(effect, rain_enabled, time));
        if (disabled) json << "null";
        else json << number_at(effect, control, time);
    }
    json << "}\n";
    return json.str();
}

bool prepare_source(OfxImageEffectHandle effect, OfxPropertySetHandle in, const char* path,
                    std::optional<int> revision = {}) {
    double time = 0, fps = 0;
    props->propGetDouble(in, kOfxPropTime, 0, &time);
    props->propGetDouble(effect_properties(effect), kOfxImageEffectPropFrameRate, 0, &fps);
    if (!std::isfinite(time) || !std::isfinite(fps) || fps <= 0) return true;
    auto& state = *instance(effect);
    // Resolve may be finishing another frame. Let its normal render action load the source.
    std::unique_lock lock(state.worker_mutex, std::try_to_lock);
    if (!lock.owns_lock()) return true;
    ImportProgress dialog(resolve_window());
    if (!dialog.dialog) return true;
    constexpr int width = 320, height = 180;
    const auto request = frame_request(effect, path, time, fps, width, height, revision);
    if (request.size() > 64 * 1024) return true;
    Loading loading(state);
    loading.update(LoadPhase::source);
    const auto result = state.worker.render(worker_path(), request, width * height * 4,
        [&] { return dialog.dialog->HasUserCancelled() != FALSE; },
        [&](LoadPhase phase) {
            loading.update(phase);
            dialog.update(phase);
        });
    if (result == StageWorker::Result::error) {
        const auto error = state.worker.error;
        lock.unlock();
        dialog.close();
        if (messages) messages->message(effect, kOfxMessageError, "stage-source", "%s", error.c_str());
    }
    return result == StageWorker::Result::frame;
}

void show_message(OfxImageEffectHandle effect, Instance& state, const std::string& message) {
    if (state.message == message) return;
    state.message = message;
    if (!message.empty()) trace(message.c_str());
    if (messages) {
        if (message.empty()) messages->clearPersistentMessage(effect);
        else messages->setPersistentMessage(effect, kOfxMessageError, "stage-render", "%s", message.c_str());
    }
    if (!message.empty()) OutputDebugStringA(("Stage OpenFX: " + message + "\n").c_str());
}

OfxStatus render(OfxImageEffectHandle effect, OfxPropertySetHandle in) {
    trace("render");
    double time = 0;
    int window[4];
    check(props->propGetDouble(in, kOfxPropTime, 0, &time));
    check(props->propGetIntN(in, kOfxImageEffectPropRenderWindow, 4, window));
    OfxImageClipHandle clip;
    check(effects->clipGetHandle(effect, kOfxImageEffectOutputClipName, &clip, nullptr));
    OutputImage output;
    if (effects->clipGetImage(clip, time, nullptr, &output.image) != kOfxStatOK) {
        return effects->abort(effect) ? kOfxStatOK : kOfxStatFailed;
    }

    int bounds[4], stride;
    char *depth = nullptr, *components = nullptr;
    void* buffer = nullptr;
    check(props->propGetIntN(output.image, kOfxImagePropBounds, 4, bounds));
    check(props->propGetInt(output.image, kOfxImagePropRowBytes, 0, &stride));
    check(props->propGetPointer(output.image, kOfxImagePropData, 0, &buffer));
    check(props->propGetString(output.image, kOfxImageEffectPropPixelDepth, 0, &depth));
    check(props->propGetString(output.image, kOfxImageEffectPropComponents, 0, &components));
    trace(depth ? depth : "No pixel depth");
    trace(components ? components : "No components", stride);
    if (!buffer || !depth || std::strcmp(depth, kOfxBitDepthFloat) != 0) return kOfxStatErrFormat;

    auto& state = *instance(effect);
    std::lock_guard worker_lock(state.worker_mutex);
    const int width = bounds[2] - bounds[0];
    const int height = bounds[3] - bounds[1];
    trace("output width", width);
    trace("output height", height);
    if (width <= 0 || height <= 0) return kOfxStatOK;
    // Resolve may leave an output image's component tag unset for a generator.
    // The descriptor negotiates RGBA, so still verify that each row fits RGBA.
    constexpr auto bytes_per_pixel = static_cast<std::int64_t>(4 * sizeof(float));
    if (std::abs(static_cast<std::int64_t>(stride)) < width * bytes_per_pixel) {
        return kOfxStatErrFormat;
    }
    const auto size = static_cast<std::uint64_t>(width) * height * 4;
    if (size > max_frame_bytes) {
        show_message(effect, state, "This resolution exceeds the Stage generator's frame size limit.");
        return kOfxStatFailed;
    }

    const auto* path = value_at<char*>(effect, project_parameter, time);
    const bool project_selected = path && *path;
    trace("project selected", project_selected);
    if (project_selected) {
        double fps = 0;
        check(props->propGetDouble(effect_properties(effect), kOfxImageEffectPropFrameRate, 0, &fps));
        trace("timeline frame rate", fps);
        if (!(fps > 0) || !std::isfinite(fps) || !std::isfinite(time)) return kOfxStatErrValue;
        const auto request = frame_request(effect, path, time, fps, width, height);
        trace("worker frame requested", time);
        if (request.size() > 64 * 1024) return kOfxStatErrValue;
        Loading loading(state);
        const auto result = state.worker.render(worker_path(), request, static_cast<std::size_t>(size),
            [&] { return effects->abort(effect) != 0; },
            [&](LoadPhase phase) { loading.update(phase); });
        if (result == StageWorker::Result::cancelled) return kOfxStatOK;
        if (result == StageWorker::Result::error) {
            show_message(effect, state, state.worker.error);
            return kOfxStatFailed;
        }
        std::lock_guard lock(state.camera_mutex);
        state.camera_time = time;
        state.base_yaw = state.worker.base_angles[0];
        state.base_pitch = state.worker.base_angles[1];
    }
    show_message(effect, state, {});

    for (int y = std::max(window[1], bounds[1]); y < std::min(window[3], bounds[3]); ++y) {
        if (effects->abort(effect)) break;
        auto* row = reinterpret_cast<float*>(static_cast<char*>(buffer)
            + static_cast<std::ptrdiff_t>(y - bounds[1]) * stride);
        const auto source_row = static_cast<std::size_t>(bounds[3] - 1 - y) * width * 4;
        for (int x = std::max(window[0], bounds[0]); x < std::min(window[2], bounds[2]); ++x) {
            const auto offset = static_cast<std::size_t>(x - bounds[0]) * 4;
            const auto* source = project_selected ? state.worker.pixels.data() + source_row + offset : nullptr;
            for (int channel = 0; channel < 3; ++channel) row[offset + channel] = source ? source[channel] / 255.0f : 0;
            row[offset + 3] = 1.0f;
        }
    }
    return kOfxStatOK;
}

struct Movement {
    int forward = 0;
    int right = 0;
    int up = 0;
    bool any() const { return forward || right || up; }
};

Movement movement_for_key(int key) {
    if (key >= 'a' && key <= 'z') key -= 'a' - 'A';
    return {(key == 'W') - (key == 'S'), (key == 'D') - (key == 'A'), (key == 'E') - (key == 'Q')};
}

struct ViewerKeyboard {
    OfxInteractHandle overlay = nullptr;
    HWND foreground = nullptr;
    HWND focus = nullptr;
    HHOOK hook = nullptr;
    std::mutex mutex;
    Movement pending;
    bool leaving = false;
    bool enabled = false;

    ~ViewerKeyboard() { if (hook) UnhookWindowsHookEx(hook); }
};

thread_local std::weak_ptr<ViewerKeyboard> viewer_keyboard;

bool route_viewer_message(ViewerKeyboard& keyboard, MSG& message, HWND foreground, HWND focus,
                          bool shortcut_modifier) {
    std::lock_guard lock(keyboard.mutex);
    if (message.message == WM_LBUTTONDOWN || message.message == WM_RBUTTONDOWN
        || message.message == WM_MBUTTONDOWN || message.message == WM_NCLBUTTONDOWN) {
        // Only a subsequent OpenFX pen action can rearm the keyboard after a click.
        keyboard.enabled = false;
        keyboard.pending = {};
        return false;
    }
    if (!keyboard.enabled || message.message != WM_KEYDOWN || shortcut_modifier
        || keyboard.foreground != foreground || keyboard.focus != focus || keyboard.focus != message.hwnd) {
        return false;
    }
    const auto key = static_cast<int>(message.wParam);
    const bool exiting = key == VK_ESCAPE || key == VK_RETURN;
    const auto movement = movement_for_key(key);
    if (!exiting && !movement.any()) return false;
    keyboard.leaving = exiting;
    constexpr int max_steps = 24;
    keyboard.pending.forward = std::clamp(keyboard.pending.forward + movement.forward, -max_steps, max_steps);
    keyboard.pending.right = std::clamp(keyboard.pending.right + movement.right, -max_steps, max_steps);
    keyboard.pending.up = std::clamp(keyboard.pending.up + movement.up, -max_steps, max_steps);
    message.message = WM_NULL;
    return true;
}

LRESULT CALLBACK viewer_message(int code, WPARAM remove, LPARAM raw) {
    if (code == HC_ACTION && remove == PM_REMOVE) {
        if (auto keyboard = viewer_keyboard.lock()) {
            auto& message = *reinterpret_cast<MSG*>(raw);
            const bool shortcut = message.message == WM_KEYDOWN &&
                (GetKeyState(VK_CONTROL) < 0 || GetKeyState(VK_MENU) < 0
                 || GetKeyState(VK_LWIN) < 0 || GetKeyState(VK_RWIN) < 0);
            if (route_viewer_message(*keyboard, message, GetForegroundWindow(), GetFocus(), shortcut)) {
                interacts->interactRedraw(keyboard->overlay);
            }
        }
    }
    return CallNextHookEx(nullptr, code, remove, raw);
}

struct ViewerCamera {
    bool active = false;
    bool dragging = false;
    bool handling_keyboard = false;
    OfxPointD previous{};
    std::shared_ptr<ViewerKeyboard> keyboard;

    void arm_keyboard(OfxInteractHandle overlay) {
        const auto foreground = resolve_window();
        const auto focus = GetFocus();
        if (!foreground || !focus || GetAncestor(focus, GA_ROOT) != foreground
            || GetWindowThreadProcessId(focus, nullptr) != GetCurrentThreadId()) return;
        if (!keyboard || keyboard->focus != focus) {
            keyboard.reset();
            if (!viewer_keyboard.expired()) return;
            auto input = std::make_shared<ViewerKeyboard>();
            input->foreground = foreground;
            input->focus = focus;
            input->overlay = overlay;
            input->hook = SetWindowsHookExW(WH_GETMESSAGE, viewer_message, nullptr, GetCurrentThreadId());
            trace("camera keyboard hook", input->hook ? 1 : 0);
            if (!input->hook) return;
            viewer_keyboard = input;
            keyboard = std::move(input);
        }
        std::lock_guard lock(keyboard->mutex);
        keyboard->enabled = true;
        keyboard->leaving = false;
    }

    void deactivate() {
        active = dragging = false;
        keyboard.reset();
    }
};

struct CameraEdit {
    OfxParamSetHandle set;
    bool open;
    explicit CameraEdit(OfxImageEffectHandle effect) {
        check(effects->getParamSet(effect, &set));
        open = params->paramEditBegin(set, "Move Stage Camera") == kOfxStatOK;
    }
    ~CameraEdit() { if (open) params->paramEditEnd(set); }
};

void set_offset(OfxImageEffectHandle effect, const Control& control, double time, double value) {
    const auto handle = parameter(effect, control.name);
    unsigned int keys = 0;
    value = std::clamp(value, control.minimum, control.maximum);
    if (params->paramGetNumKeys(handle, &keys) == kOfxStatOK && keys) {
        check(params->paramSetValueAtTime(handle, time, value));
    } else {
        check(params->paramSetValue(handle, value));
    }
}

void draw_camera(OfxPropertySetHandle in, OfxPointD center, const double* scale, const double* size,
                 bool active, LoadPhase phase) {
    void* raw_context = nullptr;
    if (props->propGetPointer(in, kOfxInteractPropDrawContext, 0, &raw_context) != kOfxStatOK
        || !raw_context) return;
    const auto context = static_cast<OfxDrawContextHandle>(raw_context);
    if (phase != LoadPhase::idle) {
        const OfxPointD picture[] = {{center.x - size[0] / 2, center.y - size[1] / 2},
                                    {center.x + size[0] / 2, center.y + size[1] / 2}};
        const double half_width = 145 * scale[0], half_height = 48 * scale[1];
        const OfxPointD panel[] = {{center.x - half_width, center.y - half_height},
                                  {center.x + half_width, center.y + half_height}};
        const OfxRGBAColourF backdrop{0.025f, 0.03f, 0.04f, 0.98f},
            background{0.055f, 0.065f, 0.08f, 1.0f}, foreground{1, 1, 1, 1},
            accent{0.25f, 0.9f, 1.0f, 1.0f}, track{0.22f, 0.26f, 0.32f, 1.0f};
        draw->setColour(context, &backdrop);
        draw->draw(context, kOfxDrawPrimitiveRectangle, picture, 2);
        draw->setColour(context, &background);
        draw->draw(context, kOfxDrawPrimitiveRectangle, panel, 2);
        const auto step = static_cast<unsigned>(phase);
        const auto label = std::string(load_labels[step]) + "  " + std::to_string(step)
            + "/" + std::to_string(phase_count);
        const OfxPointD label_pos{center.x, center.y + 11 * scale[1]};
        draw->setColour(context, &foreground);
        draw->drawText(context, label.c_str(), &label_pos, kOfxDrawTextAlignmentCenterH);
        const double width = 118 * scale[0];
        OfxPointD bar[] = {{center.x - width, center.y - 20 * scale[1]},
                          {center.x + width, center.y - 14 * scale[1]}};
        draw->setColour(context, &track);
        draw->draw(context, kOfxDrawPrimitiveRectangle, bar, 2);
        bar[1].x = bar[0].x + 2 * width * step / phase_count;
        draw->setColour(context, &accent);
        draw->draw(context, kOfxDrawPrimitiveRectangle, bar, 2);
        return;
    }
    const double x = 14 * scale[0], y = 14 * scale[1];
    const OfxPointD ring[] = {{center.x - x, center.y - y}, {center.x + x, center.y + y}};
    const OfxPointD cross[] = {{center.x - x / 2, center.y}, {center.x + x / 2, center.y},
                             {center.x, center.y - y / 2}, {center.x, center.y + y / 2}};
    const OfxRGBAColourF colour = active ? OfxRGBAColourF{0.25f, 0.9f, 1.0f, 1.0f}
                                        : OfxRGBAColourF{1.0f, 1.0f, 1.0f, 0.95f};
    draw->setColour(context, &colour);
    draw->setLineWidth(context, 2);
    draw->draw(context, kOfxDrawPrimitiveEllipse, ring, 2);
    draw->draw(context, kOfxDrawPrimitiveLines, cross, 4);
    const OfxPointD label{center.x, center.y - 27 * scale[1]};
    draw->drawText(context, active ? "WASD move  |  Q/E height  |  drag to look  |  Esc exit"
                                   : "Click to fly the Stage camera",
                   &label, kOfxDrawTextAlignmentCenterH);
}

bool camera_angles(Instance& state, double time, double& yaw, double& pitch) {
    std::lock_guard lock(state.camera_mutex);
    if (!std::isfinite(state.camera_time) || std::abs(state.camera_time - time) > 0.001) return false;
    yaw = state.base_yaw;
    pitch = state.base_pitch;
    return true;
}

void move_camera(OfxImageEffectHandle effect, double time, double base_yaw, double base_pitch,
                 Movement movement) {
    constexpr double radians = 0.017453292519943295;
    constexpr double step = 1.6;
    const double yaw = (base_yaw + number_at(effect, controls[4], time)) * radians;
    const double pitch = (base_pitch + number_at(effect, controls[5], time)) * radians;
    const double delta[] = {
        movement.forward * std::sin(yaw) * std::cos(pitch) + movement.right * std::cos(yaw),
        movement.forward * std::sin(pitch) + movement.up,
        -movement.forward * std::cos(yaw) * std::cos(pitch) + movement.right * std::sin(yaw)
    };
    CameraEdit edit(effect);
    for (std::size_t axis = 0; axis < std::size(delta); ++axis) {
        if (std::abs(delta[axis]) < 0.000001) continue;
        const auto& control = controls[axis + 1];
        set_offset(effect, control, time, number_at(effect, control, time) + delta[axis] * step);
    }
}

void apply_viewer_keys(ViewerCamera& viewer, Instance& state, OfxImageEffectHandle effect, double time) {
    if (!viewer.keyboard || viewer.handling_keyboard) return;
    Movement movement;
    bool leave;
    {
        std::lock_guard lock(viewer.keyboard->mutex);
        movement = std::exchange(viewer.keyboard->pending, {});
        leave = viewer.keyboard->leaving || !viewer.keyboard->enabled;
    }
    if (leave) {
        viewer.deactivate();
        return;
    }
    double yaw, pitch;
    if (movement.any() && camera_angles(state, time, yaw, pitch)) {
        // The Windows callback only queues events. Parameter changes belong to OFX actions.
        viewer.handling_keyboard = true;
        struct Reset { bool& flag; ~Reset() { flag = false; } } reset{viewer.handling_keyboard};
        move_camera(effect, time, yaw, pitch, movement);
    }
}

OfxStatus camera_interact(const char* action, const void* handle, OfxPropertySetHandle in,
                          OfxPropertySetHandle) try {
    const std::string_view name(action);
    trace(action);
    if (name == kOfxActionDescribe) return kOfxStatOK;
    const auto overlay = static_cast<OfxInteractHandle>(const_cast<void*>(handle));
    OfxPropertySetHandle properties;
    check(interacts->interactGetPropertySet(overlay, &properties));
    if (name == kOfxActionCreateInstance) {
        auto viewer = std::make_unique<ViewerCamera>();
        check(props->propSetPointer(properties, kOfxPropInstanceData, 0, viewer.get()));
        viewer.release();
        return kOfxStatOK;
    }
    void* raw_viewer = nullptr;
    check(props->propGetPointer(properties, kOfxPropInstanceData, 0, &raw_viewer));
    auto& viewer = *static_cast<ViewerCamera*>(raw_viewer);
    if (name == kOfxActionDestroyInstance) {
        delete &viewer;
        return kOfxStatOK;
    }
    if (name == kOfxInteractActionLoseFocus) {
        viewer.deactivate();
        interacts->interactRedraw(overlay);
        return kOfxStatOK;
    }
    const bool key_action = name == kOfxInteractActionKeyDown || name == kOfxInteractActionKeyRepeat;
    int key = 0;
    if (key_action && viewer.active) {
        check(props->propGetInt(in, kOfxPropKeySym, 0, &key));
        if (key == kOfxKey_Escape || key == kOfxKey_Return) {
            viewer.deactivate();
            interacts->interactRedraw(overlay);
            return kOfxStatOK;
        }
    }
    void* raw_effect = nullptr;
    check(props->propGetPointer(properties, kOfxPropEffectInstance, 0, &raw_effect));
    const auto effect = static_cast<OfxImageEffectHandle>(raw_effect);
    double time = 0;
    if (!in || props->propGetDouble(in, kOfxPropTime, 0, &time) != kOfxStatOK || !std::isfinite(time)) {
        return kOfxStatReplyDefault;
    }
    const auto* path = value_at<char*>(effect, project_parameter, time);
    auto& state = *instance(effect);
    const auto phase = state.loading.load();
    if ((!path || !*path) && phase == LoadPhase::idle) return kOfxStatReplyDefault;

    double size[2]{}, origin[2]{}, scale[2]{1, 1};
    const auto effect_props = effect_properties(effect);
    props->propGetDoubleN(effect_props, kOfxImageEffectPropProjectSize, 2, size);
    props->propGetDoubleN(effect_props, kOfxImageEffectPropProjectOffset, 2, origin);
    props->propGetDoubleN(in, kOfxInteractPropPixelScale, 2, scale);
    if (!(size[0] > 0 && size[1] > 0)) {
        OfxImageClipHandle clip;
        OfxRectD region;
        check(effects->clipGetHandle(effect, kOfxImageEffectOutputClipName, &clip, nullptr));
        check(effects->clipGetRegionOfDefinition(clip, time, &region));
        origin[0] = region.x1;
        origin[1] = region.y1;
        size[0] = region.x2 - region.x1;
        size[1] = region.y2 - region.y1;
    }
    if (!(size[0] > 0 && size[1] > 0 && scale[0] > 0 && scale[1] > 0)) return kOfxStatReplyDefault;
    const OfxPointD center{origin[0] + size[0] / 2, origin[1] + size[1] / 2};
    if (name == kOfxInteractActionDraw) {
        if (phase == LoadPhase::idle) apply_viewer_keys(viewer, state, effect, time);
        draw_camera(in, center, scale, size, viewer.active, phase);
        return kOfxStatOK;
    }
    if (phase != LoadPhase::idle) return kOfxStatReplyDefault;
    if (name == kOfxInteractActionPenUp && viewer.dragging) {
        viewer.dragging = false;
        return kOfxStatOK;
    }
    if (name == kOfxInteractActionPenDown) {
        OfxPointD position{};
        check(props->propGetDouble(in, kOfxInteractPropPenPosition, 0, &position.x));
        check(props->propGetDouble(in, kOfxInteractPropPenPosition, 1, &position.y));
        if (!viewer.active && (std::abs(position.x - center.x) > 24 * scale[0]
            || std::abs(position.y - center.y) > 24 * scale[1])) return kOfxStatReplyDefault;
        viewer.active = viewer.dragging = true;
        viewer.previous = position;
        viewer.arm_keyboard(overlay);
        interacts->interactRedraw(overlay);
        return kOfxStatOK;
    }
    if (!viewer.active) return kOfxStatReplyDefault;

    double base_yaw, base_pitch;
    if (!camera_angles(state, time, base_yaw, base_pitch)) return kOfxStatReplyDefault;
    if (name == kOfxInteractActionPenMotion && viewer.dragging) {
        OfxPointD position{};
        check(props->propGetDouble(in, kOfxInteractPropPenPosition, 0, &position.x));
        check(props->propGetDouble(in, kOfxInteractPropPenPosition, 1, &position.y));
        const double yaw = number_at(effect, controls[4], time);
        const double pitch = number_at(effect, controls[5], time) + base_pitch;
        CameraEdit edit(effect);
        set_offset(effect, controls[4], time, yaw + (position.x - viewer.previous.x) / scale[0] * 0.2);
        set_offset(effect, controls[5], time, std::clamp(pitch + (position.y - viewer.previous.y) / scale[1] * 0.2,
                   -89.0, 89.0) - base_pitch);
        viewer.previous = position;
        return kOfxStatOK;
    }
    if (!key_action) return kOfxStatReplyDefault;
    const auto movement = movement_for_key(key);
    if (!movement.any()) return kOfxStatReplyDefault;
    move_camera(effect, time, base_yaw, base_pitch, movement);
    return kOfxStatOK;
} catch (OfxStatus status) {
    trace("camera interact error", status);
    return status;
} catch (...) {
    return kOfxStatFailed;
}

OfxStatus dispatch(const char* action, const void* handle, OfxPropertySetHandle in,
                   OfxPropertySetHandle out) try {
    const std::string_view name(action);
    auto effect = static_cast<OfxImageEffectHandle>(const_cast<void*>(handle));
    if (name == kOfxActionLoad) {
        props = static_cast<const OfxPropertySuiteV1*>(host->fetchSuite(host->host, kOfxPropertySuite, 1));
        effects = static_cast<const OfxImageEffectSuiteV1*>(host->fetchSuite(host->host, kOfxImageEffectSuite, 1));
        params = static_cast<const OfxParameterSuiteV1*>(host->fetchSuite(host->host, kOfxParameterSuite, 1));
        messages = static_cast<const OfxMessageSuiteV2*>(host->fetchSuite(host->host, kOfxMessageSuite, 2));
        interacts = static_cast<const OfxInteractSuiteV1*>(host->fetchSuite(host->host, kOfxInteractSuite, 1));
        draw = static_cast<const OfxDrawSuiteV1*>(host->fetchSuite(host->host, kOfxDrawSuite, 1));
        return props && effects && params ? kOfxStatOK : kOfxStatErrMissingHostFeature;
    }
    if (name == kOfxActionDescribe) {
        const auto property = effect_properties(effect);
        props->propSetString(property, kOfxPropLabel, 0, "Stage");
        props->propSetString(property, kOfxImageEffectPluginPropGrouping, 0, "Stage");
        props->propSetString(property, kOfxImageEffectPropSupportedContexts, 0, kOfxImageEffectContextGenerator);
        props->propSetString(property, kOfxImageEffectPropSupportedPixelDepths, 0, kOfxBitDepthFloat);
        props->propSetInt(property, kOfxImageEffectPropSupportsTiles, 0, 0);
        props->propSetInt(property, kOfxImageEffectPluginPropHostFrameThreading, 0, 0);
        props->propSetString(property, kOfxImageEffectPluginRenderThreadSafety, 0, kOfxImageEffectRenderInstanceSafe);
        if (interacts && draw) {
            props->propSetPointer(property, kOfxImageEffectPluginPropOverlayInteractV2,
                                  0, reinterpret_cast<void*>(camera_interact));
        }
        return kOfxStatOK;
    }
    if (name == kOfxImageEffectActionDescribeInContext) {
        OfxPropertySetHandle clip;
        check(effects->clipDefine(effect, kOfxImageEffectOutputClipName, &clip));
        props->propSetString(clip, kOfxImageEffectPropSupportedComponents, 0, kOfxImageComponentRGBA);
        props->propSetInt(clip, kOfxImageEffectPropSupportsTiles, 0, 0);
        define_parameters(effect);
        return kOfxStatOK;
    }
    if (name == kOfxImageEffectActionGetClipPreferences) {
        props->propSetInt(out, kOfxImageEffectFrameVarying, 0, 1);
        return kOfxStatOK;
    }
    if (name == kOfxImageEffectActionGetTimeDomain) {
        // Resolve needs a source range even before a project is selected. Extending
        // the timeline clip beyond the project duration is handled by the worker.
        double fps = 0;
        props->propGetDouble(effect_properties(effect), kOfxImageEffectPropFrameRate, 0, &fps);
        const double range[] = {0, 86400 * (fps > 0 && std::isfinite(fps) ? fps : 24.0) - 1};
        return props->propSetDoubleN(out, kOfxImageEffectPropFrameRange, 2, range);
    }
    if (name == kOfxActionCreateInstance) {
        auto state = std::make_unique<Instance>();
        check(props->propSetPointer(effect_properties(effect), kOfxPropInstanceData, 0, state.get()));
        state.release();
        return kOfxStatOK;
    }
    if (name == kOfxActionDestroyInstance) {
        delete instance(effect);
        return kOfxStatOK;
    }
    if (name == kOfxActionInstanceChanged) {
        char* changed = nullptr;
        if (props->propGetString(in, kOfxPropName, 0, &changed) != kOfxStatOK || !changed) {
            return kOfxStatReplyDefault;
        }
        trace(changed);
        const bool browse_replay = std::strcmp(changed, replay_parameter) == 0;
        if (browse_replay || std::strcmp(changed, browse_parameter) == 0) {
            const auto selected = browse_source(browse_replay);
            if (!selected.empty() && prepare_source(effect, in, selected.c_str())) {
                check(params->paramSetValue(parameter(effect, project_parameter), selected.c_str()));
            }
            return kOfxStatOK;
        }
        if (std::strcmp(changed, reload_parameter) == 0) {
            const auto revision = parameter(effect, revision_parameter);
            int current = 0;
            check(params->paramGetValue(revision, &current));
            const int next = current == std::numeric_limits<int>::max() ? 0 : current + 1;
            char* path = nullptr;
            check(params->paramGetValue(parameter(effect, project_parameter), &path));
            const std::string source = path ? path : "";
            if (source.empty() || prepare_source(effect, in, source.c_str(), next)) {
                check(params->paramSetValue(revision, next));
            }
            return kOfxStatOK;
        }
    }
    if (name == kOfxActionUnload) return kOfxStatOK;
    if (name == kOfxImageEffectActionRender) return render(effect, in);
    return kOfxStatReplyDefault;
} catch (OfxStatus status) {
    trace(action, status);
    return status;
} catch (const std::bad_alloc&) {
    return kOfxStatErrMemory;
} catch (...) {
    return kOfxStatFailed;
}

void set_host(OfxHost* supplied_host) { host = supplied_host; }
OfxPlugin plugin = {kOfxImageEffectPluginApi, 1, "com.stage.resolve.generator", 1, 2, set_host, dispatch};
}

BOOL WINAPI DllMain(HINSTANCE dll, DWORD reason, LPVOID) {
    if (reason == DLL_PROCESS_ATTACH) module = dll;
    return TRUE;
}

OfxExport int OfxGetNumberOfPlugins() { return 1; }
OfxExport OfxPlugin* OfxGetPlugin(int index) { return index == 0 ? &plugin : nullptr; }
