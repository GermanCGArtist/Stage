#include "StageUi.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cwchar>

using std::max;
using std::min;
#include <objidl.h>
#include <dwmapi.h>
#include <gdiplus.h>
#include <shlwapi.h>

namespace stage_ui {
namespace {
namespace gp = Gdiplus;

// Stage palette.
const gp::Color background(255, 12, 14, 20);
const gp::Color surface(255, 22, 27, 38);
const gp::Color border(255, 39, 48, 67);
const gp::Color cyan(255, 56, 189, 248);
const gp::Color orchid(255, 192, 132, 252);
const gp::Color ink(255, 237, 241, 248);
const gp::Color muted(255, 125, 138, 161);
const gp::Color faint(255, 59, 72, 99);
const gp::Color done(255, 34, 211, 126);

void ensure_gdiplus() {
    static std::once_flag once;
    std::call_once(once, [] {
        ULONG_PTR token = 0;
        gp::GdiplusStartupInput input;
        gp::GdiplusStartup(&token, &input, nullptr);
    });
}

void rounded(gp::GraphicsPath& path, gp::RectF rect, float radius) {
    const float d = std::min({radius * 2, rect.Width, rect.Height});
    if (d <= 0) {
        path.AddRectangle(rect);
        return;
    }
    path.AddArc(rect.X, rect.Y, d, d, 180, 90);
    path.AddArc(rect.GetRight() - d, rect.Y, d, d, 270, 90);
    path.AddArc(rect.GetRight() - d, rect.GetBottom() - d, d, d, 0, 90);
    path.AddArc(rect.X, rect.GetBottom() - d, d, d, 90, 90);
    path.CloseFigure();
}

void fill_rounded(gp::Graphics& g, const gp::Brush& brush, gp::RectF rect, float radius) {
    gp::GraphicsPath path;
    rounded(path, rect, radius);
    g.FillPath(&brush, &path);
}

void stroke_rounded(gp::Graphics& g, const gp::Pen& pen, gp::RectF rect, float radius) {
    gp::GraphicsPath path;
    rounded(path, rect, radius);
    g.DrawPath(&pen, &path);
}

// The Stage application logo, embedded in the plugin as resource 1.
gp::Bitmap* logo() {
    static gp::Bitmap* image = nullptr;
    static std::once_flag once;
    std::call_once(once, [] {
        HMODULE self = nullptr;
        GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           reinterpret_cast<LPCWSTR>(&logo), &self);
        const auto resource = FindResourceW(self, MAKEINTRESOURCEW(1), MAKEINTRESOURCEW(10) /* RT_RCDATA */);
        const auto loaded = resource ? LoadResource(self, resource) : nullptr;
        const auto* bytes = loaded ? static_cast<const BYTE*>(LockResource(loaded)) : nullptr;
        if (!bytes) return;
        if (auto* stream = SHCreateMemStream(bytes, SizeofResource(self, resource))) {
            auto* bitmap = gp::Bitmap::FromStream(stream);
            if (bitmap && bitmap->GetLastStatus() == gp::Ok) image = bitmap;
            else delete bitmap;
            stream->Release();
        }
    });
    return image;
}

void draw_mark(gp::Graphics& g, gp::RectF box) {
    if (auto* image = logo()) {
        g.SetInterpolationMode(gp::InterpolationModeHighQualityBicubic);
        g.DrawImage(image, box);
        return;
    }
    gp::SolidBrush tile(gp::Color(255, 51, 45, 37));
    fill_rounded(g, tile, box, box.Width * 0.2f);
    gp::Pen frame(gp::Color(255, 242, 200, 102), box.Width * 0.06f);
    stroke_rounded(g, frame, box, box.Width * 0.2f);
}

gp::FontFamily* family(bool semibold) {
    static gp::FontFamily* regular = nullptr;
    static gp::FontFamily* strong = nullptr;
    auto& slot = semibold ? strong : regular;
    if (!slot) {
        const wchar_t* names[] = {semibold ? L"Segoe UI Semibold" : L"Segoe UI Variable Text", L"Segoe UI"};
        for (auto* name : names) {
            auto* candidate = new gp::FontFamily(name);
            if (candidate->IsAvailable()) {
                slot = candidate;
                break;
            }
            delete candidate;
        }
        if (!slot) slot = gp::FontFamily::GenericSansSerif()->Clone();
    }
    return slot;
}

void text(gp::Graphics& g, std::wstring_view value, float size, bool semibold, gp::Color color,
          gp::RectF box, gp::StringAlignment align = gp::StringAlignmentNear,
          gp::StringAlignment line = gp::StringAlignmentNear) {
    gp::Font font(family(semibold), size, gp::FontStyleRegular, gp::UnitPixel);
    gp::SolidBrush brush(color);
    gp::StringFormat format;
    format.SetAlignment(align);
    format.SetLineAlignment(line);
    format.SetTrimming(gp::StringTrimmingEllipsisCharacter);
    g.DrawString(value.data(), static_cast<INT>(value.size()), &font, box, &format, &brush);
}

const wchar_t window_class[] = L"StageResolveProgress";
} // namespace

std::wstring widen(std::string_view utf8) {
    if (utf8.empty()) return {};
    const int count = MultiByteToWideChar(CP_UTF8, 0, utf8.data(), static_cast<int>(utf8.size()), nullptr, 0);
    std::wstring result(count, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, utf8.data(), static_cast<int>(utf8.size()), result.data(), count);
    return result;
}

std::string narrow(std::wstring_view wide) {
    if (wide.empty()) return {};
    const int count = WideCharToMultiByte(CP_UTF8, 0, wide.data(), static_cast<int>(wide.size()),
                                          nullptr, 0, nullptr, nullptr);
    std::string result(count, '\0');
    WideCharToMultiByte(CP_UTF8, 0, wide.data(), static_cast<int>(wide.size()), result.data(), count,
                        nullptr, nullptr);
    return result;
}

struct ProgressWindow::State {
    std::mutex mutex;
    std::wstring title;
    std::wstring detail;
    std::vector<std::wstring> steps;
    int step = 0;
    int percent = -1;
    bool hover_cancel = false;
    std::chrono::steady_clock::time_point started = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point step_started = started;
    float shown = 0; // Eased bar position.
    float scale = 1;
    gp::RectF cancel_box;
};

ProgressWindow::ProgressWindow(HWND owner, std::wstring title, std::vector<std::wstring> steps)
    : state_(std::make_shared<State>()) {
    state_->title = std::move(title);
    state_->steps = std::move(steps);
    thread_ = std::thread([this, owner] { run(owner); });
    // Give the window a moment to appear so a fast load does not flash it.
    for (int i = 0; i < 50 && !window_ready_.load() && !window_.load(); ++i) Sleep(2);
}

ProgressWindow::~ProgressWindow() { close(); }

void ProgressWindow::close() {
    if (const auto window = window_.load()) PostMessageW(window, WM_CLOSE, 0, 0);
    if (thread_.joinable()) {
        if (!window_.load()) {
            // The thread may still be creating its window.
            for (int i = 0; i < 200 && !window_.load() && !window_ready_.load(); ++i) Sleep(5);
            if (const auto window = window_.load()) PostMessageW(window, WM_CLOSE, 0, 0);
        }
        thread_.join();
    }
}

void ProgressWindow::set_step(int index) {
    std::lock_guard lock(state_->mutex);
    if (index != state_->step) {
        state_->step = index;
        state_->step_started = std::chrono::steady_clock::now();
    }
}

void ProgressWindow::set_percent(int percent) {
    std::lock_guard lock(state_->mutex);
    state_->percent = percent;
}

void ProgressWindow::set_detail(std::wstring detail) {
    std::lock_guard lock(state_->mutex);
    state_->detail = std::move(detail);
}

LRESULT CALLBACK ProgressWindow::procedure(HWND window, UINT message, WPARAM wparam, LPARAM lparam) {
    auto* self = reinterpret_cast<ProgressWindow*>(GetWindowLongPtrW(window, GWLP_USERDATA));
    if (message == WM_NCCREATE) {
        self = static_cast<ProgressWindow*>(reinterpret_cast<CREATESTRUCTW*>(lparam)->lpCreateParams);
        SetWindowLongPtrW(window, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(self));
    }
    if (!self) return DefWindowProcW(window, message, wparam, lparam);
    auto inside_cancel = [&](LPARAM point) {
        std::lock_guard lock(self->state_->mutex);
        const auto& box = self->state_->cancel_box;
        const float x = static_cast<float>(static_cast<short>(LOWORD(point)));
        const float y = static_cast<float>(static_cast<short>(HIWORD(point)));
        return box.Contains(x, y) != FALSE;
    };
    switch (message) {
    case WM_TIMER:
        InvalidateRect(window, nullptr, FALSE);
        return 0;
    case WM_ERASEBKGND:
        return 1;
    case WM_PAINT: {
        PAINTSTRUCT paint;
        const auto dc = BeginPaint(window, &paint);
        self->paint(window, dc);
        EndPaint(window, &paint);
        return 0;
    }
    case WM_NCHITTEST: {
        POINT point{static_cast<short>(LOWORD(lparam)), static_cast<short>(HIWORD(lparam))};
        ScreenToClient(window, &point);
        return inside_cancel(MAKELPARAM(point.x, point.y)) ? HTCLIENT : HTCAPTION;
    }
    case WM_MOUSEMOVE: {
        const bool hover = inside_cancel(lparam);
        std::lock_guard lock(self->state_->mutex);
        self->state_->hover_cancel = hover;
        TRACKMOUSEEVENT track{sizeof(track), TME_LEAVE, window, 0};
        TrackMouseEvent(&track);
        return 0;
    }
    case WM_MOUSELEAVE: {
        std::lock_guard lock(self->state_->mutex);
        self->state_->hover_cancel = false;
        return 0;
    }
    case WM_LBUTTONUP:
        if (inside_cancel(lparam)) {
            self->cancelled_.store(true);
            self->set_detail(L"Cancelling…");
        }
        return 0;
    case WM_KEYDOWN:
        if (wparam == VK_ESCAPE) {
            self->cancelled_.store(true);
            self->set_detail(L"Cancelling…");
        }
        return 0;
    case WM_CLOSE:
        DestroyWindow(window);
        return 0;
    case WM_DESTROY:
        KillTimer(window, 1);
        PostQuitMessage(0);
        return 0;
    default:
        return DefWindowProcW(window, message, wparam, lparam);
    }
}

void ProgressWindow::run(HWND owner) {
    ensure_gdiplus();
    const auto instance = GetModuleHandleW(nullptr);
    WNDCLASSEXW type{sizeof(type)};
    type.style = CS_DROPSHADOW | CS_HREDRAW | CS_VREDRAW;
    type.lpfnWndProc = procedure;
    type.hInstance = instance;
    type.hCursor = LoadCursorW(nullptr, MAKEINTRESOURCEW(32512));
    type.lpszClassName = window_class;
    RegisterClassExW(&type); // Fails harmlessly when another window already registered it.

    RECT area{};
    if (!owner || !GetWindowRect(owner, &area)) {
        POINT cursor{};
        GetCursorPos(&cursor);
        MONITORINFO monitor{sizeof(monitor)};
        GetMonitorInfoW(MonitorFromPoint(cursor, MONITOR_DEFAULTTOPRIMARY), &monitor);
        area = monitor.rcWork;
    }
    const UINT dpi = owner ? GetDpiForWindow(owner) : GetDpiForSystem();
    const float scale = (dpi ? dpi : 96) / 96.0f;
    std::size_t step_count;
    {
        std::lock_guard lock(state_->mutex);
        state_->scale = scale;
        step_count = state_->steps.size();
    }
    const int width = static_cast<int>(460 * scale);
    const int height = static_cast<int>((168 + 30 * step_count) * scale);
    const int x = (area.left + area.right - width) / 2;
    const int y = (area.top + area.bottom - height) / 2;
    const auto window = CreateWindowExW(WS_EX_TOPMOST | WS_EX_TOOLWINDOW, window_class, L"Stage",
                                        WS_POPUP, x, y, width, height, nullptr, nullptr, instance, this);
    if (!window) {
        window_ready_.store(true);
        return;
    }
    const DWORD corners = 2; // DWMWCP_ROUND
    DwmSetWindowAttribute(window, 33 /* DWMWA_WINDOW_CORNER_PREFERENCE */, &corners, sizeof(corners));
    const COLORREF edge = RGB(40, 46, 58);
    DwmSetWindowAttribute(window, 34 /* DWMWA_BORDER_COLOR */, &edge, sizeof(edge));
    SetTimer(window, 1, 16, nullptr);
    ShowWindow(window, SW_SHOWNOACTIVATE);
    UpdateWindow(window);
    window_.store(window);
    window_ready_.store(true);
    MSG message;
    while (GetMessageW(&message, nullptr, 0, 0) > 0) {
        TranslateMessage(&message);
        DispatchMessageW(&message);
    }
    window_.store(nullptr);
}

void ProgressWindow::paint(HWND window, HDC target) {
    RECT client;
    GetClientRect(window, &client);
    const int width = client.right, height = client.bottom;
    gp::Bitmap buffer(width, height, PixelFormat32bppPARGB);
    gp::Graphics g(&buffer);
    g.SetSmoothingMode(gp::SmoothingModeAntiAlias);
    g.SetTextRenderingHint(gp::TextRenderingHintClearTypeGridFit);

    std::lock_guard lock(state_->mutex);
    auto& s = *state_;
    const float k = s.scale;
    const auto now = std::chrono::steady_clock::now();
    const float seconds = std::chrono::duration<float>(now - s.started).count();
    const float in_step = std::chrono::duration<float>(now - s.step_started).count();

    gp::SolidBrush bg(background);
    g.FillRectangle(&bg, 0, 0, width, height);
    gp::LinearGradientBrush strip(gp::PointF(0, 0), gp::PointF(static_cast<float>(width), 0), cyan, orchid);
    g.FillRectangle(&strip, 0.0f, 0.0f, static_cast<float>(width), 3 * k);

    const float pad = 24 * k;
    draw_mark(g, gp::RectF(pad, 22 * k, 36 * k, 36 * k));
    text(g, s.title, 17 * k, true, ink, gp::RectF(pad + 50 * k, 20 * k, width - pad * 2 - 50 * k, 24 * k));
    text(g, L"Stage for DaVinci Resolve", 12 * k, false, muted,
         gp::RectF(pad + 50 * k, 43 * k, width - pad * 2 - 50 * k, 18 * k));

    // Steps.
    float row = 78 * k;
    const int count = static_cast<int>(s.steps.size());
    for (int i = 0; i < count; ++i) {
        const float cx = pad + 9 * k, cy = row + 11 * k, r = 8 * k;
        if (i < s.step) {
            gp::SolidBrush fill(done);
            g.FillEllipse(&fill, cx - r, cy - r, r * 2, r * 2);
            gp::Pen tick(background, 2 * k);
            tick.SetStartCap(gp::LineCapRound);
            tick.SetEndCap(gp::LineCapRound);
            gp::PointF points[] = {{cx - 4 * k, cy}, {cx - 1 * k, cy + 3 * k}, {cx + 4 * k, cy - 3 * k}};
            g.DrawLines(&tick, points, 3);
        } else if (i == s.step) {
            gp::Pen track(faint, 2 * k);
            g.DrawEllipse(&track, cx - r, cy - r, r * 2, r * 2);
            gp::Pen arc(cyan, 2.2f * k);
            arc.SetStartCap(gp::LineCapRound);
            arc.SetEndCap(gp::LineCapRound);
            g.DrawArc(&arc, cx - r, cy - r, r * 2, r * 2, std::fmod(seconds * 360.0f, 360.0f), 100);
        } else {
            gp::Pen ring(faint, 1.5f * k);
            g.DrawEllipse(&ring, cx - r + k, cy - r + k, r * 2 - 2 * k, r * 2 - 2 * k);
        }
        const gp::Color colour = i == s.step ? ink : (i < s.step ? gp::Color(255, 186, 194, 210) : muted);
        text(g, s.steps[i], 13.5f * k, i == s.step, colour,
             gp::RectF(pad + 28 * k, row + 1 * k, width - pad * 2 - 90 * k, 22 * k));
        if (i == s.step && in_step > 1.5f) {
            wchar_t elapsed[32];
            swprintf_s(elapsed, L"%.0f s", std::floor(in_step));
            text(g, elapsed, 12 * k, false, muted, gp::RectF(width - pad - 60 * k, row + 2 * k, 60 * k, 20 * k),
                 gp::StringAlignmentFar);
        }
        row += 30 * k;
    }

    // Progress bar.
    float goal;
    if (s.percent >= 0) {
        goal = s.percent / 100.0f;
    } else if (count > 0) {
        const float within = 0.85f * (1 - std::exp(-in_step / 3.0f));
        goal = (std::min(s.step, count) + (s.step < count ? within : 0)) / count;
    } else {
        goal = -1;
    }
    const float bar_y = height - 62 * k;
    const gp::RectF bar(pad, bar_y, width - pad * 2, 6 * k);
    gp::SolidBrush bar_track(surface);
    fill_rounded(g, bar_track, bar, 3 * k);
    if (goal >= 0) {
        s.shown += (goal - s.shown) * 0.12f;
        const float fill_width = std::max(bar.Height, bar.Width * std::clamp(s.shown, 0.0f, 1.0f));
        gp::LinearGradientBrush fill(gp::PointF(bar.X, 0), gp::PointF(bar.GetRight() + 1, 0), cyan, orchid);
        fill_rounded(g, fill, gp::RectF(bar.X, bar.Y, fill_width, bar.Height), 3 * k);
        // Shimmer travelling across the filled part.
        const float sweep = std::fmod(seconds * 0.6f, 1.4f) - 0.2f;
        const float shine_x = bar.X + fill_width * sweep;
        gp::LinearGradientBrush shine(gp::PointF(shine_x - 40 * k, 0), gp::PointF(shine_x + 40 * k, 0),
                                      gp::Color(0, 255, 255, 255), gp::Color(0, 255, 255, 255));
        gp::Color blend[] = {gp::Color(0, 255, 255, 255), gp::Color(110, 255, 255, 255), gp::Color(0, 255, 255, 255)};
        float positions[] = {0, 0.5f, 1};
        shine.SetInterpolationColors(blend, positions, 3);
        g.SetClip(gp::RectF(bar.X, bar.Y, fill_width, bar.Height));
        g.FillRectangle(&shine, shine_x - 40 * k, bar.Y, 80 * k, bar.Height);
        g.ResetClip();
    } else {
        const float span = bar.Width * 0.3f;
        const float x = bar.X - span + std::fmod(seconds * 0.7f, 1.0f) * (bar.Width + span);
        g.SetClip(bar);
        gp::LinearGradientBrush fill(gp::PointF(x, 0), gp::PointF(x + span + 1, 0), cyan, orchid);
        fill_rounded(g, fill, gp::RectF(x, bar.Y, span, bar.Height), 3 * k);
        g.ResetClip();
    }

    std::wstring status = s.detail;
    if (status.empty() && s.percent >= 0) status = std::to_wstring(s.percent) + L"%";
    if (status.empty()) {
        wchar_t elapsed[48];
        swprintf_s(elapsed, L"%.0f s elapsed", std::floor(seconds));
        status = elapsed;
    }
    text(g, status, 12 * k, false, muted, gp::RectF(pad, height - 44 * k, width - pad * 2 - 110 * k, 30 * k),
         gp::StringAlignmentNear, gp::StringAlignmentCenter);

    s.cancel_box = gp::RectF(width - pad - 92 * k, height - 44 * k, 92 * k, 30 * k);
    gp::SolidBrush button(s.hover_cancel ? gp::Color(255, 48, 55, 70) : surface);
    fill_rounded(g, button, s.cancel_box, 6 * k);
    gp::Pen button_edge(border, 1 * k);
    stroke_rounded(g, button_edge, s.cancel_box, 6 * k);
    text(g, cancelled_.load() ? L"Cancelling" : L"Cancel", 13 * k, false, ink, s.cancel_box,
         gp::StringAlignmentCenter, gp::StringAlignmentCenter);

    gp::Graphics screen(target);
    screen.DrawImage(&buffer, 0, 0);
}

void draw_empty_state(int width, int height, std::vector<std::uint8_t>& pixels) {
    ensure_gdiplus();
    pixels.assign(static_cast<std::size_t>(width) * height * 4, 0);
    gp::Bitmap bitmap(width, height, PixelFormat32bppARGB);
    {
        gp::Graphics g(&bitmap);
        g.SetSmoothingMode(gp::SmoothingModeAntiAlias);
        g.SetTextRenderingHint(gp::TextRenderingHintAntiAliasGridFit);
        const float w = static_cast<float>(width), h = static_cast<float>(height);
        const float k = std::min(w / 1920.0f, h / 1080.0f);

        gp::LinearGradientBrush sky(gp::PointF(0, 0), gp::PointF(0, h), gp::Color(255, 16, 19, 27),
                                    gp::Color(255, 9, 10, 14));
        g.FillRectangle(&sky, 0.0f, 0.0f, w, h);
        // A faint block grid that fades towards the edges.
        const float cell = std::max(8.0f, 64 * k);
        gp::Pen grid(gp::Color(14, 255, 255, 255), std::max(1.0f, k));
        for (float x = std::fmod(w / 2, cell); x < w; x += cell) g.DrawLine(&grid, x, 0.0f, x, h);
        for (float y = std::fmod(h / 2, cell); y < h; y += cell) g.DrawLine(&grid, 0.0f, y, w, y);
        gp::GraphicsPath glow_path;
        glow_path.AddEllipse(w / 2 - 700 * k, h / 2 - 420 * k, 1400 * k, 840 * k);
        gp::PathGradientBrush glow(&glow_path);
        glow.SetCenterColor(gp::Color(70, 64, 140, 200));
        gp::Color edge(0, 0, 0, 0);
        INT edges = 1;
        glow.SetSurroundColors(&edge, &edges);
        g.FillPath(&glow, &glow_path);

        const float mark = 132 * k;
        draw_mark(g, gp::RectF(w / 2 - mark / 2, h / 2 - 250 * k, mark, mark));
        text(g, L"Stage", 92 * k, true, ink, gp::RectF(0, h / 2 - 96 * k, w, 120 * k), gp::StringAlignmentCenter);
        text(g, L"Choose what this clip shows", 34 * k, false, gp::Color(255, 186, 194, 210),
             gp::RectF(0, h / 2 + 26 * k, w, 50 * k), gp::StringAlignmentCenter);

        const wchar_t* actions[] = {L"Import Flashback Replay", L"Open Minecraft World", L"Open Stage Project"};
        const float pill_w = 380 * k, pill_h = 64 * k, gap = 24 * k;
        float x = w / 2 - (pill_w * 3 + gap * 2) / 2;
        const float y = h / 2 + 110 * k;
        for (auto* action : actions) {
            const gp::RectF box(x, y, pill_w, pill_h);
            gp::SolidBrush fill(gp::Color(255, 24, 28, 38));
            fill_rounded(g, fill, box, pill_h / 2);
            gp::LinearGradientBrush edge_brush(gp::PointF(box.X, 0), gp::PointF(box.GetRight(), 0), cyan, orchid);
            gp::Pen edge_pen(&edge_brush, std::max(1.0f, 2 * k));
            stroke_rounded(g, edge_pen, box, pill_h / 2);
            text(g, action, 26 * k, true, ink, box, gp::StringAlignmentCenter, gp::StringAlignmentCenter);
            x += pill_w + gap;
        }
        text(g, L"Select this clip, then use the Source section of the Inspector", 26 * k, false, muted,
             gp::RectF(0, y + pill_h + 40 * k, w, 40 * k), gp::StringAlignmentCenter);
    }
    gp::BitmapData data;
    gp::Rect all(0, 0, width, height);
    if (bitmap.LockBits(&all, gp::ImageLockModeRead, PixelFormat32bppARGB, &data) != gp::Ok) return;
    for (int y = 0; y < height; ++y) {
        const auto* source = static_cast<const std::uint8_t*>(data.Scan0) + static_cast<std::ptrdiff_t>(y) * data.Stride;
        auto* row = pixels.data() + static_cast<std::size_t>(y) * width * 4;
        for (int x = 0; x < width; ++x) {
            row[x * 4 + 0] = source[x * 4 + 2];
            row[x * 4 + 1] = source[x * 4 + 1];
            row[x * 4 + 2] = source[x * 4 + 0];
            row[x * 4 + 3] = 255;
        }
    }
    bitmap.UnlockBits(&data);
}

// --- JSON -------------------------------------------------------------------

namespace {
struct Parser {
    std::string_view text;
    std::size_t at = 0;

    void space() {
        while (at < text.size() && (text[at] == ' ' || text[at] == '\n' || text[at] == '\r' || text[at] == '\t')) ++at;
    }
    bool literal(std::string_view word) {
        if (text.substr(at, word.size()) != word) return false;
        at += word.size();
        return true;
    }
    static void append_utf8(std::string& out, unsigned code) {
        if (code < 0x80) out += static_cast<char>(code);
        else if (code < 0x800) {
            out += static_cast<char>(0xC0 | (code >> 6));
            out += static_cast<char>(0x80 | (code & 0x3F));
        } else if (code < 0x10000) {
            out += static_cast<char>(0xE0 | (code >> 12));
            out += static_cast<char>(0x80 | ((code >> 6) & 0x3F));
            out += static_cast<char>(0x80 | (code & 0x3F));
        } else {
            out += static_cast<char>(0xF0 | (code >> 18));
            out += static_cast<char>(0x80 | ((code >> 12) & 0x3F));
            out += static_cast<char>(0x80 | ((code >> 6) & 0x3F));
            out += static_cast<char>(0x80 | (code & 0x3F));
        }
    }
    bool hex4(unsigned& code) {
        if (at + 4 > text.size()) return false;
        code = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = text[at++];
            code <<= 4;
            if (c >= '0' && c <= '9') code |= c - '0';
            else if (c >= 'a' && c <= 'f') code |= c - 'a' + 10;
            else if (c >= 'A' && c <= 'F') code |= c - 'A' + 10;
            else return false;
        }
        return true;
    }
    bool string(std::string& out) {
        if (at >= text.size() || text[at] != '"') return false;
        ++at;
        while (at < text.size()) {
            const char c = text[at++];
            if (c == '"') return true;
            if (c != '\\') {
                out += c;
                continue;
            }
            if (at >= text.size()) return false;
            const char e = text[at++];
            switch (e) {
            case 'n': out += '\n'; break;
            case 't': out += '\t'; break;
            case 'r': out += '\r'; break;
            case 'b': out += '\b'; break;
            case 'f': out += '\f'; break;
            case 'u': {
                unsigned code;
                if (!hex4(code)) return false;
                if (code >= 0xD800 && code < 0xDC00 && literal("\\u")) {
                    unsigned low;
                    if (!hex4(low)) return false;
                    code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00);
                }
                append_utf8(out, code);
                break;
            }
            default: out += e;
            }
        }
        return false;
    }
    bool value(Json& out, int depth) {
        if (depth > 32) return false;
        space();
        if (at >= text.size()) return false;
        const char c = text[at];
        if (c == '{') {
            ++at;
            out.type = Json::Type::object;
            space();
            if (at < text.size() && text[at] == '}') return ++at, true;
            for (;;) {
                space();
                std::string key;
                if (!string(key)) return false;
                space();
                if (at >= text.size() || text[at++] != ':') return false;
                if (!value(out.object[key], depth + 1)) return false;
                space();
                if (at < text.size() && text[at] == ',') { ++at; continue; }
                return at < text.size() && text[at++] == '}';
            }
        }
        if (c == '[') {
            ++at;
            out.type = Json::Type::array;
            space();
            if (at < text.size() && text[at] == ']') return ++at, true;
            for (;;) {
                out.array.emplace_back();
                if (!value(out.array.back(), depth + 1)) return false;
                space();
                if (at < text.size() && text[at] == ',') { ++at; continue; }
                return at < text.size() && text[at++] == ']';
            }
        }
        if (c == '"') {
            out.type = Json::Type::string;
            return string(out.string);
        }
        if (literal("true")) { out.type = Json::Type::boolean; out.boolean = true; return true; }
        if (literal("false")) { out.type = Json::Type::boolean; return true; }
        if (literal("null")) return true;
        const std::string number(text.substr(at, std::min<std::size_t>(64, text.size() - at)));
        char* end = nullptr;
        out.number = std::strtod(number.c_str(), &end);
        if (end == number.c_str()) return false;
        out.type = Json::Type::number;
        at += static_cast<std::size_t>(end - number.c_str());
        return true;
    }
};
} // namespace

std::optional<Json> Json::parse(std::string_view text) {
    Parser parser{text};
    Json result;
    if (!parser.value(result, 0)) return std::nullopt;
    return result;
}

const Json& Json::operator[](const std::string& key) const {
    static const Json none;
    if (type != Type::object) return none;
    const auto found = object.find(key);
    return found == object.end() ? none : found->second;
}

std::string Json::text(const std::string& fallback) const {
    return type == Type::string ? string : fallback;
}

} // namespace stage_ui
