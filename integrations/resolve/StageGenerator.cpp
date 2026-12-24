#include "StageUi.h"
#include "StageWorker.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <commdlg.h>
#include <cstdio>
#include <cstring>
#include <cwchar>
#include <emmintrin.h>
#include <iomanip>
#include <limits>
#include <locale>
#include <memory>
#include <mutex>
#include <optional>
#include <shellapi.h>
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

#ifndef STAGE_RESOLVE_VERSION
#define STAGE_RESOLVE_VERSION "0.0.0"
#endif

namespace {
using stage_ui::Json;
using stage_ui::narrow;
using stage_ui::widen;

constexpr char version_text[] = STAGE_RESOLVE_VERSION;
constexpr char help_url[] = "https://github.com/GermanCGArtist/Stage/blob/main/integrations/resolve/README.md";
constexpr char releases_url[] = "https://github.com/GermanCGArtist/Stage/releases";

// Parameter names. The original names stay stable so existing Resolve projects keep their values.
constexpr char project_parameter[] = "project";
constexpr char status_parameter[] = "status";
constexpr char browse_parameter[] = "browse";
constexpr char replay_parameter[] = "browseReplay";
constexpr char world_parameter[] = "browseWorld";
constexpr char edit_parameter[] = "editInStage";
constexpr char reload_parameter[] = "reload";
constexpr char auto_reload_parameter[] = "autoReload";
constexpr char revision_parameter[] = "revision";
constexpr char camera_parameter[] = "camera";
constexpr char fly_speed_parameter[] = "flySpeed";
constexpr char reset_camera_parameter[] = "resetCamera";
constexpr char speed_parameter[] = "speed";
constexpr char preset_parameter[] = "lookPreset";
constexpr char style_parameter[] = "style";
constexpr char tonemapper_parameter[] = "tonemapper";
constexpr char clock_enabled[] = "useClock";
constexpr char rain_enabled[] = "useRain";
constexpr char sun_enabled[] = "useSun";
constexpr char lens_enabled[] = "useLens";
constexpr char sky_preset_parameter[] = "skyPreset";
constexpr char effects_enabled[] = "useSkyEffects";
constexpr char focus_enabled[] = "useFocus";
constexpr char reset_lights_parameter[] = "resetLights";
constexpr char players_parameter[] = "showPlayers";
constexpr char mobs_parameter[] = "showMobs";
constexpr char others_parameter[] = "showOther";
constexpr char output_parameter[] = "output";
constexpr char renderer_parameter[] = "renderer";
constexpr char distance_parameter[] = "renderDistance";
constexpr char detail_parameter[] = "nearDetail";
constexpr char lods_parameter[] = "lods";
constexpr char samples_parameter[] = "samples";
constexpr char version_parameter[] = "versionInfo";
constexpr char update_parameter[] = "checkUpdates";
constexpr char help_parameter[] = "openHelp";
constexpr std::size_t max_frame_bytes = 256 * 1024 * 1024;
constexpr int max_cameras = 16;
constexpr int max_chunks = 256;

struct Control {
    const char* name;
    const char* label;
    const char* group;
    const char* hint;
    double initial;
    double minimum;
    double maximum;
    double slider_minimum;
    double slider_maximum;
    double increment;
    bool animates = true;
};

// Light parameters follow Stage's inspector order. `index` is the SceneLight value the worker expects.
struct Light {
    const char* name;
    const char* label;
    int index;
};

constexpr Light lights[] = {
    {"light1", "Torches", 1}, {"light2", "Soul Torches", 2}, {"light3", "Lanterns", 3},
    {"light4", "Soul Lanterns", 4}, {"light5", "Sea Lanterns", 5}, {"light6", "Glowstone", 6},
    {"light7", "Redstone Lamps", 7}, {"light8", "Froglights", 8}, {"light9", "Shroomlights", 9},
    {"light10", "End Rods", 10}, {"light11", "Fire and Lava", 11}, {"light0", "Other Lights", 0},
};

constexpr Control offset_control{"offset", "Start Offset (s)", "grpTiming",
    "Moves the point in the source where this clip starts. Positive values skip ahead.",
    0, -86400, 86400, -60, 60, 0.1};
constexpr Control speed_control{"speed", "Playback Speed", "grpTiming",
    "Plays the source faster or slower. 1 is the speed authored in Stage.",
    1, 0.01, 64, 0.1, 8, 0.05, false};
constexpr Control camera_controls[] = {
    {"x", "Offset X", "grpCamera", "Moves the camera east (+) or west (-) in blocks.", 0, -30000000, 30000000, -128, 128, 0.25},
    {"y", "Offset Height", "grpCamera", "Raises (+) or lowers (-) the camera in blocks.", 0, -4096, 4096, -64, 64, 0.25},
    {"z", "Offset Z", "grpCamera", "Moves the camera south (+) or north (-) in blocks.", 0, -30000000, 30000000, -128, 128, 0.25},
    {"yaw", "Yaw Offset", "grpCamera", "Turns the camera left or right in degrees.", 0, -3600, 3600, -180, 180, 0.5},
    {"pitch", "Pitch Offset", "grpCamera", "Tilts the camera up or down in degrees.", 0, -180, 180, -90, 90, 0.5},
    {"roll", "Roll Offset", "grpCamera", "Rolls the camera around its view axis in degrees.", 0, -3600, 3600, -180, 180, 0.5},
    {"fov", "Field of View Offset", "grpCamera", "Widens (+) or narrows (-) the lens in degrees.", 0, -180, 180, -45, 45, 0.5},
};
constexpr Control fly_speed_control{"flySpeed", "Fly Speed", "grpCamera",
    "Blocks moved per W/A/S/D/Q/E key press in the viewer. Hold Shift for four times the distance.",
    1.6, 0.05, 64, 0.1, 8, 0.1, false};
constexpr Control look_controls[] = {
    {"exposure", "Exposure (EV)", "grpLook", "Brightens or darkens the image in photographic stops.", 0, -16, 16, -4, 4, 0.05},
    {"contrast", "Contrast", "grpLook", "Multiplies the project's contrast. 1 keeps it unchanged.", 1, 0, 4, 0.5, 1.5, 0.01},
    {"saturation", "Saturation", "grpLook", "Multiplies the project's saturation. 0 is black and white.", 1, 0, 4, 0, 2, 0.01},
    {"vibrance", "Vibrance", "grpLook", "Multiplies the project's vibrance, which boosts muted colors first.", 1, 0, 4, 0, 2, 0.01},
    {"bloom", "Bloom", "grpLook", "Multiplies the glow around bright lights and the sun.", 1, 0, 8, 0, 3, 0.01},
};
constexpr Control sky_controls[] = {
    {"time_of_day", "Time of Day (h)", "grpSky", "Hour of the Minecraft day used while the override is on.", 12, 0, 24, 0, 24, 0.1},
    {"rain", "Rain", "grpSky", "Rain strength used while the override is on.", 0, 0, 1, 0, 1, 0.01},
    {"clouds", "Cloud Coverage", "grpSky", "Multiplies how much of the sky is covered by clouds.", 1, 0, 8, 0, 3, 0.01},
    {"fog", "Fog Density", "grpSky", "Multiplies the atmospheric fog.", 1, 0, 8, 0, 3, 0.01},
    {"water", "Water Reflections", "grpSky", "Multiplies the strength of reflections on water.", 1, 0, 8, 0, 2, 0.01},
    {"sunElevation", "Sun Elevation", "grpSky", "Height of the sun above the horizon in degrees.", 34, -80, 89, -80, 89, 0.5},
    {"sunAzimuth", "Sun Azimuth", "grpSky", "Compass direction of the sun in degrees.", 138, 0, 360, 0, 360, 0.5},
};
// Named like the fields of the worker's `SkyOverride`.
constexpr Control effect_controls[] = {
    {"stars", "Stars", "grpEffects", "Brightness of the stars. 0 hides them.", 1, 0, 4, 0, 3, 0.01},
    {"milky_way", "Milky Way", "grpEffects", "Brightness of the Milky Way.", 0.35, 0, 4, 0, 3, 0.01},
    {"meteors", "Shooting Stars per Minute", "grpEffects", "How often a shooting star appears.", 0, 0, 240, 0, 120, 1},
    {"star_rotation", "Star Rotation", "grpEffects", "Turns the stars in degrees. Keyframe it for star trails.", 0, -36000, 36000, 0, 360, 0.5},
    {"moon_brightness", "Moon", "grpEffects", "Brightness of the moon. 0 hides it.", 1, 0, 4, 0, 3, 0.01},
    {"moon_size", "Moon Size", "grpEffects", "Multiplies the size of the moon.", 1, 0.1, 20, 0.1, 10, 0.05},
    {"moon_phase", "Moon Phase", "grpEffects", "0 is a new moon, 0.5 a full moon, and 1 the next new moon.", 0.5, 0, 1, 0, 1, 0.01},
    {"moonlight", "Moonlight", "grpEffects", "How strongly the moon lights the world.", 1, 0, 8, 0, 4, 0.01},
    {"aurora", "Aurora", "grpEffects", "Strength of the northern lights. They need a night sky.", 0, 0, 4, 0, 3, 0.01},
    {"aurora_coverage", "Aurora Coverage", "grpEffects", "How much of the sky the northern lights fill.", 0.6, 0, 1, 0, 1, 0.01},
    {"aurora_speed", "Aurora Speed", "grpEffects", "How fast the northern lights move.", 1, 0, 20, 0, 5, 0.05, false},
    {"sun_size", "Sun Size", "grpEffects", "Multiplies the size of the sun.", 1, 0.1, 20, 0.1, 10, 0.05},
    {"eclipse", "Solar Eclipse", "grpEffects", "Moves the moon in front of the sun. 1 covers it completely.", 0, 0, 1, 0, 1, 0.01},
    {"halo", "Sun Halo", "grpEffects", "Ring and side suns of ice crystals.", 0, 0, 2, 0, 2, 0.01},
    {"rainbow", "Rainbow", "grpEffects", "Appears opposite a low sun.", 0, 0, 2, 0, 2, 0.01},
    {"lightning", "Lightning per Minute", "grpEffects", "How often lightning strikes.", 0, 0, 120, 0, 60, 1, false},
    {"cirrus", "High Clouds", "grpEffects", "Thin, streaked clouds high up.", 0, 0, 2, 0, 1.5, 0.01},
    {"cloud_height", "Cloud Height", "grpEffects", "Height of the clouds in blocks.", 260, 0, 2000, 100, 600, 1},
    {"cloud_speed", "Cloud Speed", "grpEffects", "How fast the clouds drift.", 1, 0, 100, 0, 20, 0.05, false},
};
constexpr Control focus_controls[] = {
    {"focusDistance", "Focus Distance", "grpFocus", "Distance in blocks at which the image is sharp.", 24, 0.5, 4000, 0.5, 200, 0.5},
    {"aperture", "Aperture (f-stop)", "grpFocus", "Smaller values blur more.", 1.4, 0.3, 32, 0.5, 16, 0.1},
};
constexpr Control lens_controls[] = {
    {"streaks", "Light Streaks", "grpLens", "Directional streaks from bright lights.", 0.35, 0, 1, 0, 1, 0.01},
    {"streakAngle", "Streak Angle", "grpLens", "Angle of the light streaks in degrees.", 0, 0, 180, 0, 180, 0.5},
    {"flares", "Lens Flares", "grpLens", "Ghosts and halos from the sun and bright lights.", 0.25, 0, 1, 0, 1, 0.01},
    {"vignette", "Vignette", "grpLens", "Darkens the corners of the frame.", 0.2, 0, 1, 0, 1, 0.01},
    {"fringing", "Chromatic Fringing", "grpLens", "Colored edges towards the frame border.", 0.1, 0, 1, 0, 1, 0.01},
};
constexpr Control shutter_control{"shutter", "Motion Blur (shutter angle)", "grpRender",
    "Blurs camera movement like a real shutter. 180 looks like film. 0 turns it off.",
    0, 0, 360, 0, 360, 1};
// Samples per pixel for each Anti-Aliasing option.
constexpr int sample_counts[] = {8, 1, 4, 16, 32, 64};
constexpr Control light_control{"", "", "grpLights",
    "Multiplies this kind of block light. 0 turns it off.", 1, 0, 16, 0, 2, 0.01};

const Control* find_control(std::string_view name) {
    static const Control* all[] = {&offset_control, &speed_control, &fly_speed_control, &shutter_control};
    for (auto* control : all) if (name == control->name) return control;
    for (const auto& control : camera_controls) if (name == control.name) return &control;
    for (const auto& control : look_controls) if (name == control.name) return &control;
    for (const auto& control : sky_controls) if (name == control.name) return &control;
    for (const auto& control : lens_controls) if (name == control.name) return &control;
    for (const auto& control : effect_controls) if (name == control.name) return &control;
    for (const auto& control : focus_controls) if (name == control.name) return &control;
    return nullptr;
}

using LoadPhase = StageWorker::LoadPhase;
constexpr const char* load_labels[] = {"", "Opening source", "Starting graphics",
    "Loading Minecraft assets", "Preparing replay and terrain", "Rendering first frame"};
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
    // The "choose a source" card, cached for the current output size.
    std::vector<std::uint8_t> placeholder;
    int placeholder_size[2]{};
    // Watches the source file so a save in Stage refreshes the clip.
    std::string watched_path;
    FILETIME watched_time{};
    ULONGLONG watched_at = 0;
};

struct Loading {
    std::atomic<LoadPhase>& phase;
    explicit Loading(Instance& state) : phase(state.loading) {}
    ~Loading() { phase.store(LoadPhase::idle); }
    void update(LoadPhase value) { phase.store(value); }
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

double number_at(OfxImageEffectHandle effect, const char* name, double time) {
    return number_at(effect, *find_control(name), time);
}

Instance* instance(OfxImageEffectHandle effect) {
    void* data = nullptr;
    check(props->propGetPointer(effect_properties(effect), kOfxPropInstanceData, 0, &data));
    return static_cast<Instance*>(data);
}

// --- Parameter definitions ---------------------------------------------------

OfxPropertySetHandle define(OfxParamSetHandle set, const char* type, const char* name, const char* label,
                            const char* group, const char* hint = nullptr) {
    OfxPropertySetHandle property;
    check(params->paramDefine(set, type, name, &property));
    check(props->propSetString(property, kOfxPropLabel, 0, label));
    if (group) props->propSetString(property, kOfxParamPropParent, 0, group);
    if (hint) props->propSetString(property, kOfxParamPropHint, 0, hint);
    return property;
}

void define_group(OfxParamSetHandle set, const char* name, const char* label, bool open, const char* hint) {
    const auto group = define(set, kOfxParamTypeGroup, name, label, nullptr, hint);
    props->propSetInt(group, kOfxParamPropGroupOpen, 0, open ? 1 : 0);
}

void define_number(OfxParamSetHandle set, const Control& control, const char* name = nullptr,
                   const char* label = nullptr) {
    const auto numeric = define(set, kOfxParamTypeDouble, name ? name : control.name,
                                label ? label : control.label, control.group, control.hint);
    props->propSetDouble(numeric, kOfxParamPropDefault, 0, control.initial);
    props->propSetDouble(numeric, kOfxParamPropMin, 0, control.minimum);
    props->propSetDouble(numeric, kOfxParamPropMax, 0, control.maximum);
    props->propSetDouble(numeric, kOfxParamPropDisplayMin, 0, control.slider_minimum);
    props->propSetDouble(numeric, kOfxParamPropDisplayMax, 0, control.slider_maximum);
    props->propSetDouble(numeric, kOfxParamPropIncrement, 0, control.increment);
    props->propSetInt(numeric, kOfxParamPropDigits, 0, control.increment < 0.1 ? 2 : 1);
    props->propSetInt(numeric, kOfxParamPropAnimates, 0, control.animates ? 1 : 0);
    props->propSetInt(numeric, kOfxParamPropPluginMayWrite, 0, 1);
}

void define_toggle(OfxParamSetHandle set, const char* name, const char* label, const char* group, bool initial,
                   const char* hint, bool animates = true) {
    const auto toggle = define(set, kOfxParamTypeBoolean, name, label, group, hint);
    props->propSetInt(toggle, kOfxParamPropDefault, 0, initial ? 1 : 0);
    props->propSetInt(toggle, kOfxParamPropAnimates, 0, animates ? 1 : 0);
}

void define_choice(OfxParamSetHandle set, const char* name, const char* label, const char* group,
                   std::initializer_list<const char*> options, const char* hint, bool animates = false) {
    const auto choice = define(set, kOfxParamTypeChoice, name, label, group, hint);
    int index = 0;
    for (const auto* option : options) props->propSetString(choice, kOfxParamPropChoiceOption, index++, option);
    props->propSetInt(choice, kOfxParamPropDefault, 0, 0);
    props->propSetInt(choice, kOfxParamPropAnimates, 0, animates ? 1 : 0);
}

void define_count(OfxParamSetHandle set, const char* name, const char* label, const char* group,
                  int maximum, const char* hint) {
    const auto count = define(set, kOfxParamTypeInteger, name, label, group, hint);
    props->propSetInt(count, kOfxParamPropDefault, 0, 0);
    props->propSetInt(count, kOfxParamPropMin, 0, 0);
    props->propSetInt(count, kOfxParamPropMax, 0, maximum);
    props->propSetInt(count, kOfxParamPropDisplayMin, 0, 0);
    props->propSetInt(count, kOfxParamPropDisplayMax, 0, maximum / 2);
    props->propSetInt(count, kOfxParamPropAnimates, 0, 0);
}

void define_button(OfxParamSetHandle set, const char* name, const char* label, const char* group,
                   const char* hint) {
    define(set, kOfxParamTypePushButton, name, label, group, hint);
}

void define_label(OfxParamSetHandle set, const char* name, const char* label, const char* group,
                  const char* initial, const char* hint) {
    const auto text = define(set, kOfxParamTypeString, name, label, group, hint);
    props->propSetString(text, kOfxParamPropStringMode, 0, kOfxParamStringIsSingleLine);
    props->propSetString(text, kOfxParamPropDefault, 0, initial);
    props->propSetInt(text, kOfxParamPropAnimates, 0, 0);
    props->propSetInt(text, kOfxParamPropEnabled, 0, 0);
    props->propSetInt(text, kOfxParamPropPluginMayWrite, 0, 1);
    props->propSetInt(text, kOfxParamPropEvaluateOnChange, 0, 0);
}

void define_parameters(OfxImageEffectHandle effect) {
    OfxParamSetHandle set;
    check(effects->getParamSet(effect, &set));

    define_group(set, "grpSource", "Source", true, "What this clip shows.");
    define_label(set, status_parameter, "Loaded", "grpSource", "Nothing loaded yet. Choose a source below.",
                 "The source this clip renders.");
    const auto project = define(set, kOfxParamTypeString, project_parameter, "Source File", "grpSource",
        "A Flashback replay (.zip), a Minecraft world folder, or a Stage project (.stage.json).");
    props->propSetString(project, kOfxParamPropStringMode, 0, kOfxParamStringIsFilePath);
    props->propSetInt(project, kOfxParamPropStringFilePathExists, 0, 1);
    props->propSetInt(project, kOfxParamPropAnimates, 0, 0);
    props->propSetInt(project, kOfxParamPropPluginMayWrite, 0, 1);
    define_button(set, replay_parameter, "Import Flashback Replay…", "grpSource",
                  "Choose a Flashback replay ZIP. It plays at its recorded speed.");
    define_button(set, world_parameter, "Open Minecraft World…", "grpSource",
                  "Choose a Minecraft Java world folder to fly through.");
    define_button(set, browse_parameter, "Open Stage Project…", "grpSource",
                  "Choose a .stage.json project with cameras, cuts, and looks edited in Stage.");
    define_button(set, edit_parameter, "Edit in Stage", "grpSource",
                  "Opens this source in the full Stage editor for cameras, cuts, retiming, sky cues, "
                  "resource packs, and terrain. Save there and the clip updates here.");
    define_button(set, reload_parameter, "Reload Source", "grpSource",
                  "Reads the source file again. Your Resolve keyframes are kept.");
    define_toggle(set, auto_reload_parameter, "Update After Saving in Stage", "grpSource", true,
                  "Reloads the clip when its Stage project is saved.", false);
    const auto revision = define(set, kOfxParamTypeInteger, revision_parameter, "Project Revision", "grpSource");
    props->propSetInt(revision, kOfxParamPropSecret, 0, 1);
    props->propSetInt(revision, kOfxParamPropAnimates, 0, 0);
    props->propSetInt(revision, kOfxParamPropPluginMayWrite, 0, 1);
    props->propSetInt(revision, kOfxParamPropEvaluateOnChange, 0, 1);

    define_group(set, "grpCamera", "Camera", true,
                 "Fly the camera in the viewer with Open FX Overlay, or offset it here.");
    define_choice(set, camera_parameter, "Camera", "grpCamera",
                  {"Director (follow cuts)", "Camera 1", "Camera 2", "Camera 3", "Camera 4", "Camera 5",
                   "Camera 6", "Camera 7", "Camera 8", "Camera 9", "Camera 10", "Camera 11", "Camera 12",
                   "Camera 13", "Camera 14", "Camera 15", "Camera 16"},
                  "Follow the project's director cuts or always use one camera. The Loaded line lists the "
                  "camera names.", true);
    for (const auto& control : camera_controls) define_number(set, control);
    define_number(set, fly_speed_control);
    define_button(set, reset_camera_parameter, "Reset Camera Offsets", "grpCamera",
                  "Removes every camera offset and its keyframes.");

    define_group(set, "grpTiming", "Timing", false, "Where and how fast the source plays.");
    define_number(set, offset_control);
    define_number(set, speed_control);

    define_group(set, "grpLook", "Look", true, "Stage's Vibrant Visuals grade. The defaults keep the project look.");
    define_choice(set, preset_parameter, "Look Preset", "grpLook",
                  {"Project Look", "Cinematic Vibrant", "Golden Hour HDR", "Noon Architect", "Moody Overcast",
                   "Neon Night"},
                  "Replaces the project's grade with one of Stage's presets.");
    define_choice(set, style_parameter, "Visual Style", "grpLook",
                  {"Project Style", "Vibrant Visuals", "Vanilla"},
                  "Vibrant Visuals adds Stage's lighting, sky, and water. Vanilla matches Minecraft.");
    define_choice(set, tonemapper_parameter, "Tonemapper", "grpLook",
                  {"Project Tonemapper", "AgX Punchy", "ACES Filmic", "Khronos PBR Neutral", "Reinhard Extended",
                   "AgX"},
                  "How bright highlights roll off into the output range.");
    for (const auto& control : look_controls) define_number(set, control);

    define_group(set, "grpSky", "Sky and Weather", false, "Time of day, rain, clouds, fog, and the sun.");
    define_choice(set, sky_preset_parameter, "Sky Preset", "grpSky",
                  {"Project Sky", "Plain", "Milky Way", "Aurora", "Blood Moon", "Meteor Shower", "Solar Eclipse",
                   "Rainbow", "Thunderstorm"},
                  "Shows this sky together with the time of day and weather it needs. "
                  "The overrides below still apply.");
    define_toggle(set, clock_enabled, "Override Time of Day", "grpSky", false,
                  "Uses the time below instead of the replay or project clock.");
    define_number(set, sky_controls[0]);
    define_toggle(set, rain_enabled, "Override Rain", "grpSky", false,
                  "Uses the rain amount below instead of the replay or project weather.");
    define_number(set, sky_controls[1]);
    define_number(set, sky_controls[2]);
    define_number(set, sky_controls[3]);
    define_number(set, sky_controls[4]);
    define_toggle(set, sun_enabled, "Custom Sun Direction", "grpSky", false,
                  "Places the sun with the angles below. Vibrant Visuals only.");
    define_number(set, sky_controls[5]);
    define_number(set, sky_controls[6]);

    define_group(set, "grpEffects", "Sky Effects", false,
                 "Stars, moon, aurora, eclipse, rainbow, lightning, and high clouds.");
    define_toggle(set, effects_enabled, "Override Sky Effects", "grpEffects", false,
                  "Uses the settings below instead of those of the project or the sky preset.");
    for (const auto& control : effect_controls) define_number(set, control);

    define_group(set, "grpFocus", "Depth of Field", false, "Blurs what is out of focus.");
    define_toggle(set, focus_enabled, "Override Focus", "grpFocus", false,
                  "Uses the focus below instead of the project's. Choose at least 32 anti-aliasing samples for a "
                  "smooth blur.");
    for (const auto& control : focus_controls) define_number(set, control);

    define_group(set, "grpLens", "Lens Effects", false, "Streaks, flares, vignette, and fringing.");
    define_toggle(set, lens_enabled, "Override Lens Effects", "grpLens", false,
                  "Uses these lens settings instead of the project's.");
    for (const auto& control : lens_controls) define_number(set, control);

    define_group(set, "grpLights", "Block Lights", false, "Brightness of each kind of block light.");
    for (const auto& light : lights) define_number(set, light_control, light.name, light.label);
    define_button(set, reset_lights_parameter, "Reset Block Lights", "grpLights", "Sets every light back to 1.");

    define_group(set, "grpVisibility", "Visibility", false, "Hide recorded players, mobs, or items.");
    define_toggle(set, players_parameter, "Players", "grpVisibility", true, "Shows recorded players.");
    define_toggle(set, mobs_parameter, "Mobs", "grpVisibility", true, "Shows animals and monsters.");
    define_toggle(set, others_parameter, "Items and Vehicles", "grpVisibility", true,
                  "Shows dropped items, minecarts, boats, and other entities.");

    define_group(set, "grpRender", "Render and Output", false, "Color output, renderer, and draw distance.");
    define_choice(set, output_parameter, "Output", "grpRender",
                  {"SDR Rec.709 (8-bit)", "SDR Rec.709 (16-bit)", "HDR10 PQ (Rec.2100)", "HLG (Rec.2100)"},
                  "Match this to your timeline color space. 16-bit avoids banding in skies. "
                  "HDR outputs need an HDR timeline.");
    define_choice(set, renderer_parameter, "Renderer", "grpRender", {"Project Renderer", "Raster", "Ray Tracing"},
                  "Ray tracing adds sun shadows and contact shading on GPUs with hardware ray queries.");
    define_choice(set, samples_parameter, "Anti-Aliasing", "grpRender",
                  {"Standard (8 samples)", "Off", "Fast (4 samples)", "High (16 samples)", "Very High (32 samples)",
                   "Maximum (64 samples)"},
                  "Smooths edges and distant terrain. More samples take longer to render.");
    define_number(set, shutter_control);
    define_count(set, distance_parameter, "Render Distance (0 = project)", "grpRender", max_chunks,
                 "How many chunks around the camera are drawn.");
    define_count(set, detail_parameter, "Full-Detail Distance (0 = project)", "grpRender", max_chunks,
                 "Chunks drawn at full detail before Stage uses lighter meshes.");
    define_choice(set, lods_parameter, "Distant Terrain", "grpRender",
                  {"Project Setting", "Distant LODs On", "Distant LODs Off"},
                  "Draws low-detail terrain beyond the render distance.");

    define_group(set, "grpAbout", "About and Updates", false, nullptr);
    const std::string version = std::string("Stage for DaVinci Resolve ") + version_text;
    define_label(set, version_parameter, "Version", "grpAbout", version.c_str(), nullptr);
    define_button(set, update_parameter, "Check for Updates", "grpAbout",
                  "Looks for a newer Stage for Resolve release and installs it.");
    define_button(set, help_parameter, "Open Guide", "grpAbout", "Opens the Stage for Resolve guide in your browser.");
}

// --- Windows helpers -----------------------------------------------------------

HWND resolve_window() {
    const auto window = GetForegroundWindow();
    DWORD owner_process = 0;
    GetWindowThreadProcessId(window, &owner_process);
    return owner_process == GetCurrentProcessId() ? window : nullptr;
}

std::string browse_file(bool replay) {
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
    return narrow(filename.c_str());
}

std::string browse_folder() {
    const HRESULT com = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);
    std::string result;
    IFileOpenDialog* dialog = nullptr;
    if (SUCCEEDED(CoCreateInstance(CLSID_FileOpenDialog, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&dialog)))) {
        DWORD options = 0;
        dialog->GetOptions(&options);
        dialog->SetOptions(options | FOS_PICKFOLDERS | FOS_FORCEFILESYSTEM | FOS_PATHMUSTEXIST);
        dialog->SetTitle(L"Open Minecraft World (choose the world folder)");
        wchar_t saves[MAX_PATH];
        if (GetEnvironmentVariableW(L"APPDATA", saves, MAX_PATH)) {
            std::wstring folder = std::wstring(saves) + L"\\.minecraft\\saves";
            IShellItem* start = nullptr;
            if (SUCCEEDED(SHCreateItemFromParsingName(folder.c_str(), nullptr, IID_PPV_ARGS(&start)))) {
                dialog->SetFolder(start);
                start->Release();
            }
        }
        IShellItem* item = nullptr;
        if (SUCCEEDED(dialog->Show(resolve_window())) && SUCCEEDED(dialog->GetResult(&item))) {
            PWSTR path = nullptr;
            if (SUCCEEDED(item->GetDisplayName(SIGDN_FILESYSPATH, &path))) {
                result = narrow(path);
                CoTaskMemFree(path);
            }
            item->Release();
        }
        dialog->Release();
    }
    if (SUCCEEDED(com)) CoUninitialize();
    return result;
}

void open_url(const char* url) {
    ShellExecuteW(nullptr, L"open", widen(url).c_str(), nullptr, nullptr, SW_SHOWNORMAL);
}

int ask(const std::wstring& text, UINT type) {
    return MessageBoxW(resolve_window(), text.c_str(), L"Stage for DaVinci Resolve", type | MB_SETFOREGROUND);
}

std::filesystem::path bundle_resources() {
    std::wstring path(32768, L'\0');
    const auto size = GetModuleFileNameW(module, path.data(), static_cast<DWORD>(path.size()));
    if (!size || size >= path.size()) return {};
    path.resize(size);
    return std::filesystem::path(path).parent_path().parent_path() / L"Resources";
}

std::filesystem::path worker_path() { return bundle_resources() / L"stage-resolve-worker.exe"; }

std::filesystem::path editor_path() {
    wchar_t value[32768];
    DWORD bytes = sizeof(value);
    for (const auto root : {HKEY_LOCAL_MACHINE, HKEY_CURRENT_USER}) {
        bytes = sizeof(value);
        if (RegGetValueW(root, L"SOFTWARE\\Stage for DaVinci Resolve", L"EditorPath", RRF_RT_REG_SZ, nullptr,
                         value, &bytes) == ERROR_SUCCESS) {
            std::filesystem::path editor(value);
            if (std::filesystem::is_regular_file(editor)) return editor;
        }
    }
    wchar_t program_files[MAX_PATH];
    if (GetEnvironmentVariableW(L"ProgramFiles", program_files, MAX_PATH)) {
        const auto editor = std::filesystem::path(program_files) / L"Stage" / L"stage.exe";
        if (std::filesystem::is_regular_file(editor)) return editor;
    }
    return {};
}

FILETIME modified_time(const std::string& path) {
    WIN32_FILE_ATTRIBUTE_DATA data{};
    if (path.empty() || !GetFileAttributesExW(widen(path).c_str(), GetFileExInfoStandard, &data)
        || (data.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) return {};
    return data.ftLastWriteTime;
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

std::ostringstream json_stream() {
    std::ostringstream json;
    json.imbue(std::locale::classic());
    json << std::setprecision(std::numeric_limits<double>::max_digits10);
    return json;
}

int output_bytes_per_pixel(OfxImageEffectHandle effect, double time) {
    return value_at<int>(effect, output_parameter, time) == 0 ? 4 : 8;
}

std::string frame_request(OfxImageEffectHandle effect, const char* path, double time,
                          double fps, int width, int height, std::optional<int> revision = {},
                          bool progress = true) {
    auto json = json_stream();
    const auto flag = [&](const char* name) { return value_at<int>(effect, name, time) != 0; };
    const auto choice = [&](const char* name) { return value_at<int>(effect, name, time); };
    json << "{\"command\":\"frame\",\"project\":";
    json_string(json, path);
    json << ",\"progress\":" << (progress ? "true" : "false")
         << ",\"revision\":" << (revision ? *revision : choice(revision_parameter))
         << ",\"auto_reload\":" << (flag(auto_reload_parameter) ? "true" : "false")
         << ",\"width\":" << width << ",\"height\":" << height
         << ",\"seconds\":" << number_at(effect, offset_control, time)
                + time / fps * number_at(effect, speed_control, time)
         << ",\"output\":" << choice(output_parameter)
         << ",\"position\":[" << number_at(effect, "x", time) << ',' << number_at(effect, "y", time) << ','
         << number_at(effect, "z", time) << ']';
    for (const char* name : {"yaw", "pitch", "roll", "fov", "exposure", "contrast", "saturation", "vibrance",
                             "bloom", "clouds", "fog", "water"}) {
        json << ",\"" << name << "\":" << number_at(effect, name, time);
    }
    const auto sample_choice = std::clamp(choice(samples_parameter), 0, static_cast<int>(std::size(sample_counts)) - 1);
    json << ",\"samples\":" << sample_counts[sample_choice];
    const double shutter = number_at(effect, shutter_control, time) / 360.0;
    if (shutter > 0) {
        json << ",\"shutter\":" << shutter / fps * number_at(effect, speed_control, time) << ",\"drift\":[";
        // Keyframed camera offsets also move while the shutter is open.
        for (std::size_t i = 0; i < std::size(camera_controls); ++i) {
            json << (i ? "," : "") << number_at(effect, camera_controls[i], time + shutter / 2)
                - number_at(effect, camera_controls[i], time - shutter / 2);
        }
        json << ']';
    }
    json << ",\"time_of_day\":";
    if (flag(clock_enabled)) json << number_at(effect, "time_of_day", time); else json << "null";
    json << ",\"rain\":";
    if (flag(rain_enabled)) json << number_at(effect, "rain", time); else json << "null";
    json << ",\"sun\":";
    if (flag(sun_enabled)) {
        json << '[' << number_at(effect, "sunElevation", time) << ',' << number_at(effect, "sunAzimuth", time) << ']';
    } else {
        json << "null";
    }
    json << ",\"lens\":";
    if (flag(lens_enabled)) {
        json << '[';
        for (std::size_t i = 0; i < std::size(lens_controls); ++i) {
            json << (i ? "," : "") << number_at(effect, lens_controls[i], time);
        }
        json << ']';
    } else {
        json << "null";
    }
    if (flag(effects_enabled)) {
        json << ",\"sky\":{";
        for (std::size_t i = 0; i < std::size(effect_controls); ++i) {
            json << (i ? ",\"" : "\"") << effect_controls[i].name << "\":" << number_at(effect, effect_controls[i], time);
        }
        json << '}';
    }
    if (flag(focus_enabled)) {
        json << ",\"focus\":[" << number_at(effect, focus_controls[0], time) << ','
             << number_at(effect, focus_controls[1], time) << ']';
    }
    double light_values[12];
    for (const auto& light : lights) {
        light_values[light.index] = std::clamp(value_at<double>(effect, light.name, time), 0.0, 16.0);
    }
    json << ",\"lights\":[";
    for (int i = 0; i < 12; ++i) json << (i ? "," : "") << (std::isfinite(light_values[i]) ? light_values[i] : 1.0);
    json << "],\"visibility\":[" << (flag(players_parameter) ? "true" : "false") << ','
         << (flag(mobs_parameter) ? "true" : "false") << ',' << (flag(others_parameter) ? "true" : "false") << ']'
         << ",\"camera\":" << choice(camera_parameter)
         << ",\"renderer\":" << choice(renderer_parameter)
         << ",\"render_distance\":" << choice(distance_parameter)
         << ",\"near_detail\":" << choice(detail_parameter)
         << ",\"lods\":" << choice(lods_parameter)
         << ",\"look_preset\":" << choice(preset_parameter)
         << ",\"sky_preset\":" << choice(sky_preset_parameter)
         << ",\"style\":" << choice(style_parameter)
         << ",\"tonemapper\":" << choice(tonemapper_parameter) << "}\n";
    return json.str();
}

std::string format_duration(double seconds) {
    const auto total = static_cast<long long>(std::llround(std::max(0.0, seconds)));
    char text[32];
    if (total >= 3600) std::snprintf(text, sizeof(text), "%lld:%02lld:%02lld", total / 3600, total / 60 % 60, total % 60);
    else std::snprintf(text, sizeof(text), "%lld:%02lld", total / 60, total % 60);
    return text;
}

std::string describe_source(const std::string& info) {
    const auto parsed = Json::parse(info);
    if (!parsed) return {};
    const auto& value = *parsed;
    std::string text = value["name"].text("Source");
    text += "  ·  " + value["kind"].text();
    if (value["duration"].type == Json::Type::number) text += "  ·  " + format_duration(value["duration"].num());
    if (!value["version"].text().empty()) text += "  ·  Minecraft " + value["version"].text();
    const auto& cameras = value["cameras"].array;
    if (!cameras.empty()) {
        text += "  ·  Cameras: ";
        for (std::size_t i = 0; i < cameras.size() && i < static_cast<std::size_t>(max_cameras); ++i) {
            text += (i ? ", " : "") + std::to_string(i + 1) + " " + cameras[i].text();
        }
    }
    if (value["ray_tracing_fallback"].flag()) text += "  ·  Ray tracing unavailable, using raster";
    return text;
}

void set_status(OfxImageEffectHandle effect, const std::string& text) {
    params->paramSetValue(parameter(effect, status_parameter), text.c_str());
}

std::vector<std::wstring> load_steps() {
    std::vector<std::wstring> steps;
    for (unsigned i = 1; i <= phase_count; ++i) steps.push_back(widen(load_labels[i]));
    return steps;
}

// Loads `path` with a progress window and renders a small first frame.
bool prepare_source(OfxImageEffectHandle effect, OfxPropertySetHandle in, const char* path,
                    std::optional<int> revision = {}) {
    double time = 0, fps = 0;
    props->propGetDouble(in, kOfxPropTime, 0, &time);
    props->propGetDouble(effect_properties(effect), kOfxImageEffectPropFrameRate, 0, &fps);
    if (!std::isfinite(time)) time = 0;
    if (!std::isfinite(fps) || fps <= 0) fps = 24;
    auto& state = *instance(effect);
    // Resolve may be finishing another frame. Let its normal render action load the source.
    std::unique_lock lock(state.worker_mutex, std::try_to_lock);
    if (!lock.owns_lock()) return true;
    const auto name = std::filesystem::path(widen(path)).filename().wstring();
    stage_ui::ProgressWindow window(resolve_window(), L"Loading " + name, load_steps());
    constexpr int width = 320, height = 180;
    const auto request = frame_request(effect, path, time, fps, width, height, revision);
    if (request.size() > 64 * 1024) return true;
    Loading loading(state);
    loading.update(LoadPhase::source);
    const auto result = state.worker.render(worker_path(), request,
        static_cast<std::size_t>(width) * height * output_bytes_per_pixel(effect, time),
        [&] { return window.cancelled(); },
        [&](LoadPhase phase) {
            loading.update(phase);
            window.set_step(static_cast<int>(phase) - 1);
        });
    window.close();
    if (result == StageWorker::Result::error) {
        const auto error = state.worker.error;
        lock.unlock();
        set_status(effect, "Could not load: " + error);
        ask(L"Stage could not load this source.\n\n" + widen(error), MB_OK | MB_ICONERROR);
    } else if (result == StageWorker::Result::frame) {
        set_status(effect, describe_source(state.worker.info));
        state.watched_path = path;
        state.watched_time = modified_time(path);
    }
    return result == StageWorker::Result::frame;
}

void choose_source(OfxImageEffectHandle effect, OfxPropertySetHandle in, const std::string& selected) {
    if (selected.empty()) return;
    if (prepare_source(effect, in, selected.c_str())) {
        check(params->paramSetValue(parameter(effect, project_parameter), selected.c_str()));
    }
}

void bump_revision(OfxImageEffectHandle effect) {
    const auto revision = parameter(effect, revision_parameter);
    int current = 0;
    check(params->paramGetValue(revision, &current));
    check(params->paramSetValue(revision, current == std::numeric_limits<int>::max() ? 0 : current + 1));
}

// Bumps the revision after the source file was saved, so Resolve drops its cached frames.
void poll_source_change(OfxImageEffectHandle effect, Instance& state) {
    const auto now = GetTickCount64();
    if (now - state.watched_at < 750) return;
    state.watched_at = now;
    char* path = nullptr;
    if (params->paramGetValue(parameter(effect, project_parameter), &path) != kOfxStatOK || !path || !*path) return;
    int enabled = 0;
    params->paramGetValue(parameter(effect, auto_reload_parameter), &enabled);
    const auto current = modified_time(path);
    if (state.watched_path != path) {
        state.watched_path = path;
        state.watched_time = current;
        return;
    }
    if (!enabled || CompareFileTime(&current, &state.watched_time) == 0) return;
    state.watched_time = current;
    if (current.dwLowDateTime || current.dwHighDateTime) {
        trace("source changed on disk");
        bump_revision(effect);
    }
}

void reset_parameters(OfxImageEffectHandle effect, const char* label,
                      const std::vector<std::pair<const char*, double>>& values) {
    OfxParamSetHandle set;
    check(effects->getParamSet(effect, &set));
    const bool open = params->paramEditBegin(set, label) == kOfxStatOK;
    for (const auto& [name, value] : values) {
        const auto handle = parameter(effect, name);
        params->paramDeleteAllKeys(handle);
        params->paramSetValue(handle, value);
    }
    if (open) params->paramEditEnd(set);
}

void edit_in_stage(OfxImageEffectHandle effect, OfxPropertySetHandle in) {
    char* raw = nullptr;
    check(params->paramGetValue(parameter(effect, project_parameter), &raw));
    const std::string source = raw ? raw : "";
    if (source.empty()) {
        ask(L"Choose a Flashback replay, Minecraft world, or Stage project first.", MB_OK | MB_ICONINFORMATION);
        return;
    }
    const auto editor = editor_path();
    if (editor.empty()) {
        if (ask(L"The Stage editor is not installed. Run the latest Stage for Resolve installer to add it.\n\n"
                L"Open the download page now?", MB_YESNO | MB_ICONQUESTION) == IDYES) {
            open_url(releases_url);
        }
        return;
    }
    std::string project = source;
    if (!(source.size() > 11 && _stricmp(source.c_str() + source.size() - 11, ".stage.json") == 0)) {
        // A replay or world needs a project file that Stage can save camera and look edits into.
        StageWorker helper;
        stage_ui::ProgressWindow window(resolve_window(), L"Preparing Stage project", {});
        window.set_detail(L"Creating a project next to the source…");
        auto json = json_stream();
        json << "{\"command\":\"make_project\",\"source\":";
        json_string(json, source);
        json << "}\n";
        const auto result = helper.command(worker_path(), json.str(), [&] { return window.cancelled(); });
        window.close();
        if (result != StageWorker::Result::frame) {
            if (result == StageWorker::Result::error) {
                ask(L"Stage could not create a project for this source.\n\n" + widen(helper.error), MB_OK | MB_ICONERROR);
            }
            return;
        }
        const auto reply = Json::parse(helper.reply);
        project = reply ? (*reply)["project"].text() : "";
        if (project.empty()) return;
    }
    const auto arguments = L"--project \"" + widen(project) + L"\"";
    const auto launched = reinterpret_cast<INT_PTR>(ShellExecuteW(nullptr, L"open", editor.c_str(),
        arguments.c_str(), editor.parent_path().c_str(), SW_SHOWNORMAL));
    if (launched <= 32) {
        ask(L"Windows could not start the Stage editor at\n" + editor.wstring(), MB_OK | MB_ICONERROR);
        return;
    }
    if (project != source) {
        // Point the clip at the project so the editor's saves show up here.
        params->paramSetValue(parameter(effect, project_parameter), project.c_str());
        params->paramSetValue(parameter(effect, auto_reload_parameter), 1);
        auto& state = *instance(effect);
        state.watched_path = project;
        state.watched_time = modified_time(project);
        set_status(effect, "Editing in Stage: " + std::filesystem::path(widen(project)).filename().string()
                   + ". Save in Stage to update this clip.");
    }
    (void)in;
}

void check_for_updates() {
    StageWorker helper;
    Json release;
    {
        stage_ui::ProgressWindow window(resolve_window(), L"Checking for updates", {});
        window.set_detail(L"Contacting GitHub…");
        const auto result = helper.command(worker_path(), "{\"command\":\"check_update\"}\n",
                                           [&] { return window.cancelled(); }, {}, std::chrono::seconds(60));
        window.close();
        if (result == StageWorker::Result::cancelled) return;
        if (result == StageWorker::Result::error) {
            ask(L"Stage could not check for updates.\n\n" + widen(helper.error), MB_OK | MB_ICONWARNING);
            return;
        }
        auto parsed = Json::parse(helper.reply);
        if (!parsed) return;
        release = std::move(*parsed);
    }
    if (!release["available"].flag()) {
        ask(L"You have the latest version, Stage for DaVinci Resolve " + widen(version_text) + L".",
            MB_OK | MB_ICONINFORMATION);
        return;
    }
    std::wstring prompt = L"Stage for DaVinci Resolve " + widen(release["latest"].text()) + L" is available. You have "
        + widen(version_text) + L".\n\n";
    if (!release["notes"].text().empty()) prompt += widen(release["notes"].text()) + L"\n\n";
    prompt += L"Download and install it now? The installer finishes when you quit DaVinci Resolve.";
    if (ask(prompt, MB_YESNO | MB_ICONQUESTION) != IDYES) return;

    auto json = json_stream();
    json << "{\"command\":\"download_update\",\"url\":";
    json_string(json, release["url"].text());
    json << ",\"sha256\":";
    json_string(json, release["sha256"].text());
    json << ",\"size\":" << static_cast<long long>(release["size"].num()) << "}\n";
    StageWorker::Result result;
    {
        stage_ui::ProgressWindow window(resolve_window(), L"Downloading Stage " + widen(release["latest"].text()), {});
        window.set_percent(0);
        result = helper.command(worker_path(), json.str(), [&] { return window.cancelled(); },
            [&](int percent) {
                window.set_percent(percent);
                window.set_detail(std::to_wstring(percent) + L"% downloaded");
            });
        window.close();
    }
    if (result == StageWorker::Result::cancelled) return;
    const auto reply = Json::parse(helper.reply);
    const auto installer = reply ? (*reply)["path"].text() : "";
    if (result == StageWorker::Result::error || installer.empty()) {
        ask(L"The update could not be downloaded.\n\n" + widen(helper.error), MB_OK | MB_ICONWARNING);
        return;
    }
    const auto launched = reinterpret_cast<INT_PTR>(
        ShellExecuteW(nullptr, L"open", widen(installer).c_str(), L"/update", nullptr, SW_SHOWNORMAL));
    if (launched <= 32) {
        ask(L"Windows could not start the installer at\n" + widen(installer), MB_OK | MB_ICONERROR);
        return;
    }
    ask(L"The installer is ready. Save your project and quit DaVinci Resolve. "
        L"The update installs as soon as Resolve closes.", MB_OK | MB_ICONINFORMATION);
}

// --- Rendering -------------------------------------------------------------------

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

// Widens one RGBA pixel of 8 or 16 bits per channel to opaque floats.
inline void copy_pixel(const std::uint8_t* source, bool wide, float* target) {
    const auto zero = _mm_setzero_si128();
    __m128i channels;
    if (wide) {
        channels = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(source));
    } else {
        int packed;
        std::memcpy(&packed, source, sizeof(packed));
        channels = _mm_unpacklo_epi8(_mm_cvtsi32_si128(packed), zero);
    }
    const auto scale = _mm_set1_ps(1.0f / (wide ? 65535.0f : 255.0f));
    _mm_storeu_ps(target, _mm_mul_ps(_mm_cvtepi32_ps(_mm_unpacklo_epi16(channels, zero)), scale));
    target[3] = 1.0f;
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
    if (!buffer || !depth || std::strcmp(depth, kOfxBitDepthFloat) != 0) return kOfxStatErrFormat;

    auto& state = *instance(effect);
    std::lock_guard worker_lock(state.worker_mutex);
    const int width = bounds[2] - bounds[0];
    const int height = bounds[3] - bounds[1];
    if (width <= 0 || height <= 0) return kOfxStatOK;
    // Resolve may leave an output image's component tag unset for a generator.
    // The descriptor negotiates RGBA, so still verify that each row fits RGBA.
    constexpr auto bytes_per_float_pixel = static_cast<std::int64_t>(4 * sizeof(float));
    if (std::abs(static_cast<std::int64_t>(stride)) < width * bytes_per_float_pixel) return kOfxStatErrFormat;
    const int bytes_per_pixel = output_bytes_per_pixel(effect, time);
    const auto size = static_cast<std::uint64_t>(width) * height * bytes_per_pixel;
    if (size > max_frame_bytes) {
        show_message(effect, state, "This resolution exceeds the Stage generator's frame size limit.");
        return kOfxStatFailed;
    }

    const auto* path = value_at<char*>(effect, project_parameter, time);
    const bool project_selected = path && *path;
    const std::uint8_t* pixels = nullptr;
    bool wide = false;
    if (project_selected) {
        double fps = 0;
        check(props->propGetDouble(effect_properties(effect), kOfxImageEffectPropFrameRate, 0, &fps));
        if (!(fps > 0) || !std::isfinite(fps) || !std::isfinite(time)) return kOfxStatErrValue;
        const auto request = frame_request(effect, path, time, fps, width, height, {}, true);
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
        pixels = state.worker.pixels.data();
        wide = bytes_per_pixel == 8;
    } else {
        if (state.placeholder_size[0] != width || state.placeholder_size[1] != height) {
            stage_ui::draw_empty_state(width, height, state.placeholder);
            state.placeholder_size[0] = width;
            state.placeholder_size[1] = height;
        }
        pixels = state.placeholder.data();
    }
    show_message(effect, state, {});

    const int source_bpp = wide ? 8 : 4;
    for (int y = std::max(window[1], bounds[1]); y < std::min(window[3], bounds[3]); ++y) {
        if (effects->abort(effect)) break;
        auto* row = reinterpret_cast<float*>(static_cast<char*>(buffer)
            + static_cast<std::ptrdiff_t>(y - bounds[1]) * stride);
        const auto* source_row = pixels + static_cast<std::size_t>(bounds[3] - 1 - y) * width * source_bpp;
        const int first = std::max(window[0], bounds[0]) - bounds[0];
        const int last = std::min(window[2], bounds[2]) - bounds[0];
        for (int column = first; column < last; ++column) {
            copy_pixel(source_row + static_cast<std::size_t>(column) * source_bpp, wide,
                       row + static_cast<std::size_t>(column) * 4);
        }
    }
    return kOfxStatOK;
}

// --- Viewer camera -----------------------------------------------------------------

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

struct Painter {
    OfxDrawContextHandle context;
    void colour(float r, float g, float b, float a = 1) const {
        const OfxRGBAColourF c{r, g, b, a};
        draw->setColour(context, &c);
    }
    void rect(double x1, double y1, double x2, double y2) const {
        const OfxPointD corners[] = {{x1, y1}, {x2, y2}};
        draw->draw(context, kOfxDrawPrimitiveRectangle, corners, 2);
    }
    void label(const std::string& value, double x, double y, OfxDrawTextAlignment align) const {
        const OfxPointD at{x, y};
        draw->drawText(context, value.c_str(), &at, align);
    }
};

void draw_loading_card(const Painter& p, OfxPointD center, const double* scale, const double* size,
                       LoadPhase phase) {
    const double sx = scale[0], sy = scale[1];
    p.colour(0.035f, 0.04f, 0.055f, 0.92f);
    p.rect(center.x - size[0] / 2, center.y - size[1] / 2, center.x + size[0] / 2, center.y + size[1] / 2);
    const double hw = 170 * sx, hh = 62 * sy;
    p.colour(0.16f, 0.18f, 0.23f);
    p.rect(center.x - hw - sx, center.y - hh - sy, center.x + hw + sx, center.y + hh + sy);
    p.colour(0.075f, 0.085f, 0.11f);
    p.rect(center.x - hw, center.y - hh, center.x + hw, center.y + hh);
    // Accent strip from cyan to orchid.
    constexpr int bands = 16;
    for (int i = 0; i < bands; ++i) {
        const float t = static_cast<float>(i) / (bands - 1);
        p.colour(0.25f + 0.53f * t, 0.9f - 0.41f * t, 1.0f);
        p.rect(center.x - hw + 2 * hw * i / bands, center.y + hh - 3 * sy,
               center.x - hw + 2 * hw * (i + 1) / bands, center.y + hh);
    }
    const auto step = static_cast<unsigned>(phase);
    p.colour(0.55f, 0.6f, 0.68f);
    p.label("STAGE  ·  LOADING  " + std::to_string(step) + " / " + std::to_string(phase_count),
            center.x, center.y + 30 * sy, kOfxDrawTextAlignmentCenterH);
    p.colour(0.92f, 0.94f, 0.97f);
    p.label(load_labels[step], center.x, center.y + 8 * sy, kOfxDrawTextAlignmentCenterH);
    const double width = 140 * sx, gap = 4 * sx;
    const double segment = (2 * width - gap * (phase_count - 1)) / phase_count;
    for (unsigned i = 0; i < phase_count; ++i) {
        const double x = center.x - width + i * (segment + gap);
        if (i + 1 < step) p.colour(0.36f, 0.89f, 0.63f);
        else if (i + 1 == step) p.colour(0.25f, 0.9f, 1.0f);
        else p.colour(0.2f, 0.23f, 0.29f);
        p.rect(x, center.y - 22 * sy, x + segment, center.y - 16 * sy);
    }
    p.colour(0.55f, 0.6f, 0.68f);
    p.label("Loading feedback never appears in renders", center.x, center.y - 42 * sy,
            kOfxDrawTextAlignmentCenterH);
}

void draw_camera(OfxPropertySetHandle in, OfxPointD center, const double* scale, const double* size,
                 bool active, LoadPhase phase) {
    void* raw_context = nullptr;
    if (props->propGetPointer(in, kOfxInteractPropDrawContext, 0, &raw_context) != kOfxStatOK
        || !raw_context) return;
    const Painter p{static_cast<OfxDrawContextHandle>(raw_context)};
    if (phase != LoadPhase::idle) {
        draw_loading_card(p, center, scale, size, phase);
        return;
    }
    const double x = 14 * scale[0], y = 14 * scale[1];
    const OfxPointD ring[] = {{center.x - x, center.y - y}, {center.x + x, center.y + y}};
    const OfxPointD cross[] = {{center.x - x / 2, center.y}, {center.x + x / 2, center.y},
                               {center.x, center.y - y / 2}, {center.x, center.y + y / 2}};
    // A soft shadow keeps the reticle readable over bright skies.
    p.colour(0, 0, 0, 0.45f);
    draw->setLineWidth(p.context, 4);
    draw->draw(p.context, kOfxDrawPrimitiveEllipse, ring, 2);
    if (active) p.colour(0.25f, 0.9f, 1.0f);
    else p.colour(1, 1, 1, 0.95f);
    draw->setLineWidth(p.context, 2);
    draw->draw(p.context, kOfxDrawPrimitiveEllipse, ring, 2);
    draw->draw(p.context, kOfxDrawPrimitiveLines, cross, 4);
    const std::string hint = active ? "W A S D move   ·   Q / E height   ·   drag to look   ·   Shift faster   ·   Esc done"
                                    : "Click the reticle to fly the Stage camera";
    p.colour(0, 0, 0, 0.6f);
    p.label(hint, center.x + scale[0], center.y - 29 * scale[1], kOfxDrawTextAlignmentCenterH);
    if (active) p.colour(0.25f, 0.9f, 1.0f);
    else p.colour(1, 1, 1, 0.95f);
    p.label(hint, center.x, center.y - 28 * scale[1], kOfxDrawTextAlignmentCenterH);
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
    const double step = number_at(effect, fly_speed_control, time) * (GetKeyState(VK_SHIFT) < 0 ? 4.0 : 1.0);
    const double yaw = (base_yaw + number_at(effect, "yaw", time)) * radians;
    const double pitch = (base_pitch + number_at(effect, "pitch", time)) * radians;
    const double delta[] = {
        movement.forward * std::sin(yaw) * std::cos(pitch) + movement.right * std::cos(yaw),
        movement.forward * std::sin(pitch) + movement.up,
        -movement.forward * std::cos(yaw) * std::cos(pitch) + movement.right * std::sin(yaw)
    };
    CameraEdit edit(effect);
    for (std::size_t axis = 0; axis < std::size(delta); ++axis) {
        if (std::abs(delta[axis]) < 0.000001) continue;
        const auto& control = camera_controls[axis];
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
        if (phase == LoadPhase::idle) {
            poll_source_change(effect, state);
            apply_viewer_keys(viewer, state, effect, time);
        }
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
        const double yaw = number_at(effect, "yaw", time);
        const double pitch = number_at(effect, "pitch", time) + base_pitch;
        CameraEdit edit(effect);
        set_offset(effect, *find_control("yaw"), time, yaw + (position.x - viewer.previous.x) / scale[0] * 0.2);
        set_offset(effect, *find_control("pitch"), time,
                   std::clamp(pitch + (position.y - viewer.previous.y) / scale[1] * 0.2, -89.0, 89.0) - base_pitch);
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

// --- Actions -------------------------------------------------------------------------

OfxStatus instance_changed(OfxImageEffectHandle effect, OfxPropertySetHandle in) {
    char* changed = nullptr;
    if (props->propGetString(in, kOfxPropName, 0, &changed) != kOfxStatOK || !changed) {
        return kOfxStatReplyDefault;
    }
    char* reason = nullptr;
    props->propGetString(in, kOfxPropChangeReason, 0, &reason);
    const bool by_user = reason && std::strcmp(reason, kOfxChangeUserEdited) == 0;
    trace(changed);
    const std::string_view name(changed);
    if (name == replay_parameter) {
        choose_source(effect, in, browse_file(true));
    } else if (name == browse_parameter) {
        choose_source(effect, in, browse_file(false));
    } else if (name == world_parameter) {
        choose_source(effect, in, browse_folder());
    } else if (name == project_parameter && by_user) {
        // Resolve's own file picker or a typed path.
        char* path = nullptr;
        check(params->paramGetValue(parameter(effect, project_parameter), &path));
        if (path && *path) prepare_source(effect, in, path);
        else set_status(effect, "Nothing loaded yet. Choose a source below.");
    } else if (name == reload_parameter) {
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
    } else if (name == edit_parameter) {
        edit_in_stage(effect, in);
    } else if (name == reset_camera_parameter) {
        std::vector<std::pair<const char*, double>> values;
        for (const auto& control : camera_controls) values.emplace_back(control.name, 0.0);
        reset_parameters(effect, "Reset Stage Camera", values);
    } else if (name == reset_lights_parameter) {
        std::vector<std::pair<const char*, double>> values;
        for (const auto& light : lights) values.emplace_back(light.name, 1.0);
        reset_parameters(effect, "Reset Block Lights", values);
    } else if (name == update_parameter) {
        check_for_updates();
    } else if (name == help_parameter) {
        open_url(help_url);
    } else if (by_user) {
        poll_source_change(effect, *instance(effect));
    }
    return kOfxStatOK;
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
        props->propSetString(property, kOfxPropPluginDescription, 0,
            "Renders Minecraft Flashback replays, worlds, and Stage projects on the timeline.");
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
    if (name == kOfxActionInstanceChanged) return instance_changed(effect, in);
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
OfxPlugin plugin = {kOfxImageEffectPluginApi, 1, "com.stage.resolve.generator", 1, 3, set_host, dispatch};
}

BOOL WINAPI DllMain(HINSTANCE dll, DWORD reason, LPVOID) {
    if (reason == DLL_PROCESS_ATTACH) module = dll;
    return TRUE;
}

OfxExport int OfxGetNumberOfPlugins() { return 1; }
OfxExport OfxPlugin* OfxGetPlugin(int index) { return index == 0 ? &plugin : nullptr; }
