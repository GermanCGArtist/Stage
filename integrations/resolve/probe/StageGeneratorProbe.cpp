#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>

#include "ofxImageEffect.h"
#include "ofxParam.h"

namespace {
constexpr char animation[] = "brightness";
OfxHost* host;
const OfxPropertySuiteV1* properties;
const OfxImageEffectSuiteV1* effects;
const OfxParameterSuiteV1* parameters;

bool is(const char* lhs, const char* rhs) { return std::strcmp(lhs, rhs) == 0; }

bool digit_pixel(char digit, int x, int y) {
    constexpr unsigned segments[] = {63, 6, 91, 79, 102, 109, 125, 7, 127, 111};
    unsigned mask = digit == '-' ? 64 : segments[digit - '0'];
    return ((mask & 1) && y == 6 && x > 0 && x < 4)
        || ((mask & 2) && x == 4 && y > 3 && y < 6)
        || ((mask & 4) && x == 4 && y > 0 && y < 3)
        || ((mask & 8) && y == 0 && x > 0 && x < 4)
        || ((mask & 16) && x == 0 && y > 0 && y < 3)
        || ((mask & 32) && x == 0 && y > 3 && y < 6)
        || ((mask & 64) && y == 3 && x > 0 && x < 4);
}

OfxStatus render(OfxImageEffectHandle effect, OfxPropertySetHandle in) {
    double time = 0;
    int window[4];
    if (properties->propGetDouble(in, kOfxPropTime, 0, &time) != kOfxStatOK
        || properties->propGetIntN(in, kOfxImageEffectPropRenderWindow, 4, window) != kOfxStatOK) {
        return kOfxStatFailed;
    }
    OfxParamSetHandle param_set;
    OfxParamHandle brightness;
    double value = 1;
    if (effects->getParamSet(effect, &param_set) != kOfxStatOK
        || parameters->paramGetHandle(param_set, animation, &brightness, nullptr) != kOfxStatOK
        || parameters->paramGetValueAtTime(brightness, time, &value) != kOfxStatOK) {
        return kOfxStatFailed;
    }
    OfxImageClipHandle clip;
    OfxPropertySetHandle image;
    if (effects->clipGetHandle(effect, kOfxImageEffectOutputClipName, &clip, nullptr) != kOfxStatOK
        || effects->clipGetImage(clip, time, nullptr, &image) != kOfxStatOK) {
        return effects->abort(effect) ? kOfxStatOK : kOfxStatFailed;
    }
    int bounds[4], stride;
    void* buffer = nullptr;
    char* depth = nullptr;
    auto status = kOfxStatFailed;
    if (properties->propGetIntN(image, kOfxImagePropBounds, 4, bounds) == kOfxStatOK
        && properties->propGetInt(image, kOfxImagePropRowBytes, 0, &stride) == kOfxStatOK
        && properties->propGetPointer(image, kOfxImagePropData, 0, &buffer) == kOfxStatOK
        && properties->propGetString(image, kOfxImageEffectPropPixelDepth, 0, &depth) == kOfxStatOK
        && depth && buffer && is(depth, kOfxBitDepthFloat)) {
        char number[32];
        std::snprintf(number, sizeof(number), "%lld", std::llround(time));
        const int length = static_cast<int>(std::strlen(number));
        const int scale = std::max(1, (bounds[2] - bounds[0]) / 100);
        const int left = (bounds[0] + bounds[2] - (length * 6 - 1) * scale) / 2;
        const int bottom = (bounds[1] + bounds[3] - 7 * scale) / 2;
        for (int y = std::max(window[1], bounds[1]); y < std::min(window[3], bounds[3]); ++y) {
            if (effects->abort(effect)) break;
            auto* row = reinterpret_cast<float*>(static_cast<char*>(buffer)
                + static_cast<std::ptrdiff_t>(y - bounds[1]) * stride);
            for (int x = std::max(window[0], bounds[0]); x < std::min(window[2], bounds[2]); ++x) {
                const int dx = (x - left) / scale;
                const int dy = (y - bottom) / scale;
                const bool lit = x >= left && y >= bottom && dx / 6 < length
                    && dx % 6 < 5 && dy < 7 && digit_pixel(number[dx / 6], dx % 6, dy);
                auto* pixel = row + static_cast<std::ptrdiff_t>(x - bounds[0]) * 4;
                pixel[0] = lit ? static_cast<float>(value) : 0.06f;
                pixel[1] = lit ? static_cast<float>(value) : 0.10f;
                pixel[2] = lit ? static_cast<float>(value) : 0.16f;
                pixel[3] = 1.0f;
            }
        }
        status = kOfxStatOK;
    }
    effects->clipReleaseImage(image);
    return status;
}

OfxStatus dispatch(const char* action, const void* handle, OfxPropertySetHandle in,
                   OfxPropertySetHandle out) {
    if (is(action, kOfxActionLoad)) {
        properties = static_cast<const OfxPropertySuiteV1*>(host->fetchSuite(host->host, kOfxPropertySuite, 1));
        effects = static_cast<const OfxImageEffectSuiteV1*>(host->fetchSuite(host->host, kOfxImageEffectSuite, 1));
        parameters = static_cast<const OfxParameterSuiteV1*>(host->fetchSuite(host->host, kOfxParameterSuite, 1));
        return properties && effects && parameters ? kOfxStatOK : kOfxStatErrMissingHostFeature;
    }
    auto effect = static_cast<OfxImageEffectHandle>(const_cast<void*>(handle));
    if (is(action, kOfxActionDescribe)) {
        OfxPropertySetHandle props;
        effects->getPropertySet(effect, &props);
        properties->propSetString(props, kOfxPropLabel, 0, "Stage Generator Probe");
        properties->propSetString(props, kOfxImageEffectPluginPropGrouping, 0, "Stage");
        properties->propSetString(props, kOfxImageEffectPropSupportedContexts, 0, kOfxImageEffectContextGenerator);
        properties->propSetString(props, kOfxImageEffectPropSupportedPixelDepths, 0, kOfxBitDepthFloat);
        properties->propSetInt(props, kOfxImageEffectPropSupportsTiles, 0, 0);
        return kOfxStatOK;
    }
    if (is(action, kOfxImageEffectActionDescribeInContext)) {
        OfxPropertySetHandle clip;
        OfxParamSetHandle param_set;
        OfxPropertySetHandle brightness;
        effects->clipDefine(effect, kOfxImageEffectOutputClipName, &clip);
        properties->propSetString(clip, kOfxImageEffectPropSupportedComponents, 0, kOfxImageComponentRGBA);
        properties->propSetInt(clip, kOfxImageEffectPropSupportsTiles, 0, 0);
        effects->getParamSet(effect, &param_set);
        parameters->paramDefine(param_set, kOfxParamTypeDouble, animation, &brightness);
        properties->propSetString(brightness, kOfxPropLabel, 0, "Frame Number Brightness");
        properties->propSetDouble(brightness, kOfxParamPropDefault, 0, 1.0);
        properties->propSetDouble(brightness, kOfxParamPropMin, 0, 0.0);
        properties->propSetDouble(brightness, kOfxParamPropMax, 0, 1.0);
        properties->propSetInt(brightness, kOfxParamPropAnimates, 0, 1);
        return kOfxStatOK;
    }
    if (is(action, kOfxImageEffectActionGetClipPreferences)) {
        properties->propSetInt(out, kOfxImageEffectFrameVarying, 0, 1);
        return kOfxStatOK;
    }
    if (is(action, kOfxImageEffectActionGetTimeDomain)) {
        const double range[] = {0, 239};
        return properties->propSetDoubleN(out, kOfxImageEffectPropFrameRange, 2, range);
    }
    if (is(action, kOfxActionCreateInstance) || is(action, kOfxActionDestroyInstance)
        || is(action, kOfxActionUnload)) return kOfxStatOK;
    if (is(action, kOfxImageEffectActionRender)) return render(effect, in);
    return kOfxStatReplyDefault;
}

void set_host(OfxHost* supplied_host) { host = supplied_host; }
OfxPlugin plugin = {kOfxImageEffectPluginApi, 1, "com.stage.resolve.generator-probe", 1, 0, set_host, dispatch};
}

OfxExport int OfxGetNumberOfPlugins() { return 1; }
OfxExport OfxPlugin* OfxGetPlugin(int index) {
    return index == 0 ? &plugin : nullptr;
}
