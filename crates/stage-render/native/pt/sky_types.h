// The part of WGSL that the generated sky needs, see src/wgsl_to_cpp.rs. pt_core.h includes it.
#pragma once
#define SKY_FN PT_FN

namespace sky {

struct v2;
struct v3 {
    float x, y, z;
    SKY_FN v3() {}
    SKY_FN explicit v3(float s) : x(s), y(s), z(s) {}
    SKY_FN v3(float a, float b, float c) : x(a), y(b), z(c) {}
    SKY_FN v3(v2 a, float c);
    SKY_FN explicit v3(float3 a) : x(a.x), y(a.y), z(a.z) {}
    SKY_FN v3 yzx() const { return v3(y, z, x); }
    SKY_FN v2 xy() const;
    SKY_FN v2 xz() const;
    SKY_FN v2 yz() const;
};
struct v2 {
    float x, y;
    SKY_FN v2() {}
    SKY_FN explicit v2(float s) : x(s), y(s) {}
    SKY_FN v2(float a, float b) : x(a), y(b) {}
};
struct i2 {
    int x, y;
    SKY_FN explicit i2(v2 a) : x(int(a.x)), y(int(a.y)) {}
};
struct v4 {
    float x, y, z, w;
    SKY_FN v4(float a, float b, float c, float d) : x(a), y(b), z(c), w(d) {}
    SKY_FN v4(v3 a, float d) : x(a.x), y(a.y), z(a.z), w(d) {}
    SKY_FN v3 xyz() const { return v3(x, y, z); }
    SKY_FN v3 rgb() const { return v3(x, y, z); }
    SKY_FN v2 xy() const { return v2(x, y); }
    SKY_FN v2 zw() const { return v2(z, w); }
};
SKY_FN v3::v3(v2 a, float c) : x(a.x), y(a.y), z(c) {}
SKY_FN v2 v3::xy() const { return v2(x, y); }
SKY_FN v2 v3::xz() const { return v2(x, z); }
SKY_FN v2 v3::yz() const { return v2(y, z); }

struct i3 {
    int x, y, z;
    SKY_FN i3(int a, int b, int c) : x(a), y(b), z(c) {}
    SKY_FN i3(i2 a, int c) : x(a.x), y(a.y), z(c) {}
    SKY_FN explicit i3(v3 a) : x(int(a.x)), y(int(a.y)), z(int(a.z)) {}
};
struct u3 {
    uint32_t x, y, z;
    SKY_FN explicit u3(uint32_t s) : x(s), y(s), z(s) {}
    SKY_FN u3(uint32_t a, uint32_t b, uint32_t c) : x(a), y(b), z(c) {}
};

#define SKY_OPERATOR(op)                                                                        \
    SKY_FN v2 operator op(v2 a, v2 b) { return v2(a.x op b.x, a.y op b.y); }                    \
    SKY_FN v2 operator op(v2 a, float b) { return v2(a.x op b, a.y op b); }                     \
    SKY_FN v2 operator op(float a, v2 b) { return v2(a op b.x, a op b.y); }                     \
    SKY_FN v3 operator op(v3 a, v3 b) { return v3(a.x op b.x, a.y op b.y, a.z op b.z); }        \
    SKY_FN v3 operator op(v3 a, float b) { return v3(a.x op b, a.y op b, a.z op b); }           \
    SKY_FN v3 operator op(float a, v3 b) { return v3(a op b.x, a op b.y, a op b.z); }
SKY_OPERATOR(+)
SKY_OPERATOR(-)
SKY_OPERATOR(*)
SKY_OPERATOR(/)
#undef SKY_OPERATOR
SKY_FN v3 operator-(v3 a) { return v3(-a.x, -a.y, -a.z); }
SKY_FN void operator+=(PT_OUT(v3) a, v3 b) { a = a + b; }
SKY_FN i3 operator+(i3 a, i3 b) { return i3(a.x + b.x, a.y + b.y, a.z + b.z); }
SKY_FN u3 operator*(u3 a, uint32_t b) { return u3(a.x * b, a.y * b, a.z * b); }
SKY_FN u3 operator+(u3 a, uint32_t b) { return u3(a.x + b, a.y + b, a.z + b); }
SKY_FN u3 operator>>(u3 a, u3 b) { return u3(a.x >> b.x, a.y >> b.y, a.z >> b.z); }
SKY_FN u3 operator^(u3 a, u3 b) { return u3(a.x ^ b.x, a.y ^ b.y, a.z ^ b.z); }
SKY_FN u3 as_u3(i3 a) { return u3(uint32_t(a.x), uint32_t(a.y), uint32_t(a.z)); }

SKY_FN float min(float a, float b) { return fminf(a, b); }
SKY_FN float max(float a, float b) { return fmaxf(a, b); }
SKY_FN v3 max(v3 a, v3 b) { return v3(fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z)); }
SKY_FN float abs(float a) { return fabsf(a); }
SKY_FN v2 abs(v2 a) { return v2(fabsf(a.x), fabsf(a.y)); }
SKY_FN v3 abs(v3 a) { return v3(fabsf(a.x), fabsf(a.y), fabsf(a.z)); }
SKY_FN float floor(float a) { return floorf(a); }
SKY_FN v2 floor(v2 a) { return v2(floorf(a.x), floorf(a.y)); }
SKY_FN v3 floor(v3 a) { return v3(floorf(a.x), floorf(a.y), floorf(a.z)); }
SKY_FN float fract(float a) { return a - floorf(a); }
SKY_FN v2 fract(v2 a) { return a - floor(a); }
SKY_FN v3 fract(v3 a) { return a - floor(a); }
SKY_FN float sqrt(float a) { return sqrtf(a); }
SKY_FN float exp(float a) { return expf(a); }
SKY_FN float pow(float a, float b) { return b == 2.0f ? a * a : powf(a, b); }
SKY_FN float sin(float a) { return sinf(a); }
SKY_FN float cos(float a) { return cosf(a); }
SKY_FN float acos(float a) { return acosf(a); }
SKY_FN float atan2(float a, float b) { return atan2f(a, b); }
SKY_FN float degrees(float a) { return a * 57.29577951f; }
SKY_FN float sign(float a) { return a > 0.0f ? 1.0f : (a < 0.0f ? -1.0f : 0.0f); }
SKY_FN float step(float edge, float a) { return a >= edge ? 1.0f : 0.0f; }
SKY_FN float clamp(float a, float low, float high) { return fminf(fmaxf(a, low), high); }
SKY_FN float smoothstep(float a, float b, float x) {
    const float t = clamp((x - a) / (b - a), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}
SKY_FN float mix(float a, float b, float t) { return a + (b - a) * t; }
SKY_FN v3 mix(v3 a, v3 b, float t) { return a + (b - a) * t; }
template <class T> SKY_FN T select(T no, T yes, bool pick) { return pick ? yes : no; }
SKY_FN float dot(v2 a, v2 b) { return a.x * b.x + a.y * b.y; }
SKY_FN float dot(v3 a, v3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
SKY_FN float length(v2 a) { return sqrtf(dot(a, a)); }
SKY_FN float length(v3 a) { return sqrtf(dot(a, a)); }
SKY_FN v3 normalize(v3 a) { return a * rsqrtf(fmaxf(dot(a, a), 1e-18f)); }
SKY_FN v3 cross(v3 a, v3 b) {
    return v3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}

SKY_FN v4 frame_sky(PT_PARAMS launch, int row) {
    const v4 r(launch.sky[row * 4], launch.sky[row * 4 + 1], launch.sky[row * 4 + 2], launch.sky[row * 4 + 3]);
    if (row == 1) {
        // The light mixer dims the sun apart from the sky.
        const float gain = launch.light_mix[0] / fmaxf(launch.light_mix[1], 1e-3f);
        return v4(r.x * gain, r.y * gain, r.z * gain, r.w);
    }
    return r;
}
SKY_FN v4 frame_camera_pos_time(PT_PARAMS launch) {
    return v4(launch.camera_pos[0], launch.camera_pos[1], launch.camera_pos[2], launch.time_secs);
}
SKY_FN v4 frame_sky_zenith_rain(PT_PARAMS launch) {
    return v4(launch.sky_zenith[0], launch.sky_zenith[1], launch.sky_zenith[2],
              clamp(launch.weather_rain, 0.0f, 1.0f));
}
SKY_FN v4 frame_sky_horizon_fog(PT_PARAMS launch) {
    return v4(launch.sky_horizon[0], launch.sky_horizon[1], launch.sky_horizon[2], launch.fog_density);
}
SKY_FN v4 frame_cloud_water(PT_PARAMS launch) {
    return v4(launch.cloud_coverage, launch.cloud_density, 0.0f, 0.0f);
}
SKY_FN v4 frame_lens_style(PT_PARAMS launch) { return v4(0.0f, 0.0f, float(launch.vanilla), 0.0f); }

}  // namespace sky
