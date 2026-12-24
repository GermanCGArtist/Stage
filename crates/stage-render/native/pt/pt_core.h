// Stage's path tracing core, shared by every backend.
//
// Everything that decides how a pixel looks lives here: sampling, materials,
// sky, water, fog and the bounce loop. A backend only supplies what its API
// spells differently, then includes this file:
//
//   PT_FN, PT_CONST            function and program-scope constant qualifiers
//   PT_OUT(T), PT_LOCAL_REF(T) mutable / read-only references to local values
//   PT_GLOBAL, PT_CONSTANT     address spaces of buffers and launch parameters
//   PT_PARAMS                  type of the launch parameter reference
//   PT_SCENE_PARAMS / _ARGS    scene resources as declared / passed on, incl. `p`
//   PT_ATLAS_RGBA, PT_SKINS_RGBA, PT_EMISSIVES, PT_EMISSIVE_CDF, PT_ACCUM_VAR
//   PT_FETCH_NORMAL(px), PT_FETCH_SPECULAR(px)   material maps by atlas pixel
//   PT_FLOAT_AS_INT, PT_INT_AS_FLOAT             bit casts
//   f2/f3/f4, clampf, clamp3, lerp3, dot3, cross3, reflect3 and C math names
//
// It also defines trace_radiance_ray() and trace_shadow_transmittance(), which
// are declared below, on top of its own ray tracing API.
#pragma once

PT_CONST float PT_PI = 3.14159265359f;
PT_CONST float PT_INV_PI = 0.31830988618f;
PT_CONST float PT_EMISSIVE_SCALE = 8.0f;
PT_CONST uint32_t MAX_GLASS_PASSES = 8u;
PT_CONST uint32_t NEE_SAMPLES = 4u;
// The diagonal across the Java world border is about 85 million blocks.
// Traversal is bounded by the resident scene, including region LOD meshes.
PT_CONST float WORLD_RAY_MAX = 1.0e8f;

PT_FN float3 pt_load3(PT_CONSTANT float v[3]) {
    return f3(v[0], v[1], v[2]);
}
PT_FN float3 normalize3(float3 v) {
    float inv = rsqrtf(fmaxf(dot3(v, v), 1e-18f));
    return v * inv;
}
PT_FN bool refract3(float3 i, float3 n, float eta, PT_OUT(float3) out_dir) {
    float cosi = clampf(-dot3(i, n), -1.0f, 1.0f);
    float k = 1.0f - eta * eta * (1.0f - cosi * cosi);
    if (k < 0.0f) return false;
    out_dir = i * eta + n * (eta * cosi - sqrtf(k));
    return true;
}
PT_FN float smoothstepf(float e0, float e1, float x) {
    float t = clampf((x - e0) / (e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}
PT_FN float srgb_to_linear_c(float c) {
    return (c <= 0.04045f) ? (c / 12.92f) : powf((c + 0.055f) / 1.055f, 2.4f);
}


// Wachter & Binder (Ray Tracing Gems Ch. 6) integer-ULP ray origin offset.
// Avoids both cave/cliff acne at large Minecraft coordinates and light leaks at small coords.
PT_FN float3 offset_ray(float3 p, float3 n) {
    constexpr float origin = 1.0f / 32.0f;
    constexpr float float_scale = 1.0f / 65536.0f;
    constexpr float int_scale = 256.0f;
    int ox = int(int_scale * n.x);
    int oy = int(int_scale * n.y);
    int oz = int(int_scale * n.z);
    float3 p_i = f3(
        PT_INT_AS_FLOAT(PT_FLOAT_AS_INT(p.x) + ((p.x < 0.0f) ? -ox : ox)),
        PT_INT_AS_FLOAT(PT_FLOAT_AS_INT(p.y) + ((p.y < 0.0f) ? -oy : oy)),
        PT_INT_AS_FLOAT(PT_FLOAT_AS_INT(p.z) + ((p.z < 0.0f) ? -oz : oz)));
    return f3(
        (fabsf(p.x) < origin) ? (p.x + float_scale * n.x) : p_i.x,
        (fabsf(p.y) < origin) ? (p.y + float_scale * n.y) : p_i.y,
        (fabsf(p.z) < origin) ? (p.z + float_scale * n.z) : p_i.z);
}

// Multi-octave animated procedural water ripples driven by wave & wind uniforms.
// Uses irrational-angle domain-warped wave directions so water never produces grid/checkerboard moire.
PT_FN float3 perturb_water_normal(float3 pos, float3 base_n, float time_secs, PT_PARAMS p) {
    float wave_h = clampf(p.wave_height, 0.0f, 3.0f);
    float chop = clampf(p.wave_choppiness, 0.0f, 2.5f);
    float speed = fmaxf(p.wave_speed, 0.0f);
    float wind_s = clampf(p.wind_strength, 0.0f, 3.0f);
    float wind_rad = p.wind_direction_deg * (PT_PI / 180.0f);
    float wx = cosf(wind_rad);
    float wz = sinf(wind_rad);
    float gust = 1.0f + p.wind_gustiness * 0.25f * sinf(time_secs * 0.7f + (pos.x * wx + pos.z * wz) * 0.06f);
    float amp = fmaxf(wave_h, 0.05f) * (1.0f + wind_s * 0.35f) * gust;
    float freq = 0.75f + chop * 0.55f;
    float t = time_secs * fmaxf(speed, 0.05f);

    if (fabsf(base_n.y) > 0.5f) {
        // Gentle domain warp breaks any periodic interference across long water expanses.
        float warp_x = 0.37f * sinf(pos.z * 0.23f + t * 0.41f) + 0.19f * cosf(pos.x * 0.17f - t * 0.33f);
        float warp_z = 0.31f * cosf(pos.x * 0.29f - t * 0.37f) + 0.23f * sinf(pos.z * 0.19f + t * 0.29f);
        float x = pos.x + warp_x;
        float z = pos.z + warp_z;

        // 4 irrational-angle wave directions rotated gently by the wind direction.
        const float dir_x[4] = { 0.83f, -0.47f,  0.29f, -0.91f };
        const float dir_z[4] = { 0.55f,  0.88f, -0.95f, -0.41f };
        const float oct_f[4] = { 0.93f,  1.61f,  2.73f,  4.19f };
        const float oct_s[4] = { 1.47f, -1.21f,  2.13f, -2.79f };
        const float oct_a[4] = {
            0.036f * amp,
            0.023f * amp,
            0.011f * amp * (0.5f + 0.5f * chop),
            0.0055f * amp * (0.5f + 0.5f * chop)
        };

        float sx = 0.0f;
        float sz = 0.0f;
        for (int i = 0; i < 4; ++i) {
            // Rotate base direction by wind angle to keep waves wind-driven without axis alignment.
            float dx = dir_x[i] * wx - dir_z[i] * wz;
            float dz = dir_x[i] * wz + dir_z[i] * wx;
            float k = oct_f[i] * freq;
            float phase = (x * dx + z * dz) * k + t * oct_s[i];
            float d = cosf(phase) * oct_a[i] * k;
            sx += d * dx;
            sz += d * dz;
        }
        float sign_y = (base_n.y >= 0.0f) ? 1.0f : -1.0f;
        return normalize3(f3(-sx * sign_y, base_n.y, -sz * sign_y));
    } else {
        // Vertical flowing water side face
        float p0 = pos.y * 3.17f + (pos.x * 0.83f + pos.z * 0.55f) * 1.41f + t * 2.37f;
        float p1 = pos.y * 6.43f - (pos.x * 0.47f - pos.z * 0.88f) * 2.29f + t * 3.53f;
        float ripple = (cosf(p0) * 0.04f + cosf(p1) * 0.02f) * amp;
        float3 side_t = normalize3(cross3(f3(0.0f, 1.0f, 0.0f), base_n));
        return normalize3(base_n + f3(0.0f, ripple, 0.0f) + side_t * (ripple * 0.5f));
    }
}


// ---------------------------------------------------------------------------
// Procedural noise helpers (clouds, rain puddles, ripples, water caustics)
// ---------------------------------------------------------------------------
PT_FN float hash21_f(float x, float y) {
    float p = sinf(x * 127.1f + y * 311.7f) * 43758.5453123f;
    return p - floorf(p);
}

PT_FN float value_noise2(float x, float y) {
    float ix = floorf(x);
    float iy = floorf(y);
    float fx = x - ix;
    float fy = y - iy;
    float ux = fx * fx * (3.0f - 2.0f * fx);
    float uy = fy * fy * (3.0f - 2.0f * fy);
    float a = hash21_f(ix, iy);
    float b = hash21_f(ix + 1.0f, iy);
    float c = hash21_f(ix, iy + 1.0f);
    float d = hash21_f(ix + 1.0f, iy + 1.0f);
    return (a * (1.0f - ux) + b * ux) * (1.0f - uy) + (c * (1.0f - ux) + d * ux) * uy;
}

PT_FN float fbm_cloud(float x, float y) {
    float v = 0.0f;
    float a = 0.5f;
    for (int i = 0; i < 4; ++i) {
        v += a * value_noise2(x, y);
        float nx = x * 2.03f - y * 0.37f + 13.7f;
        float ny = x * 0.37f + y * 2.03f + 7.1f;
        x = nx;
        y = ny;
        a *= 0.5f;
    }
    return v;
}

PT_FN float puddle_mask(float3 pos, float coverage) {
    if (coverage <= 0.001f) return 0.0f;
    float n = value_noise2(pos.x * 0.14f, pos.z * 0.14f) * 0.65f
            + value_noise2(pos.x * 0.41f + 17.0f, pos.z * 0.41f - 9.0f) * 0.35f;
    float thresh = 1.0f - clampf(coverage, 0.0f, 1.0f) * 0.85f;
    return smoothstepf(thresh - 0.12f, thresh + 0.12f, n);
}

PT_FN float3 rain_ripple_normal(float3 pos, float3 base_n, float time_secs, float intensity) {
    if (intensity <= 0.001f) return base_n;
    float gx = floorf(pos.x * 2.2f);
    float gz = floorf(pos.z * 2.2f);
    float fx = (pos.x * 2.2f - gx) - 0.5f;
    float fz = (pos.z * 2.2f - gz) - 0.5f;
    float seed = hash21_f(gx, gz);
    float phase = time_secs * 2.6f + seed * 12.566f;
    float life = phase - floorf(phase);
    float dist = sqrtf(fx * fx + fz * fz);
    float radius = life * 0.48f;
    float ring = expf(-fabsf(dist - radius) * 28.0f) * (1.0f - life) * sinf((dist - radius) * 55.0f);
    float inv_d = (dist > 1e-4f) ? (1.0f / dist) : 0.0f;
    float s = ring * 0.22f * clampf(intensity, 0.0f, 1.5f);
    return normalize3(f3(base_n.x + fx * inv_d * s, base_n.y, base_n.z + fz * inv_d * s));
}

PT_FN float vor_layer(float x, float y) {
    float ix = floorf(x), iy = floorf(y);
    float fx = x - ix, fy = y - iy;
    float min_d = 1.0f;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            float rx = hash21_f(ix + float(dx), iy + float(dy));
            float ry = hash21_f(ix + float(dx) + 37.2f, iy + float(dy) + 19.8f);
            float px = float(dx) + rx - fx;
            float py = float(dy) + ry - fy;
            min_d = fminf(min_d, px * px + py * py);
        }
    }
    return clampf(min_d, 0.0f, 1.0f);
}

// Dual-layer animated Voronoi/wave caustics for submerged surfaces.
PT_FN float eval_water_caustics(float3 pos, float time_secs, PT_PARAMS p) {
    float speed = fmaxf(p.wave_speed, 0.1f);
    float t = time_secs * 0.9f * speed;
    float c1 = vor_layer(pos.x * 0.55f + t * 0.22f, pos.z * 0.55f - t * 0.18f);
    float c2 = vor_layer(pos.x * 0.78f - t * 0.16f + 11.3f, pos.z * 0.78f + t * 0.24f - 5.1f);
    float net = powf(fmaxf(c1, c2), 2.4f);
    return clampf(net * 2.4f, 0.0f, 2.5f);
}

// Integrates an exponential height-fog layer clamped below `ref_y` along `[t_start, t_end]`.
PT_FN float integrate_height_fog_layer(
    float y0, float dy, float t_start, float t_end, float base_sigma, float ref_y, float falloff)
{
    if (t_end <= t_start || base_sigma <= 1e-8f) return 0.0f;
    float ya = y0 + dy * t_start;
    float yb = y0 + dy * t_end;
    float tau = 0.0f;
    float ta = t_start;
    float tb = t_end;

    if (ya < ref_y && yb < ref_y) {
        return base_sigma * (tb - ta);
    }
    if (ya < ref_y && yb > ref_y) {
        float t_cross = t_start + (ref_y - ya) / dy;
        tau += base_sigma * (t_cross - t_start);
        ta = t_cross;
        ya = ref_y;
    } else if (ya > ref_y && yb < ref_y) {
        float t_cross = t_start + (ref_y - ya) / dy;
        tau += base_sigma * (t_end - t_cross);
        tb = t_cross;
        yb = ref_y;
    }

    float len = tb - ta;
    if (len <= 0.0f) return tau;
    float s_a = base_sigma * expf(-falloff * fmaxf(ya - ref_y, 0.0f));
    float s_b = base_sigma * expf(-falloff * fmaxf(yb - ref_y, 0.0f));
    float k_dy = falloff * dy;
    if (fabsf(k_dy * len) < 1e-3f) {
        tau += 0.5f * (s_a + s_b) * len;
    } else {
        tau += (s_a - s_b) / k_dy;
    }
    return fmaxf(tau, 0.0f);
}

// Henyey-Greenstein phase function for volumetric single scattering.
PT_FN float phase_hg(float cos_theta, float g) {
    float g2 = g * g;
    float denom = fmaxf(1.0f + g2 - 2.0f * g * cos_theta, 1e-4f);
    return (1.0f - g2) / (4.0f * PT_PI * denom * sqrtf(denom));
}

// Power CDF binary search for emissive triangle importance sampling.
PT_FN uint32_t sample_emissive_cdf(float u, const PT_GLOBAL float* cdf, uint32_t count, float total_power) {
    float target = clampf(u, 0.0f, 0.999999f) * total_power;
    uint32_t lo = 0u;
    uint32_t hi = (count > 0u) ? (count - 1u) : 0u;
    while (lo < hi) {
        uint32_t mid = (lo + hi) >> 1;
        if (cdf[mid] < target) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return lo;
}

// Applies light_mix[12] sliders matching SceneLight::ALL:
// 0=Torch, 1=SoulTorch, 2=Lantern, 3=SoulLantern, 4=SeaLantern, 5=Glowstone,
// 6=RedstoneLamp, 7=Froglight, 8=Shroomlight, 9=EndRod, 10=Fire/Lava, 11=Other.
PT_FN float3 apply_emissive_light_mix(float3 em, uint32_t light_source, PT_PARAMS p) {
    float max_c = fmaxf(em.x, fmaxf(em.y, em.z));
    if (max_c < 1e-5f) return em;
    float mix_val = 1.0f;
    if (light_source >= 1u && light_source <= 12u) {
        mix_val = p.light_mix[light_source - 1u];
    } else if (em.z > em.x * 1.15f && em.z > em.y * 0.95f) {
        // Cool cyan/blue (sea lanterns, soul lanterns, soul torches)
        mix_val = p.light_mix[4];
    } else if (em.y > em.x * 1.15f && em.y > em.z * 1.15f) {
        // Greenish (froglight / glow lichen)
        mix_val = p.light_mix[7];
    } else if (fabsf(em.x - em.z) < max_c * 0.2f && fabsf(em.x - em.y) < max_c * 0.2f) {
        // Neutral white (end rods, pearlescent froglights, sea lanterns)
        mix_val = p.light_mix[4];
    } else {
        // Warm (torches, lanterns, glowstone, lava, redstone lamps)
        mix_val = p.light_mix[0];
    }
    return em * fmaxf(mix_val, 0.0f);
}

PT_FN float3 block_light_tint(uint32_t light_source) {
    // Cool lights: SoulTorch (2), SoulLantern (4), SeaLantern (5)
    if (light_source == 2u || light_source == 4u) {
        return f3(0.45f, 0.95f, 1.15f);
    }
    if (light_source == 5u) {
        return f3(0.78f, 0.98f, 1.05f);
    }
    // Neutral white: EndRod (10), Froglight (8)
    if (light_source == 10u || light_source == 8u) {
        return f3(1.05f, 0.98f, 0.92f);
    }
    // Warm amber: Torch (1), Lantern (3), Glowstone (6), RedstoneLamp (7), Shroomlight (9), Fire/Lava (11)
    return f3(1.18f, 0.80f, 0.45f);
}

// ---------------------------------------------------------------------------
// PCG RNG
// ---------------------------------------------------------------------------
PT_FN uint32_t pcg_hash(PT_OUT(uint32_t) state) {
    state = state * 747796405u + 2891336453u;
    uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}
PT_FN float randf(PT_OUT(uint32_t) state) {
    return float(pcg_hash(state) >> 8) * (1.0f / 16777216.0f);
}

// ---------------------------------------------------------------------------
// Orthonormal basis & cosine hemisphere sampling
// ---------------------------------------------------------------------------
PT_FN void build_onb(float3 n, PT_OUT(float3) t, PT_OUT(float3) b) {
    float3 up = (fabsf(n.y) > 0.85f) ? f3(1.0f, 0.0f, 0.0f) : f3(0.0f, 1.0f, 0.0f);
    t = normalize3(cross3(up, n));
    b = cross3(n, t);
}
PT_FN float3 sample_cosine_hemisphere(float3 n, float u1, float u2) {
    float r = sqrtf(u1);
    float phi = 2.0f * PT_PI * u2;
    float x = r * cosf(phi);
    float y = r * sinf(phi);
    float z = sqrtf(fmaxf(0.0f, 1.0f - u1));
    float3 t, b;
    build_onb(n, t, b);
    return normalize3(t * x + b * y + n * z);
}

// Soft sun disk cone sampling (~0.8 deg angular radius) for natural penumbras and reflections.
PT_CONST float PT_SUN_HALF_ANGLE_RAD = 0.014f;
PT_FN float3 sample_sun_cone(float3 sun_dir, PT_OUT(uint32_t) rng) {
    float3 st, sb;
    build_onb(sun_dir, st, sb);
    float sr = PT_SUN_HALF_ANGLE_RAD * sqrtf(randf(rng));
    float sp = 2.0f * PT_PI * randf(rng);
    return normalize3(sun_dir + st * (sr * cosf(sp)) + sb * (sr * sinf(sp)));
}

// ---------------------------------------------------------------------------
// Atlas sampling (crisp Minecraft pixel art with local UV tiling inside tile)
// ---------------------------------------------------------------------------
PT_FN float2 atlas_pixel_coords(float u, float v, float tile_id_f, PT_PARAMS p) {
    int tile_id = max(0, int(floorf(tile_id_f + 0.5f)));
    int cols = (int)max(1u, p.atlas_cols);
    int tx = tile_id % cols;
    int ty = tile_id / cols;
    float fu = u - floorf(u);
    float fv = v - floorf(v);
    if (fu < 0.0f) fu += 1.0f;
    if (fv < 0.0f) fv += 1.0f;
    float pad = 0.5f * (p.tile_stride - p.tile_size);
    float px = float(tx) * p.tile_stride + pad + clampf(fu, 0.0f, 0.9999f) * p.tile_size;
    float py = float(ty) * p.tile_stride + pad + clampf(fv, 0.0f, 0.9999f) * p.tile_size;
    return f2(px, py);
}

PT_FN float4 decode_srgb_texel(uchar4 c) {
    const float inv = 1.0f / 255.0f;
    return f4(
        srgb_to_linear_c(float(c.x) * inv),
        srgb_to_linear_c(float(c.y) * inv),
        srgb_to_linear_c(float(c.z) * inv),
        float(c.w) * inv);
}

PT_FN float4 sample_atlas(PT_SCENE_PARAMS, float u, float v, float tile_id_f) {
    if (!PT_ATLAS_RGBA || p.atlas_width == 0u || p.atlas_height == 0u) {
        return f4(1.0f, 1.0f, 1.0f, 1.0f);
    }
    float2 px = atlas_pixel_coords(u, v, tile_id_f, p);
    int ix = min(max(int(px.x), 0), int(p.atlas_width) - 1);
    int iy = min(max(int(px.y), 0), int(p.atlas_height) - 1);
    return decode_srgb_texel(PT_ATLAS_RGBA[iy * int(p.atlas_width) + ix]);
}

PT_FN float4 sample_entity_skin(PT_SCENE_PARAMS, float u, float v, uint32_t skin_layer) {
    if (!PT_SKINS_RGBA || skin_layer >= p.entity_skin_count) {
        return f4(1.0f, 1.0f, 1.0f, 1.0f);
    }
    int ix = min(max(int(floorf(clampf(u, 0.0f, 0.9999f) * 64.0f)), 0), 63);
    int iy = min(max(int(floorf(clampf(v, 0.0f, 0.9999f) * 64.0f)), 0), 63);
    uint64_t idx = uint64_t(skin_layer) * 4096u + uint64_t(iy) * 64u + uint64_t(ix);
    return decode_srgb_texel(PT_SKINS_RGBA[idx]);
}

// Constructs a right-handed tangent basis from triangle positions and UVs.
PT_FN void compute_tangent_frame(
    float3 p0, float3 p1, float3 p2,
    float u0, float v0, float u1, float v1, float u2, float v2,
    float3 n,
    PT_OUT(float3) out_t, PT_OUT(float3) out_b)
{
    float3 e1 = p1 - p0;
    float3 e2 = p2 - p0;
    float du1 = u1 - u0;
    float dv1 = v1 - v0;
    float du2 = u2 - u0;
    float dv2 = v2 - v0;
    float det = du1 * dv2 - du2 * dv1;
    if (fabsf(det) > 1e-8f) {
        float inv_det = 1.0f / det;
        float3 t = (e1 * dv2 - e2 * dv1) * inv_det;
        t = t - n * dot3(t, n);
        if (dot3(t, t) > 1e-8f) {
            out_t = normalize3(t);
            out_b = normalize3(cross3(n, out_t));
            return;
        }
    }
    build_onb(n, out_t, out_b);
}

// ---------------------------------------------------------------------------
// GGX Microfacet BRDF + Fresnel Schlick + Balance-Heuristic MIS
// ---------------------------------------------------------------------------
PT_FN float luminance3(float3 c) {
    return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;
}

PT_FN float3 fresnel_schlick(float cos_theta, float3 f0) {
    float t = powf(clampf(1.0f - cos_theta, 0.0f, 1.0f), 5.0f);
    return f0 + (f3(1.0f, 1.0f, 1.0f) - f0) * t;
}

PT_FN float D_GGX(float ndh, float alpha) {
    float a2 = alpha * alpha;
    float denom = ndh * ndh * (a2 - 1.0f) + 1.0f;
    return a2 / fmaxf(PT_PI * denom * denom, 1e-7f);
}

PT_FN float G1_Smith_GGX(float ndx, float alpha) {
    float a2 = alpha * alpha;
    float k = a2;
    return (2.0f * ndx) / fmaxf(ndx + sqrtf(k + (1.0f - k) * ndx * ndx), 1e-6f);
}

PT_FN float G_Smith_GGX(float ndv, float ndl, float alpha) {
    return G1_Smith_GGX(ndv, alpha) * G1_Smith_GGX(ndl, alpha);
}

PT_FN float3 eval_ggx_brdf(
    float3 n, float3 v, float3 l,
    float3 albedo, float metallic, float3 f0, float alpha)
{
    float ndl = clampf(dot3(n, l), 0.0f, 1.0f);
    float ndv = clampf(dot3(n, v), 1e-4f, 1.0f);
    if (ndl <= 0.0f) return f3(0.0f, 0.0f, 0.0f);
    float3 h = normalize3(v + l);
    float ndh = clampf(dot3(n, h), 0.0f, 1.0f);
    float vdh = clampf(dot3(v, h), 0.0f, 1.0f);
    float3 F = fresnel_schlick(vdh, f0);
    float D = D_GGX(ndh, alpha);
    float G = G_Smith_GGX(ndv, ndl, alpha);
    float3 spec = F * (D * G / fmaxf(4.0f * ndv * ndl, 1e-6f));
    float3 kd = (f3(1.0f, 1.0f, 1.0f) - F) * (1.0f - metallic);
    float3 diff = kd * albedo * PT_INV_PI;
    return diff + spec;
}

PT_FN float3 sample_ggx_half_vector(float3 n, float alpha, float u1, float u2) {
    float a2 = alpha * alpha;
    float cos_theta = sqrtf((1.0f - u1) / fmaxf(1.0f + (a2 - 1.0f) * u1, 1e-6f));
    float sin_theta = sqrtf(fmaxf(0.0f, 1.0f - cos_theta * cos_theta));
    float phi = 2.0f * PT_PI * u2;
    float3 t, b;
    build_onb(n, t, b);
    return normalize3(t * (sin_theta * cosf(phi)) + b * (sin_theta * sinf(phi)) + n * cos_theta);
}

PT_FN float pdf_ggx_dir(float3 n, float3 v, float3 l, float alpha) {
    float ndl = dot3(n, l);
    if (ndl <= 0.0f) return 0.0f;
    float3 h = normalize3(v + l);
    float ndh = clampf(dot3(n, h), 0.0f, 1.0f);
    float vdh = fmaxf(dot3(v, h), 1e-5f);
    return (D_GGX(ndh, alpha) * ndh) / (4.0f * vdh);
}

PT_FN float balance_heuristic(float pdf_a, float pdf_b) {
    float denom = pdf_a + pdf_b;
    return (denom > 1e-8f) ? (pdf_a / denom) : 0.0f;
}

// ---------------------------------------------------------------------------
// Normal unpacking matching TerrainVertex::normal_ao_light bits 0..3
// ---------------------------------------------------------------------------
PT_FN float3 decode_vertex_normal(uint32_t packed) {
    uint32_t id = packed & 7u;
    switch (id) {
        case 0: return f3(0.0f,  1.0f, 0.0f);
        case 1: return f3(0.0f, -1.0f, 0.0f);
        case 2: return f3( 1.0f, 0.0f, 0.0f);
        case 3: return f3(-1.0f, 0.0f, 0.0f);
        case 4: return f3(0.0f, 0.0f,  1.0f);
        case 5: return f3(0.0f, 0.0f, -1.0f);
        default: return f3(0.0f, 1.0f, 0.0f);
    }
}

// ---------------------------------------------------------------------------
// Physical Rayleigh/Mie Sky + Procedural/Vanilla Clouds + Sun Disk
// ---------------------------------------------------------------------------
PT_FN float sample_cloud_density(float2 cloud_uv, bool vanilla, PT_PARAMS p) {
    float cov = clampf(p.cloud_coverage + clampf(p.weather_rain, 0.0f, 1.0f) * 0.30f, 0.0f, 1.0f);
    if (cov <= 0.01f || p.cloud_density <= 0.001f) return 0.0f;
    if (vanilla) {
        // Blocky Minecraft-style flat cloud plane
        float bx = floorf(cloud_uv.x * 2.2f);
        float bz = floorf(cloud_uv.y * 2.2f);
        float n = hash21_f(bx, bz) * 0.7f + value_noise2(bx * 0.25f, bz * 0.25f) * 0.3f;
        float thresh = 1.0f - cov * 0.75f;
        return (n > thresh) ? clampf(p.cloud_density * 0.9f, 0.0f, 1.0f) : 0.0f;
    }
    float low = fbm_cloud(cloud_uv.x * 0.65f, cloud_uv.y * 0.65f);
    float high = fbm_cloud(cloud_uv.x * 1.45f + 23.1f, cloud_uv.y * 1.45f - 11.7f) * 0.35f;
    float base = low * 0.75f + high;
    float thresh = 1.0f - cov * 0.88f;
    float shape = smoothstepf(thresh - 0.14f, thresh + 0.18f, base);
    return clampf(shape * p.cloud_density, 0.0f, 1.0f);
}

PT_FN float eval_cloud_transmittance(float3 pos, float3 sun_dir, PT_PARAMS p) {
    if (sun_dir.y <= 0.02f || p.cloud_coverage <= 0.01f || p.cloud_density <= 0.001f) {
        return 1.0f;
    }
    float cloud_alt = (p.vanilla != 0u) ? 192.0f : 260.0f;
    float t_hit = (cloud_alt - pos.y) / fmaxf(sun_dir.y, 0.08f);
    if (t_hit <= 0.0f) return 1.0f;
    float wind_rad = p.wind_direction_deg * (PT_PI / 180.0f);
    float drift = p.time_secs * (0.012f + p.wind_strength * 0.018f);
    float2 uv = f2(
        (pos.x + sun_dir.x * t_hit) * 0.0022f + cosf(wind_rad) * drift,
        (pos.z + sun_dir.z * t_hit) * 0.0022f + sinf(wind_rad) * drift);
    float d = sample_cloud_density(uv, p.vanilla != 0u, p);
    return expf(-d * ((p.vanilla != 0u) ? 0.85f : 1.15f));
}

PT_FN float3 eval_sky(float3 dir, bool include_sun_disk, PT_PARAMS p) {
    float3 d = normalize3(dir);
    float3 sun = normalize3(f3(p.sun_dir[0], p.sun_dir[1], p.sun_dir[2]));
    float3 zenith = f3(p.sky_zenith[0], p.sky_zenith[1], p.sky_zenith[2]);
    float3 horizon = f3(p.sky_horizon[0], p.sky_horizon[1], p.sky_horizon[2]);
    float3 sun_col = f3(p.sun_color[0], p.sun_color[1], p.sun_color[2]);

    float elev = clampf(d.y, 0.0f, 1.0f);
    float3 sky = lerp3(horizon, zenith, powf(elev, 0.52f)) * fmaxf(p.light_mix[1], 0.0f);

    // Slightly darken ground hemisphere bounce so below-horizon rays stay physically grounded
    if (d.y < 0.0f) {
        sky = horizon * (0.28f + 0.12f * (1.0f + clampf(d.y, -1.0f, 0.0f))) * fmaxf(p.light_mix[1], 0.0f);
    }

    // Subtle Mie glow around the sun
    float cos_sun = clampf(dot3(d, sun), 0.0f, 1.0f);
    float rain = clampf(p.weather_rain, 0.0f, 1.0f);
    float day_vis = smoothstepf(-0.12f, 0.12f, sun.y);
    float mie = powf(cos_sun, 16.0f) * 0.45f * day_vis * (1.0f - 0.7f * rain);
    sky = sky + sun_col * (mie * p.sun_intensity * 0.25f * fmaxf(p.light_mix[0], 0.0f));

    if (include_sun_disk && sun.y > -0.08f) {
        float disk = smoothstepf(0.99935f, 0.99975f, cos_sun);
        sky = sky + sun_col * (disk * p.sun_intensity * 9.0f * (1.0f - 0.85f * rain) * fmaxf(p.light_mix[0], 0.0f));
    }

    // Multi-layer procedural / blocky Vanilla clouds
    if (d.y > 0.03f && p.cloud_coverage > 0.01f && p.cloud_density > 0.001f) {
        float wind_rad = p.wind_direction_deg * (PT_PI / 180.0f);
        float drift = p.time_secs * (0.012f + p.wind_strength * 0.018f);
        float dist = 1.0f / fmaxf(d.y, 0.06f);
        float2 uv = f2(
            d.x * dist * 0.42f + cosf(wind_rad) * drift,
            d.z * dist * 0.42f + sinf(wind_rad) * drift);
        float c_dens = sample_cloud_density(uv, p.vanilla != 0u, p);
        if (c_dens > 0.001f) {
            float horizon_fade = smoothstepf(0.03f, 0.22f, d.y);
            float alpha = clampf(c_dens * horizon_fade * 0.88f, 0.0f, 0.94f);
            float sun_lit = 0.35f + 0.65f * day_vis;
            float silver = powf(cos_sun, 8.0f) * 0.45f * day_vis * (1.0f - rain);
            float3 cloud_col = lerp3(
                horizon * (0.65f - 0.25f * rain),
                lerp3(f3(0.92f, 0.94f, 0.98f), sun_col, 0.28f),
                sun_lit) + sun_col * silver;
            if (p.vanilla != 0u) {
                cloud_col = lerp3(f3(0.28f, 0.30f, 0.36f), f3(0.98f, 0.98f, 0.98f), sun_lit * (1.0f - 0.45f * rain));
            }
            sky = lerp3(sky, cloud_col, alpha);
        }
    }

    return sky;
}

// ---------------------------------------------------------------------------
// Matrix helpers (column-major)
// ---------------------------------------------------------------------------
PT_FN float4 mul_mat4_vec4(PT_CONSTANT float m[16], float4 v) {
    return f4(
        m[0]*v.x + m[4]*v.y + m[8]*v.z  + m[12]*v.w,
        m[1]*v.x + m[5]*v.y + m[9]*v.z  + m[13]*v.w,
        m[2]*v.x + m[6]*v.y + m[10]*v.z + m[14]*v.w,
        m[3]*v.x + m[7]*v.y + m[11]*v.z + m[15]*v.w);
}

// ---------------------------------------------------------------------------
// Ray payload and backend hooks
// ---------------------------------------------------------------------------
struct RadiancePayload {
    uint32_t hit;
    float t;
    float3 pos;
    float3 normal;
    float3 geo_normal;
    float3 albedo;
    float3 emission;
    float alpha;
    float roughness;   // GGX alpha = max(0.02, (1 - smoothness)^2)
    float metallic;    // 0 = dielectric, 1 = conductor
    float3 f0;         // specular reflectance at normal incidence
    float sss;         // LabPBR porosity/subsurface hint [0,1]
    float emissive_area;
    float block_light; // baked Minecraft block light [0..15]
    uint32_t light_source; // encoded SceneLight id (1..12, 0=none)
    uint32_t flags;
    uint32_t is_entity;
};

// First-hit data that backends turn into denoiser guides.
struct PtPixel {
    float3 radiance;
    float3 albedo;
    float3 f0;
    float3 normal;
    float3 pos;       // world position, valid when `hit`
    float2 flow;      // current minus previous pixel
    float roughness;  // GGX alpha
    float metallic;
    bool hit;
};

// Implemented by the backend. A miss leaves `pay.hit` at zero.
PT_FN void trace_radiance_ray(
    PT_SCENE_PARAMS, float3 origin, float3 dir, float tmin, float tmax, PT_OUT(RadiancePayload) pay);
PT_FN float3 trace_shadow_transmittance(PT_SCENE_PARAMS, float3 origin, float3 dir, float tmax);

// ---------------------------------------------------------------------------
// Terrain faces
// ---------------------------------------------------------------------------
// Corner of triangle `prim`, where triangles 2i and 2i + 1 belong to face i.
PT_FN PtTerrainVertex pt_face_vertex(PT_LOCAL_REF(PtFace) face, uint32_t prim, uint32_t vertex) {
    // Corners 0, 1, 2 for the first triangle and 0, 2, 3 for the second.
    const uint32_t corner = (vertex == 0u) ? 0u : vertex + (prim & 1u);
    const float a = (corner == 1u || corner == 2u) ? 1.0f : 0.0f;
    const float b = (corner >= 2u) ? 1.0f : 0.0f;
    PtTerrainVertex v;
    for (int i = 0; i < 3; ++i) {
        v.pos[i] = face.origin[i] + (PT_HALF(face.edge_a[i]) * a + PT_HALF(face.edge_b[i]) * b);
    }
    for (int i = 0; i < 2; ++i) {
        v.uv_tile[i] = PT_HALF(face.uv[i]) + (PT_HALF(face.uv_a[i]) * a + PT_HALF(face.uv_b[i]) * b);
    }
    v.uv_tile[2] = float(face.material & 0xffffu);
    v.normal_ao_light = (face.material & 0xff000000u)
        | ((face.material >> 16) & 15u)
        | (((face.material >> 20) & 15u) << 16);
    v.tint_emissive = face.tint_emissive;
    return v;
}

// ---------------------------------------------------------------------------
// Hit shading
// ---------------------------------------------------------------------------
PT_FN void pt_shade_terrain(
    PT_SCENE_PARAMS,
    PT_LOCAL_REF(PtTerrainVertex) v0,
    PT_LOCAL_REF(PtTerrainVertex) v1,
    PT_LOCAL_REF(PtTerrainVertex) v2,
    float2 bary,
    float hit_t,
    PT_OUT(RadiancePayload) pay)
{
    const float w0 = 1.0f - bary.x - bary.y;
    const float w1 = bary.x;
    const float w2 = bary.y;

    float3 p0 = f3(v0.pos[0], v0.pos[1], v0.pos[2]);
    float3 p1 = f3(v1.pos[0], v1.pos[1], v1.pos[2]);
    float3 p2 = f3(v2.pos[0], v2.pos[1], v2.pos[2]);
    float3 pos = p0 * w0 + p1 * w1 + p2 * w2;

    float u = v0.uv_tile[0] * w0 + v1.uv_tile[0] * w1 + v2.uv_tile[0] * w2;
    float v = v0.uv_tile[1] * w0 + v1.uv_tile[1] * w1 + v2.uv_tile[1] * w2;
    float tile_id = v0.uv_tile[2];

    uint32_t te = v0.tint_emissive;
    float3 tint = f3(
        srgb_to_linear_c(float(te & 255u) / 255.0f),
        srgb_to_linear_c(float((te >> 8) & 255u) / 255.0f),
        srgb_to_linear_c(float((te >> 16) & 255u) / 255.0f));
    float emissive = float((te >> 24) & 255u) / 255.0f;

    float block_light = float((v0.normal_ao_light >> 16) & 15u);
    uint32_t flags = (v0.normal_ao_light >> 24) & 15u;
    uint32_t light_source = (v0.normal_ao_light >> 28) & 15u;
    float4 tex = ((flags & PT_MAT_LOD) != 0u)
        ? f4(1.0f, 1.0f, 1.0f, 1.0f)
        : sample_atlas(PT_SCENE_ARGS, u, v, tile_id);

    float3 raw_geo = cross3(p1 - p0, p2 - p0);
    float raw_geo_len = sqrtf(dot3(raw_geo, raw_geo));
    float3 vert_n = decode_vertex_normal(v0.normal_ao_light);
    float3 geo_n = (raw_geo_len > 1e-6f) ? (raw_geo / raw_geo_len) : vert_n;
    float3 normal = (dot3(vert_n, vert_n) > 0.1f && (flags & PT_MAT_FOLIAGE) == 0u && (flags & PT_MAT_LOD) == 0u)
        ? vert_n
        : geo_n;

    float3 albedo = f3(tex.x, tex.y, tex.z) * tint;
    float roughness = 0.85f;
    float metallic = 0.0f;
    float3 f0 = f3(0.04f, 0.04f, 0.04f);
    float sss = 0.0f;
    float3 emission = (emissive > 0.01f) ? (albedo * (emissive * PT_EMISSIVE_SCALE)) : f3(0.0f, 0.0f, 0.0f);

    if ((flags & PT_MAT_LOD) == 0u && (flags & PT_MAT_WATER) == 0u) {
        // LabPBR 1.3 Normal Map: RG -> tangent-space normal perturbation (reconstruct Z)
        if (p.has_normal_atlas != 0u) {
            float4 n_raw = PT_FETCH_NORMAL(atlas_pixel_coords(u, v, tile_id, p));
            float nx = n_raw.x * 2.0f - 1.0f;
            float ny = n_raw.y * 2.0f - 1.0f;
            float nz = sqrtf(fmaxf(1.0f - nx * nx - ny * ny, 0.0f));
            float3 T, B;
            compute_tangent_frame(
                p0, p1, p2,
                v0.uv_tile[0], v0.uv_tile[1],
                v1.uv_tile[0], v1.uv_tile[1],
                v2.uv_tile[0], v2.uv_tile[1],
                normal, T, B);
            float3 perturbed = normalize3(T * nx + B * ny + normal * nz);
            if (dot3(perturbed, geo_n) > 0.05f) {
                normal = perturbed;
            }
        }

        // LabPBR 1.3 Specular Map:
        // R = perceptual smoothness -> alpha = max(0.02, (1 - s)^2)
        // G = F0 / metalness (G >= 230 metallic, < 230 dielectric)
        // B = porosity / SSS hint
        // A = per-texel emission (A < 255 -> emissive radiance boost)
        if (p.has_specular_atlas != 0u) {
            float4 s_raw = PT_FETCH_SPECULAR(atlas_pixel_coords(u, v, tile_id, p));
            float smoothness = clampf(s_raw.x, 0.0f, 1.0f);
            float pr = 1.0f - smoothness;
            roughness = fmaxf(0.02f, pr * pr);

            uint32_t g_u = uint32_t(s_raw.y * 255.0f + 0.5f);
            if (g_u >= 230u) {
                metallic = 1.0f;
                f0 = albedo;
            } else {
                metallic = 0.0f;
                float f0_s = clampf(s_raw.y, 0.02f, 0.90f);
                f0 = f3(f0_s, f0_s, f0_s);
            }

            uint32_t b_u = uint32_t(s_raw.z * 255.0f + 0.5f);
            if (b_u > 64u) {
                sss = float(b_u - 64u) / 191.0f;
            }

            uint32_t a_u = uint32_t(s_raw.w * 255.0f + 0.5f);
            if (a_u < 255u) {
                float em_tex = float(a_u) / 254.0f;
                if (em_tex > 0.01f) {
                    emission = emission + albedo * (em_tex * PT_EMISSIVE_SCALE);
                }
            }
        }

        // Weather wetness, glossy rain puddles & animated raindrop ripple rings on exposed top faces.
        float wet = clampf(fmaxf(p.wetness, p.weather_rain), 0.0f, 1.0f);
        if (geo_n.y > 0.7f && (wet > 0.001f || p.puddle_coverage > 0.001f)) {
            float puddle = puddle_mask(pos, p.puddle_coverage * wet);
            float wet_total = clampf(fmaxf(wet * 0.7f, puddle), 0.0f, 1.0f);
            albedo = albedo * (1.0f - 0.42f * wet_total);
            roughness = roughness + (0.04f - roughness) * fmaxf(puddle, wet * 0.65f);
            if (metallic < 0.5f) {
                float f0_w = f0.x + (0.06f - f0.x) * wet_total;
                f0 = f3(f0_w, f0_w, f0_w);
            }
            if (puddle > 0.1f && p.weather_intensity > 0.01f) {
                normal = rain_ripple_normal(pos, normal, p.time_secs, p.weather_intensity * puddle);
            }
        }
    }

    pay.hit = 1u;
    pay.t = hit_t;
    pay.pos = pos;
    pay.normal = normal;
    pay.geo_normal = geo_n;
    pay.albedo = albedo;
    pay.alpha = tex.w;
    pay.roughness = roughness;
    pay.metallic = metallic;
    pay.f0 = f0;
    pay.sss = sss;
    pay.emissive_area = raw_geo_len * 0.5f;
    pay.block_light = block_light;
    pay.light_source = light_source;
    pay.flags = flags;
    pay.is_entity = 0u;
    pay.emission = emission;
}

PT_FN void pt_shade_entity(
    PT_SCENE_PARAMS,
    PT_LOCAL_REF(PtEntityVertex) v0,
    PT_LOCAL_REF(PtEntityVertex) v1,
    PT_LOCAL_REF(PtEntityVertex) v2,
    float2 bary,
    float hit_t,
    PT_OUT(RadiancePayload) pay)
{
    const float w0 = 1.0f - bary.x - bary.y;
    const float w1 = bary.x;
    const float w2 = bary.y;

    float3 p0 = f3(v0.pos[0], v0.pos[1], v0.pos[2]);
    float3 p1 = f3(v1.pos[0], v1.pos[1], v1.pos[2]);
    float3 p2 = f3(v2.pos[0], v2.pos[1], v2.pos[2]);
    float3 pos = p0 * w0 + p1 * w1 + p2 * w2;

    float3 raw_geo = cross3(p1 - p0, p2 - p0);
    float3 geo_n = (dot3(raw_geo, raw_geo) > 1e-12f) ? normalize3(raw_geo) : f3(0.0f, 1.0f, 0.0f);
    float3 vn = f3(
        v0.normal[0] * w0 + v1.normal[0] * w1 + v2.normal[0] * w2,
        v0.normal[1] * w0 + v1.normal[1] * w1 + v2.normal[1] * w2,
        v0.normal[2] * w0 + v1.normal[2] * w1 + v2.normal[2] * w2);
    float3 normal = (dot3(vn, vn) > 1e-6f) ? normalize3(vn) : geo_n;

    float3 vcol = f3(
        v0.color[0] * w0 + v1.color[0] * w1 + v2.color[0] * w2,
        v0.color[1] * w0 + v1.color[1] * w1 + v2.color[1] * w2,
        v0.color[2] * w0 + v1.color[2] * w1 + v2.color[2] * w2);
    float3 albedo = vcol;
    float alpha = v0.color[3] * w0 + v1.color[3] * w1 + v2.color[3] * w2;

    if (v0.skin_layer != 0xFFFFFFFFu) {
        float u = v0.uv[0] * w0 + v1.uv[0] * w1 + v2.uv[0] * w2;
        float v = v0.uv[1] * w0 + v1.uv[1] * w1 + v2.uv[1] * w2;
        float4 skin = sample_entity_skin(PT_SCENE_ARGS, u, v, v0.skin_layer);
        albedo = f3(skin.x, skin.y, skin.z) * vcol;
        alpha = skin.w;
    }

    // Support HDR emissive entity/particle vertices (color > 1.0 -> glowing embers/fireflies).
    float max_vc = fmaxf(vcol.x, fmaxf(vcol.y, vcol.z));
    float3 ent_emission = (max_vc > 1.0f) ? vcol : f3(0.0f, 0.0f, 0.0f);
    if (max_vc > 1.0f) {
        albedo = clamp3(albedo, 0.0f, 1.0f);
    }

    pay.hit = 1u;
    pay.t = hit_t;
    pay.pos = pos;
    pay.normal = normal;
    pay.geo_normal = geo_n;
    pay.albedo = albedo;
    pay.alpha = alpha;
    pay.roughness = 0.72f;
    pay.metallic = 0.0f;
    pay.f0 = f3(0.04f, 0.04f, 0.04f);
    pay.sss = 0.0f;
    pay.emissive_area = 0.0f;
    pay.block_light = 0.0f;
    pay.light_source = 0u;
    pay.flags = 0u;
    pay.is_entity = 1u;
    pay.emission = ent_emission;
}

// Alpha test for cutout terrain. Returns true where the texture has a hole.
PT_FN bool pt_terrain_hole(
    PT_SCENE_PARAMS,
    PT_LOCAL_REF(PtTerrainVertex) v0,
    PT_LOCAL_REF(PtTerrainVertex) v1,
    PT_LOCAL_REF(PtTerrainVertex) v2,
    float2 bary)
{
    const float w0 = 1.0f - bary.x - bary.y;
    float u = v0.uv_tile[0] * w0 + v1.uv_tile[0] * bary.x + v2.uv_tile[0] * bary.y;
    float v = v0.uv_tile[1] * w0 + v1.uv_tile[1] * bary.x + v2.uv_tile[1] * bary.y;
    return sample_atlas(PT_SCENE_ARGS, u, v, v0.uv_tile[2]).w < 0.45f;
}

// Alpha test for player skins. Untextured mobs and boxes are solid.
PT_FN bool pt_entity_hole(
    PT_SCENE_PARAMS,
    PT_LOCAL_REF(PtEntityVertex) v0,
    PT_LOCAL_REF(PtEntityVertex) v1,
    PT_LOCAL_REF(PtEntityVertex) v2,
    float2 bary)
{
    if (v0.skin_layer == 0xFFFFFFFFu) return false;
    const float w0 = 1.0f - bary.x - bary.y;
    float u = v0.uv[0] * w0 + v1.uv[0] * bary.x + v2.uv[0] * bary.y;
    float v = v0.uv[1] * w0 + v1.uv[1] * bary.x + v2.uv[1] * bary.y;
    return sample_entity_skin(PT_SCENE_ARGS, u, v, v0.skin_layer).w < 0.45f;
}

// Light that passes one translucent surface on its way to a shadow ray.
PT_FN float3 pt_translucent_tint(PT_LOCAL_REF(PtTerrainVertex) v0) {
    if (((v0.normal_ao_light >> 24) & PT_MAT_WATER) != 0u) {
        return f3(0.65f, 0.80f, 0.90f);
    }
    uint32_t te = v0.tint_emissive;
    return f3(
        0.45f + 0.45f * srgb_to_linear_c(float(te & 255u) / 255.0f),
        0.45f + 0.45f * srgb_to_linear_c(float((te >> 8) & 255u) / 255.0f),
        0.45f + 0.45f * srgb_to_linear_c(float((te >> 16) & 255u) / 255.0f));
}

// ---------------------------------------------------------------------------
// Integrator: multi-bounce path tracing with next event estimation
// ---------------------------------------------------------------------------
// Traces one pixel. Returns false when adaptive sampling skipped it.
PT_FN bool pt_render_pixel(PT_SCENE_PARAMS, uint32_t px, uint32_t py, PT_OUT(PtPixel) out) {
    const uint32_t w = p.render_width;
    const uint32_t h = p.render_height;
    const uint32_t pixel_idx = py * w + px;

    // Adaptive Sampling: after >= 8 accumulated samples, skip pixels whose RSE < threshold.
    if (p.adaptive_sampling != 0u && p.reset_history == 0u &&
        p.accum_samples >= 8u && PT_ACCUM_VAR != nullptr) {
        float4 v = PT_ACCUM_VAR[pixel_idx];
        float n = v.z;
        if (n >= 8.0f) {
            float var_l = fmaxf(v.y, 0.0f) / fmaxf(n - 1.0f, 1.0f);
            float rse = sqrtf(var_l / n) / fmaxf(v.x, 0.05f);
            if (rse < p.adaptive_threshold) {
                return false;
            }
        }
    }

    uint32_t rng = pixel_idx * 1973u + p.frame_index * 9277u + 26699u;
    pcg_hash(rng);

    const float3 cam_origin = pt_load3(p.camera_pos);
    const uint32_t spp = max(1u, p.spp);
    const uint32_t max_bounces = max(1u, min(p.max_bounces, 8u));

    float3 accum_radiance = f3(0.0f, 0.0f, 0.0f);
    out.albedo = f3(0.0f, 0.0f, 0.0f);
    out.f0 = f3(0.0f, 0.0f, 0.0f);
    out.normal = f3(0.0f, 1.0f, 0.0f);
    out.pos = f3(0.0f, 0.0f, 0.0f);
    out.flow = f2(0.0f, 0.0f);
    out.roughness = 1.0f;
    out.metallic = 0.0f;
    out.hit = false;

    for (uint32_t s = 0; s < spp; ++s) {
        float jx = (spp > 1) ? randf(rng) : 0.5f;
        float jy = (spp > 1) ? randf(rng) : 0.5f;
        float uv_x = (float(px) + jx) / float(w);
        float uv_y = (float(py) + jy) / float(h);
        float ndc_x = uv_x * 2.0f - 1.0f;
        float ndc_y = 1.0f - uv_y * 2.0f;

        // Reversed-Z projection: near plane z=1, far plane z=0
        float4 p_near = mul_mat4_vec4(p.inv_view_proj, f4(ndc_x, ndc_y, 1.0f, 1.0f));
        float4 p_far  = mul_mat4_vec4(p.inv_view_proj, f4(ndc_x, ndc_y, 0.1f, 1.0f));
        float3 wn = f3(p_near.x, p_near.y, p_near.z) / p_near.w;
        float3 wf = f3(p_far.x,  p_far.y,  p_far.z)  / p_far.w;
        float3 ray_orig = wn;
        float3 ray_dir = normalize3(wf - wn);

        // Camera Shutter Motion Blur: temporal jitter between prev and current camera.
        if (p.motion_blur_shutter > 1e-4f && p.reset_history == 0u) {
            float tj = randf(rng) * clampf(p.motion_blur_shutter, 0.0f, 1.0f);
            if (tj > 1e-4f) {
                float4 pp_near = mul_mat4_vec4(p.prev_inv_view_proj, f4(ndc_x, ndc_y, 1.0f, 1.0f));
                float4 pp_far  = mul_mat4_vec4(p.prev_inv_view_proj, f4(ndc_x, ndc_y, 0.1f, 1.0f));
                if (fabsf(pp_near.w) > 1e-5f && fabsf(pp_far.w) > 1e-5f) {
                    float3 pwn = f3(pp_near.x, pp_near.y, pp_near.z) / pp_near.w;
                    float3 pwf = f3(pp_far.x,  pp_far.y,  pp_far.z)  / pp_far.w;
                    float3 prev_dir = normalize3(pwf - pwn);
                    ray_orig = lerp3(wn, pwn, tj);
                    ray_dir = normalize3(lerp3(ray_dir, prev_dir, tj));
                }
            }
        }

        // Physical Thin-Lens Depth of Field with polygonal aperture blades (uniform area sampling).
        if (p.dof_enabled != 0u && p.dof_f_stop > 0.1f && p.dof_focal_distance > 0.1f) {
            float focus_dist = p.dof_focal_distance;
            // focal_length / (2 * f_stop) scaled cleanly for Minecraft block units
            float aperture_r = clampf(0.35f / fmaxf(p.dof_f_stop, 0.25f), 0.0f, 0.65f);
            uint32_t blades = max(3u, min(p.dof_aperture_blades, 12u));
            float u_r = sqrtf(randf(rng));
            float u_a = randf(rng);
            float sector = (2.0f * PT_PI) / float(blades);
            float idx_b = floorf(u_a * float(blades));
            float frac = u_a * float(blades) - idx_b;
            float a0 = idx_b * sector;
            float a1 = a0 + sector;
            float vx = cosf(a0) * (1.0f - frac) + cosf(a1) * frac;
            float vy = sinf(a0) * (1.0f - frac) + sinf(a1) * frac;
            float lx = vx * u_r * aperture_r;
            float ly = vy * u_r * aperture_r;
            float3 focal_pt = ray_orig + ray_dir * focus_dist;
            float3 cam_r, cam_u;
            build_onb(ray_dir, cam_r, cam_u);
            ray_orig = ray_orig + cam_r * lx + cam_u * ly;
            ray_dir = normalize3(focal_pt - ray_orig);
        }

        float3 primary_orig = ray_orig;
        float3 primary_dir = ray_dir;
        float primary_hit_t = 280.0f;
        bool primary_hit = false;

        float3 throughput = f3(1.0f, 1.0f, 1.0f);
        float3 sample_rad = f3(0.0f, 0.0f, 0.0f);
        bool specular_bounce = true;
        float prev_bsdf_pdf = 0.0f;
        bool in_water = false;
        uint32_t glass_passes = 0u;
        uint32_t bounce = 0u;
        const uint32_t max_total_steps = max_bounces + MAX_GLASS_PASSES + 2u;

        for (uint32_t step = 0u; step < max_total_steps && bounce < max_bounces; ++step) {
            RadiancePayload pay;
            pay.hit = 0u;
            trace_radiance_ray(
                PT_SCENE_ARGS, ray_orig, ray_dir,
                (step == 0u) ? 1e-3f : 1e-4f, WORLD_RAY_MAX, pay);

            // Apply Beer-Lambert absorption for rays traveling through water only (never thin glass).
            if (pay.hit != 0u && in_water) {
                float dist = fmaxf(pay.t, 0.0f);
                float3 sigma_a = f3(0.42f, 0.14f, 0.08f);
                throughput = throughput * f3(
                    expf(-sigma_a.x * dist),
                    expf(-sigma_a.y * dist),
                    expf(-sigma_a.z * dist));
            }

            if (pay.hit == 0u) {
                float3 sky = eval_sky(ray_dir, specular_bounce || bounce == 0u, p);
                // Gently lift indirect sky bounce energy so shadowed terrain retains crisp Minecraft detail.
                if (bounce > 0u && !specular_bounce) {
                    sky = sky * 1.45f + f3(0.03f, 0.04f, 0.06f);
                }
                if (glass_passes > 0u) {
                    sky = clamp3(sky, 0.0f, 6.0f);
                }
                sample_rad = sample_rad + throughput * sky;
                if (step == 0u && s == 0u) {
                    out.albedo = clamp3(sky, 0.0f, 1.0f);
                    out.normal = -ray_dir;
                    if (p.reset_history == 0u) {
                        float3 far_pt = cam_origin + ray_dir * 500.0f;
                        float4 prev_clip = mul_mat4_vec4(p.prev_view_proj, f4(far_pt.x, far_pt.y, far_pt.z, 1.0f));
                        if (prev_clip.w > 1e-4f) {
                            float puv_x = (prev_clip.x / prev_clip.w) * 0.5f + 0.5f;
                            float puv_y = 0.5f - (prev_clip.y / prev_clip.w) * 0.5f;
                            out.flow = f2((uv_x - puv_x) * float(w), (uv_y - puv_y) * float(h));
                        }
                    }
                }
                break;
            }

            // Geometric normal oriented against incoming ray for robust Wachter & Binder offsetting.
            float3 geo_n = (dot3(ray_dir, pay.geo_normal) < 0.0f) ? pay.geo_normal : -pay.geo_normal;
            float3 hit_n = pay.normal;
            bool front_face = dot3(ray_dir, hit_n) < 0.0f;
            float3 n = front_face ? hit_n : -hit_n;
            // Ensure shading normal agrees with geometric hemisphere to prevent black grazing hits.
            if (dot3(n, geo_n) < 0.05f) {
                n = geo_n;
            }

            if (step == 0u) {
                primary_hit = true;
                primary_hit_t = pay.t;
                if (s == 0u) {
                    out.hit = true;
                    out.pos = pay.pos;
                    out.f0 = pay.f0;
                    out.roughness = pay.roughness;
                    out.metallic = pay.metallic;
                    out.albedo = clamp3(pay.albedo, 0.0f, 1.0f);
                    out.normal = n;
                    if (p.reset_history == 0u) {
                        float4 prev_clip = mul_mat4_vec4(p.prev_view_proj, f4(pay.pos.x, pay.pos.y, pay.pos.z, 1.0f));
                        if (prev_clip.w > 1e-4f) {
                            float puv_x = (prev_clip.x / prev_clip.w) * 0.5f + 0.5f;
                            float puv_y = 0.5f - (prev_clip.y / prev_clip.w) * 0.5f;
                            out.flow = f2((uv_x - puv_x) * float(w), (uv_y - puv_y) * float(h));
                        }
                    }
                }
            }

            // Emissive contribution with balance-heuristic MIS matching power CDF PDF
            if (dot3(pay.emission, pay.emission) > 1e-6f) {
                float3 mixed_em = apply_emissive_light_mix(pay.emission, pay.light_source, p);
                if (specular_bounce || bounce == 0u || p.emissive_count == 0u || p.emissive_total_power <= 1e-6f) {
                    sample_rad = sample_rad + throughput * mixed_em;
                } else {
                    float cos_l = fmaxf(fabsf(dot3(pay.geo_normal, ray_dir)), 0.01f);
                    float area = fmaxf(pay.emissive_area, 1e-4f);
                    float tri_power = fmaxf(area * luminance3(pay.emission), 1e-5f);
                    float p_tri = clampf(tri_power / p.emissive_total_power, 1e-6f, 1.0f);
                    float pdf_light = p_tri * (pay.t * pay.t) / (area * cos_l);
                    float w_bsdf = balance_heuristic(prev_bsdf_pdf, pdf_light);
                    sample_rad = sample_rad + throughput * mixed_em * w_bsdf;
                }
            }

            const bool is_water = (pay.flags & PT_MAT_WATER) != 0u;
            const bool is_glass = (pay.flags & PT_MAT_GLASS) != 0u;

            if (is_glass) {
                // Architectural thin glass: Schlick Fresnel (IOR 1.5) reflection + straight-through
                // transmission tinted by glass color, WITHOUT consuming diffuse bounce budget
                // (up to MAX_GLASS_PASSES) and without Beer-Lambert distance absorption.
                float cosi = clampf(-dot3(ray_dir, n), 0.0f, 1.0f);
                constexpr float ior = 1.50f;
                constexpr float r0 = ((1.0f - ior) / (1.0f + ior)) * ((1.0f - ior) / (1.0f + ior));
                float fresnel = clampf(r0 + (1.0f - r0) * powf(1.0f - cosi, 5.0f), 0.04f, 0.88f);
                float3 glass_tint = lerp3(f3(1.0f, 1.0f, 1.0f), pay.albedo, clampf(pay.alpha * 0.75f, 0.05f, 0.75f));

                // Sun specular glint on glass (soft sun disk cone)
                float3 sun_dir = normalize3(pt_load3(p.sun_dir));
                if (sun_dir.y > -0.04f && dot3(n, sun_dir) > 0.0f) {
                    float3 s_jitter = sample_sun_cone(sun_dir, rng);
                    float3 hvec = normalize3(s_jitter - ray_dir);
                    float spec = powf(fmaxf(dot3(n, hvec), 0.0f), 128.0f);
                    if (spec > 1e-4f) {
                        float3 sun_tr = trace_shadow_transmittance(PT_SCENE_ARGS, offset_ray(pay.pos, geo_n), s_jitter, WORLD_RAY_MAX);
                        float3 sun_col = pt_load3(p.sun_color);
                        float3 glint = sun_col * sun_tr * (spec * p.sun_intensity * 1.1f);
                        float glint_max = (p.dof_enabled != 0u) ? 16.0f : 4.0f;
                        sample_rad = sample_rad + throughput * clamp3(glint, 0.0f, glint_max);
                    }
                }

                if (glass_passes < MAX_GLASS_PASSES) {
                    ++glass_passes;
                    // Smooth Fresnel reflection vs straight-through pass-through
                    if (randf(rng) < fresnel * 0.65f) {
                        // Subtle sky/env reflection without full stochastic firefly spikes
                        float3 refl_dir = normalize3(reflect3(ray_dir, n));
                        if (dot3(refl_dir, geo_n) <= 0.0f) {
                            refl_dir = normalize3(reflect3(ray_dir, geo_n));
                        }
                        ray_dir = refl_dir;
                        ray_orig = offset_ray(pay.pos, geo_n);
                        throughput = throughput * 0.85f;
                        specular_bounce = true;
                        ++bounce;
                    } else {
                        // Straight-through transmission: do NOT consume diffuse bounce budget
                        ray_orig = offset_ray(pay.pos, -geo_n);
                        throughput = throughput * glass_tint;
                        specular_bounce = true;
                    }
                    continue;
                }
                // Past pass-through limit: terminate cleanly instead of turning black
                sample_rad = sample_rad + throughput * clamp3(eval_sky(ray_dir, false, p) * 0.35f, 0.0f, 2.0f);
                break;
            }

            if (is_water) {
                n = perturb_water_normal(pay.pos, n, p.time_secs, p);
                // Keep perturbed normal in the same hemisphere as the incoming ray to avoid grazing TIR traps.
                if (dot3(n, -ray_dir) < 0.04f) {
                    n = normalize3(lerp3(n, geo_n, 0.5f));
                }
                const bool entering = !in_water;
                const float ior = 1.333f;
                const float eta = entering ? (1.0f / ior) : ior;
                float cosi = clampf(-dot3(ray_dir, n), 0.0f, 1.0f);
                float r0 = (1.0f - ior) / (1.0f + ior);
                r0 = r0 * r0;
                float fresnel = r0 + (1.0f - r0) * powf(1.0f - cosi, 5.0f);
                fresnel = clampf(fresnel * fmaxf(p.water_reflection, 0.2f) + 0.04f, 0.04f, 0.96f);

                float3 surface_tint = lerp3(f3(0.82f, 0.94f, 0.98f), pay.albedo, 0.15f);

                // Direct sun glint on water (sampled across soft sun disk cone)
                float3 sun_dir = normalize3(pt_load3(p.sun_dir));
                if (entering && sun_dir.y > -0.04f && dot3(n, sun_dir) > 0.0f) {
                    float3 s_jitter = sample_sun_cone(sun_dir, rng);
                    float3 hvec = normalize3(s_jitter - ray_dir);
                    float spec = powf(fmaxf(dot3(n, hvec), 0.0f), 96.0f);
                    if (spec > 1e-4f) {
                        float3 sun_tr = trace_shadow_transmittance(PT_SCENE_ARGS, offset_ray(pay.pos, geo_n), s_jitter, WORLD_RAY_MAX);
                        float3 sun_col = pt_load3(p.sun_color);
                        sample_rad = sample_rad + throughput * sun_col * sun_tr * (spec * p.sun_intensity * 1.6f);
                    }
                }

                float3 refr_dir;
                bool can_refract = refract3(ray_dir, n, eta, refr_dir);
                if (!can_refract || randf(rng) < fresnel) {
                    ray_dir = normalize3(reflect3(ray_dir, n));
                    if (dot3(ray_dir, geo_n) <= 0.0f) {
                        ray_dir = normalize3(reflect3(ray_dir, geo_n));
                    }
                    ray_orig = offset_ray(pay.pos, geo_n);
                } else {
                    ray_dir = normalize3(refr_dir);
                    ray_orig = offset_ray(pay.pos, -geo_n);
                    in_water = !in_water;
                    throughput = throughput * surface_tint;
                }
                specular_bounce = true;
                ++bounce;
                continue;
            }

            // Diffuse / LabPBR GGX Microfacet surface
            float3 albedo = pay.albedo;
            float3 view_dir = -ray_dir;
            float alpha = clampf(pay.roughness, 0.02f, 1.0f);
            float metallic = clampf(pay.metallic, 0.0f, 1.0f);
            float3 f0 = pay.f0;
            float ndv = clampf(dot3(n, view_dir), 1e-4f, 1.0f);
            float3 f_view = fresnel_schlick(ndv, f0);
            float spec_e = luminance3(f_view);
            float diff_e = luminance3(albedo) * (1.0f - metallic) * (1.0f - spec_e);
            float p_spec = clampf(spec_e / fmaxf(spec_e + diff_e, 1e-5f), (metallic > 0.5f) ? 0.5f : 0.05f, 0.95f);

            // Local block-light GI fill on primary diffuse hits so interiors lit by sea lanterns,
            // torches, glowstone, lava, and redstone lamps stay cleanly illuminated even when
            // distant world emissives dominate the global power CDF.
            if (bounce == 0u && pay.block_light > 0.5f && dot3(pay.emission, pay.emission) < 1e-4f) {
                float bl_n = clampf(pay.block_light / 15.0f, 0.0f, 1.0f);
                float bl_curve = powf(bl_n, 2.1f);
                float3 bl_col = apply_emissive_light_mix(block_light_tint(pay.light_source) * bl_curve, pay.light_source, p);
                sample_rad = sample_rad + throughput * albedo * (1.0f - metallic) * bl_col * 1.45f;
            }

            // Direct Sun Next Event Estimation (soft ~0.8 deg disk cone) with GGX BRDF, cloud shadow & caustics
            float3 sun_dir = normalize3(pt_load3(p.sun_dir));
            if (sun_dir.y > -0.06f) {
                float3 s_jitter = sample_sun_cone(sun_dir, rng);
                float ndl = dot3(n, s_jitter);
                if (ndl > 0.0f) {
                    float3 tr = trace_shadow_transmittance(PT_SCENE_ARGS, offset_ray(pay.pos, geo_n), s_jitter, WORLD_RAY_MAX);
                    float cloud_tr = eval_cloud_transmittance(pay.pos, s_jitter, p);
                    float caustic_boost = 1.0f;
                    if (in_water && p.caustics_strength > 0.001f) {
                        caustic_boost = 1.0f + eval_water_caustics(pay.pos, p.time_secs, p) * p.caustics_strength;
                    }
                    float rain_att = 1.0f - 0.72f * clampf(p.weather_rain, 0.0f, 1.0f);
                    float sun_mix = fmaxf(p.light_mix[0], 0.0f);
                    float3 sun_col = pt_load3(p.sun_color);
                    float3 brdf = eval_ggx_brdf(n, view_dir, s_jitter, albedo, metallic, f0, alpha);
                    sample_rad = sample_rad + throughput * brdf * sun_col * tr * (ndl * p.sun_intensity * 3.1f * rain_att * cloud_tr * caustic_boost * sun_mix);
                }
            }

            // Emissive Triangle Next Event Estimation via Power CDF (4 stratified samples) with balance-heuristic MIS
            if (p.emissive_count > 0u && PT_EMISSIVE_CDF != nullptr && PT_EMISSIVES != nullptr && p.emissive_total_power > 1e-6f) {
                const float inv_nee = 1.0f / float(NEE_SAMPLES);
                float3 nee_sum = f3(0.0f, 0.0f, 0.0f);
                for (uint32_t ni = 0u; ni < NEE_SAMPLES; ++ni) {
                    float u_cdf = (float(ni) + randf(rng)) * inv_nee;
                    uint32_t li = sample_emissive_cdf(u_cdf, PT_EMISSIVE_CDF, p.emissive_count, p.emissive_total_power);
                    const PtEmissiveTri tri = PT_EMISSIVES[li];
                    float r1 = sqrtf(randf(rng));
                    float r2 = randf(rng);
                    float bu = 1.0f - r1;
                    float bv = r1 * (1.0f - r2);
                    float bw = r1 * r2;
                    float3 lp = f3(
                        tri.v0[0]*bu + tri.v1[0]*bv + tri.v2[0]*bw,
                        tri.v0[1]*bu + tri.v1[1]*bv + tri.v2[1]*bw,
                        tri.v0[2]*bu + tri.v1[2]*bv + tri.v2[2]*bw);
                    float3 ln = f3(tri.normal[0], tri.normal[1], tri.normal[2]);
                    float3 to_l = lp - pay.pos;
                    float dist2 = dot3(to_l, to_l);
                    if (dist2 > 1e-4f && dist2 < 96.0f * 96.0f) {
                        float dist = sqrtf(dist2);
                        float3 ldir = to_l / dist;
                        float ndl = dot3(n, ldir);
                        float lnd = fabsf(dot3(ln, ldir));
                        if (ndl > 0.01f && lnd > 0.01f) {
                            float3 orig_sh = offset_ray(pay.pos, geo_n);
                            float3 tr = trace_shadow_transmittance(PT_SCENE_ARGS, orig_sh, ldir, fmaxf(dist * 0.985f, 1e-3f));
                            if (dot3(tr, tr) > 1e-5f) {
                                float p_tri = clampf(tri.power / p.emissive_total_power, 1e-6f, 1.0f);
                                float pdf_light = p_tri * fmaxf(dist2, 0.08f) / fmaxf(lnd * tri.area, 1e-6f);
                                float pdf_diff = ndl * PT_INV_PI;
                                float pdf_spec = pdf_ggx_dir(n, view_dir, ldir, alpha);
                                float pdf_bsdf = (1.0f - p_spec) * pdf_diff + p_spec * pdf_spec;
                                float w_nee = balance_heuristic(pdf_light, pdf_bsdf);

                                float3 brdf = eval_ggx_brdf(n, view_dir, ldir, albedo, metallic, f0, alpha);
                                float3 em = apply_emissive_light_mix(f3(tri.emission[0], tri.emission[1], tri.emission[2]), 0u, p);
                                float3 contrib = throughput * brdf * em * tr * (ndl * w_nee / fmaxf(pdf_light, 1e-6f));
                                nee_sum = nee_sum + clamp3(contrib, 0.0f, 32.0f);
                            }
                        }
                    }
                }
                sample_rad = sample_rad + nee_sum * inv_nee;
            }

            // Choose indirect bounce lobe: GGX specular or cosine-weighted diffuse
            float u_lobe = randf(rng);
            float3 next_dir;
            bool is_trans = false;
            if (u_lobe < p_spec) {
                float u1 = randf(rng);
                float u2 = randf(rng);
                float3 hvec = sample_ggx_half_vector(n, alpha, u1, u2);
                next_dir = normalize3(reflect3(ray_dir, hvec));
                float ndl = dot3(n, next_dir);
                if (ndl <= 0.001f || dot3(next_dir, geo_n) <= 0.0f) {
                    break;
                }
                float vdh = fmaxf(dot3(view_dir, hvec), 1e-5f);
                float ndh = fmaxf(dot3(n, hvec), 1e-5f);
                float3 F = fresnel_schlick(vdh, f0);
                float G = G_Smith_GGX(ndv, ndl, alpha);
                float weight_num = G * vdh;
                float weight_den = fmaxf(ndv * ndh, 1e-6f);
                throughput = throughput * F * (weight_num / weight_den) / p_spec;
                float pdf_diff = ndl * PT_INV_PI;
                float pdf_spec = pdf_ggx_dir(n, view_dir, next_dir, alpha);
                prev_bsdf_pdf = (1.0f - p_spec) * pdf_diff + p_spec * pdf_spec;
                specular_bounce = (alpha < 0.08f);
            } else {
                // Subtle leaf/foliage or LabPBR SSS transmission
                float sss_prob = ((pay.flags & PT_MAT_FOLIAGE) != 0u) ? 0.28f : (pay.sss * 0.22f);
                is_trans = sss_prob > 0.02f && randf(rng) < sss_prob;
                float u1 = randf(rng);
                float u2 = randf(rng);
                if (is_trans) {
                    next_dir = sample_cosine_hemisphere(-n, u1, u2);
                } else {
                    next_dir = sample_cosine_hemisphere(n, u1, u2);
                    if (dot3(next_dir, geo_n) <= 0.0f) {
                        next_dir = normalize3(reflect3(next_dir, geo_n));
                    }
                }
                float ndl = fmaxf(fabsf(dot3(n, next_dir)), 1e-4f);
                float3 kd = (f3(1.0f, 1.0f, 1.0f) - f_view) * (1.0f - metallic);
                throughput = throughput * kd * albedo / fmaxf(1.0f - p_spec, 1e-4f);
                float pdf_diff = ndl * PT_INV_PI;
                float pdf_spec = is_trans ? 0.0f : pdf_ggx_dir(n, view_dir, next_dir, alpha);
                prev_bsdf_pdf = (1.0f - p_spec) * pdf_diff + p_spec * pdf_spec;
                specular_bounce = false;
            }

            // Russian roulette after bounce 1
            if (bounce >= 1u) {
                float pr = clampf(fmaxf(throughput.x, fmaxf(throughput.y, throughput.z)), 0.1f, 0.92f);
                if (randf(rng) > pr) break;
                throughput = throughput / pr;
            }

            ray_orig = offset_ray(pay.pos, is_trans ? -geo_n : geo_n);
            ray_dir = next_dir;
            ++bounce;
        }

        // Dual-layer atmospheric haze + low valley mist with volumetric sun god rays and
        // exact analytic far-field aerial perspective matching the sky horizon.
        uint32_t fog_steps = min(p.volumetric_fog_steps, 16u);
        float fd = clampf(p.fog_density, 0.0f, 2.0f);
        float weather_boost = 1.0f + clampf(p.weather_intensity, 0.0f, 1.5f) * 1.4f;
        float base_haze = (fd * 0.0032f + fd * fd * 0.0045f) * weather_boost;
        float base_mist = (fd * fd * 0.0090f) * weather_boost;
        constexpr float FOG_REF_Y = 62.0f;
        constexpr float HAZE_FALLOFF = 0.004f;
        constexpr float MIST_FALLOFF = 0.022f;
        if ((base_haze + base_mist) > 1e-6f && primary_hit_t > 0.2f) {
            float3 sun_dir = normalize3(pt_load3(p.sun_dir));
            float3 sun_col = pt_load3(p.sun_color);
            float3 sky_zen = pt_load3(p.sky_zenith);
            float3 sky_hor = pt_load3(p.sky_horizon);
            float sun_mix = fmaxf(p.light_mix[0], 0.0f);
            float sky_mix = fmaxf(p.light_mix[1], 0.0f);
            float rain = clampf(p.weather_rain, 0.0f, 1.0f);
            float rain_att = 1.0f - 0.55f * rain;
            float cos_sun = dot3(primary_dir, sun_dir);
            float sun_vis = smoothstepf(-0.06f, 0.06f, sun_dir.y);
            float day_vis = smoothstepf(-0.12f, 0.12f, sun_dir.y);
            float mie = powf(clampf(cos_sun, 0.0f, 1.0f), 16.0f) * 0.45f * day_vis * (1.0f - 0.7f * rain);
            float fog_elev = powf(clampf(primary_dir.y, 0.0f, 1.0f), 0.52f);
            float3 ambient_fog = lerp3(sky_hor, sky_zen, fog_elev) * sky_mix
                               + sun_col * (mie * p.sun_intensity * 0.25f * sun_mix);
            float trans = 1.0f;
            float3 scatter = f3(0.0f, 0.0f, 0.0f);

            // Near/mid volumetric ray march for shadowed sun shafts & god rays.
            float march_max = 0.0f;
            if (fog_steps > 0u && sun_vis > 1e-4f && (base_haze + base_mist) > 5e-5f) {
                march_max = fminf(primary_hit_t, 280.0f);
                float dt = march_max / float(fog_steps);
                float phase = phase_hg(cos_sun, 0.62f);
                for (uint32_t k = 0u; k < fog_steps; ++k) {
                    float t_s = (float(k) + randf(rng)) * dt;
                    float3 p_s = primary_orig + primary_dir * t_s;
                    float h_above = fmaxf(p_s.y - FOG_REF_Y, 0.0f);
                    float sigma = base_haze * expf(-h_above * HAZE_FALLOFF)
                                + base_mist * expf(-h_above * MIST_FALLOFF);
                    if (sigma > 1e-6f) {
                        float step_trans = expf(-sigma * dt);
                        float step_ext = 1.0f - step_trans;
                        float3 tr_sun = trace_shadow_transmittance(PT_SCENE_ARGS, p_s, sun_dir, WORLD_RAY_MAX);
                        float tr_cloud = eval_cloud_transmittance(p_s, sun_dir, p);
                        float3 sun_in = sun_col * tr_sun * (phase * tr_cloud * p.sun_intensity * rain_att * sun_mix * sun_vis);
                        scatter = scatter + (ambient_fog + sun_in) * (trans * step_ext);
                        trans *= step_trans;
                    }
                }
            }

            // Exact analytic far-field aerial perspective for terrain beyond the ray-march range
            // (and full-range height fog when volumetric ray marching is disabled or at night).
            if (primary_hit) {
                float far_end = fminf(primary_hit_t, 4000.0f);
                if (far_end > march_max) {
                    float tau_far = integrate_height_fog_layer(
                                        primary_orig.y, primary_dir.y, march_max, far_end, base_haze, FOG_REF_Y, HAZE_FALLOFF)
                                  + integrate_height_fog_layer(
                                        primary_orig.y, primary_dir.y, march_max, far_end, base_mist, FOG_REF_Y, MIST_FALLOFF);
                    float far_trans = expf(-tau_far);
                    scatter = scatter + ambient_fog * (trans * (1.0f - far_trans));
                    trans *= far_trans;
                }
            }
            sample_rad = sample_rad * trans + scatter;
        }

        // Preserve HDR highlights for crisp polygonal DoF bokeh while still clamping extreme fireflies.
        float sample_clamp = (p.dof_enabled != 0u) ? 96.0f : 24.0f;
        accum_radiance = accum_radiance + clamp3(sample_rad, 0.0f, sample_clamp);
    }

    out.radiance = accum_radiance / float(spp);
    return true;
}
