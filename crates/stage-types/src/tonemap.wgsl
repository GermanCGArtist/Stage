// Shared by the viewport and the video encoder so that a preview matches its export.

fn tonemap_agx_core(val: vec3<f32>) -> vec3<f32> {
    let m_in = mat3x3<f32>(
        vec3<f32>(0.84247906, 0.04232824, 0.04237565),
        vec3<f32>(0.07843360, 0.87846864, 0.07843360),
        vec3<f32>(0.07922375, 0.07916613, 0.87914297),
    );
    let m_out = mat3x3<f32>(
        vec3<f32>( 1.19687900, -0.05289685, -0.05297163),
        vec3<f32>(-0.09802088,  1.15190313, -0.09804345),
        vec3<f32>(-0.09902975, -0.09896118,  1.15107367),
    );
    var v = max(m_in * val, vec3<f32>(1e-6));
    v = clamp((log2(v) + 12.47393) / 16.5, vec3<f32>(0.0), vec3<f32>(1.0));
    let v2 = v * v;
    let v4 = v2 * v2;
    let curved = 15.5 * v4 * v2 - 40.14 * v4 * v + 31.96 * v4 - 6.868 * v2 * v + 0.4298 * v2 + 0.1191 * v - 0.00232;
    // The curve yields display-encoded values, so decode them to linear light.
    return pow(clamp(m_out * curved, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(2.2));
}

fn tonemap_agx(val: vec3<f32>) -> vec3<f32> {
    return clamp(tonemap_agx_core(val), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn tonemap_agx_punchy(val: vec3<f32>) -> vec3<f32> {
    var out = tonemap_agx_core(val);
    let lw = dot(out, vec3<f32>(0.2126, 0.7152, 0.0722));
    out = pow(out, vec3<f32>(1.14));
    out = mix(vec3<f32>(lw), out, 1.16);
    return clamp(out, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn tonemap_aces(x: vec3<f32>) -> vec3<f32> {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn tonemap_khronos_neutral(col_in: vec3<f32>) -> vec3<f32> {
    var color = max(col_in, vec3<f32>(0.0));
    let x = min(color.r, min(color.g, color.b));
    let offset = select(0.04, x - 6.25 * x * x, x < 0.08);
    color -= vec3<f32>(offset);
    let peak = max(color.r, max(color.g, color.b));
    let start_c = 0.76;
    if (peak < start_c) {
        return clamp(color, vec3<f32>(0.0), vec3<f32>(1.0));
    }
    let d = 1.0 - start_c;
    let new_peak = 1.0 - d * d / (peak + d - start_c);
    color *= new_peak / peak;
    let g = 1.0 - 1.0 / (0.15 * (peak - new_peak) + 1.0);
    return clamp(mix(color, vec3<f32>(new_peak), g), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn tonemap_reinhard_ext(x: vec3<f32>) -> vec3<f32> {
    return clamp((x * (1.0 + x / 16.0)) / (1.0 + x), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let lo = c * 12.92;
    let hi = 1.055 * pow(max(c, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(hi, lo, c <= vec3<f32>(0.0031308));
}

/// An S-curve around 0.5. It never clips, so dark colours keep their hue.
fn apply_contrast(x: vec3<f32>, contrast: f32) -> vec3<f32> {
    let c = vec3<f32>(contrast);
    let low = 0.5 * pow(2.0 * x, c);
    let high = 1.0 - 0.5 * pow(2.0 * (1.0 - x), c);
    return select(high, low, x < vec3<f32>(0.5));
}

/// Tone maps graded linear light to sRGB. `id`: 0 AgX Punchy, 1 ACES, 2 Khronos Neutral, 3 Reinhard, 4 AgX.
fn tonemap_to_srgb(hdr: vec3<f32>, id: u32, contrast: f32) -> vec3<f32> {
    var mapped: vec3<f32>;
    switch id {
        case 0u: { mapped = tonemap_agx_punchy(hdr); }
        case 1u: { mapped = tonemap_aces(hdr); }
        case 2u: { mapped = tonemap_khronos_neutral(hdr); }
        case 4u: { mapped = tonemap_agx(hdr); }
        default: { mapped = tonemap_reinhard_ext(hdr); }
    }
    mapped = apply_contrast(mapped, clamp(contrast, 0.25, 4.0));
    return clamp(linear_to_srgb(mapped), vec3<f32>(0.0), vec3<f32>(1.0));
}

/// Looks a finished sRGB color up in the user's table. A single texel stands for no table.
fn apply_lut(color: vec3<f32>, table: texture_3d<f32>, table_sampler: sampler) -> vec3<f32> {
    let size = f32(textureDimensions(table).x);
    if (size < 2.0) { return color; }
    let place = (color * (size - 1.0) + 0.5) / size;
    return clamp(textureSampleLevel(table, table_sampler, place, 0.0).rgb, vec3<f32>(0.0), vec3<f32>(1.0));
}
